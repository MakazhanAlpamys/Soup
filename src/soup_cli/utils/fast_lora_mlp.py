"""Fast-LoRA fused SwiGLU MLP autograd path for issue #837.

Targets gate_proj/up_proj/down_proj blocks with SiLU/swish. This is the
correctness slice from tracker #792; it makes no throughput claim.

Under autocast the forward records the autocast dtype and the backward runs
separate, cast-preserving adapter GEMMs (the grouped gate/up GEMM would round a
low-precision update across a boundary PEFT's own graph does not have).
"""

from __future__ import annotations

import logging
import types
from typing import Any

from soup_cli.utils.fast_lora import (
    _FORWARD_OWNER_MARKER,
    _GROUP_PATCH_OWNER_MARKER,
    _amp_adapter_backward,
    _amp_base_backward,
    _amp_input_accumulation_dtype,
    _as_dtype,
    _dense_weight,
    _flatten,
    _is_supported_lora_projection,
    _nf4_autocast_requires_fallback,
    _peft_ordered_lora_add,
    _projection_autocast_dtype,
    _projection_compute_dtype,
    _projection_state,
    _release_single_projection,
    _scaled_lora_add,
)

logger = logging.getLogger(__name__)
_PATCH_MARKER = "_soup_fast_lora_mlp"
_ORIGINAL_FORWARD_MARKER = "_soup_fast_lora_mlp_original_forward"
_HAD_INSTANCE_FORWARD_MARKER = "_soup_fast_lora_mlp_had_instance_forward"
_OWNER = "mlp"
_FUNCTION: Any = None


def _lora_dx_add(grad_base: Any, grad_h: Any, lora_a: Any) -> Any:
    """Add base dX and the LoRA dX term, rounding once after a wide add.

    For bf16 activations the LoRA operands are fp32, so this adds in fp32
    and rounds once.  That is wider than PEFT's backward, which casts the
    branch gradient to the input dtype before autograd adds it.  The LoRA
    product must not be rounded to ``grad_base.dtype`` before the addition:
    that loses a bf16 ulp and doubles it in the SwiGLU backward (#2187).
    """
    import torch

    wide = torch.promote_types(
        grad_base.dtype, torch.promote_types(grad_h.dtype, lora_a.dtype)
    )
    summed = grad_base.to(wide) + torch.matmul(grad_h.to(wide), lora_a.to(wide))
    return summed.to(grad_base.dtype)


__all__ = ["patch_fast_lora_mlp", "unpatch_fast_lora_mlp"]


def _amp_backward(
    ctx: Any, grad_y: Any, x: Any, weights: Any, g: Any, u: Any, adapters: Any, h_gu: Any,
    metas: Any, parts: Any, has: Any, scalings: Any,
) -> tuple[Any, ...]:
    """Backward of the autocast forward: separate GEMMs, each cast like PEFT's."""
    import torch

    wg, wu, wd = weights
    ag, bgl, au, bul, ad, bdl = adapters
    has_g, has_u, has_d = has
    sg, su, sd = scalings
    dtype = ctx.amp_dtype

    silu_g = torch.nn.functional.silu(g)
    m = silu_g * u
    grad_ad = grad_bdl = None
    grad_m = _amp_base_backward(m, wd, grad_y, dtype, metas[2], parts[2])
    if has_d:
        with torch.autocast(x.device.type, enabled=False):
            hd = torch.matmul(m.to(dtype), ad.to(dtype).t())
        grad_ad, grad_bdl, adapter_dm = _amp_adapter_backward(
            m, ad, bdl, hd, grad_y, sd, dtype, True
        )
        grad_m = adapter_dm + grad_m
    grad_u = grad_m * silu_g
    grad_g = torch.ops.aten.silu_backward.default(grad_m * u, g)

    grad_as, grad_bs, adapter_dx = [None] * 2, [None] * 2, [None] * 2
    cursor = 0
    for i, (present, a, b, grad, scale, rank) in enumerate((
        (has_g, ag, bgl, grad_g, sg, ctx.gu_ranks[0]),
        (has_u, au, bul, grad_u, su, ctx.gu_ranks[1]),
    )):
        if present:
            hidden = h_gu[..., cursor : cursor + rank].contiguous()
            cursor += rank
            grad_as[i], grad_bs[i], adapter_dx[i] = _amp_adapter_backward(
                x, a, b, hidden, grad, scale, dtype, ctx.needs_input_grad[0]
            )
    grad_x: Any = None
    if ctx.needs_input_grad[0]:
        for i, grad, weight, meta, qparts in (
            (1, grad_u, wu, metas[1], parts[1]), (0, grad_g, wg, metas[0], parts[0]),
        ):
            terms: list[Any] = []
            if adapter_dx[i] is not None:
                terms.append(adapter_dx[i])
            terms.append(_amp_base_backward(x, weight, grad, dtype, meta, qparts))
            for term in terms:
                term = term.to(ctx.amp_input_dtype)
                grad_x = term if grad_x is None else grad_x + term
        grad_x = grad_x.to(x.dtype)
    return (
        grad_x, None, None, None, None, None, None,
        grad_as[0], grad_bs[0], grad_as[1], grad_bs[1], grad_ad, grad_bdl,
        None, None, None, None, None, None,
        *([None] * ctx.qparts_len),
    )


def _mlp_function() -> Any:
    global _FUNCTION
    if _FUNCTION is not None:
        return _FUNCTION

    import torch
    import torch.nn.functional as functional

    class _FastLoraSwiGLU(torch.autograd.Function):
        """Fused SwiGLU LoRA block with PEFT's dtype boundary.

        Forward: each 4-bit base matmul runs in its own compute dtype, then
        returns to the input dtype before the LoRA branch and SiLU. Backward:
        the base ``dX`` terms run in the compute dtype, as bitsandbytes'
        ``MatMul4Bit.backward`` does, then return to the input dtype for the
        LoRA add and SwiGLU math.
        """

        @staticmethod
        def forward(
            ctx, x, wg, bg, wu, bu, wd, bd,
            ag, bgl, au, bul, ad, bdl,
            sg, su, sd, qg_meta, qu_meta, qd_meta, *qparts,
        ):
            metas = (qg_meta, qu_meta, qd_meta)
            ctx.amp_dtype = _projection_autocast_dtype(x)
            ctx.amp_input_dtype = (
                x.dtype if any(meta is not None for meta in metas)
                else _amp_input_accumulation_dtype(x, (ag, au), ctx.amp_dtype)
            )
            amp = ctx.amp_dtype is not None
            counts = [0 if meta is None else int(meta["_count"]) for meta in metas]
            starts = (0, counts[0], counts[0] + counts[1])
            qlists = [
                list(qparts[starts[i] : starts[i] + counts[i]]) for i in range(3)
            ]

            # Match PEFT's dtype boundary: each 4-bit base matmul runs in its
            # own bitsandbytes compute dtype, while a dense sibling stays in
            # x.dtype. The base result returns to x.dtype before the LoRA
            # branch (and the SwiGLU activations) run. Casting the whole block
            # to the compute dtype first rounds the LoRA input (#792).
            g_dtype = _projection_compute_dtype(qg_meta, x.dtype)
            u_dtype = _projection_compute_dtype(qu_meta, x.dtype)
            g_x = x if x.dtype == g_dtype else x.to(g_dtype)
            u_x = x if x.dtype == u_dtype else x.to(u_dtype)
            dense_g = _dense_weight(wg, qg_meta, qlists[0], g_dtype)
            dense_u = _dense_weight(wu, qu_meta, qlists[1], u_dtype)
            base_g = functional.linear(
                g_x, dense_g,
                _as_dtype(bg, g_dtype) if bg is not None else None,
            )
            base_u = functional.linear(
                u_x, dense_u,
                _as_dtype(bu, u_dtype) if bu is not None else None,
            )
            g = (
                base_g.to(x.dtype)
                if qg_meta is not None or g_x is not x
                else base_g
            )
            u = (
                base_u.to(x.dtype)
                if qu_meta is not None or u_x is not x
                else base_u
            )
            del g_x, u_x, base_g, base_u, dense_g, dense_u

            has_g, has_u, has_d = ag.numel() != 0, au.numel() != 0, ad.numel() != 0
            gu_parts = []
            if has_g:
                gu_parts.append(ag)
            if has_u:
                gu_parts.append(au)
            if gu_parts:
                # #837's advertised fusion: gate/up LoRA A projections share X,
                # so concatenate A and perform one GEMM, then split by rank.
                if amp:
                    # PEFT casts and multiplies each projection on its own.
                    h_gu = torch.cat([
                        functional.linear(_as_dtype(x, a.dtype), a) for a in gu_parts
                    ], dim=-1)
                else:
                    a_gu = torch.cat(gu_parts, dim=0)
                    h_gu = functional.linear(_as_dtype(x, a_gu.dtype), a_gu)
                cursor = 0
                if has_g:
                    rank = ag.shape[0]
                    hg = h_gu[..., cursor : cursor + rank]
                    g = (_peft_ordered_lora_add if amp else _scaled_lora_add)(g, hg, bgl, sg)
                    cursor += rank
                if has_u:
                    rank = au.shape[0]
                    hu = h_gu[..., cursor : cursor + rank]
                    u = (_peft_ordered_lora_add if amp else _scaled_lora_add)(u, hu, bul, su)
            else:
                h_gu = x.new_empty((*x.shape[:-1], 0))

            m = functional.silu(g) * u
            down_dtype = _projection_compute_dtype(qd_meta, m.dtype)
            base_m = m if m.dtype == down_dtype else m.to(down_dtype)
            dense_d = _dense_weight(wd, qd_meta, qlists[2], down_dtype)
            base_y = functional.linear(
                base_m, dense_d,
                _as_dtype(bd, down_dtype) if bd is not None else None,
            )
            y = (
                base_y.to(x.dtype)
                if qd_meta is not None or base_m is not m
                else base_y
            )
            del base_m, base_y, dense_d
            if has_d:
                hd = functional.linear(_as_dtype(m, ad.dtype), ad)
                y = (_peft_ordered_lora_add if amp else _scaled_lora_add)(y, hd, bdl, sd)

            ctx.has_adapters = (has_g, has_u, has_d)
            ctx.gu_ranks = (ag.shape[0] if has_g else 0, au.shape[0] if has_u else 0)
            ctx.scalings = (float(sg), float(su), float(sd))
            ctx.qmetas = metas
            ctx.qcounts = counts
            ctx.qparts_len = len(qparts)
            ctx.save_for_backward(
                x, wg, wu, wd, g, u, ag, bgl, au, bul, ad, bdl, h_gu, *qparts
            )
            return y

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, grad_y):
            saved = ctx.saved_tensors
            x, wg, wu, wd, g, u, ag, bgl, au, bul, ad, bdl, h_gu = saved[:13]
            qparts = list(saved[13:])
            qg_meta, qu_meta, qd_meta = ctx.qmetas
            cg, cu, cd = ctx.qcounts
            qg = qparts[:cg]
            qu = qparts[cg : cg + cu]
            qd = qparts[cg + cu : cg + cu + cd]
            has_g, has_u, has_d = ctx.has_adapters
            sg, su, sd = ctx.scalings

            if ctx.amp_dtype is not None:
                return _amp_backward(
                    ctx, grad_y, x, (wg, wu, wd), g, u, (ag, bgl, au, bul, ad, bdl), h_gu,
                    (qg_meta, qu_meta, qd_meta), (qg, qu, qd), (has_g, has_u, has_d),
                    (sg, su, sd),
                )

            silu_g = torch.nn.functional.silu(g)
            m = silu_g * u
            grad_ad = grad_bdl = None

            # As in PEFT's Linear4bit path, only the base dX term runs in
            # the compute dtype; the grad that reaches the LoRA branch and the
            # SwiGLU backward stays in the input dtype.
            down_dtype = _projection_compute_dtype(qd_meta, grad_y.dtype)
            dense_d = _dense_weight(wd, qd_meta, qd, down_dtype)
            grad_m = torch.matmul(_as_dtype(grad_y, down_dtype), dense_d)
            grad_m = _as_dtype(grad_m, grad_y.dtype)
            del dense_d
            if has_d:
                hd = torch.matmul(_as_dtype(m, ad.dtype), ad.t())
                grad_bdl = _flatten(_as_dtype(grad_y, hd.dtype)).t() @ _flatten(hd) * sd
                grad_hd = torch.matmul(_as_dtype(grad_y, bdl.dtype), bdl) * sd
                grad_ad = _flatten(grad_hd).t() @ _as_dtype(_flatten(m), grad_hd.dtype)
                # Round once after a wide add; see _lora_dx_add and #2187.
                grad_m = _lora_dx_add(grad_m, grad_hd, ad)

            grad_u = grad_m * silu_g
            # Match autograd's opmath rule for SiLU backward: bf16/fp16
            # elementwise arithmetic runs in fp32 and rounds once.  Evaluating
            # ``1 + g * (1 - sigmoid(g))`` in bf16 magnifies cancellation near
            # the derivative's zero and can dominate the NF4 error budget.
            opmath = torch.promote_types(g.dtype, torch.float32)
            g_hi = g.to(opmath)
            sig = torch.sigmoid(g_hi)
            grad_g = (
                grad_m.to(opmath)
                * u.to(opmath)
                * sig
                * (1 + g_hi * (1 - sig))
            ).to(g.dtype)

            grad_x = None
            if ctx.needs_input_grad[0]:
                g_dtype = _projection_compute_dtype(qg_meta, grad_g.dtype)
                dense_g = _dense_weight(wg, qg_meta, qg, g_dtype)
                grad_x = torch.matmul(_as_dtype(grad_g, g_dtype), dense_g)
                grad_x = _as_dtype(grad_x, grad_g.dtype)
                del dense_g
                u_dtype = _projection_compute_dtype(qu_meta, grad_u.dtype)
                dense_u = _dense_weight(wu, qu_meta, qu, u_dtype)
                grad_u_base = torch.matmul(_as_dtype(grad_u, u_dtype), dense_u)
                grad_x = torch.add(grad_x, _as_dtype(grad_u_base, grad_u.dtype))
                del dense_u, grad_u_base

            grad_ag = grad_bgl = grad_au = grad_bul = None
            dh_parts = []
            a_parts = []
            cursor = 0
            if has_g:
                rank = ctx.gu_ranks[0]
                hg = h_gu[..., cursor : cursor + rank]
                grad_bgl = _flatten(_as_dtype(grad_g, hg.dtype)).t() @ _flatten(hg) * sg
                grad_hg = torch.matmul(_as_dtype(grad_g, bgl.dtype), bgl) * sg
                dh_parts.append(grad_hg)
                a_parts.append(ag)
                cursor += rank
            if has_u:
                rank = ctx.gu_ranks[1]
                hu = h_gu[..., cursor : cursor + rank]
                grad_bul = _flatten(_as_dtype(grad_u, hu.dtype)).t() @ _flatten(hu) * su
                grad_hu = torch.matmul(_as_dtype(grad_u, bul.dtype), bul) * su
                dh_parts.append(grad_hu)
                a_parts.append(au)

            if dh_parts:
                # One dA GEMM for the gate/up pair, mirroring the one forward
                # X @ A_gu^T GEMM above; split the concatenated result by rank.
                dh_gu = dh_parts[0] if len(dh_parts) == 1 else torch.cat(dh_parts, dim=-1)
                a_gu = a_parts[0] if len(a_parts) == 1 else torch.cat(a_parts, dim=0)
                grad_a_gu = _flatten(dh_gu).t() @ _as_dtype(_flatten(x), dh_gu.dtype)
                if grad_x is not None:
                    grad_x = torch.add(
                        grad_x,
                        torch.matmul(
                            _as_dtype(dh_gu, grad_x.dtype),
                            _as_dtype(a_gu, grad_x.dtype),
                        ),
                    )
                cursor = 0
                if has_g:
                    rank = ctx.gu_ranks[0]
                    grad_ag = grad_a_gu[cursor : cursor + rank]
                    cursor += rank
                if has_u:
                    rank = ctx.gu_ranks[1]
                    grad_au = grad_a_gu[cursor : cursor + rank]

            result = [
                grad_x,
                None, None, None, None, None, None,
                grad_ag, grad_bgl, grad_au, grad_bul, grad_ad, grad_bdl,
                None, None, None, None, None, None,
            ]
            result.extend([None] * ctx.qparts_len)
            return tuple(result)

    _FUNCTION = _FastLoraSwiGLU
    return _FUNCTION


def _make_mlp_forward(original_forward: Any) -> Any:
    fast = _mlp_function()

    def _forward(self, x, *args, **kwargs):
        if args or kwargs:
            return original_forward(x, *args, **kwargs)
        states = [
            _projection_state(getattr(self, name), x, allow_unadapted=True)
            for name in ("gate_proj", "up_proj", "down_proj")
        ]
        if any(state is None for state in states):
            return original_forward(x)
        if _nf4_autocast_requires_fallback(x, states):
            return original_forward(x)
        # Concatenating A matrices promotes their dtype, while PEFT casts each
        # projection's input on its own. Mixed adapter dtypes stay on PEFT.
        adapter_dtypes = {
            tensor.dtype
            for state in states
            for tensor in (state.lora_a, state.lora_b)
            if tensor.numel()
        }
        if len(adapter_dtypes) > 1:
            return original_forward(x)
        gate, up, down = states
        compute_dtypes = {
            state.compute_dtype for state in states if state.compute_dtype is not None
        }
        if len(compute_dtypes) > 1:
            return original_forward(x)

        qparts = [*gate.qparts, *up.qparts, *down.qparts]
        out = fast.apply(
            x,
            gate.weight, gate.bias, up.weight, up.bias, down.weight, down.bias,
            gate.lora_a, gate.lora_b, up.lora_a, up.lora_b, down.lora_a, down.lora_b,
            gate.scaling, up.scaling, down.scaling,
            gate.qmeta, up.qmeta, down.qmeta,
            *qparts,
        )
        return out

    setattr(_forward, _FORWARD_OWNER_MARKER, _OWNER)
    return _forward


def _module_uses_silu(module: Any) -> bool:
    act_fn = getattr(module, "act_fn", None)
    if act_fn is None:
        return False
    name = (getattr(act_fn, "__name__", "") or type(act_fn).__name__).lower()
    return "silu" in name or "swish" in name


def _looks_like_moe_expert(path: str, module: Any) -> bool:
    parts = path.lower().split(".")
    cls = type(module).__name__.lower()
    return (
        any(part == "experts" or part.startswith("expert") for part in parts)
        or "moe" in cls
        or "expert" in cls
        or "blocksparse" in cls
    )


def patch_fast_lora_mlp(model: Any) -> int:
    """Patch supported dense SiLU MLP blocks and return the number patched."""
    hidden_act = str(getattr(getattr(model, "config", None), "hidden_act", "")).lower()
    if hidden_act not in {"silu", "swish"}:
        logger.info(
            "Fast-LoRA MLP skipped: hidden_act=%r is not SiLU/swish", hidden_act or None
        )
        return 0

    patched = 0
    for path, module in model.named_modules():
        if getattr(module, _PATCH_MARKER, False):
            continue
        if _looks_like_moe_expert(path, module):
            continue
        if not all(
            hasattr(module, name) for name in ("gate_proj", "up_proj", "down_proj")
        ):
            continue
        if not _module_uses_silu(module):
            continue
        if not any(
            hasattr(getattr(module, name), "lora_A")
            for name in ("gate_proj", "up_proj", "down_proj")
        ):
            continue
        projections = [
            getattr(module, name) for name in ("gate_proj", "up_proj", "down_proj")
        ]
        if any(hasattr(proj, "modules_to_save") for proj in projections):
            continue
        if any(
            hasattr(proj, "lora_A") and not _is_supported_lora_projection(proj)
            for proj in projections
        ):
            continue
        if any(getattr(proj, _GROUP_PATCH_OWNER_MARKER, None) is not None for proj in projections):
            continue
        for proj in projections:
            _release_single_projection(proj)
            setattr(proj, _GROUP_PATCH_OWNER_MARKER, _OWNER)
        setattr(module, _ORIGINAL_FORWARD_MARKER, module.forward)
        setattr(module, _HAD_INSTANCE_FORWARD_MARKER, "forward" in vars(module))
        setattr(module, _PATCH_MARKER, True)
        module.forward = types.MethodType(_make_mlp_forward(module.forward), module)
        patched += 1
    return patched


def unpatch_fast_lora_mlp(model: Any) -> int:
    """Restore original MLP forwards. Returns the number restored."""
    restored = 0
    for module in model.modules():
        original = getattr(module, _ORIGINAL_FORWARD_MARKER, None)
        if original is None or not getattr(module, _PATCH_MARKER, False):
            continue
        # A forward someone else installed over this kernel's is left in place.
        if getattr(module.forward, _FORWARD_OWNER_MARKER, None) == _OWNER:
            if getattr(module, _HAD_INSTANCE_FORWARD_MARKER, False):
                module.forward = original
            else:
                del module.forward
        delattr(module, _ORIGINAL_FORWARD_MARKER)
        delattr(module, _HAD_INSTANCE_FORWARD_MARKER)
        delattr(module, _PATCH_MARKER)
        for name in ("gate_proj", "up_proj", "down_proj"):
            proj = getattr(module, name)
            if getattr(proj, _GROUP_PATCH_OWNER_MARKER, None) == _OWNER:
                delattr(proj, _GROUP_PATCH_OWNER_MARKER)
        restored += 1
    return restored
