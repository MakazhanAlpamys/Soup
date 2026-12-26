# SPDX-License-Identifier: Apache-2.0
#
# Origin: Soup Kernel Challenge (Decentrathon 6.0), the submission of team Luck
# (BAITC-Hacks/hack-e79529fc-luck@b3f1225f); the int8 gate/up packs follow ideas seen in the
# solutions of teams Null Pointers, 21, DarkDaur and OrbiTeam.
# Modified for Soup: only the NF4 decode lines of ``nf4.py`` are the team's; the int8 rows, the
# exact columns, the input quantiser and the sum are new.
# ruff: noqa: N803, N806  (Triton's constexpr arguments are upper case by convention)
"""The GPU side of the int8 gate / up forward (``int8forward.py`` holds the arithmetic).

``x @ W.T`` contracts over W's columns, so W is decoded from NF4 to int8 in its own [N_out, K_in]
layout: ``torch._int_mm(x8, w8.t())`` ran 3 times as fast on it as on the transposed copy. The exact
columns are decoded from NF4 for each use, so they take no memory between steps.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from .. import int8forward
from .nf4 import _TL_DTYPE


@triton.jit
def kz_nf4_int8_rows_kernel(packed_ptr, qscale_ptr, scale2_ptr, offset_ptr, code2_ptr, nf4_ptr,
                            inv_ptr, keep_ptr, out_ptr, first_byte, n_rows, n_cols: tl.constexpr,
                            BR: tl.constexpr, BC: tl.constexpr, GROUP: tl.constexpr,
                            ROUND: tl.constexpr):
    r = tl.program_id(0) * BR + tl.arange(0, BR)
    hb = tl.program_id(1) * (BC // 2) + tl.arange(0, BC // 2)
    ok = (r[:, None] < n_rows) & (hb[None, :] < n_cols // 2)
    at = first_byte + r[:, None].to(tl.int64) * (n_cols // 2) + hb[None, :]
    byte = tl.load(packed_ptr + at, mask=ok, other=0).to(tl.int32)
    block = at // 32
    q = tl.load(qscale_ptr + block, mask=ok, other=0).to(tl.int32)
    group = block // GROUP
    scale = libdevice.add_rn(
        libdevice.mul_rn(tl.load(code2_ptr + q, mask=ok, other=0.0),
                         tl.load(scale2_ptr + group, mask=ok, other=0.0)),
        tl.load(offset_ptr + group, mask=ok, other=0.0))
    high = (tl.load(nf4_ptr + (byte >> 4)) * scale).to(ROUND).to(tl.float32)
    low = (tl.load(nf4_ptr + (byte & 15)) * scale).to(ROUND).to(tl.float32)
    w = tl.join(high, low).reshape(BR, BC)
    c = tl.program_id(1) * BC + tl.arange(0, BC)
    c_ok = c < n_cols
    inv = tl.load(inv_ptr + r, mask=r < n_rows, other=0.0)[:, None]
    w8 = libdevice.rint(w * inv * tl.load(keep_ptr + c, mask=c_ok, other=0.0)[None, :])
    w8 = tl.minimum(tl.maximum(w8, -127.0), 127.0).to(tl.int8)
    tl.store(out_ptr + r[:, None].to(tl.int64) * n_cols + c[None, :], w8,
             mask=(r[:, None] < n_rows) & c_ok[None, :])


@triton.jit
def kz_nf4_columns_kernel(packed_ptr, qscale_ptr, scale2_ptr, offset_ptr, code2_ptr, nf4_ptr,
                          cols_ptr, out_ptr, first_byte, n_rows, n_cols: tl.constexpr,
                          K: tl.constexpr, BR: tl.constexpr, GROUP: tl.constexpr):
    # the K columns cols of W (rows of n_cols NF4 weights) in the compute dtype: out [n_rows, K]
    r = tl.program_id(0) * BR + tl.arange(0, BR)
    k = tl.arange(0, K)
    ok = (r < n_rows)[:, None]
    col = tl.load(cols_ptr + k).to(tl.int64)
    at = first_byte + r[:, None].to(tl.int64) * (n_cols // 2) + (col // 2)[None, :]
    byte = tl.load(packed_ptr + at, mask=ok, other=0).to(tl.int32)
    block = at // 32
    q = tl.load(qscale_ptr + block, mask=ok, other=0).to(tl.int32)
    group = block // GROUP
    scale = libdevice.add_rn(
        libdevice.mul_rn(tl.load(code2_ptr + q, mask=ok, other=0.0),
                         tl.load(scale2_ptr + group, mask=ok, other=0.0)),
        tl.load(offset_ptr + group, mask=ok, other=0.0))
    code = tl.where((col % 2 == 0)[None, :], byte >> 4, byte & 15)
    w = tl.load(nf4_ptr + code) * scale
    tl.store(out_ptr + r[:, None].to(tl.int64) * K + k[None, :],
             w.to(out_ptr.dtype.element_ty), mask=ok)


@triton.jit
def kz_quant_rows_keep_kernel(x_ptr, q_ptr, s_ptr, keep_ptr, n: tl.constexpr, BLOCK: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    o = tl.arange(0, BLOCK)
    ok = o < n
    v = tl.load(x_ptr + r * n + o, mask=ok, other=0.0).to(tl.float32) * \
        tl.load(keep_ptr + o, mask=ok, other=0.0)
    s = tl.maximum(tl.max(tl.abs(v), axis=0), 1e-12) / 127.0
    tl.store(s_ptr + r, s)
    tl.store(q_ptr + r * n + o, libdevice.rint(v / s).to(tl.int8), mask=ok)


@triton.jit
def kz_int32_add_kernel(z_ptr, srow_ptr, scol_ptr, y_ptr, n: tl.constexpr, BLOCK: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    o = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    ok = o < n
    v = tl.load(z_ptr + r * n + o, mask=ok, other=0).to(tl.float32) * \
        (tl.load(srow_ptr + r) * tl.load(scol_ptr + o, mask=ok, other=0.0))
    v += tl.load(y_ptr + r * n + o, mask=ok, other=0.0).to(tl.float32)
    tl.store(y_ptr + r * n + o, v.to(y_ptr.dtype.element_ty), mask=ok)


class Plan:
    """What one layer's int8 forward needs: its exact columns and both weights' row scales. Made
    from the layer's first batch, kept for the run."""

    def __init__(self, layer, x):
        self.top = int8forward.exact_columns(x)
        self.keep = int8forward.keep_mask(self.top, x.shape[1])
        self.scale, self.inv = {}, {}
        for index in (4, 5):
            (weight,) = layer.pack.dequant(index, index + 1)
            self.scale[index] = int8forward.row_scales(weight)
            self.inv[index] = 1.0 / self.scale[index]
            del weight


def quant_input(layer, x):
    """The int8 input of the layer's gate and up products (one quantisation for both)."""
    plan = getattr(layer, "int8_fwd", None)
    if plan is None:
        plan = layer.int8_fwd = Plan(layer, x)
    return (plan, *_quant_rows(x, plan.keep), x[:, plan.top])


def _quant_rows(x, keep):
    rows, n = x.shape
    q = torch.empty(rows, n, dtype=torch.int8, device=x.device)
    s = torch.empty(rows, dtype=torch.float32, device=x.device)
    kz_quant_rows_keep_kernel[(rows,)](x, q, s, keep, n, BLOCK=triton.next_power_of_2(n))
    return q, s


def _int8_rows(pack, plan, index):
    n_rows, n_cols = pack.shapes[index]
    w8 = torch.empty(n_rows, n_cols, dtype=torch.int8, device=pack.scale2.device)
    kz_nf4_int8_rows_kernel[(triton.cdiv(n_rows, 64), triton.cdiv(n_cols, 64))](
        pack.packed, pack.qscale, pack.scale2, pack.offset, pack.code2, pack.nf4, plan.inv[index],
        plan.keep, w8, pack.byte_start[index], n_rows, n_cols, BR=64, BC=64, GROUP=256,
        ROUND=_TL_DTYPE[pack.dtype])
    return w8


def _exact_columns(pack, plan, index, dtype):
    n_rows, n_cols = pack.shapes[index]
    k = plan.top.numel()
    out = torch.empty(n_rows, k, dtype=dtype, device=pack.scale2.device)
    kz_nf4_columns_kernel[(triton.cdiv(n_rows, 64),)](
        pack.packed, pack.qscale, pack.scale2, pack.offset, pack.code2, pack.nf4, plan.top, out,
        pack.byte_start[index], n_rows, n_cols, K=k, BR=64, GROUP=256)
    return out


def product(layer, index, qx):
    """``x @ W.T`` of the layer's gate (4) or up (5) weight, in the compute dtype."""
    plan, q, s, x_exact = qx
    n_rows = layer.pack.shapes[index][0]
    z = torch._int_mm(q, _int8_rows(layer.pack, plan, index).t())
    out = x_exact @ _exact_columns(layer.pack, plan, index, layer.dt).t()
    kz_int32_add_kernel[(q.shape[0], triton.cdiv(n_rows, 1024))](
        z, s, plan.scale[index], out, n_rows, BLOCK=1024)
    return out


@torch.no_grad()
def kernel_problem(layer, dtype):
    """A start-up check on the layer's own gate weight: the decoded int8 rows and exact columns
    must equal the decoded weight's, and the product the plain-torch arithmetic's. Returns the
    problem or ``None``."""
    pack = layer.pack
    hidden = pack.shapes[4][1]
    gen = torch.Generator(device=pack.scale2.device)
    gen.manual_seed(1234)
    x = torch.randn(32, hidden, generator=gen, device=pack.scale2.device)
    x[:, ::hidden // int8forward.COLUMNS] *= 20.0
    x = x.to(dtype)
    plan = Plan(layer, x)
    (weight,) = pack.dequant(4, 5)
    want = int8forward.quantize_weight(weight, plan.scale[4], plan.keep)
    name = "the int8 forward kernel self-test failed: "
    if not torch.equal(_int8_rows(pack, plan, 4), want):
        return name + "the int8 rows differ from the decoded weight"
    if not torch.equal(_exact_columns(pack, plan, 4, dtype), weight[:, plan.top]):
        return name + "the exact columns differ from the decoded weight"
    del want
    out = product(layer, 4, (plan, *_quant_rows(x, plan.keep), x[:, plan.top])).float()
    scale = plan.scale[4]
    q, s = int8forward.quantize_input(x, plan.keep)
    w8 = int8forward.quantize_weight(weight, scale, plan.keep)
    ref = torch._int_mm(q, w8.t()).float() * (s[:, None] * scale[None, :])
    ref += (x[:, plan.top] @ weight[:, plan.top].t()).float()
    error = float((out - ref).norm() / ref.norm().clamp_min(1e-30))
    if not error < 5e-3:
        return name + f"the product is off by {error:.4f}"
    return None
