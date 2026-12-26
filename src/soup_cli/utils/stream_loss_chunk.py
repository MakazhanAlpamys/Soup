"""The output head and the causal-LM loss in token chunks (#1693).

Layer streaming bounds the weights. What still grows with ``batch x seq`` is
the output head plus the loss: the head builds a ``[batch, seq, vocab]`` logits
tensor and ``ForCausalLMLoss`` upcasts it to fp32 and keeps two more buffers of
that shape at the backward peak. With a 128 256-token vocabulary that is
0.92 GB at 512 tokens and 3.68 GB at 2048, whatever the model's size.

Here the head and the loss run ``chunk`` positions at a time. Each chunk runs
the head, takes the cross-entropy sum, takes the gradient on its own slice of
the hidden states and drops its logits; the slices fill one ``[batch, seq,
hidden]`` tensor that the backward pass hands on. An FP16 projection is
recomputed in backward so AMP scales the gradient before it rounds to FP16.
No graph over the logits outlives its chunk, so the logits term is
``vocab x chunk x batch`` and no longer depends on the sequence length.

The per-token terms are the ones ``ForCausalLMLoss`` computes. What differs is
the order of the final sum and the shape of each matmul, so the loss and the
gradients agree with the unchunked step to rounding, not bit for bit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional

IGNORE_INDEX = -100

#: Positions the pre-flight charges for the logits of a Cut Cross-Entropy step. The kernel
#: never builds the logits; one chunk's worth keeps the forecast conservative.
CCE_CHARGE_CHUNK = 256

#: The two losses the hook can run: ``chunked`` (``training.stream_loss_chunk``) and ``cce``
#: (``training.use_cut_ce`` under ``stream_layers``).
IMPL_CHUNKED = "chunked"
IMPL_CCE = "cce"


@dataclass(frozen=True)
class ChunkedStep:
    """What a labelled forward leaves for the trainer's metrics.

    TRL's ``SFTTrainer`` reads ``outputs.logits`` for its ``entropy`` and
    ``mean_token_accuracy`` columns, and the rewind log for its per-row
    losses; a chunked step has no logits to give them.
    """

    token_entropy: Any  # [batch, seq], the entropy of each position's distribution
    token_loss: Any  # [batch, seq] float32, each labelled position's cross-entropy
    correct: Any  # labelled positions whose argmax is the label
    labelled: Any  # positions with a label


def shift_for_next_token(labels: Any, ignore_index: int = IGNORE_INDEX) -> Any:
    """``labels`` moved one position left, as ``ForCausalLMLoss`` does: position
    ``t`` is scored against token ``t + 1`` and the last position against
    nothing."""
    from torch.nn import functional

    return functional.pad(labels, (0, 1), value=ignore_index)[..., 1:]


def _chunk_cross_entropy(logits: Any, target: Any, ignore_index: int):
    from torch.nn import functional

    # ForCausalLMLoss upcasts the logits before cross-entropy.
    wide = logits.float()
    return functional.cross_entropy(
        wide.view(-1, wide.shape[-1]),
        target.reshape(-1),
        ignore_index=ignore_index,
        reduction="sum",
    )


def _chunk_terms(logits: Any, target: Any, ignore_index: int):
    """One chunk: the cross-entropy sum, and what the metrics need, the latter
    without gradients."""
    import torch
    from torch.nn import functional

    with torch.no_grad():
        # In the head's own dtype, as TRL's `entropy_from_logits` reads them.
        log_probs = functional.log_softmax(logits, dim=-1)
        entropy = -(torch.exp(log_probs) * log_probs).sum(-1)
        labelled = target != ignore_index
        correct = ((logits.argmax(dim=-1) == target) & labelled).sum()
        # Also in the head's dtype and only then cast, as `row_losses` does.
        at_label = log_probs.gather(-1, target.clamp(min=0).unsqueeze(-1)).squeeze(-1)
        token_loss = (-at_label).float() * labelled
        # Gone before the fp32 copy below is made, so the two do not add up.
        del log_probs
    return _chunk_cross_entropy(logits, target, ignore_index), entropy, token_loss, correct


def _chunked_function():
    import torch

    class _ChunkedHeadLoss(torch.autograd.Function):
        """Take hidden-state gradients in forward except for FP16 projections."""

        @staticmethod
        def forward(ctx, hidden, head, target, chunk, denominator, ignore_index, with_grad):
            grad = None
            deferred_starts = []
            total = torch.zeros((), dtype=torch.float32, device=hidden.device)
            entropies, losses = [], []
            correct = torch.zeros((), dtype=torch.long, device=hidden.device)
            for start in range(0, hidden.shape[1], chunk):
                stop = start + chunk
                piece = hidden[:, start:stop].detach().requires_grad_(with_grad)
                labels = target[:, start:stop]
                with torch.set_grad_enabled(with_grad):
                    logits = head(piece)
                    defer_gradient = with_grad and logits.dtype == torch.float16
                    if defer_gradient:
                        deferred_starts.append(start)
                        logits = logits.detach()
                    part, entropy, token_loss, hits = _chunk_terms(logits, labels, ignore_index)
                    if with_grad and not defer_gradient:
                        # Divide before the VJP to match the unchunked loss's per-token rounding.
                        (piece_grad,) = torch.autograd.grad(part / denominator, piece)
                        if grad is None:
                            grad = torch.zeros_like(hidden)
                        grad[:, start:stop] = piece_grad
                del logits
                total = total + part.detach()
                del part
                entropies.append(entropy)
                losses.append(token_loss)
                correct = correct + hits
            if entropies:
                token_entropy = torch.cat(entropies, dim=1)
                token_loss = torch.cat(losses, dim=1)
            else:
                token_entropy = hidden.new_empty(target.shape)
                token_loss = total.new_empty(target.shape)
            ctx.with_grad = with_grad
            ctx.deferred_starts = deferred_starts
            if deferred_starts:
                ctx.head = head
                ctx.chunk = chunk
                ctx.ignore_index = ignore_index
                ctx.device_type = hidden.device.type
                ctx.autocast_kwargs = {
                    "enabled": torch.is_autocast_enabled(ctx.device_type),
                    "dtype": torch.get_autocast_dtype(ctx.device_type),
                    "cache_enabled": torch.is_autocast_cache_enabled(),
                }
                tensor_denominator = denominator if torch.is_tensor(denominator) else None
                ctx.scalar_denominator = denominator if tensor_denominator is None else None
                ctx.save_for_backward(grad, hidden, target, tensor_denominator)
            elif with_grad:
                ctx.save_for_backward(grad if grad is not None else torch.zeros_like(hidden))
            ctx.mark_non_differentiable(token_entropy, token_loss, correct)
            return total / denominator, token_entropy, token_loss, correct

        @staticmethod
        def backward(ctx, grad_loss, _grad_entropy, _grad_token_loss, _grad_correct):
            if not ctx.with_grad:  # pragma: no cover — nothing asked for a gradient
                return (None,) * 7
            if not ctx.deferred_starts:
                (grad,) = ctx.saved_tensors
                return (grad * grad_loss, None, None, None, None, None, None)

            eager_grad, hidden, target, denominator = ctx.saved_tensors
            if denominator is None:
                denominator = ctx.scalar_denominator
            grad = torch.zeros_like(hidden) if eager_grad is None else eager_grad * grad_loss
            # Backward normally runs outside the forward's autocast region.
            with torch.enable_grad(), torch.autocast(ctx.device_type, **ctx.autocast_kwargs):
                for start in ctx.deferred_starts:
                    stop = start + ctx.chunk
                    piece = hidden[:, start:stop].detach().requires_grad_(True)
                    logits = ctx.head(piece)
                    part = _chunk_cross_entropy(logits, target[:, start:stop], ctx.ignore_index)
                    # Seed the VJP before the derivative crosses into FP16.
                    (piece_grad,) = torch.autograd.grad(part / denominator, piece, grad_loss)
                    grad[:, start:stop] = piece_grad
                    del logits, part
            return grad, None, None, None, None, None, None

    return _ChunkedHeadLoss


def chunked_causal_lm_loss(
    hidden: Any,
    head: Callable[[Any], Any],
    labels: Any,
    chunk: int,
    *,
    num_items_in_batch: Any = None,
    shift_labels: Any = None,
    ignore_index: int = IGNORE_INDEX,
) -> tuple[Any, ChunkedStep]:
    """``ForCausalLMLoss(head(hidden), labels)`` without the full logits.

    ``head`` maps ``[batch, n, hidden]`` to ``[batch, n, vocab]`` and must be
    frozen: the gradient is taken on the hidden states only. ``labels``,
    ``shift_labels`` and ``num_items_in_batch`` mean what they mean to
    ``ForCausalLMLoss``: the mean over the labelled positions, or the sum over
    ``num_items_in_batch`` when the trainer passes one.
    """
    import torch

    if isinstance(chunk, bool) or not isinstance(chunk, int) or chunk < 1:
        raise ValueError(f"chunk must be a positive integer, got {chunk!r}")
    target = shift_labels if shift_labels is not None else shift_for_next_token(
        labels, ignore_index
    )
    target = target.to(hidden.device)
    if target.shape != hidden.shape[:2]:
        raise ValueError(
            f"labels of shape {tuple(target.shape)} do not match hidden states of "
            f"shape {tuple(hidden.shape)}"
        )
    labelled = (target != ignore_index).sum()
    if num_items_in_batch is None:
        denominator = labelled
    elif torch.is_tensor(num_items_in_batch):
        denominator = num_items_in_batch.to(hidden.device)
    else:
        denominator = num_items_in_batch
    with_grad = torch.is_grad_enabled() and hidden.requires_grad
    loss, token_entropy, token_loss, correct = _chunked_function().apply(
        hidden, head, target, chunk, denominator, ignore_index, with_grad
    )
    step = ChunkedStep(
        token_entropy=token_entropy, token_loss=token_loss, correct=correct, labelled=labelled
    )
    return loss, step


def head_weight(head: Any) -> Any:
    """The output projection's weight, also when the head is a streamed large layer.

    A streamed ``lm_head`` (``StreamedLargeLayer``) holds no parameter of its own; its weight
    is a view of the shared device slot, which ``pool.wait(key)`` returns once the copy
    landed.
    """
    pool, key = getattr(head, "pool", None), getattr(head, "key", None)
    if pool is not None and key is not None:
        return pool.wait(key)
    return head.weight


def head_bias(head: Any) -> Any:
    """The output projection's bias, or None: under a streamed wrapper and a PEFT layer too."""
    inner = getattr(head, "inner", head)
    return getattr(getattr(inner, "base_layer", inner), "bias", None)


def cce_causal_lm_loss(
    hidden: Any,
    head: Any,
    labels: Any,
    num_items_in_batch: Any = None,
    *,
    shift_labels: Any = None,
) -> Any:
    """Causal-LM loss through Apple's Cut Cross-Entropy kernel (``cut_cross_entropy``).

    The same shift, ``-100`` ignore and normalisation as :func:`chunked_causal_lm_loss`; the
    logits are never materialised. The kernel's default gradient filtering is kept, so the
    gradient is the kernel's, not equal to the full-logits one to the last bit.
    """
    import torch
    from cut_cross_entropy import linear_cross_entropy

    weight = head_weight(head)
    target = shift_labels if shift_labels is not None else shift_for_next_token(labels)
    target = target.to(hidden.device)
    with torch.autocast(device_type=hidden.device.type, enabled=False):
        total = linear_cross_entropy(
            hidden.to(weight.dtype),
            weight,
            target,
            ignore_index=IGNORE_INDEX,
            reduction="sum",
        ).float()
    if num_items_in_batch is None:
        denominator = (target != IGNORE_INDEX).sum()
    else:
        denominator = num_items_in_batch
    if torch.is_tensor(denominator):
        denominator = denominator.to(total.device)
    return total / denominator


def stream_loss_impl(tcfg: Any) -> Optional[str]:
    """Which loss a streamed config selects for the hook, or None for the model's own.

    The schema refuses setting both fields, so at most one applies.
    """
    if tcfg is None or not getattr(tcfg, "stream_layers", False):
        return None
    if getattr(tcfg, "stream_loss_chunk", None) is not None:
        return IMPL_CHUNKED
    if getattr(tcfg, "use_cut_ce", False):
        return IMPL_CCE
    return None


class ChunkedHeadLoss:
    """A causal LM whose labelled forward runs its head and loss in chunks.

    The head wrapper of a streamed model never sees the labels, and a tied
    checkpoint has no streamed head at all, so the hook is on the causal-LM
    forward: with labels, the decoder runs as it always does, the head is held
    back, and the loss is built from the hidden states the head would have
    received. The output then carries the loss and no logits. A forward without
    labels (generation, ``predict``) is untouched.
    """

    def __init__(
        self, causal_lm: Any, chunk: Optional[int], impl: str = IMPL_CHUNKED
    ) -> None:
        if impl not in (IMPL_CHUNKED, IMPL_CCE):
            raise ValueError(f"impl must be {IMPL_CHUNKED!r} or {IMPL_CCE!r}, got {impl!r}")
        if impl == IMPL_CHUNKED and (
            isinstance(chunk, bool) or not isinstance(chunk, int) or chunk < 1
        ):
            raise ValueError(f"chunk must be a positive integer, got {chunk!r}")
        field = "training.stream_loss_chunk" if impl == IMPL_CHUNKED else "training.use_cut_ce"
        head = causal_lm.get_output_embeddings()
        if head is None:
            raise ValueError(
                f"{field} needs a model with an output head "
                f"(get_output_embeddings); {type(causal_lm).__name__} has none."
            )
        cap = getattr(getattr(causal_lm, "config", None), "final_logit_softcapping", None)
        if cap is not None:
            # Known before the first step; `_chunked_forward` checks any model.
            raise ValueError(
                f"{field} cannot be used with "
                f"{type(causal_lm).__name__}: it soft-caps its logits after the "
                f"output head (final_logit_softcapping={cap}), so the loss cannot be "
                f"rebuilt chunk by chunk from the head alone. Remove {field}."
            )
        trainable = [name for name, param in head.named_parameters() if param.requires_grad]
        if impl == IMPL_CCE:
            # The kernel reads the head's base ``weight`` and nothing else (for a streamed
            # head, the view in the shared slot), so any other trainable parameter on the
            # head module, an adapter above all, would get no gradient. A plain trainable
            # ``weight`` (a resident head fine-tuned in full) is what the kernel trains.
            streamed = getattr(head, "pool", None) is not None
            adapter = [
                name
                for name, param in head.named_parameters()
                if param.requires_grad and (streamed or name != "weight")
            ]
            if adapter:
                raise ValueError(
                    "training.use_cut_ce cannot train an adapter on the output head: the "
                    "kernel reads only the head's base weight, so these parameters would "
                    f"get no gradient: {', '.join(sorted(adapter))}. Remove the head from "
                    "the LoRA targets or set use_cut_ce=false."
                )
            if head_bias(head) is not None:
                # A frozen one passes the check above and would leave the loss silently wrong.
                raise ValueError(
                    "training.use_cut_ce cannot be used with "
                    f"{type(causal_lm).__name__}: its output head has a bias, and the streamed "
                    "kernel call reads only the head's weight. Set use_cut_ce=false."
                )
        if trainable and impl == IMPL_CHUNKED:
            raise ValueError(
                "training.stream_loss_chunk takes the gradient on the hidden states "
                "only, so the output head must be frozen; trainable: "
                f"{', '.join(sorted(trainable))}."
            )
        self.chunk = chunk
        self.impl = impl
        self._field = field
        self.last_step: Optional[ChunkedStep] = None
        self._causal_lm = causal_lm
        self._head = head
        self._head_forward = head.forward
        self._forward = causal_lm.forward
        self._held: Optional[tuple[Any, Any]] = None
        self._holding = False
        # A forward already set on the instance (accelerate's hooks do that)
        # is put back as it was found; a class's own is uncovered again.
        self._before = [(module, module.__dict__.get("forward")) for module in (head, causal_lm)]
        head.forward = self._head_or_hold
        causal_lm.forward = self._chunked_forward

    def remove(self) -> None:
        """Put both forwards back."""
        for module, forward in self._before:
            if forward is None:
                module.__dict__.pop("forward", None)
            else:
                module.forward = forward

    def take_step(self) -> Optional[ChunkedStep]:
        """The metrics of the last labelled forward, once."""
        step, self.last_step = self.last_step, None
        return step

    def _head_or_hold(self, hidden: Any, *args: Any, **kwargs: Any) -> Any:
        if not self._holding:
            return self._head_forward(hidden, *args, **kwargs)
        # Stands for the logits until the forward returns: no vocabulary axis,
        # so it costs nothing, and its identity says whether the model did
        # anything to "the logits" after the head.
        placeholder = hidden.new_empty((*hidden.shape[:-1], 0))
        self._held = (hidden, placeholder)
        return placeholder

    def _chunked_forward(self, *args: Any, **kwargs: Any) -> Any:
        labels = kwargs.pop("labels", None)
        if labels is None:
            return self._forward(*args, **kwargs)
        self._holding, self._held = True, None
        try:
            outputs = self._forward(*args, **kwargs)
        finally:
            self._holding = False
        held, self._held = self._held, None
        if held is None or getattr(outputs, "logits", None) is not held[1]:
            raise ValueError(
                f"{self._field} cannot be used with "
                f"{type(self._causal_lm).__name__}: its forward does not hand the "
                "output head's result back unchanged (for example a final logit "
                f"soft-cap), so the loss cannot be rebuilt chunk by chunk. Remove "
                f"{self._field}."
            )
        rest = {key: value for key, value in outputs.items() if key not in ("loss", "logits")}
        if self.impl == IMPL_CCE:
            # The kernel returns the loss and nothing else: no entropy or accuracy columns.
            self.last_step = None
            loss = cce_causal_lm_loss(
                held[0],
                self._head,
                labels,
                kwargs.get("num_items_in_batch"),
                shift_labels=kwargs.get("shift_labels"),
            )
            return type(outputs)(loss=loss, **rest)
        loss, self.last_step = chunked_causal_lm_loss(
            held[0],
            self._head_forward,
            labels,
            self.chunk,
            num_items_in_batch=kwargs.get("num_items_in_batch"),
            shift_labels=kwargs.get("shift_labels"),
        )
        return type(outputs)(loss=loss, **rest)


def causal_lm_of(model: Any) -> Any:
    """The causal LM under a PEFT wrapper, or ``model`` itself."""
    get_base_model = getattr(model, "get_base_model", None)
    return get_base_model() if callable(get_base_model) else model


# The trainer holds the hook under this name, and leaves the last labelled
# forward's `ChunkedStep` under the other for the rewind recorder above it.
HOOK_ATTR = "_soup_chunked_head_loss"
STEP_ATTR = "_soup_chunked_step"


def make_chunked_loss_trainer_class(base_cls: type) -> type:
    """``base_cls`` (TRL's ``SFTTrainer``) for a model that returns no logits.

    ``SFTTrainer.compute_loss`` computes ``entropy`` and
    ``mean_token_accuracy`` from ``outputs.logits`` and raises without them.
    This goes to transformers' own ``compute_loss`` instead and logs the same
    columns, by TRL's formulas, from what the chunk loop collected. A step that
    is not chunked (no hook, or no labels) takes ``base_cls``'s path untouched.
    """
    from transformers import Trainer

    class ChunkedLossTrainer(base_cls):  # type: ignore[misc, valid-type]
        def compute_loss(  # type: ignore[override]
            self,
            model: Any,
            inputs: Any,
            return_outputs: bool = False,
            num_items_in_batch: Any = None,
        ) -> Any:
            hook = getattr(self, HOOK_ATTR, None)
            if hook is None or "labels" not in inputs:
                return super().compute_loss(
                    model,
                    inputs,
                    return_outputs=return_outputs,
                    num_items_in_batch=num_items_in_batch,
                )
            mode = "train" if self.model.training else "eval"
            # As TRL's `compute_loss` does before it delegates.
            inputs.pop("_prediction_loss_only", None)
            inputs["use_cache"] = False
            loss, outputs = Trainer.compute_loss(
                self, model, inputs, return_outputs=True, num_items_in_batch=num_items_in_batch
            )
            step = hook.take_step()
            setattr(self, STEP_ATTR, step)
            if step is not None:
                _log_trl_metrics(self, mode, inputs, step)
            return (loss, outputs) if return_outputs else loss

    ChunkedLossTrainer.__name__ = f"ChunkedLoss{base_cls.__name__}"
    ChunkedLossTrainer.__qualname__ = ChunkedLossTrainer.__name__
    return ChunkedLossTrainer


def _log_trl_metrics(trainer: Any, mode: str, inputs: Any, step: ChunkedStep) -> None:
    """``entropy``, ``num_tokens`` and ``mean_token_accuracy`` as TRL logs them.

    A trl without the ``_metrics`` store logs none of the three; the run does
    not depend on them.
    """
    metrics = getattr(trainer, "_metrics", None)
    gather = getattr(getattr(trainer, "accelerator", None), "gather_for_metrics", None)
    if metrics is None or gather is None:
        return
    attention_mask = inputs.get("attention_mask")
    if attention_mask is not None:
        entropy = (step.token_entropy * attention_mask).sum() / attention_mask.sum()
        tokens = gather(attention_mask.sum()).sum().item()
    else:
        entropy = step.token_entropy.mean()
        tokens = None
    metrics[mode]["entropy"].append(gather(entropy).mean().item())
    if mode == "train" and tokens is not None and hasattr(trainer, "_total_train_tokens"):
        trainer._total_train_tokens += tokens
    if hasattr(trainer, "_total_train_tokens"):
        metrics[mode]["num_tokens"] = [trainer._total_train_tokens]
    labelled = gather(step.labelled).sum()
    accuracy = (gather(step.correct).sum() / labelled).item() if labelled > 0 else 0.0
    metrics[mode]["mean_token_accuracy"].append(accuracy)
