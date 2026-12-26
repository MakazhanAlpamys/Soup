"""Default step executor: one forward and one backward per micro-batch.

Mirrors ``transformers.Trainer.training_step`` (transformers 5.24.1) on a single
device: ``model.train()``, move the inputs to the device, compute the loss under
autocast, call ``backward`` *outside* autocast, return ``loss.detach()``.

Upstream the autocast context is not in ``training_step`` at all
(``compute_loss_context_manager`` is a null context); Accelerate wraps
``model.forward`` in ``torch.autocast`` when it prepares the model, so the backward
pass runs outside it. Running backward inside autocast changes bf16 gradients.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from soup_cli.trainer.native.contract import Batch, StepResult, Task

if TYPE_CHECKING:
    import torch


def _check_amp_dtype(amp_dtype: Any) -> None:
    """Allow ``None`` (float32) or ``torch.bfloat16``; refuse everything else by name."""
    import torch

    if amp_dtype is None or amp_dtype is torch.bfloat16:
        return
    if amp_dtype is torch.float16:
        raise ValueError(
            f"amp_dtype={amp_dtype} is not supported by the native loop: float16 autocast "
            "needs a GradScaler, which this executor does not have. Use None (float32) or "
            "torch.bfloat16."
        )
    raise ValueError(
        f"amp_dtype={amp_dtype!r} is not supported by the native loop. "
        "Use None (float32) or torch.bfloat16."
    )


def move_batch(batch: Batch, device: torch.device) -> dict[str, Any]:
    """Shallow copy of ``batch`` with its tensors on ``device``; other values pass through.

    Mirrors ``Trainer._prepare_input`` for a flat mapping: a plain ``tensor.to(device)``.
    """
    import torch

    return {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


class DefaultExecutor:
    """Runs a window as ``len(batches)`` independent forward/backward passes."""

    def __init__(self, device: torch.device | str, amp_dtype: torch.dtype | None = None) -> None:
        import torch

        _check_amp_dtype(amp_dtype)
        self.device = torch.device(device)
        self.amp_dtype = amp_dtype

    def run_window(
        self, model: Any, batches: Sequence[Batch], task: Task, divisor: int
    ) -> StepResult:
        import torch

        model.train()
        losses = []
        for batch in batches:
            on_device = move_batch(batch, self.device)
            with torch.autocast(
                self.device.type, dtype=self.amp_dtype, enabled=self.amp_dtype is not None
            ):
                loss = task.loss(model, on_device, divisor)
            del on_device
            # Outside autocast, as upstream.
            loss.backward()
            losses.append(loss.detach())
        return StepResult(losses=losses, divisor=divisor, metrics={})
