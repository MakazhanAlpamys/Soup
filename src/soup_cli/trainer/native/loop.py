"""The native training loop: one optimizer update per accumulation window.

Per window::

    divisor = task.divisor(window)                      # raw CPU batches
    result  = executor.run_window(model, window, task, divisor)   # grads in .grad
    norm    = clip_gradients(model.parameters(), max_norm)        # pre-clip norm
    lr      = scheduler.get_last_lr()[0]
    optimizer.step(); scheduler.step(); model.zero_grad()
    step += 1; events.on_step_end(...)

The order and the calls mirror ``transformers.Trainer._run_epoch`` on a single
device (transformers 5.24.1, accelerate 1.16.0), so that with the same model,
optimizer, scheduler, batches and seed the updates are the same.

Invariants:

* Gradients are zero (``None``) when ``run_window`` is entered: the loop calls
  ``model.zero_grad()`` before the first window and after every update. The
  executor only accumulates.
* The loop never calls ``backward``, never wraps ``run_window`` in autocast, never
  needs a loss with a graph and never rescales a loss. It only sums
  ``StepResult.losses`` for reporting.
* Batches reach the executor raw: on CPU, unmoved, unmodified.
* One global step per window, however many micro-batches it holds.
* The loop draws nothing from the torch global RNG. Dropout parity therefore depends
  only on the caller seeding before the first window, as ``Trainer`` does with
  ``set_seed`` at the start of ``train``.
* ``executor.close()`` is called in a ``finally`` around training when it exists.

Not here, on purpose: checkpointing, resume, evaluation, display.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from soup_cli.trainer.native.contract import (
    Batch,
    EventSink,
    NullEvents,
    StepExecutor,
    StepRecord,
    Task,
)

if TYPE_CHECKING:
    from torch import Tensor


@dataclass(frozen=True)
class TrainResult:
    """Outcome of :func:`run_training`. Per-step records go to the event sink."""

    #: Optimizer updates made.
    steps: int
    #: Position in epochs after the last update (``Trainer``'s ``state.epoch``).
    epoch: float
    #: Window loss of the first and of the last update; ``None`` when no update ran.
    initial_loss: float | None
    final_loss: float | None


def clip_gradients(parameters: Iterable[Any], max_norm: float) -> Tensor:
    """Total gradient norm before clipping; clips in place unless ``max_norm`` is inf.

    Mirrors ``Accelerator._clip_grad_norm_dtensor_aware`` (accelerate 1.16.0), which is
    what ``Trainer._clip_grad_norm`` / ``Trainer._get_grad_norm`` reach on a single
    device, for ordinary (non-DTensor) gradients: the norm goes through
    ``get_total_norm`` and one more ``vector_norm`` over the single-element stack, and
    ``max_norm == inf`` skips the scaling instead of multiplying by 1.
    """
    import torch
    from torch.nn.utils import clip_grads_with_norm_, get_total_norm

    params = list(parameters)
    if not torch.distributed.is_available():
        return torch.nn.utils.clip_grad_norm_(params, max_norm)
    with_grad = [param for param in params if param.grad is not None]
    if with_grad:
        norms = torch.stack([get_total_norm([param.grad for param in with_grad], 2)])
    else:
        norms = torch.zeros(1)
    total_norm = torch.linalg.vector_norm(norms, 2)
    if max_norm != float("inf"):
        clip_grads_with_norm_(with_grad, max_norm, total_norm)
    return total_norm


def _clip_threshold(max_grad_norm: float | None) -> float:
    """``max_grad_norm`` as the ``max_norm`` upstream ends up using.

    ``Trainer`` clips when ``max_grad_norm > 0`` and otherwise only measures the norm
    (``max_norm=inf``). ``None`` is accepted here as "no clipping"; upstream types the
    argument as a float and fails on ``None``.
    """
    if max_grad_norm is None:
        return float("inf")
    if isinstance(max_grad_norm, bool) or not isinstance(max_grad_norm, (int, float)):
        raise ValueError(f"max_grad_norm={max_grad_norm!r} is not a number")
    if max_grad_norm == 0:
        return float("inf")
    if not math.isfinite(max_grad_norm) or max_grad_norm < 0:
        raise ValueError(
            f"max_grad_norm={max_grad_norm!r} is not supported: "
            "use a positive finite value, or None / 0 for no clipping"
        )
    return float(max_grad_norm)


def _window_loss(losses: Sequence[Tensor]) -> float:
    """Left-to-right sum of the micro-batch losses, as ``Trainer`` accumulates ``tr_loss``."""
    if len(losses) == 0:
        raise ValueError("executor returned no loss for the window")
    total = losses[0]
    for loss in losses[1:]:
        total = total + loss.to(total.device)
    return float(total)


def run_training(
    model: Any,
    *,
    task: Task,
    executor: StepExecutor,
    windows: Iterable[Iterable[Sequence[Batch]]],
    batches_per_epoch: int,
    optimizer: Any,
    scheduler: Any,
    max_grad_norm: float | None,
    max_steps: int | None = None,
    events: EventSink | None = None,
) -> TrainResult:
    """Train ``model`` in place and return the step count and first/last loss.

    Args:
        model: Already built and on its device (e.g. a PEFT-wrapped causal LM).
        task: Supplies the window divisor and the micro-batch loss.
        executor: Turns a window into gradients.
        windows: One iterable per epoch, each yielding accumulation windows; a window
            is a sequence of 1..k raw CPU batches, the last of an epoch possibly short.
        batches_per_epoch: Micro-batches in one epoch (``len(dataloader)``). Used for
            the fractional epoch and checked against what each epoch actually yields.
        optimizer: Built over the trainable parameters.
        scheduler: Stepped once per update; its ``get_last_lr()[0]`` is the reported LR.
        max_grad_norm: Clipping threshold; ``None`` or ``0`` measures the norm only.
        max_steps: Stop after this many updates, mid-epoch if need be. ``None`` runs
            every window.
        events: Receiver of the loop's events; nothing is reported when omitted.
    """
    if isinstance(batches_per_epoch, bool) or not isinstance(batches_per_epoch, int):
        raise ValueError(f"batches_per_epoch={batches_per_epoch!r} is not an int")
    if batches_per_epoch < 1:
        raise ValueError(f"batches_per_epoch={batches_per_epoch} must be >= 1")
    if max_steps is not None and (
        isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1
    ):
        raise ValueError(f"max_steps={max_steps!r} must be a positive int or None")
    max_norm = _clip_threshold(max_grad_norm)
    sink: EventSink = NullEvents() if events is None else events

    step = 0
    epoch = 0.0
    initial_loss: float | None = None
    final_loss: float | None = None
    done = False

    try:
        model.zero_grad()
        sink.on_train_begin()

        for epoch_index, epoch_windows in enumerate(windows):
            batches_seen = 0
            for window in epoch_windows:
                num_batches = len(window)
                if num_batches == 0:
                    raise ValueError(f"epoch {epoch_index}: empty accumulation window")
                batches_seen += num_batches
                if batches_seen > batches_per_epoch:
                    raise ValueError(
                        f"epoch {epoch_index} yielded at least {batches_seen} batches, "
                        f"more than batches_per_epoch={batches_per_epoch}"
                    )

                divisor = task.divisor(window)
                result = executor.run_window(model, window, task, divisor)
                final_loss = _window_loss(result.losses)

                grad_norm = clip_gradients(model.parameters(), max_norm)
                learning_rate = scheduler.get_last_lr()[0]
                optimizer.step()
                scheduler.step()
                model.zero_grad()

                step += 1
                epoch = epoch_index + batches_seen / batches_per_epoch
                if initial_loss is None:
                    initial_loss = final_loss
                sink.on_step_end(
                    StepRecord(
                        step=step,
                        epoch=epoch,
                        loss=final_loss,
                        grad_norm=float(grad_norm),
                        learning_rate=float(learning_rate),
                        num_batches=num_batches,
                        divisor=result.divisor,
                        metrics=dict(result.metrics),
                    )
                )
                if max_steps is not None and step >= max_steps:
                    done = True
                    break

            if not done and batches_seen != batches_per_epoch:
                raise ValueError(
                    f"epoch {epoch_index} yielded {batches_seen} batches, "
                    f"expected batches_per_epoch={batches_per_epoch}"
                )
            sink.on_epoch_end(epoch, step)
            if done:
                break

        sink.on_train_end(step)
    finally:
        close = getattr(executor, "close", None)
        if callable(close):
            close()

    return TrainResult(steps=step, epoch=epoch, initial_loss=initial_loss, final_loss=final_loss)
