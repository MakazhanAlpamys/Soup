"""The native training loop: one optimizer update per accumulation window.

Per window::

    divisor = task.divisor(window)                      # raw CPU batches
    result  = executor.run_window(model, window, task, divisor)   # grads in .grad
    norm    = clip_gradients(model.parameters(), max_norm)        # pre-clip norm
    lr      = scheduler.get_last_lr()[0]
    optimizer.step(); scheduler.step(); model.zero_grad()
    step += 1; events.on_step_end(...); checkpointer.after_step(...)

and at the end of every epoch ``events.on_epoch_end(...); checkpointer.after_epoch(...)``.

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
* The loop decides nothing about checkpoints: it calls the checkpointer at the two
  points upstream may save, and the checkpointer owns the policy and the files.
* On resume the loop restores the RNG at the point ``Trainer._run_epoch`` does (see
  :func:`run_training`) and otherwise continues as if it had never stopped: the same
  step numbers, epochs and windows as the uninterrupted run from there on.

Not here, on purpose: evaluation, display.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from soup_cli.trainer.native.contract import (
    Batch,
    Checkpointer,
    EventSink,
    NullEvents,
    ResumePoint,
    StepExecutor,
    StepRecord,
    Task,
)

if TYPE_CHECKING:
    from torch import Tensor


@dataclass(frozen=True)
class TrainResult:
    """Outcome of :func:`run_training`. Per-step records go to the event sink."""

    #: Global step after the last update, counting the updates before a resume.
    steps: int
    #: Position in epochs after the last update (``Trainer``'s ``state.epoch``); on a
    #: resume without any update, the checkpoint's position.
    epoch: float
    #: Window loss of the first and of the last update made by this call; ``None`` when
    #: this call made no update.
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


def _loss_values(losses: Sequence[Tensor]) -> tuple[float, ...]:
    """Every micro-batch loss as a float, read back in one transfer.

    float64 holds a float32 or bfloat16 value exactly, so nothing is rounded.
    """
    import torch

    device = losses[0].device
    stacked = torch.stack(
        [loss.detach().reshape(()).to(device=device, dtype=torch.float64) for loss in losses]
    )
    return tuple(stacked.tolist())


def _check_resume(resume: ResumePoint, batches_per_epoch: int) -> None:
    for name in ("step", "epoch_index", "batches_done"):
        value = getattr(resume, name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"resume.{name}={value!r} must be an int >= 0")
    if resume.batches_done >= batches_per_epoch:
        raise ValueError(
            f"resume.batches_done={resume.batches_done} must be less than "
            f"batches_per_epoch={batches_per_epoch}"
        )
    if not callable(resume.restore_rng):
        raise ValueError("resume.restore_rng is not callable")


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
    checkpointer: Checkpointer | None = None,
    resume: ResumePoint | None = None,
) -> TrainResult:
    """Train ``model`` in place and return the step count and first/last loss.

    Args:
        model: Already built and on its device (e.g. a PEFT-wrapped causal LM).
        task: Supplies the window divisor and the micro-batch loss.
        executor: Turns a window into gradients.
        windows: One iterable per epoch, each yielding accumulation windows; a window
            is a sequence of 1..k raw CPU batches, the last of an epoch possibly short.
            On resume, the first epoch is epoch ``resume.epoch_index`` without its first
            ``resume.batches_done`` batches (``data.epoch_windows(start_epoch=...,
            skip_batches=...)``), and an epoch's iterable must not start its data
            iterator before its first window is asked for.
        batches_per_epoch: Micro-batches in one epoch (``len(dataloader)``). Used for
            the fractional epoch and checked against what each epoch actually yields,
            counting the skipped batches of a resumed epoch.
        optimizer: Built over the trainable parameters.
        scheduler: Stepped once per update; its ``get_last_lr()[0]`` is the reported LR.
        max_grad_norm: Clipping threshold; ``None`` or ``0`` measures the norm only.
        max_steps: Stop once the global step reaches this, mid-epoch if need be. ``None``
            runs every window.
        events: Receiver of the loop's events; nothing is reported when omitted.
        checkpointer: Called after every update and every epoch end; nothing is saved
            when omitted.
        resume: Continue after a checkpoint: global steps count on from
            ``resume.step`` and ``resume.restore_rng`` is called once, where
            ``Trainer._run_epoch`` calls ``_load_rng_state``. When ``resume.step`` is
            already ``>= max_steps`` no update runs and the RNG is not restored.

    Upstream resumes a finished run whose ``max_steps`` is not a multiple of the
    updates per epoch by training one more update (``_init_training_state`` puts it
    mid-epoch, and ``_run_epoch`` runs a window before ``DefaultFlowCallback`` stops
    it). This loop does not reproduce that extra update.
    """
    if isinstance(batches_per_epoch, bool) or not isinstance(batches_per_epoch, int):
        raise ValueError(f"batches_per_epoch={batches_per_epoch!r} is not an int")
    if batches_per_epoch < 1:
        raise ValueError(f"batches_per_epoch={batches_per_epoch} must be >= 1")
    if max_steps is not None and (
        isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1
    ):
        raise ValueError(f"max_steps={max_steps!r} must be a positive int or None")
    if resume is not None:
        _check_resume(resume, batches_per_epoch)
    max_norm = _clip_threshold(max_grad_norm)
    sink: EventSink = NullEvents() if events is None else events

    start_epoch = 0 if resume is None else resume.epoch_index
    skipped = 0 if resume is None else resume.batches_done
    step = 0 if resume is None else resume.step
    epoch = start_epoch + skipped / batches_per_epoch
    initial_loss: float | None = None
    final_loss: float | None = None
    done = max_steps is not None and step >= max_steps

    try:
        model.zero_grad()
        sink.on_train_begin()

        epochs: Iterator[Iterable[Sequence[Batch]]] = iter(windows)
        epoch_index = start_epoch
        while not done:
            # ``Trainer._run_epoch`` restores the RNG at one of two points, and the
            # difference matters: starting a ``DataLoader`` iterator draws one int64
            # base seed from the global torch RNG. At an epoch boundary
            # (``batches_done == 0``) the uninterrupted run starts the next epoch's
            # iterator right after the checkpoint, so the state is restored before the
            # epoch is even fetched and that draw comes from the restored state. In
            # the middle of an epoch the uninterrupted run's iterator was started
            # long before the checkpoint, so the resumed iterator's draw must not count:
            # the state is restored after the first window has been fetched (which
            # starts the iterator) and before anything else happens with it.
            restore_after_first_window = False
            if resume is not None and epoch_index == start_epoch:
                if skipped == 0:
                    resume.restore_rng()
                else:
                    restore_after_first_window = True
            try:
                epoch_windows = next(epochs)
            except StopIteration:
                break

            batches_seen = skipped if epoch_index == start_epoch else 0
            for window in epoch_windows:
                if restore_after_first_window:
                    resume.restore_rng()
                    restore_after_first_window = False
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
                record = StepRecord(
                    step=step,
                    epoch=epoch,
                    loss=final_loss,
                    grad_norm=float(grad_norm),
                    learning_rate=float(learning_rate),
                    num_batches=num_batches,
                    divisor=result.divisor,
                    metrics=dict(result.metrics),
                    losses=_loss_values(result.losses),
                )
                sink.on_step_end(record)
                if checkpointer is not None:
                    checkpointer.after_step(record)
                if max_steps is not None and step >= max_steps:
                    done = True
                    break

            if not done and batches_seen != batches_per_epoch:
                raise ValueError(
                    f"epoch {epoch_index} yielded {batches_seen} batches, "
                    f"expected batches_per_epoch={batches_per_epoch}"
                )
            sink.on_epoch_end(epoch, step)
            if checkpointer is not None:
                checkpointer.after_epoch(epoch, step)
            epoch_index += 1

        sink.on_train_end(step)
    finally:
        close = getattr(executor, "close", None)
        if callable(close):
            close()

    return TrainResult(steps=step, epoch=epoch, initial_loss=initial_loss, final_loss=final_loss)
