"""Contract between the native loop, the step executor and the task (#3520).

The seam is the gradient-accumulation *window*, not one batch: an executor owns
the whole window, including ``backward``, so a layer-major executor (L2L) or a
packed-LoRA kernel can later replace the default one without touching the loop.

Three roles:

``Task``
    What is being trained: the scale of a window and the loss of one micro-batch.
``StepExecutor``
    How a window turns into gradients. Leaves them in ``.grad``.
``EventSink``
    Where the loop reports. A Soup-owned interface, not an emulation of
    ``transformers.TrainerCallback``.

Nothing here imports ``torch`` at module import time.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    from torch import Tensor

#: Collator output: tensors on CPU. The loop never moves or modifies it.
Batch = Mapping[str, Any]


class Task(Protocol):
    """What a window is scaled by and what one micro-batch costs."""

    def divisor(self, batches: Sequence[Batch]) -> int:
        """Scale of the whole window, from the raw CPU batches, before any forward."""
        ...

    def loss(self, model: Any, batch: Batch, divisor: int) -> Tensor:
        """Scalar with grad, already divided by ``divisor``. ``batch`` is on the device.

        Must not depend on logits being returned by the model.
        """
        ...


@dataclass(frozen=True)
class StepResult:
    """What an executor reports for one window."""

    #: Detached, one per micro-batch, already divided by ``divisor``.
    losses: list[Tensor]
    divisor: int
    #: Executor/task extras. The loop only forwards them to the event sink.
    metrics: dict[str, float] = field(default_factory=dict)


class StepExecutor(Protocol):
    """Turns one accumulation window into gradients.

    An executor may also define ``close() -> None``; the loop calls it in a
    ``finally`` around training when present.
    """

    def run_window(
        self, model: Any, batches: Sequence[Batch], task: Task, divisor: int
    ) -> StepResult:
        """Leave the window's gradients in ``.grad``.

        Owns the device move, ``model.train()``, autocast and ``backward``. Gradients
        are zero on entry; the executor only accumulates and never steps the optimizer.
        """
        ...


@dataclass(frozen=True)
class StepRecord:
    """One optimizer update, as reported to :class:`EventSink`."""

    #: Global step after this update (first update is 1).
    step: int
    #: Position in training in epochs, e.g. 1.5 = halfway through the second epoch.
    epoch: float
    #: Sum of ``StepResult.losses`` (each already divided by ``divisor``).
    loss: float
    #: Total gradient norm before clipping.
    grad_norm: float
    #: Learning rate this update was made with (first parameter group).
    learning_rate: float
    #: Micro-batches in the window (shorter for an incomplete last window).
    num_batches: int
    divisor: int
    metrics: dict[str, float] = field(default_factory=dict)


@runtime_checkable
class EventSink(Protocol):
    """Receiver of the loop's events. Called synchronously, in training order."""

    def on_train_begin(self) -> None: ...

    def on_step_end(self, record: StepRecord) -> None: ...

    def on_epoch_end(self, epoch: float, step: int) -> None:
        """``epoch`` and global ``step`` as of the last update of the epoch."""
        ...

    def on_train_end(self, step: int) -> None:
        """Only on a normal end; not called when training raises."""
        ...


class NullEvents(EventSink):
    """:class:`EventSink` that ignores everything. The loop's default."""

    def on_train_begin(self) -> None:
        return None

    def on_step_end(self, record: StepRecord) -> None:
        return None

    def on_epoch_end(self, epoch: float, step: int) -> None:
        return None

    def on_train_end(self, step: int) -> None:
        return None


class RecordingEvents(NullEvents):
    """:class:`EventSink` that keeps every step record and epoch end in memory."""

    def __init__(self) -> None:
        self.records: list[StepRecord] = []
        #: ``(epoch, step)`` per epoch end.
        self.epoch_ends: list[tuple[float, int]] = []
        self.began: bool = False
        #: Global step passed to ``on_train_end``; ``None`` until training ends normally.
        self.ended_at: int | None = None

    def on_train_begin(self) -> None:
        self.began = True

    def on_step_end(self, record: StepRecord) -> None:
        self.records.append(record)

    def on_epoch_end(self, epoch: float, step: int) -> None:
        self.epoch_ends.append((epoch, step))

    def on_train_end(self, step: int) -> None:
        self.ended_at = step
