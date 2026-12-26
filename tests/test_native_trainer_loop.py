"""``soup_cli.trainer.native.loop`` on stub models and stub executors (CPU, no HF).

What the loop promises on its own: the order of one update, what it hands the
executor, what it reports, when it stops and what it refuses. Parity with the
Hugging Face path is in ``test_native_trainer_parity.py``.
"""

from __future__ import annotations

import math
import subprocess
import sys
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
nn = torch.nn


class _Toy(nn.Module):
    """One bias-free linear layer with zero weights; logs ``zero_grad`` calls."""

    def __init__(self, log=None):
        super().__init__()
        self.lin = nn.Linear(2, 1, bias=False)
        nn.init.zeros_(self.lin.weight)
        self.log = log

    def zero_grad(self, set_to_none=True):
        if self.log is not None:
            self.log.append("zero_grad")
        return super().zero_grad(set_to_none)


class _Task:
    def __init__(self, log=None):
        self.log = log

    def divisor(self, batches):
        if self.log is not None:
            self.log.append("divisor")
        return len(batches)

    def loss(self, model, batch, divisor):
        raise AssertionError("this executor never asks the task for a loss")


class _GradExecutor:
    """Writes a gradient of ones and never calls ``task.loss`` or ``backward``."""

    def __init__(self, log=None):
        self.log = log
        self.windows = []
        self.grads_on_entry = []
        self.closed = 0

    def run_window(self, model, batches, task, divisor):
        from soup_cli.trainer.native.contract import StepResult

        if self.log is not None:
            self.log.append("run_window")
        self.windows.append(batches)
        self.grads_on_entry.append([param.grad for param in model.parameters()])
        for param in model.parameters():
            param.grad = torch.ones_like(param)
        return StepResult([torch.tensor(1.0)], divisor, {"m": 1.0})

    def close(self):
        self.closed += 1


def _windows(counts=(3, 3, 1), epochs=1):
    """``epochs`` lists of windows; a window is a list of distinct dummy batches."""
    return [[[{"id": object()} for _ in range(count)] for count in counts] for _ in range(epochs)]


def _train(model=None, *, executor=None, windows=None, lr=0.5, max_grad_norm=None, **kwargs):
    """``run_training`` with SGD and a constant schedule unless told otherwise."""
    from soup_cli.trainer.native.contract import RecordingEvents
    from soup_cli.trainer.native.loop import run_training

    model = _Toy() if model is None else model
    windows = _windows() if windows is None else windows
    optimizer = kwargs.pop("optimizer", None) or torch.optim.SGD(model.parameters(), lr=lr)
    scheduler = kwargs.pop("scheduler", None) or torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: 1.0
    )
    events = kwargs.pop("events", None) or RecordingEvents()
    if "batches_per_epoch" not in kwargs:
        kwargs["batches_per_epoch"] = sum(len(w) for w in windows[0]) if windows else 1
    result = run_training(
        model,
        task=kwargs.pop("task", None) or _Task(),
        executor=_GradExecutor() if executor is None else executor,
        windows=windows,
        optimizer=optimizer,
        scheduler=scheduler,
        max_grad_norm=max_grad_norm,
        events=events,
        **kwargs,
    )
    return SimpleNamespace(result=result, model=model, events=events, optimizer=optimizer)


def test_an_executor_that_never_calls_task_loss_trains():
    run = _train(windows=_windows((3, 3, 1), epochs=2))
    assert run.result.steps == 6
    assert run.model.lin.weight.tolist() == [[-3.0, -3.0]]  # 6 updates of lr 0.5 * grad 1


def test_a_model_without_logits_trains_through_the_default_executor():
    from soup_cli.trainer.native.executor import DefaultExecutor
    from soup_cli.trainer.native.sft_task import SFTTask

    class NoLogits(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(2))

        def forward(self, input_ids, num_items_in_batch, **kwargs):
            loss = self.weight.sum() * input_ids.shape[0] / num_items_in_batch
            return SimpleNamespace(loss=loss, logits=None)

        def zero_grad(self, set_to_none=True):
            return super().zero_grad(set_to_none)

    batch = {
        "input_ids": torch.tensor([[1, 2, 3]]),
        "attention_mask": torch.ones(1, 3, dtype=torch.long),
        "labels": torch.tensor([[1, 2, 3]]),
    }
    model = NoLogits()
    run = _train(model, executor=DefaultExecutor("cpu"), task=SFTTask(), windows=[[[batch, batch]]])
    record = run.events.records[0]
    assert record.divisor == 4  # two predicted tokens per batch
    assert record.loss == pytest.approx(1.0)  # 2 * (2 * 1 / 4)
    assert model.weight.tolist() == pytest.approx([0.75, 0.75])  # 1 - 0.5 * (2 / 4)


def test_the_order_of_one_step(monkeypatch):
    from soup_cli.trainer.native import loop
    from soup_cli.trainer.native.contract import NullEvents

    log = []
    model = _Toy(log)
    real_clip = loop.clip_gradients

    def clip(parameters, max_norm):
        log.append("clip")
        return real_clip(parameters, max_norm)

    monkeypatch.setattr(loop, "clip_gradients", clip)
    norms_at_step = []

    class Optimizer(torch.optim.SGD):
        def step(self, closure=None):
            log.append("optimizer.step")
            norms_at_step.append(float(model.lin.weight.grad.norm()))
            return super().step(closure)

    class Scheduler:
        def get_last_lr(self):
            log.append("get_last_lr")
            return [0.5]

        def step(self):
            log.append("scheduler.step")

    class Events(NullEvents):
        def on_step_end(self, record):
            log.append("on_step_end")

    _train(
        model,
        executor=_GradExecutor(log),
        task=_Task(log),
        windows=_windows((2,)),
        optimizer=Optimizer(model.parameters(), lr=0.5),
        scheduler=Scheduler(),
        events=Events(),
        max_grad_norm=0.5,
    )
    assert log == [
        "zero_grad",  # before the first window
        "divisor",
        "run_window",
        "clip",
        "get_last_lr",
        "optimizer.step",
        "scheduler.step",
        "zero_grad",
        "on_step_end",
    ]
    assert norms_at_step == [pytest.approx(0.5)]  # the optimizer saw clipped gradients


def test_gradients_are_none_on_every_window_entry():
    model = _Toy()
    model.lin.weight.grad = torch.full_like(model.lin.weight, 9.0)  # stale, from before
    executor = _GradExecutor()
    _train(model, executor=executor, windows=_windows((3, 3, 1), epochs=2))
    assert executor.grads_on_entry == [[None]] * 6


@pytest.mark.parametrize("fails", [False, True])
def test_close_runs_on_success_and_on_error(fails):
    class Executor(_GradExecutor):
        def run_window(self, model, batches, task, divisor):
            if fails:
                raise RuntimeError("boom")
            return super().run_window(model, batches, task, divisor)

    from soup_cli.trainer.native.contract import RecordingEvents

    executor, events = Executor(), RecordingEvents()
    if fails:
        with pytest.raises(RuntimeError, match="boom"):
            _train(executor=executor, events=events)
        assert events.ended_at is None  # on_train_end is for a normal end only
    else:
        _train(executor=executor, events=events)
        assert events.ended_at == 3
    assert executor.closed == 1


@pytest.mark.parametrize("close", ["absent", "not callable"])
def test_an_executor_without_close_is_fine(close):
    class Executor:
        def run_window(self, model, batches, task, divisor):
            return _GradExecutor().run_window(model, batches, task, divisor)

    executor = Executor()
    if close == "not callable":
        executor.close = "no"
    assert _train(executor=executor).result.steps == 3


def test_the_loop_leaves_the_global_rng_alone():
    model = _Toy()  # built first: initialising a layer draws from the generator
    torch.manual_seed(5)
    before = torch.get_rng_state()
    _train(model, windows=_windows((3, 3, 1), epochs=2), max_grad_norm=0.1)
    assert torch.equal(torch.get_rng_state(), before)


def test_batches_reach_the_executor_raw():
    windows = _windows((2, 1))
    executor = _GradExecutor()
    _train(executor=executor, windows=windows)
    assert len(executor.windows) == 2
    for got, sent in zip(executor.windows, windows[0]):
        assert got is sent
        assert all(a is b for a, b in zip(got, sent))
        assert all(list(batch) == ["id"] for batch in got)


def test_the_recorded_lr_is_the_lr_of_the_update():
    model = _Toy()
    used = []

    class Optimizer(torch.optim.SGD):
        def step(self, closure=None):
            used.append(self.param_groups[0]["lr"])
            return super().step(closure)

    optimizer = Optimizer(model.parameters(), lr=0.8)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 0.5**step)
    run = _train(model, optimizer=optimizer, scheduler=scheduler)
    assert used == pytest.approx([0.8, 0.4, 0.2])
    assert [record.learning_rate for record in run.events.records] == used


def test_fractional_epoch_and_short_last_window():
    run = _train(windows=_windows((3, 3, 1), epochs=2))
    records = run.events.records
    assert [record.step for record in records] == [1, 2, 3, 4, 5, 6]
    assert [record.num_batches for record in records] == [3, 3, 1, 3, 3, 1]
    assert [record.epoch for record in records] == pytest.approx(
        [3 / 7, 6 / 7, 1, 1 + 3 / 7, 1 + 6 / 7, 2]
    )
    assert run.events.epoch_ends == [(1.0, 3), (2.0, 6)]


@pytest.mark.parametrize("max_grad_norm", [None, 0, 0.0])
def test_max_grad_norm_none_and_zero_only_measure(max_grad_norm):
    run = _train(windows=_windows((1,)), max_grad_norm=max_grad_norm)
    assert run.events.records[0].grad_norm == pytest.approx(math.sqrt(2))
    assert run.model.lin.weight.tolist() == [[-0.5, -0.5]]  # the gradient of ones, unscaled


@pytest.mark.parametrize("max_grad_norm", [True, False, -1, float("nan"), float("inf"), "1"])
def test_bad_max_grad_norm_is_refused(max_grad_norm):
    executor = _GradExecutor()
    with pytest.raises(ValueError, match="max_grad_norm="):
        _train(executor=executor, max_grad_norm=max_grad_norm)
    assert executor.windows == []


@pytest.mark.parametrize("distributed", [True, False])
@pytest.mark.parametrize("max_norm", [0.5, 100.0, float("inf")])
def test_clip_gradients_matches_torch(monkeypatch, distributed, max_norm):
    from soup_cli.trainer.native.loop import clip_gradients

    monkeypatch.setattr(torch.distributed, "is_available", lambda: distributed)

    def params():
        torch.manual_seed(3)
        made = [nn.Parameter(torch.randn(3, 2)), nn.Parameter(torch.randn(4)), nn.Parameter(
            torch.randn(2)
        )]
        made[0].grad, made[1].grad = torch.randn(3, 2), torch.randn(4)  # the third has none
        return made

    ours, theirs = params(), params()
    norm = clip_gradients((param for param in ours), max_norm)  # a generator is accepted
    expected = torch.nn.utils.clip_grad_norm_(theirs, max_norm)
    assert norm.dim() == 0
    assert float(norm) == pytest.approx(float(expected), rel=1e-12)
    for mine, reference in zip(ours[:2], theirs[:2]):
        assert mine.grad.flatten().tolist() == pytest.approx(
            reference.grad.flatten().tolist(), rel=1e-12
        )
    assert ours[2].grad is None
    assert float(clip_gradients([nn.Parameter(torch.ones(2))], max_norm)) == 0.0


def test_events_in_order():
    from soup_cli.trainer.native.contract import EventSink, NullEvents, RecordingEvents

    log = []

    class Events(NullEvents):
        def on_train_begin(self):
            log.append("begin")

        def on_step_end(self, record):
            log.append(f"step {record.step}")

        def on_epoch_end(self, epoch, step):
            log.append(f"epoch {epoch:g} at {step}")

        def on_train_end(self, step):
            log.append(f"end {step}")

    _train(windows=_windows((1, 1), epochs=2), events=Events())
    assert log == [
        "begin", "step 1", "step 2", "epoch 1 at 2", "step 3", "step 4", "epoch 2 at 4", "end 4",
    ]

    run = _train(windows=_windows((1, 1), epochs=2))
    assert run.events.began is True
    assert run.events.ended_at == 4
    assert isinstance(NullEvents(), EventSink)
    assert isinstance(RecordingEvents(), EventSink)


def test_events_are_optional():
    from soup_cli.trainer.native.loop import run_training

    model = _Toy()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
    result = run_training(
        model,
        task=_Task(),
        executor=_GradExecutor(),
        windows=_windows(),
        batches_per_epoch=7,
        optimizer=optimizer,
        scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0),
        max_grad_norm=None,
    )
    assert result.steps == 3


@pytest.mark.parametrize(
    ("max_steps", "epoch_ends"),
    [(1, [(3 / 7, 1)]), (3, [(1.0, 3)]), (5, [(1.0, 3), (1 + 6 / 7, 5)])],
)
def test_max_steps_stops_mid_epoch(max_steps, epoch_ends):
    yielded = []

    def lazy():
        for epoch in _windows((3, 3, 1), epochs=2):
            yield (yielded.append(len(window)) or window for window in epoch)

    run = _train(windows=lazy(), batches_per_epoch=7, max_steps=max_steps)
    assert run.result.steps == max_steps
    assert run.events.ended_at == max_steps
    assert len(yielded) == max_steps  # nothing is fetched past the last window used
    assert [step for _, step in run.events.epoch_ends] == [step for _, step in epoch_ends]
    assert [epoch for epoch, _ in run.events.epoch_ends] == pytest.approx(
        [epoch for epoch, _ in epoch_ends]
    )
    assert run.result.epoch == pytest.approx(epoch_ends[-1][0])


def test_max_steps_beyond_the_data_ends_normally():
    run = _train(windows=_windows((3, 3, 1), epochs=2), max_steps=10)
    assert run.result.steps == 6
    assert run.events.ended_at == 6
    assert run.events.epoch_ends == [(1.0, 3), (2.0, 6)]


@pytest.mark.parametrize("batches_per_epoch", [True, 0, 2.0])
def test_bad_batches_per_epoch_is_refused(batches_per_epoch):
    with pytest.raises(ValueError, match="batches_per_epoch="):
        _train(batches_per_epoch=batches_per_epoch)


@pytest.mark.parametrize("max_steps", [0, True, -1, 1.5])
def test_bad_max_steps_is_refused(max_steps):
    with pytest.raises(ValueError, match="max_steps="):
        _train(max_steps=max_steps)


@pytest.mark.parametrize(
    ("counts", "message", "windows_run"),
    [
        ((3, 0, 4), "empty accumulation window", 1),
        ((3, 3, 1, 1), "more than batches_per_epoch=7", 3),  # refused before it runs
        ((3, 3), "yielded 6 batches, expected batches_per_epoch=7", 2),
    ],
)
def test_a_wrong_epoch_is_refused(counts, message, windows_run):
    executor = _GradExecutor()
    with pytest.raises(ValueError, match=message):
        _train(executor=executor, windows=_windows(counts), batches_per_epoch=7)
    assert len(executor.windows) == windows_run
    assert executor.closed == 1


def test_no_update_before_a_contract_error():
    from soup_cli.trainer.native.contract import RecordingEvents, StepResult

    class NoLosses(_GradExecutor):
        def run_window(self, model, batches, task, divisor):
            super().run_window(model, batches, task, divisor)
            return StepResult([], divisor)

    steps = {"optimizer": 0, "scheduler": 0}

    class Optimizer(torch.optim.SGD):
        def step(self, closure=None):
            steps["optimizer"] += 1

    class Scheduler:
        def get_last_lr(self):
            return [0.5]

        def step(self):
            steps["scheduler"] += 1

    model, executor, events = _Toy(), NoLosses(), RecordingEvents()
    with pytest.raises(ValueError, match="executor returned no loss"):
        _train(
            model,
            executor=executor,
            optimizer=Optimizer(model.parameters(), lr=0.5),
            scheduler=Scheduler(),
            events=events,
        )
    assert steps == {"optimizer": 0, "scheduler": 0}
    assert model.lin.weight.tolist() == [[0.0, 0.0]]
    assert events.records == []
    assert executor.closed == 1


def test_metrics_and_divisor_come_from_the_executor():
    from soup_cli.trainer.native.contract import StepResult

    metrics = {"m": 1.0}

    class Executor(_GradExecutor):
        def run_window(self, model, batches, task, divisor):
            super().run_window(model, batches, task, divisor)
            return StepResult([torch.tensor(0.25), torch.tensor(0.5)], divisor + 40, metrics)

    record = _train(executor=Executor(), windows=_windows((2,))).events.records[0]
    assert record.metrics == {"m": 1.0}
    assert record.metrics is not metrics  # a copy
    assert record.divisor == 42  # the executor's, not task.divisor's 2
    assert record.loss == 0.75  # the sum of the executor's losses


def test_train_result_fields():
    from dataclasses import FrozenInstanceError

    from soup_cli.trainer.native.contract import StepResult

    class Executor(_GradExecutor):
        def run_window(self, model, batches, task, divisor):
            super().run_window(model, batches, task, divisor)
            return StepResult([torch.tensor(float(len(self.windows)))], divisor)

    result = _train(executor=Executor(), windows=_windows((3, 3, 1), epochs=2)).result
    assert (result.steps, result.epoch) == (6, 2.0)
    assert (result.initial_loss, result.final_loss) == (1.0, 6.0)
    with pytest.raises(FrozenInstanceError):
        result.steps = 0

    empty = _train(windows=[])
    result = empty.result
    assert (result.steps, result.epoch, result.initial_loss, result.final_loss) == (
        0, 0.0, None, None,
    )
    assert empty.events.ended_at == 0


class _Checkpointer:
    def __init__(self, log):
        self.log = log

    def after_step(self, record):
        self.log.append(f"after_step {record.step}")

    def after_epoch(self, epoch, step):
        self.log.append(f"after_epoch {epoch:g} at {step}")


def test_the_checkpointer_runs_where_upstream_saves(monkeypatch):
    """After the update, ``zero_grad`` and ``on_step_end``; after ``on_epoch_end``."""
    from soup_cli.trainer.native.contract import Checkpointer, NullEvents

    log = []
    model = _Toy(log)

    class Optimizer(torch.optim.SGD):
        def step(self, closure=None):
            log.append("optimizer.step")
            return super().step(closure)

    class Scheduler:
        def get_last_lr(self):
            return [0.5]

        def step(self):
            log.append("scheduler.step")

    class Events(NullEvents):
        def on_step_end(self, record):
            log.append(f"on_step_end {record.step}")

        def on_epoch_end(self, epoch, step):
            log.append(f"on_epoch_end {epoch:g} at {step}")

    checkpointer = _Checkpointer(log)
    assert isinstance(checkpointer, Checkpointer)
    _train(
        model,
        windows=_windows((1, 1), epochs=2),
        optimizer=Optimizer(model.parameters(), lr=0.5),
        scheduler=Scheduler(),
        events=Events(),
        checkpointer=checkpointer,
        max_steps=3,
    )
    one_step = ["optimizer.step", "scheduler.step", "zero_grad"]
    assert log == [
        "zero_grad",
        *one_step, "on_step_end 1", "after_step 1",
        *one_step, "on_step_end 2", "after_step 2",
        "on_epoch_end 1 at 2", "after_epoch 1 at 2",
        *one_step, "on_step_end 3", "after_step 3",
        "on_epoch_end 1.5 at 3", "after_epoch 1.5 at 3",  # stopped mid-epoch by max_steps
    ]


def test_the_checkpointer_sees_the_micro_batch_losses():
    from soup_cli.trainer.native.contract import StepResult

    class Executor(_GradExecutor):
        def run_window(self, model, batches, task, divisor):
            super().run_window(model, batches, task, divisor)
            losses = [torch.tensor(0.25), torch.tensor(0.5, dtype=torch.bfloat16)]
            return StepResult(losses, divisor)

    record = _train(executor=Executor(), windows=_windows((2,))).events.records[0]
    assert record.losses == (0.25, 0.5)
    assert all(type(loss) is float for loss in record.losses)


def _resume(step=4, epoch_index=1, batches_done=3, log=None):
    from soup_cli.trainer.native.contract import ResumePoint

    def restore():
        if log is not None:
            log.append("restore_rng")
        torch.manual_seed(99)

    return ResumePoint(step, epoch_index, batches_done, restore)


def test_resume_numbers_steps_and_epochs_from_the_checkpoint():
    """Resumed after update 4 of (3, 3, 1)-batch windows: epoch 1, 3 batches done."""
    from soup_cli.trainer.native.contract import StepResult

    class Executor(_GradExecutor):
        def run_window(self, model, batches, task, divisor):
            super().run_window(model, batches, task, divisor)
            return StepResult([torch.tensor(float(len(self.windows)))], divisor)

    windows = [[[{}] * 3, [{}]], [[{}] * 3, [{}] * 3, [{}]]]  # epoch 1's tail, then epoch 2
    run = _train(
        executor=Executor(), windows=windows, batches_per_epoch=7, resume=_resume(), max_steps=9
    )
    records = run.events.records
    assert [record.step for record in records] == [5, 6, 7, 8, 9]
    assert [record.epoch for record in records] == pytest.approx(
        [1 + 6 / 7, 2, 2 + 3 / 7, 2 + 6 / 7, 3]
    )
    assert run.events.epoch_ends == [(2.0, 6), (3.0, 9)]
    assert run.events.ended_at == 9
    result = run.result
    assert (result.steps, result.epoch) == (9, 3.0)  # the global step
    assert (result.initial_loss, result.final_loss) == (1.0, 5.0)  # this call's updates


@pytest.mark.parametrize(
    ("first_epoch", "message"),
    [
        ([[{}] * 3, [{}], [{}]], "epoch 1 yielded at least 8 batches, more than"),
        ([[{}] * 3], "epoch 1 yielded 6 batches, expected batches_per_epoch=7"),
        ([], "epoch 1 yielded 3 batches, expected batches_per_epoch=7"),
    ],
    ids=["too-long", "too-short", "empty"],
)
def test_a_resumed_epoch_counts_its_skipped_batches(first_epoch, message):
    with pytest.raises(ValueError, match=message):
        _train(windows=[first_epoch], batches_per_epoch=7, resume=_resume())


def _drawing_epochs(counts, epochs, log):
    """Per epoch, an iterable that draws from the global RNG when it starts, as a DataLoader."""

    def epoch(index):
        draw = int(torch.empty((), dtype=torch.int64).random_())
        log.append(f"start epoch {index}")
        log.append(draw)
        for count in counts:
            log.append(f"fetch {count}")
            yield [{"id": object()} for _ in range(count)]

    for index in range(epochs):
        yield epoch(index)


def _draw_after_seed_99():
    torch.manual_seed(99)
    return int(torch.empty((), dtype=torch.int64).random_())


def test_at_an_epoch_boundary_the_rng_is_restored_before_the_epoch_starts():
    """The epoch's base-seed draw comes from the restored state, as on the uninterrupted run."""
    log = []
    executor = _GradExecutor(log)
    _train(
        executor=executor,
        task=_Task(log),
        windows=_drawing_epochs((3, 3, 1), 2, log),
        batches_per_epoch=7,
        resume=_resume(step=3, epoch_index=1, batches_done=0, log=log),
    )
    assert log[:6] == [
        "restore_rng", "start epoch 0", _draw_after_seed_99(), "fetch 3", "divisor", "run_window",
    ]
    assert log.count("restore_rng") == 1


def test_mid_epoch_the_rng_is_restored_after_the_first_window_is_fetched():
    """The resumed iterator's base-seed draw does not count; the window's forward does."""
    log = []
    seen = []

    class Executor(_GradExecutor):
        def run_window(self, model, batches, task, divisor):
            seen.append(torch.rand(1).item())  # what dropout would draw
            return super().run_window(model, batches, task, divisor)

    executor = Executor(log)
    torch.manual_seed(0)
    _train(
        executor=executor,
        task=_Task(log),
        windows=_drawing_epochs((3, 1), 1, log),
        batches_per_epoch=7,
        resume=_resume(step=4, epoch_index=1, batches_done=3, log=log),
    )
    assert log[:5] == ["start epoch 0", log[1], "fetch 3", "restore_rng", "divisor"]
    assert log.count("restore_rng") == 1
    torch.manual_seed(99)
    assert seen[0] == torch.rand(1).item()


def test_resume_at_or_past_max_steps_runs_nothing():
    from soup_cli.trainer.native.contract import RecordingEvents

    def untouched():
        raise AssertionError("the windows must not be iterated")
        yield  # pragma: no cover

    log = []
    executor, events = _GradExecutor(), RecordingEvents()
    for step in (6, 7):
        run = _train(
            executor=executor,
            windows=untouched(),
            batches_per_epoch=7,
            resume=_resume(step=step, epoch_index=2, batches_done=0, log=log),
            max_steps=6,
            events=events,
            checkpointer=_Checkpointer(log),
        )
        assert (run.result.steps, run.result.epoch) == (step, 2.0)
        assert (run.result.initial_loss, run.result.final_loss) == (None, None)
        assert events.began and events.ended_at == step
    assert executor.windows == [] and events.records == [] and events.epoch_ends == []
    assert log == []  # no RNG restore, no checkpoint
    assert executor.closed == 2

    mid_epoch = _train(
        windows=untouched(), batches_per_epoch=7, resume=_resume(step=4), max_steps=4
    )
    assert mid_epoch.result.epoch == pytest.approx(1 + 3 / 7)


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"step": -1}, "resume.step=-1 must be an int >= 0"),
        ({"step": True}, "resume.step=True must be an int >= 0"),
        ({"epoch_index": 1.0}, "resume.epoch_index=1.0 must be an int >= 0"),
        ({"batches_done": 7}, "resume.batches_done=7 must be less than batches_per_epoch=7"),
        ({"restore_rng": None}, "resume.restore_rng is not callable"),
    ],
)
def test_a_bad_resume_point_is_refused(fields, message):
    from dataclasses import replace

    executor = _GradExecutor()
    with pytest.raises(ValueError, match=message):
        _train(
            executor=executor,
            batches_per_epoch=7,
            resume=replace(_resume(), **fields),
        )
    assert executor.windows == []


@pytest.mark.parametrize(
    ("num_rows", "batch_size", "accumulation", "epochs", "max_steps"),
    [
        (13, 2, 3, 3, -1),  # windows of 3, 3 and 1 batches
        (13, 2, 3, 3, 5),  # stopped in the middle of an epoch
        (13, 2, 3, 3, 6),  # stopped at the end of one
        (13, 2, 3, 3, 7),  # stopped one update into the last
        (4, 4, 3, 4, -1),  # one batch per epoch
        (6, 1, 2, 2, -1),  # accumulation divides the epoch
        (5, 1, 1, 2, 7),  # no accumulation
        (3, 2, 5, 3, -1),  # accumulation larger than the epoch
    ],
)
def test_a_resumed_loop_trains_exactly_what_was_left(
    num_rows, batch_size, accumulation, epochs, max_steps
):
    """``optim.resume_position`` -> ``data.epoch_windows`` -> the loop, resumed after every
    step from 0 to the last: the same rows in the same windows, the same records."""
    from soup_cli.trainer.native.contract import ResumePoint
    from soup_cli.trainer.native.data import build_sft_dataloader, epoch_windows
    from soup_cli.trainer.native.optim import plan_steps, resume_position

    rows = [{"input_ids": [index + 1], "labels": [index + 1]} for index in range(num_rows)]
    loader = build_sft_dataloader(rows, pad_token_id=0, batch_size=batch_size, seed=5)
    plan = plan_steps(len(loader), accumulation, epochs, max_steps)

    def run(step=None):
        point, start_epoch, skip = None, 0, 0
        if step is not None:
            start_epoch, skip = resume_position(step, plan)
            point = ResumePoint(step, start_epoch, skip, lambda: None)
        executor = _GradExecutor()
        outcome = _train(
            executor=executor,
            windows=epoch_windows(
                loader, accumulation, plan.num_epochs, start_epoch=start_epoch, skip_batches=skip
            ),
            batches_per_epoch=len(loader),
            max_steps=plan.total_steps,
            resume=point,
        )
        seen = [
            [batch["input_ids"][:, 0].tolist() for batch in window] for window in executor.windows
        ]
        return outcome, seen

    whole, windows = run()
    assert whole.result.steps == plan.total_steps == len(windows)
    for step in range(plan.total_steps + 1):
        resumed, tail = run(step)
        assert tail == windows[step:], step
        assert resumed.events.records == whole.events.records[step:], step
        assert resumed.events.epoch_ends == [
            end for end in whole.events.epoch_ends if end[1] > step
        ], step
        assert resumed.events.ended_at == plan.total_steps
        assert (resumed.result.steps, resumed.result.epoch) == (
            whole.result.steps, whole.result.epoch,
        ), step
        # 0.5 per update made by this call, none for the updates before the resume.
        assert resumed.model.lin.weight.tolist() == [[-0.5 * (plan.total_steps - step)] * 2]


def test_a_resume_at_step_zero_is_a_whole_run_after_one_rng_restore():
    log = []
    resumed = _train(
        task=_Task(log),
        windows=_drawing_epochs((3, 3, 1), 2, log),
        batches_per_epoch=7,
        resume=_resume(step=0, epoch_index=0, batches_done=0, log=log),
    )
    assert log[:4] == ["restore_rng", "start epoch 0", _draw_after_seed_99(), "fetch 3"]
    assert log.count("restore_rng") == 1
    fresh = _train(windows=_windows((3, 3, 1), epochs=2))
    assert resumed.events.records == fresh.events.records
    assert resumed.events.epoch_ends == fresh.events.epoch_ends == [(1.0, 3), (2.0, 6)]
    assert resumed.result == fresh.result


def test_a_resume_with_no_epoch_left_and_no_max_steps_makes_no_update():
    """A finished run resumed without a step limit: the windows are simply over."""
    from soup_cli.trainer.native.contract import RecordingEvents

    log = []
    executor, events = _GradExecutor(), RecordingEvents()
    run = _train(
        executor=executor,
        windows=iter(()),
        batches_per_epoch=7,
        resume=_resume(step=9, epoch_index=3, batches_done=0),
        events=events,
        checkpointer=_Checkpointer(log),
    )
    assert (run.result.steps, run.result.epoch) == (9, 3.0)
    assert (run.result.initial_loss, run.result.final_loss) == (None, None)
    assert executor.windows == [] and events.records == [] and events.epoch_ends == []
    assert events.began and events.ended_at == 9
    assert log == [] and executor.closed == 1
    assert run.model.lin.weight.tolist() == [[0.0, 0.0]]


def test_an_empty_window_of_a_resumed_epoch_is_refused_by_its_epoch():
    executor = _GradExecutor()
    with pytest.raises(ValueError, match="^epoch 1: empty accumulation window$"):
        _train(
            executor=executor, windows=[[[{}] * 3, []]], batches_per_epoch=7, resume=_resume()
        )
    assert len(executor.windows) == 1 and executor.closed == 1


@pytest.mark.parametrize("moment", ["after_step", "after_epoch"])
def test_a_checkpointer_that_fails_stops_the_run_where_it_is(moment):
    """A save that cannot be written is not skipped: no further update, no normal end."""
    from soup_cli.trainer.native.contract import RecordingEvents

    class Failing(_Checkpointer):
        def after_step(self, record):
            super().after_step(record)
            if moment == "after_step" and record.step == 2:
                raise OSError("disk full")

        def after_epoch(self, epoch, step):
            super().after_epoch(epoch, step)
            if moment == "after_epoch":
                raise OSError("disk full")

    log = []
    executor, events = _GradExecutor(), RecordingEvents()
    with pytest.raises(OSError, match="disk full"):
        _train(
            executor=executor,
            windows=_windows((3, 3, 1), epochs=2),
            events=events,
            checkpointer=Failing(log),
        )
    updates = 2 if moment == "after_step" else 3
    assert [record.step for record in events.records] == list(range(1, updates + 1))
    assert len(executor.windows) == updates
    assert log[-1] == ("after_step 2" if moment == "after_step" else "after_epoch 1 at 3")
    assert events.ended_at is None and executor.closed == 1


def test_importing_the_package_loads_no_heavy_dependency():
    """AGENTS.md: heavy dependencies are imported inside functions, never at module top."""
    code = (
        "import sys\n"
        "import soup_cli.trainer.native\n"
        "from soup_cli.trainer.native import (\n"
        "    checkpoint, contract, data, executor, loop, optim, sft_task,\n"
        ")\n"
        "heavy = ('torch', 'transformers', 'trl', 'accelerate', 'peft', 'datasets')\n"
        "loaded = [name for name in heavy if name in sys.modules]\n"
        "assert not loaded, loaded\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=300
    )
    assert done.returncode == 0, done.stderr
