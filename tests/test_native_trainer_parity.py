"""The native loop against the Hugging Face SFT path, step by step (CPU, float32).

Each case trains the same tiny LoRA twice from the same seed: once through Soup's
real ``SFTTrainerWrapper`` (TRL on ``transformers.Trainer``), recorded live by
``tests/_native_parity.py``, and once with ``soup_cli.trainer.native``. Compared per
optimizer step: loss, gradient norm before clipping, learning rate, epoch and
label-token count; then every batch and the final adapter.

Integers and batches must be equal. Floats are compared with the tolerances below,
written down before the run; nothing here asserts bit-equality. The measured maxima
of every case are printed as one JSON line (``pytest -s``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import pytest
from rich.console import Console

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
pytest.importorskip("transformers")
pytest.importorskip("trl")

CONSOLE = Console()

LOSS_ATOL = 2e-6  # ~4 float32 ulp at a loss of 5.7
GRAD_NORM_ATOL = 2e-7  # ~10 float32 ulp at a norm of 0.2
ADAPTER_ATOL = 1e-6  # 1e-5 of the largest adapter movement of the default fixture
LR_ATOL = 1e-12  # Python double arithmetic on both sides
EPOCH_ATOL = 1e-9
#: A deliberately wrong native run must miss by at least this many tolerances.
CONTROL_FACTOR = 100

MAX_GRAD_NORM = 0.12  # the default of tests/_native_parity.build_config
LR = 2e-2


@dataclass
class NativeRun:
    """What one native training run leaves behind."""

    records: list[Any]  # contract.StepRecord per update
    epoch_ends: list[tuple[float, int]]
    result: Any  # loop.TrainResult
    batches: list[dict[str, Any]]
    initial: dict[str, Any]
    final: dict[str, Any]
    total_steps: int
    warmup_steps: int
    batches_per_epoch: int
    optimizer_class: str
    param_groups: list[dict[str, Any]]


def _run_native(
    base_dir: str,
    rows: list[dict[str, Any]],
    *,
    task: Any = None,
    precollate: bool = False,
    device: str = "cpu",
    amp_dtype: Any = None,
    max_steps: int | None = None,
    weight_decay: float | None = None,
    **config_kwargs: Any,
) -> NativeRun:
    """Train a fresh copy of the model with the native package, from the Soup config."""
    from soup_cli.trainer.native.contract import RecordingEvents
    from soup_cli.trainer.native.data import (
        build_sft_dataloader,
        epoch_windows,
        resolve_pad_token_id,
    )
    from soup_cli.trainer.native.executor import DefaultExecutor
    from soup_cli.trainer.native.loop import run_training
    from soup_cli.trainer.native.optim import (
        build_optimizer,
        build_scheduler,
        plan_steps,
        resolve_warmup_steps,
    )
    from soup_cli.trainer.native.sft_task import SFTTask
    from tests._native_parity import build_fresh_model, trainable_state

    fresh = build_fresh_model(base_model=base_dir, rows=rows, device=device, **config_kwargs)
    try:
        config, training = fresh.config, fresh.config.training
        model = fresh.model
        initial = trainable_state(model)
        loader = build_sft_dataloader(
            fresh.train_dataset,
            pad_token_id=resolve_pad_token_id(fresh.tokenizer),
            batch_size=training.batch_size,
            seed=training.seed,
            data_seed=training.data_seed,
            max_length=config.data.max_length,
            sampling="sequential" if training.curriculum else "random",
        )
        accumulation = training.gradient_accumulation_steps
        plan = plan_steps(
            len(loader), accumulation, training.epochs, -1 if max_steps is None else max_steps
        )
        optimizer = build_optimizer(
            model,
            name=training.optimizer,
            lr=training.lr,
            weight_decay=training.weight_decay if weight_decay is None else weight_decay,
        )
        warmup = resolve_warmup_steps(training.warmup_ratio, plan.total_steps)
        scheduler = build_scheduler(
            optimizer,
            name=training.scheduler,
            num_warmup_steps=warmup,
            num_training_steps=plan.total_steps,
        )
        names = {id(param): name for name, param in model.named_parameters()}
        param_groups = [
            {
                "weight_decay": group["weight_decay"],
                "names": [names[id(param)] for param in group["params"]],
            }
            for group in optimizer.param_groups
        ]

        windows: Any = epoch_windows(loader, accumulation, plan.num_epochs)
        if precollate:  # a deliberate mistake: every batch is drawn before seeding
            windows = [list(epoch) for epoch in windows]
        seen: list[dict[str, Any]] = []

        def collecting() -> Any:
            for epoch in windows:
                yield _collect(epoch, seen)

        events = RecordingEvents()
        torch.manual_seed(training.seed)  # what ``Trainer.train`` does with ``set_seed``
        result = run_training(
            model,
            task=task or SFTTask(),
            executor=DefaultExecutor(device, amp_dtype=amp_dtype),
            windows=collecting(),
            batches_per_epoch=len(loader),
            optimizer=optimizer,
            scheduler=scheduler,
            max_grad_norm=training.max_grad_norm,
            max_steps=plan.total_steps,
            events=events,
        )
        return NativeRun(
            records=events.records,
            epoch_ends=events.epoch_ends,
            result=result,
            batches=seen,
            initial=initial,
            final=trainable_state(model),
            total_steps=plan.total_steps,
            warmup_steps=warmup,
            batches_per_epoch=len(loader),
            optimizer_class=type(optimizer).__name__,
            param_groups=param_groups,
        )
    finally:
        fresh.close()


def _collect(epoch: Any, seen: list[dict[str, Any]]) -> Any:
    for window in epoch:
        seen.extend(window)
        yield window


def _max_abs_diff(left: dict[str, Any], right: dict[str, Any]) -> float:
    return max(float((left[name] - right[name]).abs().max()) for name in left)


def _compare(trace: Any, run: NativeRun) -> dict[str, float]:
    """Largest difference between the two runs, per compared quantity."""
    pairs = list(zip(trace.steps, run.records))
    return {
        "loss": max(abs(hf.loss - rec.loss) for hf, rec in pairs),
        "grad_norm": max(abs(hf.grad_norm - rec.grad_norm) for hf, rec in pairs),
        "lr": max(abs(hf.lr - rec.learning_rate) for hf, rec in pairs),
        "epoch": max(abs(hf.epoch - rec.epoch) for hf, rec in pairs),
        "adapter": _max_abs_diff(trace.final, run.final),
    }


def _assert_same_batches(trace: Any, run: NativeRun) -> None:
    """Same steps, same windows, same label-token counts, same batches."""
    assert len(run.records) == len(trace.steps)
    assert run.result.steps == len(trace.steps)
    assert [rec.num_batches for rec in run.records] == [hf.num_batches for hf in trace.steps]
    assert [rec.divisor for rec in run.records] == [hf.num_items for hf in trace.steps]
    assert len(run.batches) == len(trace.batches)
    for index, (native, hf) in enumerate(zip(run.batches, trace.batches)):
        assert list(native) == list(hf), f"batch {index}: keys differ"
        for key in hf:
            assert native[key].dtype == hf[key].dtype, f"batch {index} {key}: dtype differs"
            assert torch.equal(native[key], hf[key]), f"batch {index} {key}: values differ"


def _assert_parity(trace: Any, run: NativeRun, label: str) -> dict[str, float]:
    """Exact checks on everything countable, then the tolerances on the floats."""
    hparams = trace.hparams
    _assert_same_batches(trace, run)
    assert run.total_steps == hparams["num_training_steps"]
    assert run.warmup_steps == hparams["num_warmup_steps"]
    assert run.batches_per_epoch == hparams["micro_batches_per_epoch"]
    assert run.optimizer_class == hparams["optimizer_class"]
    assert run.param_groups == hparams["param_groups"]
    assert run.initial.keys() == trace.initial.keys()
    assert run.final.keys() == trace.final.keys()

    maxima = _compare(trace, run)
    CONSOLE.print(json.dumps({"case": label, **maxima}), soft_wrap=True)

    assert _max_abs_diff(trace.initial, run.initial) <= ADAPTER_ATOL
    assert maxima["loss"] <= LOSS_ATOL
    assert maxima["grad_norm"] <= GRAD_NORM_ATOL
    assert maxima["lr"] <= LR_ATOL
    assert maxima["epoch"] <= EPOCH_ATOL
    assert maxima["adapter"] <= ADAPTER_ATOL
    assert run.result.initial_loss == pytest.approx(trace.steps[0].loss, abs=LOSS_ATOL)
    assert run.result.final_loss == pytest.approx(trace.steps[-1].loss, abs=LOSS_ATOL)
    assert run.result.epoch == pytest.approx(trace.steps[-1].epoch, abs=EPOCH_ATOL)
    return maxima


def _assert_trained(trace: Any) -> None:
    """The adapter moved by far more than the tolerance it is compared with."""
    assert _max_abs_diff(trace.final, trace.initial) > 1000 * ADAPTER_ATOL


@pytest.fixture(scope="module", autouse=True)
def _one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def base_dir(tmp_path_factory) -> str:
    """A seeded tiny Llama and its tokenizer on disk (``tiny_model_dir`` is unseeded)."""
    from tests._tiny_hf_models import build_llama, build_tokenizer

    tokenizer = build_tokenizer()
    torch.manual_seed(7)
    model = build_llama(tokenizer)
    out = tmp_path_factory.mktemp("native-parity-base")
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    return str(out)


@pytest.fixture(scope="module")
def default_trace(base_dir):
    from tests._native_parity import parity_rows, record_reference

    return record_reference(base_model=base_dir, rows=parity_rows())


@pytest.fixture(scope="module")
def default_run(base_dir):
    from tests._native_parity import parity_rows

    return _run_native(base_dir, parity_rows())


def test_the_fixture_exercises_what_it_claims(default_trace):
    """Accumulation with a short last window, warmup, padding and mixed clipping."""
    hparams, steps = default_trace.hparams, default_trace.steps
    assert hparams["device"] == "cpu"
    assert hparams["n_gpu"] == 0
    assert hparams["bf16"] is False and hparams["fp16"] is False
    assert hparams["model_dtype"] == "torch.float32"
    assert hparams["train_batch_size"] == 2
    assert hparams["has_eval"] is False
    assert [step.num_batches for step in steps] == [3, 3, 1] * 3
    assert steps[0].lr == 0.0 and steps[-1].lr > 0.0

    norms = [step.grad_norm for step in steps]
    retune = f"re-tune max_grad_norm: norms {norms}, threshold {MAX_GRAD_NORM}"
    assert any(step.clipped for step in steps), retune
    assert not all(step.clipped for step in steps), retune
    assert all(abs(norm - MAX_GRAD_NORM) >= 0.1 * MAX_GRAD_NORM for norm in norms), retune

    padded = [batch for batch in default_trace.batches if (batch["attention_mask"] == 0).any()]
    assert len(padded) >= 5
    assert len({step.num_items for step in steps}) > 1


def test_default_fixture_matches_hf(default_trace, default_run):
    _assert_parity(default_trace, default_run, "default")
    _assert_trained(default_trace)
    assert [step for _, step in default_run.epoch_ends] == [3, 6, 9]
    assert [epoch for epoch, _ in default_run.epoch_ends] == pytest.approx(
        [1.0, 2.0, 3.0], abs=EPOCH_ATOL
    )


def _never_clipped(trace):
    assert not any(step.clipped for step in trace.steps)


def _first_lr_is_the_base_lr(trace):
    assert trace.steps[0].lr == pytest.approx(LR, abs=LR_ATOL)


def _fused(trace):
    assert trace.hparams["optimizer_defaults"]["fused"] is True


def _sequential(trace):
    assert trace.hparams["train_sampling_strategy"] == "sequential"


def _widest_batch_is_80(trace):
    assert max(batch["input_ids"].shape[1] for batch in trace.batches) == 80


def _windows(*expected):
    def check(trace):
        assert [step.num_batches for step in trace.steps][: len(expected)] == list(expected)

    return check


#: id -> (number of rows, config overrides, extra check on the HF trace or None).
CASES: dict[str, tuple[int, dict[str, Any], Any]] = {
    "accumulation-1": (13, {"gradient_accumulation_steps": 1, "epochs": 2}, _windows(1, 1)),
    "dropout": (13, {"lora_dropout": 0.5}, None),
    "data-seed-dropout": (13, {"lora_dropout": 0.5, "data_seed": 99}, None),
    "seed-batch-3-accumulation-4": (
        13,
        {"seed": 77, "batch_size": 3, "gradient_accumulation_steps": 4},
        _windows(4, 1),
    ),
    "even-windows": (16, {"gradient_accumulation_steps": 4}, _windows(4, 4, 4, 4)),
    "never-clipped": (13, {"max_grad_norm": 10.0}, _never_clipped),
    "no-warmup": (13, {"warmup_ratio": 0.0}, _first_lr_is_the_base_lr),
    "no-weight-decay": (13, {"weight_decay": 0.0}, None),
    "sgd-linear": (
        13,
        {"extra_training": {"optimizer": "sgd", "scheduler": "linear"}, "lr": 0.5},
        None,
    ),
    "adagrad-constant-with-warmup": (
        13,
        {"extra_training": {"optimizer": "adagrad", "scheduler": "constant_with_warmup"}},
        None,
    ),
    "rmsprop-constant": (
        13,
        {"extra_training": {"optimizer": "rmsprop", "scheduler": "constant"}, "lr": 1e-3},
        None,
    ),
    "adamw-fused": (13, {"extra_training": {"optimizer": "adamw_torch_fused"}}, _fused),
    "curriculum": (13, {"extra_training": {"curriculum": True}}, _sequential),
    "truncated": (13, {"max_length": 80}, _widest_batch_is_80),
    "all-tokens": (13, {"extra_data": {"train_on_responses_only": False}}, None),
}


@pytest.mark.parametrize("case", list(CASES), ids=list(CASES))
def test_case_matches_hf(base_dir, case):
    from tests._native_parity import parity_rows, record_reference

    num_rows, overrides, check = CASES[case]
    rows = parity_rows(num_rows)
    trace = record_reference(base_model=base_dir, rows=rows, **overrides)
    assert trace.hparams["device"] == "cpu"
    if check is not None:
        check(trace)
    _assert_parity(trace, _run_native(base_dir, rows, **overrides), case)
    _assert_trained(trace)


@pytest.mark.parametrize("max_steps", [3, 5, 8])
def test_max_steps_matches_hf(base_dir, max_steps):
    """``max_steps`` stops both loops mid-epoch at the same update."""
    from tests._native_parity import parity_rows, record_reference

    rows = parity_rows()
    trace = record_reference(base_model=base_dir, rows=rows, max_steps=max_steps)
    assert [step.num_batches for step in trace.steps] == [3, 3, 1, 3, 3, 1, 3, 3][:max_steps]
    run = _run_native(base_dir, rows, max_steps=max_steps)
    _assert_parity(trace, run, f"max-steps-{max_steps}")


class _BatchMeanTask:
    """The classic mistake: each batch's own mean loss, divided by the window length."""

    def __init__(self) -> None:
        from soup_cli.trainer.native.sft_task import SFTTask

        self._sft = SFTTask()
        self._window = 1

    def divisor(self, batches):
        self._window = len(batches)
        return self._sft.divisor(batches)

    def loss(self, model, batch, divisor):
        output = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
            use_cache=False,
        )
        return output.loss / self._window


def _control(case: str, base_dir: str) -> tuple[Any, NativeRun]:
    from tests._native_parity import parity_rows, record_reference

    rows = parity_rows()
    if case == "batch-mean":
        trace = record_reference(base_model=base_dir, rows=rows)
        return trace, _run_native(base_dir, rows, task=_BatchMeanTask())
    if case == "precollated-dropout":
        trace = record_reference(base_model=base_dir, rows=rows, lora_dropout=0.5)
        return trace, _run_native(base_dir, rows, precollate=True, lora_dropout=0.5)
    trace = record_reference(base_model=base_dir, rows=rows)
    return trace, _run_native(base_dir, rows, weight_decay=0.0)


@pytest.mark.parametrize(
    ("case", "loss_must_miss"),
    [("batch-mean", True), ("precollated-dropout", True), ("no-weight-decay", False)],
)
def test_negative_controls_are_caught(base_dir, case, loss_must_miss):
    """A wrong native run on the same batches misses the tolerances by a wide margin."""
    trace, run = _control(case, base_dir)
    _assert_same_batches(trace, run)
    maxima = _compare(trace, run)
    CONSOLE.print(json.dumps({"control": case, **maxima}), soft_wrap=True)
    assert maxima["adapter"] >= CONTROL_FACTOR * ADAPTER_ATOL
    if loss_must_miss:
        assert maxima["loss"] >= CONTROL_FACTOR * LOSS_ATOL
