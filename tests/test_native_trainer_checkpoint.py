"""``soup_cli.trainer.native.checkpoint``: checkpoint and resume of the native loop (CPU).

The requirement: interrupted plus resumed equals uninterrupted, including optimizer,
scheduler, RNG and data position, and a checkpoint missing a state file is refused
instead of continued with fresh state. The headline test trains a tiny LoRA with
dropout, accumulation with a short last window, warmup and active clipping, resumes
fresh models from intermediate checkpoints and asks for exact float equality.

The on-disk format is the Hugging Face ``checkpoint-N`` layout; it is compared with a
checkpoint the real HF path writes through Soup's ``SFTTrainerWrapper``.
"""

from __future__ import annotations

import json
import os
import shutil
from types import SimpleNamespace
from typing import Any

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
pytest.importorskip("transformers")
pytest.importorskip("trl")

SEED = 1234  # tests/_native_parity.build_config's default


@pytest.fixture(scope="module", autouse=True)
def _one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def base_dir(tmp_path_factory) -> str:
    """A seeded tiny Llama and its tokenizer on disk."""
    from tests._tiny_hf_models import build_llama, build_tokenizer

    tokenizer = build_tokenizer()
    torch.manual_seed(7)
    model = build_llama(tokenizer)
    out = tmp_path_factory.mktemp("native-checkpoint-base")
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    return str(out)


def _train(
    base_dir: str,
    output_dir: str,
    *,
    resume: str | None = None,
    strategy: str = "steps",
    save_steps: int | None = 1,
    logging_steps: int = 4,
    save_total_limit: int | None = None,
    max_steps: int | None = None,
    lora_dropout: float = 0.5,
    device: str = "cpu",
    amp_dtype: Any = None,
    rows: list[dict[str, Any]] | None = None,
    **config: Any,
) -> SimpleNamespace:
    """A native run of the default parity fixture through the real Soup setup.

    13 rows, batch 2, accumulation 3: windows of 3, 3, 1 micro-batches, 3 updates per
    epoch, 3 epochs, warmup, clipping at 0.12. With ``resume``, a fresh model continues
    from that checkpoint.
    """
    from soup_cli.trainer.native.checkpoint import (
        DataOrder,
        NativeCheckpointer,
        load_adapter,
        read_checkpoint,
        restore_optimizer_and_scheduler,
        resume_point,
    )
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
    from tests._native_parity import build_fresh_model, parity_rows, trainable_state

    fresh = build_fresh_model(
        base_model=base_dir,
        rows=parity_rows() if rows is None else rows,
        lora_dropout=lora_dropout,
        device=device,
        **config,
    )
    try:
        training = fresh.config.training
        model = fresh.model
        loader = build_sft_dataloader(
            fresh.train_dataset,
            pad_token_id=resolve_pad_token_id(fresh.tokenizer),
            batch_size=training.batch_size,
            seed=training.seed,
            data_seed=training.data_seed,
            max_length=fresh.config.data.max_length,
        )
        accumulation = training.gradient_accumulation_steps
        plan = plan_steps(
            len(loader), accumulation, training.epochs, -1 if max_steps is None else max_steps
        )
        state = None
        if resume is not None:
            state = read_checkpoint(resume)
            load_adapter(model, state)
        optimizer = build_optimizer(
            model, name=training.optimizer, lr=training.lr, weight_decay=training.weight_decay
        )
        scheduler = build_scheduler(
            optimizer,
            name=training.scheduler,
            num_warmup_steps=resolve_warmup_steps(training.warmup_ratio, plan.total_steps),
            num_training_steps=plan.total_steps,
        )
        data_order = DataOrder(
            num_rows=len(fresh.train_dataset),
            seed=training.seed,
            data_seed=training.data_seed,
            sampling="random",
        )
        point = None
        if state is not None:
            restore_optimizer_and_scheduler(state, optimizer, scheduler)
            point = resume_point(
                state,
                plan,
                device=device,
                train_batch_size=training.batch_size,
                data_order=data_order,
            )
        checkpointer = NativeCheckpointer(
            model,
            optimizer,
            scheduler,
            output_dir=output_dir,
            plan=plan,
            strategy=strategy,
            save_steps=save_steps if strategy == "steps" else None,
            logging_steps=logging_steps,
            train_batch_size=training.batch_size,
            data_order=data_order,
            tokenizer=fresh.tokenizer,
            save_total_limit=save_total_limit,
            resumed_from=state,
        )
        windows = epoch_windows(
            loader,
            accumulation,
            plan.num_epochs,
            start_epoch=0 if point is None else point.epoch_index,
            skip_batches=0 if point is None else point.batches_done,
        )
        events = RecordingEvents()
        torch.manual_seed(training.seed)  # ``Trainer.train``'s ``set_seed``
        result = run_training(
            model,
            task=SFTTask(),
            executor=DefaultExecutor(device, amp_dtype=amp_dtype),
            windows=windows,
            batches_per_epoch=len(loader),
            optimizer=optimizer,
            scheduler=scheduler,
            max_grad_norm=training.max_grad_norm,
            max_steps=plan.total_steps,
            events=events,
            checkpointer=checkpointer,
            resume=point,
        )
        return SimpleNamespace(
            records=events.records,
            epoch_ends=events.epoch_ends,
            result=result,
            final=trainable_state(model),
            checkpointer=checkpointer,
            plan=plan,
            point=point,
        )
    finally:
        fresh.close()


def _trainer_state(path: str) -> dict[str, Any]:
    with open(os.path.join(path, "trainer_state.json"), encoding="utf-8") as handle:
        return json.load(handle)


@pytest.fixture(scope="module")
def reference(base_dir, tmp_path_factory):
    """The uninterrupted run, with a checkpoint after every update."""
    return _train(base_dir, str(tmp_path_factory.mktemp("native-reference")))


def test_the_reference_run_exercises_what_it_claims(reference):
    records = reference.records
    assert [record.num_batches for record in records] == [3, 3, 1] * 3
    assert records[0].learning_rate == 0.0 and records[-1].learning_rate > 0.0  # warmup
    clipped = [record.grad_norm > 0.12 for record in records]
    assert any(clipped) and not all(clipped)
    assert [os.path.basename(path) for path in reference.checkpointer.saved] == [
        f"checkpoint-{step}" for step in range(1, 10)
    ]


@pytest.mark.parametrize(
    "step",
    [2, 3, 4, 6, 8],
    ids=["mid-epoch-0", "epoch-boundary-1", "mid-epoch-1", "epoch-boundary-2", "mid-epoch-2"],
)
def test_resumed_equals_uninterrupted(base_dir, reference, tmp_path, step):
    """Exact: the same step records and the same final adapter, bit for bit."""
    checkpoint = reference.checkpointer.saved[step - 1]
    resumed = _train(base_dir, str(tmp_path), resume=checkpoint)
    assert resumed.point.step == step
    assert resumed.records == reference.records[step:]
    assert resumed.epoch_ends == [end for end in reference.epoch_ends if end[1] > step]
    assert resumed.result.steps == reference.result.steps == 9
    assert resumed.result.epoch == reference.result.epoch
    assert resumed.result.initial_loss == reference.records[step].loss
    assert resumed.result.final_loss == reference.result.final_loss
    assert resumed.final.keys() == reference.final.keys()
    for name, tensor in reference.final.items():
        assert torch.equal(resumed.final[name], tensor), name
    # The log history, including the loss sum pending at the checkpoint, and every
    # other field of the final checkpoint's state.
    assert _trainer_state(resumed.checkpointer.saved[-1]) == _trainer_state(
        reference.checkpointer.saved[-1]
    )


# --------------------------------------------------------------------------- format


@pytest.fixture(scope="module")
def hf_run(base_dir, tmp_path_factory):
    """A checkpoint per update written by the real HF path (``Trainer._save_checkpoint``)."""
    from tests._native_parity import _environment, build_fresh_model, parity_rows

    fresh = build_fresh_model(
        base_model=base_dir,
        rows=parity_rows(),
        lora_dropout=0.5,
        extra_training={"save_strategy": "steps", "save_steps": 1, "logging_steps": 4},
    )
    try:
        trainer = fresh._wrapper.trainer
        trainer.args.save_total_limit = None
        with _environment("cpu"):
            fresh._wrapper.train()
        out = str(tmp_path_factory.mktemp("hf-checkpoints"))
        for name in os.listdir(fresh.config.output):
            if name.startswith("checkpoint-"):
                shutil.copytree(os.path.join(fresh.config.output, name), os.path.join(out, name))
        return out
    finally:
        fresh.close()


@pytest.mark.parametrize("step", [3, 4, 9])
def test_the_files_and_state_are_the_ones_hf_writes(hf_run, reference, step):
    """Same files (bar ``training_args.bin`` / ``native_state.json``), same state shape."""
    ours = reference.checkpointer.saved[step - 1]
    theirs = os.path.join(hf_run, f"checkpoint-{step}")
    assert sorted(os.listdir(ours)) == sorted(
        [name for name in os.listdir(theirs) if name != "training_args.bin"]
        + ["native_state.json"]
    )

    mine, hf = _trainer_state(ours), _trainer_state(theirs)
    assert mine.keys() == hf.keys()
    # The native loop does not count FLOPs, and the floats differ within the parity
    # suite's tolerances (a different, equally valid run); everything else is equal.
    for key in ("total_flos", "log_history", "epoch"):
        mine.pop(key), hf.pop(key)
    assert mine == hf
    trl_only = {"entropy", "num_tokens", "mean_token_accuracy"}
    native_log, hf_log = _trainer_state(ours)["log_history"], _trainer_state(theirs)["log_history"]
    assert [entry["step"] for entry in native_log] == [entry["step"] for entry in hf_log]
    for entry, hf_entry in zip(native_log, hf_log):
        assert list(entry) == sorted(set(hf_entry) - trl_only)
        assert entry["epoch"] == pytest.approx(hf_entry["epoch"], abs=1e-12)
        assert entry["learning_rate"] == pytest.approx(hf_entry["learning_rate"], abs=1e-12)
        assert entry["loss"] == pytest.approx(hf_entry["loss"], abs=2e-5)
    assert _trainer_state(ours)["epoch"] == pytest.approx(_trainer_state(theirs)["epoch"])

    from soup_cli.trainer.native.checkpoint import read_checkpoint

    native_state, hf_state = read_checkpoint(ours), read_checkpoint(theirs)
    assert hf_state.native_state is None
    # ``cuda`` is there when CUDA is available; the HF run above hides it.
    assert set(native_state.rng_state) - {"cuda"} == set(hf_state.rng_state) == {
        "python", "numpy", "cpu",
    }
    assert native_state.scheduler_state.keys() == hf_state.scheduler_state.keys()
    assert native_state.scheduler_state["last_epoch"] == hf_state.scheduler_state["last_epoch"]
    groups = [
        {key: value for key, value in group.items() if key != "lr"}
        for group in native_state.optimizer_state["param_groups"]
    ]
    assert groups == [
        {key: value for key, value in group.items() if key != "lr"}
        for group in hf_state.optimizer_state["param_groups"]
    ]
    assert native_state.adapter_config.keys() == hf_state.adapter_config.keys()


def test_trainer_state_loads_into_transformers(reference):
    from dataclasses import asdict, fields

    from transformers import TrainerState

    path = os.path.join(reference.checkpointer.saved[4], "trainer_state.json")
    state = TrainerState.load_from_json(path)
    assert sorted(_trainer_state(reference.checkpointer.saved[4])) == sorted(
        item.name for item in fields(TrainerState)
    )
    assert (state.global_step, state.max_steps, state.num_train_epochs) == (5, 9, 3)
    assert state.train_batch_size == 2
    assert state.stateful_callbacks["TrainerControl"]["args"]["should_save"] is True
    with open(path, encoding="utf-8") as handle:
        assert handle.read() == json.dumps(asdict(state), indent=2, sort_keys=True) + "\n"


def _hf_resume(base_dir: str, work_dir: str, checkpoint: str, **kwargs: Any) -> Any:
    """The real HF path (``SFTTrainerWrapper.train``) resumed from ``checkpoint``."""
    from tests._native_parity import parity_rows, record_reference

    kwargs.setdefault("rows", parity_rows())
    return record_reference(
        base_model=base_dir,
        lora_dropout=0.5,
        work_dir=work_dir,
        resume_from_checkpoint=checkpoint,
        **kwargs,
    )


@pytest.mark.parametrize("step", [4, 6], ids=["mid-epoch", "epoch-boundary"])
def test_hf_resumes_a_native_checkpoint(base_dir, reference, tmp_path, step):
    """``Trainer.train(resume_from_checkpoint=<native checkpoint>)`` continues the native run.

    Tolerances of ``test_native_trainer_parity.py``: two paths, not two runs of one.
    """
    from tests.test_native_trainer_parity import (
        ADAPTER_ATOL,
        EPOCH_ATOL,
        GRAD_NORM_ATOL,
        LOSS_ATOL,
        LR_ATOL,
    )

    trace = _hf_resume(base_dir, str(tmp_path), reference.checkpointer.saved[step - 1])
    expected = reference.records[step:]
    assert [hf.step for hf in trace.steps] == [record.step for record in expected]
    assert [hf.num_items for hf in trace.steps] == [record.divisor for record in expected]
    for hf, record in zip(trace.steps, expected):
        assert hf.loss == pytest.approx(record.loss, abs=LOSS_ATOL)
        assert hf.grad_norm == pytest.approx(record.grad_norm, abs=GRAD_NORM_ATOL)
        assert hf.lr == pytest.approx(record.learning_rate, abs=LR_ATOL)
        assert hf.epoch == pytest.approx(record.epoch, abs=EPOCH_ATOL)
    for name, tensor in reference.final.items():
        assert float((trace.final[name] - tensor).abs().max()) <= ADAPTER_ATOL, name
    # Not the fresh adapter trained for the remaining steps: that ends somewhere else.
    moved = max(float((trace.final[n] - trace.initial[n]).abs().max()) for n in trace.final)
    assert moved > 1000 * ADAPTER_ATOL


def test_an_hf_checkpoint_resumes_natively(base_dir, hf_run, tmp_path):
    """No sidecar: the data checks are skipped, the history is seeded, nothing pending."""
    resumed = _train(base_dir, str(tmp_path), resume=os.path.join(hf_run, "checkpoint-6"))
    assert resumed.point.step == 6
    assert [record.step for record in resumed.records] == [7, 8, 9]
    history = _trainer_state(resumed.checkpointer.saved[-1])["log_history"]
    assert history[0] == _trainer_state(os.path.join(hf_run, "checkpoint-6"))["log_history"][0]
    # ``_globalstep_last_logged`` restarts at 6, as on the HF path: step 8 averages 2 updates.
    hf_sum = sum(record.loss for record in resumed.records[:2])
    assert history[1]["step"] == 8
    assert history[1]["loss"] == pytest.approx(hf_sum / 2, rel=1e-6)


# --------------------------------------------------------------------------- cadence


@pytest.mark.parametrize(
    ("strategy", "max_steps"),
    [("steps", None), ("steps", 5), ("steps", 6), ("epoch", None), ("epoch", 5), ("no", None)],
)
def test_save_cadence_matches_hf(base_dir, tmp_path, strategy, max_steps):
    """The steps ``Trainer._save_checkpoint`` is called at, live, against the native saves."""
    from tests._native_parity import _environment, build_fresh_model, parity_rows

    extra = {"save_strategy": strategy, "logging_steps": 1}
    if strategy == "steps":
        extra["save_steps"] = 3
    fresh = build_fresh_model(base_model=base_dir, rows=parity_rows(), extra_training=extra)
    try:
        trainer = fresh._wrapper.trainer
        if max_steps is not None:
            trainer.args.max_steps = max_steps
        hf_saves = []
        save = trainer._save_checkpoint

        def spy(model, trial):
            hf_saves.append(trainer.state.global_step)
            return save(model, trial)

        trainer._save_checkpoint = spy
        with _environment("cpu"):
            fresh._wrapper.train()
    finally:
        fresh.close()

    run = _train(
        base_dir,
        str(tmp_path),
        strategy=strategy,
        save_steps=3 if strategy == "steps" else None,
        max_steps=max_steps,
        save_total_limit=None,
        lora_dropout=0.0,
    )
    native_saves = [int(os.path.basename(path).split("-")[1]) for path in run.checkpointer.saved]
    assert native_saves == hf_saves
    expected = {
        ("steps", None): [3, 6, 9],
        ("steps", 5): [3, 5],  # the final update, mid-epoch
        ("steps", 6): [3, 6],  # final and periodic at once: saved once
        ("epoch", None): [3, 6, 9],
        ("epoch", 5): [3, 5],  # the epoch end reported when max_steps stops mid-epoch
        ("no", None): [],
    }[(strategy, max_steps)]
    assert native_saves == expected
    if native_saves:
        control = _trainer_state(run.checkpointer.saved[-1])["stateful_callbacks"]
        assert control["TrainerControl"]["args"]["should_training_stop"] is True


# --------------------------------------------------------------------------- units


@pytest.fixture()
def lora():
    """A tiny LoRA model, its optimizer and scheduler, and a checkpointer factory."""
    from peft import LoraConfig, get_peft_model

    from soup_cli.trainer.native.optim import build_optimizer, build_scheduler, plan_steps
    from tests._tiny_hf_models import build_llama, build_tokenizer

    tokenizer = build_tokenizer()
    torch.manual_seed(7)
    config = LoraConfig(
        r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], lora_dropout=0.0,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(build_llama(tokenizer), config)
    for name, param in model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(param)  # non-zero, so a reload is visible
    optimizer = build_optimizer(model, name="adamw_torch", lr=1e-2, weight_decay=0.01)
    scheduler = build_scheduler(
        optimizer, name="linear", num_warmup_steps=2, num_training_steps=9
    )
    plan = plan_steps(7, 3, 3)

    def checkpointer(output_dir, **kwargs):
        from soup_cli.trainer.native.checkpoint import DataOrder, NativeCheckpointer

        arguments = {
            "output_dir": str(output_dir),
            "plan": plan,
            "strategy": "no",
            "save_steps": None,
            "logging_steps": 2,
            "train_batch_size": 2,
            "data_order": DataOrder(num_rows=13, seed=SEED, data_seed=None, sampling="random"),
            "tokenizer": tokenizer,
            **kwargs,
        }
        return NativeCheckpointer(model, optimizer, scheduler, **arguments)

    return SimpleNamespace(
        model=model, optimizer=optimizer, scheduler=scheduler, plan=plan,
        checkpointer=checkpointer, tokenizer=tokenizer,
    )


def _adam_steps(lora, count):
    for _ in range(count):
        for param in lora.model.parameters():
            if param.requires_grad:
                param.grad = torch.randn_like(param)
        lora.optimizer.step()
        lora.scheduler.step()
        lora.model.zero_grad()


@pytest.fixture()
def checkpoint(lora, tmp_path):
    """A valid ``checkpoint-4`` of the tiny LoRA model (4 Adam steps, epoch 1 + 3/7)."""
    _adam_steps(lora, 4)
    return lora.checkpointer(tmp_path / "out").save(1 + 3 / 7, 4)


def _copy(checkpoint, tmp_path, name="checkpoint-4"):
    target = tmp_path / "copies" / name
    shutil.copytree(checkpoint, target)
    return str(target)


def _record(step, losses, epoch=None, grad_norm=0.5, learning_rate=1e-3):
    from soup_cli.trainer.native.contract import StepRecord

    return StepRecord(
        step=step,
        epoch=step / 3 if epoch is None else epoch,
        loss=float(sum(losses)),
        grad_norm=grad_norm,
        learning_rate=learning_rate,
        num_batches=len(losses),
        divisor=1,
        losses=tuple(losses),
    )


@pytest.mark.parametrize(
    "missing",
    [
        "adapter_model.safetensors",
        "adapter_config.json",
        "optimizer.pt",
        "scheduler.pt",
        "rng_state.pth",
        "trainer_state.json",
    ],
)
def test_a_missing_state_file_is_refused(checkpoint, tmp_path, missing):
    from soup_cli.trainer.native.checkpoint import read_checkpoint

    path = _copy(checkpoint, tmp_path)
    os.remove(os.path.join(path, missing))
    shown = "adapter_model.safetensors or adapter_model.bin" if "adapter_model" in missing else (
        missing
    )
    with pytest.raises(ValueError, match=f"checkpoint-4: missing {shown}; refusing to resume"):
        read_checkpoint(path)


@pytest.mark.parametrize(
    "broken",
    [
        "adapter_model.safetensors",
        "adapter_config.json",
        "optimizer.pt",
        "scheduler.pt",
        "rng_state.pth",
        "trainer_state.json",
        "native_state.json",
    ],
)
def test_an_unreadable_state_file_is_refused(checkpoint, tmp_path, broken):
    from soup_cli.trainer.native.checkpoint import read_checkpoint

    path = _copy(checkpoint, tmp_path)
    with open(os.path.join(path, broken), "wb") as handle:
        handle.write(b"\x00not what it should be")
    with pytest.raises(ValueError, match=f"checkpoint-4: {broken} is unreadable"):
        read_checkpoint(path)


def test_an_adapter_bin_is_accepted(checkpoint, tmp_path, lora):
    from safetensors.torch import load_file

    from soup_cli.trainer.native.checkpoint import load_adapter, read_checkpoint

    path = _copy(checkpoint, tmp_path)
    weights = load_file(os.path.join(path, "adapter_model.safetensors"))
    os.remove(os.path.join(path, "adapter_model.safetensors"))
    torch.save(weights, os.path.join(path, "adapter_model.bin"))
    state = read_checkpoint(path)
    assert state.adapter_weights == "adapter_model.bin"
    load_adapter(lora.model, state)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("full-model", r"holds full-model weights \(model.safetensors\)"),
        ("adapter-subdir", r"holds adapters in sub-directories \(other\)"),
        ("native-format", "native_state.json has format 2; this version reads format 1 only"),
        ("native-fields", "native_state.json has no numeric 'pending_loss'"),
        ("wrong-step", "trainer_state.json says global_step=5"),
        ("rng-keys", "rng_state.pth has no numpy state"),
        ("not-a-dir", "is not a directory"),
    ],
)
def test_a_bad_checkpoint_is_refused(checkpoint, tmp_path, change, message):
    from soup_cli.trainer.native.checkpoint import read_checkpoint

    path = _copy(checkpoint, tmp_path)
    if change == "full-model":
        shutil.copy(os.path.join(path, "adapter_model.safetensors"), os.path.join(
            path, "model.safetensors"
        ))
    elif change == "adapter-subdir":
        os.makedirs(os.path.join(path, "other"))
        shutil.copy(os.path.join(path, "adapter_model.safetensors"), os.path.join(path, "other"))
    elif change in ("native-format", "native-fields", "wrong-step"):
        name = "trainer_state.json" if change == "wrong-step" else "native_state.json"
        with open(os.path.join(path, name), encoding="utf-8") as handle:
            content = json.load(handle)
        if change == "native-format":
            content["format"] = 2
        elif change == "native-fields":
            del content["pending_loss"]
        else:
            content["global_step"] = 5
        with open(os.path.join(path, name), "w", encoding="utf-8") as handle:
            json.dump(content, handle)
    elif change == "rng-keys":
        from soup_cli.trainer.native.checkpoint import _torch_load

        rng = _torch_load(os.path.join(path, "rng_state.pth"), numpy_globals=True)
        del rng["numpy"]
        torch.save(rng, os.path.join(path, "rng_state.pth"))
    else:
        path = os.path.join(path, "optimizer.pt")
    with pytest.raises(ValueError, match=message):
        read_checkpoint(path)


def test_rng_state_is_read_without_pickle(checkpoint, tmp_path):
    """``weights_only=True``: an arbitrary object in ``rng_state.pth`` is refused."""
    from soup_cli.trainer.native.checkpoint import read_checkpoint

    path = _copy(checkpoint, tmp_path)
    torch.save(
        {"python": (3, (1,), None), "numpy": SimpleNamespace(), "cpu": torch.get_rng_state()},
        os.path.join(path, "rng_state.pth"),
    )
    with pytest.raises(ValueError, match="rng_state.pth is unreadable"):
        read_checkpoint(path)


def test_the_files_written(checkpoint):
    assert sorted(os.listdir(checkpoint)) == [
        "README.md",
        "adapter_config.json",
        "adapter_model.safetensors",
        "native_state.json",
        "optimizer.pt",
        "rng_state.pth",
        "scheduler.pt",
        "tokenizer.json",
        "tokenizer_config.json",
        "trainer_state.json",
    ]
    with open(os.path.join(checkpoint, "native_state.json"), encoding="utf-8") as handle:
        assert json.load(handle) == {
            "format": 1,
            "data": {
                "batches_per_epoch": 7,
                "accumulation": 3,
                "num_rows": 13,
                "seed": SEED,
                "data_seed": None,
                "sampling": "random",
            },
            "pending_loss": 0.0,
            "last_logged_step": 0,
        }


@pytest.mark.parametrize("bf16", [False, True], ids=["float32", "bfloat16"])
def test_load_adapter_keeps_the_parameters(lora, tmp_path, bf16):
    from soup_cli.trainer.native.checkpoint import load_adapter, read_checkpoint

    if bf16:
        for param in lora.model.parameters():
            if param.requires_grad:
                param.data = param.data.to(torch.bfloat16)
    path = lora.checkpointer(tmp_path).save(1.0, 3)
    saved = {
        name: param.detach().clone()
        for name, param in lora.model.named_parameters()
        if param.requires_grad
    }
    before = {name: param for name, param in lora.model.named_parameters() if param.requires_grad}
    with torch.no_grad():
        for param in before.values():
            param.add_(1.0)
    load_adapter(lora.model, read_checkpoint(path))
    after = {name: param for name, param in lora.model.named_parameters() if param.requires_grad}
    assert after.keys() == before.keys()
    for name, param in after.items():
        assert param is before[name]
        assert param.requires_grad
        assert param.dtype == (torch.bfloat16 if bf16 else torch.float32)
        assert param.device == saved[name].device
        assert torch.equal(param, saved[name]), name


def test_load_adapter_refusals(lora, checkpoint, tmp_path):
    from peft import LoraConfig

    from soup_cli.trainer.native.checkpoint import load_adapter, read_checkpoint

    state = read_checkpoint(checkpoint)
    with pytest.raises(ValueError, match="LlamaForCausalLM is not a peft.PeftModel"):
        load_adapter(lora.model.get_base_model(), state)

    path = _copy(checkpoint, tmp_path)
    with open(os.path.join(path, "adapter_config.json"), encoding="utf-8") as handle:
        config = json.load(handle)
    config["lora_alpha"] = 16
    with open(os.path.join(path, "adapter_config.json"), "w", encoding="utf-8") as handle:
        json.dump(config, handle)
    with pytest.raises(ValueError, match="lora_alpha: checkpoint 16, model 8"):
        load_adapter(lora.model, read_checkpoint(path))

    lora.model.add_adapter("other", LoraConfig(r=2, target_modules=["q_proj"]))
    lora.model.base_model.set_adapter(["default", "other"])
    with pytest.raises(ValueError, match=r"2 active adapters \(default, other\)"):
        load_adapter(lora.model, state)


def test_optimizer_and_scheduler_round_trip(lora, checkpoint):
    from soup_cli.trainer.native.checkpoint import read_checkpoint, restore_optimizer_and_scheduler
    from soup_cli.trainer.native.optim import build_optimizer, build_scheduler

    optimizer = build_optimizer(lora.model, name="adamw_torch", lr=1e-2, weight_decay=0.01)
    scheduler = build_scheduler(optimizer, name="linear", num_warmup_steps=2, num_training_steps=9)
    state = read_checkpoint(checkpoint)
    restore_optimizer_and_scheduler(state, optimizer, scheduler)
    ours, theirs = optimizer.state_dict(), lora.optimizer.state_dict()
    assert ours["param_groups"] == theirs["param_groups"]
    assert ours["state"].keys() == theirs["state"].keys()
    for index, values in theirs["state"].items():
        for key, value in values.items():
            assert torch.equal(ours["state"][index][key], value), (index, key)
    assert scheduler.state_dict() == lora.scheduler.state_dict()
    assert scheduler.get_last_lr() == lora.scheduler.get_last_lr()

    # The loaded tensors are copies: stepping does not change what was read.
    exp_avg = state.optimizer_state["state"][0]["exp_avg"].clone()
    _adam_steps(SimpleNamespace(model=lora.model, optimizer=optimizer, scheduler=scheduler), 1)
    assert torch.equal(state.optimizer_state["state"][0]["exp_avg"], exp_avg)


def test_a_mismatched_optimizer_state_is_refused(lora, checkpoint):
    from soup_cli.trainer.native.checkpoint import read_checkpoint, restore_optimizer_and_scheduler

    state = read_checkpoint(checkpoint)
    trainable = [param for param in lora.model.parameters() if param.requires_grad]

    def pair(groups):
        optimizer = torch.optim.AdamW(groups, lr=1e-2)
        return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)

    one_group = pair([{"params": trainable}])
    with pytest.raises(ValueError, match="optimizer.pt has 2 parameter groups, the optimizer 1"):
        restore_optimizer_and_scheduler(state, *one_group)
    fewer = pair([{"params": trainable[:-1]}, {"params": []}])
    with pytest.raises(ValueError, match="group 0 has 8 parameters, the optimizer's 7"):
        restore_optimizer_and_scheduler(state, *fewer)
    reordered = pair([{"params": trainable[1:] + trainable[:1]}, {"params": []}])
    with pytest.raises(ValueError, match="state 'exp_avg' of parameter 0 has shape"):
        restore_optimizer_and_scheduler(state, *reordered)
    assert all(not optimizer.state for optimizer, _ in (one_group, fewer, reordered))


def test_rng_round_trip(lora, tmp_path):
    import random

    import numpy as np

    from soup_cli.trainer.native.checkpoint import read_checkpoint, resume_point

    random.seed(1)
    np.random.seed(2)
    torch.manual_seed(3)
    random.random(), np.random.rand(), torch.rand(1)  # not at the seed's start
    path = lora.checkpointer(tmp_path).save(1.0, 3)

    def draws():
        return random.random(), float(np.random.rand()), torch.rand(4).tolist()

    expected = draws()
    point = resume_point(
        read_checkpoint(path),
        lora.plan,
        device="cpu",
        train_batch_size=2,
        data_order=lora.checkpointer(tmp_path).data_order,
    )
    draws()
    point.restore_rng()
    assert draws() == expected


def test_resume_point_position(lora, tmp_path):
    from soup_cli.trainer.native.checkpoint import DataOrder, read_checkpoint, resume_point
    from soup_cli.trainer.native.optim import plan_steps

    order = DataOrder(num_rows=13, seed=SEED, data_seed=None, sampling="random")
    checkpointer = lora.checkpointer(tmp_path)
    for step, position in [(3, (1, 0)), (4, (1, 3)), (8, (2, 6)), (9, (3, 0))]:
        point = resume_point(
            read_checkpoint(checkpointer.save(step / 3, step)),
            lora.plan,
            device="cpu",
            train_batch_size=2,
            data_order=order,
        )
        assert (point.step, point.epoch_index, point.batches_done) == (step, *position)

    # Extending the run (more steps than the checkpoint recorded) is allowed.
    longer = plan_steps(7, 3, 5)
    assert resume_point(
        read_checkpoint(checkpointer.saved[-1]), longer, device="cpu", train_batch_size=2,
        data_order=order,
    ).step == 9


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"plan": "shorter"}, "global_step=4 is past this run's 3 steps"),
        ({"train_batch_size": 4}, "train_batch_size=2, this run uses 4"),
        ({"plan": "other-batches"}, "batches_per_epoch: checkpoint 7, this run 8"),
        ({"plan": "other-accumulation"}, "accumulation: checkpoint 3, this run 1"),
        ({"order": {"num_rows": 14}}, "num_rows: checkpoint 13, this run 14"),
        ({"order": {"seed": 5}}, f"seed: checkpoint {SEED}, this run 5"),
        ({"order": {"data_seed": 9}}, "data_seed: checkpoint None, this run 9"),
        ({"order": {"sampling": "sequential"}}, "sampling: checkpoint 'random', this run"),
        ({"order": {"seed": None}}, f"seed: checkpoint {SEED}, this run None"),
        ({"device": "cuda"}, "rng_state.pth has no 'cuda' state for a CUDA run"),
        ({"train_batch_size": True}, "train_batch_size=True must be an int >= 1"),
    ],
)
def test_resume_point_refusals(checkpoint, kwargs, message, monkeypatch):
    from soup_cli.trainer.native.checkpoint import DataOrder, read_checkpoint, resume_point
    from soup_cli.trainer.native.optim import plan_steps

    plans = {
        None: plan_steps(7, 3, 3),
        "shorter": plan_steps(7, 3, 3, max_steps=3),
        "other-batches": plan_steps(8, 3, 3),
        "other-accumulation": plan_steps(7, 1, 3),
    }
    order = {"num_rows": 13, "seed": SEED, "data_seed": None, "sampling": "random"}
    order.update(kwargs.get("order", {}))
    state = read_checkpoint(checkpoint)
    if "cuda" in state.rng_state:  # written on a CUDA host
        del state.rng_state["cuda"]
    with pytest.raises(ValueError, match=message):
        resume_point(
            state,
            plans[kwargs.get("plan")],
            device=kwargs.get("device", "cpu"),
            train_batch_size=kwargs.get("train_batch_size", 2),
            data_order=DataOrder(**order),
        )


def test_a_cuda_rng_entry_is_ignored_on_a_cpu_run(checkpoint, monkeypatch):
    from soup_cli.trainer.native.checkpoint import DataOrder, read_checkpoint, resume_point

    state = read_checkpoint(checkpoint)
    state.rng_state["cuda"] = torch.zeros(4, dtype=torch.uint8)  # garbage: must not be used
    calls = []
    monkeypatch.setattr(torch.cuda.random, "set_rng_state", lambda *a, **k: calls.append(a))
    point = resume_point(
        state, _plan(), device="cpu", train_batch_size=2,
        data_order=DataOrder(num_rows=13, seed=SEED, data_seed=None, sampling="random"),
    )
    point.restore_rng()
    assert calls == []


def _plan():
    from soup_cli.trainer.native.optim import plan_steps

    return plan_steps(7, 3, 3)


def test_log_history_aggregates_like_the_trainer(lora, tmp_path):
    """``loss`` = float32 running sum of micro-batch losses / updates since the last entry."""
    checkpointer = lora.checkpointer(tmp_path, logging_steps=2)
    losses = [[0.1, 0.2, 0.30000001], [0.7, 1e-8, 3.3], [0.5], [2.25, 0.125, 1 / 3]]
    for step, window in enumerate(losses, start=1):
        checkpointer.after_step(_record(step, window, epoch=step / 3, grad_norm=step / 10))

    def float32_sum(values):
        total = torch.tensor(0.0, dtype=torch.float32)
        for value in values:
            total += torch.tensor(value, dtype=torch.float32)
        return float(total)

    assert checkpointer.log_history == [
        {
            "loss": float32_sum(losses[0] + losses[1]) / 2,
            "grad_norm": 0.2,
            "learning_rate": 1e-3,
            "epoch": 2 / 3,
            "step": 2,
        },
        {
            "loss": float32_sum(losses[2] + losses[3]) / 2,
            "grad_norm": 0.4,
            "learning_rate": 1e-3,
            "epoch": 4 / 3,
            "step": 4,
        },
    ]
    assert list(checkpointer.log_history[0]) == [
        "loss", "grad_norm", "learning_rate", "epoch", "step",
    ]


def test_a_nan_loss_adds_the_running_average(lora, tmp_path):
    """``logging_nan_inf_filter``: ``tr_loss += tr_loss / (1 + global_step - last_logged)``."""
    checkpointer = lora.checkpointer(tmp_path, logging_steps=3)
    checkpointer.after_step(_record(1, [1.0, 2.0]))
    checkpointer.after_step(_record(2, [float("nan"), 1.0]))
    checkpointer.after_step(_record(3, [float("inf")]))
    # step 2: 3 + 3 / 2 = 4.5, + 1 = 5.5; step 3: 5.5 + 5.5 / 3
    expected = float(torch.tensor(5.5) + torch.tensor(5.5) / 3)
    assert checkpointer.log_history[0]["loss"] == expected / 3


def test_the_pending_sum_survives_a_resume(lora, tmp_path):
    from soup_cli.trainer.native.checkpoint import read_checkpoint

    windows = [[0.1, 0.2], [0.3], [0.7, 0.11], [0.5], [0.13, 0.17], [0.19]]
    straight = lora.checkpointer(tmp_path / "straight", logging_steps=4)
    for step, window in enumerate(windows, start=1):
        straight.after_step(_record(step, window))

    first = lora.checkpointer(tmp_path / "first", logging_steps=4)
    for step, window in enumerate(windows[:3], start=1):
        first.after_step(_record(step, window))
    state = read_checkpoint(first.save(1.0, 3))
    second = lora.checkpointer(tmp_path / "second", logging_steps=4, resumed_from=state)
    for step, window in enumerate(windows[3:], start=4):
        second.after_step(_record(step, window))
    assert second.log_history == straight.log_history
    assert second._native_state() == straight._native_state()


@pytest.mark.requires_symlink
def test_rotation_keeps_the_newest_and_deletes_only_numbered_checkpoints(tmp_path):
    from transformers.trainer_utils import rotate_checkpoints as hf_rotate

    from soup_cli.trainer.native.checkpoint import rotate_checkpoints

    outside = tmp_path / "outside"
    outside.mkdir()

    def layout(root, extras):
        root.mkdir()
        for step in (1, 2, 10, 3, 4):
            (root / f"checkpoint-{step}").mkdir()
        if extras:
            for name in ("checkpoint-best", "checkpoint-5x", "other", ".native-checkpoint-9.x"):
                (root / name).mkdir()
            (root / "checkpoint-7").write_text("a file")
            (root / "checkpoint-0").symlink_to(outside, target_is_directory=True)

    def survivors(root):
        return sorted(name for name in os.listdir(root))

    for by_mtime in (False, True):
        mine, theirs = tmp_path / f"mine-{by_mtime}", tmp_path / f"theirs-{by_mtime}"
        layout(mine, extras=True)
        layout(theirs, extras=False)
        if by_mtime:  # newest first by time, so time and step order disagree
            for root in (mine, theirs):
                for age, step in enumerate((10, 4, 3, 2, 1)):
                    os.utime(root / f"checkpoint-{step}", (1e9 - 100 * age, 1e9 - 100 * age))
        deleted = rotate_checkpoints(str(mine), 3)
        hf_rotate(str(theirs), 3, best_model_checkpoint=None, use_mtime=True)
        numbered = [name for name in survivors(mine) if name.startswith("checkpoint-")]
        assert sorted(set(numbered) - {"checkpoint-best", "checkpoint-5x", "checkpoint-7",
                                       "checkpoint-0"}) == survivors(theirs)
        assert len(deleted) == 2
        # By step: 3, 4, 10 are the newest. By time: 10, 4, 3 were written last.
        assert survivors(theirs) == ["checkpoint-10", "checkpoint-3", "checkpoint-4"]
        for name in ("checkpoint-best", "checkpoint-5x", "other", ".native-checkpoint-9.x",
                     "checkpoint-7", "checkpoint-0"):
            assert os.path.lexists(mine / name), name
    assert outside.exists()

    assert rotate_checkpoints(str(tmp_path / "mine-False"), None) == []
    assert rotate_checkpoints(str(tmp_path / "mine-False"), 0) == []


def test_rotation_mtime_order_wins_over_step_order(tmp_path):
    from transformers.trainer_utils import rotate_checkpoints as hf_rotate

    from soup_cli.trainer.native.checkpoint import rotate_checkpoints

    for root in (tmp_path / "mine", tmp_path / "theirs"):
        root.mkdir()
        for age, step in enumerate((1, 2, 3, 4, 5)):  # checkpoint-1 is the newest
            (root / f"checkpoint-{step}").mkdir()
            os.utime(root / f"checkpoint-{step}", (1e9 - 100 * age, 1e9 - 100 * age))
    rotate_checkpoints(str(tmp_path / "mine"), 3)
    hf_rotate(str(tmp_path / "theirs"), 3, use_mtime=True)
    assert sorted(os.listdir(tmp_path / "mine")) == sorted(os.listdir(tmp_path / "theirs")) == [
        "checkpoint-1", "checkpoint-2", "checkpoint-3",
    ]


def test_saving_rotates_to_the_limit(lora, tmp_path):
    checkpointer = lora.checkpointer(tmp_path, save_total_limit=3)
    for step in range(1, 6):
        checkpointer.save(step / 3, step)
    assert sorted(os.listdir(tmp_path)) == ["checkpoint-3", "checkpoint-4", "checkpoint-5"]


def test_a_failed_save_leaves_no_checkpoint(lora, tmp_path, monkeypatch):
    checkpointer = lora.checkpointer(tmp_path / "out")
    checkpointer.save(1.0, 3)

    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(lora.tokenizer, "save_pretrained", fail)
    with pytest.raises(OSError, match="disk full"):
        checkpointer.save(4 / 3, 4)
    assert os.listdir(tmp_path / "out") == ["checkpoint-3"]
    assert checkpointer.saved == [str(tmp_path / "out" / "checkpoint-3")]


def test_saving_the_same_step_again_replaces_it(lora, tmp_path):
    checkpointer = lora.checkpointer(tmp_path, logging_steps=1)
    first = checkpointer.save(1.0, 3)
    checkpointer.after_step(_record(3, [0.5]))
    assert checkpointer.save(1.0, 3) == first
    assert os.listdir(tmp_path) == ["checkpoint-3"]
    assert len(_trainer_state(first)["log_history"]) == 1


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"strategy": "best"}, "save strategy 'best' is not supported"),
        ({"strategy": "steps", "save_steps": None}, "save_steps=None must be an int >= 0"),
        ({"strategy": "steps", "save_steps": True}, "save_steps=True must be an int >= 0"),
        ({"strategy": "epoch", "save_steps": 5}, "save_steps=5 means nothing for 'epoch'"),
        ({"logging_steps": 0}, "logging_steps=0 must be an int >= 1"),
        ({"logging_steps": True}, "logging_steps=True must be an int >= 1"),
        ({"train_batch_size": 2.0}, "train_batch_size=2.0 must be an int >= 1"),
        ({"save_total_limit": True}, "save_total_limit=True must be an int or None"),
        ({"plan": (7, 3)}, "plan must be a StepPlan"),
        ({"data_order": {"seed": 1}}, "data_order must be a DataOrder"),
    ],
)
def test_checkpointer_argument_refusals(lora, tmp_path, kwargs, message):
    with pytest.raises(ValueError, match=message):
        lora.checkpointer(tmp_path, **kwargs)


def test_checkpointer_refuses_a_model_without_an_adapter(lora, tmp_path):
    from soup_cli.trainer.native.checkpoint import NativeCheckpointer

    with pytest.raises(ValueError, match="is not a peft.PeftModel"):
        NativeCheckpointer(
            lora.model.get_base_model(), lora.optimizer, lora.scheduler,
            output_dir=str(tmp_path), plan=lora.plan, strategy="no", save_steps=None,
            logging_steps=1, train_batch_size=2,
        )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"seed": True}, "seed=True"),
        ({"num_rows": 1.0}, "num_rows=1.0"),
        ({"sampling": 1}, "sampling=1"),
    ],
)
def test_data_order_refusals(kwargs, message):
    from soup_cli.trainer.native.checkpoint import DataOrder

    with pytest.raises(ValueError, match=message):
        DataOrder(**kwargs)
