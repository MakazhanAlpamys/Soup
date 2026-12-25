"""Explicit local Trainer resume through the public CLI, with real CPU checkpoints."""

import json
import shutil
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from soup_cli.cli import app


@pytest.fixture(params=["sft", "pretrain"])
def cpu_training(request, tmp_path, monkeypatch):
    pytest.importorskip("trl")
    pytest.importorskip("datasets")
    from transformers import Trainer, TrainerCallback

    from tests.test_issue341_seed_and_fullft import _ROWS, _tiny_llama_dir
    from tests.test_stream_resume_exact import _cpu_only

    task = request.param
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("SOUP_DB_PATH", str(tmp_path / "runs.db"))
    with _cpu_only():
        base = _tiny_llama_dir(tmp_path)
        data = {"train": "data.jsonl", "val_split": 0, "max_length": 64}
        if task == "sft":
            data["chat_template"] = "chatml"
            rows = [{"messages": [{"role": "user", "content": user},
                                  {"role": "assistant", "content": reply}]}
                    for user, reply in _ROWS[:4]]
            lora = {"r": 0}
        else:
            rows = [{"text": f"{user} {reply}"} for user, reply in _ROWS[:4]]
            lora = {"r": 4, "alpha": 8, "dropout": 0, "target_modules": ["q_proj", "v_proj"]}
        Path("data.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows),
                                      encoding="utf-8")

        before = []

        class Trace(TrainerCallback):
            def on_train_begin(self, args, state, control, optimizer, lr_scheduler, **kwargs):
                assert args.device.type == "cpu"
                before.append((state.global_step, len(optimizer.state), lr_scheduler.last_epoch))

        original_train = Trainer.train

        def observed_train(trainer, *args, **kwargs):
            trainer.add_callback(Trace())
            return original_train(trainer, *args, **kwargs)

        monkeypatch.setattr(Trainer, "train", observed_train)

        def invoke(output, *options):
            config = {
                "task": task, "base": base, "backend": "transformers", "output": output,
                "data": data,
                "training": {"lisa_enabled": False, "quantization": "none", "lora": lora,
                             "seed": 123, "batch_size": 1, "gradient_accumulation_steps": 1,
                             "epochs": 1, "save_steps": 2, "lr": 0.001, "warmup_ratio": 0,
                             "optimizer": "adamw_torch", "gradient_checkpointing": False,
                             "rewind_log": False},
            }
            Path("soup.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
            return CliRunner().invoke(app, ["train", "--config", "soup.yaml", "--yes", *options])

        yield task, invoke, before


@pytest.mark.parametrize("missing", ["optimizer.pt", "scheduler.pt", None])
def test_explicit_resume_with_real_trainer_checkpoint(cpu_training, missing):
    from safetensors.torch import load_file

    task, invoke, before = cpu_training
    reference = invoke("reference")
    assert reference.exit_code == 0, (reference.output, reference.exception)
    assert before == [(0, 0, 0)]
    before.clear()

    checkpoint, = Path("reference").rglob("checkpoint-2")
    source = Path("saved[bold]")  # A copied/renamed checkpoint and a literal Rich tag.
    shutil.copytree(checkpoint, source)
    if missing:
        (source / missing).unlink()
    resumed = invoke("resumed", "--resume", str(source))
    if missing:
        assert resumed.exit_code == 1, resumed.output
        assert f"Resuming from: {source}" in resumed.output
        assert f"Cannot resume from {source}: missing {missing}" in resumed.output
        assert before == []  # Refused before on_train_begin, hence before any resumed update.
        return

    assert resumed.exit_code == 0, (resumed.output, resumed.exception)
    (step, slots, epoch), = before
    assert (step, epoch) == (2, 2)
    assert slots > 0
    name = "model.safetensors" if task == "sft" else "adapter_model.safetensors"
    expected, = Path("reference").rglob(f"checkpoint-4/{name}")
    actual, = Path("resumed").rglob(f"checkpoint-4/{name}")
    left, right = load_file(expected), load_file(actual)
    assert left.keys() == right.keys()
    assert all(left[key].equal(right[key]) for key in left)


def _missing(checkpoint, **overrides):
    from soup_cli.utils.trainer_resume import missing_trainer_resume_file

    options = dict(task="sft", backend="transformers", processes=1, deepspeed=None, fsdp=None)
    options.update(overrides)
    return missing_trainer_resume_file(checkpoint, **options)


def _files(directory, names):
    for name in names:
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()


@pytest.mark.parametrize(("extra", "expected"), [
    (["optimizer.pt", "scheduler.pt"], None),
    ([], None),  # Model-only save, or both files removed by runs clean.
    (["scheduler.pt"], "optimizer.pt"),
    (["optimizer.pt"], "scheduler.pt"),
    (["scheduler.pt", "optimizer-notes.txt"], "optimizer.pt"),
    (["scheduler.pt", "rng_state_backup.pth"], "optimizer.pt"),
    (["scheduler.pt", "optimizer_backup.bin"], "optimizer.pt"),
    (["scheduler.pt", "optimizer.pt_backup"], "optimizer.pt"),
    (["optimizer.pt", "global_step_notes/notes.txt"], "scheduler.pt"),
    (["scheduler.pt", "model.safetensors.index.json/notes.txt"], "optimizer.pt"),
    (["scheduler.pt", "optimizer.bin/notes.txt"], "optimizer.pt"),
    (["scheduler.pt", "optimizer_0/adapter_model.safetensors"], "optimizer.pt"),
    (["scheduler.pt", "results.distcp/notes.txt"], "optimizer.pt"),
    (["scheduler.pt", "global_step4/mp_rank_00_model_states.pt"], None),
    (["scheduler.pt", "global_step_final/mp_rank_00_model_states.pt"], None),
    (["scheduler.pt", "pytorch_model_fsdp_0/.metadata", "optimizer_0/.metadata"], None),
    (["scheduler.pt", "pytorch_model_fsdp_0_1.bin"], None),
    (["scheduler.pt", "__0_0.distcp"], None),
    (["scheduler.pt", "optimizer_0/.metadata"], None),
    (["scheduler.pt", "optimizer.bin"], None),
    (["scheduler.pt", "rank0-of-2-optimizer.pt"], None),
    (["optimizer.pt", "rng_state_0.pth"], None),
    (["scheduler.pt", "optimizer.pt_0"], None),
    (["scheduler.pt", "optimizer.pt_1_0"], None),
    (["scheduler.pt", "model.safetensors.index.json"], None),
    (["scheduler.pt", "pytorch_model.bin.index.json"], None),
])
def test_state_layouts(tmp_path, extra, expected):
    # Include ordinary weights so the exclusion must actually detect the alternate state.
    _files(tmp_path, ["model.safetensors", "trainer_state.json", *extra])
    assert _missing(str(tmp_path)) == expected


@pytest.mark.parametrize(("files", "expected"), [
    (["adapter_model.safetensors", "adapter_config.json"], None),  # Plain export
    (["adapter_model.safetensors", "scheduler.pt"], None),  # No Trainer state
    (["trainer_state.json", "scheduler.pt"], None),  # Unidentified payload
    (["trainer_state.json", "pytorch_model.bin", "optimizer.pt"], "scheduler.pt"),
    (["trainer_state.json", "named/adapter_model.safetensors", "scheduler.pt"], "optimizer.pt"),
])
def test_checkpoint_identity(tmp_path, files, expected):
    _files(tmp_path, files)
    assert _missing(str(tmp_path)) == expected


@pytest.mark.parametrize("overrides", [
    {"task": "dpo"}, {"backend": "mlx"}, {"backend": "unsloth"}, {"processes": 2},
    {"deepspeed": "ds.json"}, {"fsdp": "full_shard"},
])
def test_other_loaders_own_the_same_partial_checkpoint(tmp_path, overrides):
    _files(tmp_path, ["model.safetensors", "trainer_state.json", "scheduler.pt"])
    assert _missing(str(tmp_path), **overrides) is None


@pytest.mark.parametrize("key", ["WORLD_SIZE", "PMI_SIZE", "OMPI_COMM_WORLD_SIZE",
                                 "MV2_COMM_WORLD_SIZE"])
def test_launcher_size_before_accelerate_initializes(tmp_path, monkeypatch, key):
    _files(tmp_path, ["model.safetensors", "trainer_state.json", "scheduler.pt"])
    for env_key in ("WORLD_SIZE", "PMI_SIZE", "OMPI_COMM_WORLD_SIZE", "MV2_COMM_WORLD_SIZE"):
        monkeypatch.delenv(env_key, raising=False)
    monkeypatch.setenv(key, "2")
    assert _missing(str(tmp_path)) is None
    monkeypatch.setenv(key, "1")
    assert _missing(str(tmp_path)) == "optimizer.pt"


@pytest.mark.parametrize("key", ["ACCELERATE_USE_DEEPSPEED", "ACCELERATE_USE_FSDP"])
def test_accelerate_plugin_without_soup_flags(tmp_path, monkeypatch, key):
    _files(tmp_path, ["model.safetensors", "trainer_state.json", "scheduler.pt"])
    monkeypatch.setenv(key, "True")
    assert _missing(str(tmp_path)) is None
    monkeypatch.setenv(key, "false")
    assert _missing(str(tmp_path)) == "optimizer.pt"


@pytest.mark.parametrize(("value", "expected"), [
    ("1", None), ("YES", None), ("on", None), ("t", None), ("y", None),
    ("invalid", None), ("", None), ("0", "optimizer.pt"), ("off", "optimizer.pt"),
])
def test_transformers_deepspeed_environment(tmp_path, monkeypatch, value, expected):
    _files(tmp_path, ["model.safetensors", "trainer_state.json", "scheduler.pt"])
    monkeypatch.setenv("ACCELERATE_USE_DEEPSPEED", value)
    assert _missing(str(tmp_path)) == expected


def test_auto_keyword_and_explicit_directory_named_auto(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _files(tmp_path / "auto", ["model.safetensors", "trainer_state.json", "scheduler.pt"])
    for option in (None, "", "auto", "AuTo"):
        assert _missing(option) is None
    assert _missing("./auto") == "optimizer.pt"


@pytest.mark.parametrize("mode", ["auto", "hub"])
def test_automatic_resume_skips_the_explicit_local_check(tmp_path, monkeypatch, mode):
    from soup_cli.commands import train as train_command

    monkeypatch.chdir(tmp_path)
    checkpoint = Path("out/checkpoint-4")
    _files(checkpoint, ["model.safetensors", "trainer_state.json", "scheduler.pt"])
    Path("config.yaml").write_text(yaml.safe_dump({
        "base": "fixture/model", "backend": "transformers", "output": "out",
        "data": {"train": "train.jsonl"}, "training": {"quantization": "none"},
    }), encoding="utf-8")
    monkeypatch.setattr(train_command, "detect_device", lambda **_: ("cpu", "CPU"))
    cpu_info = {"memory_total": "N/A", "memory_total_bytes": 0, "gpu_count": 0}
    monkeypatch.setattr(train_command, "get_gpu_info", lambda **_: cpu_info)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    if mode == "auto":
        options = ["--resume", "AuTo"]
    else:
        options = ["--hf-resume", "--push-as", "fixture/test"]
        monkeypatch.setenv("HF_TOKEN", "test-only")
        monkeypatch.setattr("soup_cli.monitoring.hf_push.prepare_hf_resume",
                            lambda **_: str(checkpoint))

    class ReachedDataLoadingError(Exception):
        pass

    def stop_before_training(*args, **kwargs):
        raise ReachedDataLoadingError

    monkeypatch.setattr(train_command, "load_dataset", stop_before_training)
    result = CliRunner().invoke(app, ["train", "--config", "config.yaml", "--yes", *options])
    assert str(checkpoint) in result.output, result.output
    assert isinstance(result.exception, ReachedDataLoadingError), (result.output, result.exception)
