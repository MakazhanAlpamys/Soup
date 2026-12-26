"""#3572: soup push / soup export refuse a native MLX adapter by name, before any work."""

from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

import soup_cli.commands.export as export_mod
from soup_cli.cli import app
from tests.conftest import strip_ansi

NEXT_STEP = "soup merge --backend mlx --adapter <dir>"


class _ReachedError(Exception):
    """A stage after the native-adapter check ran."""


def _plain(text):
    return " ".join(strip_ansi(text).split())


def _write(root, name, files):
    path = root / name
    path.mkdir()
    for filename, content in files.items():
        data = json.dumps(content) if isinstance(content, dict) else content
        (path / filename).write_text(data, encoding="utf-8")
    return f"./{name}"


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("COLUMNS", "240")
    (tmp_path / "base").mkdir()
    return {
        # The keys a real native MLX LoRA run writes (mlx-lm 0.32.2), trimmed.
        "native": _write(tmp_path, "native", {
            "adapter_config.json": {
                "fine_tune_type": "lora", "model": "./base", "num_layers": 2,
                "lora_parameters": {"rank": 4, "scale": 2.0, "dropout": 0.05},
            },
            "adapters.safetensors": "weights",
        }),
        "peft": _write(tmp_path, "peft", {
            "adapter_config.json": {
                "peft_type": "LORA", "base_model_name_or_path": "./base", "r": 4,
            },
            "adapter_model.safetensors": "weights",
        }),
        # Native MLX full fine-tune (lora.r: 0) output: a dense checkpoint.
        "dense": _write(tmp_path, "dense", {
            "config.json": {"model_type": "llama"}, "model.safetensors": "weights",
        }),
    }


@pytest.fixture
def push(monkeypatch):
    token_calls = []

    def resolve_token(**kwargs):
        token_calls.append(kwargs)
        return None

    monkeypatch.setattr("soup_cli.utils.hf.resolve_token", resolve_token)

    def run(model):
        result = CliRunner().invoke(app, ["push", "--model", model, "--repo", "someone/x"])
        return result, _plain(result.output), token_calls

    return run


@pytest.fixture
def export(monkeypatch):
    def reached(*args, **kwargs):
        raise _ReachedError

    for name in ("_merge_adapter", "_detect_base_model", "_check_gguf_capabilities"):
        monkeypatch.setattr(export_mod, name, reached)
    monkeypatch.setattr(export_mod, "_transformers_missing", lambda: False)
    monkeypatch.setattr("soup_cli.utils.hubs.apply_hub_to_cli_model", reached)

    def run(model, *extra):
        result = CliRunner().invoke(
            app, ["export", "--model", model, "--output", "out/m.gguf", *extra],
        )
        return result, _plain(result.output)

    return run


def test_push_refuses_native_adapter_before_token_work(dirs, push, tmp_path):
    result, output, token_calls = push(dirs["native"])

    assert result.exit_code == 1, output
    assert "Native MLX adapter detected" in output
    assert NEXT_STEP in output
    assert "Expected adapter_config.json" not in output
    assert token_calls == []


@pytest.mark.parametrize("kind", ["peft", "dense"])
def test_push_still_accepts_peft_and_dense_dirs(dirs, push, kind):
    result, output, token_calls = push(dirs[kind])

    # Past the directory checks; stops only at the missing token.
    assert result.exit_code == 1, output
    assert "No HuggingFace token found" in output
    assert "Native MLX" not in output
    assert len(token_calls) == 1


@pytest.mark.parametrize("extra", [
    (),
    ("--base", "./base"),
    ("--format", "onnx", "--base", "./base"),
    ("--hub", "modelscope", "--base", "org/base"),
])
def test_export_refuses_native_adapter_before_any_work(dirs, export, tmp_path, extra):
    result, output = export(dirs["native"], *extra)

    assert result.exit_code == 1, (output, repr(result.exception))
    assert not isinstance(result.exception, _ReachedError), output
    assert "Native MLX adapter detected" in output
    assert NEXT_STEP in output
    assert "Cannot detect base model" not in output
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("key", ["model", "lora_parameters"])
def test_either_native_key_alone_is_refused(tmp_path, dirs, push, export, key):
    # The shared detector accepts either marker; pin each one on its own.
    config = {"fine_tune_type": "lora", key: {"rank": 4} if key != "model" else "./base"}
    model = _write(tmp_path, f"only_{key}", {
        "adapter_config.json": config, "adapters.safetensors": "weights",
    })
    for result, output in (push(model)[:2], export(model)):
        assert result.exit_code == 1, output
        assert "Native MLX adapter detected" in output


@pytest.mark.parametrize("kind", ["peft", "dense"])
def test_export_still_proceeds_for_peft_and_dense_dirs(dirs, export, kind):
    extra = ("--base", "./base") if kind == "peft" else ()
    result, output = export(dirs[kind], *extra)

    assert isinstance(result.exception, _ReachedError), (output, repr(result.exception))
    assert "Native MLX" not in output
