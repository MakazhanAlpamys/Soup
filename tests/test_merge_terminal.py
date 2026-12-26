"""Regression tests for literal terminal output from soup merge (#2489)."""

import json
from pathlib import Path

import pytest
from rich.console import Console
from typer.testing import CliRunner

from soup_cli.cli import app
from soup_cli.commands import merge as merge_cmd
from soup_cli.utils import mlx_merge
from tests._windows_filenames import skip_colon_on_windows
from tests.conftest import strip_ansi

runner = CliRunner()
CONTROLS = "\x9b\u202e"
OUTSIDE_TEXT = r"file\[weights] [red] :rocket:" + CONTROLS
SHOWN_TEXT = r"file\[weights] [red] :rocket:"


@pytest.fixture(autouse=True)
def merge_console(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(merge_cmd, "console", Console(width=300))


def _merge(*args):
    return runner.invoke(app, ["--no-audit-log", "--no-telemetry", "merge", *args])


def _lines(result):
    assert not any(control in result.output for control in CONTROLS)
    return [" ".join(line.strip("│ ").split()) for line in strip_ansi(result.output).splitlines()]


def _adapter(name="adapter"):
    path = Path(name)
    path.mkdir()
    (path / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "org/base"}), encoding="utf-8",
    )
    return path


@pytest.mark.parametrize("exists", [False, True])
def test_adapter_refusal_names_the_directory(exists):
    name = "adapter-[red]" + CONTROLS
    if exists:
        Path(name).mkdir()

    result = _merge("--adapter", name)

    assert result.exit_code == 1, (result.output, result.exception)
    prefix = "Not a LoRA adapter" if exists else "Adapter path not found"
    assert f"{prefix}: adapter-[red]" in _lines(result)


def test_invalid_dtype_shows_the_argument():
    result = _merge("--adapter", str(_adapter()), "--dtype", OUTSIDE_TEXT)

    assert result.exit_code == 1, (result.output, result.exception)
    assert (
        f"Invalid dtype: {SHOWN_TEXT}. Must be one of: float16, bfloat16, float32"
        in _lines(result)
    )


def test_mlx_error_preserves_punctuation_and_alias(monkeypatch):
    def fail(*args, **kwargs):
        raise ValueError(f"cannot read {OUTSIDE_TEXT}")

    monkeypatch.setattr(mlx_merge, "merge_native_adapter", fail)
    result = _merge("--backend", "mlx", "--adapter", "adapter")

    assert result.exit_code == 1, (result.output, result.exception)
    assert f"MLX merge failed: cannot read {SHOWN_TEXT}" in _lines(result)


@skip_colon_on_windows
def test_mlx_receipt_shows_saved_path(monkeypatch):
    output = "merged-[red]:rocket:" + CONTROLS

    def merge_native(adapter, destination, **kwargs):
        assert destination == output
        return Path(destination)

    monkeypatch.setattr(mlx_merge, "merge_native_adapter", merge_native)
    result = _merge("--backend", "mlx", "--adapter", "adapter", "--output", output)

    assert result.exit_code == 0, (result.output, result.exception)
    assert "Output: merged-[red]:rocket:" in _lines(result)
    assert "Dtype: float16" in _lines(result)


def test_merge_plan_and_next_steps_show_original_paths(monkeypatch):
    adapter = _adapter("adapter-[red]" + CONTROLS)
    base = "base-:rocket:[red]" + CONTROLS
    output = Path("merged-[red]" + CONTROLS)

    def merge_low_memory(adapter_path, base_model, output_path, dtype, trust_remote_code):
        assert (adapter_path, base_model, output_path) == (adapter, base, output)
        output_path.mkdir()
        (output_path / "weights").write_bytes(b"weights")

    monkeypatch.setattr(merge_cmd, "_merge_low_memory", merge_low_memory)
    result = _merge(
        "--adapter", str(adapter), "--base", base, "--output", str(output), "--low-memory",
    )

    assert result.exit_code == 0, (result.output, result.exception)
    lines = _lines(result)
    assert "Adapter: adapter-[red]" in lines
    assert "Base: base-:rocket:[red]" in lines
    assert lines.count("Output: merged-[red]") == 2
    assert "soup chat --model merged-[red]" in lines
    assert "soup push --model merged-[red] --repo user/model" in lines
    assert "soup export --model merged-[red] --format gguf" in lines
    assert (output / "weights").read_bytes() == b"weights"
