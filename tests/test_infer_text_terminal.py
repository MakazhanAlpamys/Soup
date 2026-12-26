"""Literal text inference paths and diagnostics through soup infer (#2489)."""

import json
from pathlib import Path

import pytest
from rich.console import Console
from typer.testing import CliRunner

from soup_cli.cli import app
from soup_cli.commands import infer
from soup_cli.utils import cuda_graphs, mlx_generation
from tests._windows_filenames import skip_colon_on_windows
from tests.conftest import strip_ansi

INPUT = '{"prompt": "test prompt"}\n'
DETAIL = "cannot load model-[copy]:rocket:"


@pytest.fixture
def run_infer(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        infer, "console",
        Console(
            width=300, height=30, force_terminal=True, color_system="standard",
            no_color=False, legacy_windows=False,
        ),
    )
    Path("prompts.jsonl").write_text(INPUT, encoding="utf-8")

    def run(*args):
        return CliRunner().invoke(app, ["--no-audit-log", "--no-telemetry", "infer", *args])

    return run


def _lines(result):
    # An active Rich progress display clears the current line before diagnostics.
    return [
        " ".join(line.removeprefix("\x1b[2K").strip("│ ").split())
        for line in strip_ansi(result.output).splitlines()
    ]


@pytest.mark.parametrize("option", ["input", "model"])
def test_text_infer_missing_path_is_literal_and_red(run_infer, option):
    path = "./missing-[copy]:rocket:"
    if option == "input":
        args = ["--model", "fixture/base", "--input", path]
        expected = f"Input file not found: {Path(path)}"
    else:
        args = ["--model", path, "--input", "prompts.jsonl"]
        expected = f"Model path not found: {path}"

    result = run_infer(*args, "--output", "predictions.jsonl")

    assert result.exit_code == 1, (result.output, result.exception)
    assert expected in _lines(result)
    assert f"\x1b[31m{expected}\x1b[0m" in result.output


@pytest.mark.parametrize("suffix", ["", pytest.param(":rocket:", marks=skip_colon_on_windows)])
def test_text_infer_plan_and_receipt_preserve_paths(run_infer, suffix, monkeypatch):
    model = Path(f"model-[copy]{suffix}")
    model.mkdir()
    prompts = Path(f"prompts-[copy]{suffix}.jsonl")
    output = Path(f"predictions-[copy]{suffix}.jsonl")
    prompts.write_text(INPUT, encoding="utf-8")

    monkeypatch.setattr(infer, "_load_model", lambda *args, **kwargs: (object(), object()))

    def generate(model, tokenizer, messages, **kwargs):
        assert messages == [{"role": "user", "content": "test prompt"}]
        return "test response", 4

    monkeypatch.setattr(infer, "_generate", generate)
    result = run_infer(
        "--model", str(model), "--input", str(prompts), "--output", str(output), "--device", "cpu",
    )

    assert result.exit_code == 0, (result.output, result.exception)
    lines = _lines(result)
    assert f"Model: {model}" in lines
    assert f"Input: {prompts} (1 prompts)" in lines
    assert lines.count(f"Output: {output}") == 2
    assert f"\x1b[1m{model}\x1b[0m" in result.output
    assert f"\x1b[1m{prompts}\x1b[0m" in result.output
    assert result.output.count(f"\x1b[1m{output}\x1b[0m") == 2
    assert prompts.read_text(encoding="utf-8") == INPUT
    assert json.loads(output.read_text(encoding="utf-8")) == {
        "prompt": "test prompt", "response": "test response", "tokens_generated": 4,
    }


def test_text_infer_load_error_is_literal_and_red(run_infer, monkeypatch):
    def fail(*args, **kwargs):
        raise ValueError(DETAIL)

    monkeypatch.setattr(mlx_generation, "load_native_model", fail)
    result = run_infer(
        "--backend", "mlx", "--model", "fixture/base",
        "--input", "prompts.jsonl", "--output", "predictions.jsonl",
    )

    assert result.exit_code == 1, (result.output, result.exception)
    assert DETAIL in _lines(result)
    assert f"\x1b[31m{DETAIL}\x1b[0m" in result.output


def test_text_infer_graph_generation_error_is_literal_and_red(run_infer, monkeypatch):
    monkeypatch.setenv("TERM", "xterm-256color")

    def fail(*args, **kwargs):
        raise RuntimeError("generation stopped at batch-[copy]:rocket:")

    monkeypatch.setattr(cuda_graphs, "check_cuda_graphs_preflight", lambda **kwargs: None)
    monkeypatch.setattr(cuda_graphs, "cuda_graph_generation_kwargs", lambda model: {})
    monkeypatch.setattr(infer, "_load_model", lambda *args, **kwargs: (object(), object()))
    monkeypatch.setattr(infer, "_warm_cuda_graphs", lambda *args, **kwargs: None)
    monkeypatch.setattr(infer, "_generate", fail)
    result = run_infer(
        "--cuda-graphs", "--model", "fixture/base", "--device", "cuda",
        "--input", "prompts.jsonl", "--output", "predictions.jsonl",
    )

    expected = (
        "Generation failed with --cuda-graphs: generation stopped at batch-[copy]:rocket:. "
        "Omit --cuda-graphs to use normal generation."
    )
    assert result.exit_code == 1, (result.output, result.exception)
    assert expected in _lines(result)
    assert f"\x1b[31m{expected}\x1b[0m" in result.output
