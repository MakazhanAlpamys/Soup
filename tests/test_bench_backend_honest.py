"""#1811 — ``soup bench infer --backend vllm|sglang|mlx`` no longer relabels a transformers run.

``soup bench infer`` loads and generates through ``infer._load_model`` /
``infer._generate`` whatever ``--backend`` says, so ``--backend vllm`` (or
``sglang``, ``mlx``, or a directory auto-detected as ``mlx``) ran the
transformers engine and only changed the table row to ``Vllm`` / ``Sglang`` /
``Mlx``. A user comparing engines compared transformers with itself.

An explicit non-transformers backend is now refused before the model loads; an
auto-detected one is named and the run is measured, and labelled, as
transformers. An unknown backend is refused with a message that lists only
the backends bench accepts, ``auto | transformers``, not every backend
``detect_backend`` knows about. The env var ``SOUP_BENCH_BACKEND`` is an
explicit choice too, like the flag, so a non-transformers value there is
refused naming the variable; only a backend the model itself resolves to
(MLX weights, an ``mlx`` model type) gets the note.
"""

from __future__ import annotations

import re
from unittest.mock import MagicMock

import pytest
from typer.testing import CliRunner

from soup_cli.cli import app

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_BOX_RE = re.compile(r"[─-╿]")


def _plain(text: str) -> str:
    return " ".join(_BOX_RE.sub(" ", _ANSI_RE.sub("", text)).split())


@pytest.fixture()
def bench_env(monkeypatch, tmp_path):
    from soup_cli.commands import infer

    monkeypatch.chdir(tmp_path)
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}")
    monkeypatch.setattr("soup_cli.utils.gpu.detect_device", lambda: ("cpu", None))
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    load = MagicMock(return_value=(object(), object()))
    monkeypatch.setattr(infer, "_load_model", load)
    monkeypatch.setattr(infer, "_count_prompt_tokens", lambda tokenizer, text: len(text.split()))
    monkeypatch.setattr(infer, "_generate", MagicMock(return_value=("answer", 2)))
    return model_dir, load


def _bench(model_dir, *extra):
    return CliRunner().invoke(
        app, ["bench", "infer", str(model_dir), "--num-prompts", "1", "--max-tokens", "8", *extra]
    )


@pytest.mark.parametrize("backend", ["vllm", "sglang", "mlx"])
def test_an_env_var_backend_is_refused_before_loading(bench_env, monkeypatch, backend):
    # SOUP_BENCH_BACKEND is an explicit choice, like the flag: a
    # non-transformers value there is refused, naming the variable, instead
    # of running transformers under that label (or under a note).
    model_dir, load = bench_env
    monkeypatch.setenv("SOUP_BENCH_BACKEND", backend)
    result = _bench(model_dir)
    out = _plain(result.output)
    assert result.exit_code == 2, (result.exit_code, out)
    assert f"SOUP_BENCH_BACKEND={backend}" in out
    assert "measures the transformers engine" in out
    load.assert_not_called()


def test_an_env_var_backend_names_the_value_as_set(bench_env, monkeypatch):
    # The refusal names the value as the user set it, not the lowered form.
    model_dir, load = bench_env
    monkeypatch.setenv("SOUP_BENCH_BACKEND", "MLX")
    result = _bench(model_dir)
    out = _plain(result.output)
    assert result.exit_code == 2, (result.exit_code, out)
    assert "SOUP_BENCH_BACKEND=MLX" in out
    load.assert_not_called()


def test_control_env_var_transformers_is_unchanged(bench_env, monkeypatch):
    model_dir, load = bench_env
    monkeypatch.setenv("SOUP_BENCH_BACKEND", "transformers")
    result = _bench(model_dir)
    out = _plain(result.output)
    assert result.exit_code == 0, (result.exit_code, out)
    assert "Transformers" in out
    load.assert_called_once()


def test_a_bogus_env_var_falls_through_to_auto_detection(bench_env, monkeypatch):
    # A value outside SUPPORTED_BACKENDS is ignored by detect_backend, so the
    # MLX weights still resolve the backend — and the note names
    # auto-detection, not the env var.
    model_dir, load = bench_env
    (model_dir / "config.json").unlink()
    (model_dir / "weights.npz").write_bytes(b"")  # what detect_backend reads as mlx
    monkeypatch.setenv("SOUP_BENCH_BACKEND", "bogus-name")
    result = _bench(model_dir)
    out = _plain(result.output)
    assert result.exit_code == 0, (result.exit_code, out)
    assert "auto-detected mlx" in out
    assert "SOUP_BENCH_BACKEND" not in out
    load.assert_called_once()


@pytest.mark.parametrize("backend", ["vllm", "sglang", "mlx"])
def test_an_explicit_other_backend_is_refused_before_loading(bench_env, backend):
    model_dir, load = bench_env
    result = _bench(model_dir, "--backend", backend)
    out = _plain(result.output)
    assert result.exit_code == 2, (result.exit_code, out)
    assert f"--backend {backend}" in out
    assert "measures the transformers engine" in out
    load.assert_not_called()


def test_an_auto_detected_mlx_dir_is_benchmarked_and_labelled_as_transformers(bench_env):
    model_dir, load = bench_env
    (model_dir / "config.json").unlink()
    (model_dir / "weights.npz").write_bytes(b"")  # what detect_backend reads as mlx
    result = _bench(model_dir)
    out = _plain(result.output)
    assert result.exit_code == 0, (result.exit_code, out)
    assert "auto-detected mlx" in out
    assert "SOUP_BENCH_BACKEND" not in out
    assert "Transformers" in out
    assert "Mlx" not in out
    load.assert_called_once()


@pytest.mark.parametrize("extra", [(), ("--backend", "transformers")])
def test_control_transformers_is_unchanged(bench_env, extra):
    model_dir, load = bench_env
    result = _bench(model_dir, *extra)
    out = _plain(result.output)
    assert result.exit_code == 0, (result.exit_code, out)
    assert "Transformers" in out
    load.assert_called_once()


def test_control_an_unknown_backend_keeps_its_message(bench_env):
    model_dir, _ = bench_env
    result = _bench(model_dir, "--backend", "bogus")
    out = _plain(result.output)
    assert result.exit_code == 2
    assert "Unknown --backend: bogus (expected: auto | transformers)" in out


def test_cuda_graphs_keeps_its_own_refusal_on_another_backend(bench_env):
    # The #1811 block sits after the --cuda-graphs check, so this combination
    # still gets the specific refusal with its hint, not the general one.
    model_dir, load = bench_env
    result = _bench(model_dir, "--backend", "mlx", "--cuda-graphs")
    out = _plain(result.output)
    assert result.exit_code == 2, (result.exit_code, out)
    assert "requires --backend transformers" in out
    assert "Omit --cuda-graphs" in out
    load.assert_not_called()


def test_the_help_lists_what_bench_measures():
    result = CliRunner().invoke(app, ["bench", "infer", "--help"], env={"COLUMNS": "200"})
    out = _plain(result.output)
    assert "auto (default) | transformers" in out
    assert "| mlx" not in out
