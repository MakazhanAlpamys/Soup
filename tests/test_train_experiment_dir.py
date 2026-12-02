"""Tests that train flags (--push-as, --hf-resume, --profile) honor training_output_dir."""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from typer.testing import CliRunner

from soup_cli.cli import app

runner = CliRunner()


def _write_project(
    tmp_path: Path,
    *,
    experiment_name: str | None = None,
    backend: str = "transformers",
    task: str = "sft",
) -> Path:
    (tmp_path / "train.jsonl").write_text(
        json.dumps({"instruction": "hello", "output": "world"}) + "\n",
        encoding="utf-8",
    )
    data_line = (
        "data: {train: train.jsonl, forget_set: train.jsonl, val_split: 0.0}"
        if task == "unlearn"
        else "data: {train: train.jsonl, val_split: 0.0}"
    )
    lines = [
        "base: test-org/test-model",
        f"task: {task}",
        f"backend: {backend}",
        data_line,
        "output: out",
    ]
    if task == "unlearn":
        lines.append("training: {unlearn_method: npo}")
    if experiment_name is not None:
        lines.append(f"experiment_name: {experiment_name}")
    config = tmp_path / "soup.yaml"
    config.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return config


def _run_train_stubbed(tmp_path: Path, monkeypatch, config: Path, extra_args: list[str]):
    import soup_cli.commands.train as train_cmd
    import soup_cli.trainer.dispatch as dispatch_mod

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SOUP_DB_PATH", str(tmp_path / "test.db"))
    monkeypatch.setenv("HF_TOKEN", "hf_test_token")
    stub = MagicMock()
    stub.train.return_value = {
        "initial_loss": 2.0,
        "final_loss": 1.0,
        "total_steps": 1,
        "duration_secs": 0.5,
        "duration": "0.5s",
        "output_dir": str(tmp_path / "out"),
    }
    monkeypatch.setattr(dispatch_mod, "build_trainer", lambda cfg, **kw: stub)
    monkeypatch.setattr(train_cmd, "_should_run_diagnose_gate_on_rank", lambda: True)
    return runner.invoke(app, ["train", "--config", str(config), "--yes", *extra_args])


_FLAG_OUTPUT_CASES = [
    ("transformers", "sft", "exp-alpha", str(Path("out") / "exp-alpha")),
    ("transformers", "sft", None, "out"),
    ("mlx", "sft", "exp-alpha", "out"),
    ("transformers", "unlearn", "exp-alpha", "out"),
]


@pytest.mark.parametrize(
    ("backend", "task", "experiment_name", "expected_output"),
    _FLAG_OUTPUT_CASES,
)
def test_push_as_uses_training_output_dir(
    tmp_path, monkeypatch, backend, task, experiment_name, expected_output,
):
    import soup_cli.monitoring.hf_push as hf_push_mod

    captured = {}

    def _fake_build_push_callback(*, repo_id, output_dir, private, **kwargs):
        captured["output_dir"] = output_dir
        cb = MagicMock()
        cb.prepare_repo.return_value = None
        cb.prepare_error = None
        return cb

    monkeypatch.setattr(hf_push_mod, "build_push_callback", _fake_build_push_callback)
    config = _write_project(
        tmp_path, experiment_name=experiment_name, backend=backend, task=task,
    )
    result = _run_train_stubbed(tmp_path, monkeypatch, config, ["--push-as", "user/repo"])
    assert result.exit_code == 0, result.output
    assert captured["output_dir"] == expected_output


@pytest.mark.parametrize(
    ("backend", "experiment_name", "expected_output"),
    [
        ("transformers", "exp-alpha", str(Path("out") / "exp-alpha")),
        ("transformers", None, "out"),
        ("mlx", "exp-alpha", "out"),
    ],
)
def test_hf_resume_uses_training_output_dir(
    tmp_path, monkeypatch, backend, experiment_name, expected_output,
):
    import soup_cli.monitoring.hf_push as hf_push_mod

    captured = {}

    def _fake_prepare_hf_resume(*, repo_id, output_dir, token, endpoint=None):
        captured["resume_output_dir"] = output_dir
        return None

    def _fake_build_push_callback(*, repo_id, output_dir, private, **kwargs):
        cb = MagicMock()
        cb.prepare_repo.return_value = None
        cb.prepare_error = None
        return cb

    monkeypatch.setattr(hf_push_mod, "prepare_hf_resume", _fake_prepare_hf_resume)
    monkeypatch.setattr(hf_push_mod, "build_push_callback", _fake_build_push_callback)
    config = _write_project(tmp_path, experiment_name=experiment_name, backend=backend)
    result = _run_train_stubbed(
        tmp_path, monkeypatch, config, ["--push-as", "user/repo", "--hf-resume"],
    )
    assert result.exit_code == 0, result.output
    assert captured["resume_output_dir"] == expected_output


@pytest.mark.parametrize(
    ("backend", "task", "experiment_name", "expected_output"),
    _FLAG_OUTPUT_CASES,
)
def test_profile_uses_training_output_dir_and_prints_resolved_trace_path(
    tmp_path, monkeypatch, backend, task, experiment_name, expected_output,
):
    import soup_cli.utils.profiling as profiling_mod

    captured = {}

    @contextlib.contextmanager
    def _fake_profile_training(*, output_dir, run_id):
        captured["profile_output_dir"] = output_dir
        captured["run_id"] = run_id
        yield None

    monkeypatch.setattr(profiling_mod, "profile_training", _fake_profile_training)
    config = _write_project(
        tmp_path, experiment_name=experiment_name, backend=backend, task=task,
    )
    result = _run_train_stubbed(tmp_path, monkeypatch, config, ["--profile"])
    assert result.exit_code == 0, result.output
    assert captured["profile_output_dir"] == Path(expected_output)
    flat_output = "".join(result.output.splitlines())
    expected_trace = f"{expected_output}/profiles/{captured['run_id']}.trace.json"
    assert expected_trace in flat_output


@pytest.mark.parametrize(
    ("experiment_name", "expected_output"),
    [
        ("exp-alpha", str(Path("out") / "exp-alpha")),
        (None, "out"),
    ],
)
def test_all_three_flags_share_resolved_output_dir(
    tmp_path, monkeypatch, experiment_name, expected_output,
):
    import soup_cli.monitoring.hf_push as hf_push_mod
    import soup_cli.utils.profiling as profiling_mod

    captured = {}

    def _fake_prepare_hf_resume(*, repo_id, output_dir, token, endpoint=None):
        captured["hf_resume"] = output_dir
        return None

    def _fake_build_push_callback(*, repo_id, output_dir, private, **kwargs):
        captured["push_as"] = output_dir
        cb = MagicMock()
        cb.prepare_repo.return_value = None
        cb.prepare_error = None
        return cb

    @contextlib.contextmanager
    def _fake_profile_training(*, output_dir, run_id):
        captured["profile"] = output_dir
        yield None

    monkeypatch.setattr(hf_push_mod, "prepare_hf_resume", _fake_prepare_hf_resume)
    monkeypatch.setattr(hf_push_mod, "build_push_callback", _fake_build_push_callback)
    monkeypatch.setattr(profiling_mod, "profile_training", _fake_profile_training)
    config = _write_project(tmp_path, experiment_name=experiment_name)
    result = _run_train_stubbed(
        tmp_path, monkeypatch, config, ["--push-as", "user/repo", "--hf-resume", "--profile"],
    )
    assert result.exit_code == 0, result.output
    assert captured == {
        "hf_resume": expected_output,
        "push_as": expected_output,
        "profile": Path(expected_output),
    }
