"""The training preview identifies its destinations without exposing judge secrets."""

from __future__ import annotations

import pytest
import yaml

from soup_cli.cli import app
from tests.cli_runner import CliRunner
from tests.conftest import strip_ansi


@pytest.fixture(autouse=True)
def isolated_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr("soup_cli.commands.train._stdin_isatty", lambda: False)


def _preview(tmp_path, config, *args):
    path = tmp_path / "soup.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    result = CliRunner().invoke(app, ["train", "--config", str(path), *args])
    return strip_ansi(result.output), result


def _config():
    return {
        "base": "some-model",
        "task": "sft",
        "data": {"train": "training.jsonl", "val_split": 0},
        "output": "training-output",
    }


@pytest.mark.parametrize("host", ["judge.example.com", "judge.\x1bexample.com"])
def test_train_preview_displays_safe_host_and_paths(tmp_path, host):
    config = _config()
    config["task"] = "online_dpo"
    config["training"] = {
        "online_dpo_judge": f"https://user:secret@{host}/model?token=hidden"
    }
    output, result = _preview(tmp_path, config)

    assert "Training data: training.jsonl" in output, (output, result.exception)
    assert "Output: training-output" in output
    assert "Judge host: judge.example.com" in output
    assert "secret" not in output and "token=hidden" not in output
    assert "\x1b" not in output


def test_train_preview_omits_judge_when_unconfigured(tmp_path):
    output, result = _preview(tmp_path, _config())
    assert "Training data: training.jsonl" in output, (output, result.exception)
    assert "Output: training-output" in output
    assert "Judge host:" not in output


def test_train_preview_includes_gate_override_judge(tmp_path):
    suite = {
        "suite": "review",
        "tasks": [{
            "name": "quality", "type": "judge", "threshold": 0.5,
            "judge_model": "https://user:secret@gate.example.com/model?token=hidden",
        }],
    }
    (tmp_path / "gate.yaml").write_text(yaml.safe_dump(suite), encoding="utf-8")
    output, result = _preview(tmp_path, _config(), "--gate", "gate.yaml")
    assert "Judge host: gate.example.com" in output, (output, result.exception)
    assert "secret" not in output and "token=hidden" not in output
