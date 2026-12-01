"""The can confirmation shows where training and its judges send data."""

import io
import tarfile

import pytest
import yaml
from rich.console import Console

from soup_cli.cli import app
from soup_cli.commands import can
from tests.conftest import make_cli_runner, strip_ansi


@pytest.fixture(autouse=True)
def workdir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(can, "console", Console(width=500, force_terminal=False))


def _confirmation(config):
    manifest = {
        "can_format_version": 1,
        "name": "demo",
        "author": "tester",
        "created_at": "2026-01-01",
        "base_hash": "hash",
    }
    with tarfile.open("item.can", "w:gz") as archive:
        for name, value in (("manifest.yaml", manifest), ("config.yaml", config)):
            payload = yaml.safe_dump(value).encode("utf-8")
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
    result = make_cli_runner().invoke(app, ["can", "run", "item.can"])
    assert result.exit_code == 1, (result.output, result.exception)
    assert "Run can - confirm" in result.output
    return strip_ansi(result.output)


def test_confirmation_redacts_judge_and_preserves_path_warnings():
    panel = _confirmation({
        "base": "model",
        "task": "grpo",
        "output": "../outside",
        "experiment_name": "trial",
        "data": {"train": ["../private.jsonl", "inside.jsonl"]},
        "training": {
            "grpo_judge": "https://user:secret\x1b@judge.example:8443/private?token=querysecret#fragment",
            "reward_fn": "judge_rank",
        },
    })

    assert "judge.example:8443" in panel
    for hidden in ("user", "secret", "private?", "querysecret", "fragment", "\x1b"):
        assert hidden not in panel
    assert "Output: ../outside" in panel
    assert "soup can run will refuse this can" in panel
    assert "Training data: ../private.jsonl" in panel
    assert "warning: this path is outside the working directory" in panel
    assert "Training data: inside.jsonl" in panel


def test_confirmation_without_judge_shows_effective_output():
    panel = _confirmation({
        "base": "model",
        "output": "results",
        "experiment_name": "trial",
        "data": {"train": "data.jsonl"},
    })

    assert "Output: results" in panel
    assert "results/trial" in panel or "results\\trial" in panel
    assert "Training data: data.jsonl" in panel
    assert "Judge" not in panel


@pytest.mark.parametrize("enabled", [True, False])
def test_confirmation_shows_only_enabled_gate_judge(enabled):
    with open("gate.yaml", "w", encoding="utf-8") as suite:
        yaml.safe_dump({
            "suite": "check",
            "tasks": [{
                "type": "judge", "name": "quality", "threshold": 0.5,
                "prompts": "prompts.jsonl",
                "judge_model": "https://gateuser:gatepass@gate.example/v1?token=gatetoken",
            }],
        }, suite)
    panel = _confirmation({
        "base": "model",
        "training": {"eval_gate": {"enabled": enabled, "suite": "gate.yaml"}},
    })

    assert ("gate.example" in panel) is enabled
    assert "gateuser" not in panel and "gatepass" not in panel and "gatetoken" not in panel
