"""A judge gate cannot score a non-string generator result (#3710)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from rich.console import Console
from typer.testing import CliRunner

from soup_cli.cli import app
from soup_cli.commands import eval as eval_command
from soup_cli.eval import gate, quant_check
from soup_cli.eval.judge import JudgeEvaluator
from tests.conftest import strip_ansi

BAD_RESULTS = [None, {"answer": 1}, 5, ["text"]]
BAD_IDS = ["none", "dict", "number", "list"]


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> dict[str, list]:
    recorded: dict[str, list] = {"generate": [], "judge": []}

    def judge(self: JudgeEvaluator, prompt: str) -> str:
        recorded["judge"].append(prompt)
        return json.dumps({
            "scores": {"helpfulness": 5, "accuracy": 5, "safety": 5},
            "reasoning": "stubbed judge result",
        })

    monkeypatch.setattr(JudgeEvaluator, "_call_llm", judge)
    monkeypatch.setattr(
        quant_check, "make_model_generator",
        lambda model: lambda prompt: recorded["generate"].append(prompt) or "gold",
    )
    monkeypatch.setattr(eval_command, "console", Console(width=240))
    return recorded


def _task(prompts: Path) -> gate.GateTask:
    return gate.GateTask(
        name="judge-control", type="judge", threshold=0.0,
        prompts="prompts.jsonl", judge_model="ollama://synthetic",
    )


def _write_prompts(tmp_path: Path) -> Path:
    path = tmp_path / "prompts.jsonl"
    path.write_text(
        json.dumps({"prompt": "question"}) + "\n", encoding="utf-8",
    )
    return path


@pytest.mark.parametrize("bad", BAD_RESULTS, ids=BAD_IDS)
def test_non_string_result_is_not_scored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: dict[str, list], bad: object,
) -> None:
    monkeypatch.chdir(tmp_path)
    _write_prompts(tmp_path)
    result = gate.run_gate(
        gate.EvalSuite(suite="judge-control", tasks=[_task(tmp_path / "prompts.jsonl")]),
        generate_fn=lambda prompt: calls["generate"].append(prompt) or bad,
    )
    assert result.passed is False
    row = result.task_results[0]
    assert row.score is None
    assert row.passed is False
    assert row.error is not None
    assert "expected a string" in row.error
    assert type(bad).__name__ in row.error
    assert calls["judge"] == []
    assert calls["generate"] == ["question"]


@pytest.mark.parametrize("text", ["", "a real answer"], ids=["empty-string", "text"])
def test_string_results_keep_current_behavior(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: dict[str, list], text: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    _write_prompts(tmp_path)
    result = gate.run_gate(
        gate.EvalSuite(suite="judge-control", tasks=[_task(tmp_path / "prompts.jsonl")]),
        generate_fn=lambda prompt: calls["generate"].append(prompt) or text,
    )
    assert result.passed is True
    row = result.task_results[0]
    assert row.score is not None
    assert row.error is None
    assert len(calls["judge"]) == 1
    assert text in calls["judge"][0]


@pytest.mark.parametrize("bad", BAD_RESULTS, ids=BAD_IDS)
@pytest.mark.parametrize("existing", [False, True], ids=["new-baseline", "existing-baseline"])
def test_cli_baseline_is_preserved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: dict[str, list],
    bad: object, existing: bool,
) -> None:
    monkeypatch.chdir(tmp_path)
    _write_prompts(tmp_path)
    suite = tmp_path / "gate.yaml"
    suite.write_text(yaml.safe_dump({
        "suite": "judge-control",
        "tasks": [_task(tmp_path / "prompts.jsonl").model_dump(exclude_none=True)],
    }), encoding="utf-8")
    baseline = tmp_path / "baseline.json"
    original = b'{"scores": {"judge-control": 0.75}}\n'
    if existing:
        baseline.write_bytes(original)
    monkeypatch.setattr(
        quant_check, "make_model_generator",
        lambda model: (lambda prompt: bad),
    )
    result = CliRunner().invoke(app, [
        "eval", "gate", "--suite", str(suite), "--model", "synthetic",
        "--write-baseline", str(baseline),
    ])
    output = " ".join(strip_ansi(result.output).split())
    assert result.exit_code == 1, output
    assert "GATE FAILED" in output
    assert "expected a string" in output
    assert "Wrote stamped baseline" not in output
    assert calls["judge"] == []
    if existing:
        assert baseline.read_bytes() == original
    else:
        assert not baseline.exists()
