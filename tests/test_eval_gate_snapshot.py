"""run_gate evaluates the suite it validated, even if a generator edits it.

A generator callback that mutates the caller's shared suite during a run
must not change the in-flight verdict: the task list, the per-task
thresholds and the baseline are snapshotted before the first generation
call (#3666).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from soup_cli.eval.gate import EvalSuite, GateTask, run_gate


def _two_task_suite(tmp_path: Path, second_threshold: float = 0.5) -> EvalSuite:
    first_file = tmp_path / "first.jsonl"
    first_file.write_text(
        json.dumps({"prompt": "first", "expected": "gold"}) + "\n", encoding="utf-8",
    )
    second_file = tmp_path / "second.jsonl"
    second_file.write_text(
        json.dumps({"prompt": "second", "expected": "gold"}) + "\n", encoding="utf-8",
    )
    return EvalSuite(
        suite="snapshot",
        tasks=[
            GateTask(
                type="custom", name="first", tasks=str(first_file),
                scorer="exact", threshold=0.0,
            ),
            GateTask(
                type="custom", name="second", tasks=str(second_file),
                scorer="exact", threshold=second_threshold,
            ),
        ],
    )


def _answers(prompt: str) -> str:
    return "gold" if prompt == "first" else "wrong"


def test_unchanged_control_reports_both_rows_and_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    suite = _two_task_suite(tmp_path)
    result = run_gate(suite, generate_fn=_answers)
    assert [row.name for row in result.task_results] == ["first", "second"]
    assert [row.score for row in result.task_results] == [1.0, 0.0]
    assert result.passed is False


def test_generator_cannot_remove_a_task_from_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    suite = _two_task_suite(tmp_path)

    def generate(prompt: str) -> str:
        if prompt == "first":
            suite.tasks.pop()
        return _answers(prompt)

    result = run_gate(suite, generate_fn=generate)
    assert [row.name for row in result.task_results] == ["first", "second"]
    assert [row.score for row in result.task_results] == [1.0, 0.0]
    assert result.passed is False


def test_generator_cannot_lower_a_threshold_mid_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    suite = _two_task_suite(tmp_path)

    def generate(prompt: str) -> str:
        if prompt == "first":
            suite.tasks[1].threshold = 0.0
        return _answers(prompt)

    result = run_gate(suite, generate_fn=generate)
    assert [row.threshold for row in result.task_results] == [0.0, 0.5]
    assert result.task_results[1].passed is False
    assert result.passed is False


def test_generator_cannot_rewrite_the_baseline_mid_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    suite = _two_task_suite(tmp_path, second_threshold=0.0)
    baseline = {"first": 1.0, "second": 1.0}

    def generate(prompt: str) -> str:
        if prompt == "first":
            baseline["second"] = 0.0
        return _answers(prompt)

    result = run_gate(suite, generate_fn=generate, baseline=baseline)
    assert [row.baseline for row in result.task_results] == [1.0, 1.0]
    assert result.task_results[1].delta == -1.0
    assert result.regression is True
    assert result.passed is False


def test_later_invocation_uses_the_edited_suite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Edits are honoured by the next run_gate call, just not the in-flight one."""
    monkeypatch.chdir(tmp_path)
    suite = _two_task_suite(tmp_path)

    def generate(prompt: str) -> str:
        if prompt == "first":
            suite.tasks.pop()
        return _answers(prompt)

    first_run = run_gate(suite, generate_fn=generate)
    assert [row.name for row in first_run.task_results] == ["first", "second"]
    second_run = run_gate(suite, generate_fn=_answers)
    assert [row.name for row in second_run.task_results] == ["first"]
    assert second_run.passed is True
