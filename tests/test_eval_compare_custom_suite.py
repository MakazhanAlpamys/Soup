"""Custom eval suite identity tracking and safe `soup eval compare` behaviour."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from soup_cli.cli import app
from soup_cli.eval.custom import TASK_NAME, EvalTask, compute_custom_suite_id
from soup_cli.eval.leaderboard import compare_runs
from soup_cli.experiment.tracker import ExperimentTracker
from soup_cli.utils.eval_gate_hook import _METRIC_SPECS
from tests.conftest import strip_ansi

runner = CliRunner()


def _setup_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    db_path = tmp_path / "runs.db"
    monkeypatch.setenv("SOUP_DB_PATH", str(db_path))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "model").mkdir()
    return db_path


def _write_suite(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )


def test_compute_custom_suite_id_matches_copies_and_separates_distinct_suites() -> None:
    math_tasks = [
        EvalTask(prompt="2 + 2?", expected="4", category="math"),
        EvalTask(prompt="3 + 5?", expected="8", category="math"),
        EvalTask(prompt="9 - 3?", expected="6", category="math"),
    ]
    math_copy_tasks = [
        EvalTask(prompt="2 + 2?", expected="4", category="math"),
        EvalTask(prompt="3 + 5?", expected="8", category="math"),
        EvalTask(prompt="9 - 3?", expected="6", category="math"),
    ]
    geo_tasks = [
        EvalTask(prompt="Capital of France?", expected="Paris", category="geo"),
        EvalTask(prompt="Capital of Japan?", expected="Tokyo", category="geo"),
        EvalTask(prompt="Capital of Italy?", expected="Rome", category="geo"),
    ]

    suite_math = compute_custom_suite_id(math_tasks)
    suite_copy = compute_custom_suite_id(math_copy_tasks)
    suite_geo = compute_custom_suite_id(geo_tasks)

    assert suite_math == suite_copy
    assert suite_math != suite_geo
    assert len(suite_math) == 12


def test_eval_compare_skips_regression_across_distinct_custom_suites(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _setup_workspace(tmp_path, monkeypatch)
    math_rows = [
        {"prompt": "2 + 2?", "expected": "4"},
        {"prompt": "1 + 3?", "expected": "4"},
    ]
    geo_rows = [
        {"prompt": "Capital of France?", "expected": "Paris"},
        {"prompt": "Capital of Japan?", "expected": "Tokyo"},
    ]
    _write_suite(tmp_path / "math.jsonl", math_rows)
    _write_suite(tmp_path / "geo.jsonl", geo_rows)
    _write_suite(tmp_path / "nested" / "math_copy.jsonl", math_rows)

    tracker = ExperimentTracker()
    try:
        with patch("soup_cli.eval.custom._create_default_generator", return_value=lambda _: "4"):
            for run_id, tasks_rel in (
                ("math-run", "math.jsonl"),
                ("geo-run", "geo.jsonl"),
                ("copy-run", "nested/math_copy.jsonl"),
            ):
                tracker.start_run({}, "cpu", "CPU", {}, run_id=run_id)
                result = runner.invoke(
                    app,
                    [
                        "eval", "custom", "--model", "model",
                        "--tasks", tasks_rel, "--run-id", run_id,
                    ],
                )
                assert result.exit_code == 0, result.output

        math_stored = tracker.get_eval_results(run_id="math-run")
        geo_stored = tracker.get_eval_results(run_id="geo-run")
        copy_stored = tracker.get_eval_results(run_id="copy-run")
        assert math_stored[0]["benchmark"] == TASK_NAME
        assert geo_stored[0]["benchmark"] == TASK_NAME
        assert copy_stored[0]["benchmark"] == TASK_NAME

        math_suite_id = json.loads(math_stored[0]["details_json"])["suite_id"]
        geo_suite_id = json.loads(geo_stored[0]["details_json"])["suite_id"]
        copy_suite_id = json.loads(copy_stored[0]["details_json"])["suite_id"]
        assert math_suite_id == copy_suite_id
        assert math_suite_id != geo_suite_id

        # Drop a regression on a copy of the math suite to verify real regressions trigger
        tracker.start_run({}, "cpu", "CPU", {}, run_id="math-bad")
        with patch(
            "soup_cli.eval.custom._create_default_generator", return_value=lambda _: "wrong",
        ):
            bad_res = runner.invoke(
                app,
                [
                    "eval", "custom", "--model", "model",
                    "--tasks", "nested/math_copy.jsonl", "--run-id", "math-bad",
                ],
            )
            assert bad_res.exit_code == 0, bad_res.output
    finally:
        tracker.close()

    diff_result = runner.invoke(app, ["eval", "compare", "math-run", "geo-run"])
    assert diff_result.exit_code == 0, diff_result.output
    diff_plain = " ".join(strip_ansi(diff_result.output).split())
    assert "Regressions detected" not in diff_plain
    assert "suites differ" in diff_plain
    assert f"{math_suite_id} vs {geo_suite_id}" in diff_plain

    same_result = runner.invoke(app, ["eval", "compare", "math-run", "copy-run"])
    assert same_result.exit_code == 0, same_result.output
    same_plain = " ".join(strip_ansi(same_result.output).split())
    assert "Regressions detected" not in same_plain
    assert "suites differ" not in same_plain
    assert "unknown" not in same_plain

    reg_result = runner.invoke(app, ["eval", "compare", "math-run", "math-bad"])
    assert reg_result.exit_code == 0, reg_result.output
    reg_plain = " ".join(strip_ansi(reg_result.output).split())
    assert "Regressions detected: custom" in reg_plain


def test_eval_compare_legacy_custom_rows_compare_with_unknown_suite_note(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _setup_workspace(tmp_path, monkeypatch)
    tracker = ExperimentTracker()
    try:
        for run_id in ("legacy-base", "tagged-new", "legacy-drop"):
            tracker.start_run({}, "cpu", "CPU", {}, run_id=run_id)
        tracker.save_eval_result(
            "model", TASK_NAME, 0.9, {"total": 10, "correct": 9}, "legacy-base",
        )
        tracker.save_eval_result(
            "model",
            TASK_NAME,
            0.5,
            {"total": 10, "correct": 5, "suite_id": "abc123def456"},
            "tagged-new",
        )
        tracker.save_eval_result(
            "model", TASK_NAME, 0.6, {"total": 10, "correct": 6}, "legacy-drop",
        )

        mixed = compare_runs(tracker, "legacy-base", "tagged-new")
        assert mixed["has_regressions"] is True
        assert mixed["regressions"] == [TASK_NAME]
        assert mixed["comparisons"][0]["delta"] == pytest.approx(-0.4)
        assert mixed["notes"] == ["custom: suite identity is unknown for at least one legacy row."]
    finally:
        tracker.close()

    cli_res = runner.invoke(app, ["eval", "compare", "legacy-base", "legacy-drop"])
    assert cli_res.exit_code == 0, cli_res.output
    plain = " ".join(strip_ansi(cli_res.output).split())
    assert "Regressions detected: custom" in plain
    assert "suite identity is unknown" in plain


def test_eval_compare_preserves_other_benchmarks_and_handles_corrupt_details(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _setup_workspace(tmp_path, monkeypatch)
    tracker = ExperimentTracker()
    try:
        for run_id in ("run-left", "run-right"):
            tracker.start_run({}, "cpu", "CPU", {}, run_id=run_id)
        tracker.save_eval_result("model", "mmlu", 0.8, {}, run_id="run-left")
        tracker.save_eval_result("model", "mmlu", 0.6, {}, run_id="run-right")
        tracker.save_eval_result(
            "model", TASK_NAME, 0.9, {"suite_id": "suite-one"}, run_id="run-left",
        )
        tracker.save_eval_result("model", TASK_NAME, 0.2, {"suite_id": ""}, run_id="run-right")
        # Corrupt details_json on right row directly to verify resilient fallback to unknown suite.
        conn = tracker._get_conn()
        conn.execute(
            "UPDATE eval_results SET details_json = '{bad' WHERE run_id = ? AND benchmark = ?",
            ("run-right", TASK_NAME),
        )
        conn.commit()

        comparison = compare_runs(tracker, "run-left", "run-right")
        assert sorted(comparison["regressions"]) == [TASK_NAME, "mmlu"]
        assert comparison["notes"] == [
            "custom: suite identity is unknown for at least one legacy row.",
        ]

        # Non-dict JSON in details_json also falls back cleanly.
        conn.execute(
            "UPDATE eval_results SET details_json = '[]' WHERE run_id = ? AND benchmark = ?",
            ("run-right", TASK_NAME),
        )
        conn.commit()
        non_dict = compare_runs(tracker, "run-left", "run-right")
        assert non_dict["notes"] == [
            "custom: suite identity is unknown for at least one legacy row.",
        ]
    finally:
        tracker.close()


def test_eval_gate_custom_metric_spec_unchanged() -> None:
    assert _METRIC_SPECS[TASK_NAME] == ((TASK_NAME,), "task_accuracy", +1)
