"""Leaderboard — aggregate eval results from experiments.db."""

from __future__ import annotations

import csv
import io
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Optional

from soup_cli.eval.custom import TASK_NAME as CUSTOM_TASK_NAME
from soup_cli.eval.results import newest_eval_rows
from soup_cli.utils.csv_safe import spreadsheet_safe


@dataclass
class LeaderboardEntry:
    """A single entry in the leaderboard."""

    model_path: str
    benchmark: str
    score: float
    run_id: Optional[str] = None
    created_at: str = ""


@dataclass
class Leaderboard:
    """Aggregated leaderboard across all evaluated models."""

    entries: list[LeaderboardEntry] = field(default_factory=list)
    models: dict[str, dict[str, float]] = field(default_factory=dict)

    def compute(self) -> None:
        """Aggregate entries by model, computing per-benchmark scores."""
        self.models = {}
        for entry in self.entries:
            model = entry.model_path
            if model not in self.models:
                self.models[model] = {}
            # Keep the latest score per benchmark per model
            self.models[model][entry.benchmark] = entry.score

    def get_sorted_models(
        self, sort_by: Optional[str] = None,
    ) -> list[tuple[str, dict[str, float], float]]:
        """Return models sorted by average score or specific benchmark.

        Returns list of (model_path, benchmark_scores, sort_score).
        """
        result = []
        for model, scores in self.models.items():
            if sort_by and sort_by in scores:
                sort_score = scores[sort_by]
            else:
                sort_score = _average(scores)
            result.append((model, scores, sort_score))

        result.sort(key=lambda item: item[2], reverse=True)
        return result


def _average(scores: dict[str, float]) -> float:
    """The arithmetic mean of a model's benchmark scores (0.0 for none).

    The leaderboard's ``average`` in every format, whatever the rows are sorted by
    (#3272). A sum that overflows to infinity is taken term by term instead, clamped
    to the scores' own range.
    """
    if not scores:
        return 0.0
    average = sum(scores.values()) / len(scores)
    if not math.isfinite(average):
        average = sum(value / len(scores) for value in scores.values())
        average = max(min(scores.values()), min(max(scores.values()), average))
    return average


def _require_finite_score(score: float, context: str) -> float:
    if not math.isfinite(score):
        raise ValueError(f"{context}: stored score {score!r} must be finite")
    return score


def build_leaderboard_from_tracker(
    tracker: object,
    run_id: Optional[str] = None,
) -> Leaderboard:
    """Build a leaderboard from experiment tracker eval results."""
    eval_results = tracker.get_eval_results(run_id=run_id)

    entries = []
    for row in newest_eval_rows(
        eval_results, key_fields=("model_path", "benchmark")
    ):
        entries.append(LeaderboardEntry(
            model_path=row.get("model_path", ""),
            benchmark=row.get("benchmark", ""),
            score=_require_finite_score(
                row["score"],
                f"model {row.get('model_path', '')!r}, benchmark {row['benchmark']!r}",
            ),
            run_id=row.get("run_id"),
            created_at=row.get("created_at", ""),
        ))

    leaderboard = Leaderboard(entries=entries)
    leaderboard.compute()
    return leaderboard


def _extract_suite_id(row: Mapping[str, Any]) -> Optional[str]:
    """Return the custom suite identity from a stored eval row's details_json."""
    raw = row.get("details_json")
    if not isinstance(raw, str) or not raw:
        return None
    try:
        details = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(details, Mapping):
        return None
    suite_id = details.get("suite_id")
    return suite_id if isinstance(suite_id, str) and suite_id else None


def _compare_custom_suites(
    suite_a: Optional[str],
    suite_b: Optional[str],
) -> tuple[bool, Optional[str]]:
    """Decide whether two custom eval rows can be delta-compared and return any note."""
    if suite_a is not None and suite_b is not None:
        if suite_a == suite_b:
            return True, None
        return (
            False,
            f"custom: suites differ ({suite_a} vs {suite_b}); skipping regression comparison.",
        )
    return (
        True,
        "custom: suite identity is unknown for at least one legacy row.",
    )


def compare_runs(
    tracker: object,
    run_id_1: str,
    run_id_2: str,
) -> dict:
    """Compare eval results between two runs.

    Returns dict with per-benchmark comparison, deltas, regressions, and notes.
    """
    results_1 = tracker.get_eval_results(run_id=run_id_1)
    results_2 = tracker.get_eval_results(run_id=run_id_2)

    rows_1: dict[str, dict[str, Any]] = {}
    for row in newest_eval_rows(results_1):
        _require_finite_score(
            row["score"], f"run {run_id_1!r}, benchmark {row['benchmark']!r}",
        )
        rows_1[row["benchmark"]] = row

    rows_2: dict[str, dict[str, Any]] = {}
    for row in newest_eval_rows(results_2):
        _require_finite_score(
            row["score"], f"run {run_id_2!r}, benchmark {row['benchmark']!r}",
        )
        rows_2[row["benchmark"]] = row

    all_benchmarks = sorted(set(rows_1.keys()) | set(rows_2.keys()))

    comparisons = []
    regressions = []
    notes = []
    for bench in all_benchmarks:
        row_a = rows_1.get(bench)
        row_b = rows_2.get(bench)
        score_a = row_a["score"] if row_a is not None else None
        score_b = row_b["score"] if row_b is not None else None
        delta = None
        if score_a is not None and score_b is not None:
            should_compare = True
            if bench == CUSTOM_TASK_NAME:
                should_compare, note = _compare_custom_suites(
                    _extract_suite_id(row_a),
                    _extract_suite_id(row_b),
                )
                if note is not None:
                    notes.append(note)
            if should_compare:
                delta = score_b - score_a
                if not math.isfinite(delta):
                    raise ValueError(
                        f"runs {run_id_1!r} and {run_id_2!r}, benchmark {bench!r}: "
                        "score delta must be finite"
                    )
                if delta < -0.01:
                    regressions.append(bench)

        comparisons.append({
            "benchmark": bench,
            "run_1_score": score_a,
            "run_2_score": score_b,
            "delta": delta,
        })

    return {
        "run_1": run_id_1,
        "run_2": run_id_2,
        "comparisons": comparisons,
        "regressions": regressions,
        "has_regressions": len(regressions) > 0,
        "notes": notes,
    }


def _csv_line(values: list[str]) -> str:
    output = io.StringIO(newline="")
    # Legacy csv writers quote CR only when it is in the record terminator.
    csv.writer(output, lineterminator="\r\n").writerow(values)
    return output.getvalue()[:-2]


def export_leaderboard(
    leaderboard: Leaderboard,
    fmt: str = "json",
    sort_by: Optional[str] = None,
) -> str:
    """Export leaderboard to JSON or CSV string.

    Rows follow ``sort_by`` as the table does (#3272); each row's ``average`` is the
    arithmetic mean of its scores in either order, never the sort key.
    """
    sorted_models = [
        (model, scores, _average(scores))
        for model, scores, _ in leaderboard.get_sorted_models(sort_by=sort_by)
    ]

    if fmt == "csv":
        # Collect all benchmarks
        all_benchmarks = set()
        for _, scores, _ in sorted_models:
            all_benchmarks.update(scores.keys())
        # Preserve the existing empty benchmark column for an empty export.
        benchmarks = sorted(all_benchmarks) or [""]

        # Names are free text; scores and the average are numbers and stay as they are.
        header = ["model", *(spreadsheet_safe(name) for name in benchmarks), "average"]
        lines = [_csv_line(header)]
        for model, scores, avg in sorted_models:
            vals = [str(scores.get(bench, "")) for bench in benchmarks]
            lines.append(_csv_line([spreadsheet_safe(model), *vals, f"{avg:.4f}"]))
        return "\n".join(lines)

    # Default: JSON
    data = []
    for model, scores, avg in sorted_models:
        data.append({
            "model": model,
            "scores": scores,
            "average": round(avg, 4),
        })
    return json.dumps(data, indent=2)
