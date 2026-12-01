"""The offline ship verdict displays benchmark names literally (#2489)."""

import json
from pathlib import Path

import pytest
from rich.console import Console
from typer.testing import CliRunner

from soup_cli.cli import app
from soup_cli.commands import ship as ship_cmd
from tests.conftest import strip_ansi


@pytest.mark.parametrize("name", ["held[old]:rocket:", r"held\[old]:rocket:"])
@pytest.mark.parametrize("tuned, code", [(0.5, 2), (0.8, 0)])
def test_ship_benchmark_label_and_failed_rule_footer(tmp_path, monkeypatch, name, tuned, code):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(ship_cmd, "console", Console(width=300))
    controls = "\x9b\u202e"
    original = name + controls
    Path("evidence.json").write_text(
        json.dumps({
            "task": {"mode": "metric", "base": 0.4, "tuned": 0.55},
            "benchmarks": {original: {"base": 0.8, "tuned": tuned}},
        }),
        encoding="utf-8",
    )

    result = CliRunner().invoke(app, [
        "--no-audit-log", "--no-telemetry", "ship",
        "--evidence", "evidence.json", "--output", "verdict.json",
    ])

    assert result.exit_code == code, (result.output, result.exception)
    assert not any(control in result.output for control in controls)
    lines = [
        " ".join(line.strip("│ ").split())
        for line in strip_ansi(result.output).splitlines()
    ]
    if code == 2:
        assert f"{name} │ 0.8000 │ 0.5000 │ -0.3000 │ REGRESSED" in lines
        assert (
            f"General benchmark(s) regressed past 5.00%: {name}. "
            "Catastrophic forgetting — DON'T SHIP even though the task improved."
            in lines
        )
    else:
        assert f"{name} │ 0.8000 │ 0.8000 │ +0.0000 │ ok" in lines
        assert "Task improved AND no general benchmark regressed past 5.00%." in lines
    verdict = json.loads(Path("verdict.json").read_text(encoding="utf-8"))
    assert verdict["benchmark_deltas"][0]["name"] == original
