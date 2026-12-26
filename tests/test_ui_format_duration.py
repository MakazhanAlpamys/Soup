"""Web UI durations: rounding to whole seconds never shows a 60 in the seconds."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

APP_JS = Path(__file__).resolve().parents[1] / "src" / "soup_cli" / "ui" / "static" / "app.js"
NODE = shutil.which("node")


def _format_duration_source() -> str:
    code = APP_JS.read_text(encoding="utf-8")
    start = code.index("function formatDuration(")
    end = code.index("\n}", start) + 2
    return code[start:end]


def _format(values: list[float]) -> list[str]:
    script = (
        _format_duration_source()
        + f"\nconsole.log(JSON.stringify({json.dumps(values)}.map(formatDuration)));"
    )
    result = subprocess.run(
        [NODE, "-e", script], capture_output=True, text=True, check=True, timeout=30
    )
    return json.loads(result.stdout)


@pytest.mark.skipif(NODE is None, reason="node is not installed")
class TestFormatDuration:
    @pytest.mark.parametrize(
        ("secs", "expected"),
        [
            (0, "-"),
            (42.4, "42s"),
            (59.6, "1m 0s"),
            (90, "1m 30s"),
            (119.6, "2m 0s"),
            (3599.6, "1h 0m"),
            (3725, "1h 2m"),
        ],
    )
    def test_formats(self, secs, expected):
        assert _format([secs]) == [expected]

    def test_seconds_never_read_60(self):
        values = [m * 60 + 59 + f / 10 for m in range(60) for f in range(5, 10)]
        labels = _format(values)
        bad = [label for label in labels if re.search(r"(?<!\d)60s$", label)]
        assert bad == []
