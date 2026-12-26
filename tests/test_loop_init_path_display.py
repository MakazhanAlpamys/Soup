"""Literal trace and feedback paths through soup loop init (#2489)."""

from pathlib import Path

import pytest
import yaml
from rich.console import Console
from typer.testing import CliRunner

from soup_cli.cli import app
from soup_cli.commands import loop
from tests._windows_filenames import skip_colon_on_windows
from tests.conftest import strip_ansi

STATE_PATH = Path(".soup/loop.yaml")


@pytest.fixture
def loop_init(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SOUP_REGISTRY_DB_PATH", str(tmp_path / "registry.db"))
    for name in ("SOUP_LOOP_TRACE_DIR", "SOUP_LOOP_FEEDBACK_LOG", "SOUP_LOOP_THUMBS_DB"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(
        loop, "console",
        Console(
            width=300, height=42, force_terminal=True, color_system="standard",
            no_color=False, legacy_windows=False,
        ),
    )
    Path("tasks.jsonl").write_text('{"prompt":"2+2","expected":"4"}\n', encoding="utf-8")

    def run(*args):
        return CliRunner().invoke(app, [
            "--no-audit-log", "--no-telemetry", "loop", "init", "./base",
            "--eval", "tasks.jsonl", "--baseline", "b", "--base-model", "fixture/base",
            *args,
        ])

    return run


def _lines(result):
    return [" ".join(line.strip("│ ").split()) for line in strip_ansi(result.output).splitlines()]


@pytest.mark.parametrize("suffix", ["", pytest.param(":rocket:", marks=skip_colon_on_windows)])
@pytest.mark.parametrize("option", ["--trace-dir", "--feedback-log"])
def test_loop_init_refuses_wrong_path_type_with_literal_name(loop_init, option, suffix):
    path = Path(f"log-[copy]{suffix}")
    if option == "--trace-dir":
        path.write_bytes(b"existing file")
        detail = "is not a directory"
    else:
        path.mkdir()
        (path / "keep.txt").write_bytes(b"existing file")
        detail = "is a directory, not a file"

    result = loop_init(option, str(path))

    assert result.exit_code == 2, (result.output, result.exception)
    assert f"{option}: {path} {detail}" in _lines(result)
    assert f"\x1b[31m{option}:\x1b[0m" in result.output
    assert not STATE_PATH.exists()
    original = path if option == "--trace-dir" else path / "keep.txt"
    assert original.read_bytes() == b"existing file"


@pytest.mark.parametrize("suffix", ["", pytest.param(":rocket:", marks=skip_colon_on_windows)])
def test_loop_init_shows_and_saves_missing_paths_as_typed(loop_init, suffix):
    trace = f"trace-[copy]{suffix}"
    feedback = f"feedback-[copy]{suffix}"

    result = loop_init("--trace-dir", trace, "--feedback-log", feedback)

    assert result.exit_code == 0, (result.output, result.exception)
    lines = _lines(result)
    assert (
        f"warning: no conversation logs at {trace} yet; "
        "soup serve --trace-log <dir>/<file>.jsonl writes them"
    ) in lines
    assert (
        f"warning: no feedback log at {feedback} yet; "
        "the loop reads it once feedback lines are written there"
    ) in lines
    assert f"trace_dir: {trace} (from --trace-dir)" in lines
    assert f"feedback_log: {feedback} (from --feedback-log)" in lines
    assert result.output.count("\x1b[33mwarning:\x1b[0m") == 2
    assert f"\x1b[1m{trace} (from --trace-dir)\x1b[0m" in result.output
    assert f"\x1b[1m{feedback} (from --feedback-log)\x1b[0m" in result.output

    saved = yaml.safe_load(STATE_PATH.read_text(encoding="utf-8"))
    assert saved["trace_dir"] == trace
    assert saved["feedback_log"] == feedback
