"""soup audit-log prints the text of the log file and a typed path as typed, not as markup."""

import json
import re
from pathlib import Path

import pytest
from rich.console import Console
from typer.testing import CliRunner

from soup_cli.cli import app
from tests._windows_filenames import skip_colon_on_windows
from tests.conftest import strip_ansi

runner = CliRunner()

_CONTROLS = "\x9b\u202e"


# One spelling per way the old code went wrong: a tag, a closing tag with
# nothing to close (a MarkupError), an emoji code, and a tag with control
# characters, so the strip and the escape are pinned separately.
_VALUES = [
    "x[red]n",
    "[/]n",
    pytest.param("n:warning:", id="emoji-code"),
    f"x[bold]n{_CONTROLS}",
]
# A file name cannot hold a slash, so no closing tag with nothing to close.
_NAMES = [
    "x[red]n.jsonl",
    pytest.param("n:warning:.jsonl", marks=skip_colon_on_windows, id="emoji-code"),
    f"x[bold]n{_CONTROLS}.jsonl",
]
_FIELDS = ["timestamp", "command", "exit_code", "operator_id", "host_id"]
_PLAIN = {
    "timestamp": "t0",
    "command": "cmd",
    "exit_code": "0",
    "operator_id": "op",
    "host_id": "host",
}


@pytest.fixture(autouse=True)
def _env(monkeypatch, tmp_path):
    """Rich wraps at the terminal width, which CI sets differently from a laptop."""
    monkeypatch.setattr("soup_cli.commands.audit_log.console", Console(width=500, height=100))
    monkeypatch.setenv("COLUMNS", "500")
    workdir = tmp_path / "work"
    workdir.mkdir()
    monkeypatch.chdir(workdir)


def _plain(result) -> str:
    return " ".join(strip_ansi(result.output).split())


def _shown(value: str) -> str:
    return "".join(ch for ch in value if ch not in _CONTROLS)


def _not_shown(text: str) -> bool:
    return "\x9b" not in text and "\u202e" not in text


@pytest.mark.parametrize("field", _FIELDS)
@pytest.mark.parametrize("value", _VALUES)
def test_tail_shows_a_field_of_the_log_as_typed(field, value):
    record = dict(_PLAIN, **{field: value})
    Path("audit.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")

    result = runner.invoke(app, ["audit-log", "tail", "--path", "audit.jsonl"])

    assert result.exit_code == 0, (result.output, repr(result.exception))
    text = _plain(result)
    cells = [_shown(str(record[name])) for name in _FIELDS]
    # Cells are separated by a border: a box character, or "|" on a terminal without them.
    assert re.search(r" \W+ ".join(re.escape(cell) for cell in cells), text)
    assert _not_shown(text)


@pytest.mark.parametrize("name", _NAMES)
def test_rotate_names_the_rotated_log_as_typed(name):
    Path(name).write_bytes(b"x" * (1024 * 1024 + 1))

    result = runner.invoke(app, ["audit-log", "rotate", "--path", name, "--cap-mb", "1"])

    assert result.exit_code == 0, (result.output, repr(result.exception))
    text = _plain(result)
    assert f"Rotated {_shown(name)} -> {_shown(name)}.1" in text
    assert _not_shown(text)


# --- #3689: a log over the cap that could not be rotated is a failure, not "nothing to do" ---

_OVER_1_MIB = b"x" * (1024 * 1024 + 1)


def _block_with_directory(log: Path) -> str:
    Path(f"{log}.1").mkdir()
    return f"{log}.1"


def _block_with_symlink(log: Path) -> str:
    target = Path("elsewhere.jsonl")
    target.write_text("kept\n", encoding="utf-8")
    Path(f"{log}.1").symlink_to(target)
    return f"{log}.1"


_BLOCKERS = [
    pytest.param(_block_with_directory, "could not be renamed", id="directory-at-backup"),
    pytest.param(
        _block_with_symlink,
        "is a symlink",
        marks=pytest.mark.requires_symlink,
        id="symlink-at-backup",
    ),
]


@pytest.mark.parametrize(("block", "reason"), _BLOCKERS)
def test_rotate_that_fails_over_the_cap_exits_1_and_says_why(block, reason):
    log = Path("audit.jsonl")
    log.write_bytes(_OVER_1_MIB)
    backup = block(log)

    result = runner.invoke(app, ["audit-log", "rotate", "--path", str(log), "--cap-mb", "1"])

    assert result.exit_code == 1, (result.output, repr(result.exception))
    text = _plain(result)
    assert "Rotate failed: audit.jsonl is over the 1 MiB cap but could not be rotated" in text
    assert reason in text
    assert backup in text
    assert "No rotation needed." not in text
    assert log.read_bytes() == _OVER_1_MIB


@pytest.mark.parametrize(("block", "reason"), _BLOCKERS)
def test_rotate_raises_when_the_rotation_was_due_but_failed(block, reason):
    from soup_cli.utils.audit_log import RotateError, _rotate

    log = Path("audit.jsonl")
    log.write_bytes(_OVER_1_MIB)
    block(log)

    with pytest.raises(RotateError, match=reason) as info:
        _rotate(str(log), cap_bytes=1024 * 1024)
    assert info.value.size == len(_OVER_1_MIB)
    assert isinstance(info.value, OSError)


def test_rotate_names_the_reason_when_the_size_cannot_be_read(monkeypatch):
    from soup_cli.utils import audit_log

    Path("audit.jsonl").write_bytes(b"x")

    def _denied(path):
        raise PermissionError(13, "Permission denied", path)

    monkeypatch.setattr(audit_log.os.path, "getsize", _denied)

    result = runner.invoke(app, ["audit-log", "rotate", "--path", "audit.jsonl", "--cap-mb", "1"])

    assert result.exit_code == 1, (result.output, repr(result.exception))
    text = _plain(result)
    assert "Rotate failed: audit.jsonl could not be checked against the 1 MiB cap" in text
    assert "the size of audit.jsonl could not be read: Permission denied" in text
    assert "No rotation needed." not in text


def test_rotate_names_the_reason_when_the_old_backup_cannot_be_removed(monkeypatch):
    from soup_cli.utils import audit_log

    log = Path("audit.jsonl")
    log.write_bytes(_OVER_1_MIB)
    Path("audit.jsonl.1").write_text("old\n", encoding="utf-8")

    def _denied(path):
        raise PermissionError(13, "Permission denied", path)

    monkeypatch.setattr(audit_log.os, "unlink", _denied)

    result = runner.invoke(app, ["audit-log", "rotate", "--path", str(log), "--cap-mb", "1"])

    assert result.exit_code == 1, (result.output, repr(result.exception))
    text = _plain(result)
    assert "the old backup audit.jsonl.1 could not be removed: Permission denied" in text
    assert log.read_bytes() == _OVER_1_MIB
    assert Path("audit.jsonl.1").read_text(encoding="utf-8") == "old\n"


@pytest.mark.parametrize("size", [0, 1024 * 1024], ids=["empty", "at-the-cap"])
def test_rotate_under_or_at_the_cap_still_needs_no_rotation(size):
    Path("audit.jsonl").write_bytes(b"x" * size)
    Path("audit.jsonl.1").mkdir()

    result = runner.invoke(app, ["audit-log", "rotate", "--path", "audit.jsonl", "--cap-mb", "1"])

    assert result.exit_code == 0, (result.output, repr(result.exception))
    assert "No rotation needed." in _plain(result)


def test_rotate_of_a_missing_log_still_needs_no_rotation():
    result = runner.invoke(app, ["audit-log", "rotate", "--path", "absent.jsonl", "--cap-mb", "1"])

    assert result.exit_code == 0, (result.output, repr(result.exception))
    assert "No rotation needed." in _plain(result)


@pytest.mark.parametrize("old_backup", [False, True], ids=["no-backup", "file-backup"])
def test_rotate_over_the_cap_still_rotates(old_backup):
    log = Path("audit.jsonl")
    log.write_bytes(_OVER_1_MIB)
    if old_backup:
        Path("audit.jsonl.1").write_text("old\n", encoding="utf-8")

    result = runner.invoke(app, ["audit-log", "rotate", "--path", str(log), "--cap-mb", "1"])

    assert result.exit_code == 0, (result.output, repr(result.exception))
    assert "Rotated audit.jsonl -> audit.jsonl.1" in _plain(result)
    assert not log.exists()
    assert Path("audit.jsonl.1").read_bytes() == _OVER_1_MIB


@pytest.mark.parametrize(("block", "reason"), _BLOCKERS)
def test_rotate_if_needed_stays_best_effort(block, reason, caplog):
    from soup_cli.utils.audit_log import rotate_if_needed

    log = Path("audit.jsonl")
    log.write_bytes(_OVER_1_MIB)
    block(log)

    with caplog.at_level("WARNING", logger="soup_cli.utils.audit_log"):
        assert rotate_if_needed(str(log), cap_bytes=1024 * 1024) is False
    assert [r for r in caplog.records if r.levelname == "WARNING"]
    assert log.read_bytes() == _OVER_1_MIB


@pytest.mark.parametrize(("block", "reason"), _BLOCKERS)
def test_append_audit_event_still_appends_when_rotation_fails(block, reason):
    from soup_cli.utils.audit_log import AuditEvent, append_audit_event

    log = Path("audit.jsonl")
    log.write_bytes(b"x" * 200)
    block(log)
    event = AuditEvent(
        timestamp="2026-12-05T00:00:00Z",
        command="version",
        args=(),
        exit_code=0,
        host_id="host",
        operator_id="op",
    )

    append_audit_event(event, str(log), cap_bytes=100, redact=False)

    data = log.read_bytes()
    assert data.startswith(b"x" * 200)
    assert json.loads(data[200:])["command"] == "version"
