"""Literal config path messages through soup train (#2489)."""

from pathlib import Path

import pytest
from rich.console import Console
from typer.testing import CliRunner

from soup_cli.cli import app
from soup_cli.commands import train as train_command
from tests._windows_filenames import skip_colon_on_windows
from tests.conftest import strip_ansi

runner = CliRunner()
INVISIBLE = "\u202e"


@pytest.mark.parametrize(
    "name",
    [
        pytest.param(r"settings\[red].yaml", id="brackets-after-backslash"),
        pytest.param("settings-[red]:rocket:.yaml", marks=skip_colon_on_windows, id="alias"),
    ],
)
@pytest.mark.parametrize("exists", [False, True], ids=["missing", "loading"])
def test_config_path_messages(name, exists, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        train_command, "console",
        Console(width=500, force_terminal=True, color_system="standard", no_color=False),
    )
    path = Path(name + INVISIBLE)
    if exists:
        path.parent.mkdir(parents=True, exist_ok=True)
        Path("train.jsonl").write_text('{"text": "sample"}\n' * 8, encoding="utf-8")
        path.write_text(
            "base: fake-org/fake-model\ntask: sft\n"
            "data:\n  train: ./train.jsonl\n  format: plaintext\n  max_length: 64\n"
            "output: ./output\n",
            encoding="utf-8",
        )

    result = runner.invoke(
        app, ["--no-audit-log", "--no-telemetry", "train", "--config", str(path), "--dry-run"],
    )

    assert result.exit_code == (0 if exists else 1), (result.output, result.exception)
    assert INVISIBLE not in result.output
    lines = strip_ansi(result.output).splitlines()
    shown_path = str(Path(name))
    if exists:
        expected = f"Loading config from {shown_path}..."
        assert "Config valid. Ready to train!" in lines
        assert f"\x1b[2m{expected}\x1b[0m" in result.output
    else:
        expected = f"Config not found: {shown_path}"
        assert "Run soup init to create one." in lines
        assert f"\x1b[31m{expected}\x1b[0m" in result.output
    assert expected in lines
    assert not Path("output").exists()
