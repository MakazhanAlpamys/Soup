"""Literal paths and metadata through soup adapters list and info (#2489)."""

import json
from pathlib import Path

import pytest
from rich.console import Console
from typer.testing import CliRunner

from soup_cli.cli import app
from soup_cli.commands import adapters as adapters_command
from tests._windows_filenames import skip_colon_on_windows
from tests.conftest import strip_ansi

runner = CliRunner()
BASE = "org/model-[red]:rocket:"
TARGET = r"q\[proj]:rocket:"
INVISIBLE = "\u202e"


@pytest.fixture(autouse=True)
def colored_console(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        adapters_command, "console",
        Console(
            width=500, height=25, force_terminal=True, color_system="standard", no_color=False,
            legacy_windows=False,
        ),
    )


def _invoke(command, path):
    return runner.invoke(
        app, ["--no-audit-log", "--no-telemetry", "adapters", command, str(path)],
    )


def _lines(result):
    assert INVISIBLE not in result.output
    return [
        " ".join(line.strip("│╭╮╰╯─ ").split())
        for line in strip_ansi(result.output).splitlines()
    ]


@pytest.fixture
def adapter():
    path = Path("scan-[red]") / "adapter-[bold]"
    path.mkdir(parents=True)
    (path / "adapter_config.json").write_text(
        json.dumps({
            "base_model_name_or_path": BASE + INVISIBLE,
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "r": 8,
            "lora_alpha": 16,
            "lora_dropout": 0,
            "target_modules": [TARGET + INVISIBLE, "v_proj"],
        }),
        encoding="utf-8",
    )
    return path


def test_list_shows_literal_scan_title_and_metadata(adapter):
    result = _invoke("list", adapter.parent)

    assert result.exit_code == 0, (result.output, result.exception)
    lines = _lines(result)
    title = strip_ansi(result.output).split("┏", 1)[0]
    expected_title = f"Adapters in {adapter.parent.resolve()}"
    assert "".join(title.split()) == "".join(expected_title.split())
    assert any(
        line.startswith(f"{adapter.name} │ {BASE} │ 8 │ LORA │ ") for line in lines
    )
    assert result.output.startswith("\x1b[3m")
    assert f"\x1b[1m{adapter.name}" in result.output


def test_info_shows_literal_panel_title_and_metadata(adapter):
    result = _invoke("info", adapter)

    assert result.exit_code == 0, (result.output, result.exception)
    lines = _lines(result)
    assert f"Adapter Info -- {adapter.name}" in lines
    assert f"Base model: {BASE}" in lines
    assert "PEFT type: LORA" in lines
    assert "Task: CAUSAL_LM" in lines
    assert "LoRA rank: 8, alpha: 16, dropout: 0" in lines
    assert f"Targets: {TARGET}, v_proj" in lines
    assert any(line.startswith("Size on disk: ") for line in lines)
    assert f"\x1b[1m{BASE}\x1b[0m" in result.output
    assert f"\x1b[1m{TARGET}, v_proj\x1b[0m" in result.output


@pytest.mark.parametrize(
    ("command", "exists", "message"),
    [
        ("list", False, "Directory not found"),
        ("info", False, "Adapter not found"),
        ("info", True, "No adapter_config.json in"),
    ],
)
def test_missing_paths_remain_literal_and_red(command, exists, message):
    path = Path("adapter-[bold]" + INVISIBLE)
    if exists:
        path.mkdir()

    result = _invoke(command, path)

    assert result.exit_code == 1, (result.output, result.exception)
    expected = f"{message}: adapter-[bold]"
    assert expected in _lines(result)
    assert f"\x1b[31m{expected}\x1b[0m" in result.output


@skip_colon_on_windows
def test_list_preserves_error_row_path_and_style():
    path = Path("broken-:rocket:[red]")
    path.mkdir()
    (path / "adapter_config.json").write_text("{", encoding="utf-8")

    result = _invoke("list", ".")

    assert result.exit_code == 0, (result.output, result.exception)
    assert f"{path.resolve()} │ error │ - │ - │ -" in _lines(result)
    assert f"\x1b[1m{path.resolve()}" in result.output
    assert "\x1b[31merror\x1b[0m" in result.output
