"""Literal adapter output refusal messages through the CLI (#2489)."""

import json
from pathlib import Path

import pytest
from rich.console import Console
from typer.testing import CliRunner

from soup_cli.cli import app
from soup_cli.commands import adapters
from soup_cli.utils import adapter_diff
from tests._windows_filenames import skip_colon_on_windows
from tests.conftest import strip_ansi


@pytest.mark.parametrize(
    "name", ["adapter-[copy]", pytest.param("adapter-[copy]:rocket:", marks=skip_colon_on_windows)],
)
@pytest.mark.parametrize("command", ["merge", "arithmetic"])
def test_output_refusal_displays_original_paths(command, name, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(adapter_diff, "require_adapter_dependencies", lambda dependencies: None)
    monkeypatch.setattr(
        adapters, "console",
        Console(
            width=320, height=30, force_terminal=True, color_system="standard",
            no_color=False, legacy_windows=False,
        ),
    )

    paths = (Path(name), Path("other"))
    files = {}
    for path in paths:
        path.mkdir()
        config_file = path / "adapter_config.json"
        config_file.write_text(json.dumps({"base_model_name_or_path": "fixture/base"}), "utf-8")
        files[config_file] = config_file.read_bytes()

    if command == "merge":
        args = [name, "other"]
        input_label = "adapter"
    else:
        args = ["a+b", "--adapter", f"a={name}", "--adapter", "b=other"]
        input_label = "adapter a"

    result = CliRunner().invoke(
        app, ["--no-audit-log", "--no-telemetry", "adapters", command, *args, "--output", name],
    )

    expected = (
        f"Output path refused: --output '{name}' is the same file as {input_label} '{name}'; "
        "choose a different --output"
    )
    assert result.exit_code == 1, (result.output, result.exception)
    assert expected in strip_ansi(result.output).splitlines()
    assert f"\x1b[31m{expected}\x1b[0m" in result.output
    assert {file: file.read_bytes() for path in paths for file in path.iterdir()} == files
