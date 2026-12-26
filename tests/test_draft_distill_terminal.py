"""Follow-up command quoting and terminal hygiene for ``soup draft distill``."""

import json
import shlex
from pathlib import Path

import pytest
from rich.console import Console

from soup_cli.cli import app
from soup_cli.commands import draft as draft_cmd
from tests._windows_filenames import skip_colon_on_windows
from tests.conftest import make_cli_runner, strip_ansi

_CONTROLS = "\x9b\u202e"


def _run_distill_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    target: str,
    output: str,
    width: int = 200,
    no_register: bool = False,
):
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("SOUP_DB_PATH", str(tmp_path / "runs.db"))
    monkeypatch.setenv("SOUP_DRAFT_REGISTRY_PATH", str(tmp_path / "drafts.json"))
    monkeypatch.setattr(draft_cmd, "console", Console(width=width, height=100))

    base = "student-base"
    # Real local configs take the mismatched-vocab branch without loading tokenizers or weights.
    for name, vocab in ((target, 32), (base, 16)):
        path = tmp_path / name
        path.mkdir(parents=True, exist_ok=True)
        (path / "config.json").write_text(
            json.dumps({"model_type": "gpt2", "vocab_size": vocab}), encoding="utf-8"
        )
    data = tmp_path / "data.jsonl"
    data.write_text('{"text": "test row"}\n', encoding="utf-8")

    monkeypatch.setattr(
        draft_cmd,
        "_run_distill",
        lambda **kw: Path(kw["out_dir"]).mkdir(parents=True, exist_ok=True),
    )

    args = [
        "draft",
        "distill",
        "--target",
        target,
        "--draft-base",
        base,
        "--data",
        "data.jsonl",
        "-o",
        output,
        "--steps",
        "1",
    ]
    if no_register:
        args.append("--no-register")
    return make_cli_runner().invoke(app, args)


def test_distill_hint_quotes_spaced_target_and_output_on_one_line(tmp_path, monkeypatch):
    target = Path("models") / "my target"
    output = Path("draft runs") / "my draft"

    result = _run_distill_cli(
        tmp_path, monkeypatch, target=str(target), output=str(output), width=40
    )

    assert result.exit_code == 0, (result.output, repr(result.exception))
    lines = strip_ansi(result.stdout).splitlines()
    hint = next(line.removeprefix("Next: ") for line in lines if line.startswith("Next: "))
    assert hint == (
        f'soup draft measure --target "{target.as_posix()}" '
        f'--draft "{output.as_posix()}" --prompts <p.jsonl>'
    )
    assert shlex.split(hint) == [
        "soup",
        "draft",
        "measure",
        "--target",
        target.as_posix(),
        "--draft",
        output.as_posix(),
        "--prompts",
        "<p.jsonl>",
    ]


def test_distill_hint_quotes_markup_and_shell_metacharacters(tmp_path, monkeypatch):
    target = Path("models") / "target [green]&"
    output = Path("draft runs") / "draft [red]&"

    result = _run_distill_cli(tmp_path, monkeypatch, target=str(target), output=str(output))

    assert result.exit_code == 0, (result.output, repr(result.exception))
    lines = strip_ansi(result.stdout).splitlines()
    hint = next(line.removeprefix("Next: ") for line in lines if line.startswith("Next: "))
    assert hint == (
        f'soup draft measure --target "{target.as_posix()}" '
        f'--draft "{output.as_posix()}" --prompts <p.jsonl>'
    )
    assert shlex.split(hint) == [
        "soup",
        "draft",
        "measure",
        "--target",
        target.as_posix(),
        "--draft",
        output.as_posix(),
        "--prompts",
        "<p.jsonl>",
    ]
    assert f"Draft written to {output}" in lines


@skip_colon_on_windows
def test_distill_completion_keeps_emoji_aliases_literal(tmp_path, monkeypatch):
    target = "target:warning:"
    output = "draft:warning:"

    result = _run_distill_cli(tmp_path, monkeypatch, target=target, output=output)

    assert result.exit_code == 0, (result.output, repr(result.exception))
    rendered = strip_ansi(result.stdout)
    assert f"Registered as the local draft for {target}" in rendered
    assert f"Draft written to {output}" in rendered
    assert (
        f"Next: soup draft measure --target {target} --draft {output} --prompts <p.jsonl>"
        in rendered.splitlines()
    )


@pytest.mark.parametrize(
    ("target", "output", "no_register"),
    [
        pytest.param("target %done%", "draft-out", False, id="percent-in-target"),
        pytest.param("target-model", "draft %done%", False, id="percent-in-output"),
        pytest.param(
            f"target [bold]x{_CONTROLS}",
            f"draft [bold]y{_CONTROLS}",
            True,
            id="controls-no-register",
        ),
    ],
)
def test_distill_hint_uses_prose_for_shell_specific_paths(
    tmp_path, monkeypatch, target, output, no_register
):
    result = _run_distill_cli(
        tmp_path, monkeypatch, target=target, output=output, no_register=no_register
    )

    assert result.exit_code == 0, (result.output, repr(result.exception))
    assert "\x9b" not in result.stdout and "\u202e" not in result.stdout
    lines = strip_ansi(result.stdout).splitlines()
    shown_target = target.replace("\x9b", "").replace("\u202e", "")
    shown_output = output.replace("\x9b", "").replace("\u202e", "")
    assert any(f"Distilling {shown_target} ->" in line for line in lines)
    assert f"Draft written to {shown_output}" in lines
    assert (
        "Next: pass the target and draft paths above as --target and --draft to "
        "soup draft measure --prompts <p.jsonl>. Quote them for your shell."
    ) in lines
    assert not any(line.startswith("Next: soup draft measure") for line in lines)


@pytest.mark.parametrize(
    ("target", "output", "windows_separators", "expected"),
    [
        (
            r"C:\Users\me\target",
            r"C:\Users\me\draft",
            True,
            "Next: soup draft measure --target C:/Users/me/target "
            "--draft C:/Users/me/draft --prompts <p.jsonl>",
        ),
        (
            r"C:\Users\me\my target",
            r"C:\Users\me\my draft",
            True,
            'Next: soup draft measure --target "C:/Users/me/my target" '
            '--draft "C:/Users/me/my draft" --prompts <p.jsonl>',
        ),
        (
            r"C:\Users\me\target %TMP%",
            r"C:\Users\me\draft",
            True,
            "Next: pass the target and draft paths above as --target and --draft to "
            "soup draft measure --prompts <p.jsonl>. Quote them for your shell.",
        ),
        (
            r"C:\Users\me\target",
            r"C:\Users\me\draft %TMP%",
            True,
            "Next: pass the target and draft paths above as --target and --draft to "
            "soup draft measure --prompts <p.jsonl>. Quote them for your shell.",
        ),
        (
            r"models\target",
            "draft-out",
            False,
            "Next: pass the target and draft paths above as --target and --draft to "
            "soup draft measure --prompts <p.jsonl>. Quote them for your shell.",
        ),
        (
            "org/target",
            r"draft\out",
            False,
            "Next: pass the target and draft paths above as --target and --draft to "
            "soup draft measure --prompts <p.jsonl>. Quote them for your shell.",
        ),
        (
            "org/target",
            "draft/out",
            False,
            "Next: soup draft measure --target org/target --draft draft/out --prompts <p.jsonl>",
        ),
    ],
    ids=[
        "windows-plain",
        "windows-spaces",
        "windows-percent-target-prose",
        "windows-percent-output-prose",
        "posix-backslash-target-prose",
        "posix-backslash-output-prose",
        "posix-plain",
    ],
)
def test_next_measure_hint_windows_and_posix_quoting(
    target, output, windows_separators, expected
):
    assert (
        draft_cmd._next_measure_hint(
            target, output, windows_separators=windows_separators
        ).plain
        == expected
    )
