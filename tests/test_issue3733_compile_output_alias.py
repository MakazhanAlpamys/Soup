"""#3733: soup compile / compile-tools must refuse an --output aliasing their inputs."""

from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from soup_cli.cli import app

runner = CliRunner()


def _write_compile_inputs(tmp_path):
    (tmp_path / "program.py").write_text("# original\n", encoding="utf-8")
    (tmp_path / "suite.jsonl").write_text('{"q": "hi"}\n', encoding="utf-8")


def _write_tool_inputs(tmp_path, spec_name="spec.json"):
    spec = {
        "openapi": "3.0.0",
        "info": {"title": "t", "version": "1"},
        "paths": {
            "/widgets": {
                "get": {
                    "operationId": "listWidgets",
                    "description": "List all the widgets",
                }
            }
        },
    }
    (tmp_path / spec_name).write_text(json.dumps(spec), encoding="utf-8")
    (tmp_path / "eval.jsonl").write_text('{"q": "1"}\n', encoding="utf-8")


@pytest.mark.parametrize("spelling", ["program.py", "./program.py", "sub/../program.py"])
def test_compile_output_over_program_refused(tmp_path, monkeypatch, spelling):
    import soup_cli.utils.prompt_compile as pc

    monkeypatch.chdir(tmp_path)
    (tmp_path / "sub").mkdir()
    _write_compile_inputs(tmp_path)
    original = (tmp_path / "program.py").read_text(encoding="utf-8")
    called = []
    monkeypatch.setattr(
        pc,
        "_OPTIMIZER_RUN_OVERRIDE",
        lambda plan: called.append(plan) or pc.CompileResult("# compiled\n", 0.9, 1, True),
    )

    result = runner.invoke(
        app,
        ["compile", "program.py", "--eval", "suite.jsonl", "--output", spelling],
    )

    assert result.exit_code == 2, result.output
    assert "program_path" in result.output
    # No optimizer call, and the program is intact.
    assert called == []
    assert (tmp_path / "program.py").read_text(encoding="utf-8") == original


def test_compile_output_over_eval_suite_refused(tmp_path, monkeypatch):
    import soup_cli.utils.prompt_compile as pc

    monkeypatch.chdir(tmp_path)
    _write_compile_inputs(tmp_path)
    called = []
    monkeypatch.setattr(
        pc,
        "_OPTIMIZER_RUN_OVERRIDE",
        lambda plan: called.append(plan) or pc.CompileResult("# compiled\n", 0.9, 1, True),
    )

    result = runner.invoke(
        app,
        ["compile", "program.py", "--eval", "suite.jsonl", "-o", "suite.jsonl"],
    )

    assert result.exit_code == 2, result.output
    assert "eval_suite_path" in result.output
    assert called == []
    assert (tmp_path / "suite.jsonl").read_text(encoding="utf-8") == '{"q": "hi"}\n'


def test_compile_plan_only_also_refuses(tmp_path, monkeypatch):
    import soup_cli.utils.prompt_compile as pc

    monkeypatch.chdir(tmp_path)
    _write_compile_inputs(tmp_path)
    monkeypatch.setattr(pc, "_OPTIMIZER_RUN_OVERRIDE", None)

    result = runner.invoke(
        app,
        [
            "compile",
            "program.py",
            "--eval",
            "suite.jsonl",
            "--output",
            "program.py",
            "--plan-only",
        ],
    )

    assert result.exit_code == 2, result.output
    assert (tmp_path / "program.py").read_text(encoding="utf-8") == "# original\n"


def test_compile_default_output_name_shielded(tmp_path, monkeypatch):
    """A program literally named compiled_program.py is refused even without -o."""

    monkeypatch.chdir(tmp_path)
    (tmp_path / "compiled_program.py").write_text("# original\n", encoding="utf-8")
    (tmp_path / "suite.jsonl").write_text('{"q": "hi"}\n', encoding="utf-8")

    result = runner.invoke(
        app,
        ["compile", "compiled_program.py", "--eval", "suite.jsonl", "--plan-only"],
    )

    assert result.exit_code == 2, result.output
    assert "program_path" in result.output


def test_compile_distinct_output_still_runs(tmp_path, monkeypatch):
    import soup_cli.utils.prompt_compile as pc

    monkeypatch.chdir(tmp_path)
    _write_compile_inputs(tmp_path)
    monkeypatch.setattr(
        pc, "_OPTIMIZER_RUN_OVERRIDE", lambda plan: pc.CompileResult("# compiled\n", 0.9, 1, True)
    )

    result = runner.invoke(
        app,
        ["compile", "program.py", "--eval", "suite.jsonl", "-o", "out.py"],
    )

    assert result.exit_code == 0, result.output
    assert (tmp_path / "out.py").read_text(encoding="utf-8") == "# compiled\n"
    assert (tmp_path / "program.py").read_text(encoding="utf-8") == "# original\n"


@pytest.mark.parametrize("spelling", ["spec.json", "./spec.json", "sub/../spec.json"])
def test_compile_tools_output_over_spec_refused(tmp_path, monkeypatch, spelling):
    import soup_cli.utils.compile_tools as ct

    monkeypatch.chdir(tmp_path)
    (tmp_path / "sub").mkdir()
    _write_tool_inputs(tmp_path)
    original = (tmp_path / "spec.json").read_text(encoding="utf-8")
    called = []
    monkeypatch.setattr(ct, "_TOOL_OPTIMIZER_OVERRIDE", lambda d, e, o: called.append(d) or d)

    result = runner.invoke(
        app,
        [
            "compile-tools",
            "spec.json",
            "--eval",
            "eval.jsonl",
            "--optimizer",
            "textgrad",
            "--output",
            spelling,
        ],
    )

    assert result.exit_code == 2, result.output
    assert "spec_path" in result.output
    assert called == []
    assert (tmp_path / "spec.json").read_text(encoding="utf-8") == original


def test_compile_tools_output_over_eval_suite_refused(tmp_path, monkeypatch):
    import soup_cli.utils.compile_tools as ct

    monkeypatch.chdir(tmp_path)
    _write_tool_inputs(tmp_path)
    called = []
    monkeypatch.setattr(ct, "_TOOL_OPTIMIZER_OVERRIDE", lambda d, e, o: called.append(d) or d)

    result = runner.invoke(
        app,
        [
            "compile-tools",
            "spec.json",
            "--eval",
            "eval.jsonl",
            "--optimizer",
            "textgrad",
            "--output",
            "eval.jsonl",
        ],
    )

    assert result.exit_code == 2, result.output
    assert "eval_suite_path" in result.output
    assert called == []
    assert (tmp_path / "eval.jsonl").read_text(encoding="utf-8") == '{"q": "1"}\n'
