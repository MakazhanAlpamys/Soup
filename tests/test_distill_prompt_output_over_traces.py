"""``soup distill-prompt`` must not write its dataset over the --traces file.

The output is written with an atomic replace, so ``--output traces.jsonl``
(or ``./traces.jsonl``) swapped the traces for the distilled rows after
every teacher call had been made, and the command still reported done.
"""

from __future__ import annotations

from pathlib import Path
from typing import List

import pytest
from typer.testing import CliRunner

TRACES = '{"prompt": "What is 2+2?"}\n{"prompt": "Capital of France?"}\n'


@pytest.fixture
def provider_calls(monkeypatch) -> List[str]:
    import soup_cli.utils.prompt_distill as distill_mod

    calls: List[str] = []

    def reply(prompt: str) -> dict:
        calls.append(prompt)
        return {"text": f"answer to {prompt}"}

    monkeypatch.setattr(distill_mod, "_build_provider_fn", lambda *a, **k: reply)
    return calls


def _run(tmp_path: Path, monkeypatch, output: str, *extra: str):
    from soup_cli.cli import app

    monkeypatch.chdir(tmp_path)
    (tmp_path / "traces.jsonl").write_text(TRACES, encoding="utf-8")
    return CliRunner().invoke(
        app,
        [
            "distill-prompt",
            "--traces", "traces.jsonl",
            "--teacher", "big-model",
            "--student", "small-model",
            "--output", output,
            *extra,
        ],
    )


@pytest.mark.parametrize("output", ["traces.jsonl", "./traces.jsonl", "sub/../traces.jsonl"])
@pytest.mark.parametrize("strategy", ["sft", "preference"])
def test_output_naming_traces_is_refused(tmp_path, monkeypatch, provider_calls, output, strategy):
    (tmp_path / "sub").mkdir()
    result = _run(tmp_path, monkeypatch, output, "--strategy", strategy)

    assert result.exit_code == 2, result.output
    assert "same file" in result.output
    assert provider_calls == []
    assert (tmp_path / "traces.jsonl").read_text(encoding="utf-8") == TRACES


def test_plan_only_refuses_the_same_collision(tmp_path, monkeypatch, provider_calls):
    result = _run(tmp_path, monkeypatch, "traces.jsonl", "--plan-only")

    assert result.exit_code == 2, result.output
    assert (tmp_path / "traces.jsonl").read_text(encoding="utf-8") == TRACES


def test_sdk_plan_refuses_output_over_traces(tmp_path, monkeypatch):
    from soup_cli.utils.prompt_distill import build_distill_prompt_plan

    monkeypatch.chdir(tmp_path)
    (tmp_path / "traces.jsonl").write_text(TRACES, encoding="utf-8")
    with pytest.raises(ValueError, match="same file"):
        build_distill_prompt_plan(
            traces_path="traces.jsonl",
            teacher="big-model",
            student="small-model",
            strategy="sft",
            output_path="./traces.jsonl",
        )


def test_distinct_output_still_written(tmp_path, monkeypatch, provider_calls):
    result = _run(tmp_path, monkeypatch, "distilled.jsonl")

    assert result.exit_code == 0, result.output
    assert len(provider_calls) == 2
    assert (tmp_path / "traces.jsonl").read_text(encoding="utf-8") == TRACES
    lines = (tmp_path / "distilled.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
