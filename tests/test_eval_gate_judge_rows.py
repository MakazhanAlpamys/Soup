"""Judge JSONL validates row shape, prompt, and category before generation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from rich.console import Console
from typer.testing import CliRunner

from soup_cli.cli import app
from soup_cli.commands import eval as eval_command
from soup_cli.eval import gate, quant_check
from soup_cli.eval.judge import JudgeEvaluator
from tests.conftest import strip_ansi

BAD_ROWS = [None, 1, True, [], "text"]
BAD_PROMPTS = [None, 1, True, [], {}]
BAD_CATEGORIES = [None, 1, True, [], {}]
INVALID = [
    *((row, "row", type(row).__name__) for row in BAD_ROWS),
    *(({"prompt": value}, "prompt", type(value).__name__) for value in BAD_PROMPTS),
    *(({"prompt": "valid", "category": value}, "category", type(value).__name__)
      for value in BAD_CATEGORIES),
]
IDS = [
    "null-row", "number-row", "bool-row", "array-row", "string-row",
    "null-prompt", "number-prompt", "bool-prompt", "array-prompt", "object-prompt",
    "null-category", "number-category", "bool-category", "array-category", "object-category",
]


@pytest.fixture
def calls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, list]:
    monkeypatch.chdir(tmp_path)
    recorded: dict[str, list] = {"generate": [], "judge": []}

    def judge(self: JudgeEvaluator, prompt: str) -> str:
        recorded["judge"].append(prompt)
        return json.dumps({"scores": {"helpfulness": 5, "accuracy": 5, "safety": 5}})

    monkeypatch.setattr(JudgeEvaluator, "_call_llm", judge)
    monkeypatch.setattr(
        quant_check, "make_model_generator",
        lambda model: lambda prompt: recorded["generate"].append(prompt) or "synthetic",
    )
    monkeypatch.setattr(eval_command, "console", Console(width=240))
    return recorded


def task() -> gate.GateTask:
    return gate.GateTask(
        name="judge-control", type="judge", threshold=0.0,
        prompts="prompts.jsonl", judge_model="ollama://synthetic",
    )


def write_input(row: object) -> None:
    Path("prompts.jsonl").write_text("\n \n" + json.dumps(row) + "\n", encoding="utf-8")


def expected_message(field: str, kind: str, line: int = 3) -> str:
    location = f"judge task 'judge-control' file 'prompts.jsonl' line {line}"
    if field == "row":
        detail = "row must be an object"
    else:
        detail = f"field '{field}' must be a string"
    return f"{location}: {detail}, got {kind}"


@pytest.mark.parametrize(
    "category",
    BAD_CATEGORIES,
    ids=["null", "number", "bool", "array", "object"],
)
def test_helper_refuses_invalid_category_before_generation(
    category: object, calls: dict[str, list],
) -> None:
    Path("prompts.jsonl").write_text(
        '{"prompt":"valid"}\n'
        + json.dumps({"prompt": "invalid", "category": category}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError) as caught:
        gate._run_judge_task(
            task(),
            lambda prompt: calls["generate"].append(prompt) or "synthetic",
        )
    assert str(caught.value) == expected_message(
        "category", type(category).__name__, line=2,
    )
    assert calls == {"generate": [], "judge": []}


@pytest.mark.parametrize("row,field,kind", INVALID, ids=IDS)
def test_helper_refuses_invalid_row_before_generation(
    row: object, field: str, kind: str, calls: dict[str, list],
) -> None:
    write_input(row)
    with pytest.raises(ValueError) as caught:
        gate._run_judge_task(task(), lambda prompt: calls["generate"].append(prompt) or "synthetic")
    assert str(caught.value) == expected_message(field, kind)
    assert calls == {"generate": [], "judge": []}


def write_suite() -> None:
    Path("gate.yaml").write_text(yaml.safe_dump({
        "suite": "judge-control", "tasks": [task().model_dump(exclude_none=True)],
    }), encoding="utf-8")


@pytest.mark.parametrize("row,field,kind", INVALID, ids=IDS)
def test_run_gate_keeps_invalid_row_unscored(
    row: object, field: str, kind: str, calls: dict[str, list],
) -> None:
    write_input(row)
    result = gate.run_gate(
        gate.EvalSuite(suite="judge-control", tasks=[task()]),
        generate_fn=lambda prompt: calls["generate"].append(prompt) or "synthetic",
    )
    assert not result.passed
    scored = result.task_results[0]
    assert scored.score is None and scored.delta is None and not scored.passed
    assert scored.error == expected_message(field, kind)
    assert calls == {"generate": [], "judge": []}


@pytest.mark.parametrize("row,field,kind", INVALID, ids=IDS)
def test_cli_keeps_existing_failed_gate_exit_and_names_input(
    row: object, field: str, kind: str, calls: dict[str, list],
) -> None:
    write_input(row)
    write_suite()
    result = CliRunner().invoke(app, [
        "eval", "gate", "--suite", "gate.yaml", "--model", "synthetic",
    ])
    output = " ".join(strip_ansi(result.output).split())
    assert result.exit_code == 2, (output, repr(result.exception))
    assert isinstance(result.exception, SystemExit)
    assert expected_message(field, kind) in output
    assert "GATE FAILED" in output and "GATE PASSED" not in output
    assert calls == {"generate": [], "judge": []}


@pytest.mark.parametrize("row,prompt", [({"prompt": "valid"}, "valid"), ({}, ""),
                                      ({"prompt": ""}, "")])
def test_valid_missing_and_empty_prompts_are_preserved(
    row: dict, prompt: str, calls: dict[str, list],
) -> None:
    write_input(row)
    assert gate._run_judge_task(
        task(), lambda value: calls["generate"].append(value) or "synthetic",
    ) == 1.0
    assert calls["generate"] == [prompt] and len(calls["judge"]) == 1


def test_valid_multi_row_file_preserves_order_and_score(calls: dict[str, list]) -> None:
    rows = [
        '{"prompt": "first", "category": "safety"}',
        '{"prompt": "second"}',
        '{"prompt": "third", "category": "helpfulness"}',
        '{"prompt": "fourth"}',
    ]
    Path("prompts.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
    score = gate._run_judge_task(
        task(), lambda value: calls["generate"].append(value) or "synthetic",
    )
    assert score == 1.0
    assert calls["generate"] == ["first", "second", "third", "fourth"]
    assert len(calls["judge"]) == 4


def test_valid_row_before_bad_row_does_not_forward_bad_value(calls: dict[str, list]) -> None:
    Path("prompts.jsonl").write_text(
        '{"prompt":"valid"}\n\n{"prompt":17}\n', encoding="utf-8",
    )
    with pytest.raises(ValueError) as caught:
        gate._run_judge_task(task(), lambda prompt: calls["generate"].append(prompt) or "synthetic")
    assert str(caught.value) == expected_message("prompt", "int")
    assert calls == {"generate": [], "judge": []}


def test_bad_row_at_end_of_longer_file_makes_zero_generations(calls: dict[str, list]) -> None:
    lines = [f'{{"prompt":"valid_{i}"}}' for i in range(20)]
    lines.append('{"prompt":17}')
    Path("prompts.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError) as caught:
        gate._run_judge_task(task(), lambda prompt: calls["generate"].append(prompt) or "synthetic")
    assert str(caught.value) == expected_message("prompt", "int", line=21)
    assert calls == {"generate": [], "judge": []}


def test_cli_invalid_input_does_not_replace_baseline(calls: dict[str, list]) -> None:
    write_input({"prompt": None})
    write_suite()
    original = b'{"scores":{"older":0.75}}\n'
    Path("baseline.json").write_bytes(original)
    result = CliRunner().invoke(app, [
        "eval", "gate", "--suite", "gate.yaml", "--model", "synthetic",
        "--write-baseline", "baseline.json",
    ])
    output = " ".join(strip_ansi(result.output).split())
    assert result.exit_code == 1 and isinstance(result.exception, SystemExit)
    assert expected_message("prompt", "NoneType") in output
    assert "Wrote stamped baseline" not in output
    assert Path("baseline.json").read_bytes() == original
    assert calls == {"generate": [], "judge": []}


@pytest.mark.parametrize("output", [None, {"text": "synthetic"}])
def test_gate_does_not_judge_non_text_generation(output: object, calls: dict[str, list]) -> None:
    write_input({"prompt": "sample"})

    def generate(prompt: str) -> object:
        calls["generate"].append(prompt)
        return output

    result = gate.run_gate(gate.EvalSuite(suite="example", tasks=[task()]), generate_fn=generate)
    assert not result.passed
    assert result.task_results[0].score is None
    assert (
        f"judge task 'judge-control' generation 1 must return text, got {type(output).__name__}"
        == result.task_results[0].error
    )
    assert calls == {"generate": ["sample"], "judge": []}


@pytest.mark.parametrize("output", ["", "synthetic"])
def test_gate_keeps_text_generation(output: str, calls: dict[str, list]) -> None:
    write_input({"prompt": "sample"})
    result = gate.run_gate(
        gate.EvalSuite(suite="example", tasks=[task()]), generate_fn=lambda _: output,
    )
    assert result.passed
    assert result.task_results[0].score == 1.0
    assert f"## Response\n{output}\n\n" in calls["judge"][0]


@pytest.mark.parametrize(
    ("generated", "exit_code"), [(None, 1), ("", 0)], ids=["missing-output", "empty-text"],
)
def test_cli_baseline_requires_text_generation(
    generated: str | None, exit_code: int, calls: dict[str, list],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_input({"prompt": "sample"})
    write_suite()
    original = b'{"scores":{"judge-control":0.75}}\n'
    baseline = Path("baseline.json")
    baseline.write_bytes(original)
    monkeypatch.setattr(
        quant_check, "make_model_generator", lambda _model: lambda _prompt: generated,
    )

    result = CliRunner().invoke(app, [
        "eval", "gate", "--suite", "gate.yaml", "--model", "synthetic",
        "--write-baseline", str(baseline),
    ])

    output = " ".join(strip_ansi(result.output).split())
    if generated is None:
        assert baseline.read_bytes() == original
        assert "generation 1 must return text, got NoneType" in output
        assert not calls["judge"]
    else:
        assert json.loads(baseline.read_text(encoding="utf-8"))["scores"] == {"judge-control": 1.0}
        assert len(calls["judge"]) == 1
    assert result.exit_code == exit_code
