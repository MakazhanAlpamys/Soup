"""Performance reports use the token budget the generator actually received."""

import json
import sys
from types import SimpleNamespace

import pytest

from soup_cli.eval import quant_performance
from soup_cli.eval.custom import EvalTask
from soup_cli.eval.quant_check import (
    make_model_generator,
    render_markdown,
    run_performance_quant_check,
)


@pytest.mark.parametrize(
    ("after_budget", "shared_budget", "caption"),
    [
        (64, 64, "max_new_tokens=64"),
        (128, None, "max_new_tokens=before:64, after:128"),
        (None, None, "max_new_tokens=before:64, after:unknown"),
    ],
    ids=["equal", "unequal", "unreported"],
)
def test_performance_reports_configured_token_budgets(
    monkeypatch, after_budget, shared_budget, caption,
):
    requested_budgets = []
    clock = [0.0]

    class Tokenizer:
        eos_token_id = 0

        def __call__(self, prompt, **kwargs):
            return {"input_ids": SimpleNamespace(shape=(1, 1))}

        def decode(self, tokens, **kwargs):
            return "ok"

    class Model:
        dtype = "float32"
        device = "cpu"

        def eval(self):
            return self

        def generate(self, *, max_new_tokens, **kwargs):
            requested_budgets.append(max_new_tokens)
            clock[0] += 0.01
            return [[0, 1]]

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *args, **kwargs: Tokenizer()),
        AutoModelForCausalLM=SimpleNamespace(from_pretrained=lambda *args, **kwargs: Model()),
    ))
    monkeypatch.setattr(quant_performance, "time", SimpleNamespace(perf_counter=lambda: clock[0]))

    def make_after():
        generator = make_model_generator("after", max_new_tokens=after_budget or 64)
        if after_budget is None and hasattr(generator, "max_new_tokens"):
            del generator.max_new_tokens
        return generator

    result = run_performance_quant_check(
        before_factory=lambda: make_model_generator("before", max_new_tokens=64),
        after_factory=make_after,
        tasks=[EvalTask(prompt="question", expected="ok")],
        device="cpu",
        warmup=0,
        repeats=1,
    )

    assert requested_budgets == [64, after_budget or 64]
    assert result.rows[0].verdict == "OK"
    performance = json.loads(result.to_json())["performance"]
    assert performance["max_new_tokens"] == shared_budget
    assert performance["before"]["max_new_tokens"] == 64
    assert performance["after"]["max_new_tokens"] == after_budget
    assert caption in render_markdown(result)
