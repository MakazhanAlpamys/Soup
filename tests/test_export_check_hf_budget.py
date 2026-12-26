"""The HF export-check SDK factories honor their configured generation budget."""

import sys
from array import array
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from soup_cli.eval.export_check import (
    HFCausalLMEvaluator,
    make_hf_adapter_evaluator,
    make_hf_evaluator,
)


@pytest.fixture
def fake_hf(monkeypatch):
    model = Mock(config=SimpleNamespace(n_positions=256))
    model.generate.return_value = [array("i", [11, 12, 13])]
    tokenizer = Mock(pad_token_id=0)
    tokenizer.return_value = {"input_ids": SimpleNamespace(shape=(1, 2))}
    tokenizer.decode.return_value = "answer"
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoModelForCausalLM=Mock(from_pretrained=Mock(return_value=model)),
        AutoTokenizer=Mock(from_pretrained=Mock(return_value=tokenizer)),
    ))
    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(
        PeftModel=Mock(from_pretrained=Mock(return_value=model)),
    ))
    return model, tokenizer


@pytest.mark.parametrize(
    "factory, args",
    [(make_hf_evaluator, ("base",)), (make_hf_adapter_evaluator, ("adapter", "base"))],
    ids=["base", "adapter"],
)
def test_factory_budget_controls_generation_and_prompt_limit(factory, args, fake_hf):
    model, tokenizer = fake_hf
    evaluator = factory(*args, max_new_tokens=7)
    result = evaluator.generate("hello")

    assert model.generate.call_args.kwargs["max_new_tokens"] == 7
    assert tokenizer.call_args.kwargs["max_length"] == evaluator.max_prompt_tokens() == 249
    assert result.token_ids == [13]


def test_explicit_call_budget_overrides_factory_default(fake_hf):
    model, tokenizer = fake_hf
    evaluator = make_hf_evaluator("base", max_new_tokens=7)
    evaluator.generate("hello", max_new_tokens=4)

    assert model.generate.call_args.kwargs["max_new_tokens"] == 4
    assert tokenizer.call_args.kwargs["max_length"] == evaluator.max_prompt_tokens(4) == 252


def test_direct_evaluator_keeps_128_token_default(fake_hf):
    model, tokenizer = fake_hf
    evaluator = HFCausalLMEvaluator(model, tokenizer)
    evaluator.generate("hello")

    assert model.generate.call_args.kwargs["max_new_tokens"] == 128
    assert tokenizer.call_args.kwargs["max_length"] == evaluator.max_prompt_tokens() == 128
