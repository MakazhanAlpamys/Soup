"""Live eval must render the system prompt the model was trained with (#3730)."""

import json

import pytest
from typer.testing import CliRunner

from soup_cli.cli import app
from soup_cli.utils import live_eval

_TEMPLATE = (
    "{{ bos_token }}"
    "{% for message in messages %}"
    "{% if message['role'] == 'system' %}system-{{ message['content'] }}-end "
    "{% else %}{{ message['content'] }} "
    "{% endif %}"
    "{% endfor %}"
)


@pytest.fixture
def tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast

    vocab = {word: index for index, word in enumerate(
        ["<unk>", "<bos>", "<eos>", "hello", "world", "system", "end", "be", "terse", "marker"]
    )}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    backend.post_processor = processors.TemplateProcessing(
        single="<bos> $A", special_tokens=[("<bos>", 1)]
    )
    tok = PreTrainedTokenizerFast(
        tokenizer_object=backend, bos_token="<bos>", eos_token="<eos>",
        pad_token="<eos>", unk_token="<unk>",
    )
    tok.chat_template = _TEMPLATE
    return tok


def test_encode_prompt_without_system_prompt_matches_today(tokenizer):
    """``encode_prompt`` is byte-identical to the previous single-user-turn shape."""
    encoded_now = live_eval.encode_prompt(tokenizer, "hello", return_tensors=None)
    encoded_kwargs = live_eval.encode_prompt(
        tokenizer, "hello", return_tensors=None, system_prompt=None,
    )
    assert encoded_now["input_ids"] == encoded_kwargs["input_ids"]
    # Today: exactly one user turn, no system role marker.
    assert "system" not in tokenizer.decode(encoded_now["input_ids"])


def test_render_prompt_template_with_system_prompt_keeps_user_turn(tokenizer):
    """The system turn is prepended AND the user turn is still rendered (#3730)."""
    encoded = live_eval.encode_prompt(
        tokenizer, "hello", return_tensors=None, system_prompt="be terse",
    )
    decoded = tokenizer.decode(encoded["input_ids"])
    assert "system" in decoded
    assert "be" in decoded
    assert "terse" in decoded
    assert "hello" in decoded
    # The system turn must add tokens over the user-only baseline.
    base = live_eval.encode_prompt(tokenizer, "hello", return_tensors=None)
    assert len(encoded["input_ids"]) > len(base["input_ids"])


def test_render_prompt_template_without_system_prompt_falls_back_to_raw(tokenizer):
    """A tokenizer with no chat template ignores ``system_prompt`` (no list, no system turn)."""
    tokenizer.chat_template = None
    with_system = live_eval.encode_prompt(
        tokenizer, "hello", return_tensors=None, system_prompt="be terse",
    )
    raw = tokenizer("hello")["input_ids"]
    assert with_system["input_ids"] == raw


def test_make_generator_applies_system_prompt_on_every_call(monkeypatch, tokenizer):
    """The closure snapshots ``system_prompt`` and applies it to every ``_gen`` call."""
    import torch

    seen = []
    # Capture the ORIGINAL implementation before patching, so the fake can delegate
    # back to it (the patched module lookup would otherwise recurse forever).
    original = live_eval._render_prompt_template

    def fake_render(tokenizer, prompt, *, chat_template_kwargs=None, system_prompt=None):
        seen.append({"prompt": prompt, "system_prompt": system_prompt})
        return original(
            tokenizer, prompt, chat_template_kwargs=chat_template_kwargs,
            system_prompt=system_prompt,
        )

    monkeypatch.setattr(live_eval, "_render_prompt_template", fake_render)

    class Recorder:
        def generate(self, input_ids, **kwargs):
            return torch.cat([input_ids, input_ids[:, -1:]], dim=1)

    gen = live_eval.make_generator(
        "unused", loaded=(Recorder(), tokenizer, "cpu"), system_prompt="be terse",
    )
    # Mutating the caller-side value MUST NOT affect what the closure sends:
    # the snapshot is taken at construction time.
    caller_value = ["be terse"]
    caller_value[0] = "changed after construction"
    gen("first")
    gen("second")
    assert [item["system_prompt"] for item in seen] == ["be terse", "be terse"]
    assert [item["prompt"] for item in seen] == ["first", "second"]


def test_make_generator_rejects_empty_or_non_string_system_prompt(tokenizer):
    import torch

    class Recorder:
        def generate(self, input_ids, **kwargs):
            return torch.cat([input_ids, input_ids[:, -1:]], dim=1)

    for bad in ("", "   ", True, 42):
        with pytest.raises(ValueError, match="system_prompt must be a non-empty string or None"):
            live_eval.make_generator(
                "unused", loaded=(Recorder(), tokenizer, "cpu"), system_prompt=bad,
            )


def test_make_multi_generator_applies_system_prompt_on_every_call(monkeypatch, tokenizer):
    """``make_multi_generator`` mirrors the snapshot behaviour."""
    import torch

    seen = []
    original = live_eval._render_prompt_template

    def fake_render(tokenizer, prompt, *, chat_template_kwargs=None, system_prompt=None):
        seen.append({"prompt": prompt, "system_prompt": system_prompt})
        return original(
            tokenizer, prompt, chat_template_kwargs=chat_template_kwargs,
            system_prompt=system_prompt,
        )

    monkeypatch.setattr(live_eval, "_render_prompt_template", fake_render)

    class Recorder:
        def generate(self, input_ids, **kwargs):
            return torch.cat([input_ids, input_ids[:, -1:]], dim=1)

    multi = live_eval.make_multi_generator(
        "unused", loaded=(Recorder(), tokenizer, "cpu"), system_prompt="be terse",
    )
    multi("first", 1)
    multi("second", 1)
    assert [item["system_prompt"] for item in seen] == ["be terse", "be terse"]


def test_ship_cli_records_system_prompt_on_both_generators(monkeypatch, tmp_path):
    """A live ``soup ship`` run forwards ``--system-prompt`` to BOTH ``make_generator`` calls."""
    calls = []

    def factory(model_id, **kwargs):
        calls.append((model_id, kwargs))
        return lambda prompt: "answer" if model_id == "tuned" else "wrong"

    monkeypatch.chdir(tmp_path)
    (tmp_path / "tasks.jsonl").write_text(json.dumps(
        {"prompt": "hello", "expected": "answer", "scoring": "exact"}
    ) + "\n")
    monkeypatch.setattr(live_eval, "make_generator", factory)
    result = CliRunner().invoke(app, [
        "ship", "--base", "base", "--tuned", "tuned", "--device", "cpu",
        "--task-eval", "tasks.jsonl", "--system-prompt", "be terse",
    ])
    assert result.exit_code == 0, result.output
    assert [call[0] for call in calls] == ["base", "tuned"]
    assert all(call[1]["system_prompt"] == "be terse" for call in calls)


def test_ship_cli_rejects_empty_system_prompt_as_usage_error():
    result = CliRunner().invoke(app, [
        "ship", "--base", "base", "--tuned", "tuned", "--task-eval", "x.jsonl",
        "--system-prompt", "   ",
    ])
    assert result.exit_code == 3
    assert "--system-prompt" in result.output


def test_ship_cli_rejects_system_prompt_with_evidence():
    result = CliRunner().invoke(app, [
        "ship", "--evidence", "missing.json", "--system-prompt", "be terse",
    ])
    assert result.exit_code == 3
    assert "--system-prompt" in result.output


def test_ship_cli_forwards_system_prompt_through_verdict_live(monkeypatch):
    """``_verdict_live`` receives the flag — plumbing check at the CLI boundary."""
    import soup_cli.commands.ship as ship_module

    seen = {}

    def verdict(**kwargs):
        seen.update(kwargs)
        raise RuntimeError("stop after flag parsing")

    monkeypatch.setattr(ship_module, "_verdict_live", verdict)
    result = CliRunner().invoke(app, [
        "ship", "--base", "base", "--tuned", "tuned",
        "--task-eval", "tasks.jsonl", "--system-prompt", "be terse",
    ])
    assert isinstance(result.exception, RuntimeError)
    assert seen["system_prompt"] == "be terse"


def test_make_binding_records_system_prompt():
    """The evidence binding carries the live system prompt (#3730)."""
    from soup_cli.utils.ship_provenance import make_binding

    binding = make_binding(
        adapter=None, task_eval_sha256=None, source_data_sha256=None, data_sha256=None,
        suites=[], policy={"task_mode": "metric", "forgetting_threshold": 0.0,
                            "general_suite": [], "judge_model_sha256": None,
                            "noise_floor_runs": None},
        system_prompt="be terse",
    )
    assert binding["system_prompt"] == "be terse"

    # Backward-compatible: ``None`` is omitted, so existing emit flows are unaffected.
    binding_no = make_binding(
        adapter=None, task_eval_sha256=None, source_data_sha256=None, data_sha256=None,
        suites=[], policy={"task_mode": "metric", "forgetting_threshold": 0.0,
                            "general_suite": [], "judge_model_sha256": None,
                            "noise_floor_runs": None},
    )
    assert "system_prompt" not in binding_no
