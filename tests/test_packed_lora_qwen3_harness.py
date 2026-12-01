"""The scripts behind ``benchmarks/packed-lora-qwen3-2026-12-01.md``, without a GPU: the rule that
selects the rows, the held-out loss's mean, and the table that sets the arms side by side."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from tests.conftest import strip_ansi

_HARNESS = Path(__file__).resolve().parents[1] / "benchmarks" / "harness"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, _HARNESS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


rows = _load("packed_lora_rows")
heldout = _load("packed_lora_heldout")
arms = _load("packed_lora_arms")


class _Tokenizer:
    """A chat template that gives every message ``per_message`` tokens, plus 3 for the
    generation prompt."""

    def __init__(self, per_message):
        self.per_message = per_message

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False):
        return {"input_ids": list(range(self.per_message * len(messages)
                                        + (3 if add_generation_prompt else 0)))}


class TestTheRowRule:
    def test_a_conversation_that_fills_the_length_is_a_row(self):
        messages = [{"role": "user"}, {"role": "assistant"}] * 2
        assert rows.keeps(_Tokenizer(130), messages, 512)

    def test_a_short_conversation_is_not(self):
        messages = [{"role": "user"}, {"role": "assistant"}] * 2
        assert not rows.keeps(_Tokenizer(127), messages, 512)  # 508 tokens

    def test_a_first_turn_that_leaves_no_room_for_the_answer_is_not(self):
        messages = [{"role": "user"}, {"role": "assistant"}] * 2
        assert not rows.keeps(_Tokenizer(400), messages, 512)  # first turn 403 > 384

    def test_the_first_turn_may_take_all_but_the_answer_room(self):
        messages = [{"role": "user"}] + [{"role": "assistant"}] * 3
        assert rows.keeps(_Tokenizer(381), messages, 512)  # 384 with the prompt

    def test_a_bare_list_of_ids_is_read_too(self):
        class Bare(_Tokenizer):
            def apply_chat_template(self, *args, **kwargs):
                return super().apply_chat_template(*args, **kwargs)["input_ids"]

        assert rows.keeps(Bare(130), [{"role": "user"}] * 4, 512)

    def test_the_hash_is_the_files(self, tmp_path):
        path = tmp_path / "rows.jsonl"
        path.write_bytes(b"abc")
        assert rows.sha256_file(str(path)) == (
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")


class TestTheHeldoutMean:
    def test_it_is_per_token_not_per_batch(self):
        assert heldout.mean_loss([(10.0, 5), (30.0, 15)]) == pytest.approx(2.0)
        assert heldout.mean_loss([(10.0, 5), (3.0, 1)]) == pytest.approx(13.0 / 6)

    def test_nothing_scored_is_an_error(self):
        with pytest.raises(ValueError):
            heldout.mean_loss([])


def _write_arm(root, name, losses, heldout_loss=None, seconds=1.0):
    out = root / name
    out.mkdir()
    with open(out / "steps.jsonl", "w", encoding="utf-8") as handle:
        for step in range(1, len(losses) + 1):
            handle.write(json.dumps({"step": step, "seconds": seconds, "alloc_peak_mib": 100.0,
                                     "reserved_peak_mib": 120.0}) + "\n")
    with open(out / "log.jsonl", "w", encoding="utf-8") as handle:
        for step, loss in enumerate(losses, start=1):
            handle.write(json.dumps({"step": step, "loss": loss, "grad_norm": 1.0,
                                     "num_tokens": step * 4096}) + "\n")
    if heldout_loss is not None:
        (out / "heldout.json").write_text(json.dumps({"heldout_loss": heldout_loss}))


class TestTheArmsTable:
    def test_window_means(self):
        losses = [1.0, 2.0, 3.0, 4.0]
        assert arms.window_mean(losses, 1, 2) == 1.5
        assert arms.window_mean(losses, 3, 4) == 3.5
        assert arms.window_mean(losses, 1, 4) == 2.5
        with pytest.raises(ValueError):
            arms.window_mean(losses, 5, 6)

    def test_percent_over(self):
        assert arms.percent_over(1.001, 1.0) == pytest.approx(0.1)
        assert arms.percent_over(0.99, 1.0) == pytest.approx(-1.0)

    def test_the_deltas_are_against_the_reference(self, tmp_path, capsys):
        plain = [2.0] * 8 + [1.0, 1.0]
        packed = [2.0] * 8 + [1.001, 1.001]
        _write_arm(tmp_path, "plain", plain, heldout_loss=1.5, seconds=2.0)
        _write_arm(tmp_path, "packed", packed, heldout_loss=1.503, seconds=1.0)
        _write_arm(tmp_path, "base", [2.0] * 3, heldout_loss=2.2)
        out = tmp_path / "evidence.json"
        code = arms.main(["--runs", str(tmp_path), "--arms", "plain", "packed",
                          "--reference", "plain", "--base", "base", "--warmup", "1",
                          "--last", "2", "--windows", "1-5", "6-10", "--out", str(out)])
        assert code == 0
        evidence = json.loads(out.read_text())
        by_name = {arm["name"]: arm for arm in evidence["arms"]}
        delta = by_name["packed"]["delta_pct"]
        assert delta["last2"] == pytest.approx(0.1)
        assert delta["heldout"] == pytest.approx(0.2)
        assert delta["step1"] == 0 and delta["1-5"] == 0
        assert by_name["packed"]["tokens_per_s"] == pytest.approx(2 * by_name["plain"][
            "tokens_per_s"])
        assert evidence["base_heldout_loss"] == 2.2
        text = " ".join(strip_ansi(capsys.readouterr().out).split())
        assert "| packed |" in text and "base model, held-out loss: 2.2000" in text
