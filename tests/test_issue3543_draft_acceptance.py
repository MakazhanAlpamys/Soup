"""CPU contracts for cross-tokenizer acceptance and its CI gate (#3543)."""

import json
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from soup_cli.commands import draft as cli
from soup_cli.utils.draft import (
    PROBE_CORPUS,
    AcceptanceReport,
    count_accepted_spans,
    measure_acceptance,
    same_tokenizer,
)


def tokenizer(*, swapped=False, merges=(), compound_tokens=("ab", "axcd")):
    from tokenizers import Tokenizer, decoders, models
    from transformers import PreTrainedTokenizerFast

    words = ["[UNK]", "p", "x", "a", "b", "c", "d", "pa", *compound_tokens, "é", "[EOS]"]
    if swapped:
        words[3], words[4] = words[4], words[3]
    backend = Tokenizer(models.BPE({word: i for i, word in enumerate(words)}, list(merges),
                                   unk_token="[UNK]"))
    backend.decoder = decoders.Fuse()
    return PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", eos_token="[EOS]")


class Transitions:
    """A deterministic causal model with an explicit next token for each input token."""

    def __init__(self, tok, moves):
        import torch

        self.table = torch.tensor([
            tok.convert_tokens_to_ids(moves.get(tok.convert_ids_to_tokens(i), "x"))
            for i in range(len(tok))
        ])

    def parameters(self):
        yield self.table

    def __call__(self, input_ids):
        import torch

        logits = torch.nn.functional.one_hot(self.table[input_ids], len(self.table))
        return SimpleNamespace(logits=logits)

    def generate(self, input_ids, max_new_tokens, **kwargs):
        import torch

        for _ in range(max_new_tokens):
            input_ids = torch.cat((input_ids, self.table[input_ids[:, -1:]]), dim=1)
        return input_ids


def run_cli_measure(tmp_path, monkeypatch, target_pair, draft_pair, prompts, tokens, expected_exit):
    monkeypatch.chdir(tmp_path)
    pairs = {"target": (*target_pair, "cpu"), "draft": (*draft_pair, "cpu")}
    monkeypatch.setattr(cli, "_vocab_size_of", lambda *_: len(target_pair[1]))
    monkeypatch.setattr(cli, "_load_pair_member", lambda model_id, **kw: pairs[model_id])
    monkeypatch.setattr(cli, "measure_throughput", lambda *args, **kwargs: 10.0)
    (tmp_path / "prompts.jsonl").write_text(
        "".join(json.dumps({"prompt": p}) + "\n" for p in prompts), encoding="utf-8"
    )
    result = CliRunner().invoke(cli.app, [
        "measure", "--target", "target", "--draft", "draft", "--prompts", "prompts.jsonl",
        "--max-new-tokens", str(tokens), "--device", "cpu",
        "--min-acceptance", "0.8", "--output", "report.json",
    ])
    assert result.exit_code == expected_exit, (result.output, result.exception)
    return json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("case,expected_total,expected_rate,expected_exit", [
    ("shift-cross", 8, 0.0, 2),
    ("boundary", 2, 0.5, 2),
    ("four-ab", 8, 1.0, 0),
    ("shift-same", 8, 0.0, 2),
])
def test_cli_score_and_gate(case, expected_total, expected_rate, expected_exit, tmp_path,
                            monkeypatch):
    target_tok = tokenizer()
    merges = {"boundary": [("p", "a")], "four-ab": [("a", "b")]}.get(case, [])
    draft_tok = tokenizer(swapped=case != "shift-same", merges=merges)
    target = Transitions(target_tok, {"p": "a", "a": "b", "b": "a", "x": "a"})
    moves = {"p": "ab", "ab": "ab"} if case == "four-ab" else {
        "p": "b", "a": "a", "b": "b", "x": "a"
    }
    draft = Transitions(draft_tok, moves)
    prompts = ["p", "x"] if case == "boundary" else ["p"]
    report = run_cli_measure(
        tmp_path, monkeypatch, (target, target_tok), (draft, draft_tok), prompts,
        1 if case == "boundary" else 8, expected_exit,
    )
    assert report["n_generated_tokens"] == expected_total
    assert report["acceptance_rate"] == expected_rate
    assert report["scoring_method"] == (
        "shared_token_ids_v1" if case == "shift-same" else "cross_tokenizer_prefix_v1"
    )


@pytest.mark.parametrize("swapped,draft_word,rate,exit_code", [
    (True, "axcd", 0.0, 2),
    (False, "ab", 1.0, 0),
    (False, "axcd", 0.0, 2),
])
def test_unprobed_token_ids_through_measure(tmp_path, monkeypatch, swapped, draft_word,
                                           rate, exit_code):
    target_tok = tokenizer(merges=[("a", "b")])
    compounds = ("axcd", "ab") if swapped else ("ab", "axcd")
    draft_tok = tokenizer(merges=[("a", "b")], compound_tokens=compounds)
    for text in PROBE_CORPUS:
        assert target_tok.encode(text, add_special_tokens=False) == draft_tok.encode(
            text, add_special_tokens=False
        )
    if swapped:
        assert target_tok.decode([8]) == "ab"
        assert draft_tok.decode([8]) == "axcd"
    target = Transitions(target_tok, {"p": "ab"})
    draft = Transitions(draft_tok, {"p": draft_word})
    report = run_cli_measure(
        tmp_path, monkeypatch, (target, target_tok), (draft, draft_tok), ["p"], 1, exit_code,
    )
    assert report["n_generated_tokens"] == 1
    assert report["acceptance_rate"] == rate
    assert report["scoring_method"] == (
        "cross_tokenizer_prefix_v1" if swapped else "shared_token_ids_v1"
    )


def test_added_token_id_mismatch_precedes_probe_encoding(monkeypatch):
    from unittest.mock import Mock

    a, b = tokenizer(), tokenizer()
    a.add_tokens(["<common>"])
    b.add_tokens(["<common>"])
    assert len(a.get_vocab()) > a.vocab_size
    assert same_tokenizer(a, b)
    a.add_tokens(["<soup-a>", "<soup-b>"])
    b.add_tokens(["<soup-b>", "<soup-a>"])
    assert a.vocab_size == b.vocab_size
    assert a.convert_tokens_to_ids("<soup-a>") != b.convert_tokens_to_ids("<soup-a>")
    encode = Mock(wraps=a.encode)
    monkeypatch.setattr(a, "encode", encode)
    assert not same_tokenizer(a, b)
    encode.assert_not_called()


def test_truncated_maps_cannot_hide_a_swapped_id(monkeypatch):
    target = tokenizer()
    draft = tokenizer(compound_tokens=("axcd", "ab"))
    assert target.decode([8]) != draft.decode([8])
    for tok in (target, draft):
        partial = {token: i for token, i in tok.get_vocab().items() if token not in ("ab", "axcd")}
        monkeypatch.setattr(tok, "get_vocab", lambda partial=partial: partial)
    assert target.get_vocab() == draft.get_vocab()
    assert len(target.get_vocab()) < target.vocab_size
    assert not same_tokenizer(target, draft)


def test_report_records_the_scorer_used_when_vocab_lookup_recovers(tmp_path, monkeypatch):
    from unittest.mock import Mock

    from soup_cli.utils import draft as scoring

    target, draft = tokenizer(), tokenizer()
    lookup = Mock(side_effect=[OSError("vocabulary temporarily unavailable"), draft.get_vocab()])
    monkeypatch.setattr(draft, "get_vocab", lookup)
    cross_score = Mock(wraps=scoring._cross_tokenizer_accepted)
    monkeypatch.setattr(scoring, "_cross_tokenizer_accepted", cross_score)
    report = run_cli_measure(
        tmp_path, monkeypatch, (Transitions(target, {"p": "a"}), target),
        (Transitions(draft, {"p": "a"}), draft), ["p"], 1, 0,
    )
    assert report["scoring_method"] == "cross_tokenizer_prefix_v1"
    cross_score.assert_called_once()
    lookup.assert_called_once_with()


def test_identical_maps_still_check_encode_behavior():
    from tokenizers.normalizers import Lowercase

    a, b = byte_tokenizer(), byte_tokenizer()
    b.backend_tokenizer.normalizer = Lowercase()
    assert a.get_vocab() == b.get_vocab()
    probe = PROBE_CORPUS[0]  # "Hello, world!" distinguishes the two normalizers.
    assert a.encode(probe, add_special_tokens=False) != b.encode(probe, add_special_tokens=False)
    assert not same_tokenizer(a, b)


@pytest.mark.parametrize("fresh_prediction,expected", [("c", 3), ("x", 2)])
def test_recovery_uses_the_corrected_prefix(fresh_prediction, expected):
    target_tok, draft_tok = tokenizer(), tokenizer(swapped=True)
    target = Transitions(target_tok, {"p": "a", "a": "b", "b": "c", "c": "d"})
    # One draft token proposes axcd. Its trailing cd has no credit in the first round.
    draft = Transitions(draft_tok, {"p": "axcd", "b": fresh_prediction, "c": "d"})
    assert count_accepted_spans(["axcd"], list("abcd")) == 1
    assert measure_acceptance(target, draft, target_tok, ["p"], max_new_tokens=4,
                              draft_tokenizer=draft_tok) == (expected, 4)


def test_valid_alternate_draft_tokenization_uses_its_own_next_logit():
    target_tok, draft_tok = tokenizer(), tokenizer(swapped=True, merges=[("a", "b")])
    target = Transitions(target_tok, {"p": "ab"})
    # The reference encodes "pab" as [p, ab]. The draft actually proposes [a, b].
    # Reading the next logit after [p, ab] would give x instead of b.
    draft = Transitions(draft_tok, {"p": "a", "a": "b", "ab": "x"})
    assert measure_acceptance(target, draft, target_tok, ["p"], max_new_tokens=1,
                              draft_tokenizer=draft_tok) == (1, 1)


def byte_tokenizer(*, swapped=False, merges=()):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    words = sorted(pre_tokenizers.ByteLevel.alphabet())
    if swapped:
        a, b = words.index("a"), words.index("b")
        words[a], words[b] = words[b], words[a]
    words.extend(left + right for left, right in merges)
    backend = Tokenizer(models.BPE({word: i for i, word in enumerate(words)}, list(merges)))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    return PreTrainedTokenizerFast(tokenizer_object=backend)


def test_lossy_decoding_does_not_supply_a_verified_restart():
    target_tok, draft_tok = byte_tokenizer(), byte_tokenizer(swapped=True)
    # Distinct invalid UTF-8 bytes both decode to U+FFFD. Re-encoding it gives yet
    # another ID sequence; a correct-looking "a" from that origin proves nothing.
    for tok, word in [(target_tok, "¡"), (draft_tok, "¢")]:
        assert tok.decode([tok.convert_tokens_to_ids(word)]) == "\ufffd"
    last = draft_tok.tokenize("p\ufffd")[-1]
    assert measure_acceptance(
        Transitions(target_tok, {"p": "¡", "¡": "a"}),
        Transitions(draft_tok, {"p": "¢", last: "a"}), target_tok, ["p"],
        max_new_tokens=2, draft_tokenizer=draft_tok,
    ) == (0, 2)


@pytest.mark.parametrize("merged_reference", [False, True])
def test_draft_bytes_cover_one_complete_target_token_in_context(merged_reference):
    first, second = byte_tokenizer().tokenize("é")
    target_tok = tokenizer()
    draft_tok = byte_tokenizer(merges=[(first, second)] if merged_reference else [])
    assert len(draft_tok.tokenize("é")) == (1 if merged_reference else 2)
    draft = Transitions(draft_tok, {"p": first, first: second})
    assert measure_acceptance(
        Transitions(target_tok, {"p": "é"}), draft, target_tok, ["p"],
        max_new_tokens=1, draft_tokenizer=draft_tok,
    ) == (1, 1)


def test_legacy_report_retains_unversioned_score():
    old = dict(target="t", draft="d", n_prompts=1, n_generated_tokens=8,
               acceptance_rate=0.875, verdict="STRONG", tok_s_plain=None, tok_s_assisted=None,
               speedup=None, num_assistant_tokens=5, soup_version="0.78.0")
    loaded = AcceptanceReport(**json.loads(json.dumps(old)))
    assert (loaded.acceptance_rate, loaded.n_generated_tokens) == (0.875, 8)
    assert loaded.scoring_method is None

@pytest.mark.parametrize("width,char", [(2, "é"), (3, "€"), (4, "🦊")])
def test_verified_target_bytes_count_together(width, char):
    from tokenizers import AddedToken

    target_tok, draft_tok = byte_tokenizer(), tokenizer(swapped=True)
    if char not in draft_tok.get_vocab():
        draft_tok.add_tokens([AddedToken(char, normalized=False)])
    parts = target_tok.tokenize(char)
    assert len(parts) == width
    target = Transitions(target_tok, dict(zip(["p", *parts[:-1]], parts)))
    draft = Transitions(draft_tok, {"p": char})
    assert measure_acceptance(target, draft, target_tok, ["p"], max_new_tokens=width,
                              draft_tokenizer=draft_tok) == (width, width)
    miss = Transitions(draft_tok, {"p": "x"})
    assert measure_acceptance(target, miss, target_tok, ["p"], max_new_tokens=width,
                              draft_tokenizer=draft_tok) == (0, width)


@pytest.mark.parametrize("stop,expected", [(True, 0), (False, 1)])
def test_round_cannot_extend_a_draft_stop_id(stop, expected):
    target_tok, draft_tok = tokenizer(), tokenizer(swapped=True)
    # "ab" is a single target token. "a" is a configured generation stop ID for the draft.
    target = Transitions(target_tok, {"p": "ab"})
    draft = Transitions(draft_tok, {"p": "a", "a": "b"})
    stop_ids = [draft_tok.eos_token_id, draft_tok.convert_tokens_to_ids("a")]
    draft.generation_config = SimpleNamespace(eos_token_id=stop_ids if stop else None)
    assert measure_acceptance(target, draft, target_tok, ["p"], max_new_tokens=1,
                              draft_tokenizer=draft_tok) == (expected, 1)


def test_restart_preserves_an_automatically_appended_prompt_special():
    from tokenizers.processors import TemplateProcessing

    target_tok, draft_tok = tokenizer(), tokenizer(swapped=True)
    draft_tok.backend_tokenizer.post_processor = TemplateProcessing(
        single="$A [EOS]", special_tokens=[("[EOS]", draft_tok.eos_token_id)]
    )
    assert draft_tok.tokenize("p", add_special_tokens=True) == ["p", "[EOS]"]
    # The first proposal misses. The corrected draft context is [p, EOS, a].
    target = Transitions(target_tok, {"p": "a", "a": "b"})
    draft = Transitions(draft_tok, {"[EOS]": "x", "a": "b"})
    assert measure_acceptance(target, draft, target_tok, ["p"], max_new_tokens=2,
                              draft_tokenizer=draft_tok) == (1, 2)

def test_generated_byte_ids_need_not_use_the_canonical_merge():
    first, second = byte_tokenizer().tokenize("é")
    target_tok = byte_tokenizer(merges=[(first, second)])
    draft_tok = tokenizer(swapped=True)
    assert len(target_tok.encode("é", add_special_tokens=False)) == 1
    target = Transitions(target_tok, {"p": first, first: second})
    draft = Transitions(draft_tok, {"p": "é"})
    assert measure_acceptance(target, draft, target_tok, ["p"], max_new_tokens=2,
                              draft_tokenizer=draft_tok) == (2, 2)


@pytest.mark.parametrize("correction", ["a", " a"])
def test_suffix_template_correction_preserves_spaces_in_context(correction):
    from tokenizers import AddedToken, pre_tokenizers, processors

    target_tok = tokenizer()
    target_tok.add_tokens([AddedToken(" a", normalized=False)])
    draft_tok = byte_tokenizer(merges=[("Ġ", "a")])
    draft_tok.backend_tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True)
    draft_tok.add_special_tokens({"eos_token": "[END]"})
    draft_tok.backend_tokenizer.post_processor = processors.TemplateProcessing(
        single="$A [END]", special_tokens=[("[END]", draft_tok.eos_token_id)]
    )
    assert draft_tok.tokenize("a") == ["Ġa"]
    last = "a" if correction == "a" else "Ġa"
    assert draft_tok.tokenize("p" + correction)[-1] == last
    target = Transitions(target_tok, {"p": correction, correction: "b"})
    draft = Transitions(draft_tok, {"[END]": "x", last: "b"})
    assert measure_acceptance(target, draft, target_tok, ["p"], max_new_tokens=2,
                              draft_tokenizer=draft_tok) == (1, 2)
