"""Tests for GitHub issue #304: cross-tokenizer drafts.

Covers:
1. same_tokenizer regression
2. Cross-tokenizer span-based acceptance kernel
3. Acceptance test that catches raw-ID comparison bugs
4. Cross-tokenizer distillation config (_build_distill_config_yaml with uld_strategy)
5. Same-tokenizer distill regression
6. Universal Assisted Decoding (UAD) capability detection and tokenizer plumbing
7. Unsupported transformers version / capability error path
8. Serve integration (_load_draft_tokenizer, _create_app, _generate_response)
"""

import json
from typing import Sequence
from unittest.mock import MagicMock
from unittest.mock import patch as mock_patch

import pytest

from tests.conftest import strip_ansi


# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------
class _FakeTok:
    def __init__(
        self,
        vocab_size: int = 32000,
        encode_map: dict | None = None,
        decode_map: dict | None = None,
    ):
        self.vocab_size = vocab_size
        self._encode_map = encode_map or {}
        self._decode_map = decode_map or {}
        self.pad_token_id = 0
        self.eos_token_id = 1

    def get_vocab(self):
        return {self._decode_map.get(i, f"<tok_{i}>"): i for i in range(self.vocab_size)}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text in self._encode_map:
            return list(self._encode_map[text])
        return [1, 2, 3]

    def decode(self, token_ids: Sequence[int], **kwargs) -> str:
        pieces = []
        for tid in token_ids:
            tid_int = int(tid)
            if tid_int in self._decode_map:
                pieces.append(self._decode_map[tid_int])
            else:
                pieces.append(f"<tok_{tid_int}>")
        return "".join(pieces)

    def __call__(self, text: str, return_tensors: str | None = None, **kwargs):
        import torch

        ids = self.encode(text)
        tensor_ids = torch.tensor([ids])
        return {"input_ids": tensor_ids, "attention_mask": torch.ones_like(tensor_ids)}


# ---------------------------------------------------------------------------
# PART 1: same_tokenizer regression
# ---------------------------------------------------------------------------
class TestSameTokenizerRegression:
    def test_identical_tokenizer_is_true(self):
        from soup_cli.utils.draft import same_tokenizer

        tok = _FakeTok(32000)
        assert same_tokenizer(tok, tok) is True
        assert same_tokenizer(_FakeTok(32000), _FakeTok(32000)) is True

    def test_shared_ids_are_independent_of_class_and_map_order(self):
        from collections import OrderedDict

        from soup_cli.utils.draft import same_tokenizer

        class OrderedTok(_FakeTok):
            def get_vocab(self):
                return OrderedDict(super().get_vocab())

        class ReversedTok(OrderedTok):
            def get_vocab(self):
                return OrderedDict(reversed(super().get_vocab().items()))

        assert same_tokenizer(OrderedTok(4), ReversedTok(4))

    def test_different_vocab_size_is_false(self):
        from soup_cli.utils.draft import same_tokenizer

        a, b = _FakeTok(2), _FakeTok(3)
        a.get_vocab = MagicMock(wraps=a.get_vocab)
        assert same_tokenizer(a, b) is False
        a.get_vocab.assert_not_called()

    def test_same_vocab_size_differing_ids_is_false(self):
        from soup_cli.utils.draft import PROBE_CORPUS, same_tokenizer

        probe = PROBE_CORPUS[0]
        tok_a = _FakeTok(32000, {probe: [10, 20, 30]})
        tok_b = _FakeTok(32000, {probe: [99, 88, 77]})
        assert same_tokenizer(tok_a, tok_b) is False

    @pytest.mark.parametrize("failure", ["absent", "raises", "none", "empty", "non_mapping"])
    def test_unavailable_maps_are_incompatible_even_if_probes_match(self, failure):
        from types import SimpleNamespace

        from soup_cli.utils.draft import same_tokenizer

        def get_vocab():
            if failure == "raises":
                raise NotImplementedError
            if failure == "non_mapping":
                return ["token"]
            return {} if failure == "empty" else None

        def make_tok():
            tok = SimpleNamespace(vocab_size=1, encode=lambda *args, **kwargs: [0])
            if failure != "absent":
                tok.get_vocab = get_vocab
            return tok

        assert same_tokenizer(make_tok(), make_tok()) is False

    def test_broken_tokenizer_is_false(self):
        from soup_cli.utils.draft import same_tokenizer

        class _Broken(_FakeTok):
            def encode(self, text, add_special_tokens=False):
                raise RuntimeError("crash")

        assert same_tokenizer(_FakeTok(32000), _Broken()) is False


# ---------------------------------------------------------------------------
# PART 2: Cross-tokenizer acceptance kernel (pure functions)
# ---------------------------------------------------------------------------
class TestCrossTokenizerAcceptanceKernel:
    def test_empty_pieces_scores_zero(self):
        from soup_cli.utils.draft import compute_acceptance_spans, count_accepted_spans

        assert count_accepted_spans([], ["hello"]) == 0
        assert count_accepted_spans(["hello"], []) == 0
        assert count_accepted_spans([], []) == 0
        assert compute_acceptance_spans([], ["hello"]) == 0.0
        assert compute_acceptance_spans(["hello"], []) == 0.0

    def test_identical_pieces_scores_full(self):
        from soup_cli.utils.draft import compute_acceptance_spans, count_accepted_spans

        draft = ["The", " quick", " brown", " fox"]
        target = ["The", " quick", " brown", " fox"]
        assert count_accepted_spans(draft, target) == 4
        assert compute_acceptance_spans(draft, target) == 1.0

    def test_different_tokenization_boundaries_same_text_scores_full(self):
        """When draft and target split identical text at different boundaries,
        acceptance must be 100% (all target tokens are matched)."""
        from soup_cli.utils.draft import compute_acceptance_spans, count_accepted_spans

        target = ["Hello", " world", "!"]
        draft = ["Hel", "lo", " ", "world", "!"]
        assert count_accepted_spans(draft, target) == 3
        assert compute_acceptance_spans(draft, target) == 1.0

    def test_partial_match_scores_correctly_not_trivially_one(self):
        """Demonstrates that non-matching spans are rejected."""
        from soup_cli.utils.draft import compute_acceptance_spans, count_accepted_spans

        target = ["The", " quick", " brown", " fox"]
        draft = ["The", " fast", " brown", " fox"]
        # Only the first target token was proposed before the mismatch.
        assert count_accepted_spans(draft, target) == 1
        assert compute_acceptance_spans(draft, target) == 0.25

    def test_completely_different_text_scores_zero(self):
        from soup_cli.utils.draft import compute_acceptance_spans, count_accepted_spans

        target = ["apples", " and", " oranges"]
        draft = ["completely", " different", " words"]
        assert count_accepted_spans(draft, target) == 0
        assert compute_acceptance_spans(draft, target) == 0.0

    def test_zero_length_and_unicode_tokens(self):
        from soup_cli.utils.draft import compute_acceptance_spans, count_accepted_spans

        target = ["", "你好", " ", "мир"]
        draft = ["你好", " ", "мир"]
        assert count_accepted_spans(draft, target) == 0
        assert compute_acceptance_spans(draft, target) == 0.0
        assert count_accepted_spans(draft, target[1:]) == 3

    def test_missing_first_piece_cannot_shift_the_proposal(self):
        from soup_cli.utils.draft import compute_acceptance_spans, count_accepted_spans

        target = ["c", "d", "e", "f"]
        # control: clean boundary
        draft_clean = ["c", "d", "e", "f"]
        assert count_accepted_spans(draft_clean, target) == 4
        assert compute_acceptance_spans(draft_clean, target) == 1.0

        # merged boundary: the first generated character merges with the prompt tail
        # and is excluded from the draft's proposal list.
        draft_merged = ["d", "e", "f"]
        assert count_accepted_spans(draft_merged, target) == 0
        assert compute_acceptance_spans(draft_merged, target) == 0.0

    def test_repeated_substrings_and_interrupted_spans(self):
        """Verify repeated words and interrupted spans do not produce false positives."""
        from soup_cli.utils.draft import compute_acceptance_spans, count_accepted_spans

        # Repeated words: "foo bar foo" vs "foo baz foo"
        target = ["foo", " bar", " foo"]
        draft = ["foo", " baz", " foo"]
        assert count_accepted_spans(draft, target) == 1
        assert compute_acceptance_spans(draft, target) == pytest.approx(1 / 3)

        # Interrupted span: draft inserts text in middle of target token
        target_interrupted = ["start", "unbroken", "end"]
        draft_interrupted = ["start", "un", "EXTRA", "broken", "end"]
        # The partial target token and the following suffix earn no credit.
        assert count_accepted_spans(draft_interrupted, target_interrupted) == 1


# ---------------------------------------------------------------------------
# PART 3: CRITICAL REGRESSION TEST: Catches raw-ID comparison bugs
# ---------------------------------------------------------------------------
class TestRawTokenIdComparisonRegression:
    """This test MUST fail if the cross-tokenizer implementation simply compared
    raw token IDs.

    Setup:
    - Target vocabulary: Llama-like (token IDs: 101, 102, 103 for "def", " foo", "():")
    - Draft vocabulary: Qwen/GPT-like (token IDs: 501, 502, 503, 504 for "de", "f", " foo", "():")
    - Text: "def foo():"

    Target token IDs != Draft token IDs.
    Target token count (3) != Draft token count (4).

    Raw token ID comparison (count_accepted) FAILS:
    - If called directly with draft vs target IDs, raises ValueError for mismatched lengths.
    - If length padded/sliced, matches 0 tokens because 101 != 501, etc.

    Decoded span comparison (count_accepted_spans) SUCCEEDS:
    - Returns 3 accepted out of 3 target tokens (100% acceptance).
    """

    def test_cross_tokenizer_id_mismatch_succeeds_where_raw_ids_fail(self):
        from soup_cli.utils.draft import (
            compute_acceptance_spans,
            count_accepted,
            count_accepted_spans,
        )

        target_ids = [101, 102, 103]
        draft_ids = [501, 502, 503, 504]

        # Raw token ID comparison fails due to length difference
        with pytest.raises(ValueError, match="same length"):
            count_accepted(draft_ids, target_ids)

        # Raw token ID comparison with equal lengths also fails to match anything
        draft_ids_same_len = [501, 502, 503]
        assert count_accepted(draft_ids_same_len, target_ids) == 0

        # Decoded pieces correspond to the same text
        target_pieces = ["def", " foo", "():"]
        draft_pieces = ["de", "f", " foo", "():"]

        accepted = count_accepted_spans(draft_pieces, target_pieces)
        rate = compute_acceptance_spans(draft_pieces, target_pieces)

        assert accepted == 3
        assert rate == 1.0

    def test_cross_tokenizer_measure_acceptance_e2e(self):
        """Test measure_acceptance end-to-end with mismatched tokenizers."""
        import torch

        from soup_cli.utils.draft import measure_acceptance

        # Target tokenizer: produces 2 tokens for "hello world" -> [10, 20]
        # Decodes 10 -> "hello", 20 -> " world"
        target_tok = _FakeTok(
            vocab_size=32000,
            encode_map={"prompt": [1, 2], "prompthello world": [1, 2, 10, 20]},
            decode_map={1: "pr", 2: "ompt", 10: "hello", 20: " world"},
        )

        # Draft tokenizer: produces 3 tokens for "hello world" -> [100, 200, 300]
        # Decodes 100 -> "hel", 200 -> "lo", 300 -> " world"
        draft_tok = _FakeTok(
            vocab_size=49152,
            encode_map={"prompt": [50], "prompthello world": [50, 100, 200, 300]},
            decode_map={50: "prompt", 100: "hel", 200: "lo", 300: " world"},
        )

        class _MockTarget:
            def parameters(self):
                yield torch.zeros(1)

            def generate(self, **kwargs):
                return torch.tensor([[1, 2, 10, 20]])

        class _MockDraft:
            def parameters(self):
                yield torch.zeros(1)

            def __call__(self, input_ids=None, **kwargs):
                seq = int(input_ids.shape[1])
                logits = torch.zeros(1, seq, 49152)
                preds = [100, 200, 300]
                for i, tok in enumerate(preds):
                    if i < seq:
                        logits[0, i, tok] = 10.0

                class _Out:
                    pass

                out = _Out()
                out.logits = logits
                return out

        accepted, total = measure_acceptance(
            _MockTarget(),
            _MockDraft(),
            target_tok,
            ["prompt"],
            max_new_tokens=4,
            draft_tokenizer=draft_tok,
        )

        # Both target tokens ("hello", " world") were accurately reconstructed by draft!
        assert total == 2
        assert accepted == 2


# ---------------------------------------------------------------------------
# PART 4: Distill configuration tests (same-tokenizer vs cross-tokenizer)
# ---------------------------------------------------------------------------
class TestDistillConfigCrossTokenizer:
    def test_same_tokenizer_distill_config_no_uld_strategy(self):
        from soup_cli.commands.draft import _build_distill_config_yaml
        from soup_cli.config.loader import load_config_from_string

        yaml_text = _build_distill_config_yaml(
            draft_base="org/tiny",
            target="org/target",
            data="d.jsonl",
            out_dir="draftout",
            steps=100,
            data_rows=200,
            uld_strategy=None,
        )
        assert "uld_strategy" not in yaml_text
        cfg = load_config_from_string(yaml_text)
        assert cfg.training.uld_strategy is None
        assert cfg.task == "distill"

    def test_cross_tokenizer_distill_config_has_wasserstein_aligned(self):
        from soup_cli.commands.draft import _build_distill_config_yaml
        from soup_cli.config.loader import load_config_from_string

        yaml_text = _build_distill_config_yaml(
            draft_base="org/tiny",
            target="org/target",
            data="d.jsonl",
            out_dir="draftout",
            steps=100,
            data_rows=200,
            uld_strategy="wasserstein_aligned",
        )
        assert "uld_strategy: wasserstein_aligned" in yaml_text
        cfg = load_config_from_string(yaml_text)
        assert cfg.training.uld_strategy == "wasserstein_aligned"
        assert cfg.task == "distill"

    def test_distill_cli_auto_selects_wasserstein_aligned_on_mismatched_vocab(
        self, tmp_path, monkeypatch
    ):
        import json

        from typer.testing import CliRunner

        from soup_cli.commands import draft as draft_cmd
        from soup_cli.commands.draft import app

        runner = CliRunner()
        d_file = tmp_path / "d.jsonl"
        d_file.write_text(
            "\n".join(json.dumps({"prompt": "hi", "response": "hello"}) for _ in range(200))
            + "\n"
        )

        # Monkeypatch vocab sizes to differ
        def _fake_vocab(model_id: str, trc: bool = False) -> int:
            return 32000 if "target" in model_id else 49152

        monkeypatch.setattr(draft_cmd, "_vocab_size_of", _fake_vocab)
        monkeypatch.chdir(tmp_path)

        result = runner.invoke(
            app,
            [
                "distill",
                "--target", "org/target",
                "--draft-base", "org/tiny",
                "--data", str(d_file),
                "-o", "draftout",
                "--plan-only",
            ],
        )

        assert result.exit_code == 0
        assert "uld_strategy: wasserstein_aligned" in result.output
        assert "cross-tokenizer" in result.output.lower()

    def test_distill_cli_same_vocab_differing_ids_selects_wasserstein_aligned(
        self, tmp_path, monkeypatch
    ):
        """When vocab size is equal but tokenizers differ, distill routes to ULD."""
        import json

        from typer.testing import CliRunner

        from soup_cli.commands import draft as draft_cmd
        from soup_cli.commands.draft import app

        runner = CliRunner()
        d_file = tmp_path / "d.jsonl"
        d_file.write_text(
            "\n".join(json.dumps({"prompt": "hi", "response": "hello"}) for _ in range(200))
            + "\n"
        )

        # Equal vocab size
        monkeypatch.setattr(draft_cmd, "_vocab_size_of", lambda m, trc=False: 32000)

        # But differing tokenizers on probe corpus
        tok_a = _FakeTok(32000, {"The quick brown fox jumps over 13 lazy dogs.": [1, 2, 3]})
        tok_b = _FakeTok(32000, {"The quick brown fox jumps over 13 lazy dogs.": [9, 8, 7]})

        def _fake_tok_from_pretrained(m, **kwargs):
            return tok_a if "target" in m else tok_b

        monkeypatch.setattr(
            "transformers.AutoTokenizer.from_pretrained", _fake_tok_from_pretrained
        )
        monkeypatch.chdir(tmp_path)

        result = runner.invoke(
            app,
            [
                "distill",
                "--target", "org/target",
                "--draft-base", "org/tiny",
                "--data", str(d_file),
                "-o", "draftout",
                "--plan-only",
            ],
        )

        assert result.exit_code == 0
        assert "uld_strategy: wasserstein_aligned" in result.output

    def test_distill_cli_tokenizer_load_failure_raises_error(
        self, tmp_path, monkeypatch
    ):
        """When tokenizers cannot be loaded to verify compatibility, distill fails."""
        import json

        from typer.testing import CliRunner

        from soup_cli.commands import draft as draft_cmd
        from soup_cli.commands.draft import app

        runner = CliRunner()
        d_file = tmp_path / "d.jsonl"
        d_file.write_text(
            "\n".join(json.dumps({"prompt": "hi", "response": "hello"}) for _ in range(200))
            + "\n"
        )

        monkeypatch.setattr(draft_cmd, "_vocab_size_of", lambda m, trc=False: 32000)

        def _boom(*args, **kwargs):
            raise OSError("tokenizer files corrupted")

        monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", _boom)
        monkeypatch.chdir(tmp_path)

        result = runner.invoke(
            app,
            [
                "distill",
                "--target", "org/target",
                "--draft-base", "org/tiny",
                "--data", str(d_file),
                "-o", "draftout",
                "--plan-only",
            ],
        )

        assert result.exit_code == 1
        assert "could not verify tokenizer compatibility" in result.output.lower()


# ---------------------------------------------------------------------------
# PART 5: Universal Assisted Decoding (UAD) plumbing and error paths
# ---------------------------------------------------------------------------
class TestUniversalAssistedDecodingPlumbing:
    def test_supports_uad_returns_bool(self):
        from soup_cli.utils.draft import supports_universal_assisted_decoding

        supported = supports_universal_assisted_decoding()
        assert isinstance(supported, bool)

    def test_measure_throughput_passes_uad_tokenizers_when_mismatched(self):
        import torch

        from soup_cli.utils.draft import measure_throughput

        mock_target = MagicMock()
        mock_target.parameters.side_effect = lambda: iter([torch.zeros(1)])
        mock_target.generate.return_value = torch.tensor([[1, 2, 3, 4]])

        target_tok = _FakeTok(32000)
        draft_tok = _FakeTok(49152)
        mock_draft = MagicMock()

        with mock_patch(
            "soup_cli.utils.draft.supports_universal_assisted_decoding", return_value=True
        ):
            tok_s = measure_throughput(
                mock_target,
                target_tok,
                ["prompt"],
                assistant_model=mock_draft,
                assistant_tokenizer=draft_tok,
                max_new_tokens=4,
            )
            assert tok_s >= 0.0
            call_kwargs = mock_target.generate.call_args[1]
            assert call_kwargs["assistant_model"] == mock_draft
            assert call_kwargs["tokenizer"] == target_tok
            assert call_kwargs["assistant_tokenizer"] == draft_tok

    def test_measure_throughput_same_tokenizer_passes_no_assistant_tokenizer(self, monkeypatch):
        import torch

        from soup_cli.utils.draft import measure_throughput

        mock_target = MagicMock()
        mock_target.parameters.side_effect = lambda: iter([torch.zeros(1)])
        mock_target.generate.return_value = torch.tensor([[1, 2, 3, 4]])

        target_tok = _FakeTok(32000)
        draft_tok = _FakeTok(32000)
        target_map = MagicMock(wraps=target_tok.get_vocab)
        monkeypatch.setattr(target_tok, "get_vocab", target_map)
        mock_draft = MagicMock()

        tok_s = measure_throughput(
            mock_target,
            target_tok,
            ["first", "second"],
            assistant_model=mock_draft,
            assistant_tokenizer=draft_tok,
            max_new_tokens=4,
        )
        target_map.assert_called_once_with()
        assert mock_target.generate.call_count == 3  # Warm-up plus both prompts.
        assert tok_s >= 0.0
        call_kwargs = mock_target.generate.call_args[1]
        assert call_kwargs["assistant_model"] == mock_draft
        assert "assistant_tokenizer" not in call_kwargs

    def test_measure_throughput_unsupported_transformers_raises_friendly_error(self):
        import torch

        from soup_cli.utils.draft import measure_throughput

        mock_target = MagicMock()
        mock_target.parameters.side_effect = lambda: iter([torch.zeros(1)])

        target_tok = _FakeTok(32000)
        draft_tok = _FakeTok(49152)
        mock_draft = MagicMock()

        with mock_patch(
            "soup_cli.utils.draft.supports_universal_assisted_decoding", return_value=False
        ):
            with pytest.raises(RuntimeError, match="Universal Assisted Decoding"):
                measure_throughput(
                    mock_target,
                    target_tok,
                    ["prompt"],
                    assistant_model=mock_draft,
                    assistant_tokenizer=draft_tok,
                    max_new_tokens=4,
                )


# ---------------------------------------------------------------------------
# PART 6: Serve integration tests
# ---------------------------------------------------------------------------
def _local_tokenizer(*extra_words):
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    words = {word: i for i, word in enumerate(("[UNK]", "hi", *extra_words))}
    backend = Tokenizer(models.WordLevel(words, unk_token="[UNK]"))
    return PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")


@pytest.fixture
def draft_server(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    uvicorn = pytest.importorskip("uvicorn")
    from rich.console import Console
    from typer.testing import CliRunner

    from soup_cli.cli import app
    from soup_cli.commands import serve

    monkeypatch.chdir(tmp_path)
    (tmp_path / "target").mkdir()
    monkeypatch.setattr(serve, "console", Console(width=200, color_system=None))
    target = MagicMock(), _local_tokenizer()
    monkeypatch.setattr(serve, "_load_model", MagicMock(return_value=target))
    monkeypatch.setattr(serve, "_load_draft_model", MagicMock())
    create_app = MagicMock()
    run = MagicMock()
    monkeypatch.setattr(serve, "_create_app", create_app)
    monkeypatch.setattr(uvicorn, "run", run)

    def invoke(*args):
        return CliRunner().invoke(app, ["serve", "--model", "target", "--device", "cpu", *args])

    return invoke, create_app, run


@pytest.mark.parametrize("automatic", [False, True])
@pytest.mark.parametrize("files", ["corrupt", "missing", "model_config_only", "missing_vocab"])
def test_unreadable_draft_stops_before_app_creation(draft_server, tmp_path, automatic, files):
    invoke, create_app, run = draft_server
    folder = tmp_path / "broken-draft"
    folder.mkdir()
    if files == "corrupt":
        _local_tokenizer().save_pretrained(folder)
        (folder / "tokenizer.json").write_text("{", encoding="utf-8")
    elif files in ("model_config_only", "missing_vocab"):
        (folder / "config.json").write_text('{"model_type":"gpt2"}', encoding="utf-8")
        if files == "missing_vocab":
            (folder / "tokenizer_config.json").write_text(
                '{"tokenizer_class":"GPT2Tokenizer"}', encoding="utf-8"
            )

    args = ["--auto-spec"] if automatic else ["--speculative-decoding", folder.name]
    with mock_patch("soup_cli.utils.spec_pairing.pick_draft_model", return_value=folder.name):
        result = invoke(*args)
    assert result.exit_code == 1, (result.output, result.exception)
    message = " ".join(strip_ansi(result.output).split())
    assert "Could not load the tokenizer for draft 'broken-draft'" in message
    assert "--speculative-decoding" in message
    assert "tokenizer files" in message
    create_app.assert_not_called()
    run.assert_not_called()


@pytest.mark.parametrize("family", ["qwen2", "gpt2"])
@pytest.mark.parametrize("vocab", [{}, {"a": 0}], ids=["empty", "one-id"])
def test_draft_vocab_file_startup_boundary(draft_server, tmp_path, family, vocab):
    invoke, create_app, run = draft_server
    folder = tmp_path / "draft"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps({"model_type": family}), encoding="utf-8")
    (folder / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    (folder / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")

    result = invoke("--speculative-decoding", folder.name)
    if not vocab:
        assert result.exit_code == 1, (result.output, result.exception)
        message = " ".join(strip_ansi(result.output).split())
        assert "Could not load the tokenizer for draft 'draft'" in message
        assert "no base vocabulary" in message
        create_app.assert_not_called()
        run.assert_not_called()
    else:
        assert result.exit_code == 0, (result.output, result.exception)
        tokenizer = create_app.call_args.kwargs["draft_tokenizer"]
        assert tokenizer.encode("a", add_special_tokens=False) == [0]
        run.assert_called_once()


@pytest.mark.parametrize("cross", [False, True])
def test_readable_draft_reaches_server(draft_server, tmp_path, cross):
    invoke, create_app, run = draft_server
    draft = _local_tokenizer("extra") if cross else _local_tokenizer()
    draft.save_pretrained(tmp_path / "draft")
    with mock_patch(
        "soup_cli.utils.draft.supports_universal_assisted_decoding", return_value=True
    ) as supports_uad:
        result = invoke("--speculative-decoding", "draft")
    assert result.exit_code == 0, (result.output, result.exception)
    assert supports_uad.call_count == int(cross)
    kwargs = create_app.call_args.kwargs
    assert kwargs["draft_model"] is not None
    assert kwargs["draft_tokenizer"] is not kwargs["tokenizer"]
    assert kwargs["draft_tokenizer"].get_vocab() == draft.get_vocab()
    assert run.call_args.args[0] is create_app.return_value


@pytest.mark.parametrize("args", [[], ["--auto-spec"]])
def test_no_selected_draft_starts_normally(draft_server, args):
    invoke, create_app, run = draft_server
    with (
        mock_patch("soup_cli.utils.spec_pairing.pick_draft_model", return_value=None),
        mock_patch("soup_cli.commands.serve._load_draft_tokenizer") as load,
    ):
        result = invoke(*args)
    assert result.exit_code == 0, (result.output, result.exception)
    load.assert_not_called()
    assert create_app.call_args.kwargs["draft_model"] is None
    assert create_app.call_args.kwargs["draft_tokenizer"] is None
    assert run.call_args.args[0] is create_app.return_value


class TestServeIntegrationCrossTokenizer:
    @pytest.mark.parametrize("cross_tokenizer", [False, True])
    def test_serve_classifies_pair_once_across_chat_requests(self, monkeypatch, cross_tokenizer):
        import json

        import torch

        from soup_cli.commands.serve import _create_app

        testclient = pytest.importorskip("fastapi.testclient")
        target = _FakeTok(8)
        draft = _FakeTok(8, decode_map={6: "<tok_7>", 7: "<tok_6>"} if cross_tokenizer else {})
        for tok in (target, draft):
            monkeypatch.setattr(tok, "get_vocab", MagicMock(wraps=tok.get_vocab))
        monkeypatch.setattr(
            "soup_cli.utils.draft.supports_universal_assisted_decoding", lambda: True
        )
        model = MagicMock(device="cpu", generation_config=None)
        model.generate.return_value = torch.tensor([[1, 2, 3, 4]])
        assistant = object()
        app = _create_app(
            model, target, "cpu", "tiny", 1, draft_model=assistant, draft_tokenizer=draft
        )
        startup_reads = (target.get_vocab.call_count, draft.get_vocab.call_count)
        target.get_vocab.reset_mock()
        draft.get_vocab.reset_mock()
        with testclient.TestClient(app, base_url="http://localhost") as client:
            for streaming in (False, True, False):
                reply = client.post("/v1/chat/completions", json={
                    "model": "tiny",
                    "messages": [{"role": "user", "content": "hello"}],
                    "max_tokens": 1,
                    "temperature": 0,
                    "stream": streaming,
                })
                assert reply.status_code == 200, reply.text
                if streaming:
                    frames = [s[6:] for s in reply.text.splitlines() if s.startswith("data: ")]
                    assert frames[-1] == "[DONE]"
                    content = "".join(
                        json.loads(s)["choices"][0]["delta"].get("content", "")
                        for s in frames[:-1]
                    )
                else:
                    content = reply.json()["choices"][0]["message"]["content"]
                assert content == "<tok_4>"
                kwargs = model.generate.call_args.kwargs
                assert kwargs["assistant_model"] is assistant
                if cross_tokenizer:
                    assert kwargs["tokenizer"] is target
                    assert kwargs["assistant_tokenizer"] is draft
                else:
                    assert "tokenizer" not in kwargs
                    assert "assistant_tokenizer" not in kwargs
        assert model.generate.call_count == 3
        assert (target.get_vocab.call_count, draft.get_vocab.call_count) == (0, 0)
        assert startup_reads == (1, 1)

    def test_create_app_refuses_unsupported_cross_tokenizer_at_startup(self, monkeypatch):
        pytest.importorskip("fastapi")
        from soup_cli.commands.serve import _create_app

        monkeypatch.setattr(
            "soup_cli.utils.draft.supports_universal_assisted_decoding", lambda: False
        )
        with pytest.raises(RuntimeError, match="Universal Assisted Decoding"):
            _create_app(
                MagicMock(), _FakeTok(8), "cpu", "tiny", 1,
                draft_model=object(), draft_tokenizer=_FakeTok(9),
            )

    def test_serve_cli_reclassifies_the_pair_once_on_each_startup(self, tmp_path, monkeypatch):
        import torch
        from typer.testing import CliRunner

        from soup_cli.cli import app
        from soup_cli.commands import serve

        testclient = pytest.importorskip("fastapi.testclient")
        uvicorn = pytest.importorskip("uvicorn")
        run = MagicMock()
        monkeypatch.setattr(uvicorn, "run", run)
        target, draft = _FakeTok(8), _FakeTok(8)
        for tok in (target, draft):
            monkeypatch.setattr(tok, "get_vocab", MagicMock(wraps=tok.get_vocab))
        model = MagicMock(device="cpu", generation_config=None)
        model.generate.return_value = torch.tensor([[1, 2, 3, 4]])
        assistant = object()
        monkeypatch.setattr(serve, "_load_model", lambda **kwargs: (model, target))
        monkeypatch.setattr(serve, "_load_draft_model", lambda *args: assistant)
        monkeypatch.setattr(serve, "_load_draft_tokenizer", lambda *args, **kwargs: draft)
        monkeypatch.setattr(
            "soup_cli.utils.draft.supports_universal_assisted_decoding", lambda: True
        )
        args = [
            "serve", "--model", str(tmp_path), "--device", "cpu", "--speculative-decoding",
            "tiny-draft",
        ]
        for cross_tokenizer in (False, True):
            if cross_tokenizer:
                draft._decode_map.update({6: "<tok_7>", 7: "<tok_6>"})
            target.get_vocab.reset_mock()
            draft.get_vocab.reset_mock()
            result = CliRunner().invoke(app, args)
            assert result.exit_code == 0, (result.output, result.exception)
            announced_uad = "Cross-tokenizer speculative decoding enabled" in result.output
            assert announced_uad is cross_tokenizer
            served_app = run.call_args.args[0]
            with testclient.TestClient(served_app, base_url="http://localhost") as client:
                reply = client.post("/v1/chat/completions", json={
                    "model": tmp_path.name,
                    "messages": [{"role": "user", "content": "hello"}],
                    "max_tokens": 1,
                    "temperature": 0,
                })
            assert reply.status_code == 200, reply.text
            assert reply.json()["choices"][0]["message"]["content"] == "<tok_4>"
            kwargs = model.generate.call_args.kwargs
            assert kwargs["assistant_model"] is assistant
            if cross_tokenizer:
                assert kwargs["tokenizer"] is target
                assert kwargs["assistant_tokenizer"] is draft
            else:
                assert "tokenizer" not in kwargs
                assert "assistant_tokenizer" not in kwargs
            target.get_vocab.assert_called_once_with()
            draft.get_vocab.assert_called_once_with()
        assert run.call_count == 2

    def test_load_draft_tokenizer_success(self):
        from soup_cli.commands.serve import _load_draft_tokenizer

        tok = _local_tokenizer()
        for trust in (False, True):
            with (
                mock_patch("transformers.AutoTokenizer.from_pretrained", return_value=tok) as load,
                mock_patch("transformers.utils.hub.cached_file", return_value="tokenizer.json"),
            ):
                assert _load_draft_tokenizer("org/draft", trust_remote_code=trust) is tok
                load.assert_called_once_with("org/draft", trust_remote_code=trust)

    def test_tokenizer_with_algorithmic_vocabulary(self, tmp_path):
        from transformers import CanineTokenizer

        from soup_cli.commands.serve import _load_draft_tokenizer

        CanineTokenizer().save_pretrained(tmp_path)
        assert not (tmp_path / "tokenizer.json").exists()
        loaded = _load_draft_tokenizer(str(tmp_path))
        assert loaded.encode("ab", add_special_tokens=False) == [97, 98]

    def test_converted_tekken_draft_without_hf_metadata(self, tmp_path):
        from transformers import AutoTokenizer

        from soup_cli.commands.serve import _load_draft_tokenizer

        (tmp_path / "config.json").write_text('{"model_type":"mistral"}', encoding="utf-8")
        tekken = {
            "config": {"pattern": ".+"},
            "special_tokens": [
                {"rank": i, "token_str": token}
                for i, token in enumerate(["<unk>", "<s>", "</s>", "[PAD]"])
            ],
            "vocab": [{"rank": 0, "token_bytes": "YQ=="}, {"rank": 1, "token_bytes": "Yg=="}],
        }
        (tmp_path / "tekken.json").write_text(json.dumps(tekken), encoding="utf-8")
        # Exercise the converted backend even when mistral-common is installed.
        converted = AutoTokenizer.from_pretrained(tmp_path, mistral_format=False)
        with mock_patch("transformers.AutoTokenizer.from_pretrained", return_value=converted):
            loaded = _load_draft_tokenizer(str(tmp_path))
        assert loaded.encode("ab", add_special_tokens=False) == [4, 5]

    @pytest.mark.parametrize("name", ["tekken.json", "tokenizer.model.v3"])
    def test_native_tokenizer_file_must_belong_to_the_draft(self, tmp_path, name):
        from types import SimpleNamespace

        import typer

        from soup_cli.commands.serve import _load_draft_tokenizer

        # MistralCommonBackend keeps the selected path on the instance. Its base
        # constructor replaces init_kwargs. Mirror that state without mistral-common.
        draft = tmp_path / "draft"
        draft.mkdir()
        selected = draft / name
        selected.touch()
        unrelated = tmp_path / name
        unrelated.touch()
        tok = SimpleNamespace(vocab_files_names={}, init_kwargs={}, _tokenizer_path=selected)
        with mock_patch("transformers.AutoTokenizer.from_pretrained", return_value=tok):
            assert _load_draft_tokenizer(str(draft)) is tok
            tok._tokenizer_path = unrelated
            with pytest.raises(typer.Exit):
                _load_draft_tokenizer(str(draft))

    @pytest.mark.parametrize("special", [None, "<replacement>"])
    def test_special_token_settings_cannot_replace_absent_qwen_vocab(self, tmp_path, special):
        import typer

        from soup_cli.commands.serve import _load_draft_tokenizer

        (tmp_path / "config.json").write_text('{"model_type":"qwen2"}', encoding="utf-8")
        config = dict.fromkeys(["unk_token", "eos_token", "pad_token"], special)
        path = tmp_path / "tokenizer_config.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        with pytest.raises(typer.Exit) as raised:
            _load_draft_tokenizer(str(tmp_path))
        assert "vocabulary" in str(raised.value.__cause__)

    def test_merges_file_alone_cannot_supply_qwen_vocab(self, tmp_path):
        import typer

        from soup_cli.commands.serve import _load_draft_tokenizer

        (tmp_path / "config.json").write_text('{"model_type":"qwen2"}', encoding="utf-8")
        (tmp_path / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")
        (tmp_path / "tokenizer_config.json").write_text('{"merges":[]}', encoding="utf-8")
        with pytest.raises(typer.Exit) as raised:
            _load_draft_tokenizer(str(tmp_path))
        assert "no base vocabulary" in str(raised.value.__cause__)

    @pytest.mark.parametrize("vocab", [{"a": 0, "b": 1}, {}], ids=["readable", "empty"])
    def test_tokenizer_config_with_path_to_base_vocab(self, tmp_path, vocab):
        import typer

        from soup_cli.commands.serve import _load_draft_tokenizer

        (tmp_path / "config.json").write_text('{"model_type":"qwen2"}', encoding="utf-8")
        vocab_path, merges_path = tmp_path / "custom-vocab.json", tmp_path / "custom-merges.txt"
        vocab_path.write_text(json.dumps(vocab), encoding="utf-8")
        merges_path.write_text("#version: 0.2\n", encoding="utf-8")
        config = {"vocab": str(vocab_path), "merges": str(merges_path)}
        (tmp_path / "tokenizer_config.json").write_text(json.dumps(config), encoding="utf-8")
        if vocab:
            tok = _load_draft_tokenizer(str(tmp_path))
            assert tok.encode("ab", add_special_tokens=False) == [0, 1]
        else:
            with pytest.raises(typer.Exit) as raised:
                _load_draft_tokenizer(str(tmp_path))
            assert "no base vocabulary" in str(raised.value.__cause__)

    def test_tokenizer_config_with_explicit_base_vocab(self, tmp_path):
        from soup_cli.commands.serve import _load_draft_tokenizer

        (tmp_path / "config.json").write_text('{"model_type":"qwen2"}', encoding="utf-8")
        inline = {"vocab": {"a": 0, "b": 1}, "merges": []}
        (tmp_path / "tokenizer_config.json").write_text(json.dumps(inline), encoding="utf-8")
        tok = _load_draft_tokenizer(str(tmp_path))
        assert tok.encode("ab", add_special_tokens=False) == [0, 1]

    @pytest.mark.parametrize("family", ["gpt2", "qwen2"])
    def test_added_tokens_cannot_replace_missing_base_vocab(self, tmp_path, family):
        import typer

        from soup_cli.commands.serve import _load_draft_tokenizer

        (tmp_path / "config.json").write_text(json.dumps({"model_type": family}), encoding="utf-8")
        config = {"added_tokens_decoder": {"1": {"content": "hello", "special": False}}}
        (tmp_path / "tokenizer_config.json").write_text(json.dumps(config), encoding="utf-8")
        with pytest.raises(typer.Exit) as raised:
            _load_draft_tokenizer(str(tmp_path))
        assert "no base vocabulary" in str(raised.value.__cause__)

    def test_versioned_tokenizer_file_is_valid_even_with_one_id(self, tmp_path):
        from tokenizers import Tokenizer, models
        from transformers import PreTrainedTokenizerFast

        from soup_cli.commands.serve import _load_draft_tokenizer

        tok = PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]")),
            unk_token="[UNK]",
        )
        tok.save_pretrained(tmp_path)
        versioned = "tokenizer.1.0.0.json"
        (tmp_path / "tokenizer.json").rename(tmp_path / versioned)
        cfg = tmp_path / "tokenizer_config.json"
        metadata = json.loads(cfg.read_text(encoding="utf-8"))
        metadata["fast_tokenizer_files"] = [versioned]
        cfg.write_text(json.dumps(metadata), encoding="utf-8")
        loaded = _load_draft_tokenizer(str(tmp_path))
        assert loaded.get_vocab() == {"[UNK]": 0}
        assert loaded.encode("ab", add_special_tokens=False) == [0]

    @pytest.mark.parametrize("with_vocab", [False, True])
    def test_legacy_draft_in_hub_cache(self, tmp_path, monkeypatch, with_vocab):
        import typer
        from huggingface_hub import constants

        from soup_cli.commands.serve import _load_draft_tokenizer

        monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
        monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
        repo = tmp_path / "models--fixture--draft"
        commit = "a" * 40
        (repo / "refs").mkdir(parents=True)
        (repo / "refs" / "main").write_text(commit, encoding="utf-8")
        snapshot = repo / "snapshots" / commit
        snapshot.mkdir(parents=True)
        (snapshot / "config.json").write_text('{"model_type":"gpt2"}', encoding="utf-8")
        if with_vocab:
            (snapshot / "vocab.json").write_text('{"a":0,"b":1}', encoding="utf-8")
            (snapshot / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")
            tok = _load_draft_tokenizer("fixture/draft")
            assert tok.encode("ab", add_special_tokens=False) == [0, 1]
        else:
            with pytest.raises(typer.Exit) as raised:
                _load_draft_tokenizer("fixture/draft")
            assert "no tokenizer files" in str(raised.value.__cause__)

    @pytest.mark.parametrize("scheme", ["http", "https"])
    def test_load_draft_tokenizer_blocks_urls(self, scheme):
        from soup_cli.commands.serve import _load_draft_tokenizer

        with mock_patch("transformers.AutoTokenizer.from_pretrained") as load:
            assert _load_draft_tokenizer(f"{scheme}://example.org/model") is None
            load.assert_not_called()

    def test_missing_loader_result_cannot_select_shared_ids(self):
        import typer

        from soup_cli.commands.serve import _load_draft_tokenizer

        with mock_patch("transformers.AutoTokenizer.from_pretrained", return_value=None):
            with pytest.raises(typer.Exit) as raised:
                _load_draft_tokenizer("org/draft")
        assert "returned no tokenizer" in str(raised.value.__cause__)

    def test_load_draft_tokenizer_preserves_error(self, capsys):
        import typer

        from soup_cli.commands.serve import _load_draft_tokenizer

        error = OSError("[bold]bad file[/bold]\x1b]0;title\x07")
        with mock_patch("transformers.AutoTokenizer.from_pretrained", side_effect=error):
            with pytest.raises(typer.Exit) as raised:
                _load_draft_tokenizer("org/draft")
        assert raised.value.__cause__ is error
        output = capsys.readouterr().out
        assert "[bold]bad file[/bold]" in " ".join(strip_ansi(output).split())
        assert "\x1b]" not in output
        assert "\x07" not in output

    def test_generate_response_threads_uad_tokenizers(self):
        import torch

        from soup_cli.commands.serve import _generate_response

        mock_model = MagicMock()
        mock_model.device = "cpu"
        mock_model.generate.return_value = torch.tensor([[1, 2, 3, 4]])

        target_tok = _FakeTok(32000)
        draft_tok = _FakeTok(49152)
        mock_draft = MagicMock()

        with mock_patch(
            "soup_cli.utils.draft.supports_universal_assisted_decoding", return_value=True
        ):
            _generate_response(
                mock_model,
                target_tok,
                [{"role": "user", "content": "hello"}],
                max_tokens=10,
                assistant_model=mock_draft,
                assistant_tokenizer=draft_tok,
                num_assistant_tokens=3,
            )

            gen_call = mock_model.generate.call_args[1]
            assert gen_call["assistant_model"] == mock_draft
            assert gen_call["tokenizer"] == target_tok
            assert gen_call["assistant_tokenizer"] == draft_tok

    def test_generate_response_same_tokenizer_does_not_pass_assistant_tokenizer(self):
        import torch

        from soup_cli.commands.serve import _generate_response

        mock_model = MagicMock()
        mock_model.device = "cpu"
        mock_model.generate.return_value = torch.tensor([[1, 2, 3, 4]])

        tok = _FakeTok(32000)
        mock_draft = MagicMock()

        _generate_response(
            mock_model,
            tok,
            [{"role": "user", "content": "hello"}],
            max_tokens=10,
            assistant_model=mock_draft,
            assistant_tokenizer=tok,
            num_assistant_tokens=3,
        )

        gen_call = mock_model.generate.call_args[1]
        assert gen_call["assistant_model"] == mock_draft
        assert "assistant_tokenizer" not in gen_call
        assert "tokenizer" not in gen_call

    def test_generate_response_unsupported_uad_raises_error(self):
        from soup_cli.commands.serve import _generate_response

        mock_model = MagicMock()
        mock_model.device = "cpu"

        target_tok = _FakeTok(32000)
        draft_tok = _FakeTok(49152)
        mock_draft = MagicMock()

        with mock_patch(
            "soup_cli.utils.draft.supports_universal_assisted_decoding", return_value=False
        ):
            with pytest.raises(RuntimeError, match="Universal Assisted Decoding"):
                _generate_response(
                    mock_model,
                    target_tok,
                    [{"role": "user", "content": "hello"}],
                    max_tokens=10,
                    assistant_model=mock_draft,
                    assistant_tokenizer=draft_tok,
                )
