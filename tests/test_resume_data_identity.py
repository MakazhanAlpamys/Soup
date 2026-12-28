"""Unit tests for checkpoint-bound effective-data identity (#3705, first slice).

No torch here: the identity module is stdlib-only and the tests use fake
tokenized rows and a duck-typed tokenizer, so they run on the CPU-only VM.
"""

from __future__ import annotations

import json
import random

import pytest

from soup_cli.utils import resume_identity as identity


class _FakeTokenizer:
    def __init__(self, vocab, template=""):
        self._vocab = dict(vocab)
        self.chat_template = template
        self.pad_token = "<pad>"
        self.bos_token = "<s>"
        self.eos_token = "</s>"

    def get_vocab(self):
        return dict(self._vocab)


def _rows(*sequences):
    return [{"input_ids": list(ids), "labels": list(ids)} for ids in sequences]


def _manifest(**overrides):
    tokenizer = _FakeTokenizer({"<pad>": 0, "<s>": 1, "</s>": 2, "a": 3, "b": 4})
    kwargs = {
        "train_dataset": _rows([1, 3, 2], [1, 4, 2]),
        "eval_dataset": None,
        "tokenizer": tokenizer,
        "preparation": {"format": "alpaca", "max_length": 64},
    }
    kwargs.update(overrides)
    return identity.compute_effective_data_identity(**kwargs)


def test_same_rows_same_identity():
    assert _manifest()["identity"] == _manifest()["identity"]


def test_changed_content_changes_identity():
    changed = _manifest(train_dataset=_rows([1, 3, 2], [1, 3, 3, 2]))
    assert changed["identity"] != _manifest()["identity"]
    assert identity.differing_components(_manifest(), changed) == ["train_rows"]


def test_reordered_rows_change_identity():
    reordered = _manifest(train_dataset=_rows([1, 4, 2], [1, 3, 2]))
    assert reordered["identity"] != _manifest()["identity"]
    assert identity.differing_components(_manifest(), reordered) == ["train_rows"]


def test_labels_matter_not_just_input_ids():
    relabeled_rows = [
        {"input_ids": [1, 3, 2], "labels": [-100, -100, 2]},
        {"input_ids": [1, 4, 2], "labels": [-100, -100, 2]},
    ]
    relabeled = _manifest(train_dataset=relabeled_rows)
    assert relabeled["identity"] != _manifest()["identity"]
    assert identity.differing_components(_manifest(), relabeled) == ["train_rows"]


def test_manifest_binds_no_file_path():
    # The file path is deliberately not an input, so identical content at
    # another path is the same data. The real control for that is the
    # moved-path arm of the CLI probe; here, assert no path leaked into the
    # manifest at all.
    import json as _json

    dumped = _json.dumps(_manifest())
    assert "train.jsonl" not in dumped
    prep = _manifest()["preparation"]
    assert "train" not in prep
    assert not any(isinstance(value, str) and "/" in value for value in prep.values())


def test_eval_rows_are_a_separate_component():
    with_eval = _manifest(eval_dataset=_rows([1, 3, 2]))
    assert with_eval["identity"] != _manifest()["identity"]
    assert identity.differing_components(_manifest(), with_eval) == ["eval_rows"]
    assert with_eval["rows"] == {"train": 2, "eval": 1}


def test_tokenizer_template_change_is_named():
    other = _FakeTokenizer(
        {"<pad>": 0, "<s>": 1, "</s>": 2, "a": 3, "b": 4},
        template="{% for m in messages %}x{% endfor %}",
    )
    changed = _manifest(tokenizer=other)
    assert changed["identity"] != _manifest()["identity"]
    assert identity.differing_components(_manifest(), changed) == ["tokenizer"]
    message = identity.describe_mismatch(_manifest(), changed, checkpoint="ckpt")
    assert "tokenizer" in message
    assert "chat_template_sha256" in message


def test_tokenizer_vocab_change_is_named():
    other = _FakeTokenizer({"<pad>": 0, "<s>": 1, "</s>": 2, "a": 3, "b": 4, "c": 5})
    changed = _manifest(tokenizer=other)
    assert identity.differing_components(_manifest(), changed) == ["tokenizer"]
    assert "vocab_size" in identity.describe_mismatch(_manifest(), changed, checkpoint="ckpt")


def test_preparation_change_is_named():
    changed = _manifest(preparation={"format": "alpaca", "max_length": 32})
    assert identity.differing_components(_manifest(), changed) == ["preparation"]
    message = identity.describe_mismatch(_manifest(), changed, checkpoint="ckpt")
    assert "preparation.max_length: 64 -> 32" in message


def test_packing_change_is_named():
    # Packing changes the effective examples per step, so it is bound by
    # the preparation component even when the rows are identical.
    changed = _manifest(
        preparation={"format": "alpaca", "max_length": 64, "packing": True}
    )
    assert identity.differing_components(_manifest(), changed) == ["preparation"]
    message = identity.describe_mismatch(_manifest(), changed, checkpoint="ckpt")
    assert "preparation.packing: None -> True" in message


def test_row_counts_are_recorded():
    assert _manifest()["rows"] == {"train": 2, "eval": 0}


def test_hashing_is_incremental_not_materializing():
    def gen():
        yield {"input_ids": [1, 3, 2], "labels": [1, 3, 2]}
        yield {"input_ids": [1, 4, 2], "labels": [1, 4, 2]}

    digest, count = identity.hash_prepared_rows(gen())
    assert count == 2
    assert digest == _manifest()["components"]["train_rows"]


def test_computing_the_identity_advances_no_rng():
    random.seed(1234)
    before = random.getstate()
    _manifest()
    assert random.getstate() == before


def test_write_read_round_trip(tmp_path):
    manifest = _manifest()
    path = identity.write_effective_data_identity(tmp_path, manifest)
    assert path.name == identity.RESUME_IDENTITY_FILENAME
    read = identity.read_effective_data_identity(tmp_path)
    assert read.status == identity.READ_OK
    assert read.manifest == manifest


def test_missing_identity_is_unverified_not_an_error(tmp_path):
    read = identity.read_effective_data_identity(tmp_path)
    assert read.status == identity.READ_MISSING
    assert read.manifest is None


def test_corrupt_manifest_is_invalid_not_missing(tmp_path):
    (tmp_path / identity.RESUME_IDENTITY_FILENAME).write_text("{nope", encoding="utf-8")
    read = identity.read_effective_data_identity(tmp_path)
    assert read.status == identity.READ_INVALID


def test_wrong_shape_manifest_is_invalid(tmp_path):
    (tmp_path / identity.RESUME_IDENTITY_FILENAME).write_text(
        json.dumps({"version": 1, "identity": "x" * 64}), encoding="utf-8"
    )
    read = identity.read_effective_data_identity(tmp_path)
    assert read.status == identity.READ_INVALID


def test_future_version_is_unknown_not_a_match(tmp_path):
    manifest = _manifest()
    manifest["version"] = 99
    identity.write_effective_data_identity(tmp_path, manifest)
    read = identity.read_effective_data_identity(tmp_path)
    assert read.status == identity.READ_UNKNOWN_VERSION
    assert read.manifest is None


def test_non_object_manifest_is_invalid(tmp_path):
    (tmp_path / identity.RESUME_IDENTITY_FILENAME).write_text("[1, 2]", encoding="utf-8")
    read = identity.read_effective_data_identity(tmp_path)
    assert read.status == identity.READ_INVALID


def test_non_dict_preparation_is_invalid(tmp_path):
    # The refusal message diffs the preparation summary with .get: a
    # non-dict here used to crash the refusal with AttributeError.
    manifest = _manifest()
    manifest["preparation"] = "not-a-mapping"
    identity.write_effective_data_identity(tmp_path, manifest)
    read = identity.read_effective_data_identity(tmp_path)
    assert read.status == identity.READ_INVALID


def test_non_dict_tokenizer_summary_is_invalid(tmp_path):
    manifest = _manifest()
    manifest["tokenizer"] = ["not-a-mapping"]
    identity.write_effective_data_identity(tmp_path, manifest)
    read = identity.read_effective_data_identity(tmp_path)
    assert read.status == identity.READ_INVALID


def test_identity_must_match_its_components(tmp_path):
    manifest = _manifest()
    manifest["components"]["train_rows"] = "0" * 64
    identity.write_effective_data_identity(tmp_path, manifest)
    read = identity.read_effective_data_identity(tmp_path)
    assert read.status == identity.READ_INVALID


def test_null_train_component_is_invalid(tmp_path):
    manifest = _manifest()
    manifest["components"]["train_rows"] = None
    identity.write_effective_data_identity(tmp_path, manifest)
    read = identity.read_effective_data_identity(tmp_path)
    assert read.status == identity.READ_INVALID


def test_named_template_dicts_hash_apart():
    vocab = {"<pad>": 0, "a": 1}
    one = _manifest(tokenizer=_FakeTokenizer(vocab, template={"default": "A"}))
    two = _manifest(tokenizer=_FakeTokenizer(vocab, template={"default": "B"}))
    empty = _manifest(tokenizer=_FakeTokenizer(vocab, template=""))
    assert one["components"]["tokenizer"] != two["components"]["tokenizer"]
    assert one["components"]["tokenizer"] != empty["components"]["tokenizer"]


def test_mismatch_message_names_components_and_remedy():
    changed = _manifest(train_dataset=_rows([1, 3, 2], [1, 3, 3, 2]))
    message = identity.describe_mismatch(_manifest(), changed, checkpoint="out/checkpoint-2")
    assert "train_rows" in message
    assert "out/checkpoint-2" in message
    assert "training.verified_resume" in message
    assert "original training data" in message


def test_missing_message_says_unverified_not_a_match():
    message = identity.describe_unavailable(
        identity.READ_MISSING, "no manifest", checkpoint="out/checkpoint-2"
    )
    assert "unverified, not a match" in message
    assert "out/checkpoint-2" in message


def test_unsupported_run_message_names_the_reason():
    message = identity.describe_unsupported_run("pre-tokenized data")
    assert "pre-tokenized data" in message
    assert "training.verified_resume" in message


# --- Wrapper-level scope and refusal paths (no torch: sft.py imports clean) ---


def _scope_kwargs(**overrides):
    kwargs = {
        "task": "sft",
        "backend": "transformers",
        "pretokenized": False,
        "is_raft": False,
        "use_vision": False,
        "use_audio": False,
        "stream_layers": False,
    }
    kwargs.update(overrides)
    return kwargs


def test_scope_reason_in_scope_is_none():
    from soup_cli.trainer.sft import resume_identity_scope_reason

    assert resume_identity_scope_reason(**_scope_kwargs()) is None


def test_compute_binds_packing_flags(monkeypatch):
    # The wiring test: _compute_resume_data_identity must put the packing
    # and batch-layout flags into the preparation dict, or the identity
    # would bless a resume across a packing change as an exact continuation.
    # datasets is stubbed: only its Dataset class is needed here.
    import sys
    import types
    from types import SimpleNamespace

    class _FakeDataset:
        column_names = ["input_ids", "labels"]

        def __init__(self, rows):
            self._rows = rows

        def __iter__(self):
            return iter(self._rows)

    fake = types.ModuleType("datasets")
    fake.Dataset = _FakeDataset
    monkeypatch.setitem(sys.modules, "datasets", fake)

    from soup_cli.trainer.sft import _compute_resume_data_identity

    tokenizer = _FakeTokenizer({"<pad>": 0, "<s>": 1, "</s>": 2, "a": 3, "b": 4})
    cfg = SimpleNamespace(
        data=SimpleNamespace(
            format="alpaca",
            max_length=64,
            train_on_responses_only=False,
            mask_history=False,
            prompt_strategy=None,
            val_split=0.0,
        )
    )

    def _compute(packing):
        tcfg = SimpleNamespace(
            train_on_eot=False,
            seed=19,
            data_seed=None,
            packing=packing,
            multipack=False,
            prefix_tree=False,
        )
        return _compute_resume_data_identity(
            _FakeDataset(_rows([1, 3, 2], [1, 4, 2])),
            None,
            tokenizer,
            cfg,
            tcfg,
        )

    packed = _compute(True)
    unpacked = _compute(False)
    assert packed["preparation"]["packing"] is True
    assert packed["preparation"]["multipack"] is False
    assert packed["preparation"]["prefix_tree"] is False
    assert packed["identity"] != unpacked["identity"]
    assert identity.differing_components(packed, unpacked) == ["preparation"]


@pytest.mark.parametrize(
    "overrides, fragment",
    [
        ({"task": "dpo"}, "SFT-only"),
        ({"backend": "mlx"}, "Transformers-only"),
        ({"pretokenized": True}, "pre-tokenised"),
        ({"is_raft": True}, "RAFT"),
        ({"use_vision": True}, "vision"),
        ({"use_audio": True}, "audio"),
        ({"stream_layers": True}, "layer streaming"),
    ],
)
def test_scope_reason_names_each_excluded_path(overrides, fragment):
    from soup_cli.trainer.sft import resume_identity_scope_reason

    reason = resume_identity_scope_reason(**_scope_kwargs(**overrides))
    assert reason is not None
    assert fragment in reason


def _fake_wrapper(*, verified, manifest=None, reason=None):
    from types import SimpleNamespace

    from soup_cli.trainer.sft import SFTTrainerWrapper

    fake = SimpleNamespace(
        config=SimpleNamespace(training=SimpleNamespace(verified_resume=verified)),
        _resume_data_identity=manifest,
        _resume_data_identity_reason=reason,
    )
    return SFTTrainerWrapper, fake


def test_check_verified_resume_off_is_a_noop(tmp_path):
    wrapper_cls, fake = _fake_wrapper(verified=False, manifest=None)
    # No checkpoint, no identity, verified off: nothing is checked.
    wrapper_cls._check_verified_resume(fake, str(tmp_path / "checkpoint-2"))


def test_check_verified_resume_fresh_run_is_a_noop():
    wrapper_cls, fake = _fake_wrapper(verified=True, manifest=_manifest())
    wrapper_cls._check_verified_resume(fake, None)


def test_check_verified_resume_unsupported_run_refuses(tmp_path):
    wrapper_cls, fake = _fake_wrapper(
        verified=True, manifest=None, reason="the dataset is pre-tokenised"
    )
    with pytest.raises(ValueError, match="pre-tokenised"):
        wrapper_cls._check_verified_resume(fake, str(tmp_path / "checkpoint-2"))


def test_check_verified_resume_missing_identity_refuses(tmp_path):
    wrapper_cls, fake = _fake_wrapper(verified=True, manifest=_manifest())
    checkpoint = tmp_path / "checkpoint-2"
    checkpoint.mkdir()
    with pytest.raises(ValueError, match="unverified, not a match"):
        wrapper_cls._check_verified_resume(fake, str(checkpoint))


def test_check_verified_resume_mismatch_names_the_component(tmp_path):
    wrapper_cls, fake = _fake_wrapper(verified=True, manifest=_manifest())
    checkpoint = tmp_path / "checkpoint-2"
    checkpoint.mkdir()
    other = _manifest(train_dataset=_rows([1, 3, 2], [1, 3, 3, 2]))
    identity.write_effective_data_identity(checkpoint, other)
    with pytest.raises(ValueError, match="train_rows"):
        wrapper_cls._check_verified_resume(fake, str(checkpoint))


def test_check_verified_resume_match_passes(tmp_path, capsys):
    wrapper_cls, fake = _fake_wrapper(verified=True, manifest=_manifest())
    checkpoint = tmp_path / "checkpoint-2"
    checkpoint.mkdir()
    identity.write_effective_data_identity(checkpoint, _manifest())
    wrapper_cls._check_verified_resume(fake, str(checkpoint))
    assert "Verified resume:" in capsys.readouterr().out
