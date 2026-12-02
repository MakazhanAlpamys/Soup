"""Storage and adapter contracts for validated MLX cache rows."""

from array import array
from sys import getsizeof, modules

import pytest

from soup_cli.monitoring.rewind_log import dataset_fingerprint
from soup_cli.trainer.mlx_pretokenized import PretokenizedDataset


def test_validated_cache_keeps_token_payload_compact():
    tokens = list(range(1024, 2048))
    labels = [-100, *tokens[1:]]
    row = {"input_ids": tokens, "labels": labels, "attention_mask": [1] * len(tokens)}
    dataset = PretokenizedDataset([row], vocab_size=2048, max_length=1024)

    stored = dataset._data[0]
    for field in ("input_ids", "labels", "attention_mask"):
        assert isinstance(stored[field], array)
        assert getsizeof(stored[field]) < getsizeof(row[field])

    batches = dataset.batch_rows()
    ids, targets = batches[0]
    assert ids is stored["input_ids"]
    assert targets is stored["labels"]
    assert batches.itemlen(0) == len(ids) == 1024


def test_cached_rows_keep_list_contract_and_rewind_fingerprint():
    rows = [
        {"input_ids": [1, 2, 3], "labels": [-100, 4, 3], "attention_mask": [1, 1, 1]},
        {"input_ids": [1, 3, 0], "labels": [-100, 3, -100], "attention_mask": [1, 1, 0]},
    ]
    expected_fingerprint = dataset_fingerprint(rows)
    dataset = PretokenizedDataset(rows, vocab_size=8, max_length=4)
    assert dataset[0] == rows[0]
    assert dataset[:] == rows
    assert dataset.process(dataset[0]) == (rows[0]["input_ids"], rows[0]["labels"])
    rows[0]["labels"][1] = 6
    assert dataset_fingerprint(dataset) == expected_fingerprint


def test_cache_retains_valid_ids_above_signed_int32():
    row = {"input_ids": [1, 2**31], "labels": [-100, 2**31]}
    dataset = PretokenizedDataset([row], vocab_size=2**31 + 1, max_length=2)
    assert dataset[0] == row
    assert dataset.process(dataset[0]) == (row["input_ids"], row["labels"])


def test_invalid_later_row_still_rejected_at_construction():
    rows = [
        {"input_ids": [1, 2], "labels": [-100, 2]},
        {"input_ids": [1, 9], "labels": [-100, 2]},
    ]
    with pytest.raises(ValueError, match="row 2.*vocabulary"):
        PretokenizedDataset(rows, vocab_size=8, max_length=2)


def test_native_trainer_passes_packed_splits_to_sampler(tmp_path, monkeypatch):
    from soup_cli.config.schema import SoupConfig
    from soup_cli.trainer.mlx_sft import MLXSFTTrainerWrapper
    from tests.test_issue634_mlx_resume import _FakeMlxModel, _install_fake_mlx

    _install_fake_mlx(monkeypatch)
    config = SoupConfig(
        base="mlx-community/Llama-3.1-8B-Instruct-4bit",
        backend="mlx",
        output=str(tmp_path),
        data={"train": "train.jsonl", "format": "pre_tokenized", "tokenized_path": "cache"},
        training={"epochs": 1, "batch_size": 1, "quantization": "none", "rewind_log": False},
    )
    wrapper = MLXSFTTrainerWrapper(config)
    wrapper.model = _FakeMlxModel()
    wrapper.tokenizer = object()
    rows = [{"input_ids": [1, 2, 3], "labels": [-100, 4, 3]}]
    wrapper._dataset = {
        split: PretokenizedDataset(rows, vocab_size=8, max_length=4)
        for split in ("train", "val")
    }
    seen = []

    class CachedRows:
        def __init__(self, rows):
            self.rows = rows

        def __getitem__(self, index):
            return self.rows.process(self.rows[index])

    def train(*, train_dataset, val_dataset, **_kwargs):
        for split in (train_dataset, val_dataset):
            ids, labels = split[0]
            assert isinstance(ids, array) and isinstance(labels, array)
            assert split.itemlen(0) == 3
            assert ids.tolist() == [1, 2, 3]
            assert labels.tolist() == [-100, 4, 3]
            seen.append(split)

    monkeypatch.setattr(modules["mlx_lm.tuner.datasets"], "CacheDataset", CachedRows)
    monkeypatch.setattr(modules["mlx_lm.tuner.trainer"], "train", train)
    wrapper.train()
    assert len(seen) == 2
