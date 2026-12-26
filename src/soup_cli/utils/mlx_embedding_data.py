"""Finite raw embedding rows, right-padding and deterministic optimizer windows."""

from __future__ import annotations

import random
from typing import Any


def check_raw_rows(rows: list[dict], split: str) -> None:
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"MLX embedding {split} row {index}: expected an object.")
        for name in ("anchor", "positive"):
            if not isinstance(row.get(name), str) or not row[name].strip():
                raise ValueError(
                    f"MLX embedding {split} row {index}: {name} must be a non-blank string."
                )


def tokenize_texts(tokenizer: Any, texts: list[str], max_length: int, config: dict) -> list[dict]:
    """Use actual tokenizer masks/type ids; no causal formatting or implicit E5 prefix."""
    if tokenizer.padding_side != "right":
        raise ValueError("MLX embedding supports right padding only.")
    # The MLX-LM loading boundary provides its actual fast tokenizer so masks
    # and segment ids come from tokenization, never an invented all-zero layout.
    result = tokenizer(texts, padding=False, truncation=True, max_length=max_length,
                       add_special_tokens=True, return_attention_mask=True,
                       return_token_type_ids=True)
    rows = []
    for index, ids in enumerate(result["input_ids"]):
        mask = result["attention_mask"][index]
        types = (result["token_type_ids"][index] if "token_type_ids" in result
                 else [0] * len(ids))
        if (not ids or len(ids) > max_length or len(mask) != len(ids) or len(types) != len(ids)
                or any(value != 1 for value in mask)
                or any(type(value) is not int or not 0 <= value < config["vocab_size"]
                       for value in ids)
                or any(type(value) is not int or not 0 <= value < config["type_vocab_size"]
                       for value in types)):
            raise ValueError(f"MLX embedding input {index}: invalid token ids/mask/type ids.")
        rows.append({"ids": list(ids), "types": list(types)})
    return rows


def prepare_rows(
    rows: list[dict], tokenizer: Any, max_length: int, config: dict, has_negatives: bool,
) -> list[dict]:
    if not rows:
        return []
    columns = ["anchor", "positive", *(["negative"] if has_negatives else [])]
    encoded = {name: tokenize_texts(tokenizer, [row[name] for row in rows], max_length, config)
               for name in columns}
    return [{name: encoded[name][index] for name in columns} for index in range(len(rows))]


def pad_batch(rows: list[dict], pad_id: int) -> tuple[Any, Any, Any]:
    import mlx.core as mx

    length = max(len(row["ids"]) for row in rows)
    ids = [row["ids"] + [pad_id] * (length - len(row["ids"])) for row in rows]
    types = [row["types"] + [0] * (length - len(row["ids"])) for row in rows]
    masks = [[1] * len(row["ids"]) + [0] * (length - len(row["ids"])) for row in rows]
    return mx.array(ids, dtype=mx.int32), mx.array(masks, dtype=mx.int32), mx.array(
        types, dtype=mx.int32,
    )


def batch_indices(size: int, batch_size: int, *, contrastive: bool, validation: bool) -> list:
    if type(size) is not int or size < 1 or type(batch_size) is not int or batch_size < 1:
        raise ValueError("MLX embedding needs non-empty rows and a positive batch_size.")
    if contrastive and size < 2:
        raise ValueError("contrastive in-batch negatives need at least 2 samples")
    batch_size = min(batch_size, size)
    if contrastive and batch_size < 2:
        raise ValueError("contrastive in-batch negatives need batch_size >= 2")
    chunks = [list(range(start, min(size, start + batch_size)))
              for start in range(0, size, batch_size)]
    if contrastive and chunks and len(chunks[-1]) < batch_size and not validation:
        # Match the Transformers contrastive training drop_last contract.
        chunks.pop()
    if contrastive and validation and chunks and len(chunks[-1]) == 1:
        # Evaluate every held-out row, as MLX SFT does. A singleton has no negatives;
        # attach it to the preceding batch and disclose these actual group sizes.
        chunks[-2].extend(chunks.pop())
    return chunks


def plan_windows(
    size: int, batch_size: int, accumulation: int, epochs: int, seed: int, *, contrastive: bool,
) -> list[dict]:
    if (type(accumulation) is not int or accumulation < 1 or type(epochs) is not int
            or epochs < 1):
        raise ValueError("MLX embedding needs positive integer accumulation and epochs.")
    template = batch_indices(size, batch_size, contrastive=contrastive, validation=False)
    budget = epochs * len(template)
    generator = random.Random(seed)
    windows = []
    epoch = 0
    while budget:
        epoch += 1
        order = list(range(size))
        generator.shuffle(order)
        batches = [[order[index] for index in chunk] for chunk in template[:budget]]
        budget -= len(batches)
        for start in range(0, len(batches), accumulation):
            chunks = batches[start:start + accumulation]
            windows.append({"epoch": epoch, "chunks": chunks,
                            "end_epoch": start + len(chunks) == len(batches)})
    return windows
