"""Reconstruct saved Transformers adapter vocabularies before PEFT attachment."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any


def _adapter_file(adapter: str, filename: str) -> str | None:
    if os.path.isdir(adapter):
        path = Path(adapter) / filename
        return str(path) if path.is_file() else None
    from transformers.utils.hub import cached_file

    try:
        return cached_file(adapter, filename, _raise_exceptions_for_missing_entries=False)
    except OSError:
        return None


def _weight_shapes(adapter: str) -> dict[str, tuple[int, ...]] | None:
    filename = _adapter_file(adapter, "adapter_model.safetensors")
    if filename is not None:
        from safetensors import safe_open

        # Read shapes without materializing a second copy of full embeddings.
        with safe_open(filename, framework="pt", device="cpu") as weights:
            return {name: tuple(weights.get_slice(name).get_shape()) for name in weights.keys()}
    filename = _adapter_file(adapter, "adapter_model.bin")
    if filename is None:
        return None
    import torch

    weights = torch.load(filename, map_location="cpu", weights_only=True)
    if not isinstance(weights, dict) or any(
        not isinstance(name, str) or not isinstance(value, torch.Tensor)
        for name, value in weights.items()
    ):
        raise ValueError("adapter weights must be a tensor state dictionary")
    return {name: tuple(value.shape) for name, value in weights.items()}


class AdapterVocabMismatchError(ValueError):
    """Raised when an adapter's vocabulary disagrees with a running serve model."""


def _collect_saved_vocab_shapes(
    model: Any,
    shapes: dict[str, tuple[int, ...]],
    error_message: str,
) -> tuple[set[str], set[int]]:
    """Inspect saved embedding and head shapes in an adapter archive."""
    embedding = model.get_input_embeddings()
    head = model.get_output_embeddings()
    saved_modules: set[str] = set()
    row_counts: set[int] = set()
    for name, module in model.named_modules():
        if module is not embedding and module is not head:
            continue
        key_prefix = name if name.startswith("base_model.model.") else f"base_model.model.{name}"
        for suffix in ("weight", "base_layer.weight", "original_module.weight"):
            shape = shapes.get(f"{key_prefix}.{suffix}")
            if shape is not None:
                if len(shape) != 2 or shape[0] < 1 or shape[1:] != tuple(module.weight.shape[1:]):
                    raise ValueError(error_message)
                saved_modules.add(name)
                row_counts.add(shape[0])
    return saved_modules, row_counts


def prepare_adapter_vocab(
    model: Any,
    adapter: str,
    base: str,
    *,
    tokenizer: Any = None,
    base_tokenizer: Any = None,
    trust_remote_code: bool = False,
    revision_kwargs: dict[str, str] | None = None,
    quantization: str | None = None,
) -> Any:
    """Select saved token IDs, validate full embedding state and resize before PEFT.

    ``tokenizer`` is a preloaded adapter tokenizer (merge's existing preflight).
    Evaluation supplies its ``base_tokenizer`` as the legacy fallback. Missing
    embedding rows are never recreated from random initialization for expansion.
    Ordinary LoRA weights can use the saved tokenizer when the base has none,
    provided its token IDs fit the existing embeddings.
    """
    from transformers import AutoTokenizer

    if tokenizer is None and _adapter_file(adapter, "tokenizer_config.json") is not None:
        tokenizer = AutoTokenizer.from_pretrained(adapter, trust_remote_code=trust_remote_code)
    saved_tokenizer = tokenizer is not None
    shapes = _weight_shapes(adapter)
    if shapes is None:
        # PEFT reports missing weights at attachment.
        if saved_tokenizer:
            return tokenizer
        if base_tokenizer is not None:
            return base_tokenizer
        return AutoTokenizer.from_pretrained(
            base, trust_remote_code=trust_remote_code, **(revision_kwargs or {}),
        )
    embedding = model.get_input_embeddings()
    head = model.get_output_embeddings()
    saved_modules, row_counts = _collect_saved_vocab_shapes(
        model,
        shapes,
        "saved adapter embedding/head shape is incompatible with the base",
    )
    if len(row_counts) > 1:
        raise ValueError("saved adapter embedding and head shapes disagree")
    original_rows = embedding.weight.shape[0]
    target_rows = next(iter(row_counts), original_rows)
    if base_tokenizer is None:
        try:
            base_tokenizer = AutoTokenizer.from_pretrained(
                base, trust_remote_code=trust_remote_code, **(revision_kwargs or {}),
            )
        except (OSError, ValueError):
            # Legacy merge needs only the adapter tokenizer for ordinary LoRA weights.
            if not row_counts and saved_tokenizer and len(tokenizer) <= original_rows and all(
                token_id < original_rows for token_id in tokenizer.get_vocab().values()
            ):
                return tokenizer
            raise
    if tokenizer is None:
        tokenizer = base_tokenizer
    vocabulary = tokenizer.get_vocab()
    for token, token_id in base_tokenizer.get_vocab().items():
        if vocabulary.get(token) != token_id:
            raise ValueError("adapter tokenizer changes an existing base token ID")
    expanded = target_rows != original_rows or len(tokenizer) > len(base_tokenizer)
    if expanded:
        if not saved_tokenizer:
            raise ValueError("expanded adapter requires its saved tokenizer")
        for module, label in ((embedding, "embedding"), (head, "head")):
            names = [name for name, candidate in model.named_modules() if candidate is module]
            if not any(name in saved_modules for name in names):
                raise ValueError(f"expanded adapter is missing its saved {label} weights")
        if target_rows < len(tokenizer) or any(
            token_id >= target_rows for token_id in vocabulary.values()
        ):
            raise ValueError("saved tokenizer does not fit the adapter embedding/head shape")
        if quantization not in (None, "none") or getattr(model, "is_quantized", False):
            raise ValueError(
                "expanded adapter vocabulary requires an unquantized base (#3351); "
                "quantized reconstruction is not supported"
            )
        model.resize_token_embeddings(target_rows)
    return tokenizer


def validate_serving_adapter_compat(
    model: Any,
    adapter: str,
    *,
    tokenizer: Any = None,
    trust_remote_code: bool = False,
) -> None:
    """Refuse an adapter whose dimensions or token IDs disagree with a running serve model.

    A running server shares one base model and tokenizer across requests, so it never
    resizes or mutates embeddings for runtime or subsequent preloaded adapters.
    """
    if not hasattr(model, "get_input_embeddings"):
        return

    from transformers import AutoTokenizer

    embedding = model.get_input_embeddings()
    head = model.get_output_embeddings()
    emb_shape = getattr(getattr(embedding, "weight", None), "shape", None)
    if emb_shape is None or not isinstance(emb_shape[0], int):
        return
    served_rows = emb_shape[0]
    head_shape = getattr(getattr(head, "weight", None), "shape", None) if head is not None else None
    if head_shape is not None and isinstance(head_shape[0], int) and head_shape[0] != served_rows:
        raise AdapterVocabMismatchError(
            f"served embedding ({served_rows}) and head ({head_shape[0]}) "
            "dimensions disagree"
        )

    shapes = _weight_shapes(adapter)
    if shapes is not None:
        _, row_counts = _collect_saved_vocab_shapes(
            model,
            shapes,
            "adapter embedding/head shape does not match the served model",
        )
        if len(row_counts) > 1:
            raise AdapterVocabMismatchError(
                "adapter embedding and head dimensions disagree"
            )
        if row_counts:
            adapter_rows = next(iter(row_counts))
            if adapter_rows != served_rows:
                raise AdapterVocabMismatchError(
                    f"adapter embedding/head dimension mismatch ({adapter_rows} vs "
                    f"served {served_rows})"
                )

    if _adapter_file(adapter, "tokenizer_config.json") is not None:
        adapter_tokenizer = AutoTokenizer.from_pretrained(
            adapter, trust_remote_code=trust_remote_code,
        )
        adapter_vocab = adapter_tokenizer.get_vocab()
        if tokenizer is not None:
            served_vocab = tokenizer.get_vocab()
            if len(adapter_tokenizer) != len(tokenizer) or adapter_vocab != served_vocab:
                raise AdapterVocabMismatchError(
                    "adapter token IDs or vocabulary size do not match the served tokenizer"
                )
        elif len(adapter_tokenizer) > served_rows or any(
            token_id >= served_rows for token_id in adapter_vocab.values()
        ):
            raise AdapterVocabMismatchError(
                "adapter token IDs exceed served embedding dimensions"
            )
