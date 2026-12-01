"""Public native embedding API. Importing this facade loads no ML libraries."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any


def load_embedding_encoder(path: str | Path, *, base: str | None = None) -> Any:
    from soup_cli.utils.mlx_embedding_io import load_embedding_encoder as load

    return load(path, base=base)


def encode_texts(encoder: Any, texts: list[str], *, batch_size: int = 8) -> Any:
    """Return float32 [N, hidden_size] normalized vectors, in input order.

    Tokenization truncates at the saved maximum length, as during training.
    It never prepends an E5 task prefix. Caller model mode and MLX RNG are restored.
    """
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("MLX embedding batch_size must be a positive integer, not bool.")
    if not isinstance(texts, (list, tuple)):
        raise ValueError("MLX embedding texts must be a list of non-blank strings.")
    for index, text in enumerate(texts):
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"MLX embedding input {index}: expected a non-blank string.")
    import mlx.core as mx

    from soup_cli.utils.mlx import restore_rng, rng_snapshot
    from soup_cli.utils.mlx_embedding_data import pad_batch, tokenize_texts
    from soup_cli.utils.mlx_embedding_native import pool_embeddings

    if not texts:
        return mx.zeros((0, encoder.model.config["hidden_size"]), dtype=mx.float32)
    # Validate all inputs before forwarding any; no partial result on an invalid row.
    rows = tokenize_texts(encoder.tokenizer, list(texts), encoder.max_length, encoder.model.config)
    was_training = encoder.model.training
    random_state = rng_snapshot()
    encoder.model.eval()
    try:
        vectors = []
        for start in range(0, len(rows), batch_size):
            ids, mask, types = pad_batch(
                rows[start:start + batch_size], encoder.tokenizer.pad_token_id,
            )
            vector = pool_embeddings(encoder.model(ids, mask, types), mask, encoder.pooling)
            mx.eval(vector)
            if not mx.isfinite(vector).all().item():
                raise FloatingPointError("MLX embedding: nonfinite encoded vectors.")
            vectors.append(vector)
        return mx.concatenate(vectors, axis=0)
    finally:
        restore_rng(random_state)
        encoder.model.train(was_training)


def refuse_embedding_artifact(path: str | Path | None) -> None:
    """A native encoder adapter is not an input for causal generation/LM adapters."""
    if path is None or not isinstance(path, (str, Path)):
        return
    value = str(path)
    if "://" in value or value.startswith(("\\\\", "//")) or "\x00" in value:
        return  # Leave remote/network-input validation to the existing consumer.
    if os.path.lexists(Path(path) / "embedding_model.json"):
        raise ValueError(
            "This is a native MLX embedding artifact. Use load_embedding_encoder and "
            "encode_texts; a language-model consumer cannot load it."
        )


def refuse_embedding_cli(*paths: str | Path | None) -> None:
    """Give CLI consumers the same short, import-light refusal before side effects."""
    try:
        for path in paths:
            refuse_embedding_artifact(path)
    except ValueError as exc:
        import typer
        from rich.console import Console

        Console().print(f"[red]{exc}[/]")
        raise typer.Exit(1) from exc
