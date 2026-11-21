"""Native embedding pooling/objectives; independent microbatches keep their own negatives."""

from __future__ import annotations

from typing import Any


def rng_snapshot() -> list:
    import mlx.core as mx

    return [mx.array(value) for value in mx.random.state]


def restore_rng(state: list) -> None:
    import mlx.core as mx

    # 0.31 exposes a list; 0.32 exposes a read-only RandomState view. Rebinding
    # mx.random.state does NOT restore MLX's internal generator in either case.
    for current, saved in zip(mx.random.state, state, strict=True):
        current[:] = saved


def pool_embeddings(hidden: Any, mask: Any, pooling: str) -> Any:
    """Pool right-padded BERT hidden states, then match Torch L2 normalization."""
    import mlx.core as mx

    if (len(hidden.shape) != 3 or mask.shape != hidden.shape[:2]
            or mask.shape[1] == 0 or not ((mask == 0) | (mask == 1)).all().item()
            or (mask.sum(-1) == 0).any().item()):
        raise ValueError("MLX embedding pooling needs a binary mask with a valid token per row.")
    hidden = hidden.astype(mx.float32)
    if pooling == "cls":
        pooled = hidden[:, 0]
    elif pooling == "last":
        pooled = hidden[mx.arange(hidden.shape[0]), mask.sum(-1).astype(mx.int32) - 1]
    elif pooling == "mean":
        weights = mask[..., None].astype(mx.float32)
        pooled = (hidden * weights).sum(1) / mx.maximum(weights.sum(1), 1)
    else:
        raise ValueError(f"MLX embedding: unknown pooling {pooling!r}.")
    # sqrt(max(sum(x²), eps²)) has the same value as max(norm(x), eps), but
    # never differentiates sqrt at zero. A clamp *after* norm yields 0*inf/NaN
    # gradients on MLX for a zero vector, unlike Torch's normalize contract.
    denominator = mx.sqrt(mx.maximum((pooled ** 2).sum(-1, keepdims=True), 1e-24))
    return pooled / denominator


def embedding_loss(
    anchor: Any, positive: Any, negative: Any = None, *, kind: str,
    temperature: float = .05, margin: float = .5,
) -> Any:
    """Exactly row-wise contrastive CE, squared triplet hinge, or cosine."""
    import mlx.core as mx

    if kind == "cosine":
        return (1 - (anchor * positive).sum(-1)).mean()
    if kind == "triplet" and negative is not None:
        return mx.maximum(0, ((anchor - positive) ** 2).sum(-1)
                          - ((anchor - negative) ** 2).sum(-1) + margin).mean()
    if kind not in ("triplet", "contrastive"):
        raise ValueError(f"MLX embedding: unknown loss {kind!r}.")
    if anchor.shape[0] < 2:
        raise ValueError("contrastive in-batch negatives need batch_size >= 2")
    logits = (anchor @ positive.T).astype(mx.float32) / temperature
    return (mx.logsumexp(logits, axis=-1) - logits[mx.arange(len(anchor)),
                                                mx.arange(len(anchor))]).mean()
