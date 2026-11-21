"""Dense absolute-position BERT for native encoders; MLX imports stay lazy."""

from __future__ import annotations

import math
from typing import Any

TARGET_ALIASES = {
    "query": "self_attn.q_proj", "value": "self_attn.v_proj",
    "attention.self.query": "self_attn.q_proj", "attention.self.value": "self_attn.v_proj",
    "self_attn.q_proj": "self_attn.q_proj", "self_attn.v_proj": "self_attn.v_proj",
}


def validate_bert_config(config: dict) -> dict:
    """Qualify a dense encoder before allocating weights or importing native code."""
    if (
        config.get("model_type") != "bert" or config.get("is_decoder", False)
        or config.get("add_cross_attention", False)
        or config.get("position_embedding_type", "absolute") != "absolute"
        or config.get("hidden_act", "gelu") != "gelu"
        or any(config.get(key) for key in ("auto_map", "quantization", "quantization_config"))
    ):
        raise ValueError("MLX embedding requires a dense absolute-position BERT encoder.")
    value = dict(config)
    defaults = {"type_vocab_size": 2, "layer_norm_eps": 1e-12,
                "hidden_dropout_prob": .1, "attention_probs_dropout_prob": .1,
                "hidden_act": "gelu", "position_embedding_type": "absolute"}
    for key, default in defaults.items():
        value.setdefault(key, default)
    for key in ("vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers",
                "num_attention_heads", "max_position_embeddings", "type_vocab_size"):
        if type(value.get(key)) is not int or value[key] <= 0:
            raise ValueError(f"MLX BERT config {key}: expected a positive integer.")
    if value["hidden_size"] % value["num_attention_heads"]:
        raise ValueError("MLX BERT hidden_size must divide into num_attention_heads.")
    for key in ("layer_norm_eps", "hidden_dropout_prob", "attention_probs_dropout_prob"):
        number = value[key]
        valid = isinstance(number, (int, float)) and not isinstance(number, bool)
        if not valid or not math.isfinite(number) or (
            number <= 0 if key == "layer_norm_eps" else not 0 <= number < 1
        ):
            raise ValueError(f"MLX BERT config {key}: invalid finite value.")
    return value


def resolve_encoder_targets(lora: Any) -> list[str]:
    """One target resolution for conversion, metadata and reload; never save 'auto'."""
    raw = lora.target_modules
    if raw in (None, "auto", ["auto"], []):
        return ["self_attn.q_proj", "self_attn.v_proj"]
    targets = raw if isinstance(raw, list) else [raw]
    if not targets or any(key not in TARGET_ALIASES for key in targets):
        raise ValueError(
            "MLX embedding training.lora.target_modules: use auto or BERT query/value "
            "(self_attn.q_proj/self_attn.v_proj)."
        )
    resolved = [TARGET_ALIASES[key] for key in targets]
    if len(set(resolved)) != len(resolved):
        raise ValueError("MLX embedding training.lora.target_modules: duplicate targets.")
    return resolved


def make_bert(config: dict) -> Any:
    """Build BERT's bidirectional post-norm blocks, with no causal model loader."""
    cfg = validate_bert_config(config)
    import mlx.core as mx
    import mlx.nn as nn

    from soup_cli.utils.mlx_embedding_native import restore_rng, rng_snapshot

    hidden = cfg["hidden_size"]
    heads = cfg["num_attention_heads"]
    head_size = hidden // heads

    def checkpoint_block(block: Any, values: Any, mask: Any) -> Any:
        # MLX checkpoint recomputes Python code, including Dropout's RNG calls.
        # Replay the forward keys and leave the caller's stream untouched on
        # backward. Advance it exactly once after the original forward call.
        initial = rng_snapshot()
        advanced = []

        def replay(hidden: Any) -> Any:
            caller = rng_snapshot()
            restore_rng(initial)
            try:
                result = block(hidden, mask)
                advanced[:] = rng_snapshot()
                return result
            finally:
                restore_rng(caller)

        result = nn.utils.checkpoint(block, replay)(values)
        restore_rng(advanced)
        return result

    class Embeddings(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.word_embeddings = nn.Embedding(cfg["vocab_size"], hidden)
            self.position_embeddings = nn.Embedding(cfg["max_position_embeddings"], hidden)
            self.token_type_embeddings = nn.Embedding(cfg["type_vocab_size"], hidden)
            self.norm = nn.LayerNorm(hidden, eps=cfg["layer_norm_eps"])
            self.dropout = nn.Dropout(cfg["hidden_dropout_prob"])

        def __call__(self, ids: Any, types: Any) -> Any:
            values = (self.word_embeddings(ids)
                      + self.position_embeddings(mx.arange(ids.shape[1]))
                      + self.token_type_embeddings(types))
            return self.dropout(self.norm(values))

    class Attention(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = nn.Linear(hidden, hidden)
            self.k_proj = nn.Linear(hidden, hidden)
            self.v_proj = nn.Linear(hidden, hidden)
            self.o_proj = nn.Linear(hidden, hidden)
            self.dropout = nn.Dropout(cfg["attention_probs_dropout_prob"])

        def __call__(self, values: Any, mask: Any) -> Any:
            batch, length, _ = values.shape
            query, key, val = [
                layer(values).reshape(batch, length, heads, head_size).transpose(0, 2, 1, 3)
                for layer in (self.q_proj, self.k_proj, self.v_proj)
            ]
            logits = (query @ key.transpose(0, 1, 3, 2)) * (head_size ** -.5)
            logits = mx.where(mask[:, None, None, :].astype(mx.bool_), logits, -mx.inf)
            probs = self.dropout(mx.softmax(logits.astype(mx.float32), axis=-1)).astype(val.dtype)
            attended = (probs @ val).transpose(0, 2, 1, 3).reshape(batch, length, hidden)
            return self.o_proj(attended)

    class Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = Attention()
            self.attn_norm = nn.LayerNorm(hidden, eps=cfg["layer_norm_eps"])
            self.up_proj = nn.Linear(hidden, cfg["intermediate_size"])
            self.down_proj = nn.Linear(cfg["intermediate_size"], hidden)
            self.output_norm = nn.LayerNorm(hidden, eps=cfg["layer_norm_eps"])
            self.dropout = nn.Dropout(cfg["hidden_dropout_prob"])

        def __call__(self, values: Any, mask: Any) -> Any:
            values = self.attn_norm(values + self.dropout(self.self_attn(values, mask)))
            expanded = self.up_proj(values)
            activated = .5 * expanded * (1 + mx.erf(expanded * (2 ** -.5)))
            return self.output_norm(values + self.dropout(self.down_proj(activated)))

    class Bert(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embeddings = Embeddings()
            self.layers = [Block() for _ in range(cfg["num_hidden_layers"])]
            self.config = cfg
            self.gradient_checkpointing = False

        def __call__(self, ids: Any, mask: Any, token_types: Any = None) -> Any:
            types = mx.zeros_like(ids) if token_types is None else token_types
            values = self.embeddings(ids, types)
            for layer in self.layers:
                if self.gradient_checkpointing and self.training:
                    # Integer masks are constants, not differentiable checkpoint
                    # inputs (MLX otherwise asks for an integer cotangent).
                    values = checkpoint_block(layer, values, mask)
                else:
                    values = layer(values, mask)
            return values

    return Bert()


def bert_weight_mapping(config: dict) -> dict[str, str]:
    """HF tensor names -> native names (both linear weights are [out, in])."""
    mapping = {f"embeddings.{name}_embeddings.weight": f"embeddings.{name}_embeddings.weight"
               for name in ("word", "position", "token_type")}
    for suffix in ("weight", "bias"):
        mapping[f"embeddings.LayerNorm.{suffix}"] = f"embeddings.norm.{suffix}"
    blocks = {
        "attention.self.query": "self_attn.q_proj", "attention.self.key": "self_attn.k_proj",
        "attention.self.value": "self_attn.v_proj", "attention.output.dense": "self_attn.o_proj",
        "attention.output.LayerNorm": "attn_norm", "intermediate.dense": "up_proj",
        "output.dense": "down_proj", "output.LayerNorm": "output_norm",
    }
    for index in range(config["num_hidden_layers"]):
        for old, new in blocks.items():
            for suffix in ("weight", "bias"):
                mapping[f"encoder.layer.{index}.{old}.{suffix}"] = f"layers.{index}.{new}.{suffix}"
    return mapping


def load_bert_weights(model: Any, weights: dict) -> None:
    """Validate full coverage before any mutation; permit only BERT's unused pooler/buffer."""
    import mlx.core as mx
    from mlx.utils import tree_flatten

    mapping = bert_weight_mapping(model.config)
    unused = {"pooler.dense.weight", "pooler.dense.bias", "embeddings.position_ids",
              "embeddings.token_type_ids"}
    missing, extra = mapping.keys() - weights.keys(), weights.keys() - mapping.keys() - unused
    if missing or extra:
        raise ValueError(
            f"MLX BERT weights: missing={sorted(missing)}, unexpected={sorted(extra)}."
        )
    expected = dict(tree_flatten(model.parameters()))
    checked = []
    for old, new in mapping.items():
        value = weights[old]
        if value.shape != expected[new].shape or value.dtype not in (
            mx.float32, mx.float16, mx.bfloat16,
        ):
            raise ValueError(f"MLX BERT tensor {old}: invalid shape/dtype.")
        if not mx.isfinite(value).all().item():
            raise ValueError(f"MLX BERT tensor {old}: nonfinite weight.")
        checked.append((new, value))
    # A pooler is never consumed by an embedding objective. Recognise its exact shape,
    # not a catch-all prefix that could hide an unqualified task head.
    hidden = model.config["hidden_size"]
    for name, shape in [("pooler.dense.weight", (hidden, hidden)),
                        ("pooler.dense.bias", (hidden,))]:
        if name in weights and weights[name].shape != shape:
            raise ValueError(f"MLX BERT tensor {name}: invalid unused pooler shape.")
    for name in ("embeddings.position_ids", "embeddings.token_type_ids"):
        if name in weights:
            value = weights[name]
            length = model.config["max_position_embeddings"]
            with mx.stream(mx.cpu):
                reference = mx.arange(length)[None] if "position" in name else mx.zeros((1, length))
                if value.dtype not in (mx.int32, mx.int64) or value.shape != (1, length) or not (
                    mx.array_equal(value, reference).item()
                ):
                    raise ValueError(f"MLX BERT tensor {name}: invalid static buffer.")
    model.load_weights(checked, strict=True)


def apply_encoder_lora(model: Any, lora: Any) -> list[str]:
    """Freeze the base and reuse the same scale/converter as native SFT."""
    from mlx_lm.tuner.utils import linear_to_lora_layers

    from soup_cli.trainer.mlx_sft import mlx_lora_scale

    keys = resolve_encoder_targets(lora)
    model.freeze()
    linear_to_lora_layers(model, len(model.layers), {
        "rank": int(lora.r), "scale": mlx_lora_scale(lora),
        "dropout": float(lora.dropout), "keys": keys,
    })
    return keys
