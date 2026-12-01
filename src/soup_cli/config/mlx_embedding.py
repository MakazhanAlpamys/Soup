"""Applied-field audit for the native dense encoder slice (#1993)."""

from __future__ import annotations

import math
from typing import Any

APPLIED_TRAINING = frozenset({
    "epochs", "batch_size", "gradient_accumulation_steps", "lr", "optimizer", "scheduler",
    "warmup_ratio", "weight_decay", "max_grad_norm", "gradient_checkpointing", "save_steps",
    "logging_steps", "seed", "data_seed", "quantization", "lora", "eval_gate", "rewind_log",
    "embedding_loss", "embedding_margin", "embedding_temperature", "embedding_pooling",
    "eval_steps", "loss_watchdog", "loss_watchdog_threshold", "loss_watchdog_patience",
})
APPLIED_DATA = frozenset({
    "train", "format", "val_split", "max_length", "interleave", "replay", "replay_ratio",
    "replay_seed", "streaming", "tokenized_path",
})
APPLIED_LORA = frozenset({"r", "alpha", "dropout", "target_modules", "use_rslora"})


def refuse(field: str, value: Any, recovery: str) -> None:
    from soup_cli.utils.terminal import for_terminal

    shown = for_terminal(ascii(str(value)))[:240]
    raise ValueError(f"MLX embedding does not support {field}={shown}. {recovery}")


def _audit(section: Any, prefix: str, applied: frozenset[str]) -> None:
    for name, info in type(section).model_fields.items():
        default = info.get_default(call_default_factory=True)
        value = getattr(section, name)
        if prefix == "training.lora" and name in ("rank_pattern", "alpha_pattern") and not value:
            continue  # MLX SFT also accepts empty patterns: they request no varying ranks/scales.
        if name not in applied and value != default:
            refuse(f"{prefix}.{name}", value, f"Keep its schema default {default!r}.")


def validate_embedding_scope(cfg: Any) -> None:
    """Refuse unapplied settings at parse time; never rewrite a schema default."""
    training, data, lora = cfg.training, cfg.data, cfg.training.lora
    if cfg.modality != "text":
        refuse("modality", cfg.modality, "Use text embedding rows.")
    if training.quantization != "none":
        refuse("training.quantization", training.quantization, "Use none with a dense BERT base.")
    if training.rewind_log:
        refuse("training.rewind_log", True,
               "Set false; the token-loss recorder does not describe embedding objectives.")
    if data.format not in ("auto", "embedding"):
        refuse("data.format", data.format, "Use auto or embedding with raw anchor/positive rows.")
    if data.tokenized_path is not None:
        refuse("data.tokenized_path", data.tokenized_path, "Use raw embedding rows.")
    if data.streaming:
        refuse("data.streaming", True, "Use false; this native slice shuffles finite raw rows.")
    if cfg.eval is not None and cfg.eval.auto_eval:
        refuse("eval.auto_eval", True, "Use false; evaluate embeddings through the native API.")
    if training.eval_gate is not None and training.eval_gate.enabled:
        refuse("training.eval_gate.enabled", True, "Use false; the LM evaluation gate is not an "
               "embedding retrieval evaluator.")
    if training.eval_gate is not None:
        _audit(training.eval_gate, "training.eval_gate", frozenset({"enabled"}))
    if cfg.eval is not None:
        _audit(cfg.eval, "eval", frozenset({"auto_eval"}))
    if training.logging_steps < 1:
        refuse("training.logging_steps", training.logging_steps, "Use a positive log interval.")
    unused_objective_fields = ({"embedding_temperature", "embedding_margin"}
                               if training.embedding_loss == "cosine" else
                               {"embedding_margin"} if training.embedding_loss == "contrastive"
                               else set())
    for name in sorted(unused_objective_fields):
        default = type(training).model_fields[name].get_default()
        if getattr(training, name) != default:
            refuse(f"training.{name}", getattr(training, name),
                   f"It is not used by embedding_loss={training.embedding_loss!r}.")
    if not training.loss_watchdog:
        for name in ("loss_watchdog_threshold", "loss_watchdog_patience"):
            default = type(training).model_fields[name].get_default()
            if getattr(training, name) != default:
                refuse(f"training.{name}", getattr(training, name),
                       "Enable training.loss_watchdog or retain its default tunables.")
    if lora.r < 1:
        refuse("training.lora.r", lora.r, "Use positive-rank LoRA; full encoder FT is not enabled.")
    for name in ("epochs", "lr", "weight_decay", "max_grad_norm", "warmup_ratio",
                 "embedding_temperature", "embedding_margin"):
        if not math.isfinite(getattr(training, name)):
            refuse(f"training.{name}", getattr(training, name), "Use a finite value.")
    if not math.isfinite(lora.alpha) or lora.alpha <= 0:
        refuse("training.lora.alpha", lora.alpha, "Use a finite positive scale.")
    if not math.isfinite(lora.dropout) or not 0 <= lora.dropout < 1:
        refuse("training.lora.dropout", lora.dropout, "Use a finite value in [0, 1).")
    from soup_cli.utils.mlx_bert import resolve_encoder_targets

    resolve_encoder_targets(lora)
    _audit(training, "training", APPLIED_TRAINING)
    _audit(data, "data", APPLIED_DATA)
    _audit(lora, "training.lora", APPLIED_LORA)
    from soup_cli.trainer.mlx_optim import plan_optimizer

    plan_optimizer(lr=training.lr, optimizer=training.optimizer, scheduler=training.scheduler,
                   warmup_ratio=training.warmup_ratio, weight_decay=training.weight_decay,
                   total_updates=1)
