"""Native dense BERT Q/V-LoRA embedding training, without HF Trainer/Torch."""

from __future__ import annotations

import math
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from rich.console import Console

from soup_cli.experiment.row_kinds import ROW_KIND_TRAIN
from soup_cli.trainer.loss_summary import summarize_training_loss
from soup_cli.utils.training_output import training_output_dir

console = Console()
RESUME_REFUSAL = "MLX embedding does not support training-state resume; start a new output."


def _batch_loss(model: Any, rows: list[dict], pad_id: int, training: Any, kind: str) -> Any:
    from soup_cli.utils.mlx_embedding_data import pad_batch
    from soup_cli.utils.mlx_embedding_native import embedding_loss, pool_embeddings

    vectors = {}
    for column in ("anchor", "positive", *(["negative"] if "negative" in rows[0] else [])):
        ids, mask, types = pad_batch([row[column] for row in rows], pad_id)
        vectors[column] = pool_embeddings(model(ids, mask, types), mask, training.embedding_pooling)
    return embedding_loss(vectors["anchor"], vectors["positive"], vectors.get("negative"),
                          kind=kind, temperature=training.embedding_temperature,
                          margin=training.embedding_margin)


def accumulated_gradients(model: Any, chunks: list[list[dict]], pad_id: int,
                          training: Any, kind: str) -> tuple[float, Any]:
    """Accumulate independent negative pools, weighting means by actual row counts."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten, tree_map

    total = sum(len(chunk) for chunk in chunks)
    value, gradients = mx.array(0., dtype=mx.float32), None
    objective = nn.value_and_grad(model, _batch_loss)
    for chunk in chunks:
        loss, grad = objective(model, chunk, pad_id, training, kind)
        weight = len(chunk) / total
        weighted = tree_map(lambda entry: entry * weight, grad)
        gradients = weighted if gradients is None else tree_map(
            lambda left, right: left + right, gradients, weighted,
        )
        value = value + loss * weight
    mx.eval(value, gradients)
    if not math.isfinite(float(value)) or any(
        not mx.isfinite(grad).all().item() for _, grad in tree_flatten(gradients)
    ):
        raise FloatingPointError("MLX embedding: nonfinite training loss or gradients.")
    return float(value), gradients


def evaluate_rows(model: Any, rows: list[dict], groups: list[list[int]], pad_id: int,
                  training: Any, kind: str) -> dict:
    from soup_cli.utils.mlx import restore_rng, rng_snapshot

    was_training = model.training
    random_state = rng_snapshot()
    model.eval()
    total, count = 0., 0
    try:
        for group in groups:
            value = float(_batch_loss(model, [rows[index] for index in group],
                                      pad_id, training, kind))
            if not math.isfinite(value):
                raise FloatingPointError("MLX embedding: nonfinite validation loss.")
            total += value * len(group)
            count += len(group)
    finally:
        restore_rng(random_state)
        model.train(was_training)
    if not count:
        raise ValueError("MLX embedding: no validation row contributes to the objective.")
    return {"val_loss": total / count, "val_rows": count,
            "val_batch_sizes": [len(group) for group in groups]}


class MLXEmbeddingTrainerWrapper:
    """CLI/sweep wrapper sharing SFT optimizer/LoRA primitives, not its causal loop."""

    def __init__(self, config: Any, **kwargs: Any) -> None:
        self.config = config
        for key in ("deepspeed_config", "fsdp_config", "trust_remote_code"):
            if kwargs.get(key):
                raise ValueError(f"MLX embedding does not support {key}.")
        if kwargs.get("report_to") not in (None, "none", []):
            raise ValueError("MLX embedding supports the Soup tracker, not HF report_to callbacks.")
        self.model = self.tokenizer = self.trainer = self.optimizer = None
        self.output = Path(training_output_dir(
            config.output, config.experiment_name, backend="mlx",
        ))
        self.args = None

    def setup(self, dataset: dict) -> None:
        from soup_cli.config.mlx_embedding import validate_embedding_scope
        from soup_cli.data.formats import split_embedding_negatives
        from soup_cli.utils.mlx_embedding_data import (
            batch_indices,
            check_raw_rows,
            plan_windows,
            prepare_rows,
        )
        from soup_cli.utils.mlx_embedding_io import load_base, validate_output
        from soup_cli.utils.paths import ensure_distinct_paths
        from soup_cli.utils.seeding import resolve_training_seed

        validate_embedding_scope(self.config)
        raw_train, raw_val = list(dataset.get("train") or []), list(dataset.get("val") or [])
        check_raw_rows(raw_train, "train")
        check_raw_rows(raw_val, "validation")
        # Shared with Transformers (#2556), over complete raw splits, before any
        # tokenization, dataset construction, model load or output creation.
        train_negative = split_embedding_negatives(raw_train, "train")
        val_negative = split_embedding_negatives(raw_val, "validation")
        if not raw_train:
            raise ValueError("MLX embedding: training split is empty.")
        tcfg = self.config.training
        self.kind = tcfg.embedding_loss
        if self.kind == "triplet" and not train_negative:
            console.print("[yellow]Warning: triplet loss requires 'negative' field. "
                          "Falling back to contrastive loss.[/]")
            self.kind = "contrastive"
        train_contrastive = self.kind == "contrastive"
        val_contrastive = self.kind == "contrastive" or self.kind == "triplet" and not val_negative
        self.batch_size = (2 if train_contrastive or raw_val and val_contrastive else 1
                           ) if tcfg.batch_size == "auto" else int(tcfg.batch_size)
        if train_contrastive:
            self.batch_size = min(self.batch_size, len(raw_train))
        self.validation_groups = batch_indices(
            len(raw_val), self.batch_size, contrastive=val_contrastive, validation=True,
        ) if raw_val else []
        if tcfg.eval_steps is not None and not raw_val:
            raise ValueError(
                "MLX embedding training.eval_steps needs a non-empty validation split."
            )
        seed = resolve_training_seed(tcfg)
        self.data_seed = seed if tcfg.data_seed is None else tcfg.data_seed
        self.windows = plan_windows(len(raw_train), self.batch_size,
                                    tcfg.gradient_accumulation_steps, tcfg.epochs,
                                    self.data_seed, contrastive=train_contrastive)
        validate_output(self.output)
        if Path(self.config.base).is_dir():
            ensure_distinct_paths([("base", self.config.base)], [("output", str(self.output))],
                                  reject_nested=True)
        import mlx.core as mx

        from soup_cli.utils.mlx_bert import apply_encoder_lora

        mx.random.seed(seed)
        model, tokenizer, self.base = load_base(self.config.base)
        if self.config.data.max_length > model.config["max_position_embeddings"]:
            raise ValueError(
                "MLX embedding data.max_length exceeds the base's position embeddings."
            )
        ensure_distinct_paths([("base", self.base["path"])], [("output", str(self.output))],
                              reject_nested=True)
        self.targets = apply_encoder_lora(model, tcfg.lora)
        model.gradient_checkpointing = bool(tcfg.gradient_checkpointing)
        if isinstance(tcfg.gradient_checkpointing, str):
            console.print("[yellow]MLX embedding uses whole-block gradient checkpointing "
                          "for the requested tier, as MLX SFT does.[/]")
        self.train_rows = prepare_rows(raw_train, tokenizer, self.config.data.max_length,
                                       model.config, train_negative)
        self.val_rows = prepare_rows(raw_val, tokenizer, self.config.data.max_length,
                                     model.config, val_negative)
        self.model, self.tokenizer = model, tokenizer
        self.args = SimpleNamespace(per_device_train_batch_size=self.batch_size,
                                    gradient_accumulation_steps=tcfg.gradient_accumulation_steps)

    def train(self, display: Any = None, tracker: Any = None, run_id: str | None = None,
              resume_from_checkpoint: str | None = None) -> dict:
        if resume_from_checkpoint is not None:
            raise ValueError(RESUME_REFUSAL)
        if self.model is None:
            raise RuntimeError("MLX embedding: call setup(dataset) before train().")
        import mlx.core as mx

        from soup_cli.trainer.mlx_optim import build_optimizer, plan_optimizer
        from soup_cli.trainer.mlx_sft import (
            _clipping_optimizer,
            _LossWatchdog,
            scheduled_eval_updates,
        )
        from soup_cli.utils.mlx import restore_rng, rng_snapshot
        from soup_cli.utils.mlx_embedding_io import save_embedding_encoder
        from soup_cli.utils.seeding import resolve_training_seed

        tcfg = self.config.training
        plan = plan_optimizer(lr=tcfg.lr, optimizer=tcfg.optimizer, scheduler=tcfg.scheduler,
                              warmup_ratio=tcfg.warmup_ratio, weight_decay=tcfg.weight_decay,
                              total_updates=len(self.windows))
        for warning in plan.warnings:
            console.print(warning, markup=False)
        self.optimizer = _clipping_optimizer(build_optimizer(plan), tcfg.max_grad_norm)
        scheduled = set(scheduled_eval_updates(len(self.windows), tcfg.eval_steps)
                        ) if tcfg.eval_steps is not None else set()
        watchdog = _LossWatchdog(tcfg.loss_watchdog_threshold, tcfg.loss_watchdog_patience
                                ) if tcfg.loss_watchdog else None
        history, generations, evaluations = [], [], []
        validation = {}
        stopped, seen_rows, update = False, 0, 0
        started = time.monotonic()
        self.model.train()
        if display is not None:
            display.start(len(self.windows))

        def save() -> None:
            if generations and generations[-1]["completed_updates"] == update:
                return
            contract = {
                "base": self.base, "pooling": tcfg.embedding_pooling,
                "max_length": self.config.data.max_length,
                "lora": tcfg.lora.model_dump(mode="json"), "targets": self.targets,
                "completed_updates": update,
                "training": {**plan.as_metadata(), "effective_loss": self.kind,
                             "seed": resolve_training_seed(tcfg), "data_seed": self.data_seed,
                             "batch_size": self.batch_size,
                             "gradient_accumulation_steps": tcfg.gradient_accumulation_steps,
                             "gradient_checkpointing": bool(tcfg.gradient_checkpointing),
                             "seen_rows": seen_rows},
            }
            random_state = rng_snapshot()
            try:
                generations.append(save_embedding_encoder(self.output, self.model,
                                                           self.tokenizer, contract))
            finally:
                restore_rng(random_state)

        for update, window in enumerate(self.windows, start=1):
            chunks = [[self.train_rows[index] for index in indices] for indices in window["chunks"]]
            loss, gradients = accumulated_gradients(self.model, chunks, self.tokenizer.pad_token_id,
                                                    tcfg, self.kind)
            self.optimizer.update(self.model, gradients)
            # MLX advances the schedule during update(), before applying the
            # gradients, so the rate used for this update is only visible
            # afterwards (#3691).
            applied_lr = float(self.optimizer.learning_rate)
            mx.eval(self.model.parameters(), self.optimizer.state)
            seen_rows += sum(map(len, chunks))
            history.append({"loss": loss})
            logging = update % tcfg.logging_steps == 0 or update == len(self.windows)
            if logging and watchdog is not None:
                stopped = watchdog.observe(loss)
            if self.val_rows and (update in scheduled or stopped
                                  or tcfg.eval_steps is None and window["end_epoch"]):
                validation = evaluate_rows(self.model, self.val_rows, self.validation_groups,
                                           self.tokenizer.pad_token_id, tcfg, self.kind)
                evaluations.append({"update": update, **validation})
            if tcfg.save_steps > 0 and update % tcfg.save_steps == 0:
                save()
            if logging:
                metrics = {"step": update, "epoch": window["epoch"], "loss": loss,
                           "lr": applied_lr,
                           "speed": update / max(time.monotonic() - started, 1e-9)}
                if display is not None:
                    display.update(**metrics)
                else:
                    console.print(f"embedding update {update}/{len(self.windows)}: loss={loss:.6f}")
                if tracker is not None and run_id:
                    tracker.log_metrics(run_id=run_id, kind=ROW_KIND_TRAIN, **metrics)
            if stopped:
                break
        save()
        return {
            **summarize_training_loss(history), **validation, "total_steps": update,
            "train_rows": len(self.train_rows), "seen_rows": seen_rows,
            "contrastive_dropped_rows_per_full_epoch": (
                len(self.train_rows) % self.batch_size if self.kind == "contrastive" else 0
            ),
            "effective_loss": self.kind, "batch_size": self.batch_size,
            "generations": generations, "evaluations": evaluations,
            "stopped_by_watchdog": stopped,
            **({"stop_reason": "loss_watchdog"} if stopped else {}),
            "duration_secs": time.monotonic() - started,
            "duration": f"{time.monotonic() - started:.0f}s", "output_dir": str(self.output),
        }
