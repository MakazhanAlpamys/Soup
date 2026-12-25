"""MLX backend trainer registry — routes task → MLX trainer class.

All trainer imports are deferred to function bodies so the MLX classes don't
load on non-Apple Silicon machines during CLI startup (project convention:
lazy heavy imports).
"""

from __future__ import annotations


class _MLXRegistry(dict):
    """Dict-like registry that lazy-imports MLX trainer classes."""

    def _resolve(self, task: str):
        if task == "sft":
            from soup_cli.trainer.mlx_sft import MLXSFTTrainerWrapper

            return MLXSFTTrainerWrapper
        if task == "dpo":
            from soup_cli.trainer.mlx_dpo import MLXDPOTrainerWrapper

            return MLXDPOTrainerWrapper
        if task == "orpo":
            from soup_cli.trainer.mlx_orpo import MLXORPOTrainerWrapper

            return MLXORPOTrainerWrapper
        if task == "simpo":
            from soup_cli.trainer.mlx_simpo import MLXSimPOTrainerWrapper

            return MLXSimPOTrainerWrapper
        if task == "kto":
            from soup_cli.trainer.mlx_kto import MLXKTOTrainerWrapper

            return MLXKTOTrainerWrapper
        if task == "grpo":
            from soup_cli.trainer.mlx_grpo import MLXGRPOTrainerWrapper

            return MLXGRPOTrainerWrapper
        if task == "distill":
            from soup_cli.trainer.mlx_distill import MLXDistillTrainerWrapper

            return MLXDistillTrainerWrapper
        if task == "embedding":
            from soup_cli.trainer.mlx_embedding import MLXEmbeddingTrainerWrapper

            return MLXEmbeddingTrainerWrapper
        if task == "reward_model":
            from soup_cli.trainer.mlx_reward_model import MLXRewardModelTrainerWrapper

            return MLXRewardModelTrainerWrapper
        raise KeyError(task)

    def __contains__(self, key: object) -> bool:
        return key in self.keys()

    def __getitem__(self, key: str):
        return self._resolve(key)

    def keys(self):  # noqa: D401
        return (
            "sft", "dpo", "orpo", "simpo", "kto", "grpo", "embedding", "reward_model", "distill",
        )


MLX_TRAINER_REGISTRY: _MLXRegistry = _MLXRegistry()


def get_mlx_trainer(task: str):
    """Return the MLX trainer class for a task, or raise ValueError."""
    try:
        return MLX_TRAINER_REGISTRY[task]
    except KeyError as exc:
        supported = ", ".join(MLX_TRAINER_REGISTRY.keys())
        raise ValueError(
            f"MLX backend does not support task '{task}'. "
            f"Supported: {supported}. Use backend=transformers for full task coverage."
        ) from exc


def resolve_trainer(cfg, trainer_kwargs: dict | None = None):
    """Backend-first trainer resolution used by the train CLI.

    Returns ``(trainer_cls, kwargs)`` — ``trainer_cls`` is the MLX trainer
    class when ``cfg.backend == "mlx"`` (raising ValueError for unsupported
    tasks, resolving scalar preference aliases), or ``None`` so the caller
    falls through to the transformers task chain. ``trainer_kwargs`` are
    forwarded unchanged in both cases.
    """
    kwargs = dict(trainer_kwargs or {})
    if getattr(cfg, "backend", None) == "mlx":
        from soup_cli.config.schema import (
            refuse_mlx_sft_vision_modality,
            resolve_mlx_task,
        )

        loss = getattr(getattr(cfg, "training", None), "preference_loss", None)
        task = resolve_mlx_task(cfg.task, loss)
        refuse_mlx_sft_vision_modality("mlx", task, getattr(cfg, "modality", None))
        return get_mlx_trainer(task), kwargs
    return None, kwargs
