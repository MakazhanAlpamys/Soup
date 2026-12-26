"""Optimizer, LR schedule and step arithmetic matching ``transformers.Trainer``.

Every function names the upstream function it mirrors. Checked against
transformers 5.24.1 (``trainer.py``, ``trainer_optimizer.py``,
``trainer_pt_utils.py``, ``optimization.py``, ``training_args.py``).

Unsupported optimizer / scheduler names are refused by name; there is no
fallback.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch
    from torch.optim.lr_scheduler import LambdaLR

# ``TrainingArguments`` defaults (adam_beta1, adam_beta2, adam_epsilon). Soup's
# sft.py never overrides them.
DEFAULT_ADAM_BETAS: tuple[float, float] = (0.9, 0.999)
DEFAULT_ADAM_EPS: float = 1e-8

# Optimizers whose upstream handler is a plain ``torch.optim`` class built from
# ``lr`` (+ Adam betas/eps) only. Everything else Soup allow-lists
# (adafactor, bitsandbytes, lomo, schedule_free, ...) is refused here.
SUPPORTED_OPTIMIZERS: tuple[str, ...] = (
    "adamw_torch",
    "adamw_torch_fused",
    "sgd",
    "adagrad",
    "rmsprop",
)

SUPPORTED_SCHEDULERS: tuple[str, ...] = (
    "linear",
    "cosine",
    "constant",
    "constant_with_warmup",
)

# ``Trainer.get_decay_parameter_names``: a parameter whose dotted name (lower-cased)
# matches any of these gets no weight decay.
_NO_DECAY_NAME_PATTERNS: tuple[str, ...] = (
    r"bias",
    r"layernorm",
    r"rmsnorm",
    r"(?:^|\.)norm(?:$|\.)",
    r"_norm(?:$|\.)",
)


@dataclass(frozen=True)
class StepPlan:
    """Step counts for one run, as ``Trainer.set_initial_training_values`` computes them.

    Attributes:
        batches_per_epoch: micro-batches per epoch (``steps_in_epoch`` upstream).
        accumulation: micro-batches per optimizer step.
        updates_per_epoch: optimizer steps per full epoch.
        total_steps: optimizer steps for the whole run (``max_steps`` upstream);
            the loop stops once this many have been taken.
        num_epochs: epochs the loop iterates over (the last may be cut short by
            ``total_steps``).
        last_window_batches: micro-batches in the last accumulation window of
            each epoch (equal to ``accumulation`` when it divides evenly).
    """

    batches_per_epoch: int
    accumulation: int
    updates_per_epoch: int
    total_steps: int
    num_epochs: int
    last_window_batches: int


def plan_steps(
    num_batches_per_epoch: int,
    accumulation: int,
    epochs: float,
    max_steps: int = -1,
) -> StepPlan:
    """Mirror ``Trainer.set_initial_training_values`` for a sized dataloader.

    ``max_steps > 0`` takes precedence over ``epochs`` (upstream "Case 1");
    otherwise ``total_steps = ceil(epochs * updates_per_epoch)``.
    """
    if num_batches_per_epoch < 1:
        raise ValueError(f"num_batches_per_epoch must be >= 1, got {num_batches_per_epoch}")
    if accumulation < 1:
        raise ValueError(f"accumulation must be >= 1, got {accumulation}")
    if max_steps == 0 or max_steps < -1:
        raise ValueError(f"max_steps must be -1 (unset) or >= 1, got {max_steps}")
    if max_steps < 0 and not epochs > 0:
        raise ValueError(f"epochs must be > 0, got {epochs}")

    updates_per_epoch = max(
        num_batches_per_epoch // accumulation + int(num_batches_per_epoch % accumulation > 0),
        1,
    )
    if max_steps > 0:
        total_steps = max_steps
        num_epochs = total_steps // updates_per_epoch + int(total_steps % updates_per_epoch > 0)
    else:
        total_steps = math.ceil(epochs * updates_per_epoch)
        num_epochs = math.ceil(epochs)

    # ``Trainer._run_epoch``: remainder = steps_in_epoch % accumulation, or a
    # full window when it divides evenly.
    remainder = num_batches_per_epoch % accumulation
    return StepPlan(
        batches_per_epoch=num_batches_per_epoch,
        accumulation=accumulation,
        updates_per_epoch=updates_per_epoch,
        total_steps=total_steps,
        num_epochs=num_epochs,
        last_window_batches=remainder if remainder else accumulation,
    )


def resume_position(step: int, plan: StepPlan) -> tuple[int, int]:
    """``(epoch_index, batches_done)`` of a run resumed after ``step`` updates.

    Mirrors ``Trainer._init_training_state`` with ``ignore_data_skip=False``:
    ``epochs_trained = global_step // num_update_steps_per_epoch`` and
    ``steps_trained_in_current_epoch = (global_step % num_update_steps_per_epoch)
    * gradient_accumulation_steps`` micro-batches.
    """
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise ValueError(f"step={step!r} must be an int >= 0")
    return step // plan.updates_per_epoch, (step % plan.updates_per_epoch) * plan.accumulation


def resolve_warmup_steps(warmup_ratio: float | int | None, num_training_steps: int) -> int:
    """Warmup steps the HF path ends up with for Soup's ``training.warmup_ratio``.

    sft.py passes ``warmup_steps=resolve_trainer_warmup_steps(ratio)`` (a float
    in [0, 1)); ``TrainingArguments.get_warmup_steps`` then returns
    ``int(w) if w >= 1 else math.ceil(num_training_steps * w)``. Since the value
    is always < 1 the ratio branch is the only one reachable.
    """
    from soup_cli.utils.warmup import resolve_trainer_warmup_steps

    if num_training_steps < 0:
        raise ValueError(f"num_training_steps must be >= 0, got {num_training_steps}")
    fraction = resolve_trainer_warmup_steps(warmup_ratio)
    return math.ceil(num_training_steps * fraction)


def decay_parameter_names(model: torch.nn.Module) -> list[str]:
    """Names of parameters that receive weight decay.

    Mirrors ``Trainer.get_decay_parameter_names`` ->
    ``trainer_pt_utils.get_parameter_names(model, [nn.LayerNorm], patterns)``:
    excluded are parameters inside an ``nn.LayerNorm`` module and parameters
    whose name matches ``_NO_DECAY_NAME_PATTERNS``.
    """
    from torch import nn

    patterns = [re.compile(pattern) for pattern in _NO_DECAY_NAME_PATTERNS]

    def walk(module: nn.Module) -> list[str]:
        result: list[str] = []
        for child_name, child in module.named_children():
            if isinstance(child, nn.LayerNorm):
                continue
            for name in walk(child):
                full = f"{child_name}.{name}"
                if not any(pattern.search(full.lower()) for pattern in patterns):
                    result.append(full)
        result += [
            key
            for key in module._parameters
            if not any(pattern.search(key.lower()) for pattern in patterns)
        ]
        return result

    return walk(model)


def build_param_groups(model: torch.nn.Module, weight_decay: float) -> list[dict]:
    """The two parameter groups ``Trainer.create_optimizer`` builds, in its order.

    Group 0: trainable decay parameters with ``weight_decay``. Group 1: the
    remaining trainable parameters with ``weight_decay=0.0``. Both follow
    ``model.named_parameters()`` order. Group 1 is kept even when empty (the
    usual LoRA case), so ``optimizer.state_dict()`` has the same shape.
    """
    decay = set(decay_parameter_names(model))
    named = [(name, param) for name, param in model.named_parameters() if param.requires_grad]
    return [
        {"params": [p for n, p in named if n in decay], "weight_decay": weight_decay},
        {"params": [p for n, p in named if n not in decay], "weight_decay": 0.0},
    ]


def build_optimizer(
    model: torch.nn.Module,
    *,
    name: str,
    lr: float,
    weight_decay: float,
    betas: tuple[float, float] = DEFAULT_ADAM_BETAS,
    eps: float = DEFAULT_ADAM_EPS,
) -> torch.optim.Optimizer:
    """Build the optimizer ``Trainer.create_optimizer`` builds for ``optim=name``.

    Mirrors ``trainer_optimizer._OPTIMIZER_HANDLERS`` with no ``optim_args``:
    ``adamw_torch`` -> ``AdamW(groups, lr, betas, eps)``; ``adamw_torch_fused``
    adds ``fused=True``; ``sgd`` / ``adagrad`` / ``rmsprop`` get ``lr`` only
    (``betas`` / ``eps`` are not forwarded, as upstream). ``foreach`` is never
    set, so torch's own default applies.
    """
    import torch

    groups = build_param_groups(model, weight_decay)
    if name in ("adamw_torch", "adamw_torch_fused"):
        kwargs: dict = {"lr": lr, "betas": (betas[0], betas[1]), "eps": eps}
        if name == "adamw_torch_fused":
            kwargs["fused"] = True
        return torch.optim.AdamW(groups, **kwargs)
    if name == "sgd":
        return torch.optim.SGD(groups, lr=lr)
    if name == "adagrad":
        return torch.optim.Adagrad(groups, lr=lr)
    if name == "rmsprop":
        return torch.optim.RMSprop(groups, lr=lr)
    raise ValueError(
        f"optimizer {name!r} is not supported by the native trainer; "
        f"supported: {', '.join(SUPPORTED_OPTIMIZERS)}"
    )


def _constant_lambda(_current_step: int) -> float:
    # optimization._get_constant_lambda
    return 1


def _constant_with_warmup_lambda(current_step: int, *, num_warmup_steps: int) -> float:
    # optimization._get_constant_schedule_with_warmup_lr_lambda
    if current_step < num_warmup_steps:
        return float(current_step) / float(max(1.0, num_warmup_steps))
    return 1.0


def _linear_lambda(current_step: int, *, num_warmup_steps: int, num_training_steps: int) -> float:
    # optimization._get_linear_schedule_with_warmup_lr_lambda
    if current_step < num_warmup_steps:
        return float(current_step) / float(max(1, num_warmup_steps))
    return max(
        0.0,
        float(num_training_steps - current_step)
        / float(max(1, num_training_steps - num_warmup_steps)),
    )


def _cosine_lambda(current_step: int, *, num_warmup_steps: int, num_training_steps: int) -> float:
    # optimization._get_cosine_schedule_with_warmup_lr_lambda with num_cycles=0.5.
    # Upstream defines that name twice; the later definition (the one with
    # ``min_lr_rate``, default 0.0) is what ``get_cosine_schedule_with_warmup``
    # resolves at call time, so its arithmetic is reproduced step for step.
    num_cycles = 0.5
    min_lr_rate = 0.0
    if current_step < num_warmup_steps:
        return float(current_step) / float(max(1, num_warmup_steps))
    progress = float(current_step - num_warmup_steps) / float(
        max(1, num_training_steps - num_warmup_steps)
    )
    factor = 0.5 * (1.0 + math.cos(math.pi * float(num_cycles) * 2.0 * progress))
    factor = factor * (1 - min_lr_rate) + min_lr_rate
    return max(0, factor)


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    name: str,
    num_warmup_steps: int,
    num_training_steps: int,
) -> LambdaLR:
    """Build the ``LambdaLR`` that ``optimization.get_scheduler`` returns for ``name``.

    ``constant`` ignores both step counts and ``constant_with_warmup`` ignores
    ``num_training_steps``, as upstream. Step it once per optimizer step.
    """
    from torch.optim.lr_scheduler import LambdaLR

    if name == "linear":
        fn = partial(
            _linear_lambda,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps,
        )
    elif name == "cosine":
        fn = partial(
            _cosine_lambda,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps,
        )
    elif name == "constant":
        fn = _constant_lambda
    elif name == "constant_with_warmup":
        fn = partial(_constant_with_warmup_lambda, num_warmup_steps=num_warmup_steps)
    else:
        raise ValueError(
            f"scheduler {name!r} is not supported by the native trainer; "
            f"supported: {', '.join(SUPPORTED_SCHEDULERS)}"
        )
    return LambdaLR(optimizer, fn)
