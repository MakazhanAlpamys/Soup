# Optimizer observer

Save this as `sitecustomize.py` in the directory added to `PYTHONPATH`. The probe writes one JSONL stream per rank and bypasses Soup's guard only when `SOUP359_GUARD=off`.

```python
"""Opt-in observations for the isolated Soup #359 run, one file per CUDA rank."""

import functools
import inspect
import json
import os
from pathlib import Path


def install(evidence_dir, rank):
    from soup_cli.utils import deepspeed as soup_ds

    output = Path(evidence_dir) / f"optimizer-rank-{rank}.jsonl"
    guard_off = os.environ.get("SOUP359_GUARD") == "off"
    attach_guard = soup_ds.attach_empty_param_group_guard

    def emit(event, **details):
        with output.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"event": event, "local_rank": rank, **details}) + "\n")

    def layout(optimizer):
        groups = getattr(optimizer, "param_groups", None)
        if groups is None:
            return None
        return {
            "type": type(optimizer).__name__,
            "tensor_counts": [len(group.get("params", ())) for group in groups],
        }

    @functools.wraps(attach_guard)
    def attach_and_observe(trainer):
        import torch
        from transformers import TrainerCallback

        if getattr(trainer, "_soup359_probe", False):
            return False
        trainer_name = type(trainer).__name__
        if guard_off and "DPOTrainer" not in trainer_name:
            raise RuntimeError(f"#359 guard-off is limited to DPO, got {trainer_name}")

        original_optimizer = trainer.create_optimizer
        original_scheduler = trainer.create_scheduler
        scheduler_signature = inspect.signature(original_scheduler)

        @functools.wraps(original_optimizer)
        def create_optimizer(*args, **kwargs):
            result = original_optimizer(*args, **kwargs)
            emit("raw_optimizer", groups=layout(result))
            return result

        @functools.wraps(original_scheduler)
        def create_scheduler(*args, **kwargs):
            bound = scheduler_signature.bind(*args, **kwargs)
            optimizer = bound.arguments.get("optimizer")
            if optimizer is None:
                optimizer = trainer.optimizer
            emit("before_scheduler", groups=layout(optimizer))
            scheduler = original_scheduler(*args, **kwargs)
            emit(
                "after_scheduler",
                scheduler=type(scheduler).__name__,
                base_lrs=list(getattr(scheduler, "base_lrs", [])),
                groups=layout(getattr(scheduler, "optimizer", None)),
            )
            return scheduler

        trainer.create_optimizer = create_optimizer
        trainer.create_scheduler = create_scheduler
        attached = False if guard_off else attach_guard(trainer)
        emit("guard", requested=not guard_off, attached=attached, trainer=trainer_name)

        # Patch the class in this experiment process only. Saving a step wrapper
        # on the scheduler instance itself would change its serialized state.
        scheduler_class = torch.optim.lr_scheduler.LambdaLR
        original_step = scheduler_class.step

        @functools.wraps(original_step)
        def observe_step(scheduler, *args, **kwargs):
            if getattr(scheduler, "_step_count", None) != 1:
                return original_step(scheduler, *args, **kwargs)
            emit(
                "first_scheduler_step",
                base_lrs=list(scheduler.base_lrs),
                groups=layout(scheduler.optimizer),
            )
            try:
                result = original_step(scheduler, *args, **kwargs)
            except Exception as exc:
                emit("scheduler_error", kind=type(exc).__name__, message=str(exc))
                raise
            emit("first_scheduler_step_done", lrs=list(scheduler.get_last_lr()))
            return result

        scheduler_class.step = observe_step

        class EvidenceCallback(TrainerCallback):
            def on_train_begin(self, args, state, control, **kwargs):
                engine = trainer.model_wrapped
                stage_fn = getattr(engine, "zero_optimization_stage", None)
                emit(
                    "train_begin",
                    world_size=args.world_size,
                    device=str(args.device),
                    distributed_type=str(trainer.accelerator.distributed_type),
                    engine=type(engine).__name__,
                    stage=int(stage_fn()) if callable(stage_fn) else None,
                    groups=layout(getattr(engine, "optimizer", None)),
                )

            def on_train_end(self, args, state, control, **kwargs):
                emit("train_end", global_step=state.global_step)

        trainer.add_callback(EvidenceCallback())
        trainer._soup359_probe = True
        return attached

    soup_ds.attach_empty_param_group_guard = attach_and_observe
    emit("probe_loaded")


directory = os.environ.get("SOUP359_EVIDENCE_DIR")
local_rank = os.environ.get("LOCAL_RANK")
if directory and local_rank in {"0", "1"}:
    install(directory, local_rank)
```
