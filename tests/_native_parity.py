"""Record what the Hugging Face SFT path does, for the native-loop parity tests (#3520).

``record_reference`` trains a tiny LoRA through Soup's real ``SFTTrainerWrapper``
(TRL ``SFTTrainer`` on ``transformers.Trainer``) and writes down, per optimizer
step, the loss, the gradient norm before clipping, the learning rate and the
label-token count, plus every batch the model saw and the adapter before and
after. ``build_fresh_model`` runs the same setup without training, so a test can
train the same model with ``soup_cli.trainer.native`` and compare.

Not a test module. With ``device="cpu"`` the accelerators are hidden for the
duration of the call: the wrapper's ``device`` only decides where the model is
loaded, ``TrainingArguments`` picks its own device.
"""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
from dataclasses import dataclass
from typing import Any, Iterator
from unittest import mock

_WORDS = (
    "amber", "birch", "cobalt", "delta", "ember", "fjord", "garnet", "harbor",
    "indigo", "juniper", "kelp", "lagoon", "maple", "nectar", "onyx", "prairie",
)


@dataclass
class HFStep:
    """One optimizer step of the Hugging Face run."""

    step: int  # 1-based global step
    loss: float  # float32 sum of the window's micro-batch losses
    grad_norm: float  # before clipping
    clipped: bool
    lr: float  # learning rate the update used
    num_batches: int  # micro-batches in the accumulation window
    num_items: int  # label tokens the window's loss was divided by
    epoch: float  # ``TrainerState.epoch`` after the step


@dataclass
class HFTrace:
    """Everything recorded from one Hugging Face run."""

    steps: list[HFStep]
    batches: list[dict[str, Any]]  # micro-batches in training order, CPU tensors
    initial: dict[str, Any]  # trainable tensors before training
    final: dict[str, Any]  # trainable tensors after training
    hparams: dict[str, Any]  # what the Trainer resolved (device, step counts, optimizer)


@dataclass
class Fresh:
    """A model set up by the real Soup path, not trained."""

    model: Any
    tokenizer: Any
    train_dataset: Any  # tokenized rows as the Trainer holds them
    config: Any  # the ``SoupConfig``
    _wrapper: Any = None
    _tmp: Any = None

    def close(self) -> None:
        """Close the rewind log and remove the scratch directory."""
        log = getattr(self._wrapper, "_rewind_log", None)
        if log is not None:
            with contextlib.suppress(Exception):
                log.close()
        if self._tmp is not None:
            self._tmp.cleanup()
            self._tmp = None


def parity_rows(n: int = 13) -> list[dict[str, Any]]:
    """``n`` distinct chat rows whose answers are 1 to 7 words long."""
    rows = []
    for i in range(n):
        count = 1 + (i * 5) % 7
        user = f"message {i} is {'spam' if i % 2 else 'ham'}"
        assistant = " ".join(_WORDS[(i + j) % len(_WORDS)] for j in range(count))
        rows.append(
            {
                "messages": [
                    {"role": "user", "content": user},
                    {"role": "assistant", "content": assistant},
                ]
            }
        )
    return rows


def build_config(
    *,
    base_model: str,
    train_path: str,
    output_dir: str,
    lora_dropout: float = 0.0,
    gradient_accumulation_steps: int = 3,
    batch_size: int = 2,
    epochs: int = 3,
    lr: float = 2e-2,
    seed: int = 1234,
    data_seed: int | None = None,
    max_grad_norm: float = 0.12,
    warmup_ratio: float = 0.3,
    weight_decay: float = 0.01,
    max_length: int = 128,
    extra_training: dict[str, Any] | None = None,
    extra_data: dict[str, Any] | None = None,
) -> Any:
    """The ``SoupConfig`` of a text SFT LoRA run (r=4, alpha=8, q_proj and v_proj)."""
    from soup_cli.config.schema import SoupConfig

    training: dict[str, Any] = {
        "epochs": epochs,
        "lr": lr,
        "batch_size": batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "warmup_ratio": warmup_ratio,
        "weight_decay": weight_decay,
        "max_grad_norm": max_grad_norm,
        "seed": seed,
        "data_seed": data_seed,
        "quantization": "none",
        "logging_steps": 1,
        "save_strategy": "no",
        "lora": {
            "r": 4,
            "alpha": 8,
            "dropout": lora_dropout,
            "target_modules": ["q_proj", "v_proj"],
        },
        **(extra_training or {}),
    }
    data: dict[str, Any] = {
        "train": train_path,
        "format": "chatml",
        "chat_template": "chatml",
        "val_split": 0.0,
        "max_length": max_length,
        **(extra_data or {}),
    }
    return SoupConfig.model_validate(
        {
            "base": base_model,
            "task": "sft",
            "backend": "transformers",
            "data": data,
            "training": training,
            "output": output_dir,
        }
    )


@contextlib.contextmanager
def _environment(device: str, autocast: bool = True) -> Iterator[None]:
    """No network, and for ``device="cpu"`` no CUDA and no MPS, while the block runs.

    ``autocast=False`` turns the wrapper's mixed precision off, which the Soup config
    cannot: on a CUDA card the SFT path always picks bf16 (or fp16), so a float32 run
    on the GPU exists only here.
    """
    import torch

    env = {"HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE", "1")}
    with contextlib.ExitStack() as stack:
        if not autocast:
            from soup_cli.trainer.sft import SFTTrainerWrapper

            stack.enter_context(
                mock.patch.object(
                    SFTTrainerWrapper,
                    "_resolve_mixed_precision",
                    lambda self, tcfg, base_model: (False, False),
                )
            )
        if device == "cpu":
            env["ACCELERATE_USE_CPU"] = "true"
            no = lambda: False  # noqa: E731
            stack.enter_context(mock.patch.object(torch.cuda, "is_available", no))
            stack.enter_context(mock.patch.object(torch.cuda, "device_count", lambda: 0))
            stack.enter_context(mock.patch.object(torch.backends.mps, "is_available", no))
            stack.enter_context(mock.patch.object(torch.mps, "is_available", no))
            stack.enter_context(
                mock.patch("transformers.training_args.is_torch_mps_available", no)
            )
        stack.enter_context(mock.patch.dict(os.environ, env))
        yield


def _setup(
    *, base_model: str, rows: list[dict[str, Any]], device: str, tmp_dir: str, **config_kwargs: Any
) -> tuple[Any, Any]:
    """Write the rows, build the config and run ``SFTTrainerWrapper.setup``."""
    from soup_cli.data.loader import load_dataset
    from soup_cli.trainer.sft import SFTTrainerWrapper

    os.makedirs(tmp_dir, exist_ok=True)
    train_path = os.path.join(tmp_dir, "train.jsonl")
    with open(train_path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    config = build_config(
        base_model=base_model,
        train_path=train_path,
        output_dir=os.path.join(tmp_dir, "output"),
        **config_kwargs,
    )
    wrapper = SFTTrainerWrapper(config, device=device)
    wrapper.setup(load_dataset(config.data))
    return config, wrapper


def trainable_state(model: Any) -> dict[str, Any]:
    """Detached CPU copies of every parameter that requires grad, by name."""
    return {
        name: param.detach().clone().cpu()
        for name, param in model.named_parameters()
        if param.requires_grad
    }


def _float32_sum(values: list[float]) -> float:
    """Add ``values`` in order in float32, as the Trainer accumulates its loss."""
    import torch

    total = torch.tensor(0.0, dtype=torch.float32)
    for value in values:
        total += torch.tensor(value, dtype=torch.float32)
    return float(total)


class _Recorder:
    """Hooks a built trainer and collects the batches and the steps."""

    def __init__(self, trainer: Any) -> None:
        self.trainer = trainer
        self.batches: list[dict[str, Any]] = []
        self.steps: list[HFStep] = []
        self.optimizer: dict[str, Any] = {}
        self._losses: list[float] = []
        self._items = 0
        self._norm = 0.0
        self._lr = 0.0

    def install(self) -> None:
        import torch
        from transformers import TrainerCallback

        recorder, trainer = self, self.trainer
        training_step = trainer.training_step
        clip = trainer.accelerator.clip_grad_norm_

        def recording_training_step(model: Any, inputs: Any, num_items_in_batch: Any = None):
            # Recorded here and not at the collator: evaluation batches pass through
            # the same collator.
            recorder.batches.append(
                {k: v.detach().clone().cpu() for k, v in inputs.items() if torch.is_tensor(v)}
            )
            loss = training_step(model, inputs, num_items_in_batch)
            recorder._losses.append(float(loss.detach().float().cpu()))
            recorder._items = int(num_items_in_batch)
            return loss

        def recording_clip(parameters: Any, max_norm: Any, norm_type: Any = 2):
            norm = clip(parameters, max_norm, norm_type)
            recorder._norm = float(norm)
            return norm

        class _Callback(TrainerCallback):
            def on_train_begin(self, args, state, control, **kwargs):
                recorder._on_train_begin(kwargs["optimizer"], kwargs["train_dataloader"])

            def on_pre_optimizer_step(self, args, state, control, **kwargs):
                recorder._lr = float(kwargs["optimizer"].param_groups[0]["lr"])

            def on_step_end(self, args, state, control, **kwargs):
                recorder._on_step_end(state)

        trainer.training_step = recording_training_step
        trainer.accelerator.clip_grad_norm_ = recording_clip
        trainer.add_callback(_Callback())

    def _on_train_begin(self, optimizer: Any, dataloader: Any) -> None:
        inner = getattr(optimizer, "optimizer", optimizer)  # under accelerate's wrapper
        names = {id(param): name for name, param in self.trainer.model.named_parameters()}
        self.optimizer = {
            "optimizer_class": type(inner).__name__,
            "optimizer_defaults": dict(inner.defaults),
            "param_groups": [
                {
                    "weight_decay": group["weight_decay"],
                    "names": [names[id(param)] for param in group["params"]],
                }
                for group in inner.param_groups
            ],
            "micro_batches_per_epoch": len(dataloader),
        }

    def _on_step_end(self, state: Any) -> None:
        self.steps.append(
            HFStep(
                step=int(state.global_step),
                loss=_float32_sum(self._losses),
                grad_norm=self._norm,
                clipped=self._norm > float(self.trainer.args.max_grad_norm),
                lr=self._lr,
                num_batches=len(self._losses),
                num_items=self._items,
                epoch=float(state.epoch),
            )
        )
        self._losses = []

    def hparams(self) -> dict[str, Any]:
        trainer = self.trainer
        args = trainer.args
        total_steps = int(trainer.state.max_steps)
        return {
            **self.optimizer,
            "device": str(args.device),
            "n_gpu": int(args.n_gpu),
            "bf16": bool(args.bf16),
            "fp16": bool(args.fp16),
            "model_dtype": str(trainer.model.dtype),
            "train_batch_size": int(trainer._train_batch_size),
            "num_training_steps": total_steps,
            "num_warmup_steps": int(args.get_warmup_steps(total_steps)),
            "train_sampling_strategy": str(args.train_sampling_strategy),
            "has_eval": any("eval_loss" in entry for entry in trainer.state.log_history),
            "linear_4bit_layers": sum(
                type(module).__name__ == "Linear4bit" for module in trainer.model.modules()
            ),
        }


def record_reference(
    *,
    base_model: str,
    rows: list[dict[str, Any]],
    device: str = "cpu",
    max_steps: int | None = None,
    autocast: bool = True,
    work_dir: str | None = None,
    resume_from_checkpoint: str | None = None,
    **config_kwargs: Any,
) -> HFTrace:
    """Train ``rows`` through the Hugging Face path and return what it did.

    ``config_kwargs`` are :func:`build_config`'s. ``max_steps`` is set on the built
    trainer's arguments, since the Soup config has no such key.

    ``work_dir`` keeps the run's files (checkpoints land in ``<work_dir>/output``)
    instead of a scratch directory removed on return. ``resume_from_checkpoint`` is
    handed to ``SFTTrainerWrapper.train``; the trace then holds the resumed steps only,
    and ``initial`` is the adapter before the checkpoint was loaded.
    """
    with contextlib.ExitStack() as stack:
        if work_dir is None:
            work_dir = stack.enter_context(
                tempfile.TemporaryDirectory(
                    prefix="soup-native-parity-", ignore_cleanup_errors=True
                )
            )
        stack.enter_context(_environment(device, autocast))
        _config, wrapper = _setup(
            base_model=base_model, rows=rows, device=device, tmp_dir=work_dir, **config_kwargs
        )
        trainer = wrapper.trainer
        if max_steps is not None:
            trainer.args.max_steps = max_steps
        initial = trainable_state(trainer.model)
        recorder = _Recorder(trainer)
        recorder.install()
        wrapper.train(resume_from_checkpoint=resume_from_checkpoint)
        return HFTrace(
            steps=recorder.steps,
            batches=recorder.batches,
            initial=initial,
            final=trainable_state(trainer.model),
            hparams=recorder.hparams(),
        )


def build_fresh_model(
    *,
    base_model: str,
    rows: list[dict[str, Any]],
    device: str = "cpu",
    autocast: bool = True,
    work_dir: str | None = None,
    **config_kwargs: Any,
) -> Fresh:
    """The setup of :func:`record_reference` without the training. Call ``.close()`` after.

    ``work_dir`` is used, and kept, instead of a scratch directory; ``config.output`` is
    ``<work_dir>/output``.
    """
    tmp = None
    if work_dir is None:
        tmp = tempfile.TemporaryDirectory(
            prefix="soup-native-parity-", ignore_cleanup_errors=True
        )
        work_dir = tmp.name
    try:
        with _environment(device, autocast):
            config, wrapper = _setup(
                base_model=base_model, rows=rows, device=device, tmp_dir=work_dir, **config_kwargs
            )
    except BaseException:
        if tmp is not None:
            tmp.cleanup()
        raise
    trainer = wrapper.trainer
    return Fresh(
        model=trainer.model,
        tokenizer=wrapper.tokenizer,
        train_dataset=trainer.train_dataset,
        config=config,
        _wrapper=wrapper,
        _tmp=tmp,
    )
