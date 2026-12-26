"""Checkpoints of the native loop in the Hugging Face ``checkpoint-N`` layout (#3520).

A checkpoint is ``<output_dir>/checkpoint-<global_step>/`` holding what
``transformers.Trainer._save_checkpoint`` writes for a PEFT model in one process
(transformers 5.24.1, peft 0.22.0, accelerate 1.16.0), minus ``training_args.bin``:

* the adapter (``model.save_pretrained``) and, when given, the tokenizer files;
* ``optimizer.pt``, ``scheduler.pt``: the two ``state_dict()`` objects (``torch.save``);
* ``rng_state.pth``: ``python``, ``numpy``, ``cpu`` and, when CUDA is available, ``cuda``;
* ``trainer_state.json``: a ``TrainerState`` that ``TrainerState.load_from_json`` loads;

plus ``native_state.json``, a Soup-owned sidecar with what a resume checks the data
position against and the logging sum not yet written to ``log_history``. An HF-written
checkpoint has no sidecar; it can still be resumed, without those checks.

A resume needs every one of those files. A checkpoint missing one is refused by name,
never continued with fresh optimizer, scheduler or RNG state, and only LoRA / QLoRA
adapter checkpoints are accepted.

``read_checkpoint`` -> ``load_adapter`` -> build optimizer and scheduler ->
``restore_optimizer_and_scheduler`` -> ``resume_point`` -> ``loop.run_training(resume=...)``,
with a :class:`NativeCheckpointer` (``resumed_from=`` the same state) to keep saving.

Nothing here imports ``torch``, ``transformers`` or ``peft`` at module import time.
"""

from __future__ import annotations

import copy
import json
import math
import os
import re
import shutil
import tempfile
import warnings
from dataclasses import dataclass
from typing import Any

from soup_cli.trainer.native.contract import ResumePoint, StepRecord
from soup_cli.trainer.native.optim import StepPlan, resume_position
from soup_cli.trainer.save_args import SAVE_TOTAL_LIMIT

#: ``trainer_utils.PREFIX_CHECKPOINT_DIR`` and ``_re_checkpoint``.
CHECKPOINT_PREFIX = "checkpoint"
_CHECKPOINT_NAME = re.compile(r"\Acheckpoint-([0-9]+)\Z")

OPTIMIZER_NAME = "optimizer.pt"
SCHEDULER_NAME = "scheduler.pt"
RNG_STATE_NAME = "rng_state.pth"
TRAINER_STATE_NAME = "trainer_state.json"
NATIVE_STATE_NAME = "native_state.json"
ADAPTER_CONFIG_NAME = "adapter_config.json"
#: PEFT's ``SAFETENSORS_WEIGHTS_NAME`` / ``WEIGHTS_NAME``, in the order PEFT prefers them.
ADAPTER_WEIGHTS_NAMES: tuple[str, ...] = ("adapter_model.safetensors", "adapter_model.bin")
#: Full-model weights ``Trainer._load_from_checkpoint`` would load instead of an adapter.
FULL_WEIGHTS_NAMES: tuple[str, ...] = (
    "model.safetensors",
    "pytorch_model.bin",
    "model.safetensors.index.json",
    "pytorch_model.bin.index.json",
)

NATIVE_STATE_FORMAT = 1
SAVE_STRATEGIES: tuple[str, ...] = ("steps", "epoch", "no")

#: ``TrainingArguments`` defaults that end up in ``trainer_state.json`` when Soup does
#: not set them: ``eval_steps`` (no evaluation) and ``save_steps`` (strategy ``epoch``
#: or ``no``, where ``save_kwargs`` passes none).
_DEFAULT_EVAL_STEPS = 500
_DEFAULT_SAVE_STEPS = 500

#: Adapter settings that change what the adapter computes. A checkpoint whose
#: ``adapter_config.json`` disagrees with the model on one of them is refused.
_ADAPTER_SETTINGS: tuple[str, ...] = (
    "peft_type",
    "r",
    "lora_alpha",
    "lora_dropout",
    "use_rslora",
    "use_dora",
    "bias",
    "fan_in_fan_out",
    "target_modules",
)


@dataclass(frozen=True)
class DataOrder:
    """What fixes the row order of the run, beyond the step plan. Recorded in a checkpoint.

    ``None`` means "not given"; a resume compares every field exactly, ``None`` included.
    """

    num_rows: int | None = None
    seed: int | None = None
    data_seed: int | None = None
    sampling: str | None = None

    def __post_init__(self) -> None:
        for name in ("num_rows", "seed", "data_seed"):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
                raise ValueError(f"{name}={value!r} must be an int or None")
        if self.sampling is not None and not isinstance(self.sampling, str):
            raise ValueError(f"sampling={self.sampling!r} must be a str or None")


@dataclass(frozen=True)
class CheckpointState:
    """A checkpoint directory, read and checked by :func:`read_checkpoint`."""

    path: str
    global_step: int
    #: The parsed ``trainer_state.json``.
    trainer_state: dict[str, Any]
    #: The parsed ``native_state.json``; ``None`` for a checkpoint the HF path wrote.
    native_state: dict[str, Any] | None
    adapter_config: dict[str, Any]
    #: File name of the adapter weights inside ``path``.
    adapter_weights: str
    optimizer_state: dict[str, Any]
    scheduler_state: dict[str, Any]
    rng_state: dict[str, Any]


def _is_count(value: Any, minimum: int = 0) -> bool:
    return not isinstance(value, bool) and isinstance(value, int) and value >= minimum


def _refuse(path: str, message: str) -> ValueError:
    return ValueError(f"checkpoint {path}: {message}")


def _torch_load(path: str, *, numpy_globals: bool = False) -> Any:
    """``torch.load(path, map_location="cpu", weights_only=True)``.

    ``numpy_globals`` allow-lists exactly what ``transformers.trainer_pt_utils.safe_globals``
    allows for the numpy RNG state in ``rng_state.pth``.
    """
    import torch

    if not numpy_globals:
        return torch.load(path, map_location="cpu", weights_only=True)
    import numpy as np

    np_core = np._core if hasattr(np, "_core") else np.core
    allowlist = [np_core.multiarray._reconstruct, np.ndarray, np.dtype, type(np.dtype(np.uint32))]
    with torch.serialization.safe_globals(allowlist):
        return torch.load(path, map_location="cpu", weights_only=True)


def _read_json(path: str, name: str) -> dict[str, Any]:
    try:
        with open(os.path.join(path, name), encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError) as exc:
        raise _refuse(path, f"{name} is unreadable: {exc}") from exc
    if not isinstance(data, dict):
        raise _refuse(path, f"{name} does not hold a JSON object")
    return data


def _load(path: str, name: str, *, numpy_globals: bool = False) -> Any:
    try:
        return _torch_load(os.path.join(path, name), numpy_globals=numpy_globals)
    except Exception as exc:  # any failure to read it means it is unreadable
        raise _refuse(path, f"{name} is unreadable: {exc}") from exc


def _check_adapter_weights(path: str, name: str) -> None:
    file = os.path.join(path, name)
    try:
        if name.endswith(".safetensors"):
            from safetensors import safe_open

            with safe_open(file, framework="pt") as handle:
                keys = list(handle.keys())
        else:
            keys = list(_torch_load(file))
    except Exception as exc:  # any failure to read it means it is unreadable
        raise _refuse(path, f"{name} is unreadable: {exc}") from exc
    if not keys:
        raise _refuse(path, f"{name} holds no tensor")


def _check_native_state(path: str, native: dict[str, Any]) -> None:
    if native.get("format") != NATIVE_STATE_FORMAT:
        raise _refuse(
            path,
            f"{NATIVE_STATE_NAME} has format {native.get('format')!r}; this version reads "
            f"format {NATIVE_STATE_FORMAT} only",
        )
    data = native.get("data")
    if not isinstance(data, dict):
        raise _refuse(path, f"{NATIVE_STATE_NAME} has no 'data' object")
    pending = native.get("pending_loss")
    if isinstance(pending, bool) or not isinstance(pending, (int, float)):
        raise _refuse(path, f"{NATIVE_STATE_NAME} has no numeric 'pending_loss'")
    if not _is_count(native.get("last_logged_step")):
        raise _refuse(path, f"{NATIVE_STATE_NAME} has no 'last_logged_step' >= 0")


def read_checkpoint(path: str) -> CheckpointState:
    """Read and check a ``checkpoint-N`` directory written by this module or by ``Trainer``.

    Refused, naming the checkpoint and the file: a missing or unreadable adapter
    (``adapter_model.safetensors`` / ``.bin``), ``adapter_config.json``,
    ``optimizer.pt``, ``scheduler.pt``, ``rng_state.pth`` or ``trainer_state.json``;
    full-model weights (outside the LoRA / QLoRA scope of the native loop); adapters in
    sub-directories (several adapters, which ``Trainer._load_from_checkpoint`` loads one
    by one); a ``native_state.json`` of an unknown format; a directory named
    ``checkpoint-N`` whose ``global_step`` is not ``N``. There is no model-only resume.
    """
    if not isinstance(path, (str, os.PathLike)):
        raise ValueError(f"checkpoint path must be a str or os.PathLike, got {path!r}")
    path = os.fspath(path)
    if not os.path.isdir(path):
        raise ValueError(f"checkpoint {path} is not a directory")

    full = [name for name in FULL_WEIGHTS_NAMES if os.path.isfile(os.path.join(path, name))]
    if full:
        raise _refuse(
            path,
            f"holds full-model weights ({', '.join(full)}); the native trainer resumes "
            "LoRA / QLoRA adapter checkpoints only",
        )
    subdirs = sorted(
        entry
        for entry in os.listdir(path)
        if os.path.isdir(os.path.join(path, entry))
        and any(os.path.isfile(os.path.join(path, entry, name)) for name in ADAPTER_WEIGHTS_NAMES)
    )
    if subdirs:
        raise _refuse(
            path,
            f"holds adapters in sub-directories ({', '.join(subdirs)}); the native trainer "
            "resumes a single adapter saved at the checkpoint root only",
        )

    weights = next(
        (name for name in ADAPTER_WEIGHTS_NAMES if os.path.isfile(os.path.join(path, name))), None
    )
    required = [ADAPTER_CONFIG_NAME, OPTIMIZER_NAME, SCHEDULER_NAME, RNG_STATE_NAME]
    required.append(TRAINER_STATE_NAME)
    missing = [name for name in required if not os.path.isfile(os.path.join(path, name))]
    if weights is None:
        missing.insert(0, " or ".join(ADAPTER_WEIGHTS_NAMES))
    if missing:
        raise _refuse(
            path,
            f"missing {', '.join(missing)}; refusing to resume with fresh state in "
            "place of what is missing",
        )

    _check_adapter_weights(path, weights)
    adapter_config = _read_json(path, ADAPTER_CONFIG_NAME)
    trainer_state = _read_json(path, TRAINER_STATE_NAME)
    global_step = trainer_state.get("global_step")
    if not _is_count(global_step):
        raise _refuse(path, f"{TRAINER_STATE_NAME} has no 'global_step' >= 0")
    log_history = trainer_state.get("log_history", [])
    if not isinstance(log_history, list):
        raise _refuse(path, f"{TRAINER_STATE_NAME} 'log_history' is not a list")
    if not all(isinstance(entry, dict) for entry in log_history):
        raise _refuse(path, f"{TRAINER_STATE_NAME} 'log_history' has an entry that is no object")
    match = _CHECKPOINT_NAME.match(os.path.basename(os.path.normpath(path)))
    if match is not None and int(match.group(1)) != global_step:
        raise _refuse(path, f"{TRAINER_STATE_NAME} says global_step={global_step}")

    native_state = None
    if os.path.isfile(os.path.join(path, NATIVE_STATE_NAME)):
        native_state = _read_json(path, NATIVE_STATE_NAME)
        _check_native_state(path, native_state)

    optimizer_state = _load(path, OPTIMIZER_NAME)
    if not isinstance(optimizer_state, dict) or not isinstance(
        optimizer_state.get("param_groups"), list
    ):
        raise _refuse(path, f"{OPTIMIZER_NAME} is not an optimizer state_dict")
    scheduler_state = _load(path, SCHEDULER_NAME)
    if not isinstance(scheduler_state, dict):
        raise _refuse(path, f"{SCHEDULER_NAME} is not a scheduler state_dict")
    rng_state = _load(path, RNG_STATE_NAME, numpy_globals=True)
    if not isinstance(rng_state, dict):
        raise _refuse(path, f"{RNG_STATE_NAME} does not hold a dict")
    absent = [key for key in ("python", "numpy", "cpu") if key not in rng_state]
    if absent:
        raise _refuse(path, f"{RNG_STATE_NAME} has no {', '.join(absent)} state")

    return CheckpointState(
        path=path,
        global_step=global_step,
        trainer_state=trainer_state,
        native_state=native_state,
        adapter_config=adapter_config,
        adapter_weights=weights,
        optimizer_state=optimizer_state,
        scheduler_state=scheduler_state,
        rng_state=rng_state,
    )


def _single_adapter(model: Any) -> str:
    """The one active adapter of a ``PeftModel``; anything else is refused by name."""
    from peft import PeftModel

    if not isinstance(model, PeftModel):
        raise ValueError(
            f"{type(model).__name__} is not a peft.PeftModel; native checkpoints hold a "
            "LoRA / QLoRA adapter only"
        )
    active = list(model.active_adapters)
    if len(active) != 1:
        raise ValueError(
            f"the model has {len(active)} active adapters ({', '.join(active)}); native "
            "checkpoints hold exactly one"
        )
    return active[0]


def _normalized(value: Any) -> Any:
    if isinstance(value, (list, tuple, set, frozenset)):
        return sorted(str(item) for item in value)
    return getattr(value, "value", value)  # PeftType is a str enum


def load_adapter(model: Any, state: CheckpointState) -> None:
    """Load the checkpoint's adapter into ``model``, the already-built ``PeftModel``.

    Mirrors ``Trainer._load_from_checkpoint`` for one active adapter:
    ``model.load_adapter(checkpoint, active_adapter, is_trainable=True)``. For an adapter
    the model already has, PEFT reads the weights (``load_peft_weights``) and copies them
    in with ``set_peft_model_state_dict`` -> ``load_state_dict(strict=False)``; that is
    the whole call, made here with ``autocast_adapter_dtype=False`` and
    ``strict_adapter_check="error"``. Upstream only warns about missing or unexpected
    adapter keys; here they are refused.

    Afterwards every parameter that was trainable before is checked to still be
    trainable, the same ``Parameter`` object, on the same device, with the same dtype (a
    bf16 adapter stays bf16, unlike the upcast ``keep_trainable_dtype_on_resume`` has to
    undo on the HF path). Adapter sub-directories were already refused by
    :func:`read_checkpoint`; a model that is not a ``PeftModel`` or has several active
    adapters is refused here, as is an ``adapter_config.json`` that disagrees with the
    model's adapter on a setting that changes what it computes.
    """
    adapter = _single_adapter(model)
    ours = model.peft_config[adapter].to_dict()
    theirs = state.adapter_config
    differ = [
        f"{key}: checkpoint {theirs[key]!r}, model {ours[key]!r}"
        for key in _ADAPTER_SETTINGS
        if key in theirs and key in ours and _normalized(theirs[key]) != _normalized(ours[key])
    ]
    if differ:
        raise _refuse(state.path, f"adapter config differs from the model's: {'; '.join(differ)}")

    before = {
        name: (param, param.device, param.dtype)
        for name, param in model.named_parameters()
        if param.requires_grad
    }
    if not before:
        raise ValueError("the model has no trainable parameter to load the adapter into")
    model.load_adapter(
        state.path,
        adapter,
        is_trainable=True,
        torch_device="cpu",
        autocast_adapter_dtype=False,
        strict_adapter_check="error",
    )
    now = dict(model.named_parameters())
    for name, (param, device, dtype) in before.items():
        current = now.get(name)
        if current is not param:
            raise ValueError(f"loading the adapter replaced parameter {name}")
        if not current.requires_grad or current.device != device or current.dtype != dtype:
            raise ValueError(
                f"loading the adapter changed parameter {name}: requires_grad="
                f"{current.requires_grad}, {current.device} {current.dtype} (was {device} {dtype})"
            )


def _check_optimizer_shape(path: str, saved: dict[str, Any], optimizer: Any) -> None:
    groups = saved["param_groups"]
    if len(groups) != len(optimizer.param_groups):
        raise _refuse(
            path,
            f"{OPTIMIZER_NAME} has {len(groups)} parameter groups, the optimizer "
            f"{len(optimizer.param_groups)}",
        )
    params = []
    for index, (theirs, ours) in enumerate(zip(groups, optimizer.param_groups)):
        if len(theirs.get("params", ())) != len(ours["params"]):
            raise _refuse(
                path,
                f"{OPTIMIZER_NAME} group {index} has {len(theirs.get('params', ()))} "
                f"parameters, the optimizer's {len(ours['params'])}",
            )
        params += list(zip(theirs["params"], ours["params"]))
    for saved_id, param in params:
        for key, value in saved.get("state", {}).get(saved_id, {}).items():
            shape = getattr(value, "shape", None)
            if shape is not None and len(shape) > 0 and tuple(shape) != tuple(param.shape):
                raise _refuse(
                    path,
                    f"{OPTIMIZER_NAME} state {key!r} of parameter {saved_id} has shape "
                    f"{tuple(shape)}, the parameter {tuple(param.shape)}",
                )


def restore_optimizer_and_scheduler(state: CheckpointState, optimizer: Any, scheduler: Any) -> None:
    """Load ``optimizer.pt`` and ``scheduler.pt`` into the freshly built pair.

    Mirrors ``Trainer._load_optimizer_and_scheduler`` in one process: both files are
    read with ``torch.load(..., map_location="cpu", weights_only=True)`` (by
    :func:`read_checkpoint`), then ``optimizer.load_state_dict`` and
    ``scheduler.load_state_dict``, in that order. An optimizer state whose parameter
    groups, parameter counts or per-parameter state shapes do not match ``optimizer``
    is refused before anything is loaded.
    """
    _check_optimizer_shape(state.path, state.optimizer_state, optimizer)
    # Copies: ``load_state_dict`` keeps tensors that need no cast, and the optimizer then
    # updates them in place, which would change ``state`` under its reader.
    optimizer.load_state_dict(copy.deepcopy(state.optimizer_state))
    scheduler.load_state_dict(copy.deepcopy(state.scheduler_state))


def _data_fingerprint(plan: StepPlan, data_order: DataOrder) -> dict[str, Any]:
    return {
        "batches_per_epoch": plan.batches_per_epoch,
        "accumulation": plan.accumulation,
        "num_rows": data_order.num_rows,
        "seed": data_order.seed,
        "data_seed": data_order.data_seed,
        "sampling": data_order.sampling,
    }


def _is_cuda(device: Any) -> bool:
    import torch

    return torch.device(device).type == "cuda"


def resume_point(
    state: CheckpointState,
    plan: StepPlan,
    *,
    device: Any,
    train_batch_size: int,
    data_order: DataOrder | None = None,
) -> ResumePoint:
    """Where the current run continues from ``state``, after checking that it can.

    Refused by name: a checkpoint past the run (``global_step > plan.total_steps``); a
    different ``train_batch_size``; a ``native_state.json`` whose recorded data
    (batches per epoch, accumulation, rows, seed, data_seed, sampling) differs from
    ``plan`` and ``data_order``; an RNG file without a ``cuda`` state when ``device`` is
    CUDA. A checkpoint written by the HF path has no ``native_state.json`` and skips the
    data check. A different total step count than the checkpoint recorded is allowed:
    that is extending (or shortening) training, as upstream allows.

    Position: :func:`optim.resume_position`. ``restore_rng`` sets python, numpy and torch
    CPU states, and the CUDA state when ``device`` is CUDA; a ``cuda`` entry is ignored on
    a CPU run.
    """
    if not _is_count(train_batch_size, 1):
        raise ValueError(f"train_batch_size={train_batch_size!r} must be an int >= 1")
    data_order = DataOrder() if data_order is None else data_order
    step = state.global_step
    if step > plan.total_steps:
        raise _refuse(
            state.path,
            f"global_step={step} is past this run's {plan.total_steps} steps",
        )
    recorded = state.trainer_state.get("train_batch_size")
    if recorded != train_batch_size:
        raise _refuse(
            state.path,
            f"was trained with train_batch_size={recorded!r}, this run uses {train_batch_size}",
        )
    if state.native_state is not None:
        theirs = state.native_state["data"]
        ours = _data_fingerprint(plan, data_order)
        differ = [
            f"{key}: checkpoint {theirs.get(key)!r}, this run {value!r}"
            for key, value in ours.items()
            if theirs.get(key) != value
        ]
        if differ:
            raise _refuse(
                state.path,
                "its data position means something else in this run: " + "; ".join(differ),
            )
    cuda = _is_cuda(device)
    if cuda and "cuda" not in state.rng_state:
        raise _refuse(state.path, f"{RNG_STATE_NAME} has no 'cuda' state for a CUDA run")

    rng = state.rng_state

    def restore_rng() -> None:
        # ``Trainer._load_rng_state`` in one process.
        import random

        import numpy as np
        import torch

        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.random.set_rng_state(rng["cpu"])
        if cuda:
            torch.cuda.random.set_rng_state(rng["cuda"])

    epoch_index, batches_done = resume_position(step, plan)
    return ResumePoint(
        step=step, epoch_index=epoch_index, batches_done=batches_done, restore_rng=restore_rng
    )


def _rng_states() -> dict[str, Any]:
    """``Trainer._save_rng_state`` in one process (no XLA / NPU / HPU / MLU / MUSA)."""
    import random

    import numpy as np
    import torch

    states = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "cpu": torch.random.get_rng_state(),
    }
    if torch.cuda.is_available():
        states["cuda"] = torch.cuda.random.get_rng_state()
    return states


def _inside(parent: str, child: str) -> bool:
    parent, child = os.path.realpath(parent), os.path.realpath(child)
    return parent != child and os.path.commonpath([parent, child]) == parent


def rotate_checkpoints(output_dir: str, save_total_limit: int | None) -> list[str]:
    """Delete the oldest ``checkpoint-<digits>`` directories beyond ``save_total_limit``.

    Mirrors ``trainer_utils.rotate_checkpoints(output_dir, save_total_limit,
    best_model_checkpoint=None, use_mtime=True)``: order by modification time, falling
    back to step order when the times span less than a second (``sort_checkpoints``
    treats that as an unreliable mtime); keep the newest; delete oldest first. Unlike
    upstream, which globs ``checkpoint-*``, only directories named ``checkpoint-<digits>``
    directly inside ``output_dir`` (resolving inside it) are considered, so nothing else
    is ever deleted. ``None`` or ``<= 0`` deletes nothing. Returns the deleted paths.
    """
    if save_total_limit is None or save_total_limit <= 0:
        return []
    found = []
    for entry in os.listdir(output_dir):
        match = _CHECKPOINT_NAME.match(entry)
        full = os.path.join(output_dir, entry)
        if match is None or os.path.islink(full) or not os.path.isdir(full):
            continue
        if not _inside(output_dir, full):
            continue
        found.append((os.path.getmtime(full), int(match.group(1)), full))
    if len(found) <= save_total_limit:
        return []
    by_mtime = sorted((mtime, full) for mtime, _, full in found)
    if by_mtime[-1][0] - by_mtime[0][0] < 1.0:
        ordered = [full for _, full in sorted((step, full) for _, step, full in found)]
    else:
        ordered = [full for _, full in by_mtime]
    deleted = []
    for full in ordered[: len(ordered) - save_total_limit]:
        shutil.rmtree(full, ignore_errors=True)
        deleted.append(full)
    return deleted


def _float32_add(total: float, value: float) -> float:
    import torch

    total32 = torch.tensor(total, dtype=torch.float32)
    return float(total32 + torch.tensor(value, dtype=torch.float32))


class NativeCheckpointer:
    """:class:`~soup_cli.trainer.native.contract.Checkpointer` writing HF-layout checkpoints.

    When (``DefaultFlowCallback`` + ``Trainer._maybe_log_save_evaluate``):

    * ``"steps"``: after an update whose step is a multiple of ``save_steps``
      (``save_steps=0`` never matches, as upstream), and after the update that reaches
      ``plan.total_steps``;
    * ``"epoch"``: at every epoch end, including the one the loop reports when
      ``total_steps`` stops it mid-epoch;
    * ``"no"``: never (:meth:`save` still writes one on request).

    It also keeps ``log_history`` as ``Trainer`` does with ``logging_strategy="steps"``:
    every ``logging_steps`` updates an entry ``{loss, grad_norm, learning_rate, epoch,
    step}``, where ``loss`` is the float32 running sum of the micro-batch losses since
    the last entry divided by the updates since then. TRL's extra keys (``entropy``,
    ``num_tokens``, ``mean_token_accuracy``) and ``total_flos`` are not produced; the
    native loop does not track them. The sum not yet logged is kept in
    ``native_state.json``, so a resumed native run logs what the uninterrupted one would
    have (upstream drops it at a resume). Resumed from an HF-written checkpoint, it
    starts at zero as upstream.
    """

    def __init__(
        self,
        model: Any,
        optimizer: Any,
        scheduler: Any,
        *,
        output_dir: str,
        plan: StepPlan,
        strategy: str,
        save_steps: int | None,
        logging_steps: int,
        train_batch_size: int,
        data_order: DataOrder | None = None,
        tokenizer: Any = None,
        save_total_limit: int | None = SAVE_TOTAL_LIMIT,
        resumed_from: CheckpointState | None = None,
    ) -> None:
        _single_adapter(model)
        if strategy not in SAVE_STRATEGIES:
            raise ValueError(
                f"save strategy {strategy!r} is not supported by the native trainer; "
                f"supported: {', '.join(SAVE_STRATEGIES)}"
            )
        if strategy == "steps":
            if not _is_count(save_steps):
                raise ValueError(f"save_steps={save_steps!r} must be an int >= 0 for 'steps'")
        elif save_steps is not None:
            raise ValueError(f"save_steps={save_steps!r} means nothing for {strategy!r}; pass None")
        if not _is_count(logging_steps, 1):
            raise ValueError(f"logging_steps={logging_steps!r} must be an int >= 1")
        if not _is_count(train_batch_size, 1):
            raise ValueError(f"train_batch_size={train_batch_size!r} must be an int >= 1")
        if save_total_limit is not None and (
            isinstance(save_total_limit, bool) or not isinstance(save_total_limit, int)
        ):
            raise ValueError(f"save_total_limit={save_total_limit!r} must be an int or None")
        if not isinstance(plan, StepPlan):
            raise ValueError(f"plan must be a StepPlan, got {type(plan).__name__}")
        data_order = DataOrder() if data_order is None else data_order
        if not isinstance(data_order, DataOrder):
            raise ValueError(f"data_order must be a DataOrder, got {type(data_order).__name__}")
        if not isinstance(output_dir, (str, os.PathLike)):
            raise ValueError(f"output_dir must be a str or os.PathLike, got {output_dir!r}")

        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.tokenizer = tokenizer
        self.output_dir = os.fspath(output_dir)
        self.plan = plan
        self.strategy = strategy
        self.save_steps = save_steps
        self.logging_steps = logging_steps
        self.train_batch_size = train_batch_size
        self.data_order = data_order
        self.save_total_limit = save_total_limit
        #: Paths written, in order.
        self.saved: list[str] = []

        self.log_history: list[dict[str, Any]] = []
        self._pending_loss = 0.0
        self._last_logged_step = 0
        if resumed_from is not None:
            self.log_history = [dict(entry) for entry in resumed_from.trainer_state.get(
                "log_history", []
            )]
            native = resumed_from.native_state
            if native is None:
                # ``_inner_training_loop``: ``_tr_loss`` starts at 0 and
                # ``_globalstep_last_logged`` at the resumed global step.
                self._last_logged_step = resumed_from.global_step
            else:
                self._pending_loss = float(native["pending_loss"])
                self._last_logged_step = native["last_logged_step"]

    def after_step(self, record: StepRecord) -> None:
        self._accumulate(record)
        if record.step % self.logging_steps == 0 and record.step > self._last_logged_step:
            self.log_history.append(
                {
                    "loss": self._pending_loss / (record.step - self._last_logged_step),
                    "grad_norm": record.grad_norm,
                    "learning_rate": record.learning_rate,
                    "epoch": record.epoch,
                    "step": record.step,
                }
            )
            self._pending_loss = 0.0
            self._last_logged_step = record.step
        if self.strategy == "steps" and (
            (self.save_steps > 0 and record.step % self.save_steps == 0)
            or record.step >= self.plan.total_steps
        ):
            self.save(record.epoch, record.step)

    def after_epoch(self, epoch: float, step: int) -> None:
        # Upstream: a step-end save is followed by ``on_save``, which resets
        # ``should_save``, so no step-end flag survives into the epoch-end call and the
        # same step is never saved twice (checked against transformers 5.24.1).
        if self.strategy == "epoch":
            self.save(epoch, step)

    def _accumulate(self, record: StepRecord) -> None:
        """Add the update's micro-batch losses to the pending sum, as ``_run_epoch`` does.

        In float32, one micro-batch at a time. With ``logging_nan_inf_filter`` (on by
        default) a NaN / inf loss adds the average of the pending sum instead.
        """
        if not record.losses:
            raise ValueError(f"step {record.step}: StepRecord.losses is empty")
        steps_since = 1 + (record.step - 1) - self._last_logged_step
        for loss in record.losses:
            if math.isnan(loss) or math.isinf(loss):
                import torch

                pending = torch.tensor(self._pending_loss, dtype=torch.float32)
                self._pending_loss = float(pending + pending / steps_since)
            else:
                self._pending_loss = _float32_add(self._pending_loss, loss)

    def _trainer_state(self, epoch: float, step: int) -> dict[str, Any]:
        """``dataclasses.asdict(TrainerState)`` as ``_save_checkpoint`` leaves it at ``step``.

        ``TrainerControl`` is what it is at that point upstream: ``should_save`` set,
        ``should_log`` already reset by ``on_log``, ``should_training_stop`` set from the
        update that reached the last step on.
        """
        save_steps = self.save_steps if self.strategy == "steps" else _DEFAULT_SAVE_STEPS
        control = {
            "should_epoch_stop": False,
            "should_evaluate": False,
            "should_log": False,
            "should_save": True,
            "should_training_stop": step >= self.plan.total_steps,
        }
        return {
            "best_global_step": None,
            "best_metric": None,
            "best_model_checkpoint": None,
            "epoch": epoch,
            "eval_steps": _DEFAULT_EVAL_STEPS,
            "global_step": step,
            "is_hyper_param_search": False,
            "is_local_process_zero": True,
            "is_world_process_zero": True,
            "log_history": [dict(entry) for entry in self.log_history],
            "logging_steps": self.logging_steps,
            "max_steps": self.plan.total_steps,
            "num_input_tokens_seen": 0,
            "num_train_epochs": self.plan.num_epochs,
            "save_steps": save_steps,
            "stateful_callbacks": {"TrainerControl": {"args": control, "attributes": {}}},
            "total_flos": 0,
            "train_batch_size": self.train_batch_size,
            "trial_name": None,
            "trial_params": None,
        }

    def _native_state(self) -> dict[str, Any]:
        return {
            "format": NATIVE_STATE_FORMAT,
            "data": _data_fingerprint(self.plan, self.data_order),
            "pending_loss": self._pending_loss,
            "last_logged_step": self._last_logged_step,
        }

    def save(self, epoch: float, step: int) -> str:
        """Write ``checkpoint-<step>`` now, rotate, and return its path.

        Built in a sibling temporary directory whose name does not start with
        ``checkpoint-`` (so neither ``--resume auto`` nor rotation can see it half
        written), then renamed into place, replacing a ``checkpoint-<step>`` already
        there. The temporary directory is removed if anything fails.
        """
        import torch

        if not _is_count(step, 1):
            raise ValueError(f"step={step!r} must be an int >= 1")
        rng = _rng_states()  # first: the state at this point is the one to resume from
        os.makedirs(self.output_dir, exist_ok=True)
        final = os.path.join(self.output_dir, f"{CHECKPOINT_PREFIX}-{step}")
        building = tempfile.mkdtemp(
            prefix=f".native-{CHECKPOINT_PREFIX}-{step}.", dir=self.output_dir
        )
        try:
            self.model.save_pretrained(building)
            if self.tokenizer is not None:
                self.tokenizer.save_pretrained(building)
            torch.save(self.optimizer.state_dict(), os.path.join(building, OPTIMIZER_NAME))
            with warnings.catch_warnings():
                # ``_save_optimizer_and_scheduler`` catches and re-issues these.
                warnings.simplefilter("ignore")
                torch.save(self.scheduler.state_dict(), os.path.join(building, SCHEDULER_NAME))
            torch.save(rng, os.path.join(building, RNG_STATE_NAME))
            for name, content in (
                (TRAINER_STATE_NAME, self._trainer_state(epoch, step)),
                (NATIVE_STATE_NAME, self._native_state()),
            ):
                with open(os.path.join(building, name), "w", encoding="utf-8") as handle:
                    handle.write(json.dumps(content, indent=2, sort_keys=True) + "\n")
            _move_into_place(building, final)
        except BaseException:
            shutil.rmtree(building, ignore_errors=True)
            raise
        self.saved.append(final)
        rotate_checkpoints(self.output_dir, self.save_total_limit)
        return final


def _move_into_place(building: str, final: str) -> None:
    """Rename ``building`` to ``final``; an existing ``final`` is moved aside first."""
    if not os.path.exists(final):
        os.rename(building, final)
        return
    parent = os.path.dirname(final)
    old = tempfile.mkdtemp(prefix=f".native-replaced-{os.path.basename(final)}.", dir=parent)
    os.rmdir(old)
    os.rename(final, old)
    try:
        os.rename(building, final)
    except BaseException:
        os.rename(old, final)
        raise
    shutil.rmtree(old, ignore_errors=True)

