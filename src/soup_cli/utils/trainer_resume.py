"""Identify a missing member of the ordinary Transformers Trainer state pair."""

import os
import re
from pathlib import Path

_ADAPTER_WEIGHTS = ("adapter_model.safetensors", "adapter_model.bin")
# These layouts can keep their optimizer outside optimizer.pt, or split the model itself.
_INDEXES = {
    "model.safetensors.index.json", "pytorch_model.bin.index.json",
    "adapter_model.safetensors.index.json", "adapter_model.bin.index.json",
}
_DISTRIBUTED_FILES = re.compile(
    r"optimizer(?:_\d+)?\.bin|optimizer\.pt(?:_\d+)+"
    r"|rank\d+-of-\d+-optimizer\.pt|rng_state_\d+\.pth"
    r"|pytorch_model_fsdp(?:_\d+)?(?:_(?:rank)?\d+)?\.bin"
)


def _single_process_environment() -> bool:
    # Before Accelerate initializes a CPU process group, MPI may not have set WORLD_SIZE.
    # Use the size precedence of accelerate.utils.get_cpu_distributed_information.
    for key in ("WORLD_SIZE", "PMI_SIZE", "OMPI_COMM_WORLD_SIZE", "MV2_COMM_WORLD_SIZE"):
        value = os.environ.get(key)
        if value is not None:
            try:
                size = int(value)
            except ValueError:
                return False  # Let the launcher handle an unrecognized environment.
            if size >= 0:
                return size == 1
    return True


def _alternate_state(entry: Path) -> bool:
    name = entry.name
    if entry.is_file():
        return (
            name in _INDEXES
            or name.endswith(".distcp")
            or _DISTRIBUTED_FILES.fullmatch(name) is not None
        )
    if not entry.is_dir():
        return False
    if name == "optimizer.pt" or "pytorch_model_fsdp" in name:
        return True
    if re.fullmatch(r"optimizer_\d+", name):
        return (entry / ".metadata").is_file() or any(p.is_file() for p in entry.glob("*.distcp"))
    if name.startswith("global_step"):
        return any(
            child.name.endswith(("_model_states.pt", "_optim_states.pt")) and child.is_file()
            for child in entry.iterdir()
        )
    return False


def missing_trainer_resume_file(
    resume: str | None, *, task: str, backend: str, processes: int,
    deepspeed: str | None, fsdp: str | None,
) -> str | None:
    """Return the missing filename only for an explicit local, single-process Trainer resume."""
    if not resume or resume.lower() == "auto" or backend != "transformers":
        return None
    if task not in ("sft", "pretrain") or processes != 1 or deepspeed or fsdp:
        return None
    # TrainingArguments parses DeepSpeed with strtobool. Delegate its invalid values
    # too, so a checkpoint error cannot hide the caller's configuration error.
    if os.environ.get("ACCELERATE_USE_DEEPSPEED", "false").lower() not in (
        "n", "no", "f", "false", "off", "0",
    ):
        return None
    if os.environ.get("ACCELERATE_USE_FSDP", "false").lower() == "true":
        return None

    directory = Path(resume)
    if not (directory / "trainer_state.json").is_file():
        return None
    optimizer = (directory / "optimizer.pt").is_file()
    scheduler = (directory / "scheduler.pt").is_file()
    if optimizer == scheduler:
        # save_only_model and runs clean --keep-weights can intentionally omit both.
        return None
    if not _single_process_environment():
        return None

    single_weights = any((directory / name).is_file() for name in (
        "model.safetensors", "pytorch_model.bin", *_ADAPTER_WEIGHTS,
    ))
    for entry in directory.iterdir():
        if _alternate_state(entry):
            return None
        if not single_weights and entry.is_dir():
            # Trainer can save a named PEFT adapter in a direct child of the checkpoint.
            single_weights = any((entry / name).is_file() for name in _ADAPTER_WEIGHTS)
    if not single_weights:
        return None
    return "scheduler.pt" if optimizer else "optimizer.pt"
