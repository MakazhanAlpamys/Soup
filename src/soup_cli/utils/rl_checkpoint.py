"""Mid-epoch checkpoint for PPO / GRPO — v0.70.0 Part D.

Optimizer-state serialization for long RL runs that need to survive
preemption mid-rollout. TorchTune explicitly punts this (their README
notes "we expect users to resume from the start of the most recent
epoch"); Soup ships a real mid-epoch save/load surface here.

Composes with:
- v0.32 spike-recovery (the recovery policy can hop back to the most
  recent rl checkpoint instead of the start of the epoch).
- v0.40.0 ref-model regen (ref-model state is captured in the
  checkpoint manifest so a resume restarts with the same reference
  distribution).

Schema-only release; live save_state / load_state HF Trainer callback
deferred to v0.70.1. Mirrors v0.50.0 / v0.62.0 / v0.69.0 stub-then-live
cadence.

Security:
- ``RLCheckpointConfig`` is frozen + per-field-validated.
- Bool / non-int rejection on every numeric (bool-before-int policy).
- ``RLCheckpointState.task`` allowlisted to RL tasks only.
- ``checkpoint_dir`` shape-validated (null-byte / oversize) — cwd
  containment + symlink rejection happen at v0.70.1 disk-write time
  (matches v0.69.0 build_dag deferred-write-containment policy).
- ``optimizer.pt`` is a torch pickle. :func:`load_optimizer_state` reads it with
  ``torch.load(weights_only=True)`` only: a file that needs more than tensors and plain
  containers is refused by name (:class:`RLCheckpointLoadError`), never loaded another way.
  A save writes only a state that the read-back accepts (:func:`_is_plain_state`); a restore
  reads the file only when the config includes optimizer state and only from inside the
  run directory. A save refuses a checkpoint directory that resolves outside the run
  directory, any link inside the step directory and a path that is a file
  (:class:`RLCheckpointPathError`) before anything is written; a restore reads nothing
  from a directory that resolves outside the run directory.
"""

from __future__ import annotations

import json
import logging
import os
import pickle
import stat
from collections import OrderedDict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional

from soup_cli.utils.paths import is_under, quote_path
from soup_cli.utils.terminal import strip_control

if TYPE_CHECKING:
    from soup_cli.utils.rl_checkpoint import RLCheckpointCallback

logger = logging.getLogger(__name__)

_MAX_SAVE_EVERY_STEPS = 10_000_000
_MIN_KEEP_LAST = 1
_MAX_KEEP_LAST = 100
_MAX_DIR_LEN = 4096
_MAX_SOUP_VERSION_LEN = 32
_MAX_MANIFEST_BYTES = 64 * 1024

# RL tasks whose mid-epoch checkpoint makes sense. Other tasks already
# have HF Trainer's per-epoch checkpoint and don't need the rollout
# / ref-model state captured.
_RL_TASKS: frozenset[str] = frozenset({"grpo", "ppo"})


def validate_save_every_steps(value: object) -> int:
    """Bool-rejecting + bounded validator for save_every_steps.

    Range: ``[1, _MAX_SAVE_EVERY_STEPS=10_000_000]``.
    """
    if isinstance(value, bool):
        raise ValueError("save_every_steps must not be bool")
    if not isinstance(value, int):
        raise ValueError(
            f"save_every_steps must be int, got {type(value).__name__}"
        )
    if value < 1:
        raise ValueError(f"save_every_steps must be >= 1, got {value}")
    if value > _MAX_SAVE_EVERY_STEPS:
        raise ValueError(
            f"save_every_steps={value} exceeds {_MAX_SAVE_EVERY_STEPS} cap"
        )
    return value


def _validate_keep_last(value: object) -> int:
    if isinstance(value, bool):
        raise ValueError("keep_last must not be bool")
    if not isinstance(value, int):
        raise ValueError(
            f"keep_last must be int, got {type(value).__name__}"
        )
    if value < _MIN_KEEP_LAST or value > _MAX_KEEP_LAST:
        raise ValueError(
            f"keep_last must be in [{_MIN_KEEP_LAST}, {_MAX_KEEP_LAST}], "
            f"got {value}"
        )
    return value


def _validate_bool_flag(value: object, field: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{field} must be bool, got {type(value).__name__}")
    return value


def _validate_dir_shape(value: object, field: str) -> str:
    if isinstance(value, bool):
        raise TypeError(f"{field} must be str, got bool")
    if not isinstance(value, str):
        raise TypeError(f"{field} must be str, got {type(value).__name__}")
    if not value:
        raise ValueError(f"{field} must be non-empty")
    if "\x00" in value:
        raise ValueError(f"{field} must not contain null bytes")
    if len(value) > _MAX_DIR_LEN:
        raise ValueError(f"{field} exceeds {_MAX_DIR_LEN} chars")
    return value


@dataclass(frozen=True)
class RLCheckpointConfig:
    """Frozen RL-checkpoint config.

    - ``save_every_steps``: int >= 1; ``[1, 10_000_000]`` cap.
    - ``include_optimizer_state``: include AdamW / Lion state in the
      checkpoint. Default True (the whole point of mid-epoch RL ckpt).
    - ``include_ref_model`` / ``include_rollout_buffer``: accepted but not
      saved yet (#808). No save writes reference-model or rollout-buffer
      state, and the manifest reports ``false`` for both.
    - ``keep_last``: number of recent checkpoints to retain. Older
      checkpoints get pruned at write time.
    """

    save_every_steps: int
    include_optimizer_state: bool = True
    include_ref_model: bool = False
    include_rollout_buffer: bool = False
    keep_last: int = 3

    def __post_init__(self) -> None:
        validate_save_every_steps(self.save_every_steps)
        _validate_bool_flag(self.include_optimizer_state, "include_optimizer_state")
        _validate_bool_flag(self.include_ref_model, "include_ref_model")
        _validate_bool_flag(self.include_rollout_buffer, "include_rollout_buffer")
        _validate_keep_last(self.keep_last)


@dataclass(frozen=True)
class RLCheckpointState:
    """Frozen state manifest persisted at each mid-epoch save.

    Written to ``<checkpoint_dir>/manifest.json``. Allows a resume
    handler in v0.70.1 to verify the checkpoint shape before loading
    the (potentially large) optimizer state.

    - ``step``: training step at which the checkpoint was taken.
      Non-negative int (bool rejected per project policy).
    - ``checkpoint_dir``: directory holding the saved tensors. Shape
      validated only (cwd-containment deferred to v0.70.1 disk hook).
    - ``task``: must be in the RL allowlist (``grpo`` / ``ppo``).
    - ``has_optimizer``/``has_ref_model``/``has_rollout_buffer``: what this
      save actually wrote, as real bools (no str/int coercion).
    - ``soup_version``: capped at 32 chars; null-byte rejected.
    """

    step: int
    checkpoint_dir: str
    task: str
    has_optimizer: bool
    has_ref_model: bool
    has_rollout_buffer: bool
    soup_version: str

    def __post_init__(self) -> None:
        if isinstance(self.step, bool):
            raise ValueError("step must not be bool")
        if not isinstance(self.step, int):
            raise TypeError(f"step must be int, got {type(self.step).__name__}")
        if self.step < 0:
            raise ValueError(f"step must be non-negative, got {self.step}")
        _validate_dir_shape(self.checkpoint_dir, "checkpoint_dir")
        if not isinstance(self.task, str) or not self.task:
            raise ValueError("task must be a non-empty string")
        if self.task not in _RL_TASKS:
            raise ValueError(
                f"task={self.task!r} must be one of {sorted(_RL_TASKS)}"
            )
        _validate_bool_flag(self.has_optimizer, "has_optimizer")
        _validate_bool_flag(self.has_ref_model, "has_ref_model")
        _validate_bool_flag(self.has_rollout_buffer, "has_rollout_buffer")
        if not isinstance(self.soup_version, str) or not self.soup_version:
            raise ValueError("soup_version must be a non-empty string")
        if "\x00" in self.soup_version:
            raise ValueError("soup_version must not contain null bytes")
        if len(self.soup_version) > _MAX_SOUP_VERSION_LEN:
            raise ValueError(
                f"soup_version exceeds {_MAX_SOUP_VERSION_LEN} chars"
            )

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable dict for the manifest file."""
        return {
            "step": self.step,
            "checkpoint_dir": self.checkpoint_dir,
            "task": self.task,
            "has_optimizer": self.has_optimizer,
            "has_ref_model": self.has_ref_model,
            "has_rollout_buffer": self.has_rollout_buffer,
            "soup_version": self.soup_version,
        }


class RLCheckpointLoadError(ValueError):
    """An RL checkpoint's ``optimizer.pt`` was refused; nothing from it was loaded."""


class RLCheckpointPathError(ValueError):
    """A save refused its path: nothing was written.

    Raised for a checkpoint directory that resolves outside the run directory, a link
    inside the step directory, or a regular file where a directory belongs.
    """


_REFUSAL_REMEDY = (
    "Delete this file, or restore from a checkpoint written by soup "
    "(rl-checkpoints/step-N under this run's output directory)."
)

# An optimizer state_dict is tensors in dicts, lists and tuples with str / int keys and
# int / float / bool / str / None leaves. Exact types only: a subclass can carry state the
# strict loader does not read, and an unlisted object would make a later restore refuse.
_PLAIN_LEAVES = (str, int, float, bool, type(None))
_PLAIN_CONTAINER_DICTS = (dict, OrderedDict)
_PLAIN_CONTAINER_SEQS = (list, tuple)
_PLAIN_KEYS = (str, int)
_MAX_PLAIN_DEPTH = 16


def _is_plain_state(obj: Any, _depth: int = 0) -> bool:
    """Whether ``obj`` is made only of what ``torch.load(weights_only=True)`` reads back.

    Cyclic or very deep containers answer False (depth cap), so the check always ends.
    """
    if _depth > _MAX_PLAIN_DEPTH:
        return False
    kind = type(obj)
    if kind in _PLAIN_LEAVES:
        return True
    if kind in _PLAIN_CONTAINER_DICTS:
        return all(
            type(key) in _PLAIN_KEYS and _is_plain_state(value, _depth + 1)
            for key, value in obj.items()
        )
    if kind in _PLAIN_CONTAINER_SEQS:
        return all(_is_plain_state(item, _depth + 1) for item in obj)
    try:
        import torch
    except ImportError:
        return False
    return kind is torch.Tensor


def _outside_run_dir_message(directory: str, run_dir: str, outcome: str) -> str:
    """The refusal for a checkpoint directory that resolves outside the run directory."""
    return (
        f"RL checkpoint directory {quote_path(directory)} was refused: it resolves "
        f"outside the run directory {quote_path(run_dir)}. Remove the link; {outcome}."
    )


def _refusal_message(path: str, reason: str) -> str:
    """The one wording every refusal uses: which file, why, and what to do."""
    return (
        f"RL checkpoint optimizer state {quote_path(path)} was refused: {reason}. "
        f"{_REFUSAL_REMEDY} Nothing was loaded from it."
    )


def load_optimizer_state(path: str) -> dict:
    """Read an RL checkpoint's ``optimizer.pt`` with ``weights_only=True``, or refuse it.

    Returns the optimizer ``state_dict``. Raises :class:`RLCheckpointLoadError` (never a
    bare pickle / torch error, and never a retry with the unsafe loader) when the file is
    missing, truncated or corrupt, needs more than tensors and plain containers to load
    (a pickle that would run code), or is not an optimizer state dict. The message names
    the file and says what to do. Files written by earlier versions are plain tensors and
    containers too, so they load unchanged.
    """
    if not os.path.isfile(path):
        raise RLCheckpointLoadError(
            _refusal_message(path, "it cannot be read (it is missing or not a regular file)")
        )
    try:
        import torch

        state = torch.load(path, map_location="cpu", weights_only=True)
    except ImportError as exc:
        raise RLCheckpointLoadError(
            _refusal_message(path, "it cannot be read (torch is not installed)")
        ) from exc
    except OSError as exc:
        raise RLCheckpointLoadError(
            _refusal_message(path, f"it cannot be read ({type(exc).__name__})")
        ) from exc
    except Exception as exc:  # noqa: BLE001 — every loader failure becomes a named refusal
        if isinstance(exc, pickle.UnpicklingError) and "Unsupported" in str(exc):
            reason = (
                "it holds objects other than tensors and plain containers "
                "(a pickle that needs code to load)"
            )
        elif isinstance(exc, pickle.UnpicklingError) and "zipfile format" in str(exc):
            # torch 2.16 stopped reading the pre-1.6 layout with weights_only=True. It
            # refuses any file that is not a zip before looking inside, so an old file and
            # a damaged one cannot be told apart here.
            reason = (
                "it is not in the zip file format torch can read safely (it was written by "
                "a torch older than 1.6, or it is truncated or corrupt)"
            )
        else:
            reason = "it is truncated or corrupt"
        raise RLCheckpointLoadError(_refusal_message(path, reason)) from exc
    if not (isinstance(state, dict) and "state" in state and "param_groups" in state):
        raise RLCheckpointLoadError(_refusal_message(path, "it is not an optimizer state dict"))
    return state


def _validate_optimizer_layout(state: dict, optimizer) -> None:
    """Check groups and populated slot layouts without changing the live optimizer."""
    import torch

    groups = state["param_groups"]
    slots = state["state"]
    if (not _is_plain_state(state) or not isinstance(groups, list)
            or not isinstance(slots, dict) or len(groups) != len(optimizer.param_groups)):
        raise RLCheckpointLoadError("RL checkpoint optimizer state has an incompatible layout")
    for saved_group, live_group in zip(groups, optimizer.param_groups):
        if (not isinstance(saved_group, dict) or not isinstance(saved_group.get("params"), list)
                or len(saved_group["params"]) != len(live_group["params"])):
            raise RLCheckpointLoadError("RL checkpoint optimizer parameter groups do not match")
        for identifier, parameter in zip(saved_group["params"], live_group["params"]):
            saved_slots = slots.get(identifier, {})
            live_slots = optimizer.state.get(parameter, {})
            if not isinstance(saved_slots, dict) or (
                saved_slots and live_slots and saved_slots.keys() != live_slots.keys()
            ):
                raise RLCheckpointLoadError("RL checkpoint optimizer parameter slots do not match")
            for name, value in saved_slots.items():
                live_value = live_slots.get(name)
                if (isinstance(live_value, torch.Tensor) and not isinstance(value, torch.Tensor)
                        and not (live_value.ndim == 0 and type(value) in (int, float))):
                    raise RLCheckpointLoadError(
                        "RL checkpoint optimizer tensor types do not match"
                    )
                if (isinstance(value, torch.Tensor) and isinstance(live_value, torch.Tensor)
                        and value.shape != live_value.shape):
                    raise RLCheckpointLoadError(
                        "RL checkpoint optimizer tensor shapes do not match"
                    )


def _get_trainer_callback_base():
    """Lazy-resolve ``transformers.TrainerCallback``."""
    try:
        from transformers import TrainerCallback

        return TrainerCallback
    except ImportError:
        return object


def _step_number(name: str) -> int:
    """Extract the integer step from a ``step-<N>`` checkpoint dir name."""
    try:
        return int(name.split("-", 1)[1])
    except (IndexError, ValueError):
        return -1


def _is_main_process() -> bool:
    """True on the rank-0 / non-distributed process.

    Only the main process may write RL checkpoints — concurrent writes from
    every rank to the same directory race and corrupt the (non-atomic) saves.
    Prefers ``torch.distributed`` when initialised; otherwise reads the
    launcher env vars (accelerate / torchrun set ``RANK`` / ``LOCAL_RANK``).
    """
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            return dist.get_rank() == 0
    except Exception:  # noqa: BLE001 — torch missing / not initialised
        pass
    for var in ("RANK", "LOCAL_RANK"):
        raw = os.environ.get(var)
        if raw is not None:
            try:
                return int(raw) == 0
            except ValueError:
                return True
    return True


class _RLCheckpointCallback_body:  # type: ignore[misc, valid-type]  # noqa: N801
    """Live HF TrainerCallback for mid-epoch RL checkpoints (v0.71.11 #238).

    Saves an RL-aware checkpoint every ``save_every_steps`` steps under
    ``<output_dir>/rl-checkpoints/step-<N>/``:

    - the policy adapter (``model.save_pretrained``),
    - the optimizer state (when ``include_optimizer_state``), and
    - a ``manifest.json`` (:class:`RLCheckpointState`).

    Older checkpoints beyond ``keep_last`` are pruned at write time. The
    optimizer is read from the ``optimizer`` kwarg HF Trainer passes to
    callbacks, so this works for any HF-Trainer-based RL loop (GRPO/PPO).
    """

    def __init__(
        self,
        config: RLCheckpointConfig,
        *,
        output_dir: str,
        task: str = "grpo",
        soup_version: Optional[str] = None,
    ) -> None:
        if not isinstance(config, RLCheckpointConfig):
            raise TypeError(
                f"config must be RLCheckpointConfig, got {type(config).__name__}"
            )
        self.config = config
        self.output_dir = _validate_dir_shape(output_dir, "output_dir")
        # Containment: the run dir (and everything we write under it) must
        # stay under cwd (security review LOW). is_under_cwd is realpath-based
        # so it works before the dir exists; the per-file atomic_write_text on
        # the manifest adds the symlink-rejection at write time.
        from soup_cli.utils.paths import is_under_cwd

        if not is_under_cwd(self.output_dir):
            raise ValueError("output_dir must stay under the current directory")
        if task not in _RL_TASKS:
            raise ValueError(f"task={task!r} must be one of {sorted(_RL_TASKS)}")
        self.task = task
        if soup_version is None:
            from soup_cli import __version__ as _v

            soup_version = _v
        self.soup_version = soup_version
        self._saved: list[int] = []
        self._collective_enabled = False
        self._warned_path = False

    def _ckpt_root(self) -> str:
        return os.path.join(self.output_dir, "rl-checkpoints")

    def save_checkpoint(self, *, step: int, model, optimizer) -> str:
        """Write a checkpoint for ``step``; returns the directory path.

        Pure of HF Trainer state — exercised directly by tests with a tiny
        peft model + a real torch optimizer.
        """
        from soup_cli.utils.paths import atomic_write_text

        root = self._ckpt_root()
        ckpt_dir = os.path.join(root, f"step-{int(step)}")

        # Multi-process guard: only the main (rank-0) process writes. Every rank
        # would otherwise race on the SAME paths — the non-atomic
        # torch.save(optimizer.pt) + save_pretrained can interleave and corrupt
        # the checkpoint, after which the rollback ladder silently restores
        # nothing. Non-main ranks return the (rank-0-written) path unchanged.
        if not _is_main_process():
            return ckpt_dir

        # Containment on the write side: a link at rl-checkpoints/ or step-N/ that leads
        # out of the run directory would have the adapter and optimizer files written
        # there. realpath + commonpath (``is_under``) is checked before anything is
        # created or written.
        if not is_under(ckpt_dir, self.output_dir):
            raise RLCheckpointPathError(
                _outside_run_dir_message(ckpt_dir, self.output_dir, "nothing was written")
            )
        # A regular file where a directory belongs makes makedirs fail, and the callback's
        # catch-all would swallow that without a word: name it instead.
        for blocking in (root, ckpt_dir):
            if os.path.lexists(blocking) and not os.path.isdir(blocking):
                raise RLCheckpointPathError(
                    f"RL checkpoint path {quote_path(blocking)} was refused: it exists and "
                    "is not a directory. Remove it; nothing was written."
                )

        os.makedirs(ckpt_dir, exist_ok=True)

        # File-level links: a link already sitting in the step directory (optimizer.pt.tmp,
        # an adapter file) would be written through to its target. Any link there is
        # refused, before anything is written (nothing the save writes is a link).
        for name in os.listdir(ckpt_dir):
            entry = os.path.join(ckpt_dir, name)
            if os.path.islink(entry):
                raise RLCheckpointPathError(
                    f"RL checkpoint entry {quote_path(entry)} was refused: it is a link, and a "
                    "save would write through it. Remove the link; nothing was written."
                )

        if model is not None and hasattr(model, "save_pretrained"):
            model.save_pretrained(ckpt_dir)

        has_optimizer = False
        if self.config.include_optimizer_state and optimizer is not None:
            opt_out = os.path.join(ckpt_dir, "optimizer.pt")
            try:
                import torch

                optimizer_state = optimizer.state_dict()
                if _is_plain_state(optimizer_state):
                    # Atomic write: torch.save straight to opt_out could leave a
                    # truncated file if interrupted. Stage to .tmp then rename.
                    tmp_out = opt_out + ".tmp"
                    torch.save(optimizer_state, tmp_out)
                    os.replace(tmp_out, opt_out)
                    has_optimizer = True
                else:
                    # A restore reads this file with weights_only=True and refuses
                    # anything else: do not write what it would refuse.
                    logger.warning(
                        "RL checkpoint step %d: optimizer state not saved because it "
                        "holds objects other than tensors and plain containers, which "
                        "a restore would refuse to load. The checkpoint holds the "
                        "adapter only.",
                        int(step),
                    )
            except Exception:  # noqa: BLE001 — best-effort, manifest reflects it
                has_optimizer = False

        manifest = RLCheckpointState(
            step=int(step),
            checkpoint_dir=ckpt_dir,
            task=self.task,
            has_optimizer=has_optimizer,
            # #808: like has_optimizer, report what this save wrote. Nothing
            # writes reference-model or rollout-buffer state, whatever the
            # include_* flags say, so the manifest must not claim either.
            has_ref_model=False,
            has_rollout_buffer=False,
            soup_version=self.soup_version,
        )
        atomic_write_text(
            json.dumps(manifest.to_dict(), indent=2),
            os.path.join(ckpt_dir, "manifest.json"),
        )
        self._saved.append(int(step))
        self._prune()
        return ckpt_dir

    def restore_checkpoint(self, *, step: int, model, optimizer) -> bool:
        """Reload a saved checkpoint's PEFT adapter + optimizer state (v0.71.26).

        Used by the reward-hack mitigation rollback ladder to hop back to the
        last-good checkpoint. Reloads the adapter via
        ``set_peft_model_state_dict`` and the optimizer via ``load_state_dict``.
        Best-effort — returns ``True`` when at least one artifact was restored,
        ``False`` otherwise, and NEVER raises (rollback must not crash the run).

        Nothing is read unless the checkpoint directory resolves inside the run directory
        (the adapter and the optimizer state come from the same directory). The optimizer
        state is read from ``optimizer.pt`` only when this callback's config includes
        optimizer state, and only through :func:`load_optimizer_state`
        (``weights_only=True``). A refusal is logged by name and skipped; the optimizer is
        left untouched.
        """
        ckpt_dir = os.path.join(self._ckpt_root(), f"step-{int(step)}")
        if not os.path.isdir(ckpt_dir):
            return False
        if not is_under(ckpt_dir, self.output_dir):
            logger.warning(
                "%s", _outside_run_dir_message(ckpt_dir, self.output_dir, "nothing was loaded")
            )
            return False
        restored = False
        if model is not None:
            try:
                from peft import (
                    PeftModel,
                    load_peft_weights,
                    set_peft_model_state_dict,
                )

                if isinstance(model, PeftModel):
                    set_peft_model_state_dict(model, load_peft_weights(ckpt_dir))
                    restored = True
            except Exception:  # noqa: BLE001 — best-effort restore, never crash
                pass
        if optimizer is not None and self.config.include_optimizer_state:
            opt_path = os.path.join(ckpt_dir, "optimizer.pt")
            if self._restore_optimizer_state(opt_path, optimizer):
                restored = True
        return restored

    def _restore_optimizer_state(self, opt_path: str, optimizer) -> bool:
        """Apply ``opt_path`` to ``optimizer``; True when applied. Never raises."""
        try:
            # The file has to be one this run wrote: refuse a symlinked optimizer.pt
            # (security review HIGH #1: a link swapped in between save and restore). A
            # linked rl-checkpoints/ or step-N/ directory was refused by the caller. The
            # strict loader below is what stops a pickle from running.
            if os.path.islink(opt_path):
                logger.warning(
                    "%s", _refusal_message(opt_path, "it is a symlink (possible tampering)")
                )
                return False
            if not os.path.isfile(opt_path):
                return False
            try:
                state = load_optimizer_state(opt_path)
            except RLCheckpointLoadError as exc:
                logger.warning("%s", exc)
                return False
            try:
                optimizer.load_state_dict(state)
            except Exception as exc:  # noqa: BLE001 — a mismatched state is not a crash
                logger.warning(
                    "RL checkpoint optimizer state %s was read but could not be applied "
                    "to the optimizer (%s).",
                    quote_path(opt_path),
                    type(exc).__name__,
                )
                return False
            return True
        except Exception:  # noqa: BLE001 — rollback must never crash the run
            return False

    def _load_manifest(self, step: int) -> RLCheckpointState:
        """Read a bounded, contained manifest even for adapter-only recovery."""
        from soup_cli.utils.paths import open_no_follow

        directory = os.path.join(self._ckpt_root(), f"step-{step}")
        if not is_under(directory, self.output_dir):
            raise RLCheckpointLoadError(
                _outside_run_dir_message(directory, self.output_dir, "nothing was loaded")
            )
        path = os.path.join(directory, "manifest.json")
        flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
        with os.fdopen(open_no_follow(path, flags), "rb") as handle:
            if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                raise RLCheckpointLoadError("RL checkpoint manifest must be a regular file")
            encoded = handle.read(_MAX_MANIFEST_BYTES + 1)
        if len(encoded) > _MAX_MANIFEST_BYTES:
            raise RLCheckpointLoadError("RL checkpoint manifest exceeds 65536 bytes")
        manifest = RLCheckpointState(**json.loads(encoded))
        if (manifest.step != step or manifest.task != self.task
                or os.path.realpath(manifest.checkpoint_dir) != os.path.realpath(directory)):
            raise RLCheckpointLoadError("RL checkpoint manifest does not match the requested step")
        if manifest.has_optimizer and not os.path.isfile(os.path.join(directory, "optimizer.pt")):
            raise RLCheckpointLoadError("RL checkpoint manifest declares a missing optimizer.pt")
        return manifest

    def _restore_components(self, *, step: int, model, optimizer) -> dict:
        """Validate required state before applying it; report partial application failures."""
        from peft import PeftModel, load_peft_weights, set_peft_model_state_dict

        manifest = self._load_manifest(step)
        from soup_cli.utils.rl_distributed import peft_policy

        model = peft_policy(model)
        if not isinstance(model, PeftModel):
            raise RLCheckpointLoadError("RL recovery requires a PEFT policy")
        directory = os.path.join(self._ckpt_root(), f"step-{step}")
        candidates = [os.path.join(directory, name) for name in
                      ("adapter_model.safetensors", "adapter_model.bin")]
        adapter = next((path for path in candidates if os.path.exists(path)), None)
        if (adapter is None or os.path.islink(adapter) or not os.path.isfile(adapter)
                or not is_under(adapter, self.output_dir)):
            raise RLCheckpointLoadError("RL checkpoint adapter is missing or not a contained file")
        weights = load_peft_weights(directory, device="cpu", local_files_only=True)
        # A successful function call with mismatched adapter keys is not a policy restore.
        from peft import get_peft_model_state_dict

        expected = get_peft_model_state_dict(model)
        if (expected.keys() != weights.keys()
                or any(expected[name].shape != weights[name].shape for name in expected)):
            raise RLCheckpointLoadError("RL checkpoint adapter parameters do not match the policy")
        required = manifest.has_optimizer and self.config.include_optimizer_state
        optimizer_state = None
        if required:
            opt_path = os.path.join(directory, "optimizer.pt")
            if optimizer is None:
                raise RLCheckpointLoadError("RL recovery requires a live optimizer")
            if os.path.islink(opt_path):
                raise RLCheckpointLoadError(_refusal_message(opt_path, "it is a symlink"))
            optimizer_state = load_optimizer_state(opt_path)
            _validate_optimizer_layout(optimizer_state, optimizer)
        outcome: dict[str, Any] = {"adapter": False, "optimizer": False, "required": required}
        try:
            set_peft_model_state_dict(model, weights)
            outcome["adapter"] = True
            if required:
                optimizer.load_state_dict(optimizer_state)
                outcome["optimizer"] = True
        except Exception as exc:  # noqa: BLE001 — callers must stop after partial application
            outcome["error"] = strip_control(
                f"RL checkpoint application failed: {type(exc).__name__}: {exc}", single_line=True
            )
        return outcome

    def _prune(self) -> None:
        """Keep the latest published checkpoints and leave incomplete directories in place."""
        import shutil

        root = self._ckpt_root()
        if not os.path.isdir(root):
            return
        entries = []
        for name in os.listdir(root):
            if not name.startswith("step-"):
                continue
            full = os.path.join(root, name)
            if os.path.islink(full) or not os.path.isdir(full):
                continue
            # The manifest is published last, including for adapter-only checkpoints.
            try:
                mode = os.lstat(os.path.join(full, "manifest.json")).st_mode
            except OSError:
                continue
            if stat.S_ISREG(mode):
                entries.append((_step_number(name), full))
        entries.sort(key=lambda t: t[0], reverse=True)
        for step_num, path in entries[self.config.keep_last:]:
            try:
                shutil.rmtree(path)
            except OSError:
                continue
            # Keep the in-memory ledger in sync with disk so a rollback target
            # (max(_saved)) can never point at a deleted checkpoint (v0.71.26
            # code-review HIGH — the reward-hack rollback ladder reads _saved).
            if step_num in self._saved:
                self._saved.remove(step_num)

    def on_step_end(self, args, state, control, model=None, **kwargs):
        """Per-step hook — save a checkpoint on the configured cadence."""
        from soup_cli.utils.rl_distributed import active_group

        distributed = active_group(self._collective_enabled)
        if distributed is not None:
            return self._collective_step(
                distributed, state, control, model, kwargs.get("optimizer")
            )
        try:
            step = int(getattr(state, "global_step", 0) or 0)
            if step <= 0 or step % self.config.save_every_steps != 0:
                return control
            optimizer = kwargs.get("optimizer")
            self.save_checkpoint(step=step, model=model, optimizer=optimizer)
        except RLCheckpointPathError as exc:
            # Training goes on without checkpoints, but say so once: a rollback target
            # that is never saved would otherwise disappear silently.
            if not self._warned_path:
                self._warned_path = True
                logger.warning("%s", exc)
        except Exception:  # noqa: BLE001 — checkpoint failure must not crash run
            pass
        return control

    def _collective_step(self, distributed, state, control, model, optimizer):
        from soup_cli.utils.rl_distributed import exchange, first_error, peft_policy

        step, preparation = -1, {}
        try:
            step = int(state.global_step)
            preparation["due"] = step > 0 and step % self.config.save_every_steps == 0
        except Exception as exc:  # noqa: BLE001 — communicate before branching
            preparation["error"] = f"checkpoint preparation failed: {type(exc).__name__}"
        prepared = exchange(distributed, step, "checkpoint.prepare", preparation)
        error = first_error(prepared)
        if not error and any(entry["due"] != prepared[0]["due"] for entry in prepared):
            error = "checkpoint cadence differs across ranks"
        publication = {}
        if distributed.get_rank() == 0:
            publication = {"saved": list(self._saved), "error": error}
            if not error and prepared[0]["due"]:
                try:
                    model = peft_policy(model)
                    if model is None:
                        raise ValueError("RL checkpoint requires a PEFT policy")
                    self.save_checkpoint(step=step, model=model, optimizer=optimizer)
                    publication["saved"] = list(self._saved)
                except Exception as exc:  # noqa: BLE001 — all ranks learn save failure
                    publication["error"] = f"checkpoint save failed: {type(exc).__name__}"
        published = exchange(distributed, step, "checkpoint.saved", publication)[0]
        self._saved = published["saved"]
        if published.get("error"):
            control.should_training_stop = True
            logger.error("RL collective checkpoint stopped: %s",
                         strip_control(published["error"], single_line=True))
        return control


def build_rl_checkpoint_callback(
    config,
    *,
    output_dir: Optional[str] = None,
    task: str = "grpo",
    soup_version: Optional[str] = None,
) -> "RLCheckpointCallback":
    """Build the live mid-epoch RL checkpoint callback (v0.71.11 #238).

    Lifts the v0.70.0 ``NotImplementedError`` stub. ``output_dir`` is the
    trainer's run directory under which ``rl-checkpoints/`` is created.
    Validates config type at the public boundary (fail-fast policy).
    """
    if not isinstance(config, RLCheckpointConfig):
        raise TypeError(
            f"config must be RLCheckpointConfig, got {type(config).__name__}"
        )
    if output_dir is None:
        raise ValueError("output_dir is required to build the RL checkpoint callback")
    from soup_cli.utils.rl_checkpoint import RLCheckpointCallback

    return RLCheckpointCallback(
        config,
        output_dir=output_dir,
        task=task,
        soup_version=soup_version,
    )


_LAZY_CALLBACKS = {
    "RLCheckpointCallback": _RLCheckpointCallback_body,
}
_BODY_SKIP = frozenset(("__dict__", "__weakref__"))


def __getattr__(name: str):  # PEP 562
    body = _LAZY_CALLBACKS.get(name)
    if body is not None:
        base = _get_trainer_callback_base()
        ns = {k: v for k, v in vars(body).items() if k not in _BODY_SKIP}
        cls = type(name, (base,), ns)
        cls.__module__ = __name__
        cls.__qualname__ = name
        globals()[name] = cls
        return cls
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
