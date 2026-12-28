"""ReLoRA training-state checkpoints (#3704).

A ReLoRA run cannot resume from an adapter-only checkpoint: restarts merge
the low-rank update into the frozen base weights in place and keep the LR
re-warmup position in the callback, and neither survives an adapter save.
A ReLoRA training-state checkpoint is therefore a bundle inside an ordinary
HF ``checkpoint-N`` directory:

* ``relora_base.safetensors`` — the accumulated base weights of the LoRA
  modules (the rest of the base is unchanged from the run's base model).
* ``relora_adapter.safetensors`` — the current adapter factors. A restart
  re-initializes them with fresh random draws, so the values at a
  checkpoint exist nowhere else; without them a resumed run restarts
  from the initial factors and diverges.
* ``relora_state.json`` — a versioned manifest (policy, step, layouts).
* the HF files themselves — the adapter, optimizer/scheduler state, RNG and
  ``trainer_state.json``, which carries the callback state via the
  ``ExportableState`` mechanism (see :class:`soup_cli.utils.relora.ReLoRACallback`).

The manifest is written last, so a directory only counts as a bundle when it
is complete. Every read validates before anything is applied: a missing,
corrupt or mismatched bundle refuses the resume before another update.
"""

from __future__ import annotations

import json
import os
from typing import Any, Optional

RELORA_STATE_VERSION = 1
RELORA_STATE_FORMAT = "soup-relora-training-state"
RELORA_STATE_FILENAME = "relora_state.json"
RELORA_BASE_FILENAME = "relora_base.safetensors"
RELORA_ADAPTER_FILENAME = "relora_adapter.safetensors"


class ReLoRACheckpointError(ValueError):
    """A ReLoRA training-state checkpoint is missing, corrupt or mismatched."""


def _policy_fields(policy: Any) -> dict:
    """The four policy fields as a plain JSON dict, from a policy or a dict."""
    if isinstance(policy, dict):
        source = policy
    else:
        source = {
            "steps": getattr(policy, "steps"),
            "warmup_ratio": getattr(policy, "warmup_ratio"),
            "reset_optimizer": getattr(policy, "reset_optimizer"),
            "prune_ratio": getattr(policy, "prune_ratio"),
        }
    return {
        "steps": int(source["steps"]),
        "warmup_ratio": float(source["warmup_ratio"]),
        "reset_optimizer": bool(source["reset_optimizer"]),
        "prune_ratio": float(source["prune_ratio"]),
    }


def _base_weight_items(model: Any) -> Any:
    """``(state-dict name, base weight)`` for each LoRA module's base.

    Matching is by parameter identity (``named_parameters`` yields the same
    objects the modules hold), so a wrapped or renamed model still resolves.
    A weight shared by two modules (tied) is yielded once.
    """
    from soup_cli.utils.relora import _iter_lora_modules, _resolve_base_weight

    names = {id(param): name for name, param in model.named_parameters()}
    seen: set[str] = set()
    for module, _adapter in _iter_lora_modules(model):
        base = _resolve_base_weight(module)
        name = names.get(id(base))
        if name is None:
            raise ReLoRACheckpointError(
                "ReLoRA base weight on "
                f"{type(module).__name__} has no parameter name; "
                "it cannot be checkpointed"
            )
        if name in seen:
            continue
        seen.add(name)
        yield name, base


def relora_base_layout(model: Any) -> dict[str, dict[str, Any]]:
    """The LoRA modules' base weights, keyed by state-dict name."""
    return {
        name: {"shape": [int(dim) for dim in base.shape], "dtype": str(base.dtype)}
        for name, base in _base_weight_items(model)
    }


def relora_base_state(model: Any) -> dict[str, Any]:
    """The LoRA modules' base weights as detached CPU tensors, keyed by name.

    Cloned: safetensors refuses tensors that share storage (tied weights),
    and a checkpoint must not alias the live model.
    """
    return {
        name: base.detach().to("cpu").contiguous().clone()
        for name, base in _base_weight_items(model)
    }


def _adapter_weight_items(model: Any) -> Any:
    """``(state-dict name, adapter weight)`` for each LoRA module's A/B factors.

    Matching is by parameter identity, as in :func:`_base_weight_items`.
    """
    from soup_cli.utils.relora import _iter_lora_modules, _resolve_lora_weight

    names = {id(param): name for name, param in model.named_parameters()}
    for module, adapter in _iter_lora_modules(model):
        for attr in ("lora_A", "lora_B"):
            try:
                weight = _resolve_lora_weight(module, attr, adapter)
            except RuntimeError as exc:
                raise ReLoRACheckpointError(
                    f"ReLoRA adapter weight {attr} on "
                    f"{type(module).__name__} cannot be checkpointed: {exc}"
                ) from exc
            name = names.get(id(weight))
            if name is None:
                raise ReLoRACheckpointError(
                    "ReLoRA adapter weight on "
                    f"{type(module).__name__} has no parameter name; "
                    "it cannot be checkpointed"
                )
            yield name, weight


def relora_adapter_layout(model: Any) -> dict[str, dict[str, Any]]:
    """The LoRA modules' adapter weights, keyed by state-dict name."""
    return {
        name: {"shape": [int(dim) for dim in weight.shape], "dtype": str(weight.dtype)}
        for name, weight in _adapter_weight_items(model)
    }


def relora_adapter_state(model: Any) -> dict[str, Any]:
    """The LoRA modules' adapter weights as detached CPU tensors, keyed by name.

    Cloned: a checkpoint must not alias the live model.
    """
    return {
        name: weight.detach().to("cpu").contiguous().clone()
        for name, weight in _adapter_weight_items(model)
    }


def _layout_entries(state: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """A saved weight dict as manifest entries (shape and dtype per key)."""
    return {
        key: {"shape": [int(dim) for dim in tensor.shape], "dtype": str(tensor.dtype)}
        for key, tensor in state.items()
    }


def _atomic_write_bytes(path: str, data: bytes) -> None:
    tmp = path + ".tmp"
    with open(tmp, "wb") as handle:
        handle.write(data)
    os.replace(tmp, path)


def save_relora_training_state(
    model: Any, callback: Any, checkpoint_dir: str, global_step: int
) -> None:
    """Write the bundle into ``checkpoint_dir``: base, adapter, then manifest.

    The manifest goes last, so a directory without one is an ordinary adapter
    checkpoint, never a half-written bundle. Raises
    :class:`ReLoRACheckpointError` when there is nothing to save.
    """
    from safetensors.torch import save_file

    base = relora_base_state(model)
    if not base:
        raise ReLoRACheckpointError(
            "no LoRA base weights found to checkpoint; the model has no "
            "linear LoRA modules"
        )
    adapter = relora_adapter_state(model)
    if not adapter:
        raise ReLoRACheckpointError(
            "no LoRA adapter weights found to checkpoint; the model has no "
            "linear LoRA modules"
        )
    base_path = os.path.join(checkpoint_dir, RELORA_BASE_FILENAME)
    tmp_base = base_path + ".tmp"
    save_file(base, tmp_base)
    os.replace(tmp_base, base_path)
    adapter_path = os.path.join(checkpoint_dir, RELORA_ADAPTER_FILENAME)
    tmp_adapter = adapter_path + ".tmp"
    save_file(adapter, tmp_adapter)
    os.replace(tmp_adapter, adapter_path)
    manifest = {
        "format": RELORA_STATE_FORMAT,
        "version": RELORA_STATE_VERSION,
        "global_step": int(global_step),
        "policy": _policy_fields(callback.policy),
        "base": _layout_entries(base),
        "adapter": _layout_entries(adapter),
    }
    _atomic_write_bytes(
        os.path.join(checkpoint_dir, RELORA_STATE_FILENAME),
        json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8"),
    )


def read_relora_manifest(checkpoint_dir: str) -> dict:
    """Read and parse the bundle manifest, or raise."""
    path = os.path.join(checkpoint_dir, RELORA_STATE_FILENAME)
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except FileNotFoundError as exc:
        raise ReLoRACheckpointError(
            f"no ReLoRA training-state manifest at {path}: this checkpoint "
            "holds an adapter only, not a ReLoRA training state"
        ) from exc
    except (OSError, ValueError) as exc:
        raise ReLoRACheckpointError(
            f"could not read ReLoRA training-state manifest at {path}: {exc}"
        ) from exc
    if not isinstance(data, dict):
        raise ReLoRACheckpointError(
            f"ReLoRA training-state manifest at {path} is not a JSON object"
        )
    return data


def validate_relora_manifest(
    manifest: dict, policy: Any, checkpoint_dir: str
) -> None:
    """Check a manifest against this run's policy and layout. Raises on mismatch."""
    if manifest.get("format") != RELORA_STATE_FORMAT:
        raise ReLoRACheckpointError(
            "ReLoRA training-state manifest has format "
            f"{manifest.get('format')!r}, expected {RELORA_STATE_FORMAT!r}"
        )
    version = manifest.get("version")
    if type(version) is not int or version != RELORA_STATE_VERSION:
        raise ReLoRACheckpointError(
            "unsupported ReLoRA training-state version "
            f"{version!r}, expected {RELORA_STATE_VERSION}"
        )
    expected_policy = _policy_fields(policy)
    if manifest.get("policy") != expected_policy:
        raise ReLoRACheckpointError(
            "ReLoRA training-state policy "
            f"{manifest.get('policy')!r} does not match this run's policy "
            f"{expected_policy!r}"
        )
    step = manifest.get("global_step")
    if type(step) is not int or step < 0:
        raise ReLoRACheckpointError(
            f"ReLoRA training-state manifest has invalid global_step {step!r}"
        )
    dirname = os.path.basename(os.path.normpath(checkpoint_dir))
    if dirname.startswith("checkpoint-") and dirname.split("-", 1)[1].isdigit():
        if step != int(dirname.split("-", 1)[1]):
            raise ReLoRACheckpointError(
                f"ReLoRA training-state manifest says global_step {step}, "
                f"but the directory is {dirname}"
            )
    base = manifest.get("base")
    if not isinstance(base, dict) or not base:
        raise ReLoRACheckpointError(
            "ReLoRA training-state manifest has no base weights recorded"
        )
    for key, entry in base.items():
        if not isinstance(entry, dict) or not isinstance(
            entry.get("shape"), list
        ) or not isinstance(entry.get("dtype"), str):
            raise ReLoRACheckpointError(
                f"ReLoRA training-state manifest has an invalid base entry for {key!r}"
            )
    adapter = manifest.get("adapter")
    if not isinstance(adapter, dict) or not adapter:
        raise ReLoRACheckpointError(
            "ReLoRA training-state manifest has no adapter weights recorded"
        )
    for key, entry in adapter.items():
        if not isinstance(entry, dict) or not isinstance(
            entry.get("shape"), list
        ) or not isinstance(entry.get("dtype"), str):
            raise ReLoRACheckpointError(
                f"ReLoRA training-state manifest has an invalid adapter entry for {key!r}"
            )


def is_relora_training_state_checkpoint(checkpoint_dir: str) -> bool:
    """Torch-free check: does ``checkpoint_dir`` hold a readable bundle manifest?"""
    try:
        manifest = read_relora_manifest(checkpoint_dir)
    except ReLoRACheckpointError:
        return False
    return (
        manifest.get("format") == RELORA_STATE_FORMAT
        and manifest.get("version") == RELORA_STATE_VERSION
    )


def relora_resume_refusal(policy: Any, checkpoint_dir: str) -> Optional[str]:
    """Torch-free gate for ``train.py``: None when the bundle can resume this run."""
    try:
        manifest = read_relora_manifest(checkpoint_dir)
    except ReLoRACheckpointError as exc:
        return (
            "ReLoRA runs can resume only from a ReLoRA training-state "
            f"checkpoint: {exc}. Remove training.relora_steps or start a "
            "fresh run."
        )
    try:
        validate_relora_manifest(manifest, policy, checkpoint_dir)
    except ReLoRACheckpointError as exc:
        return (
            "ReLoRA training-state checkpoint at "
            f"{checkpoint_dir} cannot resume this run: {exc}. Remove "
            "training.relora_steps or start a fresh run."
        )
    return None


def read_trainer_state(checkpoint_dir: str) -> dict:
    """Read ``trainer_state.json`` from a checkpoint directory, or raise."""
    path = os.path.join(checkpoint_dir, "trainer_state.json")
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except FileNotFoundError as exc:
        raise ReLoRACheckpointError(
            f"no trainer state at {path}; the checkpoint is incomplete"
        ) from exc
    except (OSError, ValueError) as exc:
        raise ReLoRACheckpointError(f"could not read trainer state at {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ReLoRACheckpointError(f"trainer state at {path} is not a JSON object")
    return data


def read_relora_callback_state(checkpoint_dir: str, policy: Any) -> dict:
    """Validate the saved ReLoRA callback entry and return its attributes.

    The entry lives in ``trainer_state.json`` under
    ``stateful_callbacks.ReLoRACallback`` (HF ``ExportableState``). The
    policy must match this run's, and the step must match the manifest's.
    """
    manifest = read_relora_manifest(checkpoint_dir)
    trainer_state = read_trainer_state(checkpoint_dir)
    if trainer_state.get("global_step") != manifest.get("global_step"):
        raise ReLoRACheckpointError(
            "ReLoRA training-state manifest says global_step "
            f"{manifest.get('global_step')!r}, but trainer state says "
            f"{trainer_state.get('global_step')!r}"
        )
    callbacks = trainer_state.get("stateful_callbacks")
    if not isinstance(callbacks, dict):
        raise ReLoRACheckpointError(
            "trainer state has no saved callback states; this checkpoint "
            "was not written by a ReLoRA training-state run"
        )
    entry = callbacks.get("ReLoRACallback")
    if not isinstance(entry, dict):
        raise ReLoRACheckpointError(
            "trainer state has no saved ReLoRA callback state; this "
            "checkpoint was not written by a ReLoRA training-state run"
        )
    args = entry.get("args")
    saved_policy = args.get("policy") if isinstance(args, dict) else None
    if saved_policy != _policy_fields(policy):
        raise ReLoRACheckpointError(
            "saved ReLoRA callback policy "
            f"{saved_policy!r} does not match this "
            f"run's policy {_policy_fields(policy)!r}"
        )
    attributes = entry.get("attributes")
    if not isinstance(attributes, dict):
        raise ReLoRACheckpointError("saved ReLoRA callback state is invalid")
    expected = {"fire_count", "_warmup_steps_total", "_warmup_steps_done", "_warmup_target_lrs"}
    if set(attributes) != expected:
        raise ReLoRACheckpointError(
            "saved ReLoRA callback state has unexpected fields "
            f"{sorted(attributes)!r}"
        )
    if type(attributes["fire_count"]) is not int or attributes["fire_count"] < 0:
        raise ReLoRACheckpointError(
            "saved ReLoRA callback state has an invalid fire_count "
            f"{attributes['fire_count']!r}"
        )
    if attributes["_warmup_steps_total"] is not None and (
        type(attributes["_warmup_steps_total"]) is not int
        or attributes["_warmup_steps_total"] <= 0
    ):
        raise ReLoRACheckpointError(
            "saved ReLoRA callback state has an invalid warmup step count "
            f"{attributes['_warmup_steps_total']!r}"
        )
    if type(attributes["_warmup_steps_done"]) is not int or attributes["_warmup_steps_done"] < 0:
        raise ReLoRACheckpointError(
            "saved ReLoRA callback state has an invalid warmup position "
            f"{attributes['_warmup_steps_done']!r}"
        )
    if (
        attributes["_warmup_steps_total"] is not None
        and attributes["_warmup_steps_done"] > attributes["_warmup_steps_total"]
    ):
        raise ReLoRACheckpointError(
            "saved ReLoRA callback state has warmup position "
            f"{attributes['_warmup_steps_done']} past its warmup length "
            f"{attributes['_warmup_steps_total']}"
        )
    target_lrs = attributes["_warmup_target_lrs"]
    if target_lrs is not None and (
        not isinstance(target_lrs, list)
        or not all(
            isinstance(rate, (int, float)) and not isinstance(rate, bool)
            for rate in target_lrs
        )
    ):
        raise ReLoRACheckpointError(
            "saved ReLoRA callback state has invalid warmup target rates"
        )
    return attributes


def _load_and_validate_state_file(
    checkpoint_dir: str,
    manifest: dict,
    filename: str,
    section: str,
    layout: dict[str, dict[str, Any]],
    label: str,
) -> dict[str, Any]:
    """Load one saved weight file and validate keys, shapes and dtypes.

    ``label`` is ``"base"`` or ``"adapter"`` for the error messages.
    Returns the tensors without touching the model.
    """
    from safetensors.torch import load_file

    path = os.path.join(checkpoint_dir, filename)
    if not os.path.isfile(path):
        raise ReLoRACheckpointError(
            f"ReLoRA training-state checkpoint is missing its {label} weights at {path}"
        )
    try:
        saved = load_file(path)
    except Exception as exc:  # noqa: BLE001 — safetensors raises several types
        raise ReLoRACheckpointError(
            f"could not load ReLoRA {label} weights at {path}: {exc}"
        ) from exc
    recorded = manifest.get(section, {})
    if set(saved) != set(recorded):
        raise ReLoRACheckpointError(
            f"ReLoRA {label} weights do not match the manifest: saved keys "
            f"{sorted(saved)!r} against recorded {sorted(recorded)!r}"
        )
    if set(saved) != set(layout):
        raise ReLoRACheckpointError(
            f"ReLoRA {label} weights do not match this model's LoRA {label} layout: "
            f"saved keys {sorted(saved)!r} against current {sorted(layout)!r}"
        )
    for key, tensor in saved.items():
        expected = layout[key]
        if [int(dim) for dim in tensor.shape] != expected["shape"]:
            raise ReLoRACheckpointError(
                f"ReLoRA {label} weight {key!r} has shape "
                f"{tuple(tensor.shape)}, expected {tuple(expected['shape'])}"
            )
        if str(tensor.dtype) != expected["dtype"]:
            raise ReLoRACheckpointError(
                f"ReLoRA {label} weight {key!r} has dtype {tensor.dtype}, "
                f"expected {expected['dtype']}"
            )
    return saved


def _restore_state_file(
    model: Any,
    checkpoint_dir: str,
    manifest: dict,
    filename: str,
    section: str,
    layout: dict[str, dict[str, Any]],
    label: str,
) -> None:
    """Load one saved weight file into ``model`` in place, after validation.

    ``load_state_dict`` copies into the existing parameters, so the optimizer
    keeps its parameter objects.
    """
    saved = _load_and_validate_state_file(
        checkpoint_dir, manifest, filename, section, layout, label
    )
    model.load_state_dict(saved, strict=False)


def validate_relora_restore(model: Any, checkpoint_dir: str, manifest: dict) -> None:
    """Validate both saved weight files against this model's layouts.

    Checks keys, shapes and dtypes without touching the model, so a failed
    restore leaves it untouched. Call before :func:`restore_relora_base`
    and :func:`restore_relora_adapter`: restoring the base first and then
    failing on the adapter would leave the model half-restored.
    """
    _load_and_validate_state_file(
        checkpoint_dir,
        manifest,
        RELORA_BASE_FILENAME,
        "base",
        relora_base_layout(model),
        "base",
    )
    _load_and_validate_state_file(
        checkpoint_dir,
        manifest,
        RELORA_ADAPTER_FILENAME,
        "adapter",
        relora_adapter_layout(model),
        "adapter",
    )


def restore_relora_base(model: Any, checkpoint_dir: str, manifest: dict) -> None:
    """Load the saved base weights into ``model`` in place, after validation."""
    _restore_state_file(
        model,
        checkpoint_dir,
        manifest,
        RELORA_BASE_FILENAME,
        "base",
        relora_base_layout(model),
        "base",
    )


def restore_relora_adapter(model: Any, checkpoint_dir: str, manifest: dict) -> None:
    """Load the saved adapter weights into ``model`` in place, after validation.

    The factors a restart re-initialized are random draws, so only the saved
    values reproduce the run — the initial factors would silently diverge it.
    """
    _restore_state_file(
        model,
        checkpoint_dir,
        manifest,
        RELORA_ADAPTER_FILENAME,
        "adapter",
        relora_adapter_layout(model),
        "adapter",
    )
