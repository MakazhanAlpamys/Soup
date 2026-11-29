"""Decide whether the saved checkpoint needs llama.cpp's no-MTP conversion."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

from soup_cli.utils.safetensors_reader import read_header


def _read_metadata(path: Path, limit: int) -> object:
    with path.open("rb") as handle:
        raw = handle.read(limit + 1)
    if len(raw) > limit:
        raise ValueError(f"{path.name} exceeds the {limit}-byte metadata limit")
    return json.loads(raw)


def _checkpoint_shards(model_dir: Path, root_dir: Path | None = None) -> list[Path]:
    index = model_dir / "model.safetensors.index.json"
    if index.exists():
        payload = _read_metadata(index, 32 * 1024 * 1024)
        mapping = payload.get("weight_map") if isinstance(payload, dict) else None
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError("safetensors index must contain a nonempty weight_map")
        names = set(mapping.values())
        root = os.path.realpath(root_dir if root_dir is not None else model_dir)
        shards = []
        for name in sorted(names):
            if not isinstance(name, str) or not name.endswith(".safetensors"):
                raise ValueError("safetensors index contains an invalid shard filename")
            candidate = os.path.realpath(model_dir / name)
            if os.path.commonpath([root, candidate]) != root:
                raise ValueError("safetensors index shard escapes the model directory")
            shards.append(Path(candidate))
        return shards
    single = model_dir / "model.safetensors"
    shards = [single] if single.exists() else sorted(model_dir.glob("*.safetensors"))
    if not shards:
        raise ValueError("no safetensors checkpoint found")
    return shards


GRAFT_SHARD = "model-mtp-graft.safetensors"
_MTP_PREFIXES = ("mtp.", "model.mtp.")


def _hub_cache_root(model_dir: Path) -> Path | None:
    """The Hub cache folder that holds a snapshot (``<hub>/models--org--name/...``).

    Snapshot files are links into a ``blobs/`` folder outside the snapshot: the
    repo's own (``models--org--name/blobs``) or, in newer caches, one shared at
    the hub level (``<hub>/blobs``). Both are inside the hub cache folder.
    """
    parent = model_dir.parent
    if parent.name == "snapshots" and parent.parent.name.startswith("models--"):
        return parent.parent.parent
    return None


def _tensor_names(model_dir: Path, root_dir: Path | None = None) -> dict[str, Path]:
    names: dict[str, Path] = {}
    for shard in _checkpoint_shards(model_dir, root_dir):
        for name in read_header(str(shard)):
            names[name] = shard
    return names


def resolve_base_checkpoint(base_model: str, *, revision: str | None = None) -> Path | None:
    """Return the local directory holding the base model's safetensors, or None.

    A local directory is used as given. A Hub id is looked up in the local cache only,
    since the merge has just loaded it; this never downloads.
    """
    local = Path(base_model)
    if local.is_dir():
        return local
    try:
        from huggingface_hub import snapshot_download

        path = snapshot_download(
            base_model,
            revision=revision,
            local_files_only=True,
            allow_patterns=["*.json", "*.safetensors"],
        )
    except Exception:  # noqa: BLE001 - any lookup failure means "not available"
        return None
    return Path(path)


def graft_base_mtp(base_dir: Path, merged_dir: Path) -> int:
    """Copy the base checkpoint's MTP head into a merged checkpoint that lacks one.

    ``transformers`` drops Qwen3.5-style ``mtp.*`` tensors on load, so a merged LoRA
    checkpoint has none. LoRA does not train the head, so the base copy is the one
    that belongs to the merged model. The tensors are cast to the merged
    checkpoint's dtype, written to :data:`GRAFT_SHARD` and added to the index
    (created when the merged checkpoint is a single file). Returns how many
    tensors were grafted; 0 when the merged checkpoint already has MTP tensors or
    the base has none.
    """
    merged_names = _tensor_names(merged_dir)
    if any(name.startswith(_MTP_PREFIXES) for name in merged_names):
        return 0
    base_names = _tensor_names(base_dir, _hub_cache_root(base_dir))
    head = {name: shard for name, shard in base_names.items() if name.startswith(_MTP_PREFIXES)}
    if not head:
        return 0
    target = merged_dir / GRAFT_SHARD
    if target.exists():
        raise ValueError(f"{GRAFT_SHARD} already exists in {merged_dir}")

    from safetensors import safe_open
    from safetensors.torch import save_file

    dtype = None
    reference = next(iter(merged_names.items()), None)
    if reference is not None:
        with safe_open(str(reference[1]), "pt") as handle:
            dtype = handle.get_slice(reference[0]).get_dtype()
    tensors = {}
    for name, shard in head.items():
        with safe_open(str(shard), "pt") as handle:
            tensor = handle.get_tensor(name)
        tensors[name] = _cast(tensor, dtype).contiguous()

    index_path = merged_dir / "model.safetensors.index.json"
    if index_path.exists():
        payload = _read_metadata(index_path, 32 * 1024 * 1024)
        weight_map = dict(payload["weight_map"])
        metadata = payload.get("metadata") or {}
    else:
        weight_map = {name: shard.name for name, shard in merged_names.items()}
        metadata = {}
    save_file(tensors, str(target), metadata={"format": "pt"})
    for name in tensors:
        weight_map[name] = GRAFT_SHARD
    tmp = index_path.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps({"metadata": metadata, "weight_map": dict(sorted(weight_map.items()))}),
        encoding="utf-8",
    )
    os.replace(tmp, index_path)
    return len(tensors)


_SAFETENSORS_DTYPES = {"F16": "float16", "BF16": "bfloat16", "F32": "float32"}


def _cast(tensor, dtype: str | None):
    name = _SAFETENSORS_DTYPES.get(dtype or "")
    if name is None:
        return tensor
    import torch

    return tensor.to(getattr(torch, name))


def needs_no_mtp(model_dir: Path, converter: Path) -> bool:
    """Inspect headers only; never edit config or load tensor payloads.

    A declared zero is included: changing the declaration to zero is a known
    unsuccessful workaround for converters that assert a positive MTP count.
    """
    try:
        config = _read_metadata(model_dir / "config.json", 1024 * 1024)
        if not isinstance(config, dict):
            raise ValueError("config.json must contain an object")
        text = config.get("text_config")
        if text is not None and not isinstance(text, dict):
            raise ValueError("text_config must contain an object")
        effective = text if isinstance(text, dict) and "mtp_num_hidden_layers" in text else config
        if "mtp_num_hidden_layers" not in effective:
            return False
        count = effective["mtp_num_hidden_layers"]
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError("mtp_num_hidden_layers must be a nonnegative integer")
        # Validate every shard, even after finding MTP: unreadable metadata must
        # not silently select a conversion mode for an incomplete checkpoint.
        names = set()
        for shard in _checkpoint_shards(model_dir):
            names.update(read_header(str(shard)))
    except (OSError, ValueError, TypeError) as exc:
        raise ValueError(f"Cannot inspect MTP safetensors metadata: {exc}") from exc

    if any(name.startswith(("mtp.", "model.mtp.")) for name in names):
        return False
    try:
        result = subprocess.run(
            [sys.executable, str(converter), "--help"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        supported = result.returncode == 0 and re.search(
            r"(?<![\w-])--no-mtp(?![\w-])",
            result.stdout + "\n" + result.stderr,
        )
    except (OSError, UnicodeError, subprocess.TimeoutExpired):
        supported = False
    if not supported:
        raise ValueError(
            "MTP is declared but no MTP tensors were saved. The selected converter "
            "does not advertise --no-mtp successfully; use --llama-cpp with a "
            "compatible llama.cpp checkout supporting --no-mtp."
        )
    return True
