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


def _hub_cache_dir() -> Path:
    from huggingface_hub import constants

    return Path(constants.HF_HUB_CACHE)


def _hub_cache_root(model_dir: Path) -> Path | None:
    """The Hub cache folder, when ``model_dir`` is a snapshot inside it; else None.

    Snapshot files are links into a ``blobs/`` folder outside the snapshot: the
    repo's own (``models--org--name/blobs``) or, in newer caches, one shared at the
    hub level (``<hub>/blobs``). Both are inside the hub cache folder. A directory
    that only looks like a snapshot does not widen the root: it must sit in the
    real Hub cache.
    """
    parent = model_dir.parent
    if parent.name != "snapshots" or not parent.parent.name.startswith("models--"):
        return None
    hub = parent.parent.parent
    try:
        real_cache = os.path.realpath(_hub_cache_dir())
    except Exception:  # noqa: BLE001 - no usable cache means no widening
        return None
    if os.path.realpath(hub) != real_cache:
        return None
    return hub


def _tensor_entries(model_dir: Path, root_dir: Path | None = None) -> dict[str, tuple]:
    """Map each tensor name to (shard path, header entry)."""
    entries: dict[str, tuple] = {}
    for shard in _checkpoint_shards(model_dir, root_dir):
        for name, entry in read_header(str(shard)).items():
            entries[name] = (shard, entry)
    return entries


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


# read_header reports torch dtype names.
_FLOAT_DTYPES = ("float16", "bfloat16", "float32")


def _dominant_float_dtype(entries: dict[str, tuple]) -> str | None:
    counts: dict[str, int] = {}
    for _shard, entry in entries.values():
        if entry.dtype in _FLOAT_DTYPES:
            counts[entry.dtype] = counts.get(entry.dtype, 0) + 1
    return max(counts, key=counts.get) if counts else None


def graft_base_mtp(base_dir: Path, merged_dir: Path) -> int:
    """Copy the base checkpoint's MTP head into a merged checkpoint that lacks one.

    ``transformers`` drops Qwen3.5-style ``mtp.*`` tensors on load, so a merged LoRA
    checkpoint has none. LoRA does not train the head, so the base copy is the one
    that belongs to the merged model. The tensors are cast to the merged
    checkpoint's main floating-point dtype, written to :data:`GRAFT_SHARD` and added
    to the index (created when the merged checkpoint has none). Returns how many
    tensors were grafted; 0 when the merged checkpoint already has MTP tensors or
    the base has none. On any failure the merged directory is left as it was.
    """
    merged = _tensor_entries(merged_dir)
    if any(name.startswith(_MTP_PREFIXES) for name in merged):
        return 0
    base = _tensor_entries(base_dir, _hub_cache_root(base_dir))
    head = {name: shard for name, (shard, _entry) in base.items()
            if name.startswith(_MTP_PREFIXES)}
    if not head:
        return 0
    target = merged_dir / GRAFT_SHARD
    if target.exists():
        raise ValueError(f"{GRAFT_SHARD} already exists in {merged_dir}")

    index_path = merged_dir / "model.safetensors.index.json"
    if index_path.exists():
        payload = _read_metadata(index_path, 32 * 1024 * 1024)
        weight_map = payload.get("weight_map") if isinstance(payload, dict) else None
        if not isinstance(weight_map, dict):
            raise ValueError("safetensors index must contain a weight_map object")
        weight_map = dict(weight_map)
        metadata = payload.get("metadata")
        if not isinstance(metadata, dict):
            metadata = {}
        index_before = index_path.read_bytes()
    else:
        weight_map = {name: shard.name for name, (shard, _entry) in merged.items()}
        metadata = {}
        index_before = None

    from safetensors import safe_open
    from safetensors.torch import save_file

    dtype = _dominant_float_dtype(merged)
    tensors = {}
    for name, shard in head.items():
        with safe_open(str(shard), "pt") as handle:
            tensors[name] = _cast(handle.get_tensor(name), dtype).contiguous()
    for name in tensors:
        weight_map[name] = GRAFT_SHARD

    shard_tmp = merged_dir / (GRAFT_SHARD + ".tmp")
    index_tmp = merged_dir / "model.safetensors.index.json.tmp"
    try:
        save_file(tensors, str(shard_tmp), metadata={"format": "pt"})
        index_tmp.write_text(
            json.dumps({"metadata": metadata, "weight_map": dict(sorted(weight_map.items()))}),
            encoding="utf-8",
        )
        os.replace(shard_tmp, target)
        os.replace(index_tmp, index_path)
    except BaseException:
        for leftover in (shard_tmp, index_tmp, target):
            leftover.unlink(missing_ok=True)
        if index_before is None:
            index_path.unlink(missing_ok=True)
        else:
            index_path.write_bytes(index_before)
        raise
    return len(tensors)


def _cast(tensor, dtype: str | None):
    if dtype not in _FLOAT_DTYPES:
        return tensor
    import torch

    return tensor.to(getattr(torch, dtype))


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
            # The converter imports transformers before printing help: ~20 s measured
            # on a Windows laptop (2026-11-30), so 15 s refused a capable converter.
            timeout=120,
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
