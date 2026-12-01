"""Local adapter/tokenizer/sidecar publications; base weights remain external."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import stat
import tempfile
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

SIDECAR = "embedding_model.json"
WEIGHTS = "embedding_adapters.safetensors"
ARTIFACT = "mlx_embedding"
MAX_JSON = 4 * 1024 * 1024
MAX_TOKENIZER = 16 * 1024 * 1024


def fail(member: str, reason: str) -> ValueError:
    from soup_cli.utils.terminal import for_terminal

    return ValueError(f"MLX embedding {for_terminal(ascii(member))[:240]}: {reason}.")


@contextmanager
def checked_file(path: Path, *, cache: bool = False) -> Iterator[Any]:
    from soup_cli.utils.paths import open_no_follow, refuse_linked_dirs

    # Only the operator-selected base may use HF cache links. Published artifacts
    # and their tokenizer assets never inherit that exception.
    chosen = Path(os.path.realpath(path)) if cache else path
    for parent in (chosen.parent, *chosen.parent.parents):
        refuse_linked_dirs(parent)
        if parent == Path.cwd() or parent == Path("."):
            break
    descriptor = open_no_follow(chosen, os.O_RDONLY | getattr(os, "O_BINARY", 0)
                                | getattr(os, "O_NONBLOCK", 0), check_parent=True,
                                refuse_hardlink=not cache)
    with os.fdopen(descriptor, "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise fail(path.name, "expected a regular file")
        yield stream


def _pairs(items: list) -> dict:
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def decode_json(raw: bytes) -> dict:
    def reject(value: str) -> None:
        raise ValueError(f"nonfinite JSON constant {value}")

    value = json.loads(raw, object_pairs_hook=_pairs, parse_constant=reject)
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")

    def finite(item: Any) -> None:
        if isinstance(item, float) and not math.isfinite(item):
            raise ValueError("nonfinite JSON number")
        if isinstance(item, dict):
            for child in item.values():
                finite(child)
        elif isinstance(item, list):
            for child in item:
                finite(child)

    finite(value)
    return value


def read_json(path: Path, *, cache: bool = False) -> dict:
    try:
        with checked_file(path, cache=cache) as stream:
            raw = stream.read(MAX_JSON + 1)
        if len(raw) > MAX_JSON:
            raise ValueError("JSON exceeds 4 MiB")
        return decode_json(raw)
    except (OSError, ValueError, UnicodeError, RecursionError) as exc:
        raise fail(path.name, "unreadable or invalid bounded JSON") from exc


def identity(stream: Any) -> dict:
    digest = hashlib.sha256()
    size = 0
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        size += len(chunk)
        digest.update(chunk)
    stream.seek(0)
    return {"size": size, "sha256": digest.hexdigest()}


def member(root: Path, name: str) -> Path:
    if not isinstance(name, str) or not name or any(x in name for x in ("/", "\\", ":")):
        raise fail(str(name), "expected a single relative filename")
    if name in (".", "..") or "\x00" in name:
        raise fail(name, "invalid filename")
    path = root / name
    anchor = os.path.realpath(root)
    if os.path.commonpath([anchor, os.path.realpath(path)]) != anchor:
        raise fail(name, "path escapes artifact")
    return path


def validate_metadata(value: dict) -> None:
    """Validate the entire small contract before model/tokenizer construction."""
    required = {"format_version", "artifact_type", "bundle", "adapter", "tokenizer_files",
                "normalization", "base", "pooling", "max_length", "lora", "targets",
                "completed_updates"}
    if not required <= value.keys() or value.keys() - required - {"training"}:
        raise fail(SIDECAR, "missing or unexpected contract fields")
    if type(value["format_version"]) is not int or value["format_version"] != 1:
        raise fail(SIDECAR, "unsupported format_version")
    if value["artifact_type"] != ARTIFACT:
        raise fail(SIDECAR, "incorrect artifact_type")
    bundle = value["bundle"]
    if not isinstance(bundle, str) or len(bundle) != 32 or any(
        char not in "0123456789abcdef" for char in bundle
    ):
        raise fail(SIDECAR, "invalid bundle identifier")
    if value["pooling"] not in ("mean", "cls", "last") or value[
        "normalization"
    ] != "l2_epsilon_1e-12":
        raise fail(SIDECAR, "unsupported pooling/normalization")
    if type(value["max_length"]) is not int or value["max_length"] < 1:
        raise fail(SIDECAR, "invalid max_length")
    if type(value["completed_updates"]) is not int or value["completed_updates"] < 0:
        raise fail(SIDECAR, "invalid completed_updates")

    def record(item: Any) -> None:
        if (not isinstance(item, dict) or set(item) != {"size", "sha256"}
                or type(item["size"]) is not int or item["size"] <= 0
                or not isinstance(item["sha256"], str) or len(item["sha256"]) != 64
                or any(char not in "0123456789abcdef" for char in item["sha256"])):
            raise fail(SIDECAR, "invalid file identity")

    record(value["adapter"])
    files = value["tokenizer_files"]
    if not isinstance(files, dict) or not {
        "tokenizer.json", "tokenizer_config.json",
    } <= files.keys():
        raise fail(SIDECAR, "missing tokenizer inventory")
    for name, item in files.items():
        member(Path("."), name)
        if Path(name).suffix not in (".json", ".txt", ".model"):
            raise fail(name, "unsupported tokenizer asset")
        record(item)
        if item["size"] > MAX_TOKENIZER:
            raise fail(name, "tokenizer exceeds byte limit")
    base = value["base"]
    if (not isinstance(base, dict) or set(base) != {"path", "files"}
            or not isinstance(base["path"], str) or not base["path"]
            or not isinstance(base["files"], dict) or "config.json" not in base["files"]):
        raise fail(SIDECAR, "missing base identity")
    if not any(name.endswith(".safetensors") for name in base["files"]):
        raise fail(SIDECAR, "base identity has no weights")
    for name, item in base["files"].items():
        member(Path("."), name)
        record(item)
    from soup_cli.config.mlx_embedding import APPLIED_LORA, _audit
    from soup_cli.config.schema import LoraConfig
    from soup_cli.utils.mlx_bert import resolve_encoder_targets

    raw_lora = value["lora"]
    if (not isinstance(raw_lora, dict) or not {"r", "alpha", "dropout", "target_modules",
                                            "use_rslora"} <= raw_lora.keys()
            or raw_lora.keys() - LoraConfig.model_fields.keys()):
        raise fail(SIDECAR, "missing or unexpected LoRA fields")
    lora = LoraConfig(**raw_lora)
    _audit(lora, "training.lora", APPLIED_LORA)
    if (lora.r < 1 or not math.isfinite(lora.alpha) or lora.alpha <= 0
            or not math.isfinite(lora.dropout) or not 0 <= lora.dropout < 1
            or resolve_encoder_targets(lora) != value["targets"]):
        raise fail(SIDECAR, "invalid LoRA contract or resolved targets")


def validate_output(root: Path) -> None:
    """No output writes on invalid paths, mixed LM directories or corrupt generations."""
    from soup_cli.utils.paths import enforce_under_cwd_and_no_symlink

    enforce_under_cwd_and_no_symlink(str(root), "embedding output")
    if root.exists() and not root.is_dir():
        raise fail(str(root), "output must be a directory")
    if root.is_dir():
        legacy = {"config.json", "adapter_config.json", "adapters.safetensors",
                  "adapter_model.safetensors", "pytorch_model.bin"}
        if any(file.name in legacy or file.name.startswith("model") and file.suffix in (
            ".safetensors", ".bin", ".npz",
        ) for file in root.iterdir()):
            raise fail(str(root), "output contains LM/base weights; choose a new output")
    if os.path.lexists(root / SIDECAR):
        metadata = read_json(root / SIDECAR)
        validate_metadata(metadata)
        payload = root / "embedding_bundles" / metadata["bundle"]
        members = {WEIGHTS: metadata["adapter"], **{
            "tokenizer/" + name: item for name, item in metadata["tokenizer_files"].items()
        }}
        for name, expected in members.items():
            with checked_file(payload / name) as stream:
                if identity(stream) != expected:
                    raise fail(name, "existing generation is incomplete or changed")


def load_tensors(path: Path, *, expected: dict | None = None, cache: bool = False) -> dict:
    """Check the header before allocation and load through the verified descriptor."""
    import mlx.core as mx

    with checked_file(path, cache=cache) as stream:
        if expected is not None and identity(stream) != expected:
            raise fail(path.name, "size or SHA-256 mismatch")
        size = os.fstat(stream.fileno()).st_size
        length = int.from_bytes(stream.read(8), "little")
        if not 2 <= length <= min(MAX_JSON, size - 8):
            raise fail(path.name, "invalid safetensors header length")
        try:
            header = decode_json(stream.read(length))
        except (OSError, ValueError, UnicodeError, RecursionError) as exc:
            raise fail(path.name, "unreadable or invalid bounded safetensors header") from exc
        intervals = []
        widths = {"F32": 4, "F16": 2, "BF16": 2, "I64": 8}
        for key, item in header.items():
            if key == "__metadata__":
                if item is not None and (not isinstance(item, dict) or not all(
                    isinstance(k, str) and isinstance(v, str) for k, v in item.items()
                )):
                    raise fail(path.name, "invalid safetensors metadata")
                continue
            if not isinstance(item, dict) or set(item) != {"shape", "dtype", "data_offsets"}:
                raise fail(key, "invalid tensor header")
            shape, offsets, dtype = item["shape"], item["data_offsets"], item["dtype"]
            if (not isinstance(shape, list) or not all(type(x) is int and x >= 0 for x in shape)
                    or dtype not in widths or not isinstance(offsets, list) or len(offsets) != 2
                    or not all(type(x) is int for x in offsets)):
                raise fail(key, "unsupported tensor shape/dtype/offsets")
            start, end = offsets
            if (not 0 <= start <= end <= size - 8 - length
                    or end - start != math.prod(shape) * widths[dtype]):
                raise fail(key, "invalid tensor byte range")
            intervals.append((start, end))
        cursor = 0
        for start, end in sorted(intervals):
            if start != cursor:
                raise fail(path.name, "overlapping or missing tensor bytes")
            cursor = end
        if not intervals or cursor != size - 8 - length:
            raise fail(path.name, "incomplete tensor inventory")
        stream.seek(0)
        # HF BERT checkpoints can carry unused I64 position-id buffers. Read on
        # CPU so Metal's integer restrictions do not become an accidental model gate.
        with mx.stream(mx.cpu):
            values = mx.load(stream, format="safetensors")
            mx.eval(values)
    return values


def base_files(root: Path) -> list[Path]:
    files = sorted(root.glob("model*.safetensors"))
    if not files:
        raise fail(str(root), "a dense BERT model*.safetensors base is required")
    index_path = root / "model.safetensors.index.json"
    if index_path.exists():
        index = read_json(index_path, cache=True)
        mapping = index.get("weight_map")
        if not isinstance(mapping, dict) or not mapping:
            raise fail(index_path.name, "missing weight_map")
        names = {member(root, name).name for name in mapping.values()}
        if names != {path.name for path in files}:
            raise fail(index_path.name, "shard inventory differs")
    return files


def _check_tokenizer_metadata(root: Path) -> None:
    for path in (root / "tokenizer_config.json", root / "config.json"):
        if not path.exists():
            continue
        value = read_json(path)
        if any(value.get(key) for key in (
            "auto_map", "chat_template_type", "tool_parser_type", "model_file",
        )):
            raise fail(path.name, "custom tokenizer code/routes are not supported")
        if path.name == "tokenizer_config.json" and value.get("tokenizer_class") not in (
            None, "BertTokenizer", "BertTokenizerFast", "PreTrainedTokenizerFast",
            "TokenizersBackend",  # Transformers 5's name for PreTrainedTokenizerFast.
        ):
            raise fail(path.name, "unqualified tokenizer class")
        for key in ("tokenizer_file", "vocab_file", "merges_file"):
            if value.get(key) is not None:
                chosen = member(root, value[key])
                if not chosen.is_file():
                    raise fail(path.name, f"missing local {key}")


def load_tokenizer(root: Path, *, expected: dict | None = None, cache: bool = False) -> Any:
    """Keep the native path on MLX-LM; load only an owned, checked local copy."""
    from mlx_lm.utils import load_tokenizer as native_load

    names = (sorted(expected) if expected is not None else sorted(
        path.name for path in root.iterdir()
        if path.suffix in (".json", ".txt", ".model") and path.name not in (
            "config.json", "model.safetensors.index.json", "generation_config.json",
        )
    ))
    with tempfile.TemporaryDirectory(prefix="soup-embedding-tokenizer-") as temporary:
        private = Path(os.path.realpath(temporary))
        for name in names:
            source = member(root, name)
            with checked_file(source, cache=cache) as stream:
                record = identity(stream)
                if record["size"] > MAX_TOKENIZER or (
                    expected is not None and record != expected[name]
                ):
                    raise fail(name, "tokenizer size or SHA-256 mismatch")
                with (private / name).open("xb") as output:
                    remaining = record["size"]
                    while remaining:
                        chunk = stream.read(min(1024 * 1024, remaining))
                        if not chunk:
                            raise fail(name, "tokenizer changed during copying")
                        output.write(chunk)
                        remaining -= len(chunk)
                    if stream.read(1):
                        raise fail(name, "tokenizer exceeded its checked size")
                with (private / name).open("rb") as copied:
                    if identity(copied) != record:
                        raise fail(name, "tokenizer changed during copying")
        _check_tokenizer_metadata(private)
        loaded = native_load(private, tokenizer_config_extra={
            "local_files_only": True, "trust_remote_code": False, "use_fast": True,
        })
        # MLX-LM's generation wrapper forwards encode but not __call__. Keep
        # this version-qualified boundary in one place: the underlying fast
        # tokenizer supplies real attention masks and token-type ids together.
        tokenizer = loaded if callable(loaded) else getattr(loaded, "_tokenizer", None)
        if not callable(tokenizer):
            raise ValueError("MLX embedding: MLX-LM did not expose a callable fast tokenizer.")
    if not tokenizer.is_fast or tokenizer.padding_side != "right" or tokenizer.pad_token_id is None:
        raise ValueError("MLX embedding requires a fast, right-padding tokenizer with a pad token.")
    return tokenizer


def load_base(base: str, *, expected: dict | None = None) -> tuple[Any, Any, dict]:
    """Load dense BERT directly; artifact reload never downloads an implicit base."""
    from soup_cli.utils.mlx_bert import load_bert_weights, make_bert, validate_bert_config

    path = Path(base)
    if not path.is_dir():
        if expected is not None:
            raise fail(base, "base unavailable; pass the identical local base explicitly")
        from mlx_lm.utils import _download

        from soup_cli.utils.run_provenance import base_revision_kwargs

        path = _download(base, **base_revision_kwargs(base), allow_patterns=[
            "config.json", "model*.safetensors", "model.safetensors.index.json",
            "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt",
        ])
    path = Path(os.path.realpath(path))
    files = [path / "config.json", *base_files(path)]
    if (path / "model.safetensors.index.json").is_file():
        files.append(path / "model.safetensors.index.json")
    records = {}
    # Native loading uses an owned snapshot of exactly the bytes identified here.
    # This transient copy is removed after eager loading; it is not saved in the artifact.
    with tempfile.TemporaryDirectory(prefix="soup-embedding-base-") as temporary:
        private = Path(os.path.realpath(temporary))
        for file in files:
            with checked_file(file, cache=True) as stream:
                record = identity(stream)
                with (private / file.name).open("xb") as output:
                    remaining = record["size"]
                    while remaining:
                        chunk = stream.read(min(1024 * 1024, remaining))
                        if not chunk:
                            raise fail(file.name, "base changed during copying")
                        output.write(chunk)
                        remaining -= len(chunk)
                    if stream.read(1):
                        raise fail(file.name, "base exceeded its checked size")
                with (private / file.name).open("rb") as copied:
                    if identity(copied) != record:
                        raise fail(file.name, "base changed during copying")
                records[file.name] = record
        if expected is not None and records != expected.get("files"):
            raise fail(base, "base identity differs; supply the identical base snapshot")
        config = validate_bert_config(read_json(private / "config.json"))
        weights = {}
        locations = {}
        base_files(private)
        for file in files:
            if file.suffix != ".safetensors":
                continue
            part = load_tensors(private / file.name, expected=records[file.name])
            if weights.keys() & part.keys():
                raise fail(file.name, "duplicate sharded tensor")
            weights.update(part)
            locations.update({key: file.name for key in part})
        if (private / "model.safetensors.index.json").exists():
            if read_json(private / "model.safetensors.index.json")["weight_map"] != locations:
                raise fail("model.safetensors.index.json", "weight map differs from shard tensors")
        model = make_bert(config)
        load_bert_weights(model, weights)
    tokenizer = load_tokenizer(path, cache=True) if expected is None else None
    return model, tokenizer, {"path": str(path), "files": records}


def save_embedding_encoder(
    root: Path, model: Any, tokenizer: Any, contract: dict,
) -> dict:
    """Publish adapter + tokenizer + sidecar; never serialize frozen base tensors."""
    import mlx.core as mx
    from mlx.utils import tree_flatten

    from soup_cli.utils.paths import atomic_write_text, refuse_linked_dirs

    validate_output(root)
    refuse_linked_dirs(root)
    root.mkdir(parents=True, exist_ok=True)
    name = uuid.uuid4().hex
    payloads = root / "embedding_bundles"
    refuse_linked_dirs(payloads)
    payloads.mkdir(exist_ok=True)
    staging = payloads / (".staging-" + name)
    final = payloads / name
    staging.mkdir()
    published = False
    try:
        weights = dict(tree_flatten(model.trainable_parameters()))
        expected = {
            f"layers.{index}.{target}.lora_{suffix}": (
                (model.config["hidden_size"], contract["lora"]["r"]) if suffix == "a"
                else (contract["lora"]["r"], model.config["hidden_size"])
            )
            for index in range(model.config["num_hidden_layers"])
            for target in contract["targets"] for suffix in ("a", "b")
        }
        if not weights or weights.keys() != expected.keys():
            raise ValueError("MLX embedding: expected only trainable LoRA adapter tensors.")
        for key, tensor in weights.items():
            if tensor.shape != expected[key] or tensor.dtype != mx.float32 or not (
                mx.isfinite(tensor).all().item()
            ):
                raise fail(key, "invalid adapter shape/dtype/finiteness at publication")
        mx.eval(weights)
        mx.save_safetensors(str(staging / WEIGHTS), weights)
        tokenizer.save_pretrained(staging / "tokenizer")
        token_files = {}
        for file in sorted((staging / "tokenizer").iterdir()):
            with checked_file(file) as stream:
                token_files[file.name] = identity(stream)
        _check_tokenizer_metadata(staging / "tokenizer")
        with checked_file(staging / WEIGHTS) as stream:
            record = identity(stream)
        sidecar = {
            **contract, "format_version": 1, "artifact_type": ARTIFACT,
            "bundle": name, "adapter": record, "tokenizer_files": token_files,
            "normalization": "l2_epsilon_1e-12",
        }
        validate_metadata(sidecar)
        raw = json.dumps(sidecar, allow_nan=False, indent=2).encode()
        if len(raw) > MAX_JSON:
            raise ValueError("MLX embedding sidecar exceeds 4 MiB.")
        os.replace(staging, final)
        # Only the final pointer switches the published adapter/tokenizer together.
        atomic_write_text(raw.decode(), str(root / SIDECAR), field="embedding output")
        published = True
        return {"adapter_bytes": record["size"], "bundle": name,
                "completed_updates": contract["completed_updates"]}
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        if not published:
            shutil.rmtree(final, ignore_errors=True)
        raise


@dataclass
class NativeEmbeddingEncoder:
    model: Any
    tokenizer: Any
    pooling: str
    max_length: int
    base: dict
    metadata: dict


def load_embedding_encoder(root: str | Path, *, base: str | None = None) -> NativeEmbeddingEncoder:
    """Load a native adapter with the same base, applying every trained LoRA tensor."""
    import mlx.core as mx
    from mlx.utils import tree_flatten, tree_unflatten

    from soup_cli.config.schema import LoraConfig
    from soup_cli.utils.mlx_bert import apply_encoder_lora

    root = Path(root)
    metadata = read_json(root / SIDECAR)
    validate_metadata(metadata)
    bundle = metadata["bundle"]
    expected_base = metadata["base"]
    model, _, identity_record = load_base(base or expected_base["path"], expected=expected_base)
    max_length = metadata.get("max_length")
    if type(max_length) is not int or not 1 <= max_length <= model.config[
        "max_position_embeddings"
    ]:
        raise fail(SIDECAR, "invalid max_length")
    lora = LoraConfig(**metadata.get("lora", {}))
    if lora.r < 1 or lora.use_dora or lora.use_vera or lora.use_olora:
        raise fail(SIDECAR, "expected ordinary positive-rank LoRA")
    targets = apply_encoder_lora(model, lora)
    if targets != metadata.get("targets"):
        raise fail(SIDECAR, "resolved targets differ")
    payload = root / "embedding_bundles" / bundle
    tokenizer = load_tokenizer(payload / "tokenizer", expected=metadata.get("tokenizer_files"))
    weights = load_tensors(payload / WEIGHTS, expected=metadata.get("adapter"))
    expected = dict(tree_flatten(model.trainable_parameters()))
    if weights.keys() != expected.keys():
        raise fail(WEIGHTS, "adapter tensor inventory differs")
    for key, value in weights.items():
        if value.shape != expected[key].shape or value.dtype != expected[key].dtype or not (
            mx.isfinite(value).all().item()
        ):
            raise fail(key, "adapter shape/dtype/finiteness differs")
    # The complete adapter inventory and every shape/dtype were checked above.
    model.update(tree_unflatten(list(weights.items())))
    model.eval()
    return NativeEmbeddingEncoder(model, tokenizer, metadata["pooling"], max_length,
                                  identity_record, metadata)
