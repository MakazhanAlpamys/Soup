"""Checkpoint-bound effective-data identity for verified Transformers SFT resume.

A verified resume refuses to continue a checkpoint when the prepared training
data no longer matches the data the checkpoint was trained on. The identity
is computed from the actual prepared examples -- ordered ``input_ids`` and
``labels`` after tokenization, masking and truncation -- plus the tokenizer
and preparation settings that determine those tensors. It is saved with each
checkpoint and compared before any training state is applied.

The raw-source hash in :mod:`soup_cli.utils.training_identity` is provenance
only: it hashes the training file's bytes at startup and deliberately does
not identify the transformed examples. This module never substitutes it for
effective-data equality, and never reads it.

Policy (first slice, single-process Transformers text SFT over finite local
datasets):

* ``training.verified_resume`` is off by default: resume behaves exactly as
  before, and a run still writes an identity into its checkpoints so a later
  verified resume can check it.
* With verified resume on, a mismatch refuses before an update, naming the
  changed component and the remedy. A checkpoint with no identity is
  *unverified*, not a match, and also refuses: it was saved before
  identities existed, or by a path this slice does not cover.
* Runs this slice does not cover (pre-tokenized, RAFT, vision, audio, layer
  streaming, any non-Transformers backend) have no identity, so a verified
  resume of one refuses with the reason instead of silently proceeding.
* The identity is over dataset order, not sampler order: a seeded random
  sampler deals the same rows out in a different order every run, so the
  comparison must not depend on it. Computing it reads the prepared dataset
  row by row and advances no sampler or dropout RNG.

A manifest is a plain JSON object::

    {
      "version": 1,
      "identity": "<sha256 over the four component digests>",
      "components": {
        "train_rows": "<sha256>", "eval_rows": "<sha256>" | null,
        "tokenizer": "<sha256>", "preparation": "<sha256>",
      },
      "rows": {"train": 4, "eval": 0},
      "tokenizer": {"vocab_size": 11, "chat_template_sha256": "<sha256>",
                    "pad_token": "<pad>", "bos_token": "<s>", "eos_token": "</s>"},
      "preparation": {"format": "alpaca", "max_length": 64, ...},
    }

Only the digest fields are compared; the ``tokenizer`` and ``preparation``
summaries are what the refusal message diffs so it can name what changed.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

RESUME_IDENTITY_VERSION = 1
RESUME_IDENTITY_FILENAME = "effective_data_identity.json"

#: Component names, in the order a mismatch names them.
COMPONENTS: tuple[str, ...] = ("train_rows", "eval_rows", "tokenizer", "preparation")

#: Statuses :func:`read_effective_data_identity` can report.
READ_OK = "ok"
READ_MISSING = "missing"
READ_INVALID = "invalid"
READ_UNKNOWN_VERSION = "unknown-version"


def _hash_int_list(digest: Any, values: Any) -> None:
    """Feed one int list into ``digest`` with its length, deterministically.

    Little-endian int32 throughout, so the same rows hash the same on every
    platform. ``labels`` carry -100 for masked positions; that is in range.
    """
    ints = [int(value) for value in values]
    digest.update(struct.pack("<q", len(ints)))
    if ints:
        digest.update(struct.pack(f"<{len(ints)}i", *ints))


def hash_prepared_rows(rows: Any) -> tuple[str, int]:
    """Hash ordered prepared rows incrementally; return (hexdigest, count).

    Each row contributes its ``input_ids`` then its ``labels``. The input is
    consumed row by row, never materialized, so a large dataset costs one row
    of memory plus the running digest. ``rows`` must yield mappings with both
    keys; anything else is a caller bug and raises.
    """
    digest = hashlib.sha256()
    count = 0
    for row in rows:
        _hash_int_list(digest, row["input_ids"])
        _hash_int_list(digest, row["labels"])
        count += 1
    digest.update(struct.pack("<q", count))
    return digest.hexdigest(), count


def hash_tokenizer(tokenizer: Any) -> tuple[str, dict[str, Any]]:
    """Hash a tokenizer's vocabulary, chat template and special tokens.

    Returns (hexdigest, summary). The summary is the human-readable part of
    the manifest: vocabulary size, the template digest and the special tokens
    themselves. The full vocabulary is hashed item by item, never joined into
    one string.
    """
    digest = hashlib.sha256()
    vocab = dict(tokenizer.get_vocab())
    for token, token_id in sorted(vocab.items(), key=lambda item: (item[1], item[0])):
        digest.update(f"{token_id}\0{token}\0".encode("utf-8"))
    template = getattr(tokenizer, "chat_template", None)
    if isinstance(template, str):
        template_text = template
    elif template is None:
        template_text = ""
    else:
        # Named-template dicts (and any other JSON shape) hash canonically
        # instead of collapsing to the empty template.
        template_text = json.dumps(template, sort_keys=True, default=str)
    digest.update(b"template\0")
    digest.update(template_text.encode("utf-8"))
    digest.update(b"\0")
    special = {
        name: getattr(tokenizer, name, None) for name in ("pad_token", "bos_token", "eos_token")
    }
    for name in ("pad_token", "bos_token", "eos_token"):
        digest.update(f"{name}\0{special[name]}\0".encode("utf-8"))
    summary = {
        "vocab_size": len(vocab),
        "chat_template_sha256": hashlib.sha256(template_text.encode("utf-8")).hexdigest(),
        "pad_token": special["pad_token"],
        "bos_token": special["bos_token"],
        "eos_token": special["eos_token"],
    }
    return digest.hexdigest(), summary


def _hash_jsonable(value: Any) -> str:
    """Hash one JSON value canonically (sorted keys, no whitespace)."""
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _identity_digest(components: dict[str, Any]) -> str:
    identity = hashlib.sha256()
    for name in COMPONENTS:
        identity.update(f"{name}\0".encode("utf-8"))
        identity.update(str(components[name]).encode("utf-8"))
        identity.update(b"\0")
    return identity.hexdigest()


def compute_effective_data_identity(
    *,
    train_dataset: Any,
    eval_dataset: Any,
    tokenizer: Any,
    preparation: dict[str, Any],
) -> dict[str, Any]:
    """Compute the versioned identity manifest for prepared SFT datasets.

    ``train_dataset`` and ``eval_dataset`` (``None`` when there is no
    validation split) are the tokenized datasets the trainer will consume.
    ``preparation`` is the settings dict the caller binds (format, max
    length, masking flags, validation split, seeds, packing and batch-layout
    flags). The file path is deliberately not an input: identical content at
    another path is the same data, and the control for that is a test, not
    an accident.
    """
    train_digest, train_count = hash_prepared_rows(train_dataset)
    if eval_dataset is None:
        eval_digest: str | None = None
        eval_count = 0
    else:
        eval_digest, eval_count = hash_prepared_rows(eval_dataset)
    tokenizer_digest, tokenizer_summary = hash_tokenizer(tokenizer)
    preparation_digest = _hash_jsonable(preparation)
    components = {
        "train_rows": train_digest,
        "eval_rows": eval_digest,
        "tokenizer": tokenizer_digest,
        "preparation": preparation_digest,
    }
    return {
        "version": RESUME_IDENTITY_VERSION,
        "identity": _identity_digest(components),
        "components": components,
        "rows": {"train": train_count, "eval": eval_count},
        "tokenizer": tokenizer_summary,
        "preparation": preparation,
    }


def write_effective_data_identity(directory: str | Path, manifest: dict[str, Any]) -> Path:
    """Write ``manifest`` into ``directory`` atomically; return its path."""
    target = Path(directory) / RESUME_IDENTITY_FILENAME
    target.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, target)
    return target


def attach_resume_identity_callback(
    trainer: Any, manifest: dict[str, Any], output_dir: str
) -> None:
    """Attach an ``on_save`` callback writing ``manifest`` into each checkpoint.

    Transformers is imported here, not at module top: this module stays
    importable without it, and the callback only exists on a run that already
    built a Trainer. Mirrors the ``QuestMetadataCallback`` shape: only the
    saving rank writes, only for a real step.
    """
    from transformers import TrainerCallback

    class _ResumeIdentityCallback(TrainerCallback):
        def __init__(self, output_dir: str, manifest: dict[str, Any]) -> None:
            super().__init__()
            self.output_dir = output_dir
            self.manifest = manifest

        def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            if not getattr(args, "should_save", True):
                return
            step = int(getattr(state, "global_step", 0) or 0)
            if step <= 0:
                return
            output_dir = getattr(args, "output_dir", None) or self.output_dir
            try:
                write_effective_data_identity(
                    Path(output_dir) / f"checkpoint-{step}", self.manifest
                )
            except OSError as exc:
                # A missing identity refuses a later verified resume; it
                # must not take down the run that just saved a checkpoint.
                logger.warning(
                    "effective-data identity not written in checkpoint-%s: %s",
                    step,
                    exc,
                )

    trainer.add_callback(_ResumeIdentityCallback(output_dir, manifest))


@dataclass(frozen=True)
class ResumeIdentityRead:
    """What reading one checkpoint's identity found."""

    status: str  # "ok" | "missing" | "invalid" | "unknown-version"
    manifest: dict[str, Any] | None
    detail: str


def _invalid(detail: str) -> ResumeIdentityRead:
    return ResumeIdentityRead(status=READ_INVALID, manifest=None, detail=detail)


def read_effective_data_identity(directory: str | Path) -> ResumeIdentityRead:
    """Read the identity manifest from ``directory`` without raising.

    A missing file is legacy, not an error: it means the checkpoint predates
    identities. Anything present but unreadable -- bad JSON, wrong shape,
    wrong version -- is reported distinctly so the caller can refuse with
    the right reason instead of treating corruption as a legacy checkpoint.
    """
    path = Path(directory) / RESUME_IDENTITY_FILENAME
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return ResumeIdentityRead(
            status=READ_MISSING,
            manifest=None,
            detail=f"no {RESUME_IDENTITY_FILENAME} in the checkpoint directory",
        )
    except OSError as exc:
        return _invalid(f"cannot read {RESUME_IDENTITY_FILENAME}: {exc}")
    try:
        manifest = json.loads(raw)
    except ValueError as exc:
        return _invalid(f"{RESUME_IDENTITY_FILENAME} is not valid JSON: {exc}")
    if not isinstance(manifest, dict):
        return _invalid(f"{RESUME_IDENTITY_FILENAME} is not a JSON object")
    version = manifest.get("version")
    if type(version) is not int or version != RESUME_IDENTITY_VERSION:
        return ResumeIdentityRead(
            status=READ_UNKNOWN_VERSION,
            manifest=None,
            detail=(
                f"{RESUME_IDENTITY_FILENAME} has version {version!r}, "
                f"this Soup writes version {RESUME_IDENTITY_VERSION}"
            ),
        )
    components = manifest.get("components")
    if not isinstance(components, dict) or sorted(components) != sorted(COMPONENTS):
        return _invalid(f"{RESUME_IDENTITY_FILENAME} has no complete 'components' mapping")
    for name in COMPONENTS:
        digest = components[name]
        if digest is None and name != "eval_rows":
            return _invalid(
                f"{RESUME_IDENTITY_FILENAME} component {name!r} has no digest"
            )
        if digest is not None and (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(ch not in "0123456789abcdef" for ch in digest)
        ):
            return _invalid(f"{RESUME_IDENTITY_FILENAME} component {name!r} is not a sha256 digest")
    if manifest.get("identity") != _identity_digest(components):
        return _invalid(
            f"{RESUME_IDENTITY_FILENAME} identity does not match its components"
        )
    if not isinstance(manifest.get("rows"), dict):
        return _invalid(f"{RESUME_IDENTITY_FILENAME} has no 'rows' mapping")
    # The refusal message diffs these summaries with .get, so a non-dict
    # here would turn a clean refusal into an AttributeError.
    if not isinstance(manifest.get("preparation"), dict):
        return _invalid(f"{RESUME_IDENTITY_FILENAME} has no 'preparation' mapping")
    if not isinstance(manifest.get("tokenizer"), dict):
        return _invalid(f"{RESUME_IDENTITY_FILENAME} has no 'tokenizer' mapping")
    return ResumeIdentityRead(status=READ_OK, manifest=manifest, detail="ok")


def differing_components(saved: dict[str, Any], current: dict[str, Any]) -> list[str]:
    """Component names whose digests differ between two manifests, in order."""
    saved_components = saved.get("components") or {}
    current_components = current.get("components") or {}
    return [
        name for name in COMPONENTS if saved_components.get(name) != current_components.get(name)
    ]


def _settings_diff(saved: dict[str, Any], current: dict[str, Any]) -> list[str]:
    """Name the preparation/tokenizer settings that changed, if any are known."""
    diffs: list[str] = []
    saved_prep = saved.get("preparation") or {}
    current_prep = current.get("preparation") or {}
    for key in sorted(set(saved_prep) | set(current_prep)):
        if saved_prep.get(key) != current_prep.get(key):
            diffs.append(f"preparation.{key}: {saved_prep.get(key)!r} -> {current_prep.get(key)!r}")
    saved_tok = saved.get("tokenizer") or {}
    current_tok = current.get("tokenizer") or {}
    for key in sorted(set(saved_tok) | set(current_tok)):
        if saved_tok.get(key) != current_tok.get(key):
            diffs.append(f"tokenizer.{key}: {saved_tok.get(key)!r} -> {current_tok.get(key)!r}")
    saved_rows = saved.get("rows") or {}
    current_rows = current.get("rows") or {}
    for key in sorted(set(saved_rows) | set(current_rows)):
        if saved_rows.get(key) != current_rows.get(key):
            diffs.append(f"rows.{key}: {saved_rows.get(key)!r} -> {current_rows.get(key)!r}")
    return diffs


def describe_mismatch(saved: dict[str, Any], current: dict[str, Any], *, checkpoint: str) -> str:
    """Refusal text for a verified resume whose data no longer matches."""
    changed = differing_components(saved, current)
    details = _settings_diff(saved, current)
    lines = [
        "Verified resume refused: the prepared training data no longer matches "
        f"the checkpoint at {checkpoint}.",
        f"Changed component(s): {', '.join(changed)}.",
    ]
    if details:
        lines.append("What changed: " + "; ".join(details) + ".")
    lines.append(
        "Resume with the original training data and preparation, or resume "
        "without training.verified_resume if the change is intentional -- a "
        "deliberate new-data continuation is a warm start, not an exact "
        "continuation, and verified resume will not bless it as one."
    )
    return " ".join(lines)


def describe_unavailable(status: str, detail: str, *, checkpoint: str) -> str:
    """Refusal text for a verified resume that cannot be checked."""
    if status == READ_MISSING:
        reason = (
            "the checkpoint has no effective-data identity: it was saved "
            "before identities existed, or by a run that does not write one"
        )
    elif status == READ_UNKNOWN_VERSION:
        reason = f"the checkpoint's identity cannot be read: {detail}"
    else:
        reason = f"the checkpoint's identity is unusable: {detail}"
    return (
        "Verified resume refused: " + reason + f" ({checkpoint}). A missing "
        "identity is unverified, not a match. Resume without "
        "training.verified_resume to continue unverified, or re-run the "
        "original training with this version of Soup so the checkpoint "
        "carries an identity."
    )


def describe_unsupported_run(reason: str) -> str:
    """Refusal text for a verified resume on a run this slice cannot check."""
    return (
        "Verified resume refused: this run has no effective-data identity "
        f"({reason}). Verified resume covers single-process Transformers "
        "text SFT over finite local datasets only. Resume without "
        "training.verified_resume to continue unverified."
    )
