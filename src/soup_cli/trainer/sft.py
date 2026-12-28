"""SFT (Supervised Fine-Tuning) trainer — wraps HuggingFace transformers + peft + trl."""

import logging
import math
import os
import time
from pathlib import Path
from typing import Any, Optional, Tuple

from rich.console import Console

from soup_cli.config.schema import SoupConfig
from soup_cli.monitoring.manual_save import manual_save_context
from soup_cli.trainer.loss_summary import summarize_training_loss
from soup_cli.trainer.packed_lora_setup import PackedLoraSetupMixin
from soup_cli.trainer.save_args import save_kwargs
from soup_cli.trainer.stream_setup import StreamingSetupMixin
from soup_cli.utils.eval_schedule import training_eval_kwargs
from soup_cli.utils.gpu import (
    bf16_fp16_flags,
    estimate_batch_size,
    model_size_from_name,
    resolve_base_load_dtype,
    resolve_device_map,
)
from soup_cli.utils.mixed_precision import (
    align_trainable_dtype_for_fp16,
    keep_trainable_dtype_on_resume,
)
from soup_cli.utils.run_provenance import base_revision_kwargs
from soup_cli.utils.seeding import apply_training_seed, training_seed_kwargs
from soup_cli.utils.terminal import for_terminal
from soup_cli.utils.training_output import training_output_dir

logger = logging.getLogger(__name__)

console = Console()

# #341's DEFAULT_TRAINING_SEED moved to ``utils.seeding`` in #353, where every
# other task trainer needs the same constant. The multipack default below is
# SFT-local and stays here.

# #341 — what an unset seed gives the multipack FFD sampler. NOT 42: the
# sampler has been seeded 0 since v0.37.0 because ``getattr(tcfg, "seed", 0)``
# never found an attribute, and changing it would silently re-order every
# existing ``multipack: true`` run.
DEFAULT_MULTIPACK_SEED = 0

# Text-token surface TRL's SFTTrainer reads directly off ``processing_class``
# (trl/trainer/sft_trainer.py: ``pad_token`` / ``eos_token`` / ``eos_token_id``
# resolution) — mirrored from a vision processor's nested tokenizer in #302.
_PROCESSOR_TOKEN_ATTRS = (
    "pad_token",
    "eos_token",
    "pad_token_id",
    "eos_token_id",
    "bos_token",
    "bos_token_id",
)

_FINITE_TRAINING_METRICS = (
    "loss",
    "grad_norm",
    "entropy",
    "train_loss",
    "eval_loss",
)


def _assert_finite_training_state(
    log_history: list[dict[str, Any]], model: Any | None = None
) -> None:
    """Refuse the final save when metrics or trainable weights are non-finite.

    Only the most recently logged value of each metric is checked. ``log_history``
    accumulates one entry per log call over the whole run, and a metric that was
    transiently non-finite earlier (e.g. a GradScaler warm-up nan) but recovered
    says nothing about the final state; checking every past entry made a
    self-corrected run indistinguishable from a genuinely corrupted one.
    """
    for metric in _FINITE_TRAINING_METRICS:
        for entry in reversed(log_history):
            if not isinstance(entry, dict) or metric not in entry:
                continue
            value = entry[metric]
            try:
                finite = math.isfinite(float(value))
            except (TypeError, ValueError):
                break
            if finite:
                break
            step = entry.get("step", "unknown")
            raise RuntimeError(
                f"non-finite training metric {metric}={value} at step {step}; "
                "refusing to save the final model because its weights may be corrupted"
            )
    if model is None:
        return

    import torch

    for name, parameter in model.named_parameters():
        if not parameter.requires_grad or getattr(parameter, "is_meta", False):
            continue
        if not parameter.is_floating_point():
            continue
        if torch.isfinite(parameter.detach()).all().item():
            continue
        raise RuntimeError(
            f"non-finite trainable parameter {name!r}; refusing to save the final "
            "model because its weights are corrupted"
        )


def curriculum_keeps_sorted_order(
    *,
    curriculum: bool,
    pretokenized: bool,
    is_raft: bool,
    packing: bool,
    multipack: bool,
) -> bool:
    """Whether a ``curriculum: true`` SFT run reads its length-sorted rows in order.

    The sort reaches the model only through a sequential sampler, and only on the paths
    that hand the sorted list to the Trainer's own sampler:

    - plain text, vision and audio rows, and RAFT with or without ``raft_epoch_shuffle``
      (the shuffle re-permutes the documents inside each row per epoch, not the rows;
      RAFT's plain Trainer ignores ``packing`` and ``multipack``): the order holds;
    - a pre-tokenised dataset (``soup data preprocess``) replaces the sorted list with
      the cached rows in file order: left shuffled, as before;
    - ``packing: true``: TRL's default ``bfd`` packing sorts the rows longest first into
      bins, so reading the bins in order would run long to short: left shuffled;
    - ``multipack: true``: its FFD batch sampler owns the dataloader and ignores the
      sampling strategy: left as it is.

    No combination is refused (#2863).
    """
    if not curriculum or pretokenized:
        return False
    if is_raft:
        return True
    return not (packing or multipack)


def rewind_skip_reason(
    *,
    task: str,
    pretokenized: bool,
    is_raft: bool,
    multipack: bool,
    vision: bool,
    audio: bool,
    prefix_tree: bool = False,
    l2l: bool = False,
    cut_ce: bool = False,
) -> str:
    """Why this run takes no rewind recorder, in words a user can act on.

    The recording trainer is the last branch of the trainer chain, so every
    earlier one skips it. Extracted so each reason can be asserted directly:
    the failure this guards against is silence, and a test that only checks
    "something was printed" would not notice the wrong reason.
    """
    if pretokenized:
        return "the dataset is pre-tokenised, so row ids are not the config's rows"
    if is_raft:
        return "RAFT builds its own trainer and collator"
    if multipack:
        return "multipack owns the dataloader the recorder wraps"
    if prefix_tree:
        return "prefix-tree batches own the dataloader the recorder wraps"
    if vision:
        return "vision runs a custom collator"
    if audio:
        return "audio runs a custom collator"
    if l2l:
        return "L2L runs the layers outside the loss path the recorder wraps"
    if cut_ce:
        return (
            "Cut Cross-Entropy under layer streaming returns neither logits nor "
            "per-token losses, which the recorder reads"
        )
    if task != "sft":
        return f"the recorder is SFT-only and this is task {task!r}"
    return "this run does not take the recording trainer path"


def resume_identity_scope_reason(
    *,
    task: str,
    backend: str,
    pretokenized: bool,
    is_raft: bool,
    use_vision: bool,
    use_audio: bool,
    stream_layers: bool,
) -> str | None:
    """Why this run writes no effective-data identity (#3705), or None.

    The first slice covers single-process Transformers text SFT over finite
    local datasets only. Every other path is named here, in words a verified
    resume can repeat back as its refusal, so an unsupported run is never
    silently treated as verified.
    """
    if task != "sft":
        return f"the identity is SFT-only and this is task {task!r}"
    if backend != "transformers":
        return f"the identity is Transformers-only and this is backend {backend!r}"
    if pretokenized:
        return "the dataset is pre-tokenised, so its rows are not this run's preparation"
    if is_raft:
        return "RAFT builds its own trainer and collator"
    if use_vision:
        return "vision runs a custom collator"
    if use_audio:
        return "audio runs a custom collator"
    if stream_layers:
        return "layer streaming loads the model without the resident preparation path"
    return None


def _compute_resume_data_identity(
    train_ds: Any, eval_ds: Any, tokenizer: Any, cfg: Any, tcfg: Any
) -> Any:
    """Compute this run's identity manifest, or None when it cannot be bound.

    Only a map-style ``datasets.Dataset`` with ``input_ids``/``labels``
    columns qualifies: an iterable dataset would be consumed by hashing it,
    which is exactly the second materialization the identity must not do.
    """
    from datasets import Dataset as _HFDataset

    from soup_cli.utils.resume_identity import compute_effective_data_identity

    for dataset in (train_ds, eval_ds):
        if dataset is None:
            continue
        if not isinstance(dataset, _HFDataset):
            return None
        columns = getattr(dataset, "column_names", None) or []
        if "input_ids" not in columns or "labels" not in columns:
            return None
    preparation = {
        "format": cfg.data.format,
        "max_length": int(cfg.data.max_length),
        "train_on_responses_only": bool(cfg.data.train_on_responses_only),
        "mask_history": bool(getattr(cfg.data, "mask_history", False)),
        "train_on_eot": bool(getattr(tcfg, "train_on_eot", False)),
        "prompt_strategy": getattr(cfg.data, "prompt_strategy", None),
        "val_split": cfg.data.val_split,
        "seed": getattr(tcfg, "seed", None),
        "data_seed": getattr(tcfg, "data_seed", None),
        # Packing changes the effective examples per step (TRL sorts rows
        # longest-first into bins; multipack's FFD sampler owns the
        # dataloader; prefix trees change the batch layout), so a resume
        # across a packing change is not an exact continuation even when
        # the rows match. Bind the layout flags, not just the rows.
        "packing": bool(getattr(tcfg, "packing", False)),
        "multipack": bool(getattr(tcfg, "multipack", False)),
        "prefix_tree": bool(getattr(tcfg, "prefix_tree", False)),
    }
    return compute_effective_data_identity(
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        tokenizer=tokenizer,
        preparation=preparation,
    )


def _map_text_sft_rows(
    rows: list[dict],
    *,
    format_row: Any,
    split: str,
    max_length: int,
) -> Any:
    """Tokenize text SFT rows and attach their human-facing row number to failures."""
    from datasets import Dataset

    from soup_cli.data.loss_mask import (
        NoCausalLossTargetError,
        ensure_causal_loss_target,
    )

    def checked_format_row(example: dict, row_index: int) -> dict:
        try:
            formatted = format_row(example)
            labels = formatted.get("labels")
            if labels is not None:
                ensure_causal_loss_target(labels, max_length=max_length)
            return formatted
        except NoCausalLossTargetError as exc:
            raise ValueError(f"{split} row {row_index + 1}: {exc}") from exc

    return Dataset.from_list(rows).map(
        checked_format_row,
        with_indices=True,
        remove_columns=["messages"],
    )


def _ensure_assistant_masks(dataset: Any) -> Any:
    """Ensure `assistant_masks` column exists alongside `labels` for TRL packing (#1236)."""
    if dataset is None:
        return None
    cols = getattr(dataset, "column_names", ())
    if "labels" in cols and "assistant_masks" not in cols:
        return dataset.map(
            lambda row: {
                "assistant_masks": [1 if int(x) != -100 else 0 for x in row["labels"]]
            }
        )
    return dataset


def _validate_pretokenized_targets(dataset: Any, *, split: str, max_length: int) -> None:
    """Apply the same target invariant to trusted pre-tokenized datasets."""
    from soup_cli.data.loss_mask import (
        NoCausalLossTargetError,
        ensure_causal_loss_target,
    )

    if "labels" not in getattr(dataset, "column_names", ()):
        # #1054: skipping here let a label-less cache through to TRL, whose
        # collator then falls back to ``labels = input_ids`` and trained on the
        # prompt. A pre-tokenized cache without labels is never trustworthy.
        raise ValueError(
            f"pre_tokenized {split} dataset has no 'labels' column — its loss "
            "mask is unknown and TRL would train on every token. Re-run "
            "`soup data preprocess` with a current Soup version, or add a "
            "'labels' column to a dataset you built yourself."
        )
    for row_index in range(len(dataset)):
        try:
            ensure_causal_loss_target(
                dataset[row_index]["labels"], max_length=max_length
            )
        except NoCausalLossTargetError as exc:
            raise ValueError(f"{split} row {row_index + 1}: {exc}") from exc


def _ensure_vision_processor_pad_token(processor: object) -> None:
    """Mirror a vision processor's nested-tokenizer token surface onto itself.

    HF vision processors (Idefics3/SmolVLM, LLaVA, Qwen2-VL, ...) keep the text
    tokenizer nested at ``processor.tokenizer`` and do NOT forward token-level
    attributes — ``ProcessorMixin`` has no ``__getattr__``. TRL's ``SFTTrainer``
    reads ``processing_class.pad_token`` / ``.eos_token`` /
    ``.convert_tokens_to_ids`` directly, so passing such a processor as
    ``processing_class`` crashes with e.g. ``'Idefics3Processor' object has no
    attribute 'pad_token'`` (#302).

    Fix: when the processor exposes a nested ``.tokenizer``, set
    ``pad_token = eos_token`` on that tokenizer if unset, then copy the token
    surface + ``convert_tokens_to_ids`` onto the processor — but only for
    attributes it does not already expose, so a processor that already behaves
    like a tokenizer (or a plain tokenizer) is left untouched (no LLaVA-path
    regression). Best-effort per attribute: a read-only property on either side
    is skipped rather than fatal.
    """
    tok = getattr(processor, "tokenizer", None)
    if tok is None:
        # Already tokenizer-like, or an unknown shape — nothing to mirror.
        return
    # A padless tokenizer trains fine once pad == eos (the standard causal-LM
    # convention already used by the text path, sft.py:_setup_transformers).
    if getattr(tok, "pad_token", None) is None and getattr(tok, "eos_token", None) is not None:
        try:
            tok.pad_token = tok.eos_token
        except (AttributeError, TypeError):
            pass
    for attr in _PROCESSOR_TOKEN_ATTRS:
        if hasattr(processor, attr):
            continue  # processor already exposes it — don't clobber
        try:
            setattr(processor, attr, getattr(tok, attr, None))
        except (AttributeError, TypeError):
            pass
    if not hasattr(processor, "convert_tokens_to_ids"):
        inner = getattr(tok, "convert_tokens_to_ids", None)
        if callable(inner):
            try:
                processor.convert_tokens_to_ids = inner
            except (AttributeError, TypeError):
                pass


def _vision_messages_with_image_parts(
    messages: list[dict[str, Any]], image_count: int
) -> list[dict[str, Any]]:
    """Convert Soup's legacy ``<image>`` messages to HF multimodal content.

    LLaVA JSON rows reach the trainer with string ``content`` fields. Modern
    processors such as Idefics3 only preserve an image placeholder when the
    chat message contains a structured ``{"type": "image"}`` part. Passing
    the legacy string directly makes ``apply_chat_template`` silently drop the
    prompt text and image marker, then the processor rejects the accompanying
    image because the rendered text contains zero image tokens (#302).

    Existing structured messages are preserved. When an otherwise valid
    vision row omits the literal marker, place its image(s) at the start of the
    first user turn. Refuse excess markers rather than handing the processor a
    misleading image/token-count mismatch.
    """
    if image_count < 0:
        raise ValueError("image_count must be non-negative")
    if not messages:
        raise ValueError("Vision sample has no messages")

    converted: list[dict[str, Any]] = []
    represented_images = 0
    for message in messages:
        converted_message = dict(message)
        content = converted_message.get("content", "")
        parts: list[dict[str, Any]] = []
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict):
                    copied = dict(part)
                else:
                    copied = {"type": "text", "text": str(part)}
                parts.append(copied)
                if copied.get("type") == "image":
                    represented_images += 1
        elif isinstance(content, str):
            for index, chunk in enumerate(content.split("<image>")):
                if index:
                    parts.append({"type": "image"})
                    represented_images += 1
                text = chunk.strip()
                if text:
                    parts.append({"type": "text", "text": text})
        else:
            parts.append({"type": "text", "text": str(content)})
        converted_message["content"] = parts
        converted.append(converted_message)

    if represented_images > image_count:
        raise ValueError(
            "Vision sample contains "
            f"{represented_images} image placeholder(s) but only {image_count} image(s)"
        )
    missing_images = image_count - represented_images
    if missing_images:
        target = next(
            (message for message in converted if message.get("role") == "user"),
            converted[0],
        )
        target["content"] = [
            *({"type": "image"} for _ in range(missing_images)),
            *target["content"],
        ]
    return converted


def _single_token_id(value: Any) -> Optional[int]:
    """Return a usable token id without accepting bool or tokenizer sentinels."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _vision_image_token_ids(processor: object) -> frozenset[int]:
    """Resolve image-placeholder ids across current and floor processor APIs."""
    tokenizer = getattr(processor, "tokenizer", None)
    token_ids: set[int] = set()

    for owner in (processor, tokenizer):
        if owner is None:
            continue
        plural = getattr(owner, "image_token_ids", None)
        if isinstance(plural, (list, tuple, set, frozenset)):
            for value in plural:
                token_id = _single_token_id(value)
                if token_id is not None:
                    token_ids.add(token_id)
        singular = _single_token_id(getattr(owner, "image_token_id", None))
        if singular is not None:
            token_ids.add(singular)

    convert = getattr(tokenizer, "convert_tokens_to_ids", None)
    if callable(convert):
        for owner in (processor, tokenizer):
            image_token = getattr(owner, "image_token", None)
            if not isinstance(image_token, str) or not image_token:
                continue
            token_id = _single_token_id(convert(image_token))
            if token_id is not None:
                token_ids.add(token_id)
    return frozenset(token_ids)


def _first_token_id(encoded: object) -> Optional[int]:
    """Read the leading id from tokenizer output without importing tensors."""
    if hasattr(encoded, "get"):
        encoded = encoded.get("input_ids")
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    if not isinstance(encoded, (list, tuple)) or not encoded:
        return None
    first = encoded[0]
    if isinstance(first, (list, tuple)):
        if not first:
            return None
        first = first[0]
    return _single_token_id(first)


def _processor_adds_leading_bos(processor: object, text: str) -> bool:
    """Detect whether ``add_special_tokens=True`` supplies a missing BOS.

    Some VLM chat templates (SmolVLM, Qwen2-VL) already render their leading
    special token, while LLaVA-1.5 relies on tokenizer defaults. Comparing the
    two tokenizer paths on the first real rendered prompt preserves both.
    """
    tokenizer = getattr(processor, "tokenizer", None)
    bos_token_id = _single_token_id(getattr(tokenizer, "bos_token_id", None))
    if not callable(tokenizer) or bos_token_id is None:
        return False
    try:
        plain_first = _first_token_id(tokenizer(text, add_special_tokens=False))
        special_first = _first_token_id(tokenizer(text, add_special_tokens=True))
    except (TypeError, ValueError):
        return False
    return plain_first != bos_token_id and special_first == bos_token_id


class VisionLanguageDataCollator:
    """Build a real multimodal batch at data-loader time.

    Keeping PIL images and raw messages until collation lets each processor
    perform its own image-token expansion and emit architecture-specific
    tensors (``pixel_values``, ``pixel_attention_mask``, ``image_grid_thw``,
    and so on). This deliberately mirrors TRL's newer VLM collator without
    requiring a newer TRL than Soup's declared floor.
    """

    def __init__(self, processor: object, max_length: Optional[int]) -> None:
        self.processor = processor
        self.max_length = max_length
        self.image_token_ids = _vision_image_token_ids(processor)
        self._add_special_tokens: Optional[bool] = None

    def __call__(self, examples: list[dict[str, Any]]) -> dict[str, Any]:
        images: list[list[Any]] = []
        texts: list[str] = []
        for example in examples:
            example_images = example.get("images") or []
            if not isinstance(example_images, (list, tuple)):
                example_images = [example_images]
            image_list = list(example_images)
            messages = _vision_messages_with_image_parts(
                example.get("messages") or [], len(image_list)
            )
            text = self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )
            images.append(image_list)
            texts.append(text)

        if self._add_special_tokens is None:
            self._add_special_tokens = bool(
                texts and _processor_adds_leading_bos(self.processor, texts[0])
            )

        processor_kwargs: dict[str, Any] = {
            "images": images,
            "text": texts,
            "padding": True,
            "return_tensors": "pt",
            "add_special_tokens": self._add_special_tokens,
        }
        if self.max_length is not None:
            processor_kwargs.update(
                truncation=True,
                max_length=self.max_length,
            )
        output = self.processor(**processor_kwargs)
        labels = output["input_ids"].clone()
        labels[output["attention_mask"] == 0] = -100
        for image_token_id in self.image_token_ids:
            labels[output["input_ids"] == image_token_id] = -100
        output["labels"] = labels
        return output


def _make_vision_trainer(
    trainer_kwargs: dict[str, Any], processor: object, max_length: Optional[int]
) -> Any:
    """Build the plain HF Trainer used for already-collated vision batches."""
    import inspect

    from transformers import Trainer

    kwargs = dict(trainer_kwargs)
    kwargs["data_collator"] = VisionLanguageDataCollator(processor, max_length)
    # Transformers renamed Trainer(tokenizer=...) to processing_class. Keep a
    # narrow capability shim for downstream Trainer subclasses that still
    # expose the legacy constructor name.
    if "processing_class" not in inspect.signature(Trainer.__init__).parameters:
        kwargs["tokenizer"] = kwargs.pop("processing_class")
    return Trainer(**kwargs)


def _maybe_load_pretokenized(
    dcfg, base: str, console_obj: Console, tcfg=None, *, task: str,
) -> Optional[Tuple[object, object]]:
    """Compatibility entry point for the shared persistent cache gate."""
    from soup_cli.utils.pretokenized import maybe_load_pretokenized

    return maybe_load_pretokenized(dcfg, base, console_obj, tcfg, task=task)


def is_full_finetune(tcfg) -> bool:
    """Single source of truth: does this run train the base itself (no adapter)?

    Three schema-gated spellings (see config/schema.py's
    ``_validate_unfrozen_parameters`` / ``_validate_lisa*`` /
    ``_validate_full_finetune`` — all three mutually exclusive with each
    other, so at most one is ever true): Spectrum ``unfrozen_parameters``,
    LISA ``lisa_enabled``, or the #340 ``lora.r=0`` spelling.

    ``freeze_layers`` / ``freeze_ratio`` are deliberately NOT part of this.
    They reduce what's trainable WITHIN whichever mode is already chosen —
    a LoRA run with frozen bottom layers is still LoRA (frozen base,
    checkpoint dtype), not full fine-tuning — they do not select the mode.
    See ``_setup_transformers``'s "Freeze training" block (runs before the
    mode-selection chain, unconditionally) and ``_validate_full_finetune``'s
    ``mode_conflicts`` (schema.py), which lets ``freeze_layers``/
    ``freeze_ratio`` combine with EITHER ``lora.r=0`` or plain ``lora.r>0``.

    #471 review — this used to be re-derived independently in three places
    (this function's own predecessor in ``_resolve_load_dtype``,
    ``commands/train.py::_build_hardware_fit_input``'s VRAM pre-flight
    ``peft`` classifier, and this module's ``setup()`` summary-label block),
    and two of the three had drifted apart in OPPOSITE directions:
    ``_build_hardware_fit_input`` didn't check ``lisa_enabled``/``lora.r==0``
    (under-predicting VRAM for those runs) and treated bare
    ``freeze_layers``/``freeze_ratio`` as sufficient on its own (over-
    predicting — and falsely refusing launches — for a LoRA run that merely
    freezes some layers). Unified here so the two call sites cannot drift
    again.
    """
    return bool(tcfg.unfrozen_parameters or tcfg.lisa_enabled or tcfg.lora.r == 0)


class SFTTrainerWrapper(StreamingSetupMixin, PackedLoraSetupMixin):
    """High-level wrapper that sets up model + tokenizer + trainer from SoupConfig."""

    def __init__(
        self,
        config: SoupConfig,
        device: str = "cuda",
        report_to: str = "none",
        deepspeed_config: Optional[str] = None,
        fsdp_config: Optional[dict] = None,
        trust_remote_code: bool = False,
    ):
        self.config = config
        self.device = device
        self.report_to = report_to
        self.deepspeed_config = deepspeed_config
        self.fsdp_config = fsdp_config
        self.trust_remote_code = trust_remote_code
        self.model = None
        self.tokenizer = None
        self.trainer = None
        # Layers below this index are frozen by the freeze plan; read by the
        # frozen-prefix cache. None until a plan resolves.
        self._frozen_prefix_cutoff: Optional[int] = None
        self._is_raft = False  # set in setup() when data.format == 'raft'
        self._quest_metadata: Optional[dict[str, Any]] = None
        self._quest_base_identity_before: Optional[str] = None
        # Resolve once — raises ValueError if model needs custom code but
        # the user did not opt in. Result is cached on the wrapper for use
        # by every from_pretrained() call below.
        from soup_cli.utils.trust_remote import (
            model_requires_trust_remote_code,
            resolve_trust_remote_code,
        )

        requires = model_requires_trust_remote_code(config.base) or False
        self._trust_remote_code = resolve_trust_remote_code(
            config.base,
            requested=trust_remote_code,
            console=console,
            requires_remote_code=requires,
        )

    def _build_rewind_trainer(
        self,
        base_cls: Any,
        trainer_kwargs: dict,
        *,
        rows: list,
        output_dir: Path,
        batch_size: int,
        grad_accum: int,
    ) -> Any:
        """Build the plain SFT trainer with the rewind flight recorder attached.

        ``rows`` is the ``load_dataset`` train list the text path maps 1:1 into
        ``train_ds``, so a recorded row id indexes it -- and its fingerprint is
        what ``soup rewind`` checks before previewing. Under a distributed launch
        each rank samples a shard, so the recorder is left off with one line.
        """
        from soup_cli.trainer.stream_setup import _distributed_launch

        if _distributed_launch():
            console.print(
                "[yellow]Rewind log off:[/] the recorder is single-process; "
                "this is a distributed launch"
            )
            self._rewind_notice = True
            return base_cls(**trainer_kwargs)

        from soup_cli.monitoring.rewind_log import RewindLog, dataset_fingerprint
        from soup_cli.trainer.rewind_hf import (
            attach_rewind_state,
            make_rewind_trainer_class,
        )

        trainer = make_rewind_trainer_class(base_cls)(**trainer_kwargs)
        log = RewindLog(
            output_dir / RewindLog.FILENAME,
            backend="transformers",
            task="sft",
            n_rows=len(rows),
            batch_size=batch_size,
            grad_accum=grad_accum,
            dataset_fingerprint=dataset_fingerprint(rows),
        )
        state = attach_rewind_state(trainer, log)
        self._rewind_log = log
        self._rewind_state = state
        if not state.failed and not log.disabled:
            console.print(f"[green]Rewind log:[/] {log.path}")
        return trainer

    def _report_rewind(self) -> None:
        """One line after training when the flight recorder lost records."""
        state = getattr(self, "_rewind_state", None)
        log = getattr(self, "_rewind_log", None)
        if state is None or log is None:
            return
        log.close()
        notes = []
        if state.summary() is not None:
            notes.append(state.summary())
        if log.dropped:
            notes.append(f"rewind: {log.dropped} malformed record(s) not written")
        for note in notes:
            console.print(f"[yellow]{note}[/]")

    def setup(self, dataset: dict):
        """Load model, tokenizer, apply LoRA, create trainer."""
        # Enable Rich progress bar for HuggingFace downloads
        _enable_hf_transfer_progress()

        cfg = self.config
        tcfg = cfg.training

        if getattr(tcfg, "lora_layers", None) is not None:
            from soup_cli.trainer.stream_setup import _distributed_launch

            if self.deepspeed_config or self.fsdp_config or _distributed_launch():
                raise ValueError(
                    "training.lora_layers requires single-device training without "
                    "DeepSpeed or FSDP"
                )

        # #353: seed before the model exists. Threading `seed` into
        # TrainingArguments is not enough on its own, because `get_peft_model`
        # draws `lora_A` before there is a Trainer to run `set_seed(args.seed)`.
        apply_training_seed(tcfg)

        # Refuse unsupported L2L options before any model load: a closed codec, an
        # auto-k this version cannot plan.
        self._l2l_recipe = None
        if tcfg.l2l:
            from soup_cli.trainer.stream_setup import _distributed_launch
            from soup_cli.utils.l2l_recipe import refuse_distributed_l2l, resolve_l2l_recipe

            refuse_distributed_l2l(
                _distributed_launch() or bool(getattr(self, "_distributed_stream", False))
            )
            self._l2l_recipe = resolve_l2l_recipe(tcfg)

        use_unsloth = cfg.backend == "unsloth"
        use_vision = cfg.modality == "vision"

        use_audio = cfg.modality == "audio"

        # v0.72.0 BETA — layer streaming replaces the model-load path entirely
        # (meta skeleton, never a resident load), so it dispatches ahead of the
        # backend branches. The schema already rejects streaming + unsloth/mlx
        # and streaming + vision/audio.
        use_streaming = bool(getattr(tcfg, "stream_layers", False))

        if use_vision:
            self._setup_vision_transformers(cfg, tcfg)
        elif use_audio:
            self._setup_audio_transformers(cfg, tcfg)
        elif use_streaming:
            self._setup_streaming_transformers(cfg, tcfg)
        elif use_unsloth:
            self._setup_unsloth(cfg, tcfg)
        else:
            self._setup_transformers(cfg, tcfg)

        # #1464: a streamed run holds its runtime from here on, and training's
        # cleanup context does not exist until train(). The streamed load above
        # releases the runtime on its own failures; this covers everything after it.
        try:
            self._finish_setup(dataset, cfg, tcfg, use_vision=use_vision, use_audio=use_audio)
        except BaseException:
            try:
                self._close_stream_runtime()
            except Exception as close_error:
                console.print(
                    "[yellow]Could not release the layer-streaming runtime: "
                    f"{for_terminal(str(close_error))}[/]"
                )
            self._close_packed_lora()
            raise

    def _finish_setup(self, dataset: dict, cfg, tcfg, *, use_vision: bool, use_audio: bool):
        """The rest of setup(), once the model is loaded (#1464)."""
        from transformers import TrainingArguments
        from trl import SFTTrainer

        # v0.71.23 #266 — the Spectrum full-FT branch leaves a raw (non-PEFT)
        # model, which has no get_nb_trainable_parameters(); fall back to a
        # direct parameter count.
        if hasattr(self.model, "get_nb_trainable_parameters"):
            trainable, total = self.model.get_nb_trainable_parameters()
        else:
            trainable = sum(
                p.numel() for p in self.model.parameters() if p.requires_grad
            )
            total = sum(p.numel() for p in self.model.parameters())
        # v0.72.2 — under NF4 streaming PEFT's total is wrong by ~6.5x. It
        # special-cases Params4bit as `numel * 2 * quant_storage.itemsize`,
        # which is right for a RESIDENT one (whose numel is the packed count)
        # but not for our `meta` placeholder, which still carries the LOGICAL
        # shape. Measured on SmolLM2-135M: 878,154,048 vs a true 134,515,008.
        # The sharder counted the real source elements, so use that.
        stream_total = getattr(self._stream_runtime, "total_params", 0)
        if stream_total:
            total = stream_total
        pct = 100 * trainable / total if total else 0.0
        # #340 — "LoRA applied" is a false statement on a full-FT run, and this
        # is the line an operator screenshots to show what trained.
        if tcfg.unfrozen_parameters:
            label = "Spectrum targeted FT"
        elif tcfg.lisa_enabled:
            label = "LISA full fine-tuning"
        elif tcfg.lora.r == 0 and cfg.modality == "text" and cfg.backend == "transformers":
            label = "Full fine-tuning"
        else:
            label = "LoRA applied"
        console.print(
            f"[green]{label}:[/] {trainable:,} trainable"
            f" / {total:,} total ({pct:.2f}%)"
        )

        # --- Batch size ---
        batch_size = tcfg.batch_size
        if batch_size == "auto":
            from soup_cli.utils.batch_probe import pick_batch_size
            from soup_cli.utils.gpu import get_gpu_info

            gpu_info = get_gpu_info()
            model_size = model_size_from_name(cfg.base)
            static_estimate = estimate_batch_size(
                model_params_b=model_size,
                seq_length=cfg.data.max_length,
                gpu_memory_bytes=gpu_info["memory_total_bytes"],
                quantization=tcfg.quantization,
                lora_r=tcfg.lora.r,
            )
            # v0.36.0 Part D: real OOM probe with cache short-circuit. Falls
            # back to the static estimate on CPU or when probe_fn unavailable.
            gpu_memory_gb_total = int(
                (gpu_info.get("memory_total_bytes") or 0) // (1024 ** 3)
            )
            # v0.40.3 (#64): live CUDA probe_fn — runs ONE forward+backward
            # on a synthetic batch per candidate before training. No-op on CPU.
            from soup_cli.utils.batch_probe import make_cuda_probe_fn

            probe_fn = make_cuda_probe_fn(
                self.model,
                self.tokenizer,
                max_length=cfg.data.max_length,
                device=self.device,
            )
            batch_size = pick_batch_size(
                static_estimate=static_estimate,
                strategy=tcfg.auto_batch_size_strategy,
                base=cfg.base,
                max_length=cfg.data.max_length,
                quantization=tcfg.quantization,
                lora_r=tcfg.lora.r,
                gpu_name=str(gpu_info.get("name") or "cpu"),
                gpu_memory_gb=gpu_memory_gb_total,
                probe_fn=probe_fn,
                console=console,
            )
            console.print(f"[green]Auto batch size:[/] {batch_size}")

        # --- Curriculum learning: sort dataset by difficulty ---
        if tcfg.curriculum:
            from soup_cli.utils.curriculum import sort_by_length

            if tcfg.curriculum_metric == "length":
                dataset["train"] = sort_by_length(dataset["train"])
                console.print(
                    f"[green]Curriculum learning enabled:[/] "
                    f"metric=length, buckets={tcfg.curriculum_buckets}"
                )
            else:
                console.print(
                    f"[yellow]Curriculum metric '{tcfg.curriculum_metric}' "
                    "requires pre-computed scores. Using length-based sorting.[/]"
                )
                dataset["train"] = sort_by_length(dataset["train"])

        # --- Dataset ---
        # v0.53.7 #86 — short-circuit tokenization when caller pre-tokenized
        # via `soup data preprocess`. Skips the format_row + tokenizer pass
        # entirely; rows already carry input_ids/labels/attention_mask.
        # v0.71.10 #199 — RAFT format: golden/distractor-doc rows are NOT
        # {messages}; build a pre-tokenised answer-only-mask dataset instead.
        self._is_raft = cfg.data.format == "raft"
        # v0.71.17 #253 — RAFT epoch-aware shuffle: when on, keep RAW rows so
        # the collator re-permutes documents per epoch (vs one baked order).
        self._raft_epoch_shuffle = self._is_raft and bool(
            getattr(cfg.data, "raft_epoch_shuffle", False)
        )
        pretok = _maybe_load_pretokenized(
            cfg.data, cfg.base, console, tcfg, task=cfg.task
        )
        if pretok is not None:
            train_ds, eval_ds = pretok
            _validate_pretokenized_targets(
                train_ds, split="train", max_length=cfg.data.max_length
            )
            if eval_ds is not None:
                _validate_pretokenized_targets(
                    eval_ds, split="validation", max_length=cfg.data.max_length
                )
        elif self._raft_epoch_shuffle:
            train_ds, eval_ds = self._prepare_raft_raw_dataset(dataset, cfg, tcfg)
        elif self._is_raft:
            train_ds, eval_ds = self._prepare_raft_dataset(dataset, cfg, tcfg)
        elif use_vision:
            train_ds, eval_ds = self._prepare_vision_dataset(dataset)
        elif use_audio:
            train_ds, eval_ds = self._prepare_audio_dataset(dataset)
        else:
            from soup_cli.data.sft_format import build_format_row

            format_row = build_format_row(
                tokenizer=self.tokenizer,
                data_cfg=cfg.data,
                console=console,
                training_cfg=tcfg,
            )
            train_ds = _map_text_sft_rows(
                dataset["train"],
                format_row=format_row,
                split="train",
                max_length=cfg.data.max_length,
            )
            eval_ds = None
            if "val" in dataset and dataset["val"]:
                eval_ds = _map_text_sft_rows(
                    dataset["val"],
                    format_row=format_row,
                    split="validation",
                    max_length=cfg.data.max_length,
                )

        # #1236 - Ensure assistant_masks exists alongside labels for TRL packing
        train_ds = _ensure_assistant_masks(train_ds)
        if eval_ds is not None:
            eval_ds = _ensure_assistant_masks(eval_ds)

        # Effective-data identity (#3705, first slice): hash the prepared rows
        # the trainer is about to consume, so a later verified resume can tell
        # changed data from the data this checkpoint trained on. Computed here,
        # after tokenization and masking, so it binds the tensors, not the raw
        # file. Runs outside the scope name their reason instead of writing a
        # partial identity; a verified resume of one refuses with that reason.
        self._resume_data_identity = None
        self._resume_data_identity_reason = resume_identity_scope_reason(
            task=cfg.task,
            backend=cfg.backend,
            pretokenized=pretok is not None,
            is_raft=self._is_raft,
            use_vision=use_vision,
            use_audio=use_audio,
            stream_layers=bool(getattr(tcfg, "stream_layers", False)),
        )
        if self._resume_data_identity_reason is None:
            self._resume_data_identity = _compute_resume_data_identity(
                train_ds, eval_ds, self.tokenizer, cfg, tcfg
            )
            if self._resume_data_identity is None:
                self._resume_data_identity_reason = (
                    "the prepared dataset is not a map-style dataset with "
                    "input_ids/labels columns"
                )

        # --- Output dir ---
        output_dir = Path(training_output_dir(cfg.output, cfg.experiment_name))
        output_dir.mkdir(parents=True, exist_ok=True)

        # #674 — QuEST calibration needs the actual tokenized training rows,
        # so this route is installed here rather than in _setup_transformers.
        # The schema requires an explicit batch size, therefore the earlier
        # auto-probe cannot silently size the unconverted model.
        if tcfg.quantization_aware == "quest":
            self._setup_quest(train_ds)

        # --- Calculate warmup steps from ratio (#1431) ---
        from soup_cli.utils.warmup import resolve_trainer_warmup_steps

        warmup_steps = resolve_trainer_warmup_steps(tcfg.warmup_ratio)

        # --- Training args ---
        # v0.33.0 #58: auto_mixed_precision wires pick_mixed_precision()
        # into bf16/fp16 kwargs. Default behaviour (bf16 on CUDA) preserved
        # when the auto flag is False.
        bf16_flag, fp16_flag = self._resolve_mixed_precision(tcfg, cfg.base)

        training_kwargs = {
            "output_dir": str(output_dir),
            "num_train_epochs": tcfg.epochs,
            "per_device_train_batch_size": batch_size,
            "gradient_accumulation_steps": tcfg.gradient_accumulation_steps,
            "learning_rate": tcfg.lr,
            "warmup_steps": warmup_steps,
            "weight_decay": tcfg.weight_decay,
            "max_grad_norm": tcfg.max_grad_norm,
            "optim": tcfg.optimizer,
            "lr_scheduler_type": tcfg.scheduler,
            "logging_steps": tcfg.logging_steps,
            **save_kwargs(tcfg),
            "bf16": bf16_flag,
            "fp16": fp16_flag,
            "report_to": self.report_to,
            "remove_unused_columns": False,
            "deepspeed": self.deepspeed_config,
            # #341: the general training seed. Until this landed there was no
            # knob at all, so every run took HF's defaults (seed=42,
            # data_seed=None) and replicates of one config differed only by row
            # permutation and GPU nondeterminism. `None` means "unset", and
            # unset must reproduce the pre-#341 numbers exactly, hence 42 rather
            # than a new default. #353 moved the resolution into utils.seeding
            # so the other 17 task wrappers resolve it identically.
            **training_seed_kwargs(tcfg),
            # #1223: evaluate the split handed to the trainer below, at the
            # resolved train batch. Before this nothing set eval_strategy, so
            # the default val_split was withheld and never evaluated.
            **training_eval_kwargs(cfg, eval_ds, batch_size=batch_size),
        }
        # #2661: without it the HF Trainer takes a visible GPU (CUDA or MPS) whatever
        # device this run resolved to.
        if str(self.device) == "cpu":
            training_kwargs["use_cpu"] = True

        # Curriculum: the length sort above reaches the model only if the
        # sampler keeps it. The Trainer's default sampler is random, which
        # dealt the sorted rows out in a seeded random order, so a
        # `curriculum: true` run saw no easier-to-harder progression at all.
        # Pre-tokenised data, packing and multipack keep the default; the
        # helper says why for each (#2863).
        if curriculum_keeps_sorted_order(
            curriculum=bool(tcfg.curriculum),
            pretokenized=pretok is not None,
            is_raft=self._is_raft,
            packing=bool(tcfg.packing),
            multipack=bool(getattr(tcfg, "multipack", False)),
        ):
            training_kwargs["train_sampling_strategy"] = "sequential"

        # FSDP2 — alternative to DeepSpeed. The helper also enables
        # torch.compile when tcfg.use_fsdp2_compile is True.
        from soup_cli.utils.fsdp import apply_fsdp_training_kwargs

        apply_fsdp_training_kwargs(
            training_kwargs,
            fsdp_config=self.fsdp_config,
            use_fsdp2_compile=tcfg.use_fsdp2_compile,
        )
        if self.fsdp_config and tcfg.use_fsdp2_compile:
            console.print("[green]torch.compile enabled on FSDP2[/]")

        # Gradient checkpointing — tiered (v0.28.0): bool or tier string.
        # v0.72.0: layer streaming checkpoints every layer itself, so enabling
        # HF's too would double-recompute silently (see layer_stream).
        from soup_cli.utils.layer_stream import should_enable_hf_gradient_checkpointing

        hf_grad_ckpt = should_enable_hf_gradient_checkpointing(
            tcfg.gradient_checkpointing, stream_layers=tcfg.stream_layers
        )
        if tcfg.gradient_checkpointing and not hf_grad_ckpt:
            console.print(
                "[dim]Gradient checkpointing: handled per-layer by layer "
                "streaming (HF's own is left off to avoid double recompute)[/]"
            )
        if hf_grad_ckpt:
            from soup_cli.utils.gpu import get_gpu_info
            from soup_cli.utils.gradient_ckpt import (
                plan_gradient_checkpointing,
            )

            gpu_memory_gb: Optional[float] = None
            try:
                gpu_memory_gb = get_gpu_info().get(
                    "memory_total_bytes", 0
                ) / (1024**3) or None
            except (KeyError, TypeError, ZeroDivisionError):
                gpu_memory_gb = None

            ckpt_plan = plan_gradient_checkpointing(
                self.model,
                tcfg.gradient_checkpointing,
                gpu_memory_gb=gpu_memory_gb,
            )
            training_kwargs.update(ckpt_plan.kwargs)
            if ckpt_plan.kwargs:
                console.print(
                    f"[green]Gradient checkpointing:[/] "
                    f"{ckpt_plan.description}"
                )

        if tcfg.lisa_enabled and training_kwargs.get("gradient_checkpointing"):
            # LISA freezes decoder parameters after DDP registers them.
            training_kwargs["ddp_find_unused_parameters"] = True

        # NEFTune — noisy embeddings for better fine-tuning quality
        if tcfg.neftune_alpha is not None:
            training_kwargs["neftune_noise_alpha"] = tcfg.neftune_alpha

        # LoRA+ — different learning rates for A and B matrices. Not a
        # TrainingArguments field: the optimizer is built and attached after the
        # trainer exists (attach_loraplus_optimizer), so it must NOT be forwarded
        # here (#724).

        # LoRA-FA — freezes LoRA A matrices and trains B matrices. Not a
        # TrainingArguments field: the optimizer is built and attached after the
        # trainer exists (attach_lorafa_optimizer), so it must NOT be forwarded
        # here (#725).

        # GaLore — memory-efficient full-parameter training
        if tcfg.use_galore:
            from soup_cli.utils.galore import get_galore_optimizer_and_params

            if tcfg.optimizer != "adamw_torch":
                console.print(
                    f"[yellow]GaLore overrides optimizer '{tcfg.optimizer}' "
                    f"with 'galore_adamw'.[/]"
                )
            galore_kwargs = get_galore_optimizer_and_params(
                galore_rank=tcfg.galore_rank,
                galore_update_proj_gap=tcfg.galore_update_proj_gap,
                galore_scale=tcfg.galore_scale,
            )
            training_kwargs.update(galore_kwargs)
            console.print(
                f"[green]GaLore enabled:[/] rank={tcfg.galore_rank}, "
                f"update_gap={tcfg.galore_update_proj_gap}, scale={tcfg.galore_scale}"
            )

        # #78 — only when Soup's own patch actually landed, so an unsupported
        # architecture keeps today's warning instead of becoming an HF exception.
        if getattr(self, "_liger_applied", False):
            training_kwargs["use_liger_kernel"] = True

        training_args = TrainingArguments(**training_kwargs)

        # #78 — `data.max_length` above 1024 was silently ignored on EVERY SFT run.
        # `SFTTrainer.__init__` converts a plain `TrainingArguments` with
        # `SFTConfig(**args.to_dict())`, and `max_length` is an SFT-only field that
        # `TrainingArguments` does not carry, so it always took SFTConfig's own
        # default of 1024. Measured before the fix: max_length=4096 produced 1024
        # tokens per sample, with no warning. Building the SFTConfig here mirrors
        # TRL's own conversion (including the hub_token dance it does) and adds the
        # one field that was being dropped.
        training_args = self._as_sft_config(
            training_args, cfg.data.max_length, packing=tcfg.packing,
        )

        # --- Trainer ---
        trainer_kwargs = {
            "model": self.model,
            "args": training_args,
            "train_dataset": train_ds,
            "eval_dataset": eval_ds,
            "processing_class": self.tokenizer,
        }

        # Sample packing — pack multiple short samples into one sequence
        if tcfg.packing:
            if cfg.data.max_length < 256:
                console.print(
                    f"[yellow]Warning:[/] packing=true with max_length={cfg.data.max_length} "
                    "may be suboptimal. Consider increasing max_length for better packing."
                )
            console.print("[green]Sample packing enabled[/]")

        # v0.40.4 #65 — multipack live wiring. ``make_multipack_trainer_class``
        # mixes a ``get_train_dataloader`` override into the SFTTrainer MRO
        # that returns a DataLoader whose ``batch_sampler`` is the FFD
        # bin-packing :class:`MultipackBatchSampler`. The factory is cached
        # so two ``multipack: true`` runs against the same base class share
        # the same subclass.
        use_multipack = bool(getattr(tcfg, "multipack", False))
        # Prefix-tree batches (utils/prefix_tree.py): the same kind of wiring, a
        # trainer subclass that builds its own training dataloader.
        use_prefix_tree = bool(getattr(tcfg, "prefix_tree", False))
        # #1693 -- with `stream_loss_chunk` the model returns no logits, which
        # TRL's `compute_loss` reads for its metrics. The schema keeps the
        # option to the two branches below that build `sft_cls`.
        sft_cls = SFTTrainer
        stream_hook = getattr(self, "_stream_loss_chunk_hook", None)
        cut_ce_hook = stream_hook is not None and getattr(stream_hook, "impl", None) == "cce"
        # ... and so does training.packed_lora (the packed step returns the loss and no logits).
        chunk_hook = stream_hook or getattr(self, "_packed_lora_hook", None)
        if chunk_hook is not None:
            from soup_cli.utils.stream_loss_chunk import (
                HOOK_ATTR,
                make_chunked_loss_trainer_class,
            )

            sft_cls = make_chunked_loss_trainer_class(SFTTrainer)
        if self._is_raft:
            # v0.71.10 #199 — RAFT uses a plain Trainer + weighted-CE loss
            # (answer-only mask via loss_weights; citation-span boost when
            # training.citation_faithful is set — #202). The pre-tokenised
            # rows + custom collator skip SFTTrainer's text-column processing.
            from transformers import Trainer

            from soup_cli.trainer.raft import (
                RaftDataCollator,
                make_raft_trainer_class,
            )

            raft_cls = make_raft_trainer_class(Trainer)
            if self._raft_epoch_shuffle:
                # v0.71.17 #253 — RAW rows + per-epoch re-tokenising collator +
                # a callback that advances the epoch salt at each epoch start.
                from soup_cli.trainer.raft import (
                    RaftEpochShuffleCollator,
                    RaftEpochState,
                    make_raft_epoch_callback,
                )

                epoch_state = RaftEpochState()
                collator = RaftEpochShuffleCollator(
                    self.tokenizer,
                    max_length=cfg.data.max_length,
                    epoch_state=epoch_state,
                    shuffle_seed=cfg.data.raft_shuffle_seed,
                    citation_faithful=bool(tcfg.citation_faithful),
                    citation_style=tcfg.citation_style or "bracket",
                )
            else:
                collator = RaftDataCollator(self.tokenizer)
            self.trainer = raft_cls(
                model=self.model,
                args=training_args,
                train_dataset=train_ds,
                eval_dataset=eval_ds,
                data_collator=collator,
                processing_class=self.tokenizer,
            )
            if self._raft_epoch_shuffle:
                self.trainer.add_callback(make_raft_epoch_callback(epoch_state))
                console.print(
                    "[green]RAFT epoch-shuffle:[/] documents re-permuted each "
                    "epoch (per-epoch salt)"
                )
            if tcfg.citation_faithful:
                console.print(
                    "[green]RAFT + citation-faithful:[/] answer-only mask "
                    f"with boosted [{tcfg.citation_style or 'bracket'}] "
                    "citation spans"
                )
            else:
                console.print("[green]RAFT trainer enabled:[/] answer-only loss mask")
        elif use_multipack:
            from soup_cli.utils.multipack_sampler import (
                validate_multipack_architecture,
            )
            from soup_cli.utils.multipack_trainer import (
                attach_multipack_state,
                detect_arch_name,
                lengths_from_dataset,
                make_multipack_trainer_class,
            )

            arch = detect_arch_name(self.model)
            if arch:
                validate_multipack_architecture(arch)
            trainer_cls = make_multipack_trainer_class(SFTTrainer)
            self.trainer = trainer_cls(**trainer_kwargs)
            attach_multipack_state(
                self.trainer,
                lengths=lengths_from_dataset(train_ds),
                max_seq_len=cfg.data.max_length,
                batch_size=batch_size,
                # #341 — this lookup used to be defensive cover for an
                # attribute that did not exist, so it was always 0. The field
                # exists now; unset still resolves to 0 so existing multipack
                # runs keep their row order.
                seed=(
                    DEFAULT_MULTIPACK_SEED if tcfg.seed is None else tcfg.seed
                ),
            )
            console.print("[green]Multipack FFD bin-packing sampler enabled[/]")
        elif use_prefix_tree:
            from soup_cli.utils.prefix_tree_trainer import make_prefix_tree_trainer_class

            self.trainer = make_prefix_tree_trainer_class(sft_cls)(**trainer_kwargs)
            self._attach_prefix_tree(
                batch_size=batch_size,
                max_length=cfg.data.max_length,
                seed=DEFAULT_MULTIPACK_SEED if tcfg.seed is None else tcfg.seed,
            )
        elif use_vision and not tcfg.packing:
            # Vision rows still contain PIL images and structured messages.
            # Plain Trainer must receive the custom collator directly; letting
            # SFTTrainer pre-tokenize them takes the text-only path on older TRL
            # and drops Idefics3's image-token expansion (#302).
            self.trainer = _make_vision_trainer(
                trainer_kwargs,
                processor=self.processor,
                max_length=cfg.data.max_length,
            )
        elif tcfg.l2l:
            self.trainer = self._build_l2l_trainer(sft_cls, trainer_kwargs, training_args)
        elif (
            tcfg.rewind_log
            and not cut_ce_hook
            and cfg.task == "sft"
            and pretok is None
            and not use_vision
            and not use_audio
        ):
            self.trainer = self._build_rewind_trainer(
                sft_cls,
                trainer_kwargs,
                rows=dataset["train"],
                output_dir=output_dir,
                batch_size=batch_size,
                grad_accum=int(tcfg.gradient_accumulation_steps),
            )
        else:
            self.trainer = sft_cls(**trainer_kwargs)
        if chunk_hook is not None:
            setattr(self.trainer, HOOK_ATTR, chunk_hook)

        # The recording trainer is the last branch above, so RAFT, multipack,
        # vision, audio and a pre-tokenised dataset all skip it -- silently,
        # until now. Silence is the failure this repo keeps filing: the run
        # writes no log, and `soup rewind` then offers "it was not an SFT run"
        # among its reasons, which is false. Name the reason once, here, where
        # every skipping path lands.
        if tcfg.rewind_log and getattr(self, "_rewind_state", None) is None:
            if not getattr(self, "_rewind_notice", False):
                console.print(
                    "[yellow]Rewind log off:[/] "
                    + rewind_skip_reason(
                        task=cfg.task,
                        pretokenized=pretok is not None,
                        is_raft=self._is_raft,
                        multipack=use_multipack,
                        vision=use_vision,
                        audio=use_audio,
                        prefix_tree=use_prefix_tree,
                        l2l=tcfg.l2l,
                        cut_ce=cut_ce_hook,
                    )
                )

        # #336 — DeepSpeed + LoRA died on every stage before the first step.
        # HF builds two optimizer parameter groups (decay / no-decay) and with
        # LoRA the no-decay group is empty; DeepSpeed drops it while the LR
        # scheduler keeps two ``base_lrs``, and torch >= 2.13's strict ``zip``
        # raises at ``lr_scheduler.step()``. The guard prunes the empty group
        # inside ``create_optimizer``, i.e. before the scheduler is built.
        # Only under DeepSpeed: full fine-tuning populates both groups and the
        # ordinary path must not have its optimizer rewritten.
        if self.deepspeed_config:
            from soup_cli.utils.deepspeed import attach_empty_param_group_guard

            attach_empty_param_group_guard(self.trainer)

        # Every branch of setup() has built self.trainer by now, and train() has not yet
        # prepared the optimizer (which is when accelerate takes the scaler).
        self._apply_fp16_init_scale(tcfg)

        self._output_dir = str(output_dir)
        self._batch_size = batch_size
        self._layer_select_callback = None
        if getattr(tcfg, "lora_layers", None) is not None:
            from soup_cli.utils.layer_select import attach_layer_select_callback

            if self.trainer.args.n_gpu > 1:
                raise ValueError("training.lora_layers requires single-device training")
            self._layer_select_callback = attach_layer_select_callback(
                self.trainer, tcfg, self._output_dir, console
            )

        # #351: normalise every `checkpoint-*` adapter as the Trainer writes it.
        # The final save is repaired at the end of `train()`; HF dispatches
        # `on_save` only for the periodic checkpoints, so the two call sites
        # cover different files and neither is redundant.
        #
        # Attached in `setup()` rather than alongside the other callbacks in
        # `train()` because `CallbackHandler.call_event` dispatches in insertion
        # order and `HFPushCallback.on_save` UPLOADS `checkpoint-{step}` on this
        # same event. `--push-as` adds that callback straight to this trainer
        # once `setup()` has returned (`commands/train.py`), so a normalisation
        # attached any later than it would publish the prefixed adapter and keep
        # the repaired one to itself. Being ahead of anything the caller adds is
        # the whole point of the position.
        from soup_cli.utils.peft_wiring import attach_compile_prefix_callback

        attach_compile_prefix_callback(self.trainer, tcfg, self._output_dir, console)

        # #3705 — write the effective-data identity into every checkpoint-N
        # directory HF saves, so a later verified resume can compare against
        # it. Attached in setup() for the same ordering reason as the
        # compile-prefix callback: on_save fires in insertion order, and a
        # callback added any later would sit behind anything the caller adds.
        if getattr(self, "_resume_data_identity", None) is not None:
            from soup_cli.utils.resume_identity import attach_resume_identity_callback

            attach_resume_identity_callback(
                self.trainer, self._resume_data_identity, self._output_dir
            )
        from soup_cli.utils.fsdp import prepare_fsdp2_tied_embeddings

        if prepare_fsdp2_tied_embeddings(self.trainer):
            console.print("[green]FSDP2:[/] joint sharding configured for tied embeddings")
        if self._quest_metadata is not None:
            from soup_cli.utils.quest import QuestMetadataCallback

            self.trainer.add_callback(
                QuestMetadataCallback(self._output_dir, self._quest_metadata)
            )

    def _apply_fp16_init_scale(self, tcfg) -> None:
        """``training.fp16_init_scale``: start the fp16 GradScaler low.

        Prints one line either way, so a set key that did nothing is visible in the log.
        """
        if tcfg.fp16_init_scale is None:
            return
        from soup_cli.utils.mixed_precision import apply_fp16_init_scale

        if apply_fp16_init_scale(self.trainer, tcfg.fp16_init_scale):
            console.print(f"[green]fp16 GradScaler:[/] starts at {tcfg.fp16_init_scale}")
        else:
            console.print(
                "[yellow]training.fp16_init_scale ignored:[/] this run has no plain "
                "fp16 GradScaler (a bf16 run, or fp16 under DeepSpeed or FSDP)"
            )

    def _setup_quest(self, train_ds: Any) -> None:
        """Calibrate and install #674's explicit mixed fake-quant route."""
        from pathlib import Path

        from soup_cli.trainer.stream_setup import _distributed_launch

        if self.deepspeed_config or self.fsdp_config or _distributed_launch():
            raise ValueError(
                "quantization_aware='quest' first slice is single-GPU only; "
                "DDP, DeepSpeed and FSDP have not been measured"
            )
        from soup_cli.utils.quest import (
            CALIBRATION_EXAMPLES,
            METADATA_NAME,
            calibrate_activation_scales,
            calibration_rows_sha256,
            install_mixed_quest,
            load_metadata,
            resolve_base_model_identity,
            restore_mixed_quest,
            validate_cuda_hardware,
        )

        gpu_name, capability = validate_cuda_hardware()
        declaration = getattr(self.model.config, "soup_quest", None)
        source = Path(self.config.base)
        if declaration is not None or (source / METADATA_NAME).is_file():
            if not source.is_dir():
                raise ValueError(
                    "QuEST continuation requires a local artifact with its metadata sidecar"
                )
            base_identity = resolve_base_model_identity(self.config.base)
            before = getattr(self, "_quest_base_identity_before", None)
            if before is not None and before != base_identity:
                raise ValueError("QuEST local base changed while the model was loading")
            metadata = load_metadata(source)
            if declaration != metadata:
                raise ValueError("QuEST config declaration does not match the mandatory sidecar")
            restore_mixed_quest(self.model, metadata)
            self._quest_metadata = metadata
            console.print(
                "[green]QuEST continuation:[/] restored the artifact's fixed calibration "
                "and 168 W4 / 161 A4 + 7 A16 route"
            )
            return
        console.print(
            "[cyan]QuEST calibration:[/] selecting fixed activation clips on "
            "the first 32 tokenized training rows"
        )
        if len(train_ds) < CALIBRATION_EXAMPLES:
            raise ValueError(
                f"QuEST calibration requires at least {CALIBRATION_EXAMPLES} "
                f"training rows; got {len(train_ds)}"
            )
        # Snapshot once. A lazy/custom dataset must not be able to return one
        # set of rows for scale selection and another for the persisted digest.
        calibration_rows = [
            train_ds[index] for index in range(CALIBRATION_EXAMPLES)
        ]
        calibration_sha256 = calibration_rows_sha256(calibration_rows)
        scales = calibrate_activation_scales(self.model, calibration_rows)
        base_identity = resolve_base_model_identity(self.config.base)
        before = getattr(self, "_quest_base_identity_before", None)
        if before is not None and before != base_identity:
            raise ValueError("QuEST local base changed while the model was loading")
        self._quest_metadata = install_mixed_quest(
            self.model,
            activation_scales=scales,
            base_model=base_identity,
            calibration_sha256=calibration_sha256,
        )
        # Store a second copy in HF config so generic artifact inspection says
        # what ran even before a Soup-aware loader reads the full sidecar.
        self.model.config.soup_quest = self._quest_metadata
        console.print(
            "[green]QuEST mixed route enabled:[/] 168 W4 weights; 161 A4 + "
            f"7 A16 activations; group=128 on {gpu_name} "
            f"(SM {capability[0]}.{capability[1]})\n"
            "[yellow]Experimental:[/] route provenance is evaluation-only; "
            "this is not pure W4A4 or packed INT4"
        )

    def _prepare_raft_dataset(self, dataset: dict, cfg, tcfg):
        """v0.71.10 #199 — build pre-tokenised RAFT rows (answer-only mask).

        Each ``{query, golden_doc, distractor_docs, answer}`` row is composed
        into a prompt + answer with deterministic ``[doc-N]`` ids
        (:func:`soup_cli.utils.raft.build_raft_prompt`) then tokenised with the
        prompt span masked. When ``citation_faithful`` is set, citation spans
        in the answer get a boosted ``loss_weights`` entry.
        """
        from datasets import Dataset

        from soup_cli.utils.raft import build_raft_prompt, tokenize_raft_example

        shuffle_seed = cfg.data.raft_shuffle_seed
        citation = bool(tcfg.citation_faithful)
        style = tcfg.citation_style or "bracket"
        max_length = cfg.data.max_length
        tokenizer = self.tokenizer

        def _fmt(example: dict, idx: int) -> dict:
            composed = build_raft_prompt(
                example, shuffle_seed=shuffle_seed, row_index=idx
            )
            return tokenize_raft_example(
                tokenizer,
                composed,
                max_length=max_length,
                citation_faithful=citation,
                citation_style=style,
            )

        def _has_trainable_tokens(example: dict) -> bool:
            # A row whose prompt fills `max_length` truncates the answer away,
            # leaving an all-masked (loss_weights all 0.0) row that contributes
            # a zero gradient. Drop such rows so they don't silently shrink the
            # effective dataset (code-review M4).
            return any(w > 0.0 for w in example["loss_weights"])

        def _map_and_filter(raw, split: str):
            mapped = raw.map(
                _fmt, with_indices=True, remove_columns=raw.column_names
            )
            kept = mapped.filter(_has_trainable_tokens)
            dropped = len(mapped) - len(kept)
            if dropped:
                console.print(
                    f"[yellow]RAFT:[/] dropped {dropped} {split} row(s) whose "
                    f"prompt filled max_length={max_length} (answer fully "
                    "truncated -> all-masked). Raise max_length to keep them."
                )
            return kept

        train_ds = _map_and_filter(Dataset.from_list(dataset["train"]), "train")
        eval_ds = None
        if "val" in dataset and dataset["val"]:
            eval_ds = _map_and_filter(Dataset.from_list(dataset["val"]), "val")
        return train_ds, eval_ds

    def _prepare_raft_raw_dataset(self, dataset: dict, cfg, tcfg):
        """v0.71.17 #253 — keep RAW RAFT rows for per-epoch re-shuffling.

        Unlike :meth:`_prepare_raft_dataset` (which bakes one document order at
        tokenisation time), this keeps the raw ``{query, golden_doc,
        distractor_docs, answer}`` rows + a stable ``_raft_row_index`` so the
        :class:`~soup_cli.trainer.raft.RaftEpochShuffleCollator` re-composes +
        re-tokenises them with a per-epoch salt. Rows whose prompt fills
        ``max_length`` at epoch 0 (answer fully truncated → all-masked) are
        dropped up front so the dataset length is stable across epochs.
        """
        from datasets import Dataset

        from soup_cli.utils.raft import build_raft_prompt, tokenize_raft_example

        shuffle_seed = cfg.data.raft_shuffle_seed
        citation = bool(tcfg.citation_faithful)
        style = tcfg.citation_style or "bracket"
        max_length = cfg.data.max_length
        tokenizer = self.tokenizer

        def _survives(raw: dict, idx: int) -> bool:
            composed = build_raft_prompt(
                raw, shuffle_seed=shuffle_seed, row_index=idx, epoch=0
            )
            tok = tokenize_raft_example(
                tokenizer,
                composed,
                max_length=max_length,
                citation_faithful=citation,
                citation_style=style,
            )
            return any(w > 0.0 for w in tok["loss_weights"])

        def _build_raw(rows: list, split: str):
            kept: list[dict] = []
            for idx, raw in enumerate(rows):
                if _survives(raw, idx):
                    row = dict(raw)
                    row["_raft_row_index"] = idx
                    kept.append(row)
            dropped = len(rows) - len(kept)
            if dropped:
                console.print(
                    f"[yellow]RAFT:[/] dropped {dropped} {split} row(s) whose "
                    f"prompt filled max_length={max_length} (answer fully "
                    "truncated -> all-masked). Raise max_length to keep them."
                )
            return Dataset.from_list(kept)

        train_ds = _build_raw(dataset["train"], "train")
        eval_ds = None
        if "val" in dataset and dataset["val"]:
            eval_ds = _build_raw(dataset["val"], "val")
        return train_ds, eval_ds

    def _resolve_mixed_precision(self, tcfg, base_model: str) -> tuple[bool, bool]:
        """Return ``(bf16, fp16)`` flags for TrainingArguments.

        - When ``tcfg.auto_mixed_precision`` is True: query GPU compute
          capability and call :func:`pick_mixed_precision` to decide.
        - Otherwise: bf16 on a CUDA card that supports it, fp16 on one that
          does not.

        The default used to be a flat ``bf16 on CUDA``, which is not a
        preference on a pre-Ampere card but a hard stop: transformers raises
        *"Your setup doesn't support bf16/gpu. You need Ampere+ GPU with
        cuda>=11.0"* while building TrainingArguments, so every run on a T4 or
        a P100 — Colab's and Kaggle's free tiers — died before step 0 whether
        it streamed or not (found by the #385 live smoke). Asking the card
        cannot regress a working setup: where bf16 is supported the answer is
        unchanged, and where it is not the previous behaviour was a crash.
        """
        if not getattr(tcfg, "auto_mixed_precision", False):
            return bf16_fp16_flags(self.device, allow_mps_bf16=True)

        if self.device != "cuda":
            # ``auto_mixed_precision`` predates MPS support and its model/CC
            # heuristic is CUDA-specific.  Keep CPU disabled, but do not let
            # enabling the option undo the validated MPS policy above.
            return bf16_fp16_flags(self.device, allow_mps_bf16=True)

        picked = self._auto_mixed_precision_pick(base_model)
        if picked is None:
            return (self.device == "cuda", False)
        mode, _cc = picked
        return (mode == "bf16", mode == "fp16")

    def _auto_mixed_precision_pick(self, base_model: str) -> Optional[tuple[str, float]]:
        """``(mode, compute capability)`` that ``pick_mixed_precision`` gives the CUDA card.

        ``None`` when the card or the model name cannot be read; the callers then keep
        their defaults. The one answer for the run: ``_resolve_load_dtype`` (the dtype
        the base is stored in), ``_kbit_compute_dtype`` (#2683, the dtype a 4-bit/8-bit
        base's unquantized weights keep) and ``_resolve_mixed_precision`` (the dtype it
        trains in) all read it, so it is asked once per base and the "Auto mixed-precision
        picked" line prints once, however many of them a run reaches.
        """
        picks = self.__dict__.setdefault("_auto_mixed_precision_picks", {})
        if base_model not in picks:
            picked = self._read_auto_mixed_precision_pick(base_model)
            picks[base_model] = picked
            if picked is not None:
                console.print(
                    f"[green]Auto mixed-precision picked:[/] {picked[0]} "
                    f"(model={base_model}, cc={picked[1]})"
                )
        return picks[base_model]

    @staticmethod
    def _read_auto_mixed_precision_pick(base_model: str) -> Optional[tuple[str, float]]:
        """Ask the card and ``pick_mixed_precision``; ``None`` when either cannot answer."""
        try:
            import torch

            major, minor = torch.cuda.get_device_capability()
            cc = float(f"{major}.{minor}")
        except (ImportError, RuntimeError, AssertionError, OSError):
            return None

        from soup_cli.utils.mixed_precision import pick_mixed_precision

        try:
            return pick_mixed_precision(base_model, cc), cc
        except ValueError:
            return None

    def _kbit_compute_dtype(self, tcfg, base_model: str):
        """The dtype a 4-bit/8-bit run computes in, for ``prepare_kbit_model`` (#2609).

        What ``TrainingArguments`` gets: an ``auto_mixed_precision`` pick of fp16 on a bf16
        card keeps PEFT's fp32 non-quantised weights, instead of putting bf16 weights under
        an fp16 run.
        """
        from soup_cli.utils.kbit_prepare import kbit_compute_dtype

        if not getattr(tcfg, "auto_mixed_precision", False):
            return kbit_compute_dtype(self.device)
        bf16, _fp16 = self._resolve_mixed_precision(tcfg, base_model)
        return kbit_compute_dtype(self.device, prefer_fp16=not bf16)

    def _resolve_load_dtype(self, tcfg):
        """Decide the ``dtype`` kwarg for ``from_pretrained`` (#339, #471, #492).

        Two cases, told apart by the module-level ``is_full_finetune`` (also
        used by ``commands/train.py``'s VRAM pre-flight, so the two cannot
        drift apart the way they did before #471):

        - Trainable base — full fine-tuning: explicit ``torch.float32``. This
          is a DELIBERATE numerics decision (#339 AC2), not the accidental
          default this issue exists to remove — the parameters an optimizer
          actually steps stay fp32 master weights rather than silently
          inheriting whatever the checkpoint happened to be stored in. This
          branch is centralized in ``resolve_base_load_dtype`` so SFT and
          pretraining LISA cannot drift.
        - Frozen base (LoRA / QLoRA — the base never receives an optimizer
          step): delegate to ``resolve_frozen_base_load_dtype`` (#492, added
          for the other twelve trainers) rather than re-deriving the same
          card-aware decision inline. It preserves the checkpoint's OWN
          dtype (``"auto"``) instead of the HF default of upcasting every
          load to fp32 — measured on an H100, Llama-3.1-8B, LoRA, frozen
          base: 48,241 MiB -> 18,658 MiB peak (2.59x / 28.9 GB),
          byte-identical across 3 repeats — except on a pre-Ampere CUDA card
          (T4 / P100 / V100 / GTX 16xx / RTX 20xx), where ``"auto"`` on a
          bf16 checkpoint would give bf16 STORAGE while training compute
          correctly stays fp16 (``bf16_fp16_flags`` — the same helper
          ``_resolve_mixed_precision`` above calls for the SAME card
          question), the exact class of bug v0.73.1 (#385/#387) removed from
          fourteen other places, and on a CPU without native bf16 units
          (``cpu_supports_native_bf16`` — no AVX512-BF16/AMX), where ``"auto"``
          would emulate every base matmul in bf16, measured 11.5x slower
          end-to-end (#3164); a CPU whose bf16 units are native keeps
          ``"auto"``. One resolver instead of two duplicated
          implementations (#492 review) — this was itself the finding that
          produced #492's helper.
        - ``auto_mixed_precision`` picking fp16 on a card that has bf16 (the
          Qwen2 / Qwen2.5 / Phi-3 entries of ``KNOWN_PRECISION_QUIRKS``): the
          same split from the other side, so an unquantized frozen base loads
          ``torch.float16``, as it does on a pre-Ampere card. Left at ``"auto"``,
          a bf16 checkpoint under fp16 autocast has each frozen weight cast to
          an fp16 copy that the backward pass keeps, and its bf16 + fp16
          residual adds promote the hidden states to fp32: one LoRA step of
          Qwen2.5-1.5B at 4 x 128 peaked at 7.81 GiB against 4.94 GiB with the
          storage matching the compute (RTX PRO 5000, sm_120). A 4/8-bit base is
          left alone: k-bit preparation casts its unquantized weights to fp32.

        The loader uses ``dtype`` consistently with the declared Transformers
        5.16.1 floor (#2200); the former ``torch_dtype`` spelling is deprecated.
        This changes the argument name, not the precision decision above.
        """
        dtype = resolve_base_load_dtype(
            self.device, full_finetune=is_full_finetune(tcfg)
        )
        if (
            isinstance(dtype, str)
            and dtype == "auto"
            and self.device == "cuda"
            and getattr(tcfg, "auto_mixed_precision", False)
            and getattr(tcfg, "quantization", "none") == "none"
        ):
            picked = self._auto_mixed_precision_pick(self.config.base)
            if picked is not None and picked[0] == "fp16":
                import torch

                return torch.float16
        return dtype

    def _attach_prefix_tree(self, *, batch_size: int, max_length: int, seed: int) -> None:
        """``training.prefix_tree``: plan the rows, check the model, say what it saves.

        The model check raises before any step when the model does not compute
        a prefix-tree row as it computes the ordinary batch.
        """
        from soup_cli.utils.prefix_tree_trainer import (
            _model_float_dtype,
            attach_prefix_tree_state,
            check_prefix_tree_model,
            dropout_in_model,
            examples_from_dataset,
            planning_notice,
            verification_examples,
        )

        dropped = dropout_in_model(self.model)
        if dropped:
            shown = ", ".join(dropped[:4])
            if len(dropped) > 4:
                shown += f" and {len(dropped) - 4} more"
            raise ValueError(
                f"training.prefix_tree needs a model that applies no dropout in training; "
                f"this one does: {shown}. A prefix-tree row computes a shared beginning "
                "once, so one dropout mask would serve every example that shares it and "
                "the loss would no longer be the ordinary batch's. Set those rates to 0 "
                "in the model's config or set training.prefix_tree: false."
            )
        trainer = self.trainer
        collator = trainer.data_collator
        pad_token_id = getattr(collator, "pad_token_id", None)
        if pad_token_id is None:
            pad_token_id = getattr(self.tokenizer, "pad_token_id", None)
        if pad_token_id is None:
            pad_token_id = getattr(self.tokenizer, "eos_token_id", None) or 0
        try:
            notice = planning_notice(len(trainer.train_dataset), int(max_length))
        except TypeError:
            notice = None  # no length: examples_from_dataset refuses it below
        if notice:
            console.print(f"[yellow]Prefix-tree batches:[/] {notice}.")
        examples = examples_from_dataset(trainer.train_dataset, collator)
        state = attach_prefix_tree_state(
            trainer,
            examples=examples,
            max_tokens=int(max_length),
            batch_size=int(batch_size),
            pad_token_id=int(pad_token_id),
            seed=int(seed),
            drop_last=bool(getattr(trainer.args, "dataloader_drop_last", False)),
        )
        # Checked on real training examples, the ones the first planned row holds:
        # half-precision arithmetic on tokens a model never saw is too unstable
        # to verify anything (see verify_prefix_tree_model).
        verdict = check_prefix_tree_model(
            self.model,
            pad_token_id=int(pad_token_id),
            examples=verification_examples(
                examples, state.sampler.rows, max_tokens=int(max_length)
            ),
        )
        if verdict.mask == "additive":
            state.additive_dtype = _model_float_dtype(self.model)
        stats = state.sampler.stats
        console.print(
            f"[green]Prefix-tree batches enabled:[/] {stats.examples} examples in "
            f"{stats.rows} rows, {stats.tree_tokens:,} tokens per epoch instead of "
            f"{stats.source_tokens:,} ({stats.ratio:.2f}x fewer)"
        )
        console.print(
            f"[dim]Prefix-tree model check ({verdict.mask} mask): logits differ from the "
            f"ordinary batch by {verdict.error:.3g} of a range of {verdict.scale:.3g}; "
            f"this model's own layout noise {verdict.noise:.3g}; a plain causal mask "
            f"moves them by {verdict.mask_control:.3g}, wrong positions by "
            f"{0.0 if verdict.control is None else verdict.control:.3g}[/]"
        )
        if stats.ratio < 1.02:
            per_row = stats.examples / max(stats.rows, 1)
            console.print(
                "[yellow]Prefix-tree batches:[/] these examples share almost no "
                "untrained beginning, so an epoch runs as many tokens as before; a row "
                f"still holds {per_row:.1f} examples on average. Sharing needs prompt "
                "tokens that are not trained on (data.train_on_responses_only) and that "
                "several examples begin with."
            )

    @staticmethod
    def _as_sft_config(training_args, max_length, packing=False):
        """Convert `TrainingArguments` -> `SFTConfig`, carrying SFT-only fields.

        Mirrors what `SFTTrainer.__init__` does with a plain `TrainingArguments`,
        so nothing else about the run changes. Falls back to the original object if
        this TRL cannot be converted that way — the caller then gets exactly the
        previous behaviour rather than a crash, and the shipped test pins the
        conversion so a silent fallback cannot hide a regression.
        """
        try:
            from trl import SFTConfig
        except ImportError:
            return training_args
        if isinstance(training_args, SFTConfig):
            training_args.max_length = max_length
            training_args.packing = packing
            return training_args
        try:
            dict_args = training_args.to_dict()
            dict_args["hub_token"] = training_args.hub_token  # to_dict hides it
            dict_args.pop("push_to_hub_token", None)
            dict_args["max_length"] = max_length
            dict_args["packing"] = packing
            return SFTConfig(**dict_args)
        except (TypeError, ValueError):
            return training_args

    def _setup_transformers(self, cfg, tcfg):
        """Load model via standard transformers + peft pipeline."""
        from peft import TaskType, get_peft_model
        from transformers import AutoTokenizer

        from soup_cli.utils.kimi_k2 import (
            UnsupportedKimiK2Error,
            resident_kimi_k2_rope_refusal,
        )
        from soup_cli.utils.moe import detect_moe_model

        # #2104 — the resident Kimi K2 route rewrites the checkpoint config in memory and
        # never runs the repository's config code, so there is no config for a rope
        # override to land on. Refuse before AutoConfig (which would execute that code
        # under trust_remote_code) or a tokenizer is fetched.
        rope_refusal = resident_kimi_k2_rope_refusal(
            cfg.base,
            getattr(tcfg, "rope_scaling_type", None),
            stream_layers=getattr(tcfg, "stream_layers", None),
        )
        if rope_refusal is not None:
            raise UnsupportedKimiK2Error(rope_refusal)

        if tcfg.quantization_aware == "quest":
            # Fail before ``device_map='auto'`` can shard the model across
            # several visible cards; this first engineering slice is explicitly
            # single-GPU and its dense Hadamard route has not been measured
            # under DDP, DataParallel, DeepSpeed or FSDP.
            from soup_cli.utils.quest import resolve_base_model_identity, validate_cuda_hardware

            validate_cuda_hardware()
            self._quest_base_identity_before = resolve_base_model_identity(cfg.base)

        # training.packed_lora -- the machine and the model's config, before anything is loaded.
        self._begin_packed_lora(cfg, tcfg)

        # Liger Kernel — apply fused ops BEFORE model loading
        if tcfg.use_liger:
            from soup_cli.utils.liger import apply_liger_kernel

            # #78 — record whether the patch actually landed. `_build_trainer`
            # needs it: patching the model is only half the job, because TRL and
            # HF read `TrainingArguments.use_liger_kernel` to know the fused path
            # returns `logits=None`. Without that flag TRL's entropy metric is not
            # guarded and `entropy_from_logits(None)` raises at step 0, so
            # `use_liger: true` crashed instead of running. Reproduced on trl
            # 0.26.2 and 0.19.1, i.e. across the whole supported pin.
            self._liger_applied = bool(apply_liger_kernel(cfg.base))
            if self._liger_applied:
                console.print(
                    "[green]Liger Kernel enabled:[/] fused RMSNorm, SwiGLU, CrossEntropy, RoPE"
                )
            else:
                console.print("[yellow]Liger Kernel: no matching architecture found[/]")

        # Cut Cross-Entropy (v0.28.0) — patch BEFORE model loading
        if tcfg.use_cut_ce:
            from soup_cli.utils.cut_ce import NO_MATCHING_ARCHITECTURE_MESSAGE, apply_cut_ce

            if apply_cut_ce(cfg.base):
                console.print(
                    "[green]Cut Cross-Entropy enabled:[/] "
                    "large-vocab CE replaced with chunked CCE kernel"
                )
            else:
                console.print(f"[yellow]Cut Cross-Entropy: {NO_MATCHING_ARCHITECTURE_MESSAGE}[/]")

        console.print(f"[dim]Loading tokenizer: {cfg.base}[/]")
        # Same alignment as the streamed route (stream_setup.py): on the resident K2
        # route the tokenizer is resolved against the guarded native config, so
        # AutoTokenizer does not read config.json again under the user's
        # trust_remote_code and, for a repository with an auto_map (Kimi K2), import
        # and run its configuration module. Off the K2 route the call is unchanged.
        from soup_cli.utils.kimi_k2 import (
            load_resident_model_config,
            uses_resident_kimi_k2_route,
        )

        resident_tokenizer_config = (
            load_resident_model_config(cfg.base, **base_revision_kwargs(cfg.base))
            if uses_resident_kimi_k2_route(cfg.base)
            else None
        )
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                cfg.base,
                **(
                    {"config": resident_tokenizer_config}
                    if resident_tokenizer_config is not None
                    else {}
                ),
                trust_remote_code=self._trust_remote_code,
                **base_revision_kwargs(cfg.base),
            )
        except Exception:
            # Kimi K2's tokenizer is repository code that imports tiktoken: say so by name.
            # The streamed route has printed this hint since #2107; the resident route
            # (#2104) dies at the same tokenizer without it. print_ is K2-gated itself
            # (the base's config.json must declare model_type: kimi_k2) and never raises.
            from soup_cli.utils.kimi_k2 import print_kimi_k2_tokenizer_hint

            print_kimi_k2_tokenizer_hint(cfg.base, console, **base_revision_kwargs(cfg.base))
            raise
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Quantization (v0.38.0 Quant Menu — see soup_cli.utils.quant_menu)
        from soup_cli.utils.quant_menu import build_quantization_config_for_loader

        quant_config_obj = build_quantization_config_for_loader(
            tcfg=tcfg,
            base=cfg.base,
            console=console,
        )

        console.print(f"[dim]Loading model: {cfg.base}[/]")
        # On CPU, use device_map="cpu" to avoid meta tensors from "auto"
        dev_map = resolve_device_map(self.device)
        model_kwargs = {
            "trust_remote_code": self._trust_remote_code,
            "device_map": dev_map,
            "dtype": self._resolve_load_dtype(tcfg),
        }
        if quant_config_obj is not None:
            model_kwargs["quantization_config"] = quant_config_obj

        # FlashAttention — set attn_implementation for faster attention
        if tcfg.use_flash_attn:
            from soup_cli.utils.flash_attn import get_attn_implementation

            attn_impl = get_attn_implementation(tcfg.use_flash_attn, self.device)
            if attn_impl:
                model_kwargs["attn_implementation"] = attn_impl
                console.print(f"[green]FlashAttention enabled:[/] {attn_impl}")

        rope_config = None
        if tcfg.rope_scaling_type:
            from transformers import AutoConfig

            from soup_cli.utils.long_context import apply_long_context_config

            model_config = AutoConfig.from_pretrained(
                cfg.base, trust_remote_code=self._trust_remote_code,
                **base_revision_kwargs(cfg.base),
            )
            rope_config = apply_long_context_config(
                model_config,
                target_length=cfg.data.max_length,
                rope_scaling_type=tcfg.rope_scaling_type,
                model_name=cfg.base,
                yarn_factor=tcfg.yarn_factor,
                yarn_attn_factor=tcfg.yarn_attn_factor,
                yarn_beta_fast=tcfg.yarn_beta_fast,
                yarn_beta_slow=tcfg.yarn_beta_slow,
            )
            if rope_config:
                model_kwargs["config"] = model_config

        from soup_cli.utils.kimi_k2 import load_resident_model

        self.model = load_resident_model(
            cfg.base,
            model_kwargs={**model_kwargs, **base_revision_kwargs(cfg.base)},
            console=console,
        )
        from soup_cli.utils.data_pipeline import apply_vocab_expansion

        apply_vocab_expansion(
            self.tokenizer,
            self.model,
            cfg.data,
        )
        if rope_config:
            console.print(
                f"[green]Long-context enabled:[/] RoPE {tcfg.rope_scaling_type} "
                f"scaling to {cfg.data.max_length} tokens"
            )

        # MoE aux loss for load balancing
        is_moe = detect_moe_model(self.model)
        if is_moe and tcfg.moe_aux_loss_coeff > 0:
            if hasattr(self.model.config, "router_aux_loss_coef"):
                self.model.config.router_aux_loss_coef = tcfg.moe_aux_loss_coeff
            if hasattr(self.model.config, "output_router_logits"):
                self.model.config.output_router_logits = True
            console.print(
                f"[green]MoE detected:[/] aux_loss_coeff={tcfg.moe_aux_loss_coeff}"
            )

        if tcfg.quantization in ("4bit", "8bit"):
            from soup_cli.utils.kbit_prepare import prepare_kbit_model
            from soup_cli.utils.layer_stream import should_enable_hf_gradient_checkpointing

            compute_dtype = self._kbit_compute_dtype(tcfg, cfg.base)
            with self._packed_lora_kbit_context(compute_dtype):
                self.model = prepare_kbit_model(
                    self.model,
                    use_gradient_checkpointing=should_enable_hf_gradient_checkpointing(
                        tcfg.gradient_checkpointing, stream_layers=tcfg.stream_layers
                    ),
                    compute_dtype=compute_dtype,
                )

        # Freeze training — freeze bottom layers before LoRA
        # #1432: cutoff re-read below to scope the LoRA adapter to it too.
        lora_layers_to_transform = None
        lora_freeze_plan = None
        if tcfg.freeze_layers is not None or tcfg.freeze_ratio is not None:
            from soup_cli.utils.freeze import freeze_layer_cutoff, freeze_model_layers

            frozen = freeze_model_layers(
                self.model,
                freeze_layers=tcfg.freeze_layers,
                freeze_ratio=tcfg.freeze_ratio,
            )
            console.print(
                f"[green]Freeze training:[/] {frozen} parameters frozen"
            )
            plan = freeze_layer_cutoff(
                self.model,
                freeze_layers=tcfg.freeze_layers,
                freeze_ratio=tcfg.freeze_ratio,
            )
            if plan is not None:
                cutoff, total_layers = plan
                lora_freeze_plan = plan
                self._frozen_prefix_cutoff = cutoff
                # #1432: a zero cutoff freezes nothing, but peft still reads
                # any layers_to_transform list as "restrict to these numbered
                # layers only", which silently drops a target outside a
                # numbered layer (embed_tokens) even though nothing was
                # frozen. Leave it unset rather than pass a no-op range.
                if cutoff:
                    lora_layers_to_transform = list(range(cutoff, total_layers))

        # v0.53.4 #83 — LLaMA Pro block expansion. Run BEFORE LoRA so PEFT's
        # target-module matcher sees the new blocks. Centralised in
        # ``block_expansion.apply_block_expansion_if_configured`` to avoid
        # drift between SFT and Pretrain trainers (matches v0.40.6 peft_wiring
        # centralisation policy).
        from soup_cli.utils.block_expansion import (
            apply_block_expansion_if_configured,
        )

        apply_block_expansion_if_configured(self.model, tcfg, console)

        # v0.71.20 #136 — MoE expert quant. Applied BEFORE get_peft_model so
        # PEFT attaches its adapters to the quantized base (QLoRA-on-experts)
        # rather than the swap destroying freshly-injected expert adapters.
        from soup_cli.utils.moe_quant import (
            apply_moe_expert_quant_if_configured,
        )

        apply_moe_expert_quant_if_configured(self.model, tcfg, console)

        # v0.71.23 #266 — Spectrum targeted training. When unfrozen_parameters
        # is set we do FULL fine-tuning of the matched parameters (no LoRA
        # adapter): freeze every parameter, then unfreeze the matched set. The
        # schema cross-validator guarantees no LoRA-feature / freeze flag is
        # combined, so this branch fully replaces the LoRA path.
        if tcfg.unfrozen_parameters:
            from soup_cli.utils.freeze import apply_unfrozen_parameters

            n_trainable = apply_unfrozen_parameters(
                self.model, tcfg.unfrozen_parameters
            )
            # Spectrum unfreezes mid-stack layers but leaves the input
            # embeddings frozen. With gradient checkpointing that breaks the
            # backward pass ("None of the inputs have requires_grad"), so make
            # the embedding output require grad — exactly what get_peft_model
            # does internally for the LoRA path. Harmless without checkpointing.
            if hasattr(self.model, "enable_input_require_grads"):
                self.model.enable_input_require_grads()
            console.print(
                f"[green]Spectrum targeted FT:[/] {n_trainable} parameter "
                f"tensor(s) unfrozen (LoRA off)"
            )
        elif tcfg.lisa_enabled:
            # v0.71.34 #267 — LISA layerwise importance sampling. Full-FT of a
            # rotating set of decoder layers (LoRA off). Centralised in
            # ``peft_wiring.apply_lisa_setup`` so this trainer and the pretrain
            # one (#307) cannot drift — same policy as block_expansion.
            from soup_cli.utils.peft_wiring import apply_lisa_setup

            apply_lisa_setup(self.model, tcfg, console)
        elif tcfg.lora.r == 0:
            # #340 — plain full fine-tuning. Until now the `else` below applied
            # LoRA unconditionally and the only way to train without an adapter
            # was `unfrozen_parameters: ['.*']`, i.e. the Spectrum regex feature
            # used as a workaround. `r: 0` is the spelling classifier.py has
            # read as "no adapter" since v0.71.12 and the one card.py already
            # resolves to a dense model.
            #
            # Deliberately NOT `requires_grad_(True)`: `freeze_layers` /
            # `freeze_ratio` ran above and stay legal here (training everything
            # above layer N is a real technique), so this branch respects
            # whatever they froze instead of silently undoing it. The schema
            # already guarantees quantization='none', so no k-bit prep has
            # frozen the base underneath us.
            trainable = [
                param for param in self.model.parameters() if param.requires_grad
            ]
            if not trainable:
                raise ValueError(
                    "training.lora.r=0 requests full fine-tuning but no "
                    "parameter is trainable — check training.freeze_layers / "
                    "training.freeze_ratio, or set lora.r >= 1 to train an "
                    "adapter instead. Refusing rather than running a no-op."
                )
            # Mirrors the Spectrum branch: with gradient checkpointing a frozen
            # input embedding breaks the backward pass, and get_peft_model does
            # this internally on the LoRA path. Harmless without checkpointing.
            if hasattr(self.model, "enable_input_require_grads"):
                self.model.enable_input_require_grads()
            console.print(
                f"[green]Full fine-tuning:[/] {len(trainable)} parameter "
                f"tensor(s) trainable (lora.r=0, no adapter)"
            )
        else:
            # LoRA — with MoE-aware target modules if moe_lora is enabled
            from soup_cli.utils.peft_wiring import (
                build_lora_config,
                resolve_lora_target_modules,
                resolve_lora_target_parameters,
            )

            target_modules = resolve_lora_target_modules(
                self.model, tcfg.lora.target_modules, console
            )
            target_parameters = resolve_lora_target_parameters(
                self.model, tcfg.lora.target_parameters
            )

            # #798: one helper for every trainer. This block used to live here
            # and in pretrain.py, and nowhere else, so moe_lora was accepted and
            # ignored by the five preference/RL trainers. The helper also stops
            # a dropout LoRA over FUSED experts, which peft refuses.
            from soup_cli.utils.moe import resolve_moe_lora_targets

            target_modules = resolve_moe_lora_targets(
                self.model, tcfg, target_modules, console
            )

            # #1432: an empty range means every layer is frozen, refuse
            # rather than silently build an adapter matching nothing.
            if lora_layers_to_transform is not None and not lora_layers_to_transform:
                raise ValueError(
                    "training.freeze_layers / training.freeze_ratio freezes "
                    "every decoder layer, leaving no layer for the LoRA "
                    "adapter to attach to. Reduce freeze_layers/freeze_ratio."
                )

            # #1432 / #2201: peft applies layers_to_transform only to a LIST
            # target_modules, never to a string (a regex or all-linear).
            # Rather than refuse the combination, resolve the string to the
            # explicit module names it reaches and keep the ones the freeze
            # plan leaves trainable, so the adapter still respects the plan.
            scoped_by_names = False
            if lora_layers_to_transform is not None and isinstance(target_modules, str):
                from soup_cli.utils.peft_wiring import (
                    expand_string_target_modules,
                    restrict_target_modules_to_layers,
                )

                cutoff, total_layers = lora_freeze_plan
                resolved_targets = restrict_target_modules_to_layers(
                    self.model, target_modules, cutoff, total_layers
                )
                if not resolved_targets:
                    reached = len(expand_string_target_modules(self.model, target_modules))
                    raise ValueError(
                        "training.freeze_layers / training.freeze_ratio leaves "
                        f"nothing for training.lora.target_modules "
                        f"{target_modules!r} to attach to: the string reaches "
                        f"{reached} module(s) in this model, and none of them "
                        f"sits in the trainable layers {cutoff}.."
                        f"{total_layers - 1}. Reduce freeze_layers/freeze_ratio, "
                        "or name a target that reaches those layers."
                    )
                console.print(
                    f"[green]Freeze-scoped targets:[/] "
                    f"{len(resolved_targets)} module(s) resolved from "
                    f"target_modules={for_terminal(repr(target_modules))} inside layers "
                    f"{cutoff}..{total_layers - 1}"
                )
                target_modules = resolved_targets
                # Keep lora_layers_to_transform set: the target_parameters and
                # VeRA refusals below key off it, and a string target with a
                # freeze plan must not slip past them (#2201 review, item 2).
                scoped_by_names = True

            # #1432: peft only applies layers_to_transform to a list target
            # that lives inside a numbered decoder layer, or to an exact
            # module name (a top-level lm_head keeps its adapter). embed_tokens,
            # or any other target outside the stack, silently gets no adapter
            # otherwise. Refuse by name rather than drop it.
            if lora_layers_to_transform is not None and isinstance(target_modules, list):
                from soup_cli.utils.peft_wiring import find_layer_unscoped_targets

                unscoped = find_layer_unscoped_targets(self.model, target_modules)
                if unscoped:
                    raise ValueError(
                        "training.freeze_layers / training.freeze_ratio cannot "
                        "currently be combined with training.lora.target_modules "
                        f"naming {unscoped!r}: peft's layers_to_transform only "
                        "restricts targets that live inside a numbered decoder "
                        f"layer, so {unscoped!r} would silently get no LoRA "
                        "adapter. Drop freeze_layers/freeze_ratio, or remove "
                        f"{unscoped!r} from training.lora.target_modules."
                    )

            # #1432: target_parameters matching is a separate, layer-unaware
            # peft path with no layers_to_transform check, same refusal.
            if lora_layers_to_transform is not None and target_parameters:
                raise ValueError(
                    "training.freeze_layers / training.freeze_ratio cannot "
                    "currently be combined with training.lora.target_parameters "
                    "(per-parameter LoRA, e.g. fused MoE experts): peft's "
                    "target_parameters matching does not apply "
                    "layers_to_transform. Drop freeze_layers/freeze_ratio, or "
                    "drop target_parameters and use training.lora.target_modules "
                    "instead."
                )

            # #1432: VeRA is a separate peft tuner (build_peft_config_spec's
            # own branch, not the LoraConfig path layers_to_transform is
            # wired into below), so refuse rather than silently reproduce
            # the same bug for it.
            if lora_layers_to_transform is not None and getattr(tcfg.lora, "use_vera", False):
                raise ValueError(
                    "training.freeze_layers / training.freeze_ratio cannot "
                    "currently be combined with training.lora.use_vera: the "
                    "freeze plan is not wired into the VeRA config path. Drop "
                    "freeze_layers/freeze_ratio, or drop use_vera and use "
                    "ordinary LoRA instead."
                )

            lora_config = build_lora_config(
                tcfg.lora,
                target_modules=target_modules,
                target_parameters=target_parameters,
                task_type=TaskType.CAUSAL_LM,
                layers_to_transform=(
                    None if scoped_by_names else lora_layers_to_transform
                ),
            )
            # v0.39.0 Part D / v0.40.6 #67 — surgical PEFT patches via shared helpers.
            from soup_cli.utils.peft_wiring import (
                apply_fast_lora_patches,
                apply_post_lora_patches,
                apply_pre_lora_patches,
                fast_lora_summary,
            )
            apply_pre_lora_patches(self.model, cfg.base)
            self.model = get_peft_model(self.model, lora_config)
            apply_post_lora_patches(self.model)
            # #792 — after every other LoRA patch, so the kernels see the final modules.
            fast_lora_counts = apply_fast_lora_patches(self.model, tcfg)
            if fast_lora_counts is not None:
                console.print(f"[green]{fast_lora_summary(fast_lora_counts)}[/]")

            # v0.71.12 #84 — Mixture-of-Depths selective-token routing. Applied
            # AFTER get_peft_model so the freshly-added routers are trainable.
            from soup_cli.utils.mod import apply_mod_if_configured

            apply_mod_if_configured(self.model, tcfg, cfg.base, console)

            # v0.71.20 #136 — MoE router-only training (train_router_only).
            # Applied AFTER get_peft_model so the final PEFT-wrapped parameter
            # set is frozen consistently. (Expert quant ran pre-LoRA above.)
            from soup_cli.utils.moe_quant import (
                apply_router_only_freeze_if_configured,
            )

            apply_router_only_freeze_if_configured(self.model, tcfg, console)

        self._apply_quantization_aware(tcfg)
        # training.packed_lora -- on the final LoRA model, last, so the kernels see what trains.
        self._install_packed_lora(cfg, tcfg)

    def _apply_quantization_aware(self, tcfg) -> None:
        """Apply quantization-aware training post-LoRA (shared text/vision).

        - ``quantization_aware=True``   → int8 QAT via torchao (legacy path)
        - ``quantization_aware="fp8"``  → FP8 training via torchao.float8 (v0.28.0)
        - ``fp8_attention=True``        → FP8 attention projections (v0.71.21 #141)
        - ``nvfp4=True``                → NVFP4 quantization (v0.71.21 #141)
        - ``False`` / None              → no-op
        """
        if tcfg.quantization_aware == "quest":
            # Installed by _setup_quest after train_ds exists. Doing anything
            # here would either calibrate against no data or quantize twice.
            return
        if tcfg.quantization_aware and tcfg.quantization_aware != "fp8":
            from soup_cli.utils.qat import prepare_model_for_qat

            self.model = prepare_model_for_qat(self.model)

        # v0.33.0 / #800 — multi-trainer wiring of v0.28.0 / v0.71.21 speed/memory
        # features on SFT. Cut-CE is patched pre-load, so skip it here.
        from soup_cli.utils.v028_features import apply_v028_speed_memory

        apply_v028_speed_memory(
            model=self.model,
            tcfg=tcfg,
            base_model=getattr(getattr(self, "config", None), "base", ""),
            console=console,
            device=getattr(self, "device", "cuda"),
            backend=getattr(getattr(self, "config", None), "backend", "transformers"),
            skip_cut_ce=True,
        )

    def _setup_unsloth(self, cfg, tcfg):
        """Load model via unsloth FastLanguageModel (2-5x faster)."""
        from soup_cli.utils import unsloth
        from soup_cli.utils.unsloth import load_model_and_tokenizer
        # #797: resolve training.gradient_checkpointing for the Unsloth path
        # (streaming layers already checkpoint every layer, so it stays off).
        use_gradient_checkpointing = unsloth.resolve_unsloth_gradient_checkpointing(
            tcfg.gradient_checkpointing, stream_layers=getattr(tcfg, "stream_layers", False)
        )

        console.print(f"[dim]Loading model via [bold]unsloth[/]: {cfg.base}[/]")
        self.model, self.tokenizer = load_model_and_tokenizer(
            model_name=cfg.base,
            max_seq_length=cfg.data.max_length,
            quantization=tcfg.quantization,
            lora_r=tcfg.lora.r,
            lora_alpha=tcfg.lora.alpha,
            lora_dropout=tcfg.lora.dropout,
            target_modules=tcfg.lora.target_modules,
            use_rslora=tcfg.lora.use_rslora,
            use_gradient_checkpointing=use_gradient_checkpointing,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def _setup_vision_transformers(self, cfg, tcfg):
        """Load vision-language model via transformers (LLaMA-Vision, Qwen2-VL, etc.)."""
        from peft import get_peft_model
        from transformers import AutoModelForImageTextToText, AutoProcessor

        console.print(f"[dim]Loading vision processor: {cfg.base}[/]")
        self.processor = AutoProcessor.from_pretrained(
            cfg.base, trust_remote_code=self._trust_remote_code,
            **base_revision_kwargs(cfg.base),
        )
        # Idefics3/SmolVLM (and other) processors keep the text tokenizer nested
        # and don't forward pad_token/eos_token — mirror them onto the processor
        # so TRL's SFTTrainer processing_class access doesn't crash (#302).
        _ensure_vision_processor_pad_token(self.processor)
        self.tokenizer = self.processor  # SFTTrainer uses processing_class

        # Quantization (v0.71.19 #81) — unified Quant Menu loader. Replaces the
        # inline BitsAndBytesConfig block so vision training gets the full menu
        # (gptq / awq / hqq:Nbit / aqlm / eetq / mxfp4 / fp8 + bnb 4bit/8bit).
        from soup_cli.utils.quant_menu import build_quantization_config_for_loader

        quant_config_obj = build_quantization_config_for_loader(
            tcfg=tcfg,
            base=cfg.base,
            console=console,
        )

        console.print(f"[dim]Loading vision model: {cfg.base}[/]")
        dev_map = resolve_device_map(self.device)
        model_kwargs = {
            "trust_remote_code": self._trust_remote_code,
            "device_map": dev_map,
            # #339 — always frozen-base here: get_peft_model below runs
            # unconditionally on this path (vision has no full-FT branch),
            # and the schema gates unfrozen_parameters / lisa_enabled /
            # lora.r==0 to modality='text', so _resolve_load_dtype can never
            # return torch.float32 here — but it CAN still return the #471
            # pre-Ampere torch.float16 override rather than "auto" (a T4
            # running vision LoRA has the identical storage/compute
            # mismatch risk as the text path). Routed through the shared
            # method anyway rather than hardcoding a string, so this stays
            # correct by construction if a vision full-FT branch is ever added.
            "dtype": self._resolve_load_dtype(tcfg),
        }
        if quant_config_obj is not None:
            model_kwargs["quantization_config"] = quant_config_obj

        self.model = AutoModelForImageTextToText.from_pretrained(
            cfg.base, **model_kwargs,
            **base_revision_kwargs(cfg.base),
        )
        from soup_cli.utils.data_pipeline import apply_vocab_expansion

        apply_vocab_expansion(
            self.processor.tokenizer,
            self.model,
            cfg.data,
        )
        if tcfg.quantization in ("4bit", "8bit"):
            from soup_cli.utils.kbit_prepare import prepare_kbit_model
            from soup_cli.utils.layer_stream import should_enable_hf_gradient_checkpointing

            self.model = prepare_kbit_model(
                self.model,
                use_gradient_checkpointing=should_enable_hf_gradient_checkpointing(
                    tcfg.gradient_checkpointing, stream_layers=tcfg.stream_layers
                ),
                compute_dtype=self._kbit_compute_dtype(tcfg, cfg.base),
            )

        # LoRA — target language model layers only
        from soup_cli.utils.peft_wiring import (
            build_lora_config,
            resolve_lora_target_modules,
        )

        target_modules = resolve_lora_target_modules(self.model, tcfg.lora.target_modules, console)

        lora_config = build_lora_config(
            tcfg.lora,
            target_modules=target_modules,
            task_type=None,
        )
        self.model = get_peft_model(self.model, lora_config)

        self._apply_quantization_aware(tcfg)

    def _prepare_vision_dataset(self, dataset: dict):
        """Keep messages + PIL images raw for processor-aware collation."""
        import io
        import os

        from datasets import Dataset
        from PIL import Image as PILImage

        def _to_rgb_image(image_raw):
            if image_raw is None or image_raw == "":
                return None
            if isinstance(image_raw, PILImage.Image):
                try:
                    return image_raw.convert("RGB")
                except (OSError, ValueError):
                    return None
            if isinstance(image_raw, dict):
                img_bytes = image_raw.get("bytes")
                if img_bytes:
                    try:
                        return PILImage.open(io.BytesIO(img_bytes)).convert("RGB")
                    except (OSError, ValueError):
                        return None
                img_path = image_raw.get("path")
                if img_path:
                    try:
                        if isinstance(img_path, (str, bytes, os.PathLike)):
                            require_regular_file(os.fsdecode(img_path))
                        return PILImage.open(img_path).convert("RGB")
                    except (FileNotFoundError, OSError, ValueError):
                        return None
                return None
            if isinstance(image_raw, (str, bytes, os.PathLike)):
                try:
                    require_regular_file(os.fsdecode(image_raw))
                    return PILImage.open(image_raw).convert("RGB")
                except (FileNotFoundError, OSError, ValueError):
                    return None
            return None

        from soup_cli.utils.paths import require_regular_file

        def load_and_format_vision(example):
            image_raw = example.get("image")
            image = _to_rgb_image(image_raw)
            if image is None and image_raw:
                if isinstance(image_raw, (str, bytes, os.PathLike)):
                    err_label = str(image_raw)
                elif isinstance(image_raw, dict) and image_raw.get("path"):
                    err_label = str(image_raw["path"])
                else:
                    err_label = type(image_raw).__name__
                console.print(
                    "[yellow]Warning: cannot open image: "
                    f"{for_terminal(err_label)}[/]"
                )

            result = {"images": []}
            if image is not None:
                result["images"] = [image]
            return result

        # Preserve ``messages``. Idefics3 and other modern processors need the
        # structured image part before they render the chat template; rendering
        # Soup's legacy string content here loses the image marker (#302).
        remove_cols = ["image"]
        train_ds = Dataset.from_list(dataset["train"]).map(
            load_and_format_vision,
            remove_columns=[c for c in remove_cols if c in dataset["train"][0]],
        )
        eval_ds = None
        if "val" in dataset and dataset["val"]:
            eval_ds = Dataset.from_list(dataset["val"]).map(
                load_and_format_vision,
                remove_columns=[c for c in remove_cols if c in dataset["val"][0]],
            )
        return train_ds, eval_ds

    def _setup_audio_transformers(self, cfg, tcfg):
        """Load audio-language model via transformers (Qwen2-Audio, Whisper, etc.)."""
        from peft import get_peft_model
        from rich.panel import Panel as RichPanel
        from transformers import AutoModel, AutoProcessor

        console.print(
            RichPanel(
                f"[bold yellow]WARNING:[/] Loading audio model: "
                f"[bold]{cfg.base}[/]\n"
                "If this model contains custom code (trust_remote_code), "
                "it will execute on this machine.\n"
                "Only use models you trust.",
                title="Audio Model",
                border_style="yellow",
            )
        )
        console.print(f"[dim]Loading audio processor: {cfg.base}[/]")
        self.processor = AutoProcessor.from_pretrained(
            cfg.base, trust_remote_code=self._trust_remote_code,
            **base_revision_kwargs(cfg.base),
        )
        self.tokenizer = self.processor  # SFTTrainer uses processing_class

        # Quantization (v0.71.19 #81) — unified Quant Menu loader. Replaces the
        # inline BitsAndBytesConfig block so audio training gets the full menu
        # (gptq / awq / hqq:Nbit / aqlm / eetq / mxfp4 / fp8 + bnb 4bit/8bit).
        from soup_cli.utils.quant_menu import build_quantization_config_for_loader

        quant_config_obj = build_quantization_config_for_loader(
            tcfg=tcfg,
            base=cfg.base,
            console=console,
        )

        console.print(f"[dim]Loading audio model: {cfg.base}[/]")
        dev_map = resolve_device_map(self.device)
        model_kwargs = {
            "trust_remote_code": self._trust_remote_code,
            "device_map": dev_map,
            # #339 — always frozen-base, same reasoning as the vision path
            # above (get_peft_model runs unconditionally below, and the
            # schema gates unfrozen_parameters / lisa_enabled / lora.r==0 to
            # modality='text'); still routed through the shared method since
            # #471's pre-Ampere torch.float16 override can still apply here.
            "dtype": self._resolve_load_dtype(tcfg),
        }
        if quant_config_obj is not None:
            model_kwargs["quantization_config"] = quant_config_obj

        # Use AutoModel for audio models — AutoModelForCausalLM doesn't handle
        # audio-language architectures (Qwen2-Audio, Whisper, etc.)
        self.model = AutoModel.from_pretrained(
            cfg.base, **model_kwargs,
            **base_revision_kwargs(cfg.base),
        )
        from soup_cli.utils.data_pipeline import apply_vocab_expansion

        apply_vocab_expansion(
            self.processor.tokenizer,
            self.model,
            cfg.data,
        )
        if tcfg.quantization in ("4bit", "8bit"):
            from soup_cli.utils.kbit_prepare import prepare_kbit_model
            from soup_cli.utils.layer_stream import should_enable_hf_gradient_checkpointing

            self.model = prepare_kbit_model(
                self.model,
                use_gradient_checkpointing=should_enable_hf_gradient_checkpointing(
                    tcfg.gradient_checkpointing, stream_layers=tcfg.stream_layers
                ),
                compute_dtype=self._kbit_compute_dtype(tcfg, cfg.base),
            )

        # LoRA — target language model layers only
        from soup_cli.utils.peft_wiring import (
            build_lora_config,
            resolve_lora_target_modules,
        )

        target_modules = resolve_lora_target_modules(self.model, tcfg.lora.target_modules, console)

        lora_config = build_lora_config(
            tcfg.lora,
            target_modules=target_modules,
            task_type=None,
        )
        self.model = get_peft_model(self.model, lora_config)

        self._apply_quantization_aware(tcfg)

    def _prepare_audio_dataset(self, dataset: dict):
        """Prepare dataset for audio fine-tuning with audio loading."""
        from datasets import Dataset

        from soup_cli.utils.paths import require_regular_file

        try:
            import librosa  # noqa: F401
        except ImportError:
            raise ImportError(
                "librosa is required for audio training. "
                "Install with: pip install \"soup-cli[audio]\""
            )

        def load_and_format_audio(example):
            import librosa

            audio_path = example.get("audio", "")
            audio_array = None
            sampling_rate = 16000
            if audio_path:
                try:
                    # Same rule as the vision path: only a regular file is read.
                    if isinstance(audio_path, (str, bytes, os.PathLike)):
                        require_regular_file(os.fsdecode(audio_path))
                    audio_array, sampling_rate = librosa.load(
                        audio_path, sr=16000, mono=True,
                    )
                except (FileNotFoundError, OSError):
                    console.print(
                        "[yellow]Warning: cannot open audio: "
                        f"{for_terminal(audio_path)}[/]"
                    )

            messages = example["messages"]
            if hasattr(self.processor, "apply_chat_template"):
                text = self.processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=False
                )
            else:
                parts = []
                for msg in messages:
                    parts.append(f"{msg['role']}: {msg['content']}")
                text = "\n".join(parts)

            result = {"text": text}
            if audio_array is not None:
                result["audio"] = audio_array
                result["sampling_rate"] = sampling_rate
            return result

        if not dataset["train"]:
            raise ValueError(
                "Audio training dataset is empty after validation. "
                "Check audio file paths and audio_dir."
            )

        remove_cols = ["messages", "audio"]
        train_ds = Dataset.from_list(dataset["train"]).map(
            load_and_format_audio,
            remove_columns=[
                c for c in remove_cols if c in dataset["train"][0]
            ],
        )
        eval_ds = None
        if "val" in dataset and dataset["val"]:
            eval_ds = Dataset.from_list(dataset["val"]).map(
                load_and_format_audio,
                remove_columns=[
                    c for c in remove_cols if c in dataset["val"][0]
                ],
            )
        return train_ds, eval_ds

    def _check_verified_resume(self, resume_from_checkpoint: Optional[str]) -> None:
        """Refuse a verified resume whose data does not match (#3705).

        Runs before ``trainer.train(resume_from_checkpoint=...)``, which is
        where HF loads the checkpoint's optimizer and scheduler state: a
        refusal here means no training state is ever applied and no update
        ever runs on the wrong data. A matching identity prints one green
        line and the run proceeds.
        """
        tcfg = self.config.training
        if not getattr(tcfg, "verified_resume", False):
            return
        if resume_from_checkpoint is None:
            return
        from soup_cli.utils.resume_identity import (
            READ_OK,
            describe_mismatch,
            describe_unavailable,
            describe_unsupported_run,
            differing_components,
            read_effective_data_identity,
        )

        if getattr(self, "_resume_data_identity", None) is None:
            reason = getattr(self, "_resume_data_identity_reason", None) or (
                "the run was not set up with an identity"
            )
            raise ValueError(describe_unsupported_run(reason))
        read = read_effective_data_identity(resume_from_checkpoint)
        if read.status != READ_OK:
            raise ValueError(
                describe_unavailable(
                    read.status, read.detail, checkpoint=resume_from_checkpoint
                )
            )
        assert read.manifest is not None  # READ_OK always carries one
        changed = differing_components(read.manifest, self._resume_data_identity)
        if changed:
            raise ValueError(
                describe_mismatch(
                    read.manifest,
                    self._resume_data_identity,
                    checkpoint=resume_from_checkpoint,
                )
            )
        console.print(
            "[green]Verified resume:[/] prepared training data matches the checkpoint."
        )

    def train(
        self,
        display: Optional[object] = None,
        tracker: Optional[object] = None,
        run_id: str = "",
        resume_from_checkpoint: Optional[str] = None,
    ) -> dict:
        """Run training and return results summary."""
        start = time.time()
        layer_select = getattr(self, "_layer_select_callback", None)
        if resume_from_checkpoint is not None:
            from soup_cli.utils.layer_select import validate_resume_selection

            validate_resume_selection(resume_from_checkpoint, enabled=layer_select is not None)
        if layer_select is not None:
            layer_select.resume_checkpoint = resume_from_checkpoint
        self._check_verified_resume(resume_from_checkpoint)

        # Add callback for live display and experiment tracking
        if display:
            from soup_cli.monitoring.callback import build_soup_trainer_callback
            self.trainer.add_callback(
                build_soup_trainer_callback(
                    display,
                    config=self.config,
                    tracker=tracker,
                    run_id=run_id,
                    batch_size=self._batch_size,
                    output_dir=self._output_dir,
                )
            )

        # ReLoRA callback (v0.39.0 Part B / v0.40.6 #67) via shared helper.
        from soup_cli.utils.peft_wiring import (
            attach_curriculum_callback,
            attach_lisa_callback,
            attach_lorafa_optimizer,
            attach_loraplus_optimizer,
            attach_plugin_callback,
            attach_relora_callback,
            prepare_lisa_checkpoint,
        )
        # LoRA+ optimizer (#724) — build and attach now that the trainer exists.
        attach_loraplus_optimizer(self.trainer, self.config.training)
        # LoRA-FA optimizer (#725) — build and attach now that the trainer exists.
        attach_lorafa_optimizer(self.trainer, self.config.training)
        attach_relora_callback(self.trainer, self.config.training)
        # LISA layerwise importance sampling (v0.71.34 #267).
        attach_lisa_callback(self.trainer, self.config.training)
        prepare_lisa_checkpoint(self.trainer, self.config.training, resume_from_checkpoint)
        # v0.53.5 #114/#115 — dynamic curriculum live callback.
        attach_curriculum_callback(
            self.trainer, self.config.training, self._output_dir, console
        )
        # v0.53.6 #101 — Soup plugin TrainerCallback.
        attach_plugin_callback(self.trainer, console)

        # v0.53.2 #135 — EBFT compute_loss hook (no-op if ebft_variant unset).
        # Always a no-op today: ebft_variant is refused at config load (#1230).
        from soup_cli.utils.ebft_gdpo import attach_ebft_compute_loss
        attach_ebft_compute_loss(self.trainer, self.config.training)

        # Activation offloading (v0.28.0) — wrap train() so saved-tensor hooks
        # are active only during training (and removed afterwards).
        from soup_cli.utils.activation_offload import offload_context
        from soup_cli.utils.paths import is_under_cwd

        tcfg = self.config.training
        if self._quest_metadata is not None:
            from soup_cli.utils.quest import validate_resume_metadata, write_metadata

            if resume_from_checkpoint is not None:
                # #1199 fix 2 — `validate_resume_metadata` re-resolved
                # `legacy_base_model` (= `self.config.base`) to compare against
                # `current["base_model"]`, re-reading and re-hashing the base a third
                # time. `_quest_base_identity_before` IS that identity: resolved from
                # `cfg.base` before the load, and both setup paths already refuse when
                # it disagrees with a fresh resolve after the load, so at resume time it
                # is the hash the extra pass would recompute.
                #
                # NOT `self._quest_metadata["base_model"]`. Those two are equal only on
                # the calibration path. On the continuation path the metadata is the
                # artifact's sidecar, whose `base_model` is the ORIGINAL base recorded
                # at calibration, while `self.config.base` is the artifact directory —
                # so passing it would make the check compare `current["base_model"]`
                # with itself, which can never refuse, turning the keyword from
                # "compared" into "trusted" and silently accepting a resume that is
                # refused today.
                #
                # Read with `getattr`, the same way the two setup paths read it, so a
                # wrapper that never resolved one falls back to resolving instead of
                # raising. `None` means "resolve as before".
                validate_resume_metadata(
                    resume_from_checkpoint,
                    self._quest_metadata,
                    legacy_base_model=self.config.base,
                    legacy_base_identity=getattr(self, "_quest_base_identity_before", None),
                )
            # Write only after a resumed checkpoint has proved compatible. A
            # rejected resume must not overwrite the root artifact's previous
            # route declaration during setup.
            write_metadata(self._output_dir, self._quest_metadata)

        from soup_cli.utils.l2l_recipe import (
            checkpoint_recipe_context,
            validate_resume_source,
            write_run_recipe,
        )

        l2l_recipe = getattr(self, "_l2l_recipe", None)
        if resume_from_checkpoint is not None:
            # Same order as the QuEST metadata: a rejected resume must not overwrite the
            # recipe the checkpoint was trained with. The source checkpoint's recipe counts,
            # which may sit in another run directory, and with training.l2l off as well.
            l2l_recipe = validate_resume_source(resume_from_checkpoint, l2l_recipe)
        if l2l_recipe is not None:
            write_run_recipe(self._output_dir, l2l_recipe)
        offload_save_dir: Optional[str] = None
        if tcfg.activation_offloading == "disk":
            candidate = str(Path(self._output_dir) / "_activation_offload")
            # Defense-in-depth: refuse to create the scratch directory outside
            # the project tree even if cfg.output escaped containment upstream.
            if not is_under_cwd(self._output_dir):
                raise ValueError(
                    "activation_offloading='disk' requires the training output "
                    "dir to be under the current working directory; got: "
                    f"{self._output_dir!r}"
                )
            offload_save_dir = candidate
        # v0.72.3 — the shared context releases the streaming weight source even
        # if training raises (see StreamingSetupMixin._training_context).
        self._attach_streamed_save_guard()
        with self._training_context(
            offload_context(tcfg.activation_offloading, save_dir=offload_save_dir)
        ) as train_ctx:
            # #1693: also when training raises.
            train_ctx.callback(self._remove_stream_loss_chunk_hook)
            # training.packed_lora: the hook comes off and the pinned memory goes back.
            train_ctx.callback(self._close_packed_lora)
            use_frozen_prefix_cache = getattr(tcfg, "frozen_prefix_cache", False)
            if use_frozen_prefix_cache:
                from soup_cli.utils.frozen_prefix_forward import frozen_prefix_session

                # The cache is keyed per batch: with a larger batch the data order
                # must be fixed, or no batch ever repeats and the cache only writes.
                # Config load covers a sorted curriculum; pre-tokenised data and
                # other paths can still hand the Trainer a random sampler.
                if (
                    self.trainer.args.per_device_train_batch_size > 1
                    and getattr(self.trainer.args, "train_sampling_strategy", None)
                    != "sequential"
                ):
                    raise ValueError(
                        "training.frozen_prefix_cache with a batch size above 1 needs a "
                        "fixed data order, but this run reads its rows in random order "
                        "(a pre-tokenized dataset does this even with a curriculum), so "
                        "no batch would repeat. Set training.batch_size: 1."
                    )
                try:
                    train_rows = len(self.trainer.train_dataset)
                except TypeError:
                    train_rows = None
                prefix_runner = train_ctx.enter_context(
                    frozen_prefix_session(
                        self.trainer.model,
                        cutoff=self._frozen_prefix_cutoff or 0,
                        output_dir=self._output_dir,
                        rows=train_rows,
                        max_length=self.config.data.max_length,
                        console=console,
                        model_revision=str(self.config.base),
                        n_gpu=self.trainer.args.n_gpu,
                        quantized=bool(
                            getattr(self.trainer.model, "is_loaded_in_8bit", False)
                            or getattr(self.trainer.model, "is_loaded_in_4bit", False)
                        ),
                    )
                )
                console.print(
                    "[green]Frozen-prefix cache enabled:[/] "
                    f"{self._frozen_prefix_cutoff} frozen layers"
                )
            # LongLoRA S² shifted-sparse attention (v0.49.0 schema). The override
            # monkeypatches attention.forward for the duration of training and
            # was previously never installed (use_longlora validated but shipped
            # plain attention). Enter defensively: an install failure on the
            # current transformers degrades to plain attention with a warning
            # instead of crashing the run. Arch compat is already schema-gated.
            # Unreachable: use_longlora: true is refused at config load until
            # real S² attention exists (#1240).
            if getattr(tcfg, "use_longlora", False) and self.config.backend == "transformers":
                from soup_cli.utils.longlora import apply_longlora_forward_override

                try:
                    train_ctx.enter_context(
                        apply_longlora_forward_override(self.model)
                    )
                    console.print("[green]LongLoRA S² attention override active[/]")
                except Exception as exc:  # noqa: BLE001 — fall back to plain attn
                    console.print(
                        "[yellow]LongLoRA override could not be installed "
                        f"({exc}); training with plain attention.[/]"
                    )
            align_trainable_dtype_for_fp16(
                self.trainer.model,
                fp16=getattr(self.trainer.args, "fp16", False),
                bf16=getattr(self.trainer.args, "bf16", False),
            )
            if resume_from_checkpoint is not None:
                keep_trainable_dtype_on_resume(self.trainer)
            with (
                checkpoint_recipe_context(self.trainer, self._output_dir, l2l_recipe),
                manual_save_context(self.trainer),
            ):
                self.trainer.train(resume_from_checkpoint=resume_from_checkpoint)
            if use_frozen_prefix_cache:
                lookups = prefix_runner.hits + prefix_runner.misses
                console.print(
                    "[green]Frozen-prefix cache:[/] "
                    f"hits={prefix_runner.hits}, misses={prefix_runner.misses}, "
                    f"hit_rate={100 * prefix_runner.hits / lookups if lookups else 0:.1f}%"
                )
                if prefix_runner.cache.stop_reason is not None:
                    console.print(
                        "[yellow]The cache stopped writing during this run: "
                        f"{for_terminal(prefix_runner.cache.stop_reason)}.[/]"
                    )
        duration = time.time() - start
        self._report_rewind()

        _assert_finite_training_state(
            self.trainer.state.log_history, model=self.trainer.model
        )

        if self.config.training.relora_steps is None:
            self.trainer.save_model(self._output_dir)
        else:
            from soup_cli.utils.peft_wiring import save_model_with_relora

            save_model_with_relora(
                self.trainer, self._output_dir, self.config.training.relora_steps
            )
        # #3705 — the final save does not dispatch on_save, so write the
        # identity beside the final adapter/model here, like #351's repair.
        # Gated on should_save for the same reason that repair is: that is
        # the condition save_model gates the write on.
        if getattr(self, "_resume_data_identity", None) is not None and getattr(
            self.trainer.args, "should_save", True
        ):
            from soup_cli.utils.resume_identity import write_effective_data_identity

            try:
                write_effective_data_identity(
                    self._output_dir, self._resume_data_identity
                )
            except OSError as exc:
                console.print(
                    "[yellow]Effective-data identity not written beside the "
                    f"final save: {exc}. A verified resume from it will "
                    "refuse as unverified.[/]"
                )
        if self._quest_metadata is not None:
            from soup_cli.utils.quest import write_metadata

            write_metadata(self._output_dir, self._quest_metadata)
        if self.config.training.relora_steps is None:
            self._assert_streamed_adapter_saved(self._output_dir)
        # #335 — under torch.compile the Trainer saves THROUGH the wrapper, so
        # every key gains `_orig_mod.` and PeftModel.from_pretrained then matches
        # none of them: it warns and leaves lora_B at zero init, i.e. the run
        # exits 0 having written an adapter that does nothing. Measured 0/96
        # non-zero against 96/96 for the paired non-compile run.
        # #351: this call covers the FINAL save only. The periodic
        # `checkpoint-*` directories are written by the same `save_model` and are
        # normalised by the callback `setup()` attaches, which runs on HF's
        # `on_save` event. `on_save` is not dispatched for the save below, so
        # both are needed.
        #
        # Gated on `args.should_save` for the reason the callback is: that is the
        # condition `save_model` gates the write on, so it names the rank that
        # actually has a file here to repair. Eight ranks opening and rewriting
        # one adapter is safe only by accident, and `os.replace` on a shared
        # filesystem is not the guarantee it is on local disk.
        if getattr(self.config.training, "use_fsdp2_compile", False) and getattr(
            self.trainer.args, "should_save", True
        ):
            from soup_cli.utils.peft_wiring import strip_compile_prefix

            renamed = strip_compile_prefix(self._output_dir)
            if renamed:
                console.print(
                    f"[dim]Normalised {renamed} adapter keys saved through "
                    "torch.compile's wrapper[/]"
                )
        self.tokenizer.save_pretrained(self._output_dir)

        # Extract metrics
        logs = self.trainer.state.log_history
        loss_summary = summarize_training_loss(logs)

        hours = int(duration // 3600)
        minutes = int((duration % 3600) // 60)
        duration_str = f"{hours}h {minutes}m" if hours > 0 else f"{minutes}m"

        return {
            **loss_summary,
            "duration": duration_str,
            "duration_secs": duration,
            "output_dir": self._output_dir,
            "total_steps": self.trainer.state.global_step,
            **(
                {"quest_mixed_precision": self._quest_metadata}
                if self._quest_metadata is not None
                else {}
            ),
        }


def _enable_hf_transfer_progress():
    """Enable Rich progress bars for HuggingFace Hub file downloads."""
    try:
        from rich.progress import (
            BarColumn,
            DownloadColumn,
            Progress,
            TextColumn,
            TimeRemainingColumn,
            TransferSpeedColumn,
        )

        class RichDownloadProgress:
            """Wraps tqdm calls with Rich progress bars for HF downloads."""

            def __init__(self, *args, **kwargs):
                desc = kwargs.get("desc", "") or (args[0] if args else "Downloading")
                total = kwargs.get("total", None)
                self._progress = Progress(
                    TextColumn("[bold blue]{task.description}"),
                    BarColumn(),
                    DownloadColumn(),
                    TransferSpeedColumn(),
                    TimeRemainingColumn(),
                    console=console,
                )
                self._progress.start()
                self._task = self._progress.add_task(str(desc), total=total)
                self._n = 0

            def update(self, n=1):
                self._n += n
                self._progress.update(self._task, advance=n)

            def close(self):
                self._progress.stop()

            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.close()

            def __iter__(self):
                return self

            def __next__(self):
                raise StopIteration

        # Patch huggingface_hub's tqdm usage
        import huggingface_hub.utils._http as hf_http

        if hasattr(hf_http, "tqdm"):
            hf_http.tqdm = RichDownloadProgress
    except (ImportError, AttributeError):
        pass  # Silently skip if huggingface_hub internals changed
