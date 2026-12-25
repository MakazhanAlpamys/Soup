"""v0.71.32 — ASR (Whisper) fine-tuning trainer.

``AsrTrainerWrapper`` trains ``WhisperForConditionalGeneration`` with a HF
``Seq2SeqTrainer`` — the sequence-to-sequence analogue of the classifier
wrapper (non-TRL: load model + processor, map the dataset, build a HF trainer).
It is the first Soup task whose input modality is raw audio.

Data (``data.format='asr'``): each row is ``{"audio": <path>, "text":
<transcript>}``. Audio is decoded to 16 kHz mono via the shared
``utils.tts_codec.load_audio_mono`` (soundfile pre-probe + O_NOFOLLOW read +
symlink / size guards), turned into log-mel ``input_features`` by the Whisper
feature extractor; the transcript is tokenized into decoder ``labels``.

Security / robustness:
- Arch guard (:func:`_require_whisper_base`) rejects a non-Whisper base BEFORE
  any weight download, naming the actual ``model_type``.
- ``data.audio_dir`` containment is enforced by the data loader; the decode
  path here adds the ``load_audio_mono`` symlink / size / TOCTOU guards.
- ``trust_remote_code`` threaded through the v0.36.0 resolver.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

from rich.console import Console

from soup_cli.config.schema import SoupConfig, TrainingConfig
from soup_cli.monitoring.manual_save import manual_save_context
from soup_cli.trainer.loss_summary import summarize_training_loss
from soup_cli.trainer.save_args import save_kwargs
from soup_cli.utils.eval_schedule import training_eval_kwargs
from soup_cli.utils.gpu import bf16_fp16_flags, resolve_base_load_dtype
from soup_cli.utils.mixed_precision import align_trainable_dtype_for_fp16
from soup_cli.utils.run_provenance import base_revision_kwargs
from soup_cli.utils.seeding import apply_training_seed, training_seed_kwargs
from soup_cli.utils.training_output import training_output_dir

console = Console()

# Whisper always expects 16 kHz mono audio.
_ASR_SAMPLE_RATE: int = 16000

# Sidecar file recording the decode-time language/task so inference can restore
# them (WhisperProcessor.save_pretrained does NOT persist set_prefix_tokens —
# the v0.71.32 code-review CRITICAL).
_ASR_SIDECAR: str = "asr_generation.json"


def write_asr_sidecar(output_dir: str, language: str | None, task: str) -> None:
    """Persist the ASR decode prefix (language/task) next to the model."""
    import json

    payload = {"language": language, "task": task}
    with open(os.path.join(output_dir, _ASR_SIDECAR), "w", encoding="utf-8") as fh:
        json.dump(payload, fh)


def read_asr_sidecar(model_dir: str) -> dict:
    """Read the ASR decode prefix sidecar; ``{}`` when absent/unreadable.

    Values are shape-validated (a shared / downloaded model directory could
    carry a hostile sidecar): ``language`` must be a str <= 32 chars with no
    NUL; ``task`` must be one of transcribe/translate. Anything else is
    dropped so it never reaches ``whisper.generate``.
    """
    import json

    path = os.path.join(model_dir, _ASR_SIDECAR)
    if not os.path.isfile(path):
        return {}
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    out: dict = {}
    language = data.get("language")
    if isinstance(language, str) and language and "\x00" not in language and len(language) <= 32:
        out["language"] = language
    task = data.get("task")
    if task in ("transcribe", "translate"):
        out["task"] = task
    return out


def _validate_asr_row(row: dict) -> tuple[str, str]:
    """Extract ``(audio_path, transcript)`` from an ASR row.

    Raises:
        ValueError: missing ``audio`` / ``text`` or a non-string transcript.
        TypeError: a non-string ``audio`` value.
    """
    audio = row.get("audio")
    if audio is None or (isinstance(audio, str) and not audio.strip()):
        raise ValueError("ASR row must have a non-empty 'audio' path")
    if not isinstance(audio, str):
        raise TypeError(
            f"ASR row 'audio' must be a string path, got {type(audio).__name__}"
        )
    if "text" not in row:
        raise ValueError("ASR row must have a 'text' transcript")
    text = row["text"]
    if not isinstance(text, str):
        raise ValueError(
            f"ASR row 'text' must be a string, got {type(text).__name__}"
        )
    return audio, text


def _prefix_customized(asr_language: str | None, asr_task: str) -> bool:
    """True when the Whisper decoder prefix departs from the default.

    A bare ``asr_task='translate'`` (``asr_language=None``) must still customize
    the prefix — otherwise the translate objective silently trains/decodes as
    plain transcribe.
    """
    return bool(asr_language) or asr_task != "transcribe"


def _load_autoconfig(base: str, trust_remote_code: bool) -> Any:
    """Load ``AutoConfig`` for ``base`` (isolated for test monkeypatching)."""
    from transformers import AutoConfig

    return AutoConfig.from_pretrained(
        base, trust_remote_code=trust_remote_code,
        **base_revision_kwargs(base),
    )


def _require_whisper_base(base: str, trust_remote_code: bool) -> Any:
    """Return the model config iff ``base`` is a Whisper model, else raise.

    ``base`` is a free-form string so this cannot be a schema Literal — the
    guard runs at setup time, before the (potentially large) weights download,
    and names the actual ``model_type`` in the error.
    """
    cfg = _load_autoconfig(base, trust_remote_code)
    model_type = getattr(cfg, "model_type", None)
    if model_type != "whisper":
        raise ValueError(
            f"task='asr' requires a Whisper base model, but {base!r} has "
            f"model_type={model_type!r}. Use e.g. openai/whisper-tiny / "
            "whisper-base / whisper-large-v3."
        )
    return cfg


class AsrTrainerWrapper:
    """High-level Whisper ASR fine-tuning wrapper (v0.71.32)."""

    def __init__(
        self,
        config: SoupConfig,
        device: str = "cuda",
        report_to: str = "none",
        deepspeed_config: str | None = None,
        fsdp_config: dict | None = None,
        trust_remote_code: bool = False,
    ) -> None:
        self.config = config
        self.device = device
        self.report_to = report_to
        self.deepspeed_config = deepspeed_config
        self.fsdp_config = fsdp_config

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

        self.model: Any = None
        self.processor: Any = None
        self.trainer: Any = None
        self._output_dir: str | None = None
        self._lora_active: bool = False
        self._prefix_customized: bool = False

    def setup(self, dataset: dict) -> None:
        """Load Whisper + processor, encode the dataset, build Seq2SeqTrainer."""
        from datasets import Dataset
        from transformers import (
            Seq2SeqTrainer,
            Seq2SeqTrainingArguments,
            WhisperForConditionalGeneration,
            WhisperProcessor,
        )

        cfg = self.config
        tcfg = cfg.training

        # #353: seed before the model and any adapter are built.
        apply_training_seed(tcfg)

        # Arch guard BEFORE any weight download.
        _require_whisper_base(cfg.base, self._trust_remote_code)

        console.print(f"[dim]Loading Whisper processor: {cfg.base}[/]")
        self.processor = WhisperProcessor.from_pretrained(
            cfg.base, trust_remote_code=self._trust_remote_code,
            **base_revision_kwargs(cfg.base),
        )
        # For fine-tuning, the decoder prefix (language / task) is baked into
        # the tokenized labels; forced_decoder_ids must be cleared so training
        # does not double-force them (HF Whisper fine-tuning guide). Fire when
        # EITHER knob departs from the default — a bare asr_task='translate'
        # (asr_language=None) must still set the translate prefix, not silently
        # train as transcribe.
        prefix_customized = _prefix_customized(tcfg.asr_language, tcfg.asr_task)
        self._prefix_customized = prefix_customized
        if prefix_customized:
            self.processor.tokenizer.set_prefix_tokens(
                language=tcfg.asr_language, task=tcfg.asr_task
            )

        console.print(f"[dim]Loading Whisper model: {cfg.base}[/]")
        # #2941: a full fine-tune (the default; ``asr_lora`` is opt-in) steps every
        # weight, so it loads fp32 master weights. With no ``dtype`` transformers 5
        # loads the checkpoint's own: fp16 for whisper-large-v3 and -large-v3-turbo.
        self.model = WhisperForConditionalGeneration.from_pretrained(
            cfg.base, trust_remote_code=self._trust_remote_code,
            dtype=resolve_base_load_dtype(
                self.device, full_finetune=not self._should_use_lora(tcfg)
            ),
            **base_revision_kwargs(cfg.base),
        )
        self.model.config.forced_decoder_ids = None
        self.model.config.suppress_tokens = []
        # Store the decode-time forced ids for inference reuse.
        self._forced_decoder_ids = (
            self.processor.get_decoder_prompt_ids(
                language=tcfg.asr_language, task=tcfg.asr_task
            )
            if prefix_customized
            else None
        )

        # Optional LoRA on the attention q/v projections — opt-in via
        # ``training.asr_lora`` (default full-FT; tiny Whisper fits the dev box).
        if self._should_use_lora(tcfg):
            from peft import get_peft_model

            from soup_cli.utils.peft_wiring import build_lora_config

            target_modules = tcfg.lora.target_modules
            if target_modules == "auto":
                target_modules = ["q_proj", "v_proj"]
            lora_config = build_lora_config(
                tcfg.lora,
                target_modules=target_modules,
                task_type=None,
            )
            self.model = get_peft_model(self.model, lora_config)
            self._lora_active = True
            console.print(
                f"[green]ASR LoRA enabled[/] (r={tcfg.lora.r}, "
                f"targets={target_modules})"
            )
        else:
            self._lora_active = False

        feature_extractor = self.processor.feature_extractor
        tokenizer = self.processor.tokenizer

        from soup_cli.utils.tts_codec import load_audio_mono

        # Whisper's decoder is capped at max_target_positions (448 for every
        # size). A transcript that tokenizes longer would crash mid-training
        # with an opaque positional-embedding index error, so cap the labels —
        # honouring a smaller data.max_length when the user set one (previously
        # ignored). Audio > 30 s is silently truncated to 3000 mel frames by the
        # feature extractor while the full transcript stays in the labels (that
        # teaches hallucination), so count both and warn once after the map.
        max_target_positions = int(
            getattr(self._unwrapped_model().config, "max_target_positions", 448)
        )
        label_cap = max_target_positions
        if cfg.data.max_length and int(cfg.data.max_length) < label_cap:
            label_cap = int(cfg.data.max_length)
        max_audio_samples = _ASR_SAMPLE_RATE * 30
        trunc = {"labels": 0, "audio": 0}

        def encode(row: dict) -> dict:
            audio_path, text = _validate_asr_row(row)
            wave = load_audio_mono(audio_path, target_sr=_ASR_SAMPLE_RATE)
            if len(wave) > max_audio_samples:
                trunc["audio"] += 1
            features = feature_extractor(
                wave, sampling_rate=_ASR_SAMPLE_RATE
            ).input_features[0]
            labels = tokenizer(text).input_ids
            if len(labels) > label_cap:
                labels = labels[:label_cap]
                trunc["labels"] += 1
            return {"input_features": features, "labels": labels}

        raw_train = Dataset.from_list(dataset["train"])
        train_ds = raw_train.map(encode, remove_columns=raw_train.column_names)
        eval_ds = None
        if dataset.get("val"):
            raw_val = Dataset.from_list(dataset["val"])
            eval_ds = raw_val.map(encode, remove_columns=raw_val.column_names)
        if trunc["labels"]:
            console.print(
                f"[yellow]{trunc['labels']} row(s) had transcripts longer than "
                f"{label_cap} tokens; labels truncated (Whisper decoder limit).[/]"
            )
        if trunc["audio"]:
            console.print(
                f"[yellow]{trunc['audio']} row(s) had audio >30s; the feature "
                f"extractor truncates to 30s — the transcript may not align.[/]"
            )

        output_dir = Path(training_output_dir(cfg.output, cfg.experiment_name))
        output_dir.mkdir(parents=True, exist_ok=True)

        batch_size = tcfg.batch_size if tcfg.batch_size != "auto" else 8
        # --- Calculate warmup steps from ratio (#1431) ---
        from soup_cli.utils.layer_stream import should_enable_hf_gradient_checkpointing
        from soup_cli.utils.warmup import resolve_trainer_warmup_steps

        warmup_steps = resolve_trainer_warmup_steps(tcfg.warmup_ratio)

        # Mixed precision by GPU capability — bf16=cuda was hardcoded, which
        # crashes on pre-Ampere cards (T4 / GTX 16xx) that lack bf16. Fall back
        # to fp16 there; fp32 on CPU.
        #
        # This wrapper solved it first and in place, and the other twelve kept
        # the defect for another release (#387). The logic now lives in
        # ``utils.gpu.bf16_fp16_flags`` so there is one answer to copy from.
        use_bf16, use_fp16 = bf16_fp16_flags(self.device)

        args = Seq2SeqTrainingArguments(
            output_dir=str(output_dir),
            num_train_epochs=tcfg.epochs,
            per_device_train_batch_size=batch_size,
            gradient_accumulation_steps=tcfg.gradient_accumulation_steps,
            learning_rate=tcfg.lr,
            warmup_steps=warmup_steps,
            gradient_checkpointing=should_enable_hf_gradient_checkpointing(
                tcfg.gradient_checkpointing, stream_layers=tcfg.stream_layers
            ),
            weight_decay=tcfg.weight_decay,
            max_grad_norm=tcfg.max_grad_norm,
            optim=tcfg.optimizer,
            lr_scheduler_type=tcfg.scheduler,
            logging_steps=tcfg.logging_steps,
            **save_kwargs(tcfg),
            bf16=use_bf16,
            fp16=use_fp16,
            report_to=self.report_to,
            deepspeed=self.deepspeed_config,
            **training_seed_kwargs(tcfg),
            **training_eval_kwargs(cfg, eval_ds, batch_size=batch_size),
            predict_with_generate=True,
            remove_unused_columns=False,
            **(self.fsdp_config or {}),
        )

        collator = _SpeechSeq2SeqCollator(
            self.processor,
            decoder_start_token_id=self._unwrapped_model().config.decoder_start_token_id,
        )
        self.trainer = Seq2SeqTrainer(
            model=self.model,
            args=args,
            train_dataset=train_ds,
            eval_dataset=eval_ds,
            data_collator=collator,
            processing_class=self.processor.feature_extractor,
        )
        # Whisper's loss is a plain CrossEntropyLoss mean that never reads
        # num_items_in_batch, so keep training_step's 1 / G division (as
        # classifier.py does); left True, loss and gradient came out G times.
        self.trainer.model_accepts_loss_kwargs = False

        # #359 - the same exposure #336 fixed in sft.py: with LoRA the
        # no-decay optimizer group is empty, DeepSpeed drops it, and the LR
        # scheduler keeps two base_lrs until torch's strict zip raises at the
        # first step. The guard prunes inside create_optimizer, i.e. before
        # the scheduler is built. No-op for full fine-tuning, and only under
        # DeepSpeed so the ordinary path keeps its own optimizer.
        if self.deepspeed_config:
            from soup_cli.utils.deepspeed import attach_empty_param_group_guard

            attach_empty_param_group_guard(self.trainer)
        # LoRA+ optimizer (#724/#745) — build and attach now that the trainer exists.
        from soup_cli.utils.peft_wiring import attach_loraplus_optimizer

        attach_loraplus_optimizer(self.trainer, tcfg)
        self._output_dir = str(output_dir)
        self._batch_size = batch_size

    def _unwrapped_model(self) -> Any:
        """Return the underlying Whisper model (unwrap a PEFT wrapper)."""
        model = self.model
        get_base = getattr(model, "get_base_model", None)
        return get_base() if callable(get_base) else model

    def _should_use_lora(self, tcfg: TrainingConfig) -> bool:
        """LoRA is on iff ``asr_lora`` is opted in AND rank > 0.

        Mirrors ``classifier_lora`` — a bare ``task: asr`` config must default
        to full fine-tune, not silently apply the schema-default rank-64 LoRA.
        """
        lora = getattr(tcfg, "lora", None)
        return (
            bool(getattr(tcfg, "asr_lora", False))
            and lora is not None
            and getattr(lora, "r", 0) > 0
        )

    def train(
        self,
        display: object | None = None,
        tracker: object | None = None,
        run_id: str = "",
        resume_from_checkpoint: str | None = None,
    ) -> dict:
        if self.trainer is None:
            raise RuntimeError(
                "AsrTrainerWrapper.train() called before setup(). "
                "Call setup(dataset) first."
            )
        start = time.time()
        if display is not None:
            from soup_cli.monitoring.callback import build_soup_trainer_callback

            self.trainer.add_callback(
                build_soup_trainer_callback(
                    display,
                    config=self.config,
                    tracker=tracker,
                    batch_size=self._batch_size,
                    run_id=run_id,
                    output_dir=self._output_dir,
                )
            )
        _asr_args = getattr(self.trainer, "args", None)
        align_trainable_dtype_for_fp16(
            getattr(self.trainer, "model", None),
            fp16=getattr(_asr_args, "fp16", False),
            bf16=getattr(_asr_args, "bf16", False),
        )
        with manual_save_context(self.trainer):
            self.trainer.train(resume_from_checkpoint=resume_from_checkpoint)
        duration = time.time() - start

        self.trainer.save_model(self._output_dir)
        self.processor.save_pretrained(self._output_dir)
        # Persist language/task so `soup infer --task asr` restores them
        # (set_prefix_tokens is NOT serialized by the processor).
        if self._prefix_customized:
            write_asr_sidecar(
                self._output_dir,
                self.config.training.asr_language,
                self.config.training.asr_task,
            )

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
        }


def _strip_decoder_start(labels: Any, decoder_start_token_id: int | None) -> Any:
    """Drop a leading ``decoder_start_token_id`` column if every row has it.

    Whisper's ``tokenizer(text)`` prepends ``<|startoftranscript|>`` (=
    ``decoder_start_token_id``, e.g. 50258), and the model re-adds it via
    ``shift_tokens_right`` — so it MUST be stripped from the labels or every
    example teaches "after SOT predict SOT". This is keyed on
    ``decoder_start_token_id``, NOT ``bos_token_id`` (for Whisper ``bos`` ==
    ``eos`` == 50257, which never equals the leading token — the v0.71.32
    code-review CRITICAL).
    """
    if decoder_start_token_id is None or labels.shape[1] == 0:
        return labels
    if bool((labels[:, 0] == decoder_start_token_id).all().cpu().item()):
        return labels[:, 1:]
    return labels


class _SpeechSeq2SeqCollator:
    """Pad Whisper ``input_features`` + ``labels`` (labels pad -> -100).

    Standard HF speech-seq2seq collator: the feature extractor pads the log-mel
    features to a fixed shape; the tokenizer pads the label ids, and pad tokens
    are replaced with ``-100`` so they do not contribute to the loss. A leading
    ``decoder_start_token_id`` is stripped (the model re-prepends it).
    """

    def __init__(self, processor: Any, decoder_start_token_id: int | None = None) -> None:
        self.processor = processor
        self.decoder_start_token_id = decoder_start_token_id

    def __call__(self, features: list[dict]) -> dict:
        input_features = [
            {"input_features": f["input_features"]} for f in features
        ]
        batch = self.processor.feature_extractor.pad(
            input_features, return_tensors="pt"
        )
        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(
            label_features, return_tensors="pt"
        )
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch["attention_mask"].ne(1), -100
        )
        labels = _strip_decoder_start(labels, self.decoder_start_token_id)
        batch["labels"] = labels
        return batch
