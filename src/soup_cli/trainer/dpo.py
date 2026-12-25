"""DPO (Direct Preference Optimization) trainer — wraps trl.DPOTrainer."""

import time
from pathlib import Path
from typing import Optional

from rich.console import Console

from soup_cli.config.schema import SoupConfig
from soup_cli.data.chat_templates import apply_chat_template_override
from soup_cli.monitoring.manual_save import manual_save_context
from soup_cli.trainer.finite_state import assert_finite_training_state
from soup_cli.trainer.loss_summary import summarize_training_loss
from soup_cli.trainer.save_args import save_kwargs
from soup_cli.trainer.stream_setup import StreamingSetupMixin
from soup_cli.utils.eval_schedule import training_eval_kwargs
from soup_cli.utils.gpu import (
    bf16_fp16_flags,
    estimate_batch_size,
    model_size_from_name,
    resolve_device_map,
    resolve_frozen_base_load_dtype,
)
from soup_cli.utils.mixed_precision import (
    align_trainable_dtype_for_fp16,
    keep_trainable_dtype_on_resume,
    reload_root_adapter_on_resume,
)
from soup_cli.utils.run_provenance import base_revision_kwargs
from soup_cli.utils.seeding import apply_training_seed, training_seed_kwargs
from soup_cli.utils.training_output import training_output_dir

console = Console()


class DPOTrainerWrapper(StreamingSetupMixin):
    """High-level wrapper for DPO training from SoupConfig.

    DPO requires preference data with three fields:
    - prompt: the input prompt
    - chosen: the preferred response
    - rejected: the less preferred response
    """

    #: TRL builds this loss's forward through ``concatenated_inputs`` +
    #: ``torch.cat``, so chosen and rejected arrive as ONE tensor of twice
    #: the configured batch. The VRAM pre-flight must budget for that.
    _STREAM_ROWS_PER_EXAMPLE = 2

    #: The reference forward runs after the policy forward, before its backward.
    _STREAM_REFILL_BEFORE_BACKWARD = True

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
        self.ref_model = None
        self.tokenizer = None
        self.trainer = None
        # v0.40.4 #63 — extend v0.36.0 trust_remote_code opt-in to non-SFT
        # trainers. Resolve once; raises ValueError if model needs custom
        # code but the user did not opt in.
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

    def setup(self, dataset: dict):
        """Load model, tokenizer, apply LoRA, create DPO trainer."""
        from datasets import Dataset
        from trl import DPOConfig, DPOTrainer

        from soup_cli.trainer._trl_compat import (
            config_accepts,
            enforce_preference_sequence_limit,
            prompt_length_kwargs,
        )

        # Enable Rich progress bar for HuggingFace downloads
        from soup_cli.trainer.sft import _enable_hf_transfer_progress

        _enable_hf_transfer_progress()

        cfg = self.config
        tcfg = cfg.training

        # #353: seed before the model and any adapter are built.
        apply_training_seed(tcfg)

        # Refuse unsupported L2L options before any model load, as the SFT wrapper does.
        self._l2l_recipe = None
        if tcfg.l2l:
            from soup_cli.trainer.stream_setup import _distributed_launch
            from soup_cli.utils.l2l_recipe import refuse_distributed_l2l, resolve_l2l_recipe

            refuse_distributed_l2l(
                _distributed_launch() or bool(getattr(self, "_distributed_stream", False))
            )
            self._l2l_recipe = resolve_l2l_recipe(tcfg)

        use_unsloth = cfg.backend == "unsloth"
        # v0.72.4 — layer streaming replaces the model-load path entirely (meta
        # skeleton, never a resident load), so it dispatches ahead of the backend
        # branches. The schema already rejects streaming + unsloth/mlx.
        use_streaming = bool(getattr(tcfg, "stream_layers", False))

        if use_streaming:
            self._setup_streaming_transformers(cfg, tcfg)
        elif use_unsloth:
            self._setup_unsloth(cfg, tcfg)
        else:
            self._setup_transformers(cfg, tcfg)

        apply_chat_template_override(
            self.tokenizer, cfg.data.chat_template, console=console
        )

        trainable, total = self.model.get_nb_trainable_parameters()
        # v0.72.4 (mirrors sft.py) — under NF4 streaming PEFT's total is wrong
        # by ~6.5x: it sizes Params4bit as `numel * 2 * quant_storage.itemsize`,
        # right for a RESIDENT one but not for our `meta` placeholder, which
        # still carries the LOGICAL shape. The sharder counted the real source
        # elements, so prefer that.
        stream_total = getattr(self._stream_runtime, "total_params", 0)
        if stream_total:
            total = stream_total
        pct = 100 * trainable / total if total else 0.0
        console.print(
            f"[green]LoRA applied:[/] {trainable:,} trainable"
            f" / {total:,} total ({pct:.2f}%)"
        )

        # --- Batch size ---
        batch_size = tcfg.batch_size
        if batch_size == "auto":
            from soup_cli.utils.gpu import get_gpu_info

            gpu_info = get_gpu_info()
            model_size = model_size_from_name(cfg.base)
            batch_size = estimate_batch_size(
                model_params_b=model_size,
                seq_length=cfg.data.max_length,
                gpu_memory_bytes=gpu_info["memory_total_bytes"],
                quantization=tcfg.quantization,
                lora_r=tcfg.lora.r,
            )
            # DPO processes pairs → roughly 2x memory per sample
            batch_size = max(1, batch_size // 2)
            console.print(f"[green]Auto batch size (DPO):[/] {batch_size}")

        # --- Dataset ---
        # DPO expects: prompt, chosen, rejected
        train_ds = Dataset.from_list(dataset["train"])
        eval_ds = None
        if "val" in dataset and dataset["val"]:
            eval_ds = Dataset.from_list(dataset["val"])

        # --- Output dir ---
        output_dir = Path(training_output_dir(cfg.output, cfg.experiment_name))
        output_dir.mkdir(parents=True, exist_ok=True)

        # --- Calculate warmup steps from ratio (#1431) ---
        from soup_cli.utils.warmup import resolve_trainer_warmup_steps

        warmup_steps = resolve_trainer_warmup_steps(tcfg.warmup_ratio)

        # --- DPO config ---
        from soup_cli.utils.layer_stream import should_enable_hf_gradient_checkpointing

        _bf16, _fp16 = bf16_fp16_flags(self.device, allow_mps_bf16=True)
        dpo_config = DPOConfig(
            output_dir=str(output_dir),
            num_train_epochs=tcfg.epochs,
            per_device_train_batch_size=batch_size,
            gradient_accumulation_steps=tcfg.gradient_accumulation_steps,
            learning_rate=tcfg.lr,
            warmup_steps=warmup_steps,
            # #328 — StreamedDecoderLayer already wraps every layer in
            # checkpoint(use_reentrant=False). Letting HF check-point the INNER
            # decoder layer as well recomputes it after functional_call's
            # reparametrisation context has exited and restored the `meta`
            # placeholders, which on torch 2.13 + CUDA dies with "Tensor on device
            # cuda:0 is not on the expected device meta!". Passing this explicitly
            # also stops the value being decided by TRL's default, which is not
            # stable across versions (False on trl 0.19.1, True on 0.26.2) and was
            # silently dropping the user's own setting on the older one.
            gradient_checkpointing=should_enable_hf_gradient_checkpointing(
                tcfg.gradient_checkpointing, stream_layers=tcfg.stream_layers
            ),
            weight_decay=tcfg.weight_decay,
            max_grad_norm=tcfg.max_grad_norm,
            optim=tcfg.optimizer,
            lr_scheduler_type=tcfg.scheduler,
            logging_steps=tcfg.logging_steps,
            **save_kwargs(tcfg),
            bf16=_bf16,
            fp16=_fp16,
            report_to=self.report_to,
            remove_unused_columns=False,
            deepspeed=self.deepspeed_config,
            **training_seed_kwargs(tcfg),
            **training_eval_kwargs(cfg, eval_ds, batch_size=batch_size),
            **(self.fsdp_config or {}),
            beta=tcfg.dpo_beta,
            max_length=cfg.data.max_length,
            # #326 — trl dropped `max_prompt_length` from DPOConfig at 0.29.0
            # with no successor field; `max_length` absorbs it. Asked of the
            # class rather than of trl.__version__, because a version table is
            # exactly what was wrong twice before.
            **prompt_length_kwargs(DPOConfig, cfg.data.max_length // 2),
            **({"neftune_noise_alpha": tcfg.neftune_alpha}
               if tcfg.neftune_alpha is not None else {}),
        )

        # --- Trainer ---
        trainer_kwargs = {
            "model": self.model,
            "args": dpo_config,
            "train_dataset": train_ds,
            "eval_dataset": eval_ds,
            "processing_class": self.tokenizer,
        }
        if tcfg.l2l:
            from soup_cli.trainer.l2l_dpo import dpo_window_loss

            self.trainer = self._build_l2l_trainer(
                DPOTrainer, trainer_kwargs, dpo_config, loss=dpo_window_loss(args=dpo_config)
            )
        else:
            self.trainer = DPOTrainer(**trainer_kwargs)
        if not config_accepts(DPOConfig, "max_prompt_length"):
            # TRL 0.29 removed the prompt cap and its new DPO tokenizer leaves
            # max_length enforcement to callers. Cap the prepared token ids so
            # text and conversational rows keep TRL's own rendering semantics.
            # #1209 — only rows that overflow max_length are cut; a row that
            # fits reaches the trainer whole, as for BCO, IPO, KTO and SimPO.
            cap_kwargs = {
                "max_length": cfg.data.max_length,
                "max_prompt_length": cfg.data.max_length // 2,
                "truncation_mode": dpo_config.truncation_mode,
                "only_when_overflow": True,
            }
            self.trainer.train_dataset = enforce_preference_sequence_limit(
                self.trainer.train_dataset, **cap_kwargs
            )
            if self.trainer.eval_dataset is not None:
                self.trainer.eval_dataset = enforce_preference_sequence_limit(
                    self.trainer.eval_dataset, **cap_kwargs
                )
        if tcfg.stream_layers:
            # TRL 0.29 snapshots the initial policy as a frozen ``ref`` LoRA
            # adapter. PEFT creates that late adapter on the streamed decoder's
            # meta skeleton, where TRL's copy_ is a no-op, so give the snapshot
            # real adapter-sized storage before its first reference forward.
            from soup_cli.utils.layer_stream_runtime import materialize_meta_adapter_copy

            materialize_meta_adapter_copy(self.model)
        if tcfg.l2l:
            from soup_cli.trainer.l2l_dpo import refuse_unsupported_dpo

            refuse_unsupported_dpo(self.trainer)

        # #359 - the same exposure #336 fixed in sft.py: with LoRA the
        # no-decay optimizer group is empty, DeepSpeed drops it, and the LR
        # scheduler keeps two base_lrs until torch's strict zip raises at the
        # first step. The guard prunes inside create_optimizer, i.e. before
        # the scheduler is built. No-op for full fine-tuning, and only under
        # DeepSpeed so the ordinary path keeps its own optimizer.
        if self.deepspeed_config:
            from soup_cli.utils.deepspeed import attach_empty_param_group_guard

            attach_empty_param_group_guard(self.trainer)

        # v0.40.6 #67 — ReLoRA merge-and-reinitialize restart callback.
        from soup_cli.utils.peft_wiring import (
            attach_curriculum_callback,
            attach_loraplus_optimizer,
            attach_plugin_callback,
            attach_relora_callback,
        )
        # LoRA+ optimizer (#724/#745) — build and attach now that the trainer exists.
        attach_loraplus_optimizer(self.trainer, tcfg)
        attach_relora_callback(self.trainer, tcfg)
        # v0.53.5 #114/#115 — dynamic curriculum live callback.
        attach_curriculum_callback(self.trainer, tcfg, str(output_dir), console)
        # v0.53.6 #101 — Soup plugin TrainerCallback.
        attach_plugin_callback(self.trainer, console)

        # v0.53.2 #135 — GDPO loss hook (no-op if gdpo_variant unset).
        from soup_cli.utils.ebft_gdpo import attach_gdpo_compute_loss
        attach_gdpo_compute_loss(self.trainer, tcfg)

        self._output_dir = str(output_dir)
        self._batch_size = batch_size

    def _setup_transformers(self, cfg: SoupConfig, tcfg) -> None:
        """Load model via standard transformers + peft pipeline."""
        from peft import TaskType, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if cfg.modality == "vision":
            # #1393 — a checkpoint published as a vision-language wrapper
            # (MiniMax-M3, ``model_type: minimax_m3_vl``) is not registered under
            # AutoModelForCausalLM, so DPO could not load it at all while SFT's
            # vision path trained its language tower. Load it the way SFT does:
            # the processor stands in for the tokenizer (trl's DPOTrainer takes a
            # ProcessorMixin as processing_class and tokenizes text-only
            # preference rows through it), and the LoRA targets stay on the
            # language tower through the usual resolver.
            from transformers import AutoModelForImageTextToText, AutoProcessor

            from soup_cli.trainer.sft import _ensure_vision_processor_pad_token

            console.print(f"[dim]Loading vision processor: {cfg.base}[/]")
            self.processor = AutoProcessor.from_pretrained(
                cfg.base, trust_remote_code=self._trust_remote_code,
                **base_revision_kwargs(cfg.base),
            )
            _ensure_vision_processor_pad_token(self.processor)
            self.tokenizer = self.processor
            loader = AutoModelForImageTextToText
            text_tokenizer = self.processor.tokenizer
        else:
            console.print(f"[dim]Loading tokenizer: {cfg.base}[/]")
            self.tokenizer = AutoTokenizer.from_pretrained(
                cfg.base, trust_remote_code=self._trust_remote_code,
                **base_revision_kwargs(cfg.base),
            )
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            loader = AutoModelForCausalLM
            text_tokenizer = self.tokenizer

        # Quantization (v0.38.0 Quant Menu — see soup_cli.utils.quant_menu)
        from soup_cli.utils.quant_menu import build_quantization_config_for_loader

        quant_config_obj = build_quantization_config_for_loader(
            tcfg=tcfg, base=cfg.base, console=console,
        )

        console.print(f"[dim]Loading model: {cfg.base}[/]")
        # On CPU, use device_map="cpu" to avoid meta tensors from "auto"
        dev_map = resolve_device_map(self.device)
        model_kwargs = {
            "trust_remote_code": self._trust_remote_code, "device_map": dev_map,
            "dtype": resolve_frozen_base_load_dtype(self.device),
        }
        if quant_config_obj is not None:
            model_kwargs["quantization_config"] = quant_config_obj

        self.model = loader.from_pretrained(
            cfg.base, **model_kwargs,
            **base_revision_kwargs(cfg.base),
        )
        from soup_cli.utils.data_pipeline import apply_vocab_expansion

        apply_vocab_expansion(
            text_tokenizer,
            self.model,
            cfg.data,
        )
        if tcfg.quantization in ("4bit", "8bit"):
            from soup_cli.utils.kbit_prepare import kbit_compute_dtype, prepare_kbit_model
            from soup_cli.utils.layer_stream import should_enable_hf_gradient_checkpointing

            self.model = prepare_kbit_model(
                self.model,
                use_gradient_checkpointing=should_enable_hf_gradient_checkpointing(
                    tcfg.gradient_checkpointing, stream_layers=tcfg.stream_layers
                ),
                compute_dtype=kbit_compute_dtype(self.device),
            )

        from soup_cli.utils.peft_wiring import (
            build_lora_config,
            resolve_lora_target_modules,
        )

        target_modules = resolve_lora_target_modules(self.model, tcfg.lora.target_modules, console)
        # #798: moe_lora picks the expert-FFN targets. Without this the flag
        # was accepted and ignored here, and on a fused-expert MoE the auto
        # resolution leaves peft with nothing to attach.
        from soup_cli.utils.moe import resolve_moe_lora_targets

        target_modules = resolve_moe_lora_targets(
            self.model, tcfg, target_modules, console
        )

        lora_config = build_lora_config(
            tcfg.lora,
            target_modules=target_modules,
            task_type=TaskType.CAUSAL_LM,
        )
        # v0.40.6 #67 — surgical PEFT patches (Gemma4 ClippableLinear).
        from soup_cli.utils.peft_wiring import (
            apply_post_lora_patches,
            apply_pre_lora_patches,
        )
        apply_pre_lora_patches(self.model, cfg.base)
        self.model = get_peft_model(self.model, lora_config)
        apply_post_lora_patches(self.model)

        # QAT — insert fake quantization ops after LoRA
        if tcfg.quantization_aware and tcfg.quantization_aware != "fp8":
            from soup_cli.utils.qat import prepare_model_for_qat

            self.model = prepare_model_for_qat(self.model)

        # v0.33.0 #43 — multi-trainer wiring of v0.28.0 speed/memory features.
        from soup_cli.utils.v028_features import apply_v028_speed_memory
        apply_v028_speed_memory(
            model=self.model, tcfg=tcfg, base_model=cfg.base,
            console=console, device=self.device, backend=cfg.backend,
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

    def train(
        self,
        display: Optional[object] = None,
        tracker: Optional[object] = None,
        run_id: str = "",
        resume_from_checkpoint: Optional[str] = None,
    ) -> dict:
        """Run DPO training and return results summary."""
        start = time.time()

        from soup_cli.utils.l2l_recipe import (
            checkpoint_recipe_context,
            validate_resume_source,
            write_run_recipe,
        )

        l2l_recipe = getattr(self, "_l2l_recipe", None)
        if resume_from_checkpoint is not None:
            # The recipe of the checkpoint being resumed, which may sit in another run
            # directory, and with training.l2l off as well. A rejected resume must not
            # overwrite the recipe the checkpoint was trained with.
            l2l_recipe = validate_resume_source(resume_from_checkpoint, l2l_recipe)
        if l2l_recipe is not None:
            write_run_recipe(self._output_dir, l2l_recipe)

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

        # v0.40.0 Part C — DPO variants (β-schedule + ref-model regen).
        # total_steps=0 is the lazy-resolve sentinel; BetaScheduleCallback's
        # on_train_begin reads state.max_steps once HF Trainer has populated it.
        from soup_cli.utils.dpo_variants import build_dpo_variant_callbacks

        tcfg = self.config.training
        variant_cbs = build_dpo_variant_callbacks(
            beta_start=tcfg.dpo_beta,
            beta_end=tcfg.dpo_beta_end,
            schedule=tcfg.dpo_beta_schedule,
            total_steps=0,
            ref_regen_epochs=tcfg.dpo_ref_regen_epochs,
        )
        for cb in variant_cbs:
            cb.attach(self.trainer)
            self.trainer.add_callback(cb)

        from soup_cli.utils.v028_features import activation_offloading_context

        # v0.72.4 — the shared context releases the streaming weight source even
        # if training raises (see StreamingSetupMixin._training_context).
        self._attach_streamed_save_guard()
        with self._training_context(
            activation_offloading_context(self.config.training, self._output_dir)
        ):
            align_trainable_dtype_for_fp16(
                self.trainer.model,
                fp16=getattr(self.trainer.args, "fp16", False),
                bf16=getattr(self.trainer.args, "bf16", False),
            )
            if resume_from_checkpoint is not None:
                reload_root_adapter_on_resume(self.trainer)
                keep_trainable_dtype_on_resume(self.trainer)
            with (
                checkpoint_recipe_context(self.trainer, self._output_dir, l2l_recipe),
                manual_save_context(self.trainer),
            ):
                self.trainer.train(resume_from_checkpoint=resume_from_checkpoint)
        duration = time.time() - start

        assert_finite_training_state(
            self.trainer.state.log_history,
            model=self.trainer.model,
            metric_key="loss",
        )

        if self.config.training.relora_steps is None:
            self.trainer.save_model(self._output_dir)
        else:
            from soup_cli.utils.peft_wiring import save_model_with_relora

            save_model_with_relora(
                self.trainer, self._output_dir, self.config.training.relora_steps
            )
        if self.config.training.relora_steps is None:
            self._assert_streamed_adapter_saved(self._output_dir)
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
        }
