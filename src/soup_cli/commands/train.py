"""soup train — the main training command."""

from __future__ import annotations

import contextlib
import dataclasses
import json
import logging
import os
import re
import sys
from csv import Error as CsvError
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

import typer
from rich.console import Console
from rich.markup import escape as markup_escape
from rich.panel import Panel

from soup_cli.commands.train_preflight_result import active_preflight, train_preflight_result
from soup_cli.config.loader import load_config
from soup_cli.data.loader import (
    PREFERENCE_PAIR_TASKS,
    data_config_for_task,
    load_dataset,
    task_preserves_source_columns,
    validate_mlx_reward_load,
)
from soup_cli.monitoring.display import TrainingDisplay
from soup_cli.trainer.classifier import CLASSIFICATION_TASKS
from soup_cli.trainer.loss_summary import (
    measured_run_losses,
    stored_loss_summary_kind,
    stored_run_losses,
)
from soup_cli.utils.gpu import (
    apply_quantization_guard,
    configure_cuda_alloc_hint,
    configure_mps_async_load,
    detect_device,
    get_gpu_info,
)
from soup_cli.utils.lora_scaling import lora_scaling_factor

if TYPE_CHECKING:  # pragma: no cover - type hints only, no runtime import
    from soup_cli.config.schema import SoupConfig
    from soup_cli.utils.energy import EnergyMeasurement
    from soup_cli.utils.hardware_fit import (
        FitUnavailable,
        HardwareFitInput,
        HardwareFitReport,
    )

logger = logging.getLogger(__name__)
console = Console()

# The quantizations the pre-flight prices but trains in bf16 (dequantized on
# load), and how the gate's panel names them. The quantization and optimizer
# tables live with the shared estimate in utils/hardware_fit.py (#2049).
_HW_FIT_DEQUANTIZED_ON_LOAD = {"mxfp4": "MXFP4", "fp8": "FP8"}

# #1884: the signature test requires an explicit decision for every option.
REFUSED_CLOUD_FLAGS = frozenset({
    "dry_run",
    "resume",
    "wandb",
    "tensorboard",
    "tracker",
    "deepspeed",
    "fsdp",
    "gpus",
    "no_reexec",  # Refused with its owning --gpus option.
    "gate",
    "push_as",
    "hf_resume",
    "find_lr",
    "trust_remote_code",
    "profile_run",
    "allow_oom_attempt",
    "diagnose_gate",
    "diagnose_gate_require_all_modes",
    "annex_xi",
    "repro_receipt",
    "capture_activations",
    "capture_prompts",  # Refused with its owning --capture-activations option.
    "track_energy",
    "energy_country",  # Refused with its owning --track-energy option.
    "energy_out",
})

FORWARDED_OR_EARLIER_CLOUD_FLAGS = frozenset({
    "config",
    "name",
    "cloud",
    "gpu",
    "cloud_submit",
    "yes",
    "nodes",
    "node_rank",
    "master_addr",
    "master_port",
    "push_public",  # Requires --push-as, which the cloud branch refuses.
    "find_lr_start",
    "find_lr_end",
    "find_lr_steps",
    "find_lr_output",
    "echo_trap_tokenizer_aware",
    "reward_hack_detector",
    "reward_hack_halt",
    "reward_hack_mitigation",
    "minillm_on_policy",
    "replay",
    "replay_ratio",
    "replay_seed",
    "result_json",  # The preflight wrapper refuses cloud before train dispatch.
})

_UNWIRED_TRAINING_TUNABLES: tuple[str, ...] = (
    # Group B tunables (forgetting_eval_steps, forgetting_benchmark, forgetting_stop,
    # checkpoint_eval_steps, checkpoint_eval_metric, checkpoint_eval_tasks,
    # checkpoint_keep_top, convergence_window, convergence_rel_tol) moved to
    # config/staged_fields.py (#808), and early_stop_patience moved in #761:
    # the loader refuses them (config/staged_fields.py), so they are not listed here.
    # forgetting_threshold moved to the loader too (#1814): it warns at load with the
    # release that refuses it (config/deprecation.py), so it is not listed twice. That
    # warning carries the --gate hint this note gave it.
)


def _stdin_isatty() -> bool:
    """True when standard input is an interactive terminal."""
    return sys.stdin.isatty()


def _refuse_cloud_flags(flags: list[str]) -> None:
    one = len(flags) == 1
    if set(flags) <= {"--push-as", "--gate"}:
        detail = (
            f"{'it runs' if one else 'they run'} locally, against local files and a local HF repo, "
            f"and a cloud run would silently ignore {'it' if one else 'them'}."
        )
    else:
        detail = (
            "--cloud runs 'soup train --config <yaml> --yes' remotely "
            "and forwards nothing else."
        )
    console.print(
        f"[red]{markup_escape(', '.join(flags))} {'is' if one else 'are'} "
        f"not supported with --cloud:[/] {detail} "
        f"Run without --cloud, or drop {'the flag' if one else 'the flags'}."
    )
    raise typer.Exit(2)


def _confirm_start_training() -> None:
    """Refuse on a non-TTY stdin (#1913) or ask for interactive confirmation."""
    from soup_cli.utils.exit_codes import EXIT_USAGE_ERROR

    if not _stdin_isatty():
        console.print(
            "[red]stdin is not a TTY, so the start-training confirmation "
            "cannot be answered.[/] Pass --yes to start without the "
            "confirmation."
        )
        raise typer.Exit(EXIT_USAGE_ERROR)
    if not typer.confirm("Start training?", default=True):
        console.print("[yellow]Cancelled.[/]")
        raise typer.Exit()


# Final artifacts a fresh SFT save writes into the output directory. A fresh
# run over a directory that already holds them replaces them (#3299).
_FINAL_ADAPTER_FILES = (
    "adapter_model.safetensors",
    "adapter_config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "training_args.bin",
    "soup_run.json",
)


def _warn_existing_output_files(
    cfg: "SoupConfig", *, resume: str | None, hf_resume: bool
) -> None:
    """Warn when a fresh SFT run would replace files already in its output dir.

    Only the fresh path warns: a resumed run is expected to pick up where the
    previous run left off. The destination is resolved exactly as the SFT
    setup resolves it, so the notice names the directory the save will use.
    In a multi-worker launch every worker reaches this point, so only the
    chief worker prints — one notice per run, before setup. The destination
    is rendered as literal terminal text, so a path containing Rich markup
    or an emoji alias appears exactly as supplied.
    """
    if cfg.task != "sft" or cfg.backend != "transformers":
        return
    if resume is not None or hf_resume:
        return
    if not _is_chief_worker():
        return
    from rich.text import Text

    from soup_cli.utils.terminal import terminal_text
    from soup_cli.utils.training_output import training_output_dir

    destination = training_output_dir(cfg.output, cfg.experiment_name)
    existing = [
        name for name in _FINAL_ADAPTER_FILES if Path(destination, name).is_file()
    ]
    if not existing:
        return
    if len(existing) == 1:
        names = existing[0]
    else:
        names = ", ".join(existing[:-1]) + f" and {existing[-1]}"
    console.print(
        Text.assemble(
            ("Warning: ", "yellow"),
            terminal_text(destination),
            f" already has {names}. This run may replace them.",
        )
    )


def _preflight_config_eval_gate(cfg: "SoupConfig") -> None:
    """Refuse a ``training.eval_gate.suite`` that cannot load, before any data is read.

    ``--gate`` validates its suite up front and exits 1. A gate enabled in
    ``soup.yaml`` got no such check: ``SoupTrainerCallback._setup_eval_gate``
    logs a suite it cannot load at WARNING and trains with no gate at all, so
    ``on_regression: stop`` could never fire. The callback keeps that lenient
    handling on purpose (#1895); this runs the same check ``--gate`` already
    runs, with the same exit code, and before ``--dry-run`` returns (#2231).
    """
    gate_cfg = getattr(cfg.training, "eval_gate", None)
    if gate_cfg is None or not gate_cfg.enabled or not gate_cfg.suite:
        return
    from soup_cli.eval.gate import load_suite
    from soup_cli.utils.terminal import for_terminal

    # ``OSError`` covers a missing file and a path that is a directory
    # (``PermissionError`` / ``IsADirectoryError``), which the callback also
    # catches; ``TypeError`` is a suite mapping with a non-string key, which
    # ``EvalSuite(**data)`` raises. ``UnicodeDecodeError`` is a ``ValueError``.
    try:
        load_suite(gate_cfg.suite)
    except (OSError, ValueError, TypeError) as exc:
        console.print(f"[red]Invalid training.eval_gate.suite: {for_terminal(str(exc))}[/]")
        raise typer.Exit(1) from exc


def _nondefault_unwired_training_settings(training_config) -> list[str]:
    """Return staged training settings whose value differs from the schema default."""
    fields = type(training_config).model_fields
    enabled_flags = [
        name
        for name, enabled in (
            ("forgetting_detection", training_config.forgetting_detection),
            ("checkpoint_intelligence", training_config.checkpoint_intelligence),
            ("early_stop_on_regression", training_config.early_stop_on_regression),
            ("convergence_detection", training_config.convergence_detection),
        )
        if enabled
    ]
    changed_tunables = [
        name
        for name in _UNWIRED_TRAINING_TUNABLES
        if getattr(training_config, name) != fields[name].default
    ]
    return enabled_flags + changed_tunables


UNSUPPORTED_RESUME_TASKS: frozenset[str] = frozenset({"unlearn"})

#: The runs that ``--resume`` and ``--hf-resume`` refuse, for both help texts
#: (#3086 T-3): the ReLoRA check in ``train`` and each branch of
#: :func:`_resume_refusal`. A refusal added there is named here too.
RESUME_REFUSED_RUNS_HELP = (
    "training.relora_steps is configured (unless the checkpoint is a ReLoRA "
    "training-state checkpoint), for task: unlearn or task: ppo, and on "
    "backend: mlx for a full fine-tune (lora.r: 0) or task: grpo"
)


def _resume_refusal(cfg: "SoupConfig", flag: str) -> str | None:
    """Why ``flag`` (``--resume`` / ``--hf-resume``) cannot run for ``cfg``, or None."""
    if cfg.task in UNSUPPORTED_RESUME_TASKS:
        return f"{flag} is not supported for task {cfg.task!r}"
    if cfg.task == "embedding" and cfg.backend == "mlx":
        return f"{flag} is not supported for task 'embedding' on backend 'mlx'"
    if cfg.task == "sft" and cfg.backend == "mlx" and cfg.training.lora.r == 0:
        from soup_cli.trainer.mlx_full import RESUME_REFUSAL as FULL_RESUME_REFUSAL

        return FULL_RESUME_REFUSAL.replace("--resume", flag, 1)
    if cfg.task == "grpo" and cfg.backend == "mlx":
        # #1976: the native MLX GRPO loop saves the adapter only. The message
        # lives with the trainer (imported lazily: it pulls in mlx-free code only).
        from soup_cli.trainer.mlx_grpo import RESUME_REFUSAL

        return RESUME_REFUSAL.replace("--resume", flag, 1)
    if cfg.task == "reward_model" and cfg.backend == "mlx":
        from soup_cli.trainer.mlx_reward_model import RESUME_REFUSAL

        return RESUME_REFUSAL.replace("--resume", flag, 1)
    if cfg.task == "ppo":
        # trl's PPOTrainer.train() takes no checkpoint, so a resumed run would start
        # over from step 0 on top of the old progress. Refused here, before the dataset
        # is read, a model is loaded or the output directory is touched; `--resume auto`,
        # `--resume <path>` and `--hf-resume` all pass through this function.
        from soup_cli.trainer.ppo import RESUME_REFUSAL as PPO_RESUME_REFUSAL

        return PPO_RESUME_REFUSAL.replace("--resume", flag)
    return None


def _relora_resume_refusal(cfg: "SoupConfig", checkpoint_dir: str) -> str | None:
    """Why ``checkpoint_dir`` cannot resume a ReLoRA run, or None when it can.

    Torch-free: the gate reads only the bundle manifest, so the refusal lands
    before any model is loaded. The full check (base layout, saved callback
    state) runs later in ``prepare_relora_checkpoint``, once the model exists.
    """
    from soup_cli.utils.relora_checkpoint import relora_resume_refusal

    policy = {
        "steps": int(cfg.training.relora_steps),
        "warmup_ratio": float(cfg.training.relora_warmup_ratio),
        "reset_optimizer": bool(cfg.training.relora_reset_optimizer),
        "prune_ratio": float(cfg.training.relora_prune_ratio),
    }
    return relora_resume_refusal(policy, checkpoint_dir)


def _format_training_complete_loss(result: dict) -> str:
    """Render only a loss comparison that the trainer actually measured."""
    summary_kind = result.get("loss_summary_kind")
    # Neither the kind-"unavailable" placeholder nor a result without numbers (a
    # missing key, None) is a loss to print: say so instead of formatting None. A NaN
    # tail is printed (a diverged run says so); only the stored row has no NaN.
    measured_initial, measured_final = measured_run_losses(result)
    if measured_initial is None or measured_final is None:
        return "Loss: [bold]unavailable[/]"
    loss_key = result.get("loss_key")
    label = f" [dim]({loss_key})[/]" if isinstance(loss_key, str) else ""
    if summary_kind in {"mean", "single"} or (
        summary_kind is None and result["initial_loss"] == result["final_loss"]
    ):
        return f"Loss: [bold]{result['final_loss']:.4f}[/]{label}"
    return f"Loss: [bold]{result['initial_loss']:.4f} -> {result['final_loss']:.4f}[/]{label}"


def _format_duration_display(result: dict) -> str:
    """Duration line for the completion panel (#1529).

    Every trainer wrapper returns both a pre-formatted ``duration`` string and
    the raw ``duration_secs`` — except unlearn, which until #1529 returned only
    the seconds, so the panel's ``result['duration']`` raised ``KeyError``
    AFTER the adapter was saved and the run was otherwise complete. Read the
    string when present and fall back to formatting the seconds (``unknown``
    when both are missing — a measured ``0m`` stays ``0m``, but an absent
    measurement should not read as a zero) so no wrapper can lose a finished
    run's summary.
    """
    duration = result.get("duration")
    if duration:
        return duration
    duration_secs = result.get("duration_secs")
    if duration_secs is None:
        return "unknown"
    hours = int(duration_secs // 3600)
    minutes = int((duration_secs % 3600) // 60)
    return f"{hours}h {minutes}m" if hours > 0 else f"{minutes}m"


def _completion_commands(
    output_dir: object,
    merge_note: str | None = None,
    *,
    windows_separators: bool | None = None,
    backend_hint: str = "",
    dequantize_hint: str = "",
) -> str:
    """The follow-up commands of the completion panel, as Rich markup.

    ``output_dir`` is the config's ``output``. The commands are for pasting into a shell of
    unknown kind, so the path goes through ``paste_arg`` (same text for POSIX shells,
    PowerShell and cmd.exe). When no such spelling exists, prose refers to the Output path
    in the panel. ``for_terminal`` keeps Rich markup and control characters in the path
    from reaching the console. ``merge_note`` replaces the
    ``soup merge`` line when the output needs no merge. ``windows_separators`` (default:
    this host spells paths with backslashes) writes a nested path with forward slashes.
    ``backend_hint`` (`` --backend mlx``) follows ``soup chat`` and ``soup merge``, and
    ``dequantize_hint`` (`` --dequantize``) follows the merge adapter argument; both are
    fixed flags that the caller derives from the config, not text from it.
    """
    from soup_cli.utils.paths import paste_arg
    from soup_cli.utils.terminal import for_terminal

    if windows_separators is None:
        windows_separators = os.sep == "\\"
    spelled = paste_arg(output_dir, windows_separators=windows_separators)
    if spelled is None:
        chat_options = f" and add {backend_hint.strip()}" if backend_hint else ""
        merge_options = " and ".join(
            option.strip() for option in (backend_hint, dequantize_hint) if option
        )
        merge_flags = f" and add {merge_options}" if merge_options else ""
        return "\n".join((
            f"Quick test: For soup chat, use the Output path above as --model{chat_options}.",
            "Push to HF: For soup push, use the Output path above as --model "
            "and supply the repository ID with --repo.",
            merge_note if merge_note is not None else (
                "Merge LoRA: For soup merge, use the Output path above as --adapter"
                f"{merge_flags}."
            ),
            "Export GGUF: For soup export, use the Output path above as --model.",
            "[dim]Use your shell's quoting rules for the Output path. "
            "Enter the original value from your config if the display shows escapes.[/]",
        ))

    shown = for_terminal(spelled)
    merge_line = (
        merge_note
        if merge_note is not None
        else (
            f"[bold]Merge LoRA:[/]  soup merge{backend_hint} --adapter {shown}"
            f"{dequantize_hint}"
        )
    )
    return "\n".join((
        f"Quick test:  [bold]soup chat{backend_hint} --model {shown}[/]",
        f"Push to HF:  [bold]soup push --model {shown}[/]",
        merge_line,
        f"Export GGUF: [bold]soup export --model {shown}[/]",
    ))


def _run_auto_eval_after_training(
    eval_config,
    output_dir: str,
    run_id: str,
    *,
    trust_remote_code: bool = False,
) -> None:
    """Run configured evaluation once after the trained model is saved.

    ``trust_remote_code`` is the run's own ``--trust-remote-code`` flag (CLI only;
    there is no soup.yaml field). It reaches only the loads of the trained output
    and its base: ``benchmark`` and ``custom``.
    """
    if not eval_config or not getattr(eval_config, "auto_eval", False):
        return
    if not output_dir or not _should_run_diagnose_gate_on_rank():
        return

    console.print("\n[bold blue]Running auto-eval...[/]")

    benchmarks = getattr(eval_config, "benchmarks", None) or []
    custom_tasks = getattr(eval_config, "custom_tasks", None)

    if benchmarks:
        try:
            from soup_cli.commands.eval import benchmark

            benchmark(
                model=output_dir,
                benchmarks=",".join(benchmarks),
                num_fewshot=None,
                batch_size=8,
                run_id=run_id,
                device=None,
                trust_remote_code=trust_remote_code,
            )
        except typer.Exit:
            logger.debug("Auto-eval benchmark skipped", exc_info=True)
            console.print(
                "[yellow]Auto-eval benchmark skipped (see the message above)[/]"
            )
        except Exception as exc:
            logger.exception("Auto-eval benchmark failed")
            console.print(
                f"[yellow]Auto-eval benchmark failed: {markup_escape(str(exc))}[/]"
            )

    if custom_tasks:
        try:
            from soup_cli.commands.eval import custom

            custom(
                tasks=custom_tasks,
                model=output_dir,
                run_id=run_id,
                attach_to_registry=None,
                output=None,
                trust_remote_code=trust_remote_code,
            )
        except typer.Exit:
            logger.debug("Auto-eval custom skipped", exc_info=True)
            console.print(
                "[yellow]Auto-eval custom skipped (see the message above)[/]"
            )
        except Exception as exc:
            logger.exception("Auto-eval custom failed")
            console.print(
                f"[yellow]Auto-eval custom failed: {markup_escape(str(exc))}[/]"
            )


def _train_sample_count(dcfg, dataset) -> int:
    """Rows training will actually consume (#1054).

    For ``format: pre_tokenized`` the rows come from the Arrow cache at
    ``data.tokenized_path`` (loaded later, in the trainer), not from
    ``load_dataset`` — which sees the ORIGINAL ``data.train`` file and drops
    every row for want of an ``input_ids`` column, printing "0 train samples"
    for a run that then trains on the whole cache. Read the count preprocess
    recorded instead, falling back to the loader's view if it is unavailable or
    not a plausible count (a negative ``row_count`` is a corrupt or hand-edited
    metadata.json, and printing "Loaded: -3 train samples" helps nobody).
    """
    rows = len(dataset.get("train", []))
    if dcfg.format != "pre_tokenized" or not dcfg.tokenized_path:
        return rows
    try:
        with open(
            os.path.join(dcfg.tokenized_path, "metadata.json"), encoding="utf-8"
        ) as f:
            count = json.load(f).get("row_count")
    except (OSError, ValueError):
        return rows
    valid = isinstance(count, int) and not isinstance(count, bool) and count >= 0
    return count if valid else rows


def _record_preflight_refusal(code: str) -> None:
    receipt = active_preflight()
    if receipt is not None:
        receipt.refuse(code)


def _validate_classification_dataset_if_applicable(cfg: Any, dataset: dict) -> None:
    """Validate sequence classification rows upfront if task is in CLASSIFICATION_TASKS."""
    if cfg.task in CLASSIFICATION_TASKS:
        from rich.markup import escape

        from soup_cli.trainer.classifier import validate_classification_dataset

        try:
            validate_classification_dataset(cfg, dataset)
        except (ValueError, TypeError) as exc:
            console.print(
                f"[red]Error validating {cfg.task} dataset:[/] {escape(str(exc))}"
            )
            _record_preflight_refusal("soup.data.invalid")
            raise typer.Exit(1) from exc


def _validate_csm_dataset_if_applicable(cfg: Any, dataset: dict) -> None:
    if cfg.task != "tts" or cfg.training.tts_family != "sesame_csm":
        return
    from rich.markup import escape

    from soup_cli.utils.csm import validate_csm_dataset

    try:
        validate_csm_dataset(dataset)
    except ValueError as exc:
        console.print(f"[red]Error validating CSM dataset:[/] {escape(str(exc))}")
        _record_preflight_refusal("soup.data.invalid")
        raise typer.Exit(1) from exc


def _validate_preference_dataset_if_applicable(cfg: Any, dataset: dict) -> None:
    """Reject a lossy format choice before constructing any preference trainer."""
    if cfg.task != "kto" and cfg.task not in PREFERENCE_PAIR_TASKS:
        return

    from soup_cli.data.loader import last_load_outcome

    outcome = last_load_outcome()
    try:
        validate_mlx_reward_load(cfg, outcome)
    except ValueError as exc:
        console.print(str(exc), markup=False)
        raise typer.Exit(1) from exc
    fmt = outcome.fmt or cfg.data.format

    # kto rows must be {prompt, completion, label}; auto-detection may pick a
    # different format (llava, chatml, …) which will cause KeyError: 'prompt'
    # once the trainer starts.  Catch this before any model is loaded (#2423).
    if cfg.task == "kto":
        kto_required = {"prompt", "completion", "label"}
        for split in ("train", "val"):
            rows = dataset.get(split, [])
            for index, row in enumerate(rows, 1):
                if isinstance(row, dict) and kto_required.issubset(row):
                    continue
                console.print(
                    f"[red]Invalid kto dataset:[/] {split} row {index} loaded as "
                    f"format {markup_escape(repr(fmt))} lacks prompt, completion or label. "
                    "Use data.format: kto with kto rows."
                )
                _record_preflight_refusal("soup.data.invalid")
                raise typer.Exit(1)
        return

    required = {"prompt", "chosen", "rejected"}
    for split in ("train", "val"):
        rows = dataset.get(split, [])
        for index, row in enumerate(rows, 1):
            if isinstance(row, dict) and required.issubset(row):
                continue
            console.print(
                f"[red]Invalid {cfg.task} dataset:[/] {split} row {index} loaded as "
                f"format {markup_escape(repr(fmt))} lacks prompt, chosen or rejected. "
                "Use data.format: dpo with preference-pair rows."
            )
            _record_preflight_refusal("soup.data.invalid")
            raise typer.Exit(1)
    if not dataset.get("train") and outcome.first_drop is not None:
        console.print(
            f"[red]No training rows:[/] preference data loaded as format "
            f"{markup_escape(repr(fmt))} must provide prompt, chosen and rejected. "
            "Use data.format: dpo with preference-pair rows."
        )
        _record_preflight_refusal("soup.data.empty_train")
        raise typer.Exit(1)


def _refuse_empty_train(dcfg, dataset) -> None:
    """Stop a run whose data loaded zero training rows (#1217).

    The loader drops rows its format cannot convert (one bad line must not
    abort a load), so a format mismatch loads nothing and still returns
    cleanly. Before this, ``--dry-run`` then printed "Data OK: 0 train
    samples" and "Config valid. Ready to train!", and the real run loaded the
    model before failing on an empty dataset. Names the format and the first
    drop reason, which is what the user has to change.
    """
    from rich.markup import escape

    from soup_cli.data.loader import last_load_outcome

    if _train_sample_count(dcfg, dataset) > 0:
        return
    outcome = last_load_outcome()
    fmt = outcome.fmt or dcfg.format
    message = (
        f"[red]No training rows:[/] {escape(str(dcfg.train))} loaded 0 train "
        f"samples as format {escape(repr(fmt))}."
    )
    if outcome.first_drop is not None:
        drop_fmt, index, reason, _source = outcome.first_drop
        message += (
            f"\nEvery row that failed to convert was dropped. First: row "
            f"{index} (as {escape(repr(drop_fmt))}): {escape(reason)}."
            "\nFix those rows, or set data.format to the format they are in."
        )
    else:
        message += (
            "\nNo row failed to convert: the data is empty, every row went to "
            "validation (data.val_split), or the rows were skipped for missing "
            "media files."
        )
    console.print(message)
    _record_preflight_refusal("soup.data.empty_train")
    raise typer.Exit(1)


def _refuse_over_judge_budget(cfg, dataset) -> None:
    """Refuse a ``judge_rank`` run that could exceed its judge-call budget (#2047).

    The rows are known only once the dataset is loaded, and the trainer loads
    the model before it reads them, so this runs between the two.
    """
    from rich.markup import escape

    from soup_cli.trainer.grpo_judge import check_judge_rank_budget

    try:
        check_judge_rank_budget(cfg, dataset)
    except ValueError as exc:
        console.print(f"[red]Judge budget:[/] {escape(str(exc))}")
        raise typer.Exit(1) from exc


def _build_hardware_fit_input(cfg, gpu_memory_gb=None, kbit_fp32=False):
    """Best-effort ``HardwareFitInput`` from a ``SoupConfig``.

    Returns ``None`` when the run is not statically predictable (batch_size
    ``"auto"``, unsupported quant, out-of-range dims), in which case the caller
    skips the gate rather than guess. Built by the shared
    ``hardware_fit_input_or_reason``, as ``soup profile``'s input is (#2049).
    ``gpu_memory_gb`` (GiB) resolves ``gradient_checkpointing: auto``. ``kbit_fp32`` is
    True on a CUDA card without bf16 hardware, where a 4-bit or 8-bit run keeps peft's
    fp32 embeddings, norms and head (#2609). A line is printed before the model's
    details are read from the Hub, without the offline hint used by ``soup plan`` and
    ``soup profile``: the download comes next (#2306).
    """
    from soup_cli.utils.hardware_fit import FitUnavailable

    result = _hardware_fit_input_or_reason(cfg, gpu_memory_gb=gpu_memory_gb, kbit_fp32=kbit_fp32)
    return None if isinstance(result, FitUnavailable) else result


def _hardware_fit_input_or_reason(
    cfg: SoupConfig, gpu_memory_gb: float | None = None, kbit_fp32: bool = False
) -> HardwareFitInput | FitUnavailable:
    """Build the train fit input or its reason, announcing any Hub lookup once."""
    from soup_cli.utils.hardware_fit import hardware_fit_input_or_reason
    from soup_cli.utils.model_shape import HUB_REQUEST_LINE_BEFORE_DOWNLOAD

    return hardware_fit_input_or_reason(
        cfg,
        gpu_memory_gb=gpu_memory_gb,
        on_hub_request=lambda: console.print(f"[dim]{HUB_REQUEST_LINE_BEFORE_DOWNLOAD}[/]"),
        kbit_fp32=kbit_fp32,
    )


#: How the pre-flight panel names each sharding mode it prices per card (#2300).
_SHARDING_LABELS = {
    "full_shard": "--fsdp full_shard",
    "shard_grad": "--fsdp shard_grad",
    "full_offload": "--fsdp full_offload",
    "zero2": "DeepSpeed ZeRO-2",
    "zero3": "DeepSpeed ZeRO-3",
}


def _deepspeed_zero_stage(path: str) -> int | None:
    """``zero_optimization.stage`` of the DeepSpeed config ``_resolve_deepspeed`` returned.

    ``None`` when the file cannot be read or names no integer stage: the run is then
    priced as one unsharded card, as before #2300.
    """
    try:
        with open(path, encoding="utf-8") as handle:
            config = json.load(handle)
    except (OSError, ValueError):
        return None
    zero = config.get("zero_optimization") if isinstance(config, dict) else None
    stage = zero.get("stage") if isinstance(zero, dict) else None
    if isinstance(stage, bool) or not isinstance(stage, int):
        return None
    return stage


def _preflight_sharding(
    fsdp: str | None, ds_config_path: str | None, num_gpus: int | None, nodes: int
) -> tuple[str | None, int]:
    """The sharding mode and the process count the VRAM pre-flight prices (#2300).

    The mode is the ``--fsdp`` preset, or ``zero2`` / ``zero3`` from the stage of the
    resolved DeepSpeed config (a preset's temp file or the user's JSON); ``None`` for
    anything else. The process count is ``WORLD_SIZE`` inside a launched rank, otherwise
    ``num_gpus * nodes`` as the launcher computes it, otherwise 1.
    """
    mode = None
    if fsdp:
        mode = fsdp
    elif ds_config_path:
        stage = _deepspeed_zero_stage(ds_config_path)
        mode = f"zero{stage}" if stage in (2, 3) else None

    from soup_cli.utils.launcher import is_in_distributed

    processes = 0
    if is_in_distributed():
        try:
            processes = int(os.environ.get("WORLD_SIZE", ""))
        except ValueError:
            processes = 0
    if processes < 1:
        processes = num_gpus * max(nodes, 1) if num_gpus and num_gpus > 0 else 1
    return mode, processes


@dataclasses.dataclass(frozen=True)
class _FitDecision:
    """What the pre-flight decided for a run whose estimate did not fit the card.

    ``refuse`` is the decision at ``data.max_length`` (a warning only outside the calibrated
    range, a refusal inside it); ``_realised_length_verdict`` re-decides a refusal on the
    longest row of the data and can only lift it, never add one.
    """

    inp: HardwareFitInput
    report: HardwareFitReport
    refuse: bool
    outside: tuple[str, ...]
    floor_gb: float
    floor_terms: tuple[str, ...]
    sharded: bool
    sharding: str | None
    num_processes: int
    allow_oom_attempt: bool
    # #2909: the reasons that decided the refusal (``outside`` without the distillation
    # step when the student alone does not fit), and that student's own estimate.
    deciding: tuple[str, ...] = ()
    student_required_gb: float | None = None


def _auto_fp16_pick_keeps_fp32(cfg) -> bool:
    """Whether this run's auto fp16 pick keeps peft's fp32 non-quantised weights.

    ``trainer/sft.py``'s ``_kbit_compute_dtype`` passes ``prefer_fp16=not bf16`` to
    ``kbit_compute_dtype``. On a bf16 card whose pick is fp16 (a quirk family such
    as Qwen2.5) the trainer therefore loads fp32 embeddings, norms and head, so the
    pre-flight must price them (#3044). This is called only from the train pre-flight,
    which already knows its card; callers that know no card keep their old answer.
    """
    if not getattr(getattr(cfg, "training", None), "auto_mixed_precision", False):
        return False
    try:
        import torch

        major, minor = torch.cuda.get_device_capability()
        cc = float(f"{major}.{minor}")
        from soup_cli.utils.mixed_precision import pick_mixed_precision

        return pick_mixed_precision(str(getattr(cfg, "base", "") or ""), cc) != "bf16"
    except (RuntimeError, AssertionError, OSError, TypeError, ValueError):
        return False


def _packed_lora_preflight(
    cfg,
    *,
    allow_oom_attempt: bool,
    trust_remote_code: bool = False,
    sharding: str | None = None,
) -> bool:
    """``training.packed_lora``: refuse, before anything is loaded, a run the kernels cannot take.

    Checks the machine, the model's config and the settings (``kernels/packed_lora/preflight.py``)
    and prints the plan. A run the kernels cannot take stops here with the reasons, or, under
    ``on_unsupported: stock``, says so and trains with the stock step. Memory that is not free
    right now (pinned host RAM, GPU memory) is refused unless ``--allow-oom-attempt``.

    Returns whether the kernels will run the step. The generic hardware-fit estimate prices a run
    that checkpoints its activations and builds its logits, which the kernels do neither of, so
    for a run they take the planner's estimate is the one checked against the card and the caller
    skips the generic one.
    """
    block = cfg.training.packed_lora
    if block is None or not block.enabled:
        return False
    from soup_cli.kernels.packed_lora import preflight as checks
    from soup_cli.utils.terminal import for_terminal

    result = checks.preflight(
        cfg,
        checks.read_model_config(cfg.base, trust_remote_code),
        checks.read_machine(),
        sharding=sharding,
    )
    if result.problems:
        if block.on_unsupported == "stock":
            for problem in result.problems:
                console.print(f"[yellow]Packed LoRA kernels not used:[/] {for_terminal(problem)}")
            console.print(
                "[yellow]training.packed_lora.on_unsupported is stock: training with the "
                "stock step.[/]"
            )
            return False
        for problem in result.problems:
            console.print(f"[red]Packed LoRA error:[/] {for_terminal(problem)}")
        console.print(
            "[dim]Set training.packed_lora.on_unsupported: stock to train with the stock step "
            "instead, or remove training.packed_lora.[/]"
        )
        raise typer.Exit(1)
    for problem in result.fit_problems:
        colour = "yellow" if allow_oom_attempt else "red"
        console.print(f"[{colour}]Packed LoRA error:[/] {for_terminal(problem)}")
    if result.fit_problems:
        if not allow_oom_attempt:
            console.print(
                "[dim]Free the memory, lower training.packed_lora.gpu_budget_mib or the batch "
                "size, or pass --allow-oom-attempt to try anyway.[/]"
            )
            raise typer.Exit(1)
        console.print("[yellow]--allow-oom-attempt set: launching anyway.[/]")
    if result.plan is not None:
        console.print(f"[green]Packed LoRA kernels:[/] {for_terminal(result.plan.describe())}")
    elif result.estimate_bytes:
        console.print(
            "[green]Packed LoRA kernels:[/] no GPU budget, so what fits stays resident; the "
            f"floor is about {result.estimate_bytes >> 20} MiB at {result.tokens} tokens per step"
        )
    return True


def _hardware_fit_preflight(
    cfg,
    gpu_info,
    *,
    allow_oom_attempt: bool,
    sharding: str | None = None,
    num_processes: int = 1,
    defer_refusal_to_data: bool = False,
) -> _FitDecision | None:
    """Refuse (or warn) before launch when the predicted peak VRAM won't fit.

    Skips silently for layer streaming, MLX, or unknown CUDA VRAM. Otherwise,
    an input the estimate cannot price is named in one line, informational for
    auto batch because it is chosen after the model loads. Quantization keeps
    its existing skip line (#1652). Honors the ``--allow-oom-attempt`` opt-out.

    ``sharding`` and ``num_processes`` come from ``_preflight_sharding`` (#2300). A run
    sharded across more than one process is checked against its floor per card; its
    estimate, fitted on single-card runs, is a warning as it is outside the calibrated
    range. Any other run, one process included, is priced as one unsharded card.

    ``defer_refusal_to_data`` (``soup train`` sets it): a REFUSAL of a run that pads each
    micro-batch to its longest row (``utils/realised_length.unpriceable_reason`` is
    ``None``) and would fit the card at some length is not printed; the decision is
    returned instead, for ``_realised_length_verdict`` to re-decide once the data is loaded
    and its longest row is known. Every other outcome is as without the flag: a run that
    fits returns ``None`` having read nothing, a warning is printed, and a refusal that no
    row length can lift is printed and raised at once.
    """
    # v0.72.0 — layer streaming bounds peak VRAM by ONE decoder layer, so the
    # resident prediction (full weights + optimizer + grads on the card) is the
    # wrong model entirely: it refuses exactly the runs streaming exists to
    # enable. The streaming path runs its own pre-flight instead (RAM-tier fit
    # + the plan panel in _setup_streaming_transformers).
    if getattr(cfg.training, "stream_layers", False):
        return None
    # MLX uses Apple unified memory and its own runtime allocator, so the
    # CUDA-shaped analytical VRAM predictor is skipped.  On a non-Apple host,
    # ``backend: mlx`` still skips harmlessly: ``resolve_trainer`` fails on
    # the ``mlx_lm`` import before training starts, so there is no silent
    # hazard from bypassing the gate.
    if getattr(cfg, "backend", None) == "mlx":
        return None

    total_bytes = 0
    try:
        total_bytes = int(gpu_info.get("memory_total_bytes", 0) or 0)
    except (AttributeError, TypeError, ValueError):
        return None
    if total_bytes <= 0:
        return None  # no CUDA VRAM to predict against
    from soup_cli.utils.gpu import bf16_fp16_flags
    from soup_cli.utils.hardware_fit import (
        CONFIG_QUANT_TO_FIT,
        FitUnavailable,
        hardware_fit_input_or_reason,
    )

    # The card in GiB, as trainer/sft.py reads it to resolve `auto` checkpointing. A CUDA
    # card without bf16 hardware keeps peft's fp32 embeddings, norms and head (#2609).
    # So does an auto_mixed_precision pick of fp16 on a bf16 card (#3044): resolve the
    # pick here, where the card is known, rather than in the shared builder that
    # `soup profile --config` calls without a card.
    kbit_fp32 = bf16_fp16_flags("cuda")[1] or _auto_fp16_pick_keeps_fp32(cfg)
    inp = _hardware_fit_input_or_reason(
        cfg, gpu_memory_gb=total_bytes / 1024**3, kbit_fp32=kbit_fp32
    )
    student_only = isinstance(inp, FitUnavailable) and inp.field == "training.teacher_model"
    if student_only:
        # #2909: a teacher the estimate cannot price; the student still can be, and a run
        # whose student alone does not fit the card is refused, as before the teacher was
        # priced. The first read already announced any Hub request.
        console.print(
            "[yellow]Pre-flight: the student is checked alone:[/] "
            f"{markup_escape(inp.reason)}."
        )
        inp = hardware_fit_input_or_reason(
            cfg, gpu_memory_gb=total_bytes / 1024**3, kbit_fp32=kbit_fp32, price_teacher=False
        )
    if isinstance(inp, FitUnavailable):
        quantization = str(getattr(cfg.training, "quantization", "none") or "none")
        if quantization not in CONFIG_QUANT_TO_FIT:
            # #1652: silence here read as "fits".
            console.print(
                "[yellow]Pre-flight skipped:[/] no memory model for "
                f"quantization: {quantization}"
            )
        elif not isinstance(cfg.training.batch_size, int):
            console.print(
                "[dim]Pre-flight: the fit is not checked before training: "
                f"{markup_escape(inp.reason)}.[/]"
            )
        else:
            console.print(f"[yellow]Pre-flight skipped:[/] {markup_escape(inp.reason)}.")
        return None
    from soup_cli.utils.hardware_fit import (
        DISTILLATION_STEP,
        VRAM_SAFETY_MARGIN,
        decide_hardware_fit,
        outside_calibrated_range,
        unextrapolated_floor,
    )

    report = decide_hardware_fit(inp, available_vram_gb=total_bytes / 1e9)
    receipt = active_preflight()
    # Publish only estimates that cover the full distillation step.
    if receipt is not None and not student_only:
        receipt.fit(report, VRAM_SAFETY_MARGIN)
    if report.ok:
        return None
    # The estimate is fitted on one range of runs; beyond it the same numbers are an
    # extrapolation, so they are a warning there and a refusal only inside it. The weights,
    # the CUDA context and the state of the parameters the run trains (adapters, gradients,
    # optimizer) are bytes per parameter times a count, not extrapolated, so a run whose
    # floor alone does not fit the card is refused outside the range too.
    outside = outside_calibrated_range(inp, backend=getattr(cfg, "backend", None))
    # #2300: a sharded run's floor is per card, and the estimate, fitted on one card, is
    # outside the range it was fitted on.
    sharded = sharding in _SHARDING_LABELS and num_processes > 1
    if sharded:
        outside = (*outside, f"sharded across {num_processes} processes")
    else:
        sharding, num_processes = None, 1
    floor_gb, floor_terms = unextrapolated_floor(
        cfg, inp, report.breakdown, sharding=sharding, num_processes=num_processes
    )
    floor_exceeds_card = floor_gb > report.available_vram_gb
    # #2909: a distillation step is outside the range, but the student's own estimate is
    # not, and the teacher only adds to it: a run whose student alone does not fit the card
    # is refused as it was before the teacher was priced.
    student = (
        decide_hardware_fit(
            dataclasses.replace(inp, teacher_shape=None),
            available_vram_gb=report.available_vram_gb,
        )
        if inp.teacher_shape is not None
        else None
    )
    student_over_card = student is not None and not student.ok
    deciding = (
        tuple(r for r in outside if r != DISTILLATION_STEP)
        if student_over_card
        else tuple(outside)
    )
    refuse = not allow_oom_attempt and (not deciding or floor_exceeds_card)
    decision = _FitDecision(
        inp=inp,
        report=report,
        refuse=refuse,
        outside=tuple(outside),
        floor_gb=floor_gb,
        floor_terms=tuple(floor_terms),
        sharded=sharded,
        sharding=sharding,
        num_processes=num_processes,
        allow_oom_attempt=allow_oom_attempt,
        deciding=deciding,
        student_required_gb=student.required_with_margin_gb if student_over_card else None,
    )
    if refuse and defer_refusal_to_data and _row_length_could_lift(cfg, decision):
        return decision
    _print_fit_panel(decision, report)
    if refuse:
        _record_preflight_refusal("soup.train.hardware_fit")
        raise typer.Exit(1)
    if receipt is not None:
        receipt.fit_warning()
    return None


def _row_length_could_lift(cfg, decision: _FitDecision) -> bool:
    """Whether the longest row of the data could turn this refusal into a pass.

    Only for a run priced at the longest row of its data at all
    (``realised_length.unpriceable_reason``), and only when the run would fit the card at the
    shortest length the estimate prices: a run that does not is refused as it always was,
    with no data read and no tokenizer loaded.
    """
    from soup_cli.utils.hardware_fit import _MIN_SEQ_LEN, decide_hardware_fit
    from soup_cli.utils.realised_length import unpriceable_reason

    inp = decision.inp
    remote_code = bool(getattr(getattr(inp, "shape", None), "remote_code", False))
    if unpriceable_reason(cfg, remote_code=remote_code) is not None:
        return False
    # A run already at the shortest length is not on the card at it either, so this is False.
    shortest = decide_hardware_fit(
        dataclasses.replace(inp, seq_len=_MIN_SEQ_LEN),
        available_vram_gb=decision.report.available_vram_gb,
    )
    return shortest.ok


def _print_fit_panel(
    decision: _FitDecision, report: HardwareFitReport, *, priced_note: str | None = None
) -> None:
    """The hardware-fit panel for ``report``, a warning or a refusal as ``decision`` says.

    ``report`` is the one printed: ``decision.report`` (``data.max_length``), or the same
    run priced at the longest row of its data, which ``priced_note`` then says (a dim line
    after the advice).
    """
    from soup_cli.utils.hardware_fit import CALIBRATED_RANGE, VRAM_SAFETY_MARGIN

    b = report.breakdown
    inp, outside, refuse = decision.inp, decision.outside, decision.refuse
    floor_gb, floor_terms = decision.floor_gb, decision.floor_terms
    floor_exceeds_card = floor_gb > report.available_vram_gb
    # #1631: a "quantized" run priced like an unquantized one needs a word why.
    dequantized = _HW_FIT_DEQUANTIZED_ON_LOAD.get(inp.quant)
    note = (
        f"An {dequantized} base is dequantized on load, so this estimate prices "
        "the bf16 model.\n"
        if dequantized
        else ""
    )
    if decision.sharded:
        note += (
            f"Sharded across {decision.num_processes} processes "
            f"({_SHARDING_LABELS[decision.sharding]}): "
            "the floor is per card; the other figures are for one unsharded card.\n"
        )
    # #2049: the terms the old formula did not have, shown when they count.
    extra = "".join(
        f" | {label} {value:.1f}"
        for label, value in (
            ("adapters", b.adapters_gb),
            ("logits", b.logits_gb),
            ("dequant", b.dequant_gb),
            ("optimizer step", b.optimizer_step_gb),
            ("teacher", b.teacher_gb),
            ("distillation", b.distill_gb),
            ("teacher generation", b.teacher_generation_gb),
        )
        if value >= 0.05
    )
    # What the estimate had to guess goes after the advice, so the numbers and the
    # advice keep their layout (#1631).
    footnote = (
        "".join(f"\n[dim]{markup_escape(line)}[/]" for line in b.estimate.notes)
        if b.estimate is not None
        else ""
    )
    if priced_note is not None:
        footnote = f"\n[dim]{markup_escape(priced_note)}[/]" + footnote
    if decision.allow_oom_attempt:
        tail = "[yellow]--allow-oom-attempt set: launching anyway.[/]"
    elif refuse:
        tail = (
            "Reduce batch_size / max_length, enable gradient_checkpointing or "
            "quantization, or pass [bold]--allow-oom-attempt[/] to try anyway."
        )
    else:
        tail = "[yellow]Warning only: launching anyway.[/]"
    # Where this run sits against what the estimate was fitted on.
    if outside and floor_exceeds_card:
        floor_names = f"{', '.join(floor_terms[:-1])} and {floor_terms[-1]}"
        footnote += (
            f"\n[dim]This run is outside the calibrated range ({CALIBRATED_RANGE}): "
            f"{', '.join(outside)}. Its {floor_names} alone take {floor_gb:.1f} GB, "
            "more than the card has; that part is not an extrapolation.[/]"
        )
    elif decision.deciding:
        footnote += (
            f"\n[dim]This run is outside the calibrated range ({CALIBRATED_RANGE}): "
            f"{', '.join(outside)}; the estimate may overstate the peak.[/]"
        )
    elif refuse and decision.student_required_gb is not None:
        footnote += (
            f"\n[dim]Its student alone needs {decision.student_required_gb:.1f} GB with "
            "the margin, more than the card has. That estimate is inside the calibrated "
            f"range ({CALIBRATED_RANGE}), and the teacher only adds to it; "
            "--allow-oom-attempt launches it anyway.[/]"
        )
    elif refuse:
        footnote += (
            f"\n[dim]This run is inside the calibrated range ({CALIBRATED_RANGE}); "
            "--allow-oom-attempt launches it anyway.[/]"
        )
    console.print(
        Panel(
            f"Predicted peak VRAM [bold]{report.peak_vram_gb:.1f} GB[/] "
            f"(+{int(VRAM_SAFETY_MARGIN * 100)}% margin = "
            f"{report.required_with_margin_gb:.1f} GB) exceeds "
            f"{report.available_vram_gb:.1f} GB available.\n"
            f"weights {b.weights_gb:.1f} | optim {b.optimizer_gb:.1f} | "
            f"grads {b.gradients_gb:.1f} | activations {b.activations_gb:.1f}"
            f"{extra} | overhead {b.overhead_gb:.1f} GB\n" + note + "\n" + tail + footnote,
            title=(
                "[bold red]Hardware-fit gate[/]" if refuse else "[yellow]Hardware-fit warning[/]"
            ),
            border_style="red" if refuse else "yellow",
        )
    )


def _held_back_base_identity(cfg):
    """The base revision a held-back run measures its tokenizer at, and then keeps.

    ``soup train`` binds the base to one Hub commit just before its first load
    (``run_provenance.BaseRevision``). The measurement reads the tokenizer at that same
    commit: this identity is created here, resolved on the first tokenizer load, and handed
    to the run (``_base_identity_for_run``), which would otherwise create and resolve its own
    a moment later. ``None`` under a distributed launch (rank zero resolves and broadcasts the
    identity there, and that flow is left alone): the tokenizer is then the current revision.
    A held-back run is transformers on the ``hf`` hub, which is what binding supports.
    """
    from soup_cli.utils.run_provenance import BaseRevision

    try:
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
    except ValueError:
        world_size = 1
    if world_size >= 2:
        return None
    return BaseRevision(cfg.base, binding_supported=True)


def _base_identity_for_run(base: str, binding_supported: bool, early):
    """The identity the run binds its base with: the one the measurement used, or a new one."""
    from soup_cli.utils.run_provenance import BaseRevision

    if (
        early is not None
        and early.base == base
        and early.binding_supported == binding_supported
    ):
        return early
    return BaseRevision(base, binding_supported=binding_supported)


def _realised_length_verdict(
    cfg, decision: _FitDecision, dataset, *, trust_remote_code: bool = False, identity=None
) -> None:
    """Re-decide a deferred refusal on the longest row of the loaded data.

    A micro-batch of a run that pads to its longest row holds at most ``batch_size`` rows
    of that length, so the same estimate priced at ``min(longest row, data.max_length)``
    (``utils/realised_length``) is the run's own peak where ``data.max_length`` priced rows
    nobody has. A run that fits there continues, with one line giving both numbers. One that
    still does not fit is refused as it was, with both numbers on the panel; one whose longest
    row cannot be read (no tokenizer, too many rows, ...) or reaches ``data.max_length`` gets
    the panel it always got, with the reason after the advice. The decision to refuse is the
    one made at ``data.max_length``: this can lift a refusal, never add one.
    """
    from soup_cli.utils.hardware_fit import (
        _MIN_SEQ_LEN,
        VRAM_SAFETY_MARGIN,
        decide_hardware_fit,
    )
    from soup_cli.utils.realised_length import LongestRow, longest_row_tokens

    inp, at_max = decision.inp, decision.report
    receipt = active_preflight()
    max_length = inp.seq_len
    console.print(
        "[dim]Pre-flight: the run does not fit the card at data.max_length "
        f"({max_length}); reading the longest row of the data, with the model's tokenizer "
        "from the cache or the Hub, to price it...[/]"
    )
    from soup_cli.utils.run_provenance import base_revision_scope

    with base_revision_scope(identity) if identity is not None else contextlib.nullcontext():
        measured = longest_row_tokens(
            cfg,
            dataset,
            trust_remote_code=trust_remote_code,
            remote_code=bool(getattr(getattr(inp, "shape", None), "remote_code", False)),
        )
    if isinstance(measured, LongestRow) and measured.tokens < max_length:
        priced = max(_MIN_SEQ_LEN, measured.tokens)
        at_row = decide_hardware_fit(
            dataclasses.replace(inp, seq_len=priced),
            available_vram_gb=at_max.available_vram_gb,
        )
        if receipt is not None:
            receipt.fit(at_row, VRAM_SAFETY_MARGIN)
        which = (
            f"priced at {priced} tokens, the longest row; data.max_length is {max_length}"
            if priced == measured.tokens
            else f"priced at {priced} tokens, the shortest length the estimate prices (the "
            f"longest row is {measured.tokens}); data.max_length is {max_length}"
        )
        at_max_says = (
            f"at data.max_length it would be {at_max.peak_vram_gb:.1f} GB "
            f"({at_max.required_with_margin_gb:.1f} GB with the margin)"
        )
        if at_row.ok:
            console.print(
                f"[green]Pre-flight:[/] {which} ({measured.rows:,} rows read). Predicted peak "
                f"VRAM {at_row.peak_vram_gb:.1f} GB (+{int(VRAM_SAFETY_MARGIN * 100)}% margin = "
                f"{at_row.required_with_margin_gb:.1f} GB) fits {at_row.available_vram_gb:.1f} "
                f"GB available; {at_max_says}."
            )
            return
        _print_fit_panel(
            decision, at_row, priced_note=f"Pre-flight: {which}; {at_max_says}."
        )
    else:
        if isinstance(measured, LongestRow):
            why = (
                f"the longest row reaches data.max_length ({measured.tokens} tokens), so "
                "nothing shorter is priced"
            )
        else:
            why = measured.reason
        _print_fit_panel(
            decision,
            at_max,
            priced_note=f"Pre-flight: not priced at the longest row of the data: {why}.",
        )
    _record_preflight_refusal("soup.train.hardware_fit")
    raise typer.Exit(1)


def _loads_on_unsloth(cfg) -> bool:
    """#1736 — would this config still load with ``backend: unsloth``?

    The tip that suggests the backend used to look at the backend alone, so it
    was also printed for configs the schema refuses on unsloth (a task with no
    unsloth setup, ``freeze_layers``, ``moe_lora``...). The schema is asked
    instead of a list kept here: the dumped config is validated again with the
    backend changed. Only that pass's ``ValidationError`` means no; anything
    else is a bug and must surface. A deprecation warning the dump raises again
    (#1814) is the loader's line already printed, so the probe drops it.
    """
    import warnings

    from pydantic import ValidationError

    from soup_cli.config.deprecation import SoupConfigDeprecationWarning
    from soup_cli.config.schema import SoupConfig

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SoupConfigDeprecationWarning)
            SoupConfig.model_validate({**cfg.model_dump(), "backend": "unsloth"})
    except ValidationError:
        return False
    return True


def _unsloth_tip_applies(cfg) -> bool:
    """Whether to suggest ``backend: unsloth``: only to a run on transformers,
    with unsloth installed, whose config would load with it (#1736). The
    installed check comes before the second validation, so a machine without
    unsloth validates nothing twice."""
    if cfg.backend != "transformers":
        return False
    from soup_cli.utils.unsloth import is_unsloth_available

    return is_unsloth_available() and _loads_on_unsloth(cfg)


def _apply_replay_overrides(cfg, *, replay, replay_ratio, replay_seed=None):
    """Apply the ``--replay*`` flags, then RE-VALIDATE.

    Re-validation is the point: a CLI override must clear the same
    cross-validators as YAML, or ``--replay`` on ``task='dpo'`` would slip
    past ``_validate_replay_compat``. Rebuilding the model (rather than
    mutating in place) is what re-runs them, and leaves the caller's config
    untouched.
    """
    if replay is None and replay_ratio is None and replay_seed is None:
        return cfg
    payload = cfg.model_dump()
    if replay is not None:
        payload["data"]["replay"] = replay
    if replay_ratio is not None:
        payload["data"]["replay_ratio"] = replay_ratio
    if replay_seed is not None:
        payload["data"]["replay_seed"] = replay_seed
    return type(cfg)(**payload)


def _record_run_failure(tracker: Any, run_id: str, exc: BaseException) -> None:
    """``tracker.fail_run`` that can never replace the original error with its own.

    The failure is already being raised (and, on the training path, written to a crash
    bundle); a fault while recording it is reported and swallowed.
    """
    try:
        tracker.fail_run(run_id, error=_describe_exception_for_tracker(exc))
    except Exception as record_error:
        from soup_cli.utils.terminal import for_terminal

        console.print(
            f"[dim]Could not record the failure of {for_terminal(run_id)}: "
            f"{for_terminal(type(record_error).__name__)}[/]"
        )


def _describe_exception_for_tracker(exc: BaseException) -> str:
    """Format ``exc`` for ``ExperimentTracker.fail_run``'s ``error=`` column.

    A handled setup failure (a bad ``--tracker`` value, a hub download
    error, a hub-cache path-containment refusal) exits via
    ``raise typer.Exit(...)``, sometimes chained with ``from exc`` and
    sometimes not. ``typer.Exit`` carries no message of its own, so
    formatting it directly writes ``"Exit: "`` to the row and loses the
    reason a human needs. Unwrapping to ``__cause__`` recovers it for the
    chained sites; recording ``exit_code`` covers the one site that
    raises bare, so all three read as something more useful than
    ``"Exit: "`` (#764/#767 review).

    The unwrap is gated to ``typer.Exit`` specifically — this helper also
    runs on ordinary training failures (``raise X from Y`` deep inside a
    library), where the outer exception X is the operator-facing reason
    and the inner cause Y is just the mechanism. Unwrapping unconditionally
    would discard X and keep only Y, which is less informative than before
    this fix existed — the exact regression the same review caught.
    """
    if isinstance(exc, typer.Exit):
        if exc.__cause__ is not None:
            cause = exc.__cause__
            return f"{type(cause).__name__}: {cause} (exit code {exc.exit_code})"
        return f"Exit(code={exc.exit_code})"
    return f"{type(exc).__name__}: {exc}"


@train_preflight_result
def train(
    config: str = typer.Option(
        "soup.yaml",
        "--config",
        "-c",
        help="Path to soup.yaml config file",
    ),
    name: str = typer.Option(
        None,
        "--name",
        "-n",
        help="Experiment name (auto-generated if not set)",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Validate config and data without training. Cannot be combined with --find-lr.",
    ),
    resume: str = typer.Option(
        None,
        "--resume",
        "-r",
        help="Resume from checkpoint: path to checkpoint dir ('auto' for latest); "
        "on the MLX backend, a path to a .safetensors adapter file instead. "
        f"Not supported when {RESUME_REFUSED_RUNS_HELP}",
    ),
    wandb: bool = typer.Option(
        False,
        "--wandb",
        help="Enable Weights & Biases logging",
    ),
    tensorboard: bool = typer.Option(
        False,
        "--tensorboard",
        help="Enable TensorBoard logging (logs to output_dir/runs/)",
    ),
    tracker: str = typer.Option(
        None,
        "--tracker",
        help=(
            "Experiment tracker: mlflow / swanlab / trackio (v0.43.0). "
            "Mutually exclusive with --wandb / --tensorboard."
        ),
    ),
    deepspeed: str = typer.Option(
        None,
        "--deepspeed",
        help=(
            "Enable DeepSpeed: zero2, zero3, zero2_offload, zero3_offload "
            "(stage 3 + CPU parameter offload), zero++ (ZeRO++), "
            "or path to config JSON"
        ),
    ),
    fsdp: str = typer.Option(
        None,
        "--fsdp",
        help="Enable FSDP2: full_shard, shard_grad, or full_offload",
    ),
    gpus: str = typer.Option(
        None,
        "--gpus",
        help="GPUs per node for distributed training ('auto' or integer)",
    ),
    nodes: Annotated[int, typer.Option(
        "--nodes", help="Number of machines; each must use the same --gpus count",
    )] = 1,
    node_rank: Annotated[int | None, typer.Option(
        "--node-rank", help="This machine's rank, from 0 to nodes minus 1 (default 0)",
    )] = None,
    master_addr: Annotated[str | None, typer.Option(
        "--master-addr",
        help="Rank 0 hostname or IP reachable by all nodes; required with --nodes > 1",
    )] = None,
    master_port: Annotated[int | None, typer.Option(
        "--master-port", help="Shared coordinator port for multiple nodes (default 29500)",
    )] = None,
    no_reexec: bool = typer.Option(
        False,
        "--no-reexec",
        help=(
            "Print the distributed launch command instead of launching it"
        ),
    ),
    gate: str = typer.Option(
        None,
        "--gate",
        help=(
            "Enable eval-gated training with a suite file "
            "(shortcut for training.eval_gate.enabled=true + suite=<path>)"
        ),
    ),
    push_as: str = typer.Option(
        None,
        "--push-as",
        help=(
            "Auto-push each save_steps checkpoint to HF Hub as "
            "'checkpoint-<step>' branch of the given repo (e.g. user/my-model). "
            "A repository created by this flag is private unless --push-public "
            "is given; an existing repository is used as it is and its "
            "visibility is not changed."
        ),
    ),
    push_public: bool = typer.Option(
        False,
        "--push-public",
        help=(
            "Create the --push-as repository public instead of private. "
            "Requires --push-as. It does not change the visibility of a "
            "repository that already exists."
        ),
    ),
    hf_resume: bool = typer.Option(
        False,
        "--hf-resume",
        help=(
            "Download the latest checkpoint branch from the --push-as repo "
            "and resume from it. Requires --push-as; not supported when "
            f"{RESUME_REFUSED_RUNS_HELP}."
        ),
    ),
    find_lr: bool = typer.Option(
        False,
        "--find-lr",
        help=(
            "LR range finder (v0.32.0): run a short geometric LR sweep, write "
            "a JSON report with the recommended LR, then exit without training."
        ),
    ),
    find_lr_start: float = typer.Option(
        1e-7,
        "--find-lr-start",
        help="LR range finder: starting LR (default 1e-7)",
    ),
    find_lr_end: float = typer.Option(
        1e-1,
        "--find-lr-end",
        help="LR range finder: ending LR (default 1e-1)",
    ),
    find_lr_steps: int = typer.Option(
        100,
        "--find-lr-steps",
        help="LR range finder: number of sweep steps (default 100)",
    ),
    find_lr_output: str = typer.Option(
        "lr_finder.json",
        "--find-lr-output",
        help="LR range finder: JSON report path (default ./lr_finder.json)",
    ),
    yes: bool = typer.Option(
        False,
        "--yes",
        "-y",
        help=(
            "Skip the start-training confirmation. Required when stdin is "
            "not a TTY (scripts, CI, pipes)."
        ),
    ),
    trust_remote_code: bool = typer.Option(
        False,
        "--trust-remote-code",
        help=(
            "Allow loading models that ship custom Python via auto_map. "
            "Default deny (v0.36.0). Only enable if you trust the source."
        ),
    ),
    echo_trap_tokenizer_aware: bool = typer.Option(
        False,
        "--echo-trap-tokenizer-aware",
        help=(
            "Use tokenizer-id n-grams for echo-trap scoring. Requires "
            "training.echo_trap_enabled=true on grpo/ppo."
        ),
    ),
    reward_hack_detector: str = typer.Option(
        None,
        "--reward-hack-detector",
        help=(
            "Reward-hacking detector for GRPO/PPO: info_rm | rm_ensemble. "
            "Overrides training.reward_hack_detector. (v0.71.26)"
        ),
    ),
    reward_hack_halt: bool = typer.Option(
        False,
        "--reward-hack-halt",
        help=(
            "Auto-halt training on a HACK verdict. Requires "
            "--reward-hack-detector (or training.reward_hack_detector). (v0.71.26)"
        ),
    ),
    replay: str = typer.Option(
        None, "--replay",
        help=(
            "Old dataset to interleave as continual-learning rehearsal, so "
            "training on the new task does not erase the previous one. "
            "sft/pretrain only; incompatible with packing/multipack. "
            "Overrides data.replay. (v0.71.36)"
        ),
    ),
    replay_ratio: float = typer.Option(
        None, "--replay-ratio",
        help=(
            "Fraction of the FINAL mixed train set that is replay rows "
            "(default 0.1). Overrides data.replay_ratio. (v0.71.36)"
        ),
    ),
    replay_seed: int = typer.Option(
        None, "--replay-seed",
        help=(
            "Seed for the replay sample + interleave. Overrides "
            "data.replay_seed. (v0.71.36)"
        ),
    ),
    reward_hack_mitigation: str = typer.Option(
        None,
        "--reward-hack-mitigation",
        help=(
            "Closed-loop reward-hacking mitigation mode: off | log_only | "
            "kl_control | pid_lagrangian. Requires training.reward_hack_detector "
            "on grpo/ppo. Overrides training.reward_hack_mitigation. (v0.71.26)"
        ),
    ),
    minillm_on_policy: bool = typer.Option(
        False,
        "--minillm-on-policy",
        help=(
            "Use the TRUE on-policy MiniLLM teacher-mixed rollout (v0.71.18 "
            "#257) instead of the offline distribution blend. Requires "
            "training.minillm_enabled=true on task='distill'."
        ),
    ),
    profile_run: bool = typer.Option(
        False,
        "--profile",
        help=(
            "Record a torch.profiler trace (Chrome trace JSON) during early "
            "training steps. Output: <output>/profiles/<run_id>.trace.json"
        ),
    ),
    allow_oom_attempt: bool = typer.Option(
        False,
        "--allow-oom-attempt",
        help=(
            "Bypass the analytical hardware-fit VRAM gate and launch even when "
            "the run is predicted to run out of GPU memory (opt-out)."
        ),
    ),
    diagnose_gate: str = typer.Option(
        None,
        "--diagnose-gate",
        help=(
            "After training, run `soup diagnose` against the supplied evidence "
            "JSON (or scratch evidence). Refuses to mark the run successful "
            "if any failure mode returns MAJOR (exit 2) or NOT_RUN (exit 3)."
        ),
    ),
    diagnose_gate_require_all_modes: bool = typer.Option(
        False,
        "--diagnose-gate-require-all-modes",
        help=(
            "With --diagnose-gate: a mode missing from the evidence JSON counts as "
            "NOT_RUN (exit 3) instead of a neutral OK, so the gate proves coverage."
        ),
    ),
    annex_xi: str = typer.Option(
        None,
        "--annex-xi",
        help=(
            "After training, render an EU AI Act Annex XI/XII auto-doc to the "
            "given output path (cwd-contained). Markdown body now; PDF in v0.59.1."
        ),
    ),
    repro_receipt: str = typer.Option(
        None,
        "--repro-receipt",
        help=(
            "After training, write an SR 11-7-style reproducibility receipt "
            "(seeds + kernel versions + GPU + OS) to the given path. v0.59.0."
        ),
    ),
    capture_activations: str = typer.Option(
        None,
        "--capture-activations",
        help=(
            "After training, capture residual-stream activations at the named "
            "decoder layer (e.g. model.layers.5) on --capture-prompts and write "
            "them to <output>/activations/activations.json for soup probe "
            "sae-diff / sleeper. v0.71.8 #219."
        ),
    ),
    capture_prompts: str = typer.Option(
        None,
        "--capture-prompts",
        help=(
            "JSONL (or .txt) of prompts to run for --capture-activations "
            "(one prompt per line; 'prompt'/'text' field or raw text)."
        ),
    ),
    track_energy: bool = typer.Option(
        False,
        "--track-energy",
        help=(
            "Measure the training window's energy + CO2 via codecarbon "
            "(offline; requires `pip install soup-cli\\[carbon]`). Feeds the "
            "kWh / CO2 into --annex-xi. v0.71.3."
        ),
    ),
    energy_country: str = typer.Option(
        "USA",
        "--energy-country",
        help=(
            "ISO 3166-1 alpha-3 country code for the CO2 grid-intensity "
            "estimate used by --track-energy (default USA)."
        ),
    ),
    energy_out: str = typer.Option(
        None,
        "--energy-out",
        help=(
            "Write the --track-energy measurement to this JSON file (cwd-"
            "contained) so `soup bom emit --energy <path>` can consume it. "
            "v0.71.15."
        ),
    ),
    cloud: str = typer.Option(
        None,
        "--cloud",
        help=(
            "Train on a cloud GPU instead of locally (v0.71.18 #16). Supported: "
            "modal, lambda, runpod. Renders a cloud app stub from the config "
            "(plan-only); use --cloud-submit to submit live."
        ),
    ),
    gpu: str = typer.Option(
        "a100",
        "--gpu",
        help=(
            "Cloud GPU type for --cloud. modal: t4, l4, a10g, a100, a100-80gb, "
            "l40s, h100. lambda: a10, a100, a6000, h100. runpod: a100, a40, h100, "
            "rtx3090, rtx4090. Default a100. A type another provider lists is "
            "refused with exit 2."
        ),
    ),
    cloud_submit: bool = typer.Option(
        False,
        "--cloud-submit",
        help=(
            "With --cloud, submit the rendered run live via the cloud's SDK or API "
            "(gated on respective provider token/API key). Default is plan-only "
            "(render + print the command). Lambda requires a registered SSH key."
        ),
    ),
    result_json: Annotated[
        bool,
        typer.Option("--result-json", help="Emit a machine-readable dry-run result (preview)."),
    ] = False,
):
    """Start training from a soup.yaml config."""
    from soup_cli.utils.launcher import validate_multi_node_options

    receipt = active_preflight()
    # Refused before every other path (--cloud, --find-lr, --dry-run, the config
    # load): a visibility switch for a repository that is never created would
    # otherwise be dropped without a word.
    if push_public and not push_as:
        console.print(
            "[red]--push-public requires --push-as <repo>:[/] it sets the "
            "visibility of the repository --push-as creates, so it does nothing "
            "without it."
        )
        raise typer.Exit(1)

    try:
        validate_multi_node_options(nodes, node_rank, master_addr, master_port)
        if nodes > 1:
            if not gpus:
                raise ValueError("--nodes > 1 requires --gpus (GPUs per node)")
            if cloud or find_lr:
                raise ValueError("--nodes > 1 cannot be combined with --cloud or --find-lr")
    except ValueError as exc:
        message = str(exc)
        for field, flag in (
            ("num_machines", "--nodes"), ("machine_rank", "--node-rank"),
            ("main_process_ip", "--master-addr"), ("main_process_port", "--master-port"),
        ):
            message = message.replace(field, flag)
        console.print(f"[red]Invalid distributed launch:[/] {markup_escape(message)}")
        raise typer.Exit(1) from exc

    from soup_cli.utils.terminal import for_terminal, terminal_text

    config_path = Path(config)
    if not config_path.exists():
        console.print(terminal_text(f"Config not found: {config_path}", "red"))
        console.print("Run [bold]soup init[/] to create one.")
        if receipt is not None:
            receipt.refuse("soup.config.missing")
        raise typer.Exit(1)

    # --- LR range finder fast path ---
    if find_lr:
        if dry_run:
            # #3270: the sweep below trains the model, which a dry run promises not to do.
            console.print(
                "[red]--dry-run cannot be combined with --find-lr:[/] "
                "--find-lr runs a live learning-rate sweep. Drop --find-lr to validate "
                "the config and data, or drop --dry-run to run the sweep."
            )
            raise typer.Exit(2)
        if cloud:
            _refuse_cloud_flags(["--find-lr"])

        from soup_cli.utils.lr_finder import (
            LrSweepUnavailableError,
            SweepTooShortError,
            compute_lr_schedule,
            save_lr_finder_report,
        )

        try:
            schedule = compute_lr_schedule(
                start_lr=find_lr_start,
                end_lr=find_lr_end,
                num_steps=find_lr_steps,
            )
        except ValueError as exc:
            console.print(f"[red]Invalid --find-lr range:[/] {exc}")
            raise typer.Exit(1) from exc
        # v0.33.0 #56: live LR-sweep training loop. #1203: when it cannot run, the
        # command refuses rather than writing a curve nobody measured.
        # #1189: the sweep returns the LRs it actually ran, which can be fewer than
        # --find-lr-steps (a short dataset, or a loss that went non-finite).
        try:
            lrs, losses_for_report = _run_live_lr_sweep(
                config_path, schedule, trust_remote_code=trust_remote_code,
            )
        except (SweepTooShortError, LrSweepUnavailableError) as exc:
            # The refusal can quote the config path and text from the file.
            console.print(f"[red]{for_terminal(str(exc))}[/]")
            raise typer.Exit(1) from exc
        try:
            save_lr_finder_report(lrs, losses_for_report, find_lr_output)
        except ValueError as exc:
            console.print(f"[red]Invalid --find-lr-output:[/] {exc}")
            raise typer.Exit(1) from exc
        console.print(f"[green]LR finder report written to:[/] {find_lr_output}")
        raise typer.Exit(0)

    # Observe the launching directory before data/model setup can write artifacts.
    # The config file's directory and Soup's installation may be other repositories.
    from soup_cli.utils.code_revision import CodeRevision, capture_code_revision

    code_revision = capture_code_revision() if not dry_run else CodeRevision()

    # Load & validate config
    console.print(terminal_text(f"Loading config from {config_path}...", "dim"))
    try:
        cfg = load_config(
            config_path,
            training_overrides=(
                {"minillm_on_policy": True} if minillm_on_policy else None
            ),
        )
    except FileNotFoundError as exc:
        if receipt is not None:
            receipt.refuse("soup.config.missing", exc)
        raise
    except SystemExit as exc:
        if receipt is not None and exc.code == 1:
            receipt.refuse("soup.config.invalid", exc)
        raise

    # Preserve default provenance before runtime overrides assign config values.
    default_quantization = (
        cfg.training.quantization if "quantization" not in cfg.training.model_fields_set else None
    )
    default_lora_values = {
        field: getattr(cfg.training.lora, field)
        for field in ("r", "alpha")
        if field not in cfg.training.lora.model_fields_set
    }

    if cfg.backend == "mlx" and cfg.task == "embedding":
        for flag, requested in (
            ("--resume", resume), ("--hf-resume", hf_resume), ("--push-as", push_as),
            ("--gate", gate), ("--diagnose-gate", diagnose_gate),
            ("--capture-activations", capture_activations),
            ("--capture-prompts", capture_prompts), ("--profile", profile_run),
            ("--trust-remote-code", trust_remote_code),
            ("--wandb", wandb), ("--tensorboard", tensorboard), ("--tracker", tracker),
            ("--deepspeed", deepspeed), ("--fsdp", fsdp), ("--gpus", gpus),
            ("--cloud", cloud), ("--cloud-submit", cloud_submit),
        ):
            if requested:
                message = _resume_refusal(cfg, flag) if flag in ("--resume", "--hf-resume") else (
                    f"MLX embedding does not support {flag}. Use the native encode API."
                )
                console.print(f"[red]{message}[/]")
                raise typer.Exit(1)

    # #2003: resume outranks every incompatible language-model operation.
    if cfg.task == "reward_model" and cfg.backend == "mlx":
        for flag, enabled in (("--resume", resume), ("--hf-resume", hf_resume)):
            if enabled:
                console.print(_resume_refusal(cfg, flag), markup=False)
                raise typer.Exit(1)
        for flag, enabled in (
            ("--push-as", push_as), ("--gate", gate),
            ("--diagnose-gate", diagnose_gate), ("--capture-activations", capture_activations),
        ):
            if enabled:
                console.print(
                    f"MLX reward_model does not support {flag}. Remove {flag}; "
                    "use load_reward_scorer/score_completions for scoring.", markup=False,
                )
                raise typer.Exit(1)

    # --- v0.71.36 replay passthrough ---
    try:
        cfg = _apply_replay_overrides(
            cfg,
            replay=replay,
            replay_ratio=replay_ratio,
            replay_seed=replay_seed,
        )
    except Exception as exc:  # noqa: BLE001 — pydantic ValidationError et al.
        console.print(f"[red]{markup_escape(str(exc))}[/]")
        if receipt is not None:
            receipt.refuse("soup.config.invalid", exc)
        raise typer.Exit(code=2) from exc

    def show_destinations() -> None:
        from soup_cli.utils.run_destinations import describe_run_destinations

        destination_config = cfg.model_dump()
        if cloud and name and not destination_config.get("experiment_name"):
            destination_config["experiment_name"] = name
        data_paths, output_path, judge_hosts = describe_run_destinations(
            destination_config, gate=gate,
        )
        for data_path in data_paths:
            console.print(f"Training data: {for_terminal(data_path, single_line=True)}")
        console.print(f"Output: {for_terminal(output_path, single_line=True)}")
        for host in judge_hosts:
            console.print(f"Judge host: {for_terminal(host, single_line=True)}")

    if cloud:
        show_destinations()

    if receipt is not None:
        receipt.config(cfg)
        if cfg.training.parallelism == "pipeline" or cfg.training.use_fsdp2_compile:
            console.print(
                "[red]Train result JSON requires single-process settings.[/] "
                "Disable pipeline parallelism and FSDP2 compilation for this preview."
            )
            receipt.refuse("soup.train.preflight_unsupported")
            raise typer.Exit(2)
        if cfg.training.hub != "hf":
            console.print(
                "[red]Train result JSON cannot size models from this configured Hub.[/] "
                "Use an HF-backed configuration or the ordinary dry run."
            )
            receipt.refuse("soup.train.preflight_unsupported")
            raise typer.Exit(2)

    # #3704: ReLoRA + --hf-resume still refuses — a Hub checkpoint carries no
    # training-state bundle in this slice. --resume is decided after the
    # checkpoint resolves below, where the bundle can be checked.
    if cfg.training.relora_steps is not None and hf_resume:
        console.print(
            "[red]ReLoRA runs cannot resume from HF Hub checkpoints.[/] "
            "Resume from a local ReLoRA training-state checkpoint with --resume, "
            "or remove training.relora_steps."
        )
        raise typer.Exit(1)

    # An unregistered data.chat_template name raises KeyError in the trainer,
    # after the model has loaded. Check it before anything is downloaded.
    from soup_cli.data.chat_templates import resolve_chat_template

    try:
        resolve_chat_template(cfg.data.chat_template)
    except KeyError as exc:
        console.print(f"[red]Invalid data.chat_template:[/] {for_terminal(exc.args[0])}")
        if receipt is not None:
            receipt.refuse("soup.config.invalid", exc)
        raise typer.Exit(1) from exc

    # v0.72.3 — --resume / --hf-resume now work with layer streaming. v0.72.0-.2
    # refused them because a streamed model's `named_parameters()` carry an
    # `.inner.` segment that `load_state_dict` narrows away, so PEFT matched
    # NOTHING and silently continued with a freshly initialised adapter (measured:
    # 0 of 12 tensors, and a resumed loss curve byte-identical to a from-scratch
    # one). `StreamedDecoderLayer` now redirects canonical keys at load time,
    # mirroring the v0.72.1 save-side delegation.

    # --- RA-DIT generator-stage auto-link (v0.71.10 #200) ---
    # When a generator stage has no retriever model set, splice in the latest
    # RA-DIT retriever output from the Registry. A manual value always wins.
    if getattr(cfg.training, "ra_dit_stage", None) == "generator":
        if receipt is not None and cfg.training.ra_dit_retriever_model is None:
            console.print(
                "[red]Train result JSON requires an explicit RA-DIT retriever.[/] "
                "Set training.ra_dit_retriever_model before the dry run."
            )
            receipt.refuse("soup.train.preflight_unsupported")
            raise typer.Exit(2)
        from soup_cli.utils.ra_dit_run import autolink_generator_retriever

        advisory = autolink_generator_retriever(cfg)
        if advisory:
            # `advisory` embeds a Registry-derived `output` path — escape it
            # before printing into the Rich-markup console (security MEDIUM).
            console.print(f"[yellow]RA-DIT:[/] {markup_escape(advisory)}")

    # --- Echo-trap tokenizer-aware shortcut ---
    if echo_trap_tokenizer_aware:
        if not cfg.training.echo_trap_enabled:
            console.print(
                "[red]--echo-trap-tokenizer-aware requires "
                "training.echo_trap_enabled=true[/]"
            )
            raise typer.Exit(1)
        cfg.training.echo_trap_tokenizer_aware = True
        console.print("[green]Echo-trap tokenizer-aware scoring enabled[/]")

    # --- Reward-hack detector / halt shortcut (v0.71.26) ---
    if reward_hack_detector is not None:
        if reward_hack_detector not in ("info_rm", "rm_ensemble"):
            console.print(
                "[red]--reward-hack-detector must be info_rm or rm_ensemble[/]"
            )
            raise typer.Exit(1)
        cfg.training.reward_hack_detector = reward_hack_detector
        console.print(f"[green]Reward-hack detector:[/] {reward_hack_detector}")
    if reward_hack_halt:
        if cfg.training.reward_hack_detector is None:
            console.print(
                "[red]--reward-hack-halt requires --reward-hack-detector "
                "(or training.reward_hack_detector)[/]"
            )
            raise typer.Exit(1)
        cfg.training.reward_hack_halt = True
        console.print("[green]Reward-hack auto-halt enabled[/]")

    # --- Reward-hack mitigation shortcut (v0.71.26) ---
    if reward_hack_mitigation is not None:
        valid_modes = ("off", "log_only", "kl_control", "pid_lagrangian")
        if reward_hack_mitigation not in valid_modes:
            console.print(
                "[red]--reward-hack-mitigation must be one of "
                f"{', '.join(valid_modes)}[/]"
            )
            raise typer.Exit(1)
        if (
            reward_hack_mitigation != "off"
            and cfg.training.reward_hack_detector is None
        ):
            console.print(
                "[red]--reward-hack-mitigation requires "
                "training.reward_hack_detector to be set (the signal source)[/]"
            )
            raise typer.Exit(1)
        cfg.training.reward_hack_mitigation = reward_hack_mitigation
        console.print(
            f"[green]Reward-hack mitigation:[/] {reward_hack_mitigation}"
        )

    # --- MiniLLM on-policy rollout shortcut (v0.71.18 #257) ---
    # Applied at config load time via load_config(training_overrides=).
    if minillm_on_policy:
        console.print("[green]MiniLLM on-policy rollout enabled[/]")

    # --- Cloud GPU training (v0.71.18 #16, v0.71.22 #264) ---
    if cloud:
        from soup_cli import __version__ as _soup_version

        cloud = cloud.lower()
        if cloud == "runpod":
            from soup_cli.cloud import runpod as cloud_mod
        elif cloud == "modal":
            from soup_cli.cloud import modal as cloud_mod
        elif cloud == "lambda":
            from soup_cli.cloud import lambda_labs as cloud_mod
        else:
            console.print(
                f"[red]Invalid --cloud:[/] {markup_escape(cloud)}. "
                "Supported: modal, lambda, runpod."
            )
            raise typer.Exit(2)

        try:
            cloud_mod.validate_cloud(cloud)
            cloud_mod.validate_gpu(gpu)
        except ValueError as exc:
            console.print(
                f"[red]Invalid --cloud / --gpu:[/] {markup_escape(str(exc))}"
            )
            raise typer.Exit(2) from exc
        if cloud_submit and dry_run:
            console.print(
                "[red]--dry-run cannot be combined with --cloud-submit:[/] "
                "drop --cloud-submit to preview the plan."
            )
            raise typer.Exit(2)

        # #1430 and #1884: these CLI options cannot act on the remote command.
        dropped = [
            flag
            for flag, on in (
                ("--push-as", push_as),
                ("--gate", gate),
                ("--resume", resume is not None),
                ("--hf-resume", hf_resume),
                ("--wandb", wandb),
                ("--tensorboard", tensorboard),
                ("--tracker", tracker is not None),
                ("--deepspeed", deepspeed is not None),
                ("--fsdp", fsdp is not None),
                ("--gpus", gpus is not None),
                ("--trust-remote-code", trust_remote_code),
                ("--profile", profile_run),
                ("--allow-oom-attempt", allow_oom_attempt),
                ("--diagnose-gate", diagnose_gate is not None),
                ("--diagnose-gate-require-all-modes", diagnose_gate_require_all_modes),
                ("--annex-xi", annex_xi is not None),
                ("--repro-receipt", repro_receipt is not None),
                ("--capture-activations", capture_activations is not None),
                ("--track-energy", track_energy),
                ("--energy-out", energy_out is not None),
            )
            if on
        ]
        if dropped:
            _refuse_cloud_flags(dropped)
        try:
            # #1430: the stub carries the *effective* config — the loaded object
            # with every override above already applied — because embedding the
            # file's text loses them. Refuse inputs the stub cannot carry while
            # this is still free: a paid boot cannot fix a missing data file.
            import yaml

            from soup_cli.cloud._local_inputs import prepare_local_train_inputs
            from soup_cli.cloud._shipped import refuse_unshipped_inputs
            from soup_cli.config.loader import load_config_from_string

            if name and not cfg.experiment_name:
                cfg.experiment_name = name

            local_train_inputs = prepare_local_train_inputs(cfg)

            if cloud == "runpod" and local_train_inputs:
                raise ValueError(
                    "--cloud runpod does not ship local data.train files; "
                    "use a Hub dataset id or --cloud lambda|modal"
                )

            refuse_unshipped_inputs(cfg)

            effective_yaml = yaml.safe_dump(
                cfg.model_dump(mode="json"), sort_keys=False, allow_unicode=True,
            )

            # The overrides above are assigned after the load and the models do not
            # validate on assignment, so no validator has seen this config. The
            # remote `soup train` loads the text through all of them: do it here,
            # before a stub exists, rather than after the paid boot.
            try:
                load_config_from_string(effective_yaml)
            except ValueError as exc:
                raise ValueError(
                    "the effective config (the file with the command-line overrides "
                    f"applied) would be refused on the remote machine: {exc}"
                ) from exc


            # We call the generic-shaped plan function dynamically
            plan_func = getattr(cloud_mod, f"plan_{cloud}_run", None)
            if plan_func is None:
                raise ValueError(f"cloud backend {cloud!r} has no plan function")

            plan_kwargs = {
                "gpu": gpu,
                "output_dir": cfg.output,
                "soup_version": _soup_version,
                "config_yaml": effective_yaml,
            }

            if cloud in {"lambda", "modal"}:
                plan_kwargs["local_train_inputs"] = local_train_inputs

            plan = plan_func(
                str(config_path),
                **plan_kwargs,
            )
            stub_realpath = cloud_mod.write_stub(plan)
        except (ValueError, TypeError) as exc:
            console.print(f"[red]Cloud plan failed:[/] {markup_escape(str(exc))}")
            raise typer.Exit(2) from exc

        from soup_cli.utils.terminal import for_terminal as _plan_text

        input_summary = (
            "\n".join(
                f"  {_plan_text(item.remote_path, single_line=True)} — "
                f"{item.size_bytes:,} bytes"
                for item in plan.local_train_inputs
            )
            or "  None"
        )

        console.print(
            Panel(
                f"Cloud:    [bold]{markup_escape(cloud)}[/]\n"
                f"GPU:      [bold]{markup_escape(plan.gpu)}[/]\n"
                f"Stub:     [bold]{markup_escape(os.path.relpath(stub_realpath))}[/]\n"
                f"Output:   [bold]{_plan_text(plan.output_dir, single_line=True)}[/]\n"
                f"Inputs:\n{input_summary}\n\n"
                f"[bold]Run:[/] {_plan_text(plan.run_command)}",
                title=f"[bold green]soup train --cloud {markup_escape(cloud)}[/]",
            )
        )

        if cloud_submit:
            try:
                submit_func = getattr(cloud_mod, f"submit_{cloud}_run", None)
                if submit_func is None:
                    raise RuntimeError(f"cloud backend {cloud!r} has no submit function")
                rc = submit_func(plan)
            except RuntimeError as exc:
                console.print(
                    f"[yellow]{cloud.title()} submit unavailable:[/] "
                    f"{markup_escape(str(exc))}"
                )
                raise typer.Exit(1) from exc
            raise typer.Exit(rc)
        console.print(
            f"[yellow]Note:[/] plan-only. Authenticate with {cloud}, then run the "
            "command above (or re-run with --cloud-submit)."
        )
        raise typer.Exit(0)

    # --- Layer streaming is single-process (#2585) ---
    # The earliest point that knows WORLD_SIZE: after the config is loaded and the cloud
    # hand-off (which runs elsewhere), before the dataset, the Hub resume pull, the run
    # record and any model work. The trainer setup repeats the check for callers that
    # never come through this command. Not a config validator: other commands load the
    # same config in shells where a launcher variable may be left over.
    if getattr(cfg.training, "stream_layers", False):
        from soup_cli.trainer.stream_setup import refuse_if_distributed_launch

        try:
            refuse_if_distributed_launch()
        except ValueError as exc:
            console.print(f"[red]{markup_escape(str(exc))}[/]")
            raise typer.Exit(1) from exc

    # --- --push-as / --hf-resume validation ---
    if push_as:
        from soup_cli.utils.hf import validate_repo_id

        try:
            validate_repo_id(push_as)
        except ValueError as exc:
            console.print(f"[red]Invalid --push-as repo id:[/] {exc}")
            raise typer.Exit(1) from exc
    if hf_resume and not push_as:
        console.print("[red]--hf-resume requires --push-as <repo>[/]")
        raise typer.Exit(1)
    if diagnose_gate_require_all_modes and not diagnose_gate:
        console.print("[red]--diagnose-gate-require-all-modes requires --diagnose-gate[/]")
        raise typer.Exit(1)
    hf_refusal = _resume_refusal(cfg, "--hf-resume") if hf_resume else None
    if hf_refusal:
        console.print(f"[red]{hf_refusal}[/]")
        raise typer.Exit(1)

    # --- Eval-gate shortcut: --gate <path> sets training.eval_gate ---
    if gate:
        from soup_cli.config.eval_gate_support import eval_gate_refusal
        from soup_cli.config.loader import print_config_refusal
        from soup_cli.config.schema import EvalGateConfig
        from soup_cli.eval.gate import load_suite

        refusal = eval_gate_refusal(task=cfg.task, backend=cfg.backend)
        if refusal is not None:
            # The lines the same gate gets when it is set in the config file.
            print_config_refusal(refusal)
            raise typer.Exit(1)

        try:
            # Validate the suite path up-front (path containment + parse).
            load_suite(gate)
        except (FileNotFoundError, ValueError) as exc:
            console.print(f"[red]Invalid --gate suite: {for_terminal(str(exc))}[/]")
            raise typer.Exit(1) from exc
        cfg.training.eval_gate = EvalGateConfig(enabled=True, suite=gate)
        console.print(f"[green]Eval gate enabled[/] with suite: {gate}")
    else:
        _preflight_config_eval_gate(cfg)

    show_destinations()

    # Honesty guard: these staged flags are accepted but not enforced mid-training in
    # this build. Their tuning knobs, forgetting_threshold included (#1814), are
    # reported by the loader with refusal dates, so only the active flags are
    # reported here.
    _unwired_gates = _nondefault_unwired_training_settings(cfg.training)
    if _unwired_gates:
        console.print(
            "[yellow]Note:[/] "
            + ", ".join(_unwired_gates)
            + " are set but not enforced during training in this build. "
            "Use [bold]--gate <suite.yaml>[/] for a live eval gate, or run "
            "[bold]soup eval[/] / [bold]soup diagnose[/] after training."
        )

    # --- Resolve resume checkpoint (fail fast before heavy operations) ---
    resume_from = _resolve_resume_or_exit(resume, cfg)

    # #3704: a ReLoRA run may resume, but only from a ReLoRA training-state
    # checkpoint whose manifest matches this run's policy. An adapter-only
    # checkpoint still refuses: it cannot represent the merged base or the
    # callback's re-warmup state. (`_resolve_resume_or_exit` above already
    # exits when the checkpoint cannot be found, so `resume_from` is a path
    # by the time this gate runs.)
    if (
        cfg.training.relora_steps is not None
        and resume is not None
        and resume_from is not None
    ):
        refusal = _relora_resume_refusal(cfg, resume_from)
        if refusal is not None:
            console.print(f"[red]{refusal}[/]")
            raise typer.Exit(1)
        console.print(
            "[green]Resuming ReLoRA run from training-state checkpoint:[/] "
            f"{resume_from}"
        )

    from soup_cli.utils.training_output import training_output_dir

    run_output_dir = training_output_dir(
        cfg.output,
        cfg.experiment_name,
        backend=cfg.backend,
        task=cfg.task,
    )

    # --- HF auto-resume: pull latest checkpoint branch into output dir ---
    if hf_resume and push_as and resume_from is None:
        from soup_cli.monitoring.hf_push import prepare_hf_resume
        from soup_cli.utils.hf import resolve_endpoint, resolve_token

        try:
            hf_endpoint = resolve_endpoint()
        except ValueError as exc:
            console.print(f"[red]--hf-resume: {exc}[/]")
            raise typer.Exit(1) from exc
        hf_token = resolve_token()
        if hf_token is None:
            console.print(
                "[yellow]--hf-resume: no HF token available; skipping auto-resume[/]"
            )
        else:
            local_ckpt = prepare_hf_resume(
                repo_id=push_as,
                output_dir=run_output_dir,
                token=hf_token,
                endpoint=hf_endpoint,
            )
            if local_ckpt:
                resume_from = local_ckpt
                console.print(f"[green]Resumed from HF:[/] {local_ckpt}")
            else:
                console.print(
                    "[yellow]--hf-resume: no checkpoint branch found; starting fresh[/]"
                )

    # --- Validate logging flags ---
    if wandb and tensorboard:
        console.print(
            "[red]Cannot use --wandb and --tensorboard together. Pick one.[/]"
        )
        raise typer.Exit(1)

    # --- TensorBoard setup ---
    if tensorboard:
        try:
            import tensorboard  # noqa: F401

            console.print("[green]TensorBoard logging enabled[/]")
        except ImportError:
            console.print(
                "[red]TensorBoard not installed.[/]\n"
                "Run: [bold]pip install tensorboard[/]"
            )
            raise typer.Exit(1)

    # --- W&B setup (fail fast if wandb not installed) ---
    if wandb:
        try:
            import wandb as _wandb  # noqa: F401

            console.print("[green]W&B logging enabled[/]")
        except ImportError:
            console.print(
                "[red]wandb not installed.[/]\n"
                "Run: [bold]pip install \"soup-cli\\[wandb]\"[/]"
            )
            raise typer.Exit(1)
        except Exception as wandb_err:
            console.print(
                f"[red]wandb import error:[/] {wandb_err}\n"
                "Try: [bold]pip install 'wandb>=0.15.0,<0.18.0'[/]"
            )
            raise typer.Exit(1)

    # --- DeepSpeed setup ---
    # A bad name or path fails here, before any hardware work. The config itself
    # is written after detect_device below, once the trainer's precision can be
    # read without creating the CUDA context early (#2149, #2266).
    ds_config_path = None
    if deepspeed:
        _check_deepspeed_arg(deepspeed)

    # --- FSDP2 setup ---
    fsdp_kwargs = None
    if fsdp:
        from soup_cli.utils.fsdp import FSDP_CONFIGS, get_fsdp_training_args

        if fsdp not in FSDP_CONFIGS:
            console.print(
                f"[red]Invalid FSDP preset: {fsdp}[/]\n"
                f"Options: {', '.join(FSDP_CONFIGS.keys())}"
            )
            raise typer.Exit(1)
        fsdp_kwargs = get_fsdp_training_args(fsdp)
        console.print(f"[green]FSDP2 enabled:[/] {fsdp}")

    # #350 — BNB's default uint8 quant storage is not merely slow under FSDP:
    # FSDP cannot flatten it. Resolve storage to the exact BNB compute dtype
    # before any trainer builds its BitsAndBytesConfig. This updates the
    # effective config shared by every wrapper and the reproducibility receipt.
    from soup_cli.utils.quant_menu import resolve_fsdp_qlora_quant_storage

    original_quant_storage = cfg.training.bnb_4bit_quant_storage
    resolved_training = resolve_fsdp_qlora_quant_storage(
        cfg.training,
        fsdp=bool(fsdp),
    )
    if resolved_training is not cfg.training:
        cfg = cfg.model_copy(update={"training": resolved_training})
        action = "selected" if original_quant_storage is None else "overrode"
        console.print(
            f"[green]FSDP QLoRA:[/] {action} bnb_4bit_quant_storage="
            f"{resolved_training.bnb_4bit_quant_storage} to match compute dtype"
        )

    # --- v0.38.0 Quant Menu × multi-GPU compatibility check ---
    from soup_cli.utils.quant_menu import check_quant_distributed_compat

    quant_problems = check_quant_distributed_compat(
        quantization=cfg.training.quantization,
        deepspeed=deepspeed,
        fsdp=bool(fsdp),
        bnb_4bit_quant_storage=cfg.training.bnb_4bit_quant_storage,
    )
    if quant_problems:
        hard = [p for p in quant_problems if not p.lower().startswith("warning")]
        warn = [p for p in quant_problems if p.lower().startswith("warning")]
        for problem in hard:
            console.print(f"[red]Quant compat:[/] {problem}")
        for problem in warn:
            console.print(f"[yellow]{problem}[/]")
        if hard:
            raise typer.Exit(1)

    # --- Multi-GPU topology + --gpus resolution ---
    num_gpus = None
    if gpus:
        from soup_cli.utils.topology import detect_topology, resolve_num_gpus

        try:
            num_gpus = resolve_num_gpus(gpus)
        except ValueError as exc:
            console.print(f"[red]Invalid --gpus:[/] {exc}")
            raise typer.Exit(1) from exc
        topo = detect_topology()
        if num_gpus is not None and num_gpus < 1:
            if nodes > 1:
                console.print("[red]Multi-node training requires at least one GPU per node.[/]")
                raise typer.Exit(1)
            # --gpus auto on CPU / no-CUDA box — explicit, not silent.
            console.print(
                "[yellow]--gpus auto detected 0 GPUs; continuing as a "
                "single-process CPU run.[/]"
            )
        elif num_gpus is not None and num_gpus * nodes > 1:
            from soup_cli.utils.launcher import (
                build_accelerate_argv,
                build_train_reexec_argv,
                collect_reexec_passthrough,
                format_advice,
                hint_argv_from_reexec,
                is_in_distributed,
                run_launcher,
            )

            num_processes = num_gpus * nodes
            if not is_in_distributed():
                # #2239: ask the start-training confirmation once in the
                # launching process before spawning N ranks that would all read
                # from the same terminal, and pass --yes to the launched ranks
                # so they skip asking again.
                will_reexec = not dry_run and not no_reexec
                if will_reexec and not yes:
                    _confirm_start_training()

                # v0.33.0 #37 — auto-reexec under accelerate launch unless
                # --no-reexec was passed. On POSIX the accelerate process
                # replaces this one (os.execvp): no leftover PID tree, stdio
                # passes through unchanged. Windows cannot do that, so there
                # this process waits for the launcher (see run_launcher).
                # #372 — one argv builder for both the re-exec and the printed
                # hint, so they cannot drift. collect_reexec_passthrough is the
                # only list of "flags the user typed" that survive a launch.
                script_args = build_train_reexec_argv(
                    config,
                    collect_reexec_passthrough(
                        name=name,
                        fsdp=fsdp,
                        deepspeed=deepspeed,
                        resume=resume,
                        wandb=wandb,
                        tensorboard=tensorboard,
                        echo_trap_tokenizer_aware=echo_trap_tokenizer_aware,
                        reward_hack_detector=reward_hack_detector,
                        reward_hack_halt=reward_hack_halt,
                        reward_hack_mitigation=reward_hack_mitigation,
                        gate=gate,
                        push_as=push_as,
                        push_public=push_public,
                        hf_resume=hf_resume,
                        trust_remote_code=trust_remote_code,
                        tracker=tracker,
                        diagnose_gate=diagnose_gate,
                        diagnose_gate_require_all_modes=diagnose_gate_require_all_modes,
                        annex_xi=annex_xi,
                        repro_receipt=repro_receipt,
                        profile_run=profile_run,
                        allow_oom_attempt=allow_oom_attempt,
                        track_energy=track_energy,
                        energy_country=energy_country,
                        energy_out=energy_out,
                        yes=yes or will_reexec,
                        minillm_on_policy=minillm_on_policy,
                        capture_activations=capture_activations,
                        capture_prompts=capture_prompts,
                        replay=replay,
                        replay_ratio=replay_ratio,
                        replay_seed=replay_seed,
                    ),
                )
                if nodes > 1:
                    console.print(
                        "[dim]Multi-node NCCL default: NCCL_IB_DISABLE=0. "
                        "Set NCCL_IB_DISABLE=1 for TCP-only networks. "
                        "Existing environment settings are preserved.[/]"
                    )
                if (dry_run and nodes > 1) or (no_reexec and not dry_run):
                    # Multi-node advice is the executable module-form argv,
                    # exactly as passed to execvp, including the child guard.
                    hint_args = script_args if nodes > 1 else hint_argv_from_reexec(script_args)
                    console.print(
                        Panel(
                            markup_escape(format_advice(
                                num_processes, hint_args, num_machines=nodes,
                                machine_rank=node_rank, main_process_ip=master_addr,
                                main_process_port=master_port,
                            )),
                            title="[yellow]Multi-GPU launch required[/]",
                        )
                    )
                    console.print(
                        f"[dim]Detected topology: {topo['gpu_count']} GPUs, "
                        f"{topo['interconnect']}[/]"
                    )
                    if not dry_run:
                        raise typer.Exit(1)

                if dry_run:
                    console.print(
                        f"[dim]--dry-run: skipping accelerate re-exec "
                        f"({num_processes} GPUs, {topo['interconnect']}).[/]"
                    )
                else:
                    argv = build_accelerate_argv(
                        num_processes=num_processes, script_args=script_args,
                        num_machines=nodes, machine_rank=node_rank,
                        main_process_ip=master_addr, main_process_port=master_port,
                    )
                    if nodes > 1:
                        from soup_cli.utils.topology import suggest_nccl_env

                        for key, val in suggest_nccl_env(
                            gpu_count=num_gpus, interconnect=topo["interconnect"],
                            num_machines=nodes,
                        ).items():
                            os.environ.setdefault(key, val)
                    console.print(
                        f"[green]Auto-reexec under accelerate "
                        f"({num_processes} GPUs, {topo['interconnect']})[/]"
                    )
                    console.print(f"[dim]argv: {markup_escape(' '.join(argv))}[/]")
                    # The launcher takes over; the child carries --no-reexec. On
                    # POSIX run_launcher execs and never returns. On Windows,
                    # where exec would return 0 at once and leave the launcher
                    # running, it waits and returns the launcher's exit code.
                    try:
                        launcher_code = run_launcher(argv)
                    except OSError as exc:
                        console.print(
                            f"[red]accelerate launch failed:[/] {markup_escape(str(exc))}\n"
                            "Use [bold]--no-reexec[/] to print the launch command."
                        )
                        raise typer.Exit(1) from exc
                    raise typer.Exit(launcher_code)
            elif not dry_run:
                # Already a launched rank — announce + apply NCCL hints. (The
                # dry_run branch above intentionally does neither.)
                console.print(
                    f"[green]Distributed run detected[/] "
                    f"({num_processes} procs, {topo['interconnect']} interconnect)"
                )
                # Apply NCCL env hints. All current keys (``NCCL_P2P_DISABLE`` /
                # ``NCCL_IB_DISABLE`` / ``NCCL_NVLS_ENABLE``) are rank-idempotent
                # string literals so it is safe to run on every rank. If a
                # rank-sensitive key is ever added to ``suggest_nccl_env``, this
                # loop must be gated to ``LOCAL_RANK == 0``. ``setdefault`` keeps
                # user / launcher overrides winning over our suggestions.
                from soup_cli.utils.topology import suggest_nccl_env

                for key, val in suggest_nccl_env(
                    gpu_count=num_gpus, interconnect=topo["interconnect"], num_machines=nodes,
                ).items():
                    os.environ.setdefault(key, val)

    # Before detect_device, which creates the CUDA context the allocator reads it at (#2149).
    configure_cuda_alloc_hint(cfg.training.stream_layers)

    # Detect hardware with backend awareness
    device, device_name = detect_device(backend=cfg.backend)
    if receipt is not None:
        receipt.device(device_name)
    gpu_info = get_gpu_info(backend=cfg.backend)

    configure_mps_async_load(device)

    if deepspeed:
        from soup_cli.utils.deepspeed import trainer_precision

        ds_config_path = _resolve_deepspeed(
            deepspeed, precision=trainer_precision(cfg, device)
        )
        console.print(f"[green]DeepSpeed enabled:[/] {deepspeed}")

    # Quantization guard: explicit decision per #423, shared with `soup sweep`.  See the
    # docstring of `resolve_quantization` (utils/gpu.py) for the full rationale — MLX 4-bit
    # uses pre-quantized mlx-community weights (not bitsandbytes NF4), CPU cannot run
    # bitsandbytes at all.
    apply_quantization_guard(cfg, device, console)

    # Hardware-fit preflight: refuse (unless --allow-oom-attempt) when the
    # analytical VRAM predictor says the run won't fit. Skips silently on CPU;
    # when the estimate cannot price the config (batch_size='auto', an input
    # outside its range, or a quantization with no memory model such as hqq:*)
    # it says the fit is not checked and why.
    sharding, sharded_processes = _preflight_sharding(fsdp, ds_config_path, num_gpus, nodes)
    fit_identity = None
    fit_deferred = None
    # training.packed_lora prices its own run (the planner's estimate against the card).
    packed_lora_runs = _packed_lora_preflight(
        cfg,
        allow_oom_attempt=allow_oom_attempt,
        trust_remote_code=trust_remote_code,
        sharding=f"--fsdp {fsdp}" if fsdp else ("--deepspeed" if ds_config_path else None),
    )
    if not packed_lora_runs:
        # A refusal of a run that pads to its longest row is held back until the data is loaded
        # and its longest row is known (`_realised_length_verdict`, below); anything else the
        # pre-flight decides here, as before.
        fit_deferred = _hardware_fit_preflight(
            cfg,
            gpu_info,
            allow_oom_attempt=allow_oom_attempt,
            sharding=sharding,
            num_processes=sharded_processes,
            defer_refusal_to_data=True,
        )

    backend_label = cfg.backend
    if cfg.backend == "unsloth":
        backend_label = "unsloth [green](fast mode)[/]"

    quant_label = cfg.training.quantization
    if quant_label == default_quantization:
        quant_label += " (default)"
    if cfg.training.quantization_aware == "quest":
        quant_label = "mixed W4/A4+A16 (QuEST fake quant)"
    elif cfg.training.quantization_aware:
        quant_label += " + QAT"

    lora_cfg = cfg.training.lora
    rank_label = f"r={lora_cfg.r}"
    alpha_label = f"alpha={lora_cfg.alpha}"
    if lora_cfg.r == default_lora_values.get("r"):
        rank_label += " (default)"
    if lora_cfg.alpha == default_lora_values.get("alpha"):
        alpha_label += " (default)"
    lora_label = f"{rank_label}, {alpha_label}"
    if lora_cfg.r > 0:
        try:
            lora_scale = lora_scaling_factor(
                lora_cfg.r, lora_cfg.alpha, use_rslora=lora_cfg.use_rslora,
            )
        except OverflowError:
            lora_label += ", scale=out of range"
        else:
            lora_label += f", scale={lora_scale:.6g}"

    # v0.53.2 review-fix: classifier-family tasks train a sequence-classification
    # head, not a causal-LM LoRA — render "head" instead of LoRA r/alpha.
    if cfg.task in CLASSIFICATION_TASKS:
        # v0.71.12 #146 — render BOTH the head line AND a LoRA line when the
        # opt-in classifier LoRA path is active.
        head_line = (
            f"Head:    [bold]num_labels={cfg.training.num_labels}, "
            f"kind={cfg.training.classifier_kind}[/]"
        )
        if getattr(cfg.training, "classifier_lora", False) and lora_cfg.r > 0:
            peft_line = f"{head_line}\nLoRA:    [bold]{lora_label} (SEQ_CLS)[/]"
        else:
            peft_line = head_line
    else:
        peft_line = f"LoRA:    [bold]{lora_label}[/]"
    # #353 review-fix: a wrong seed is invisible, which is how `training.seed`
    # reaching one wrapper out of nineteen survived releases. Report the value
    # the run actually trains at, and say when it is the unset default, so
    # "did my seed take?" is answered by looking rather than by reading source.
    from soup_cli.utils.seeding import resolve_training_seed

    seed_label = str(resolve_training_seed(cfg.training))
    if cfg.training.seed is None:
        seed_label += " [dim](unset default)[/]"
    if cfg.training.data_seed is not None:
        seed_label += f", data_seed={cfg.training.data_seed}"

    console.print(
        Panel(
            f"Device:  [bold]{device_name}[/]\n"
            f"Memory:  [bold]{gpu_info['memory_total']}[/]\n"
            f"Model:   [bold]{cfg.base}[/]\n"
            f"Task:    [bold]{cfg.task}[/]\n"
            f"Backend: [bold]{backend_label}[/]\n"
            f"{peft_line}\n"
            f"Quant:   [bold]{quant_label}[/]\n"
            f"Seed:    [bold]{seed_label}[/]",
            title="Training Setup",
        )
    )

    # Validate GaLore configuration
    if cfg.training.use_galore:
        from soup_cli.utils.galore import validate_galore_config

        galore_errors = validate_galore_config(
            cfg.training.use_galore, cfg.training.quantization, cfg.backend,
        )
        for err in galore_errors:
            console.print(f"[red]GaLore error:[/] {for_terminal(err)}")
        if galore_errors:
            raise typer.Exit(1)

    # Validate QAT configuration
    if (
        cfg.training.quantization_aware is True
        or cfg.training.quantization_aware == "fp8"
    ):
        from soup_cli.utils.qat import validate_qat_config

        qat_errors = validate_qat_config(
            cfg.training.quantization, cfg.backend, cfg.modality,
            quantization_aware=cfg.training.quantization_aware,
            fp8_recipe=cfg.training.fp8_recipe,
            check_card=not dry_run,
        )
        for err in qat_errors:
            console.print(f"[red]QAT error:[/] {for_terminal(err)}")
        if dry_run and cfg.training.quantization_aware == "fp8" and cfg.backend != "unsloth":
            # #1154 review: a dry run validates the config, and FP8 configs are
            # routinely written on a laptop for a remote card, so the local card
            # is a note here -- printed before any error exit, so a dry run that
            # also lacks torchao still shows the whole picture. The real run
            # still stops on the card. (Unsloth: its refusal is the answer.)
            from soup_cli.utils.fp8 import fp8_training_supported

            card_ok, card_reason = fp8_training_supported(cfg.training.fp8_recipe)
            if not card_ok:
                console.print(
                    "[yellow]Note:[/] this machine could not run it: "
                    f"{markup_escape(card_reason)}"
                )
        if qat_errors:
            raise typer.Exit(1)

    # Validate FSDP configuration
    if fsdp:
        from soup_cli.utils.fsdp import validate_fsdp_config

        fsdp_errors = validate_fsdp_config(
            fsdp_preset=fsdp,
            deepspeed_config=ds_config_path,
            backend=cfg.backend,
            device=device,
        )
        for err in fsdp_errors:
            console.print(f"[red]FSDP error:[/] {for_terminal(err)}")
        if fsdp_errors:
            raise typer.Exit(1)

    # Validate FSDP2 + torch.compile (v0.27.0 Part D)
    if cfg.training.use_fsdp2_compile:
        from soup_cli.utils.fsdp import validate_fsdp2_compile_config

        compile_errors = validate_fsdp2_compile_config(
            use_compile=cfg.training.use_fsdp2_compile,
            fsdp_preset=fsdp,
            backend=cfg.backend,
            device=device,
            deepspeed_config=ds_config_path,
        )
        for err in compile_errors:
            console.print(f"[red]FSDP2 + torch.compile error:[/] {for_terminal(err)}")
        if compile_errors:
            raise typer.Exit(1)

    # Validate pipeline parallelism (v0.27.0 Part F)
    if cfg.training.parallelism == "pipeline":
        from soup_cli.utils.pipeline import validate_pipeline_config

        pp_errors = validate_pipeline_config(
            parallelism=cfg.training.parallelism,
            pipeline_stages=cfg.training.pipeline_stages,
            device=device,
            gpu_count=gpu_info.get("gpu_count", 0),
        )
        for err in pp_errors:
            console.print(f"[red]Pipeline parallel error:[/] {for_terminal(err)}")
        if pp_errors:
            raise typer.Exit(1)
        console.print(
            Panel(
                (
                    f"Pipeline parallelism is configured "
                    f"({cfg.training.pipeline_stages} stages) but live "
                    f"execution wiring ships in v0.27.1. Your config is "
                    f"validated and the trainer will run in data-parallel "
                    f"mode for now."
                ),
                title="[yellow]Pipeline parallelism (deferred execution)[/]",
                border_style="yellow",
            )
        )

    # Validate Liger Kernel configuration
    if cfg.training.use_liger:
        from soup_cli.utils.liger import validate_liger_config

        liger_errors = validate_liger_config(
            cfg.training.use_liger, cfg.backend, device,
        )
        for err in liger_errors:
            console.print(f"[red]Liger error:[/] {for_terminal(err)}")
        if liger_errors:
            raise typer.Exit(1)

    # Validate FlashAttention configuration
    if cfg.training.use_flash_attn:
        from soup_cli.utils.flash_attn import validate_flash_attn_config

        fa_errors = validate_flash_attn_config(
            cfg.training.use_flash_attn, cfg.backend, device,
        )
        for err in fa_errors:
            console.print(f"[red]FlashAttention error:[/] {for_terminal(err)}")
        if fa_errors:
            raise typer.Exit(1)

    # Validate Ring FlashAttention configuration
    if cfg.training.use_ring_attention:
        from soup_cli.utils.ring_attention import validate_ring_attention_config

        ring_errors = validate_ring_attention_config(
            cfg.training.use_ring_attention, device, cfg.data.max_length,
        )
        for err in ring_errors:
            console.print(f"[red]Ring Attention error:[/] {for_terminal(err)}")
        if ring_errors:
            raise typer.Exit(1)

    # Validate long-context configuration
    if cfg.training.rope_scaling_type:
        from soup_cli.utils.long_context import validate_long_context_config

        ctx_errors = validate_long_context_config(
            cfg.data.max_length,
            cfg.training.rope_scaling_type,
            cfg.training.gradient_checkpointing,
        )
        for err in ctx_errors:
            console.print(f"[yellow]Long-context warning:[/] {err}")

    # Suggest unsloth if available but not being used, and only to a config the
    # loader would take with it (#1736).
    if _unsloth_tip_applies(cfg):
        console.print(
            "[dim]Tip: unsloth is installed. Add [bold]backend: unsloth[/dim]"
            "[dim] to soup.yaml for 2-5x faster training.[/]"
        )

    # #1613: cheap stripe roots validation ahead of confirmation, --dry-run,
    # dataset loading, and run creation.
    from soup_cli.utils.stripe_roots import STRIPE_DIRS_ENV

    if getattr(getattr(cfg, "training", None), "stream_layers", False) and os.environ.get(
        STRIPE_DIRS_ENV
    ):
        from soup_cli.utils.errors import format_friendly_error
        from soup_cli.utils.layer_shard import resolve_cache_root
        from soup_cli.utils.stripe_roots import StripeRootError, validate_early_stripe_roots

        try:
            validate_early_stripe_roots(resolve_cache_root())
        except StripeRootError as exc:
            format_friendly_error(exc)
            raise typer.Exit(1) from exc

    # A held-back refusal is settled after the data is loaded; asking "Start training?" before
    # it would ask about a run that may be refused a moment later.
    if not dry_run and not yes and fit_deferred is None:
        _confirm_start_training()

    # #1223: a split nothing evaluates is not withheld -- generation tasks train
    # on every row unless training.eval_steps asks for evaluation.
    from soup_cli.utils.eval_schedule import loader_data_config, validation_notice

    run_data_config = loader_data_config(cfg)
    val_notice = validation_notice(cfg)

    if dry_run:
        console.print("[yellow]Dry run - validating data...[/]")
        if val_notice:
            console.print(f"[yellow]Note:[/] {val_notice}")
        if receipt is not None:
            receipt.before_load(cfg)
        try:
            dataset = load_dataset(
                data_config_for_task(run_data_config, cfg.task),
                preserve_source_columns=task_preserves_source_columns(cfg.task),
            )
        except (OSError, ValueError, ImportError, CsvError):
            if receipt is not None:
                receipt.refuse("soup.data.invalid")
            raise
        if receipt is not None:
            # Trainer setup opens the Arrow splits for pre-tokenized data.
            if cfg.data.format == "pre_tokenized" and cfg.data.tokenized_path:
                receipt.loaded(cfg, None, None)
            else:
                receipt.loaded(cfg, len(dataset.get("train", [])), len(dataset.get("val", [])))
        _validate_preference_dataset_if_applicable(cfg, dataset)
        _refuse_empty_train(cfg.data, dataset)
        _validate_classification_dataset_if_applicable(cfg, dataset)
        _validate_csm_dataset_if_applicable(cfg, dataset)
        _refuse_over_judge_budget(cfg, dataset)
        if fit_deferred is not None:
            _realised_length_verdict(
                cfg,
                fit_deferred,
                dataset,
                trust_remote_code=trust_remote_code,
                identity=_held_back_base_identity(cfg),
            )
        console.print(
            f"[green]Data OK:[/] {_train_sample_count(cfg.data, dataset)} train samples"
        )
        if "val" in dataset:
            console.print(f"[green]Val:[/] {len(dataset['val'])} samples")
        console.print("[green]Config valid. Ready to train![/]")
        if receipt is not None:
            receipt.complete()
        raise typer.Exit()

    # Capture the source before loading/transformation, never at verdict/registration time.
    from soup_cli.utils.training_identity import capture_training_data_hash

    training_data_sha256 = capture_training_data_hash(cfg)

    # Load data
    console.print("[dim]Loading dataset...[/]")
    if val_notice:
        console.print(f"[yellow]Note:[/] {val_notice}")
    dataset = load_dataset(
        data_config_for_task(run_data_config, cfg.task),
        preserve_source_columns=task_preserves_source_columns(cfg.task),
    )
    _validate_preference_dataset_if_applicable(cfg, dataset)
    _refuse_empty_train(cfg.data, dataset)
    _validate_classification_dataset_if_applicable(cfg, dataset)
    _validate_csm_dataset_if_applicable(cfg, dataset)
    _refuse_over_judge_budget(cfg, dataset)
    console.print(
        f"[green]Loaded:[/] {_train_sample_count(cfg.data, dataset)} train samples"
    )
    if fit_deferred is not None:
        # Before a run is registered, so a refusal leaves none behind.
        fit_identity = _held_back_base_identity(cfg)
        _realised_length_verdict(
            cfg,
            fit_deferred,
            dataset,
            trust_remote_code=trust_remote_code,
            identity=fit_identity,
        )
        if not yes:
            _confirm_start_training()

    # Capture the --tracker CLI value BEFORE the local ExperimentTracker
    # shadows it (v0.43.0 review fix — name-collision regression).
    tracker_backend = tracker

    # Start experiment tracking
    from soup_cli.experiment.tracker import ExperimentTracker
    from soup_cli.utils.cost_history import cost_history_eligible
    from soup_cli.utils.launcher import is_in_distributed

    tracker = ExperimentTracker()
    run_base = cfg.base
    experiment_name = cfg.experiment_name or name
    run_id = tracker.start_run(
        config_dict=cfg.model_dump(),
        device=device,
        device_name=device_name,
        gpu_info=gpu_info,
        experiment_name=experiment_name,
        run_id=os.environ.get("SOUP_MCP_RUN_ID") or None,
        cost_history_eligible=cost_history_eligible(
            task=cfg.task,
            resume_from=resume_from,
            device=device,
            gpu_count=gpu_info.get("gpu_count"),
            distributed=is_in_distributed(),
            fsdp=fsdp,
            ds_config_path=ds_config_path,
        ),
    )
    # #764: without a pid, a SIGKILL'd or Ctrl+C'd run has no way for
    # _reconcile_orphaned_run to ever notice the process is gone — the
    # rescue path #401 built for MCP-spawned runs was otherwise inert here.
    tracker.mark_running(run_id, pid=os.getpid())
    tracker.record_training_data_hash(run_id, training_data_sha256)
    tracker.record_code_revision(
        run_id, commit=code_revision.commit, dirty=code_revision.dirty,
    )
    console.print(f"[dim]Run ID: {run_id}[/]")

    try:
        # Build trainer based on task type
        from soup_cli.utils.trackers import resolve_report_to

        try:
            report_to = resolve_report_to(
                wandb=wandb, tensorboard=tensorboard, tracker=tracker_backend
            )
        except ValueError as exc:
            from rich.markup import escape as _esc

            console.print(f"[red]{_esc(str(exc))}[/]")
            raise typer.Exit(code=2) from exc
        console.print("[dim]Setting up model + trainer...[/]")
        # v0.53.8 #130 — pre-fetch model from non-HF hub into a local cache and
        # rewrite cfg.base to point at the local snapshot. The trainer wrappers
        # still use transformers.from_pretrained, which reads HF Hub by default;
        # by snapshotting first we keep every wrapper unchanged.
        hub_name = getattr(cfg.training, "hub", "hf") or "hf"
        if hub_name != "hf":
            import re as _re

            from rich.markup import escape as _markup_escape

            from soup_cli.utils.hubs import download_repo
            from soup_cli.utils.paths import is_under_cwd

            # Sanitise cache subdir name — strip every path-separator and
            # `..` segment so a crafted ``base: ../../etc`` cannot escape the
            # cache root (Windows ``\\`` and POSIX ``/`` both blocked).
            safe_slug = _re.sub(r"[^A-Za-z0-9._-]+", "__", cfg.base).strip("._-") or "model"
            cache_dir = (Path.cwd() / ".soup_hub_cache" / safe_slug).resolve()
            if not is_under_cwd(str(cache_dir)):
                console.print(
                    "[red]Resolved hub cache dir escaped the current working "
                    "directory; refusing to download.[/]"
                )
                raise typer.Exit(code=1)
            try:
                # Idempotency: if the cache dir already has a config.json, skip
                # the re-download (modelscope/openmind-hub also short-circuit on
                # match but having an explicit probe lets us print a clear hint).
                existing_cfg = cache_dir / "config.json"
                if existing_cfg.is_file():
                    local_path = str(cache_dir)
                    console.print(
                        f"[dim]Using cached snapshot at {local_path}[/]"
                    )
                else:
                    local_path = download_repo(
                        hub_name,
                        cfg.base,
                        local_dir=str(cache_dir),
                    )
                    console.print(
                        f"[dim]Fetched {cfg.base} from hub={hub_name} → "
                        f"{local_path}[/]"
                    )
                # model_copy replaces base without validation and leaves the
                # original config untouched. local_path comes from download_repo
                # under the cache directory checked above, so no revalidation is needed.
                cfg = cfg.model_copy(update={"base": local_path})
            except ImportError as exc:
                console.print(f"[red]{_markup_escape(str(exc))}[/]")
                raise typer.Exit(code=1) from exc

        # v0.53.8 #89 — friendly missing-dep advisory for `--tracker <name>`.
        if report_to and report_to not in ("none", "wandb", "tensorboard"):
            from soup_cli.utils.trackers import tracker_missing_dep_message

            msg = tracker_missing_dep_message(report_to)
            if msg:
                console.print(f"[yellow]{msg}[/]")
        trainer_kwargs = {
            "device": device,
            "report_to": report_to,
            "deepspeed_config": ds_config_path,
            "fsdp_config": fsdp_kwargs,
        }
        # v0.40.4 #63 — every transformer-backend trainer now threads
        # --trust-remote-code through the wrapper (closes the v0.36.0 Part B gap).
        trainer_kwargs = dict(trainer_kwargs, trust_remote_code=trust_remote_code)
        # #1213 — one dispatch, shared with `soup sweep`: the two commands used
        # to keep separate chains and sweep's copy fell ten tasks and the MLX
        # route behind. See soup_cli/trainer/dispatch.py.
        from soup_cli.trainer.dispatch import build_trainer
        from soup_cli.utils.run_provenance import (
            base_revision_scope,
            confirm_distributed_base_revision,
            synchronize_base_revision,
        )

        binding_supported = cfg.backend == "transformers" and hub_name == "hf"
        mlx_binding_reason = None
        if cfg.backend == "mlx" and hub_name == "hf":
            from soup_cli.utils.mlx import mlx_revision_binding_reason

            # Qualify before setup's first RoPE config read or native download.
            mlx_binding_reason = mlx_revision_binding_reason()
            binding_supported = mlx_binding_reason is None
        base_identity = _base_identity_for_run(run_base, binding_supported, fit_identity)
        synchronize_base_revision(base_identity, cpu=device == "cpu")
        with base_revision_scope(base_identity):
            _warn_existing_output_files(cfg, resume=resume, hf_resume=hf_resume)
            trainer_wrapper = build_trainer(cfg, **trainer_kwargs)
            trainer_wrapper.setup(dataset)
        confirm_distributed_base_revision(
            base_identity, model=getattr(trainer_wrapper, "model", None),
        )
        tracker.record_base_revision(
            run_id, revision=base_identity.revision, source=base_identity.source,
        )
        if base_identity.source == "hub_commit":
            console.print(f"[dim]Base revision: {base_identity.revision} (bound Hub commit)[/]")
        elif base_identity.source == "cache_path":
            console.print("[dim]Base revision: cache-path metadata; local bytes are unverified[/]")
        elif mlx_binding_reason and base_identity.source == "unsupported_backend":
            console.print(
                f"[dim]Base revision: unknown ({mlx_binding_reason}; "
                "existing loading behavior preserved)[/]"
            )
        else:
            console.print("[dim]Base revision: unknown (existing loading behavior preserved)[/]")

        # #350 — PEFT promotes newly-created adapters to fp32. FSDP cannot flatten
        # those beside bf16/float16 BNB storage, so align every trainable floating
        # tensor after setup creates PEFT modules and before train() wraps the model.
        aligned_fsdp_params = 0
        if fsdp and cfg.training.quantization == "4bit":
            from soup_cli.utils.gpu import get_compute_dtype
            from soup_cli.utils.mixed_precision import align_trainable_dtype_for_fsdp_qlora

            aligned_fsdp_params = align_trainable_dtype_for_fsdp_qlora(
                getattr(trainer_wrapper, "model", None),
                fsdp=True,
                quantization=cfg.training.quantization,
                compute_dtype=get_compute_dtype(),
            )
        if aligned_fsdp_params:
            console.print(
                f"[green]FSDP QLoRA:[/] aligned {aligned_fsdp_params} trainable "
                "parameter tensor(s) to the compute dtype"
            )

        # --- HF auto-push callback (Part B of v0.29.0) ---
        if push_as:
            from soup_cli.monitoring.hf_push import (
                build_push_callback,
                describe_prepare_failure,
                describe_push_repo,
            )

            # A repository this run creates is private unless --push-public;
            # one that already exists is left exactly as it is (the visibility
            # is only ever sent when the repository is found missing).
            push_private = not push_public
            push_cb = build_push_callback(
                repo_id=push_as,
                output_dir=run_output_dir,
                private=push_private,
            )
            hf_trainer = getattr(trainer_wrapper, "trainer", None)
            if push_cb is None:
                console.print(
                    "[yellow]--push-as: no HF token available; skipping auto-push[/]"
                )
            elif hf_trainer is None or not hasattr(hf_trainer, "add_callback"):
                console.print(
                    "[yellow]--push-as: trainer does not expose add_callback; "
                    "auto-push disabled for this run[/]"
                )
            else:
                # The repository is prepared here, once, so the line below is
                # printed before training starts and the callback finds it ready.
                repo_state = push_cb.prepare_repo()
                if repo_state is None:
                    failure = describe_prepare_failure(push_as, push_cb.prepare_error)
                    console.print(f"[yellow]{for_terminal(failure)}[/]")
                else:
                    console.print(for_terminal(describe_push_repo(push_as, repo_state)))
                    hf_trainer.add_callback(push_cb)
                    console.print(
                        f"[green]HF auto-push enabled[/] -> {push_as} "
                        "(one branch per save_steps)"
                    )

        # Train with live display and experiment tracking
        display = TrainingDisplay(cfg, device_name=device_name)
        console.print("[bold green]Training started![/]\n")

        profiler_ctx = contextlib.nullcontext()
        if profile_run:
            from soup_cli.utils.profiling import profile_training

            profiler_ctx = profile_training(output_dir=Path(run_output_dir), run_id=run_id)
            console.print(
                "[cyan]--profile:[/] writing torch.profiler trace to "
                f"{run_output_dir}/profiles/{run_id}.trace.json (early-steps window)"
            )

        # v0.71.3 #180 — optional codecarbon energy/CO2 measurement around the
        # training window. Lazy-built; a graceful no-op when codecarbon is absent.
        energy_ctx = contextlib.nullcontext()
        energy_tracker = None
        if track_energy:
            try:
                from soup_cli.utils.energy import EnergyTracker

                energy_tracker = EnergyTracker(country_iso_code=energy_country)
                energy_ctx = energy_tracker
            except ValueError as exc:
                console.print(f"[yellow]--track-energy disabled:[/] {exc}")
                energy_tracker = None
                energy_ctx = contextlib.nullcontext()

    except Exception as exc:
        _record_run_failure(tracker, run_id, exc)
        raise

    from soup_cli.monitoring.manual_save import capture_manual_stop
    from soup_cli.utils.lisa import LisaResumeError

    try:
        with (
            profiler_ctx as profiler,
            energy_ctx,
            base_revision_scope(base_identity),
            capture_manual_stop() as manual_stop,
        ):
            if profile_run and profiler is not None:
                from soup_cli.utils.profiling import attach_profile_callback

                if not attach_profile_callback(trainer_wrapper, profiler):
                    console.print(
                        "[yellow]--profile:[/] this trainer has no step hook, "
                        "so no trace will be written"
                    )
            result = trainer_wrapper.train(
                display=display, tracker=tracker, run_id=run_id,
                resume_from_checkpoint=resume_from,
            )

        from soup_cli.utils.run_provenance import write_run_provenance

        confirm_distributed_base_revision(
            base_identity, model=getattr(trainer_wrapper, "model", None),
        )
        run_status: Literal["completed", "stopped"] = (
            "stopped" if manual_stop.stopped else "completed"
        )
        tracker.record_base_revision(
            run_id, revision=base_identity.revision, source=base_identity.source,
        )
        # Only the saving rank writes portable metadata beside the final artifact.
        if _should_run_diagnose_gate_on_rank():
            metadata = base_identity.metadata(run_id)
            if manual_stop.stopped:
                metadata["status"] = run_status
            recorded_run = tracker.get_run(run_id)
            if isinstance(recorded_run, dict):
                metadata["training_data_sha256"] = recorded_run.get("training_data_sha256")
            write_run_provenance(result["output_dir"], metadata)

        # Save the terminal status and summary. An unobserved loss remains NULL.
        initial_loss, final_loss = stored_run_losses(result)
        tracker.finish_run(
            run_id=run_id,
            initial_loss=initial_loss,
            final_loss=final_loss,
            total_steps=result["total_steps"],
            duration_secs=result["duration_secs"],
            output_dir=result["output_dir"],
            loss_summary_kind=stored_loss_summary_kind(result),
            status=run_status,
        )

        _run_auto_eval_after_training(
            cfg.eval,
            result["output_dir"],
            run_id,
            trust_remote_code=trust_remote_code,
        )
    except LisaResumeError as exc:
        _record_run_failure(tracker, run_id, exc)
        console.print(f"[red]{for_terminal(str(exc), single_line=True)}[/]")
        raise typer.Exit(1) from None
    except Exception as exc:
        _record_run_failure(tracker, run_id, exc)
        # v0.34.0 Part D — write a .crash bundle next to the run for triage.
        try:
            from soup_cli.utils.crash import build_crash_bundle, write_crash_bundle

            metrics = tracker.get_metrics(run_id)
            bundle = build_crash_bundle(
                error=exc,
                config=cfg.model_dump() if hasattr(cfg, "model_dump") else None,
                metrics=metrics,
                run_id=run_id,
                output_dir=getattr(cfg, "output", None),
            )
            crash_path = write_crash_bundle(bundle)
            console.print(
                f"[yellow]Crash bundle written:[/] {crash_path}\n"
                "[dim]Attach this file when reporting the failure.[/]"
            )
        except Exception as crash_err:
            # Never let the crash reporter mask the original error, but tell
            # the user the bundle is missing so they don't hunt for it.
            console.print(
                f"[dim]Could not write crash bundle: {crash_err}[/]"
            )
        raise

    # Report
    backend_hint = " --backend mlx" if cfg.backend == "mlx" else ""
    dequantize_hint = (
        " --dequantize" if cfg.backend == "mlx" and cfg.training.quantization == "4bit" else ""
    )
    merge_note = (
        "Full fine-tuning output is a standalone model; no soup merge is needed"
        if cfg.backend == "mlx" and cfg.training.lora.r == 0
        else
        "ReLoRA output is already dense; no soup merge is needed"
        if cfg.training.relora_steps is not None
        else None
    )
    from soup_cli.utils.terminal import for_terminal as _for_terminal

    if cfg.task == "reward_model" and cfg.backend == "mlx":
        completion_commands = (
            "Python scoring: [bold]soup_cli.utils.mlx_reward.load_reward_scorer[/] "
            "and [bold]score_completions[/]"
        )
    elif cfg.backend == "mlx" and cfg.task == "embedding":
        completion_commands = (
            "Encode: [bold]load_embedding_encoder / encode_texts[/] (native Python API)"
        )
    else:
        completion_commands = _completion_commands(
            result["output_dir"],
            merge_note,
            backend_hint=backend_hint,
            dequantize_hint=dequantize_hint,
        )

    if manual_stop.stopped:
        title = "[bold yellow]Training Stopped — Ctrl+C[/]"
    elif result.get("stop_reason") == "loss_watchdog":
        title = "[bold yellow]Training Stopped — Loss watchdog[/]"
    else:
        title = "[bold green]Training Complete![/]"

    console.print(
        Panel(
            f"{_format_training_complete_loss(result)}\n"
            f"Duration: [bold]{_format_duration_display(result)}[/]\n"
            f"Output: [bold]{_for_terminal(result['output_dir'], single_line=True)}[/]\n"
            f"Run ID: [bold]{run_id}[/]\n\n"
            f"{completion_commands}\n"
            f"Run details: [bold]soup runs show {run_id}[/]",
            title=title,
        )
    )

    # --- v0.56.0 --diagnose-gate: post-training failure-mode check ---
    if diagnose_gate and _should_run_diagnose_gate_on_rank():
        _run_diagnose_gate_or_exit(
            diagnose_gate,
            run_id,
            cfg.base,
            result["output_dir"],
            require_all_modes=diagnose_gate_require_all_modes,
        )

    # --- v0.71.3 #180 --track-energy: print the measured energy/CO2 -------
    energy_measurement = (
        energy_tracker.measurement if energy_tracker is not None else None
    )
    if track_energy:
        if energy_measurement is not None:
            console.print(
                f"[cyan]--track-energy:[/] {energy_measurement.energy_kwh:.4f} kWh"
                f" / {energy_measurement.co2_kg:.4f} kg CO2"
                f" (grid {energy_measurement.grid_intensity_g_per_kwh:.0f} g/kWh,"
                f" PUE {energy_measurement.pue})"
            )
        else:
            console.print(
                "[yellow]--track-energy:[/] no reading "
                "(install `pip install soup-cli\\[carbon]`)"
            )

    # --- v0.71.15 #244 --energy-out: persist for `soup bom emit --energy` -
    if energy_out and _should_run_diagnose_gate_on_rank():
        if energy_measurement is not None:
            try:
                _write_energy_json(energy_out, energy_measurement)
                console.print(
                    "[cyan]--energy-out:[/] wrote "
                    f"{os.path.basename(energy_out)} "
                    "(feed to `soup bom emit --energy`)"
                )
            except (OSError, ValueError) as exc:
                console.print(
                    f"[yellow]--energy-out skipped:[/] {type(exc).__name__}: {exc}"
                )
        else:
            console.print(
                "[yellow]--energy-out skipped:[/] no energy reading "
                "(set --track-energy + install `pip install soup-cli\\[carbon]`)"
            )

    # --- v0.59.0 --annex-xi: Annex XI/XII auto-doc -----------------------
    if annex_xi and _should_run_diagnose_gate_on_rank():
        try:
            _write_annex_xi(annex_xi, run_id, cfg, energy=energy_measurement)
        except typer.Exit:
            raise
        except (OSError, ValueError) as exc:
            console.print(
                f"[yellow]--annex-xi skipped:[/] {type(exc).__name__}: {exc}"
            )

    # --- v0.59.0 --repro-receipt: SR 11-7 receipt ------------------------
    if repro_receipt and _should_run_diagnose_gate_on_rank():
        try:
            _write_repro_receipt(repro_receipt, run_id, cfg)
        except typer.Exit:
            raise
        except (OSError, ValueError) as exc:
            console.print(
                f"[yellow]--repro-receipt skipped:[/] {type(exc).__name__}: {exc}"
            )

    # --- v0.71.8 #219 --capture-activations: SAE-diff-ready snapshot ------
    if capture_activations and _should_run_diagnose_gate_on_rank():
        try:
            written = _capture_activations(
                capture_activations,
                capture_prompts,
                cfg.base,
                result["output_dir"],
                trust_remote_code=trust_remote_code,
            )
            console.print(f"[green]--capture-activations[/] -> {written}")
        except (OSError, ValueError, RuntimeError, ImportError) as exc:
            console.print(
                f"[yellow]--capture-activations skipped:[/] "
                f"{type(exc).__name__}: {exc}"
            )


def _write_annex_xi(out_path: str, run_id: str, cfg, *, energy=None) -> None:
    """Render an Annex XI doc using values from the resolved soup.yaml.

    v0.71.3 #180: the optional ``energy`` measurement populates the kWh / CO2
    fields. v0.71.3 #184: the top crawled domains are auto-extracted from the
    training JSONL. v0.71.3 #181: a ``.pdf`` output path renders a PDF.
    """
    from datetime import datetime, timezone

    from soup_cli import __version__
    from soup_cli.utils.annex_xi import (
        AnnexXIData,
        load_top_domains_from_jsonl,
        write_annex_doc,
    )

    modality = getattr(cfg, "modality", "text") or "text"
    # #1446: without --track-energy nothing was measured; say so instead of 0.000.
    energy_kwh = float(getattr(energy, "energy_kwh", 0.0)) if energy is not None else None
    co2_kg = float(getattr(energy, "co2_kg", 0.0)) if energy is not None else None
    raw_train = getattr(cfg.data, "train", "") or ""
    # #443 — pass the raw str|list through so top-domain extraction
    # aggregates across every interleaved dataset, instead of stringifying
    # a list into a nonexistent path (pre-fix: `str(getattr(...) or "")`
    # applied `or ""` to the getattr result BEFORE str(), so a non-empty
    # list became its own Python repr string, e.g. "['a.jsonl', 'b.jsonl']"
    # — neither a valid path nor useful doc text).
    train_display = ", ".join(raw_train) if isinstance(raw_train, list) else str(raw_train)
    # #184 — best-effort extract the top crawled domains from the training data.
    top_domains = load_top_domains_from_jsonl(raw_train)
    fmt = "pdf" if out_path.lower().endswith(".pdf") else "markdown"
    data = AnnexXIData(
        model_name=str(getattr(cfg, "output", run_id) or run_id),
        base_model=str(cfg.base),
        task=str(cfg.task),
        dataset_summary=train_display,
        modalities=(modality,),
        train_compute_flops=None,  # #1446: Soup does not measure FLOPs; never claim 0
        train_energy_kwh=energy_kwh,
        train_co2_kg=co2_kg,
        top_domains=top_domains,
        soup_version=__version__,
        run_id=run_id,
        created_at=datetime.now(tz=timezone.utc).isoformat(),
    )
    written = write_annex_doc(data, "xi", out_path, fmt=fmt)
    console.print(f"[green]--annex-xi[/] -> {written}")


def _write_repro_receipt(out_path: str, run_id: str, cfg) -> None:
    """Render an SR 11-7 receipt from the resolved soup.yaml."""
    from soup_cli.utils.repro_receipt import build_repro_receipt, write_repro_receipt

    seeds: dict[str, int] = {}
    seed = getattr(cfg.training, "seed", None)
    if isinstance(seed, int) and not isinstance(seed, bool):
        seeds["torch"] = seed
        seeds["numpy"] = seed
        seeds["python"] = seed
    receipt = build_repro_receipt(seeds=seeds, run_id=run_id)
    written = write_repro_receipt(receipt, out_path)
    console.print(f"[green]--repro-receipt[/] -> {written}")


def _load_capture_prompts(canonical_path: str) -> list[str]:
    """Read prompts for --capture-activations (JSONL objects, JSON strings, or raw lines)."""
    import json

    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(canonical_path, flags)
    # File-size cap on the SAME fd (no TOCTOU) bounds a pathological
    # newline-free multi-GB line before the `for line in handle` read.
    if os.fstat(fd).st_size > 64 * 1024 * 1024:
        os.close(fd)
        raise ValueError("--capture-prompts file exceeds 64 MiB")
    prompts: list[str] = []
    with os.fdopen(fd, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                prompts.append(line)  # raw-text line
            else:
                if isinstance(obj, str) and obj:
                    prompts.append(obj)
                elif isinstance(obj, dict):
                    for key in ("prompt", "text", "instruction", "input", "question"):
                        val = obj.get(key)
                        if isinstance(val, str) and val:
                            prompts.append(val)
                            break
            if len(prompts) >= 256:
                break
    return prompts


def _capture_activations(
    layer: str,
    prompts_path: str,
    base: str,
    output_dir: str,
    *,
    trust_remote_code: bool = False,
) -> str:
    """Capture residual-stream activations from the trained model (v0.71.8 #219).

    Loads the trained model at ``output_dir`` (or ``base`` + adapter when the
    output is a LoRA adapter), runs ``prompts_path`` through a forward hook on
    ``layer``, and writes the per-token activations to
    ``<output_dir>/activations/activations.json`` in the
    ``{"activations": [[...]], "layer", "num_tokens", "hidden_dim"}`` shape that
    ``soup probe sae-diff`` / ``sleeper`` consume directly.
    """
    import json

    from soup_cli.utils import live_eval
    from soup_cli.utils.paths import enforce_under_cwd_and_no_symlink

    if not prompts_path:
        raise ValueError("--capture-activations requires --capture-prompts <jsonl>")
    if not isinstance(layer, str) or not layer.strip():
        raise ValueError("--capture-activations layer must be a non-empty string")
    canonical = enforce_under_cwd_and_no_symlink(prompts_path, "--capture-prompts")
    prompts = _load_capture_prompts(canonical)
    if not prompts:
        raise ValueError("--capture-prompts has no usable prompts")

    # When the output is a LoRA adapter dir, load base + adapter; else load the
    # full fine-tuned model from output_dir directly.
    is_adapter = os.path.isfile(os.path.join(output_dir, "adapter_config.json"))
    has_full = os.path.isfile(os.path.join(output_dir, "config.json"))
    if not is_adapter and not has_full:
        raise ValueError(
            f"output dir {os.path.basename(output_dir)} has neither "
            "adapter_config.json nor config.json — cannot capture activations"
        )
    adapter = output_dir if is_adapter else None
    model_id = base if adapter else output_dir

    model, tokenizer, dev = live_eval.load_model_and_tokenizer(
        model_id, adapter=adapter, trust_remote_code=trust_remote_code
    )
    acts = live_eval.extract_layer_activations(
        model, tokenizer, prompts, layer=layer, device=dev, pool="none"
    )

    acts_dir = os.path.join(output_dir, "activations")
    # Refuse a pre-placed `activations` symlink so the write cannot be
    # redirected outside output_dir (defence-in-depth — output_dir is config-
    # derived/trusted but the symlink check is cheap).
    if os.path.islink(acts_dir):
        raise ValueError("activations subdir is a symlink — refusing to write")
    os.makedirs(acts_dir, exist_ok=True)
    out_path = os.path.join(acts_dir, "activations.json")
    payload = {
        "layer": layer,
        "num_tokens": int(acts.shape[0]),
        "hidden_dim": int(acts.shape[1]),
        "activations": acts.tolist(),
    }
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)
    return out_path


def _write_energy_json(path: str, measurement: "EnergyMeasurement") -> None:
    """Persist an ``EnergyMeasurement`` as JSON for ``soup bom emit --energy``.

    Writes exactly the five fields ``EnergyMeasurement(**parsed)`` expects so
    the producer (``soup train --track-energy --energy-out``) and the consumer
    (``soup bom emit --energy`` — v0.71.3 #256) round-trip cleanly. Atomic +
    cwd-contained + symlink-rejected via the shared helper (v0.71.15 #244).
    """
    import json
    from dataclasses import asdict

    from soup_cli.utils.paths import atomic_write_text

    payload = json.dumps(asdict(measurement), indent=2)
    atomic_write_text(payload, path, field="--energy-out")


def _is_chief_worker() -> bool:
    """Return True only for the single chief worker in a distributed launch.

    Work that must fire exactly once per *cluster*, not once per worker --
    the diagnose gate and its report hooks, and the output-reuse warning,
    which every worker reaches on a shared filesystem -- gates on this.

    Resolution (v0.71.15 #170 — fixes the v0.56.0 limitation where a shared-FS
    multi-node run fired the gate once per node):
      * If RANK is set (multi-node / torchrun launch) -> gate only on the
        global chief, RANK == 0. On a single-node torchrun this is equivalent
        to LOCAL_RANK == 0 (both 0 only for the one chief process).
      * Else fall back to LOCAL_RANK == 0 (plain single-node accelerate launch
        that doesn't export RANK) so a one-box multi-GPU run still gates once.

    Defaults to True (run gate) on any parse error: a malformed env var is
    safer to over-run than to silently skip.
    """
    rank = os.environ.get("RANK")
    if rank:  # non-empty -> multi-node / torchrun sets a global RANK
        try:
            return int(rank) == 0
        except ValueError:
            return True
    try:
        return int(os.environ.get("LOCAL_RANK", "0")) == 0
    except ValueError:
        return True


def _should_run_diagnose_gate_on_rank() -> bool:
    """Return True only for the single chief worker in a distributed launch.

    The diagnose gate (and the --annex-xi / --repro-receipt / capture hooks)
    write one report and, on a shared filesystem, read one shared output dir
    -- so they should fire exactly once per *cluster*, not once per node.
    See :func:`_is_chief_worker` for how the chief is resolved.
    """
    return _is_chief_worker()


def _run_diagnose_gate(
    evidence_path: str,
    run_id: str,
    base: str,
    adapter: str,
    require_all_modes: bool = False,
) -> None:
    """Post-training failure-mode gate (v0.56.0).

    Loads a JSON ``evidence`` file with optional per-mode scores and
    refuses to mark the run successful if any mode comes back MAJOR (exit 2)
    or NOT_RUN (exit 3, #1435). Missing modes fall back to a neutral OK score
    so partial evidence still produces a useful report card, unless
    ``require_all_modes`` (#1525) makes them NOT_RUN. The train command only
    calls this helper on the chief worker (RANK==0 in a multi-node launch,
    else LOCAL_RANK==0) so distributed runs execute the gate once per cluster,
    not once per worker (v0.71.15 #170).
    """
    import json

    from soup_cli.utils.diagnose.report import FAILURE_MODES, FailureScore
    from soup_cli.utils.diagnose.runner import build_report
    from soup_cli.utils.paths import enforce_under_cwd_and_no_symlink
    from soup_cli.utils.terminal import for_terminal

    enforce_under_cwd_and_no_symlink(evidence_path, "--diagnose-gate evidence")
    # 16 MiB cap on evidence JSON (security review HIGH — symmetric with
    # `commands/diagnose._MAX_EVIDENCE_BYTES`; prevents `/dev/zero` /
    # multi-GB symlink-pointed OOM at json.load time).
    if os.path.getsize(evidence_path) > 16 * 1024 * 1024:
        raise ValueError(
            "--diagnose-gate evidence exceeds 16 MiB"
        )
    with open(evidence_path, encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError("evidence file must contain a JSON object")
    raw_scores = payload.get("scores") or {}
    if not isinstance(raw_scores, dict):
        raise ValueError("evidence.scores must be an object")

    from soup_cli.utils.diagnose.report import classify_score, evidence_default_score
    from soup_cli.utils.exit_codes import EXIT_USAGE_ERROR

    scores: dict = {}
    for mode in FAILURE_MODES:
        entry = raw_scores.get(mode)
        if entry is None:
            continue
        if not isinstance(entry, dict):
            raise ValueError(f"scores.{mode} must be an object")
        score = entry.get("score", evidence_default_score(entry))
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            raise ValueError(f"scores.{mode}.score must be a number")
        verdict = entry.get("verdict") or classify_score(score)
        scores[mode] = FailureScore(
            mode=mode,
            score=float(score),
            verdict=verdict,
            evidence=str(entry.get("evidence", "supplied by --diagnose-gate")),
        )

    report = build_report(
        run_id=run_id,
        base=base,
        adapter=adapter,
        scores=scores,
        missing_as_not_run=require_all_modes,
    )
    if report.overall == "MAJOR":
        console.print(
            "[red]--diagnose-gate: MAJOR regression in one or more modes.[/]"
        )
        for mode in FAILURE_MODES:
            sc = report.scores[mode]
            if sc.verdict == "MAJOR":
                console.print(f"  [red]MAJOR[/] {mode}: {for_terminal(sc.evidence)}")
        raise typer.Exit(2)
    if report.overall == "NOT_RUN":
        # An unmeasured mode is not a pass (#1435); same exit as `soup diagnose`.
        console.print(
            "[yellow]--diagnose-gate: one or more modes did not run (NOT_RUN); "
            "the run is not verified.[/]"
        )
        for mode in FAILURE_MODES:
            sc = report.scores[mode]
            if sc.verdict == "NOT_RUN":
                console.print(f"  [yellow]NOT_RUN[/] {mode}: {for_terminal(sc.evidence)}")
        raise typer.Exit(EXIT_USAGE_ERROR)
    console.print(
        f"[green]--diagnose-gate: {report.overall}[/] across "
        f"{len(FAILURE_MODES)} modes."
    )


def _run_diagnose_gate_or_exit(
    evidence_path: str,
    run_id: str,
    base: str,
    adapter: str,
    *,
    require_all_modes: bool = False,
) -> None:
    """Run the gate; an unreadable or refused evidence file is reported and exits 1."""
    from soup_cli.utils.terminal import for_terminal

    try:
        _run_diagnose_gate(
            evidence_path,
            run_id,
            base,
            adapter,
            require_all_modes=require_all_modes,
        )
    except typer.Exit:
        raise
    except (OSError, ValueError) as exc:
        console.print(
            f"[red]--diagnose-gate failed:[/] {type(exc).__name__}: {for_terminal(exc)}"
        )
        raise typer.Exit(1) from exc


def _check_deepspeed_arg(deepspeed: str) -> None:
    """Exit 1 unless ``deepspeed`` is a preset name or an existing ``.json`` path."""
    import soup_cli.utils.deepspeed as ds

    if deepspeed in ds.CONFIGS:
        return
    ds_path = Path(deepspeed)
    if ds_path.exists() and ds_path.suffix == ".json":
        return
    console.print(
        f"[red]Invalid DeepSpeed config: {deepspeed}[/]\n"
        f"Options: {', '.join(ds.CONFIGS.keys())} or path to JSON file."
    )
    raise typer.Exit(1)


def _resolve_deepspeed(deepspeed: str, *, precision: str | None = None) -> str:
    """Resolve DeepSpeed config: named preset or path to JSON file.

    ``precision`` is the trainer's (``utils.deepspeed.trainer_precision``); the
    file's ``bf16`` / ``fp16`` are made to agree with it (#2266).
    """
    import soup_cli.utils.deepspeed as ds

    _check_deepspeed_arg(deepspeed)

    # Named preset
    if deepspeed in ds.CONFIGS:
        return ds.write_deepspeed_config(deepspeed, precision=precision)

    # Path to config file. Resolved the same way a preset is (#359): a config
    # that needs no run-dependent rewrite comes back by this very path, and one
    # that copied the ZeRO++ placeholders or contradicts the trainer's precision
    # is repaired into a temp copy with the change printed. The user's file is
    # never modified.
    return ds.resolve_user_deepspeed_file(str(Path(deepspeed)), precision=precision)


_MLX_CHECKPOINT_RE = re.compile(r"^(\d+)_adapters\.safetensors$")


def _highest_numbered_mlx_checkpoint(paths) -> Path | None:
    """Pick the highest step-numbered ``NNNNNNN_adapters.safetensors`` file.

    ``max()`` over the parsed step number: not a sort over whatever order
    the filesystem's ``iterdir()`` happened to enumerate (that order isn't
    guaranteed), and not a comparison of the filenames as strings (that
    would only agree with numeric order if every step number in a run
    happened to be zero-padded to the same width, which nothing here
    enforces). Keying on the parsed int makes both mistakes fail instead
    of coincidentally still returning the right file.
    """
    numbered: list[tuple[int, Path]] = []
    for path in paths:
        if not path.is_file():
            continue
        match = _MLX_CHECKPOINT_RE.match(path.name)
        if match:
            numbered.append((int(match.group(1)), path))
    if not numbered:
        return None
    return max(numbered, key=lambda pair: pair[0])[1]


def _resolve_mlx_checkpoint(resume: str, output_dir: str) -> str | None:
    """MLX-style checkpoint resolution (#634).

    mlx-lm's tuner saves step-numbered adapter snapshots
    (``NNNNNNN_adapters.safetensors``) plus a final ``adapters.safetensors``
    with no step prefix — files, not the ``checkpoint-N`` directories the
    transformers/unsloth backends write. "auto" picks the highest-numbered
    snapshot if one exists, else the final file. A direct ``resume`` value
    must point at one of these files directly.

    Takes no ``experiment_name``, unlike the transformers/unsloth resolver
    below: ``mlx_sft.py``'s ``output_dir`` is always ``Path(cfg.output)``,
    flat, never nested under it the way ``trainer/sft.py`` nests under
    ``output_dir / cfg.experiment_name``. Nesting here would look inside a
    directory MLX never writes to, and "auto" would report no checkpoint
    found on every run that sets ``experiment_name`` — the exact symptom
    #634 reported, reintroduced for a config the original fix didn't cover.
    """
    if resume.lower() == "auto":
        base = Path(output_dir)

        if not base.is_dir():
            return None

        highest = _highest_numbered_mlx_checkpoint(base.iterdir())
        if highest is not None:
            return str(highest)

        final = base / "adapters.safetensors"
        if final.is_file():
            return str(final)
        return None

    # Direct path to a specific adapter file
    checkpoint_path = Path(resume)
    if checkpoint_path.exists() and checkpoint_path.is_file():
        return str(checkpoint_path)
    return None


def _resolve_checkpoint(
    resume: str,
    output_dir: str,
    experiment_name: str | None = None,
    *,
    backend: str = "transformers",
) -> str | None:
    """Resolve the checkpoint path from --resume argument.

    If resume == "auto", find the latest checkpoint in the output directory.
    Otherwise, treat it as a direct path to a checkpoint directory.

    ``backend="mlx"`` dispatches to :func:`_resolve_mlx_checkpoint`, since MLX
    writes step-numbered adapter files rather than ``checkpoint-N``
    directories (#634) — the shape below never matches an MLX run's output.
    """
    if backend == "mlx":
        return _resolve_mlx_checkpoint(resume, output_dir)

    if resume.lower() == "auto":
        base = Path(output_dir)
        if experiment_name:
            base = base / experiment_name

        if not base.exists():
            return None

        checkpoints = sorted(
            [d for d in base.iterdir() if d.is_dir() and d.name.startswith("checkpoint-")],
            key=lambda d: int(d.name.split("-")[-1]) if d.name.split("-")[-1].isdigit() else 0,
        )
        if checkpoints:
            return str(checkpoints[-1])
        return None

    # Direct path
    checkpoint_path = Path(resume)
    if checkpoint_path.exists() and checkpoint_path.is_dir():
        return str(checkpoint_path)
    return None


def _resume_failure_reason(
    resume: str,
    output_dir: str,
    experiment_name: str | None = None,
    *,
    backend: str = "transformers",
) -> str:
    """Say which path ``_resolve_checkpoint`` searched and why it found nothing.

    The resolvers return a bare ``None`` for several different situations: a
    missing path, a path that is not a directory (or an adapter file on MLX), an
    output directory that does not exist, and one that holds no checkpoint
    entry. This re-walks the same checks, only after resolution failed, so the
    message names the path the user can fix (#2296).
    """
    from soup_cli.utils.terminal import for_terminal

    if backend == "mlx":
        if resume.lower() == "auto":
            base = Path(output_dir)
            base_text = for_terminal(output_dir)
            if not base.exists():
                return f"'{base_text}' does not exist"
            if not base.is_dir():
                return f"'{base_text}' is not a directory"
            return f"no adapter file in '{base_text}'"
        checkpoint_path = Path(resume)
        path_text = for_terminal(resume)
        if not checkpoint_path.exists():
            return f"'{path_text}' does not exist"
        return (
            "--resume on MLX takes an adapter file, "
            f"but '{path_text}' is not a file"
        )

    if resume.lower() == "auto":
        base = Path(output_dir)
        if experiment_name:
            base = base / experiment_name
        base_text = for_terminal(str(base))
        if not base.exists():
            return f"'{base_text}' does not exist"
        if not base.is_dir():
            return f"'{base_text}' is not a directory"
        return f"no checkpoint-N directory in '{base_text}'"

    checkpoint_path = Path(resume)
    path_text = for_terminal(resume)
    if not checkpoint_path.exists():
        return f"'{path_text}' does not exist"
    return f"'{path_text}' is not a directory"


def _resolve_resume_or_exit(resume: str, cfg: "SoupConfig") -> str | None:
    """Resolve ``--resume`` against ``cfg``, printing status and exiting on
    failure. Extracted out of ``train()`` (#634 review) so the
    ``backend=cfg.backend`` wiring — the entire seam the MLX checkpoint fix
    depends on — is directly testable without invoking the rest of the
    command, which needs real hardware/model loading this can be exercised
    without. Returns ``None`` only when ``resume`` itself is falsy; a
    ``resume`` value that fails to resolve exits rather than returning.
    """
    if not resume:
        return None
    refusal = _resume_refusal(cfg, "--resume")
    if refusal:
        console.print(f"[red]{refusal}[/]")
        raise typer.Exit(1)
    resume_from = _resolve_checkpoint(resume, cfg.output, cfg.experiment_name, backend=cfg.backend)
    if resume_from:
        console.print(f"[green]Resuming from:[/] {resume_from}")
    else:
        reason = _resume_failure_reason(
            resume, cfg.output, cfg.experiment_name, backend=cfg.backend
        )
        console.print(f"[red]No checkpoint found to resume from: {reason}[/]")
        raise typer.Exit(1)
    return resume_from


def _run_live_lr_sweep(
    config_path: str, schedule: list[float], trust_remote_code: bool = False,
) -> tuple[list[float], list[float]]:
    """v0.33.0 #56 — run the in-process LR sweep over the config's own model.

    Returns ``(lrs, losses)`` of equal length.

    #1203: every reason the sweep cannot run is a refusal.
    :class:`LrSweepUnavailableError` covers a config that will not load and a
    model or dataset that cannot be swept; :class:`SweepTooShortError` covers
    fewer than ``MIN_NUM_STEPS`` rows, and a loss that is non-finite from the
    first step or turns non-finite before 4 steps have run.
    This used to answer all of them with a synthetic curve shaped by the LR
    schedule alone, so a base model that does not exist exited 0 with a
    ``recommended_lr`` that described no model and no data.
    """
    from soup_cli.utils.lr_finder import LrSweepUnavailableError, SweepTooShortError

    try:
        # The refusal below quotes the reason, so the loader hands it over
        # instead of printing its own line and exiting.
        cfg = load_config(config_path, raise_unreadable=True)
    except Exception as exc:  # noqa: BLE001 — one refusal line, not a traceback
        raise LrSweepUnavailableError(
            f"--find-lr: config load failed ({exc}); no LR report was written."
        ) from exc

    try:
        return _live_lr_sweep_from_config(
            cfg, schedule, trust_remote_code=trust_remote_code,
        )
    except SweepTooShortError:
        raise
    except Exception as exc:  # noqa: BLE001 — the cause is the useful half
        raise LrSweepUnavailableError(
            f"--find-lr: live sweep unavailable ({exc}); no LR report was written."
        ) from exc


def _lr_finder_dataset_path(train) -> str:
    """#443 — LR-finder samples one representative dataset; it already
    bypasses load_dataset()/_finalize() for a lightweight sweep, so full
    interleave fidelity is out of this issue's scope. Falls back to the
    first dataset rather than crashing on a list. Extracted as its own
    function so it can be exercised directly by
    tests/test_issue443_interleave_wiring.py's enumerating test.
    """
    return train[0] if isinstance(train, list) else train


def _live_lr_sweep_from_config(
    cfg, schedule: list[float], trust_remote_code: bool = False,
) -> tuple[list[float], list[float]]:
    """Build a tiny in-process loop: load model + tokenizer + a slice of
    the train dataset, then call :func:`run_lr_sweep`. Returns the
    ``(lrs, losses)`` the sweep actually ran."""
    # v0.40.1 Part C / G12 — fix broken `load_local` import that previously
    # made the live sweep fail every time. The actual exported symbol
    # is ``load_raw_data`` (path-only loader) — we use that.
    if cfg.backend == "mlx" and cfg.task == "embedding":
        raise ValueError("MLX embedding does not support --find-lr. Use the native trainer.")

    from pathlib import Path as _Path

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from soup_cli.data.loader import load_raw_data
    from soup_cli.utils.lr_finder import (
        MIN_NUM_STEPS,
        SweepTooShortError,
        compute_lr_schedule,
        run_lr_sweep,
    )

    # #1189: one row is one sweep step, so size the sweep before the model loads.
    lr_finder_train_path = _lr_finder_dataset_path(cfg.data.train)
    rows = list(load_raw_data(_Path(lr_finder_train_path)))[: len(schedule)]
    if len(rows) < MIN_NUM_STEPS:
        row_count = f"{len(rows)} row" + ("" if len(rows) == 1 else "s")
        raise SweepTooShortError(
            f"--find-lr: the training set has {row_count}, but the sweep needs at "
            f"least {MIN_NUM_STEPS} (one row per step; --find-lr-steps {len(schedule)})"
        )
    if len(rows) < len(schedule):
        # Rebuilt over the same range: keeping the first rows' worth of the original
        # schedule would never reach the high LRs where training diverges.
        console.print(
            f"[yellow]--find-lr: the training set has {len(rows)} rows, fewer than "
            f"--find-lr-steps {len(schedule)}; sweeping {len(rows)} steps over the "
            f"same {schedule[0]:.3g} to {schedule[-1]:.3g} range.[/]"
        )
        schedule = compute_lr_schedule(schedule[0], schedule[-1], len(rows))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(
        cfg.base, trust_remote_code=trust_remote_code,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        cfg.base, trust_remote_code=trust_remote_code,
    ).to(device)
    model.train()

    def _tokenize(row):
        text = row.get("text") or row.get("prompt") or ""
        if not text and "messages" in row:
            text = " ".join(m.get("content", "") for m in row["messages"])
        enc = tokenizer(
            text or " ", return_tensors="pt", truncation=True,
            max_length=min(cfg.data.max_length or 256, 256),
            padding="max_length",
        )
        enc["labels"] = enc["input_ids"].clone()
        return {k: v.squeeze(0) for k, v in enc.items()}

    def _batched_loader():
        for row in rows:
            tok = _tokenize(row)
            yield {k: v.unsqueeze(0) for k, v in tok.items()}

    losses = run_lr_sweep(
        model=model,
        dataloader=_batched_loader(),
        schedule=schedule,
        optimizer_factory=lambda params: torch.optim.AdamW(params, lr=schedule[0]),
        device=device,
    )
    # With a row for every step, a short result means the loss went non-finite.
    if len(losses) < len(schedule):
        diverged_lr = schedule[len(losses)]
        if not losses:
            # No update has run yet, so the learning rate cannot be the cause.
            raise SweepTooShortError(
                f"--find-lr: the loss was non-finite on the first step (lr {diverged_lr:.3g}), "
                "before any update; check the training data, dtype and model rather "
                "than the LR range"
            )
        if len(losses) < MIN_NUM_STEPS:
            steps_run = f"{len(losses)} step" + ("" if len(losses) == 1 else "s")
            raise SweepTooShortError(
                f"--find-lr: the loss became non-finite at lr {diverged_lr:.3g} after "
                f"{steps_run}, too few for a recommendation (need "
                f"{MIN_NUM_STEPS}); lower --find-lr-start / --find-lr-end"
            )
        console.print(
            f"[yellow]--find-lr: the loss became non-finite at lr {diverged_lr:.3g}; "
            f"the report covers the {len(losses)} steps before it.[/]"
        )
    return schedule[: len(losses)], losses
