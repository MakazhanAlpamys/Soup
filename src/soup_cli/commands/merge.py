"""soup merge — merge LoRA adapter with base model into a full model."""

import json
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from soup_cli.utils.terminal import terminal_text

console = Console()


def merge(
    ctx: typer.Context = None,
    adapter: str = typer.Option(
        ...,
        "--adapter",
        "-a",
        help="Path to the LoRA adapter directory",
    ),
    backend: str = typer.Option(
        "transformers", "--backend", help="Merge backend: transformers or mlx",
    ),
    dequantize: bool = typer.Option(
        False, "--dequantize", help="Explicitly dequantize an MLX base for dense fused output",
    ),
    base: Optional[str] = typer.Option(
        None,
        "--base",
        "-b",
        help="Base model ID. Auto-detected from adapter_config.json if not set.",
    ),
    output: str = typer.Option(
        "./merged",
        "--output",
        "-o",
        help="Output directory for the merged model",
    ),
    dtype: str = typer.Option(
        "float16",
        "--dtype",
        help="Data type for the merged model: float16, bfloat16, float32",
    ),
    trust_remote_code: bool = typer.Option(
        False,
        "--trust-remote-code",
        help=(
            "Allow loading models that ship custom Python via auto_map. "
            "Default deny (v0.36.0). Only enable if you trust the source."
        ),
    ),
    save_format: str = typer.Option(
        "fp16",
        "--save-format",
        help=(
            "Merged-checkpoint save format. fp16 (default) writes a "
            "standard fp16 merge. 4bit / 4bit_forced write a single "
            "BNB-4bit-quantized merge without the dequant-merge-requant "
            "cycle (v0.53.1 #142)."
        ),
    ),
    double_quant: bool = typer.Option(
        True,
        "--double-quant/--no-double-quant",
        help=(
            "BNB double-quantization for the 4bit / 4bit_forced save formats "
            "(#321). Default on, matching the training loaders; pass "
            "--no-double-quant to disable. Ignored for the fp16 save format."
        ),
    ),
    low_memory: bool = typer.Option(
        False,
        "--low-memory",
        help=(
            "Merge tensor by tensor straight from the base safetensors files "
            "instead of loading the whole model into RAM. Needs the fp16 save "
            "format and a plain LoRA adapter."
        ),
    ),
    hub: str = typer.Option(
        "hf",
        "--hub",
        help=(
            "Source hub for the base model: hf (default) / modelscope / "
            "modelers. Non-HF hubs require the matching SDK (v0.53.10 #152)."
        ),
    ),
):
    """Merge a LoRA adapter with its base model into a full model."""
    from soup_cli.utils.mlx_reward import refuse_reward_artifact

    try:
        for reward_path in (adapter, base):
            if isinstance(reward_path, (str, Path)):
                refuse_reward_artifact(reward_path)
    except ValueError as exc:
        console.print(terminal_text(exc))
        raise typer.Exit(1) from exc

    from soup_cli.utils.mlx_generation import reject_native_adapter

    if backend not in ("transformers", "mlx"):
        raise typer.BadParameter("--backend must be transformers or mlx")
    if backend == "mlx":
        from soup_cli.utils.mlx_merge import merge_native_adapter
        from soup_cli.utils.typer_compat import ParameterSource

        try:
            from soup_cli.utils.save_formats import validate_merge_save_format

            if validate_merge_save_format(save_format) != "fp16":
                raise ValueError("MLX merge supports dense --save-format fp16 only")
            if hub != "hf":
                raise ValueError("MLX merge supports --hub hf only")
            if low_memory:
                raise ValueError("MLX merge does not support --low-memory; it loads the full model")
            if ctx is not None and ctx.get_parameter_source("double_quant") not in (
                None, ParameterSource.DEFAULT,
            ):
                raise ValueError("MLX merge does not accept BNB --double-quant controls")
            output_path = merge_native_adapter(
                adapter, output, base=base, dtype=dtype, dequantize=dequantize,
                trust_remote_code=trust_remote_code,
            )
        except KeyboardInterrupt as exc:
            console.print("[red]MLX merge interrupted; no incomplete checkpoint published[/]")
            raise typer.Exit(130) from exc
        except Exception as exc:
            console.print(terminal_text(f"MLX merge failed: {exc}", "red"))
            raise typer.Exit(1) from exc
        console.print(Panel(
            Text.assemble(
                "Output: ", terminal_text(output_path, "bold"),
                "\nDtype: ", terminal_text(dtype, "bold"),
                "\nStandalone dense MLX checkpoint; use soup infer --backend mlx.",
            ),
            title="[bold green]Merge Complete![/]",
        ))
        return
    try:
        if dequantize:
            raise ValueError("--dequantize requires --backend mlx")
        reject_native_adapter(adapter)
    except ValueError as exc:
        console.print(terminal_text(exc, "red"))
        raise typer.Exit(1) from exc
    # v0.53.10 #152 — pre-fetch the base model from a non-HF hub. The local
    # adapter dir is left untouched; only the base repo id is rewritten.
    from soup_cli.utils.mlx_embedding import refuse_embedding_cli

    refuse_embedding_cli(adapter, base)

    if hub and hub != "hf":
        from soup_cli.utils.hubs import apply_hub_to_cli_model

        try:
            _, base = apply_hub_to_cli_model(adapter, base, hub, console=console)
        except (TypeError, ValueError) as exc:
            console.print(terminal_text(exc, "red"))
            raise typer.Exit(code=2) from exc
        except ImportError as exc:
            console.print(terminal_text(exc, "red"))
            raise typer.Exit(code=1) from exc

    # v0.53.1 #142 — validate save_format up front
    from soup_cli.utils.save_formats import validate_merge_save_format
    try:
        save_format_canonical = validate_merge_save_format(save_format)
    except (TypeError, ValueError) as exc:
        console.print(terminal_text(exc, "red"))
        raise typer.Exit(2)

    # v0.53.1 — early cwd containment on --output (security review M4).
    # Mirrors v0.20.0 / v0.40.2 policy: containment check fires at the CLI
    # boundary, not deferred to the deeper helper.
    from soup_cli.utils.paths import is_under_cwd as _is_under_cwd
    if not _is_under_cwd(output):
        console.print(terminal_text(f"--output {output!r} must stay under cwd", "red"))
        raise typer.Exit(2)
    adapter_path = Path(adapter)

    if low_memory and save_format_canonical != "fp16":
        console.print("[red]--low-memory only supports --save-format fp16[/]")
        raise typer.Exit(2)

    # --- Validate adapter ---
    if not adapter_path.exists():
        console.print(terminal_text(f"Adapter path not found: {adapter_path}", "red"))
        raise typer.Exit(1)

    adapter_config_path = adapter_path / "adapter_config.json"
    if not adapter_config_path.exists():
        console.print(Text.assemble(
            terminal_text(f"Not a LoRA adapter: {adapter_path}", "red"),
            "\nExpected adapter_config.json in the directory.",
        ))
        raise typer.Exit(1)

    if (adapter_path / "added_tokens.safetensors").exists():
        console.print(
            "[red]soup merge does not support adapters with expanded vocabularies (#3089).[/]"
        )
        raise typer.Exit(1)
    try:
        cfg_data = json.loads(adapter_config_path.read_text(encoding="utf-8-sig"))
        if isinstance(cfg_data, dict) and cfg_data.get("vocab_expansion"):
            console.print(
                "[red]soup merge does not support adapters with expanded vocabularies (#3089).[/]"
            )
            raise typer.Exit(1)
    except (OSError, ValueError):
        pass

    # --- Resolve base model ---
    if not base:
        base = _detect_base_model(adapter_config_path)
        if not base:
            console.print(
                "[red]Cannot detect base model from adapter_config.json.[/]\n"
                "Please specify with [bold]--base[/] flag."
            )
            raise typer.Exit(1)

    # --- Validate dtype ---
    valid_dtypes = ("float16", "bfloat16", "float32")
    if dtype not in valid_dtypes:
        console.print(terminal_text(
            f"Invalid dtype: {dtype}. Must be one of: {', '.join(valid_dtypes)}", "red",
        ))
        raise typer.Exit(1)

    output_path = Path(output)

    console.print(
        Panel(
            Text.assemble(
                "Adapter: ", terminal_text(adapter_path, "bold"),
                "\nBase:    ", terminal_text(base, "bold"),
                "\nOutput:  ", terminal_text(output_path, "bold"),
                "\nDtype:   ", (dtype, "bold"),
            ),
            title="Merge Plan",
        )
    )

    if low_memory:
        _merge_low_memory(adapter_path, base, output_path, dtype, trust_remote_code)
        _report_complete(output_path)
        return

    # --- Merge ---
    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        model_dtype = dtype_map[dtype]

        from soup_cli.utils.trust_remote import (
            model_requires_trust_remote_code,
            resolve_trust_remote_code,
        )

        requires = model_requires_trust_remote_code(str(adapter_path)) or False
        trc = resolve_trust_remote_code(
            base,
            requested=trust_remote_code,
            console=console,
            requires_remote_code=requires,
        )

        # The merged checkpoint takes its tokenizer from the adapter directory.
        # Load it before the base model and before anything is written, so an
        # adapter directory without usable tokenizer files fails here instead of
        # leaving merged weights with no tokenizer in --output.
        console.print("[dim]Loading tokenizer from the adapter...[/]")
        tokenizer = AutoTokenizer.from_pretrained(
            str(adapter_path), trust_remote_code=trc
        )

        console.print(terminal_text(f"Loading base model: {base}...", "dim"))
        from soup_cli.utils.run_provenance import recorded_base_kwargs

        revision_kwargs = recorded_base_kwargs(adapter_path, base)
        if revision_kwargs:
            console.print(f"[dim]Base revision: {revision_kwargs['revision']} (recorded run)[/]")
        else:
            console.print("[dim]Base revision: unknown (legacy, local source or base override)[/]")
        model = AutoModelForCausalLM.from_pretrained(
            base,
            dtype=model_dtype,
            trust_remote_code=trc,
            device_map="cpu",
            **revision_kwargs,
        )

        from soup_cli.utils.adapter_vocab import prepare_adapter_vocab

        tokenizer = prepare_adapter_vocab(
            model, str(adapter_path), base, tokenizer=tokenizer,
            trust_remote_code=trc, revision_kwargs=revision_kwargs,
        )
        console.print(terminal_text(f"Loading LoRA adapter: {adapter_path}...", "dim"))
        model = PeftModel.from_pretrained(model, str(adapter_path))

        console.print("[dim]Merging weights...[/]")
        model = model.merge_and_unload()

        if save_format_canonical == "fp16":
            console.print(terminal_text(f"Saving merged model to {output_path}...", "dim"))
            output_path.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(output_path))

            console.print("[dim]Saving tokenizer...[/]")
            tokenizer.save_pretrained(str(output_path))
        else:
            # v0.53.1 #142 — 4bit / 4bit_forced merged checkpoint.
            # Two-stage: first write an fp16 merge to a tempdir, then
            # reload with BNB-4bit config and save to output.
            import tempfile

            from soup_cli.utils.save_formats import merge_4bit

            with tempfile.TemporaryDirectory(
                prefix=".soup_4bit_merge_", dir=str(Path.cwd()),
            ) as staged:
                staged_path = Path(staged)
                console.print(
                    f"[dim]Staging fp16 merge in {staged_path.name}...[/]"
                )
                model.save_pretrained(str(staged_path))
                tokenizer.save_pretrained(str(staged_path))

                # Free the in-memory fp16 model before reloading 4bit
                del model
                console.print(terminal_text(
                    f"Re-loading + saving BNB-4bit merge ({save_format_canonical}) to "
                    f"{output_path}...",
                    "dim",
                ))
                merge_4bit(
                    merged_dir=str(staged_path),
                    output_dir=str(output_path),
                    forced=(save_format_canonical == "4bit_forced"),
                    dtype="bfloat16" if dtype == "bfloat16" else "float16",
                    double_quant=double_quant,
                    trust_remote_code=trc,
                )

    except ImportError as exc:
        console.print(terminal_text(f"Missing dependency: {exc}", "red"))
        console.print("Run: [bold]pip install torch transformers peft[/]")
        raise typer.Exit(1)
    except Exception as exc:
        console.print(terminal_text(f"Merge failed: {exc}", "red"))
        raise typer.Exit(1)

    _report_complete(output_path)


def _merge_low_memory(
    adapter_path: Path,
    base: str,
    output_path: Path,
    dtype: str,
    trust_remote_code: bool,
) -> None:
    try:
        from soup_cli.utils.lowmem_merge import (  # noqa: I001
            LowMemoryMergeError,
            hub_snapshot_revision,
            hub_support_patterns,
            hub_weight_patterns,
            merge_low_memory,
        )
        from transformers import AutoTokenizer
        from soup_cli.utils.trust_remote import (
            model_requires_trust_remote_code,
            resolve_trust_remote_code,
        )

        trc = resolve_trust_remote_code(
            base,
            requested=trust_remote_code,
            console=console,
            requires_remote_code=model_requires_trust_remote_code(str(adapter_path)) or False,
        )

        from soup_cli.utils.run_provenance import recorded_base_kwargs

        revision_kwargs = recorded_base_kwargs(adapter_path, base)
        if revision_kwargs:
            console.print(f"[dim]Base revision: {revision_kwargs['revision']} (recorded run)[/]")
        else:
            console.print("[dim]Base revision: unknown (legacy, local source or base override)[/]")

        if Path(base).is_dir():
            base_dir = Path(base)
        else:
            from soup_cli.utils.hubs import snapshot_download

            console.print(terminal_text(f"Fetching base weights: {base}...", "dim"))
            # #2856: the index and support files first, then the weights the local
            # rule reads from them, both from one commit.
            support = hub_support_patterns(trc)
            revision = revision_kwargs.get("revision")
            base_dir = Path(
                snapshot_download(
                    base, cache_dir=None, allow_patterns=support, revision=revision
                )
            )
            revision = revision or hub_snapshot_revision(base_dir)
            weights = hub_weight_patterns(base_dir)
            if weights is not None:
                allow_patterns, ignore_patterns = weights
                base_dir = Path(
                    snapshot_download(
                        base,
                        cache_dir=None,
                        allow_patterns=[*allow_patterns, *support],
                        ignore_patterns=ignore_patterns or None,
                        revision=revision,
                    )
                )

        def save_tokenizer(staging: Path) -> None:
            console.print("[dim]Saving tokenizer...[/]")
            AutoTokenizer.from_pretrained(
                str(adapter_path), trust_remote_code=trc
            ).save_pretrained(str(staging))

        merge_low_memory(
            base_dir,
            adapter_path,
            output_path,
            dtype,
            progress=lambda message: console.print(terminal_text(message, "dim")),
            finalize=save_tokenizer,
            trust_remote_code=trc,
        )
    except LowMemoryMergeError as exc:
        console.print(Text.assemble(
            terminal_text(f"Low-memory merge not possible: {exc}", "red"),
            "\nRun again without ", ("--low-memory", "bold"), ".",
        ))
        raise typer.Exit(1)
    except ImportError as exc:
        console.print(terminal_text(f"Missing dependency: {exc}", "red"))
        console.print("Run: [bold]pip install torch transformers safetensors[/]")
        raise typer.Exit(1)
    except Exception as exc:
        console.print(terminal_text(f"Merge failed: {exc}", "red"))
        raise typer.Exit(1)


def _report_complete(output_path: Path) -> None:
    total_size = sum(f.stat().st_size for f in output_path.rglob("*") if f.is_file())
    size_str = _format_size(total_size)

    console.print(
        Panel(
            Text.assemble(
                "Output: ", terminal_text(output_path, "bold"),
                "\nSize:   ", (size_str, "bold"),
                "\n\nNext steps:\n  ",
                terminal_text(f"soup chat --model {output_path}", "bold"),
                "\n  ", terminal_text(f"soup push --model {output_path} --repo user/model", "bold"),
                "\n  ", terminal_text(f"soup export --model {output_path} --format gguf", "bold"),
            ),
            title="[bold green]Merge Complete![/]",
        )
    )


def _detect_base_model(adapter_config_path: Path) -> Optional[str]:
    """Read base_model_name_or_path from adapter_config.json."""
    try:
        with open(adapter_config_path, encoding="utf-8-sig") as f:
            config = json.load(f)
        if not isinstance(config, dict):
            return None
        from soup_cli.utils.mlx_reward import refuse_reward_artifact

        base = config.get("base_model_name_or_path")
        if isinstance(base, str):
            refuse_reward_artifact(base)
        return base
    except (json.JSONDecodeError, OSError, UnicodeDecodeError, AttributeError):
        return None


def _format_size(size_bytes: int) -> str:
    """Format bytes into human-readable string."""
    for unit in ("B", "KB", "MB", "GB"):
        if size_bytes < 1024:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.1f} TB"
