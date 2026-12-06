"""soup chat — interactive chat with a fine-tuned model."""

import json
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from soup_cli.utils.terminal import terminal_text

console = Console()


def chat(
    model: str = typer.Option(
        ...,
        "--model",
        "-m",
        help="Path to LoRA adapter directory or full model",
    ),
    backend: str = typer.Option(
        "transformers", "--backend", help="Text backend: transformers or mlx",
    ),
    base_model: Optional[str] = typer.Option(
        None,
        "--base",
        "-b",
        help="Base model ID. Auto-detected from adapter_config.json if not set.",
    ),
    device: Optional[str] = typer.Option(
        None,
        help="Device: cuda, mps, cpu. Auto-detected if not set.",
    ),
    max_tokens: int = typer.Option(
        512,
        "--max-tokens",
        min=1,
        help="Maximum number of tokens to generate",
    ),
    temperature: float = typer.Option(
        0.7,
        "--temperature",
        "-t",
        help="Sampling temperature (0.0 = greedy, 1.0 = creative)",
    ),
    system_prompt: Optional[str] = typer.Option(
        None,
        "--system",
        "-s",
        help="System prompt for the conversation",
    ),
    trust_remote_code: bool = typer.Option(
        False,
        "--trust-remote-code",
        help=(
            "Allow loading models that ship custom Python via auto_map. "
            "Default deny (v0.36.0). Only enable if you trust the source."
        ),
    ),
    hub: str = typer.Option(
        "hf",
        "--hub",
        help=(
            "Source hub for the base model: hf (default) / modelscope / "
            "modelers. Non-HF hubs require the matching SDK; the base model "
            "is snapshotted to a cwd-contained cache before chat starts "
            "(v0.53.10 #152)."
        ),
    ),
):
    """Chat with a fine-tuned model in the terminal."""
    from soup_cli.utils.mlx_reward import refuse_reward_artifact

    try:
        for reward_path in (model, base_model):
            if isinstance(reward_path, (str, Path)):
                refuse_reward_artifact(reward_path)
    except ValueError as exc:
        console.print(str(exc), markup=False)
        raise typer.Exit(1) from exc

    from soup_cli.utils.mlx_generation import reject_native_adapter, validate_native_options

    if backend not in ("transformers", "mlx"):
        raise typer.BadParameter("--backend must be transformers or mlx")
    try:
        if backend == "mlx":
            validate_native_options(
                temperature=temperature, max_tokens=max_tokens, device=device, hub=hub,
            )
        else:
            reject_native_adapter(model)
    except ValueError as exc:
        console.print(terminal_text(exc, "red"))
        raise typer.Exit(1) from exc

    # v0.53.10 #152 — pre-fetch base from a non-HF hub before any path
    # resolution. Local paths and HF repo IDs are passed through unchanged.
    from soup_cli.utils.mlx_embedding import refuse_embedding_cli

    refuse_embedding_cli(model, base_model)

    if hub and hub != "hf":
        from soup_cli.utils.hubs import apply_hub_to_cli_model

        try:
            model, base_model = apply_hub_to_cli_model(
                model, base_model, hub, console=console
            )
        except (TypeError, ValueError) as exc:
            console.print(terminal_text(exc, "red"))
            raise typer.Exit(code=2) from exc
        except ImportError as exc:
            console.print(terminal_text(exc, "red"))
            raise typer.Exit(code=1) from exc

    model_path = Path(model)

    if not model_path.exists():
        console.print(terminal_text(f"Model path not found: {model_path}", "red"))
        raise typer.Exit(1)

    # Detect if it's a LoRA adapter or full model
    adapter_config_path = model_path / "adapter_config.json"
    is_adapter = adapter_config_path.exists()

    if backend == "mlx":
        from soup_cli.utils.mlx_generation import load_native_model

        try:
            model_obj, tokenizer = load_native_model(
                str(model_path), base_model, trust_remote_code=trust_remote_code,
                allow_vocab_expansion=True,
            )
        except (ImportError, OSError, ValueError) as exc:
            console.print(terminal_text(exc, "red"))
            raise typer.Exit(1) from exc
    else:
        # Resolve base model
        if is_adapter and not base_model:
            base_model = _detect_base_model(adapter_config_path)
            if not base_model:
                console.print(
                    "[red]Cannot detect base model from adapter_config.json.[/]\n"
                    "Please specify with [bold]--base[/] flag."
                )
                raise typer.Exit(1)

        # Detect device
        if not device:
            from soup_cli.utils.gpu import detect_device

            device, _ = detect_device()

        console.print(
            Panel(
                Text.assemble(
                    "Model:  ", terminal_text(model_path, "bold"), "\n",
                    Text.assemble("Base:   ", terminal_text(base_model, "bold"), "\n")
                    if is_adapter else "",
                    "Device: ", terminal_text(device, "bold"), "\n",
                    "Type:   ", ("LoRA adapter" if is_adapter else "Full model", "bold"),
                ),
                title="Loading model",
            )
        )

        # Resolve --trust-remote-code (v0.36.0 Part B). Uses the base model id
        # for LoRA adapters since that's what gets executed; otherwise the
        # local model path.
        from soup_cli.utils.trust_remote import (
            model_requires_trust_remote_code,
            resolve_trust_remote_code,
        )

        probe_target = base_model or str(model_path)
        requires = model_requires_trust_remote_code(str(model_path)) or False
        resolved_trust = resolve_trust_remote_code(
            probe_target,
            requested=trust_remote_code,
            console=console,
            requires_remote_code=requires,
        )

        # Load model + tokenizer
        model_obj, tokenizer = _load_model(
            model_path=str(model_path),
            base_model=base_model,
            is_adapter=is_adapter,
            device=device,
            trust_remote_code=resolved_trust,
        )

    console.print("[bold green]Model loaded![/] Type your message. Commands:")
    console.print("  [dim]/quit[/]  - exit chat")
    console.print("  [dim]/clear[/] - reset conversation history")
    console.print("  [dim]/system <text>[/] - set system prompt")
    console.print()

    # Chat loop
    history = []
    if system_prompt:
        history.append({"role": "system", "content": system_prompt})

    while True:
        try:
            user_input = console.input("[bold blue]You:[/] ")
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Goodbye![/]")
            break

        user_input = user_input.strip()
        if not user_input:
            continue

        # Handle commands
        if user_input.lower() == "/quit":
            console.print("[dim]Goodbye![/]")
            break
        elif user_input.lower() == "/clear":
            history = []
            if system_prompt:
                history.append({"role": "system", "content": system_prompt})
            console.print("[dim]Conversation cleared.[/]\n")
            continue
        elif user_input.lower().startswith("/system "):
            new_system = user_input[8:].strip()
            # Remove old system prompt if exists
            history = [msg for msg in history if msg["role"] != "system"]
            history.insert(0, {"role": "system", "content": new_system})
            console.print(terminal_text(f"System prompt set: {new_system}\n", "dim"))
            continue

        # Add user message
        history.append({"role": "user", "content": user_input})

        # Generate response
        try:
            if backend == "mlx":
                from soup_cli.utils.mlx_generation import generate_native

                response, _ = generate_native(
                    model_obj, tokenizer, history,
                    max_tokens=max_tokens, temperature=temperature,
                )
            else:
                response = _generate(
                    model_obj, tokenizer, history,
                    max_tokens=max_tokens, temperature=temperature,
                )
        except (KeyboardInterrupt, EOFError):
            if backend != "mlx":
                raise
            console.print("\n[dim]Goodbye![/]")
            break

        history.append({"role": "assistant", "content": response})
        console.print(Text.assemble(("Assistant:", "bold green"), " ",
                                    terminal_text(response), "\n"))


def _detect_base_model(adapter_config_path: Path) -> Optional[str]:
    """Read base_model_name_or_path from adapter_config.json."""
    try:
        with open(adapter_config_path, encoding="utf-8") as f:
            config = json.load(f)
        from soup_cli.utils.mlx_reward import refuse_reward_artifact

        base = config.get("base_model_name_or_path")
        if isinstance(base, str):
            refuse_reward_artifact(base)
        return base
    except (json.JSONDecodeError, OSError):
        return None


def _load_model(
    model_path: str,
    base_model: Optional[str],
    is_adapter: bool,
    device: str,
    trust_remote_code: bool = False,
):
    """Load model and tokenizer. Supports LoRA adapters and full models."""
    from soup_cli.utils.mlx_embedding import refuse_embedding_artifact

    refuse_embedding_artifact(model_path)
    refuse_embedding_artifact(base_model)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    from soup_cli.utils.gpu import resolve_inference_device_map_and_dtype

    device_map, torch_dtype = resolve_inference_device_map_and_dtype(device)

    if is_adapter:
        from peft import PeftModel

        from soup_cli.utils.adapter_vocab import prepare_adapter_vocab

        console.print("[dim]Loading tokenizer...[/]")
        prefetched_tokenizer = None
        if not Path(model_path).exists() or Path(model_path, "tokenizer_config.json").exists():
            prefetched_tokenizer = AutoTokenizer.from_pretrained(
                model_path, trust_remote_code=trust_remote_code
            )
        console.print(terminal_text(f"Loading base model: {base_model}...", "dim"))
        base = AutoModelForCausalLM.from_pretrained(
            base_model,
            trust_remote_code=trust_remote_code,
            device_map=device_map,
            dtype=torch_dtype,
        )
        tokenizer = prepare_adapter_vocab(
            base, model_path, base_model, tokenizer=prefetched_tokenizer,
            trust_remote_code=trust_remote_code,
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        console.print(terminal_text(f"Loading LoRA adapter: {model_path}...", "dim"))
        model_obj = PeftModel.from_pretrained(base, model_path)
    else:
        console.print("[dim]Loading tokenizer...[/]")
        tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=trust_remote_code
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        console.print(terminal_text(f"Loading model: {model_path}...", "dim"))
        model_obj = AutoModelForCausalLM.from_pretrained(
            model_path,
            trust_remote_code=trust_remote_code,
            device_map=device_map,
            dtype=torch_dtype,
        )

    model_obj.eval()
    return model_obj, tokenizer


def _generate(
    model,
    tokenizer,
    messages: list[dict],
    max_tokens: int = 512,
    temperature: float = 0.7,
) -> str:
    """Generate a response from the model given message history."""
    import torch

    from soup_cli.utils.vllm import encode_chat_prompt

    inputs = encode_chat_prompt(
        messages, tokenizer, fallback_on_error=False, return_tensors="pt"
    )
    input_ids = inputs["input_ids"].to(model.device)
    attention_mask = inputs["attention_mask"].to(model.device)

    with torch.no_grad():
        gen_kwargs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "max_new_tokens": max_tokens,
            "do_sample": temperature > 0,
            "pad_token_id": tokenizer.pad_token_id,
        }
        if temperature > 0:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = 0.9

        outputs = model.generate(**gen_kwargs)

    # Decode only new tokens
    new_tokens = outputs[0][input_ids.shape[1]:]
    response = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    return response
