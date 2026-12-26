"""soup serve — local inference server with OpenAI-compatible API."""

import contextlib
import functools
import json
import logging
import os
import re
import subprocess
import threading
import time
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Dict, List, Optional

import typer
from rich.console import Console
from rich.panel import Panel

from soup_cli.utils.stop_strings import StopFilter, StopStringError, cut_at_stop, parse_stop
from soup_cli.utils.terminal import for_terminal

logger = logging.getLogger(__name__)

console = Console()

#: Response header (and body field ``response_id``) carrying the id of an answer.
_RESPONSE_ID_HEADER = "X-Response-Id"


def _validate_adapter_name(name: str) -> bool:
    """Validate adapter name: alphanumeric + hyphens only."""
    if not name:
        return False
    return bool(re.match(r'^[a-zA-Z0-9][a-zA-Z0-9\-]*$', name))


def _validate_adapter_path(path: str, cwd: Optional[str] = None) -> bool:
    """Validate adapter path: must exist and stay under cwd."""
    # realpath + commonpath containment (is_under) — Path.resolve() +
    # relative_to() breaks on Windows 8.3 short names.
    from soup_cli.utils.paths import is_under

    if cwd is None:
        cwd = str(Path.cwd())
    if not is_under(path, cwd):
        return False
    try:
        return Path(path).resolve().exists()
    except OSError:
        return False


def _parse_adapters(adapters: Optional[List[str]]) -> Dict[str, str]:
    """Parse adapter name=path pairs from CLI flag.

    Returns dict mapping adapter name → path string.
    Raises ValueError on invalid format.
    """
    if not adapters:
        return {}
    result = {}
    for item in adapters:
        if "=" not in item:
            raise ValueError(
                f"Invalid adapter format: '{item}'. Expected key=path format."
            )
        name, path = item.split("=", 1)
        from soup_cli.utils.mlx_reward import refuse_reward_artifact

        refuse_reward_artifact(path.strip())
        result[name.strip()] = path.strip()
    return result


def serve(
    model: str = typer.Option(
        ...,
        "--model",
        "-m",
        help="Path to LoRA adapter directory or full model",
    ),
    base_model: Optional[str] = typer.Option(
        None,
        "--base",
        "-b",
        help="Base model ID. Auto-detected from adapter_config.json if not set.",
    ),
    port: int = typer.Option(
        8000,
        "--port",
        "-p",
        help="Port to serve on",
    ),
    host: str = typer.Option(
        "127.0.0.1",
        "--host",
        help=(
            "Host to bind to. Defaults to loopback (127.0.0.1). Any other host "
            "needs --tool-auth-token, which is checked on the tool, thumbs, feedback "
            "and adapter routes only: the generation routes take no token."
        ),
    ),
    device: Optional[str] = typer.Option(
        None,
        "--device",
        help=(
            "Device: cuda, cuda:<index>, mps or cpu. Auto-detected if not set. "
            "With the transformers backend, cpu loads on the CPU in float32 "
            "(unless --kv-cache-type bf16/f16 picks the dtype); cuda:<index> "
            "and mps are pinned to that device; cuda uses device_map=auto, "
            "all in float16."
        ),
    ),
    max_tokens_default: int = typer.Option(
        512,
        "--max-tokens",
        help="Default max tokens for generation (1 to 16384)",
    ),
    backend: str = typer.Option(
        "transformers",
        "--backend",
        help="Inference backend: transformers (default), vllm, sglang, mii, or mlx",
    ),
    tensor_parallel: int = typer.Option(
        1,
        "--tensor-parallel",
        "--tp",
        help="Number of GPUs for tensor parallelism (vLLM only)",
    ),
    gpu_memory_utilization: float = typer.Option(
        0.9,
        "--gpu-memory",
        help="Fraction of GPU memory to use (vLLM only, 0.0-1.0)",
    ),
    max_model_len: Optional[int] = typer.Option(
        None,
        "--max-model-len",
        # NOTE: deliberately no ``min=`` — click renders it as an
        # "INTEGER RANGE [x>=1]" metavar, which widens the type column and
        # truncates every other option name in ``serve --help``. Bounds are
        # checked in the body instead.
        help=(
            "Maximum sequence length for the vLLM engine (vLLM only). Lower "
            "this when the engine refuses to start because the KV cache does "
            "not fit. Default: the model's own maximum."
        ),
    ),
    speculative_model: Optional[str] = typer.Option(
        None,
        "--speculative-decoding",
        help="Draft model for speculative decoding (smaller/faster model ID or path)",
    ),
    num_speculative_tokens: int = typer.Option(
        5,
        "--num-speculative-tokens",
        help="Number of tokens the draft model generates per step (speculative decoding)",
    ),
    adapters: Optional[List[str]] = typer.Option(
        None,
        "--adapters",
        help="LoRA adapters as name=path pairs (repeatable). E.g. chat=./chat-adapter",
    ),
    adapter_dir: Optional[str] = typer.Option(
        None,
        "--adapter-dir",
        help=(
            "Directory runtime adapters may be loaded from through POST "
            "/v1/adapters/load (needs --tool-auth-token). Not set: the route is off."
        ),
    ),
    prefix_cache: bool = typer.Option(
        False,
        "--prefix-cache",
        help="Enable vLLM prefix caching for shared system prompts (RAG/agent workloads).",
    ),
    auto_spec: bool = typer.Option(
        False,
        "--auto-spec",
        help="Auto-pair draft model for speculative decoding based on target model.",
    ),
    structured_output: str = typer.Option(
        "off",
        "--structured-output",
        help="Constrain generation: off (default) | json | regex.",
    ),
    json_schema: Optional[str] = typer.Option(
        None,
        "--json-schema",
        help="Path to JSON schema file (used with --structured-output json).",
    ),
    regex_pattern: Optional[str] = typer.Option(
        None,
        "--regex-pattern",
        help="Regex pattern (used with --structured-output regex).",
    ),
    dashboard: bool = typer.Option(
        False,
        "--dashboard",
        help="Enable live continuous-batching dashboard + /metrics endpoint.",
    ),
    trace: bool = typer.Option(
        False,
        "--trace",
        help="Enable OpenTelemetry request tracing (requires opentelemetry-sdk).",
    ),
    trace_endpoint: Optional[str] = typer.Option(
        None,
        "--trace-endpoint",
        help="OTLP endpoint URL (default: http://localhost:4317).",
    ),
    auto_quant: bool = typer.Option(
        False,
        "--auto-quant",
        help=(
            "Unavailable until Soup can measure each loaded candidate; "
            "the command refuses instead of guessing a format."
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
    trace_log: Optional[str] = typer.Option(
        None,
        "--trace-log",
        help=(
            "Append one conversation record per answer (the v1 format of "
            "docs/loop-formats.md) to JSONL at this path. Path must stay under "
            "cwd. Rotates at 100 MB (one backup retained). Added in v0.40.3 (#33)."
        ),
    ),
    trace_log_cap_mb: int = typer.Option(
        100,
        "--trace-log-cap-mb",
        help="Rotation cap in MB for --trace-log (1 - 10000). Default 100.",
    ),
    record_thumbs: Optional[str] = typer.Option(
        None,
        "--record-thumbs",
        help=(
            "Auto-capture thumbs-up/down feedback into a local-rl SQLite at "
            "this path via POST /v1/thumbs. Path must stay under cwd. "
            "Transformers backend only. v0.71.1 (#230)."
        ),
    ),
    feedback_log: Optional[str] = typer.Option(
        None,
        "--feedback-log",
        help=(
            "Append feedback (POST /v1/feedback) as JSONL records to this path; "
            "must stay under cwd."
        ),
    ),
    reasoning_parser: Optional[str] = typer.Option(
        None,
        "--reasoning-parser",
        help=(
            "Strip reasoning-trace blocks from responses. One of: "
            "deepseek-r1 | qwen3 | phi4 | openthinker. v0.53.9 #98."
        ),
    ),
    steer: Optional[str] = typer.Option(
        None,
        "--steer",
        help=(
            "Apply a stored activation-steering vector at decode time "
            "(CAA / ITI / RepE). Pass the name registered via "
            "`soup steer train`; the transformers backend installs the "
            "decode hook after loading the model."
        ),
    ),
    steer_strength: float = typer.Option(
        1.0,
        "--steer-strength",
        help=(
            "Steering strength multiplier (|s| <= 10.0). Ignored when "
            "--steer is unset."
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
    bank: Optional[str] = typer.Option(
        None,
        "--bank",
        help=(
            "Path to a VeRA / VB-LoRA vector bank (JSON). Multi-tenant LoRA "
            "serving at MB-per-user: the per-token delta is v_u ⊙ Px, routed "
            "by the X-User-Id request header. Requires --backend transformers. "
            "(v0.71.12 #221)"
        ),
    ),
    bank_strength: float = typer.Option(
        1.0,
        "--bank-strength",
        help="Vector-bank delta strength multiplier. Ignored when --bank is unset.",
    ),
    mole: Optional[str] = typer.Option(
        None,
        "--mole",
        help=(
            "Path to a MoLE training output dir (mole_gate.pt + "
            "mole_manifest.json). Serves the base + N frozen task LoRAs with "
            "per-token gate blending at decode time. Requires --backend "
            "transformers; not combinable with --bank / --steer / --adapters. "
            "(v0.71.17 #259)"
        ),
    ),
    kv_cache_type: Optional[str] = typer.Option(
        None,
        "--kv-cache-type",
        help=(
            "KV-cache type for decoding, on --backend transformers only: q8_0 "
            "(8-bit quantized cache, needs hqq), bf16 or f16 (cache dtype). fp8 is "
            "refused on every backend, Hopper GPUs included, and every other "
            "backend refuses this option. v0.71.14 (#140)."
        ),
    ),
    tool_auth_token: Optional[str] = typer.Option(
        None,
        "--tool-auth-token",
        envvar="SOUP_TOOL_AUTH_TOKEN",
        help=(
            "Require 'Authorization: Bearer <token>' on the tool endpoints "
            "(/v1/tools/python, /v1/tools/bash, /v1/tools/web_search), and on "
            "/v1/thumbs, /v1/feedback and the adapter routes (/v1/adapters, "
            "/v1/adapters/activate/<name>, /v1/adapters/deactivate). Without it, "
            "/v1/tools/python and /v1/tools/bash answer 401 on every bind and a "
            "non-loopback --host is refused. 16-128 characters of A-Z, a-z, 0-9, "
            "'_' and '-', as secrets.token_urlsafe(32) makes."
        ),
    ),
):
    """Start a local inference server with OpenAI-compatible API."""
    from soup_cli.utils.mlx_reward import refuse_reward_artifact

    try:
        for reward_path in (model, base_model, speculative_model):
            if isinstance(reward_path, (str, Path)):
                refuse_reward_artifact(reward_path)
    except ValueError as exc:
        console.print(str(exc), markup=False)
        raise typer.Exit(1) from exc

    # The token rule `soup ui` and `soup mcp serve` apply, checked before anything
    # else on every bind. An empty value is no token: the bind check below says so.
    if tool_auth_token:
        _require_token_rule(tool_auth_token)
    # Security: the server exposes code-exec tool endpoints (/v1/tools/python, /v1/tools/bash).
    # Binding a non-loopback host without a tool auth token exposes unauthenticated code execution.
    if host not in {"127.0.0.1", "localhost", "::1"} and not tool_auth_token:
        from rich.markup import escape as _rich_escape

        console.print(
            f"[red]Error:[/] binding non-loopback host '{_rich_escape(str(host))}' "
            "requires [bold]--tool-auth-token <secret>[/] to protect code-execution "
            "tool endpoints (/v1/tools/bash, /v1/tools/python)."
        )
        raise typer.Exit(code=2)
    from soup_cli.utils.mlx_embedding import refuse_embedding_cli

    refuse_embedding_cli(model, base_model)

    # The token that check asks for does not cover every route: say which.
    for _notice in _non_loopback_notices(host, backend):
        console.print(f"[yellow]Note:[/] {_notice}")
    # #2730 — every backend uses --max-tokens for a request that omits
    # max_tokens. 0 or a negative value let the server start and then fail each
    # such request with a 500; a value above 16384 gave such a request more than
    # the per-request cap (``ChatCompletionRequest.max_tokens``, le=16384) lets
    # a request ask for. Refused here, before any backend branch or model load,
    # so the message reads the same on every backend. Checked in the body rather
    # than with ``min=``/``max=``, for the --help width reason given at
    # --max-model-len. Exit 2, as for the other bad option values here.
    if not 1 <= max_tokens_default <= 16384:
        console.print(
            f"[red]--max-tokens:[/] must be between 1 and 16384 (got {max_tokens_default})."
        )
        raise typer.Exit(2)

    if backend.lower() == "mlx":
        from soup_cli.utils.mlx_serve import validate_serve_options, validate_serve_paths

        try:
            validate_serve_options({
                "--device": (device, None), "--hub": (hub, "hf"),
                "--tensor-parallel": (tensor_parallel, 1),
                "--gpu-memory": (gpu_memory_utilization, 0.9),
                "--max-model-len": (max_model_len, None),
                "--speculative-decoding": (speculative_model, None),
                "--num-speculative-tokens": (num_speculative_tokens, 5),
                "--adapters": (adapters, None), "--adapter-dir": (adapter_dir, None),
                "--prefix-cache": (prefix_cache, False),
                "--auto-spec": (auto_spec, False),
                "--structured-output": (structured_output, "off"),
                "--json-schema": (json_schema, None), "--regex-pattern": (regex_pattern, None),
                "--dashboard": (dashboard, False), "--trace": (trace, False),
                "--trace-endpoint": (trace_endpoint, None), "--auto-quant": (auto_quant, False),
                "--trace-log": (trace_log, None), "--trace-log-cap-mb": (trace_log_cap_mb, 100),
                "--record-thumbs": (record_thumbs, None), "--feedback-log": (feedback_log, None),
                "--reasoning-parser": (reasoning_parser, None), "--steer": (steer, None),
                "--steer-strength": (steer_strength, 1.0), "--bank": (bank, None),
                "--bank-strength": (bank_strength, 1.0), "--mole": (mole, None),
                "--kv-cache-type": (kv_cache_type, None),
            })
            validate_serve_paths(model, base_model)
        except ValueError as exc:
            console.print(f"[red]{for_terminal(str(exc))}[/]")
            raise typer.Exit(2) from exc
        from importlib.util import find_spec

        if find_spec("mlx_lm") is None:
            console.print(
                '[red]Native MLX serving requires MLX-LM on Apple Silicon.[/]\n'
                'Install with: [bold]pip install "soup-cli\\[mlx,serve]"[/]'
            )
            raise typer.Exit(1)
    # v0.71.12 #221 — validate `--bank` up front (path containment + backend)
    # so a typo / bad path surfaces before backend init.
    if bank is not None:
        from rich.markup import escape as _rich_escape

        from soup_cli.utils.paths import is_under_cwd

        if "\x00" in bank or not is_under_cwd(bank):
            console.print(
                f"[red]Invalid --bank path:[/] {_rich_escape(str(bank))} "
                "(must be under the current directory, no null bytes)."
            )
            raise typer.Exit(code=2)
        if backend.lower() != "transformers":
            console.print(
                "[red]--bank requires --backend transformers[/] "
                "(the bank installs a forward hook on the loaded model; "
                "vLLM / SGLang / MII are not supported)."
            )
            raise typer.Exit(code=2)
    # v0.71.17 #259 — validate `--mole` up front (path containment + backend +
    # mutual-exclusion) so a misconfig surfaces before any model load. The MoLE
    # runtime loads its OWN base + adapters + gate in the transformers branch.
    if mole is not None:
        from rich.markup import escape as _rich_escape

        from soup_cli.utils.paths import is_under_cwd

        if "\x00" in mole or not is_under_cwd(mole):
            console.print(
                f"[red]Invalid --mole path:[/] {_rich_escape(str(mole))} "
                "(must be under the current directory, no null bytes)."
            )
            raise typer.Exit(code=2)
        if backend.lower() != "transformers":
            console.print(
                "[red]--mole requires --backend transformers[/] "
                "(MoLE blends per-token over N task adapters with a custom "
                "decode loop; vLLM / SGLang / MII are not supported)."
            )
            raise typer.Exit(code=2)
        conflicts = [
            name
            for name, val in (
                ("--bank", bank),
                ("--steer", steer),
                ("--adapters", adapters),
                ("--adapter-dir", adapter_dir),
                ("--speculative-decoding", speculative_model),
            )
            if val
        ]
        if conflicts:
            console.print(
                "[red]--mole cannot be combined with:[/] "
                f"{_rich_escape(', '.join(conflicts))} "
                "(MoLE replaces the served model with its own per-token blend)."
            )
            raise typer.Exit(code=2)
    # `--adapter-dir` turns on POST /v1/adapters/load. Checked up front, like --bank and
    # --mole, so a typo or a backend without the route surfaces before any model load.
    if adapter_dir is not None:
        if not os.path.isdir(adapter_dir):
            console.print(
                f"[red]--adapter-dir:[/] {for_terminal(adapter_dir)} is not an existing "
                "directory."
            )
            raise typer.Exit(code=2)
        if _is_filesystem_root(adapter_dir):
            console.print(
                f"[red]--adapter-dir:[/] {for_terminal(adapter_dir)} is a filesystem root, "
                "which makes every path inside it; name the directory that holds the adapters."
            )
            raise typer.Exit(code=2)
        if backend.lower() != "transformers":
            console.print(
                "[red]--adapter-dir requires --backend transformers[/] "
                "(runtime loading wraps the served model in a PEFT model; "
                "vLLM / SGLang / MII are not supported)."
            )
            raise typer.Exit(code=2)
    # v0.62.0 Part C / v0.71.10 #201 — validate `--steer` name + strength up
    # front so a typo surfaces before backend init. The live decode hook is
    # installed in the transformers branch after model load.
    if steer is not None:
        from rich.markup import escape as _rich_escape

        from soup_cli.utils.steering import (
            validate_steering_name,
            validate_steering_strength,
        )

        try:
            validate_steering_name(steer)
            validate_steering_strength(steer_strength)
        except (TypeError, ValueError) as exc:
            # Escape the exception message — it embeds the operator-
            # supplied --steer value via {value!r}, which would otherwise
            # let a crafted name inject Rich markup (security review M1).
            console.print(
                f"[red]Invalid --steer:[/] {_rich_escape(str(exc))}"
            )
            raise typer.Exit(code=2) from exc
        if backend.lower() != "transformers":
            console.print(
                "[red]--steer requires --backend transformers[/] "
                "(activation steering installs a forward hook on the loaded "
                "model; vLLM / SGLang / MII are not supported)."
            )
            raise typer.Exit(code=2)

    # v0.71.14 #140 — resolve `--kv-cache-type` up front (before model load) so
    # an invalid type / fp8-on-Ampere / vLLM-backend / missing-quant-backend
    # surfaces immediately. The resolved runtime is threaded into the
    # transformers branch below (model dtype + generate kwargs).
    resolved_kv_runtime = None
    if kv_cache_type is not None:
        from rich.markup import escape as _rich_escape

        from soup_cli.utils.kv_cache import (
            apply_kv_cache_type,
            quantized_cache_backend_available,
        )

        cc = None
        try:
            import torch as _torch

            if _torch.cuda.is_available():
                cc = _torch.cuda.get_device_capability(0)
        except Exception as _cc_exc:  # noqa: BLE001 — torch missing / no CUDA
            # cc stays None → the fp8 gate falls back to the generic
            # vLLM-only message instead of the precise capability one.
            logger.debug("kv-cache CUDA capability probe failed: %r", _cc_exc)
            cc = None
        try:
            resolved_kv_runtime = apply_kv_cache_type(
                kv_cache_type, backend=backend.lower(), compute_capability=cc
            )
        except (TypeError, ValueError, NotImplementedError, RuntimeError) as exc:
            console.print(
                f"[red]--kv-cache-type:[/] {_rich_escape(str(exc))}"
            )
            raise typer.Exit(code=2) from exc
        if (
            resolved_kv_runtime.requires_quant_backend
            and quantized_cache_backend_available() is None
        ):
            console.print(
                "[red]--kv-cache-type q8_0[/] needs a quantized-cache backend. "
                "Install one with [bold]pip install hqq[/] "
                "(or optimum-quanto)."
            )
            raise typer.Exit(code=2)

    if device:
        from rich.markup import escape as _rich_escape

        from soup_cli.utils.gpu import resolve_inference_device_map_and_dtype

        device = device.strip().lower()
        try:
            resolve_inference_device_map_and_dtype(device)
        except ValueError as exc:
            console.print(f"[red]--device:[/] {_rich_escape(str(exc))}")
            raise typer.Exit(code=2) from exc

    # v0.53.10 #152 — pre-fetch base from a non-HF hub before serve starts.
    if hub and hub != "hf":
        from soup_cli.utils.hubs import apply_hub_to_cli_model

        try:
            model, base_model = apply_hub_to_cli_model(
                model, base_model, hub, console=console
            )
        except (TypeError, ValueError) as exc:
            console.print(f"[red]{exc}[/]")
            raise typer.Exit(code=2) from exc
        except ImportError as exc:
            console.print(f"[red]{exc}[/]")
            raise typer.Exit(code=1) from exc

    # Lazy imports for fast CLI startup
    try:
        import uvicorn  # noqa: F401
        from fastapi import FastAPI  # noqa: F401
        from fastapi.responses import StreamingResponse  # noqa: F401
    except ImportError:
        console.print(
            "[red]FastAPI/uvicorn not installed.[/]\n"
            "Install with: [bold]pip install \"soup-cli\\[serve]\"[/]"
        )
        raise typer.Exit(1)

    # Validate backend
    backend = backend.lower()
    if backend not in ("transformers", "vllm", "sglang", "mii", "mlx"):
        console.print(
            f"[red]Unknown backend: {backend}[/]\n"
            "Supported backends: [bold]transformers[/], [bold]vllm[/], "
            "[bold]sglang[/], [bold]mii[/], [bold]mlx[/]"
        )
        raise typer.Exit(1)

    # #1811 — the conversation log, the thumbs database, the feedback log,
    # the structured-output constraint, the reasoning parser and the trace
    # writer live in the transformers app. The vLLM, SGLang and MII apps never
    # receive them, so the flags used to be accepted and then do nothing:
    # refuse instead. ``structured_output`` is compared stripped and lowered,
    # like ``validate_mode`` does, so ``off``, ``OFF`` and `` Off `` all mean
    # "no constraint" and are not refused.
    if backend != "transformers":
        for _flag, _given in (
            (
                "--structured-output",
                (structured_output or "off").strip().lower() != "off",
            ),
            ("--json-schema", json_schema is not None),
            ("--regex-pattern", regex_pattern is not None),
            ("--reasoning-parser", reasoning_parser is not None),
            ("--trace-log", trace_log is not None),
            ("--record-thumbs", record_thumbs is not None),
            ("--feedback-log", feedback_log is not None),
        ):
            if _given:
                console.print(
                    f"[red]{_flag} requires --backend transformers[/] "
                    f"(the {for_terminal(backend)} backend does not support it, so the "
                    "flag would be silently ignored)."
                )
                raise typer.Exit(code=2)

    # #816 — the old path timed three calls to a constant-returning stub and
    # described the fastest few hundred nanoseconds as a quality-gated model
    # evaluation. On vLLM that random result could then force AWQ/GPTQ/FP8 on
    # a checkpoint which did not declare that format. Refuse until candidate
    # models are really loaded and evaluated; ``quantization=None`` lets each
    # backend honour the checkpoint's own metadata instead of inventing it.
    if auto_quant:
        console.print(
            "[red]--auto-quant is unavailable:[/] Soup cannot measure quantization "
            "candidates before the serving engine is loaded. Refusing instead of "
            "guessing GGUF/AWQ/GPTQ/FP8 from timer noise. Serve the checkpoint as-is "
            "or quantize it explicitly first."
        )
        raise typer.Exit(2)

    # #333 — --dashboard used to be accepted and then do nothing on backends
    # whose app has no /metrics route. Say so instead of no-opping.
    if dashboard:
        _dashboard_note = _dashboard_warning(backend)
        if _dashboard_note:
            console.print(f"[yellow]Warning:[/] {_dashboard_note}")

    # #333 — --max-model-len is a vLLM engine argument. Bounds are checked
    # here (see the flag definition for why not via ``min=``), and using it on
    # another backend warns rather than being silently dropped.
    if max_model_len is not None:
        if max_model_len < 1:
            console.print("[red]--max-model-len:[/] must be >= 1.")
            raise typer.Exit(1)
        if backend != "vllm":
            console.print(
                "[yellow]Warning:[/] --max-model-len applies to "
                f"--backend vllm only; ignored for the {backend} backend."
            )

    # DeepSpeed-MII v0.27.0: dependency check only — live pipeline wiring
    # ships in v0.27.1 once we stabilize the OpenAI-compat shim. We exit
    # with code 1 (not 0) so scripts / CI fail loudly rather than silently
    # treating `--backend mii` as "server started".
    if backend == "mii":
        from soup_cli.utils.mii import (
            build_mii_app,
            create_mii_pipeline,
            is_mii_available,
        )

        if not is_mii_available():
            console.print(
                "[red]deepspeed-mii is not installed.[/]\n"
                "Install with: [bold]pip install deepspeed-mii[/]"
            )
            raise typer.Exit(1)

        mii_model_name = Path(model).name

        # #332 — the served model's own chat template, same as the vLLM path.
        # Without this the MII backend feeds a chat-tuned model a prompt format
        # it never trained on, which is what made Llama-3.1-8B run on.
        # Loaded before the pipeline because the pipeline tokenizes prompts
        # through this same object (#785): MII's own tokenizer re-added the
        # special tokens the template had already rendered.
        mii_tokenizer = _load_serve_tokenizer(
            model_path=Path(model),
            base_model=None,
            trust_remote_code=trust_remote_code,
        )

        # v0.33.0 #38 — live MII pipeline + OpenAI-compatible HTTP.
        try:
            mii_pipeline = create_mii_pipeline(
                model_path=model, tensor_parallel=1, max_length=4096,
                tokenizer=mii_tokenizer,
            )
        except (ImportError, RuntimeError, OSError) as exc:
            console.print(f"[red]Failed to create MII pipeline:[/] {exc}")
            raise typer.Exit(1) from exc

        if mii_tokenizer is None:
            console.print(
                "[yellow]Warning:[/] no tokenizer could be loaded for this model — "
                "falling back to a generic 'User:/Assistant:' prompt. Chat-tuned "
                "models can run on past their stop token with this format."
            )
        elif not getattr(mii_tokenizer, "chat_template", None):
            console.print(
                "[yellow]Warning:[/] this model ships no chat template — using the "
                "generic 'User:/Assistant:' prompt format."
            )
        else:
            console.print("[green]Chat template:[/] applying the model's own template.")

        mii_app = build_mii_app(
            mii_pipeline, model_name=mii_model_name, tokenizer=mii_tokenizer, host=host,
        )

        import uvicorn
        console.print(
            f"[green]Starting DeepSpeed-MII server[/] "
            f"({mii_model_name}) on http://{host}:{port}"
        )
        uvicorn.run(mii_app, host=host, port=port, log_level="info")
        return

    # Auto-detect vLLM/SGLang: if installed but not selected, show hint
    if backend == "transformers":
        from soup_cli.utils.vllm import is_vllm_available

        if is_vllm_available():
            console.print(
                "[dim]Hint: vLLM is installed. Use [bold]--backend vllm[/] "
                "for 2-4x better throughput.[/]"
            )
        else:
            from soup_cli.utils.sglang import check_sglang_available

            if check_sglang_available():
                console.print(
                    "[dim]Hint: SGLang is installed. Use [bold]--backend sglang[/] "
                    "for high-throughput serving.[/]"
                )

    # Validate vLLM availability
    if backend == "vllm":
        from soup_cli.utils.vllm import is_vllm_available

        if not is_vllm_available():
            console.print(
                "[red]vLLM not installed.[/]\n"
                "Install with: [bold]pip install \"soup-cli\\[serve-fast]\"[/]"
            )
            raise typer.Exit(1)

    # Validate SGLang availability
    if backend == "sglang":
        from soup_cli.utils.sglang import check_sglang_available

        if not check_sglang_available():
            console.print(
                "[red]SGLang not installed.[/]\n"
                "Install with: [bold]pip install \"soup-cli\\[sglang]\"[/]"
            )
            raise typer.Exit(1)

    # Parse and validate multi-adapter map
    try:
        adapter_map = _parse_adapters(adapters)
    except ValueError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1)

    if adapter_map and backend != "transformers":
        console.print(
            f"[red]--adapters is only supported with --backend transformers.[/]\n"
            f"Multi-adapter serving for {backend} is not yet implemented."
        )
        raise typer.Exit(1)

    cwd = str(Path.cwd())
    for adapter_name, adapter_path in adapter_map.items():
        if not _validate_adapter_name(adapter_name):
            console.print(
                f"[red]Invalid adapter name: '{adapter_name}'[/]\n"
                "Names must be alphanumeric + hyphens (e.g., 'chat', 'code-v2')."
            )
            raise typer.Exit(1)
        if not _validate_adapter_path(adapter_path, cwd=cwd):
            console.print(
                f"[red]Invalid adapter path: '{adapter_path}'[/]\n"
                "Path must exist and be under the current working directory."
            )
            raise typer.Exit(1)

    model_path = Path(model)
    if not model_path.exists():
        console.print(f"[red]Model path not found: {model_path}[/]")
        raise typer.Exit(1)

    # Detect adapter
    adapter_config_path = model_path / "adapter_config.json"
    is_adapter = adapter_config_path.exists()

    # #2729 — named --adapters are served on top of a plain model: a request that
    # selects none runs the base with every adapter disabled. With a LoRA adapter
    # as --model, that silently answered with the bare base instead of the
    # adapter being served, and PEFT's "default" adapter could not be selected.
    if adapter_map and is_adapter:
        console.print(
            "[red]--adapters needs a full model as --model[/], but "
            f"{for_terminal(str(model_path))} is a LoRA adapter. Pass its base as "
            "--model and list this adapter in --adapters too, or merge it first "
            "(soup merge).",
            emoji=False,
        )
        raise typer.Exit(2)

    # Resolve base model
    if is_adapter and backend == "mlx":
        from soup_cli.utils.mlx_generation import read_native_adapter

        base_model = read_native_adapter(model_path, base_model)["model"]
    elif is_adapter and not base_model:
        base_model = _detect_base_model(adapter_config_path)
        if not base_model:
            console.print(
                "[red]Cannot detect base model from adapter_config.json.[/]\n"
                "Please specify with [bold]--base[/] flag."
            )
            raise typer.Exit(1)

    # Detect device (only for transformers backend)
    if not device and backend == "transformers":
        from soup_cli.utils.gpu import detect_device

        device, _ = detect_device()
    elif backend == "mlx":
        device = "mlx"
    elif not device:
        device = "cuda"

    backend_labels = {"vllm": "vLLM", "sglang": "SGLang", "transformers": "transformers"}
    backend_label = backend_labels.get(backend, backend)
    console.print(
        Panel(
            f"Model:   [bold]{model_path}[/]\n"
            + (f"Base:    [bold]{for_terminal(base_model)}[/]\n" if is_adapter else "")
            + f"Device:  [bold]{device}[/]\n"
            f"Type:    [bold]{'LoRA adapter' if is_adapter else 'Full model'}[/]\n"
            f"Backend: [bold]{backend_label}[/]"
            + (f"\nTP:      [bold]{tensor_parallel}[/]" if backend == "vllm" else ""),
            title="Loading model",
        )
    )

    # Auto-pair draft model for speculative decoding
    if auto_spec and not speculative_model:
        from soup_cli.utils.spec_pairing import pick_draft_model

        # A paired value can come from the local draft registry (a file that
        # may be edited outside this invocation), so strip control bytes and
        # escape Rich markup before printing — escape() alone leaves raw
        # ESC/OSC sequences live (mirrors soup_cli.utils.terminal.for_terminal).
        _safe = for_terminal

        target_for_pairing = base_model or str(model_path)
        paired = pick_draft_model(target_for_pairing)
        if paired:
            speculative_model = paired
            console.print(
                f"[green]Auto-paired draft model:[/] {_safe(paired)} "
                f"(target: {_safe(target_for_pairing)})"
            )
        else:
            console.print(
                f"[yellow]--auto-spec: no known draft model for "
                f"{_safe(target_for_pairing)}. Skipping speculative decoding.[/]"
            )

    # Validate structured-output flags up front
    from soup_cli.utils.structured_output import validate_mode

    try:
        structured_mode = validate_mode(structured_output)
    except ValueError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1)
    if structured_mode == "regex" and not regex_pattern:
        console.print("[red]--structured-output regex requires --regex-pattern.[/]")
        raise typer.Exit(1)
    if structured_mode == "json" and not json_schema:
        console.print(
            "[red]--structured-output json requires --json-schema <path>.[/]"
        )
        raise typer.Exit(1)

    # Validate trace endpoint early
    if trace and trace_endpoint:
        from soup_cli.utils.tracing import validate_otlp_endpoint

        try:
            validate_otlp_endpoint(trace_endpoint)
        except ValueError as exc:
            console.print(f"[red]{exc}[/]")
            raise typer.Exit(1)

    # v0.36.0 Part B: --trust-remote-code default-deny, resolved ONCE for
    # every backend. vLLM previously loaded with an unconditional
    # trust_remote_code=True (arbitrary repo code, zero notice) — resolve the
    # same gate + warning panel the transformers path uses so no backend
    # silently executes an untrusted repo's code.
    from soup_cli.utils.trust_remote import (
        model_requires_trust_remote_code,
        resolve_trust_remote_code,
    )

    _trust_probe_target = base_model or str(model_path)
    if backend == "mlx":
        # The shared native loader resolves the actual metadata base and applies
        # the same default-deny policy on the worker, before optional model loading.
        resolved_trust = trust_remote_code
    else:
        _trust_requires = model_requires_trust_remote_code(str(model_path)) or False
        resolved_trust = resolve_trust_remote_code(
            _trust_probe_target,
            requested=trust_remote_code,
            console=console,
            requires_remote_code=_trust_requires,
        )

    if backend == "vllm":
        if speculative_model:
            console.print(
                f"[green]Speculative decoding enabled:[/] draft={speculative_model}, "
                f"tokens={num_speculative_tokens}"
            )
        if prefix_cache:
            console.print("[green]Prefix caching enabled.[/]")
        app = _serve_vllm(
            model_path=model_path,
            base_model=base_model,
            is_adapter=is_adapter,
            max_tokens_default=max_tokens_default,
            tensor_parallel=tensor_parallel,
            gpu_memory_utilization=gpu_memory_utilization,
            speculative_model=speculative_model,
            num_speculative_tokens=num_speculative_tokens,
            enable_prefix_caching=prefix_cache,
            quantization=None,
            trust_remote_code=resolved_trust,
            max_model_len=max_model_len,
            enable_dashboard=dashboard,
            host=host,
        )
    elif backend == "sglang":
        app = _serve_sglang(
            model_path=model_path,
            base_model=base_model,
            is_adapter=is_adapter,
            max_tokens_default=max_tokens_default,
            tensor_parallel=tensor_parallel,
            gpu_memory_utilization=gpu_memory_utilization,
            trust_remote_code=resolved_trust,
            host=host,
        )
    elif backend == "mlx":
        from soup_cli.utils.mlx_serve import NativeServerRuntime

        app = _create_app(
            None, None, device="mlx", model_name=model_path.name,
            max_tokens_default=max_tokens_default, auth_token=tool_auth_token, host=host,
            native_runtime=NativeServerRuntime(
                str(model_path), base_model, trust_remote_code=resolved_trust,
            ),
        )
    else:
        # Transformers backend (original). ``resolved_trust`` was computed
        # once above (v0.36.0 Part B default-deny) and shared across backends.

        # v0.71.17 #259 — serve-time MoLE loads its OWN base + N task LoRAs +
        # gate; the `model` CLI arg is the base, the manifest supplies adapters
        # + gate geometry. Bypasses _load_model entirely.
        mole_runtime = None
        if mole is not None:
            from rich.markup import escape as _esc

            from soup_cli.utils.mole_routing import load_mole_for_serve

            try:
                # `--model` is the MoLE gate/manifest dir; the base model comes
                # from `--base` (operator override) or, when None, the manifest's
                # recorded base (load_mole_for_serve handles the fallback).
                mole_runtime = load_mole_for_serve(
                    mole,
                    base=base_model,
                    device=device,
                    trust_remote_code=resolved_trust,
                )
            except (TypeError, ValueError, OSError, FileNotFoundError) as exc:
                console.print(f"[red]--mole:[/] {_esc(str(exc))}")
                raise typer.Exit(2) from exc
            model_obj = mole_runtime.model
            tokenizer = mole_runtime.tokenizer
            console.print(
                f"[green]MoLE serve active:[/] "
                f"adapters={len(mole_runtime.adapter_names)}, "
                f"top_k={mole_runtime.gate.top_k}, gate=loaded"
            )
        else:
            model_obj, tokenizer = _load_model(
                model_path=str(model_path),
                base_model=base_model,
                is_adapter=is_adapter,
                device=device,
                trust_remote_code=resolved_trust,
                kv_cache_dtype=(
                    resolved_kv_runtime.model_dtype if resolved_kv_runtime else None
                ),
            )
        console.print("[bold green]Model loaded![/]")
        if resolved_kv_runtime is not None:
            console.print(
                f"[green]KV cache:[/] {resolved_kv_runtime.kv_cache_type} "
                f"— {resolved_kv_runtime.note}"
            )

        # v0.71.33 — actually load the --adapters map into the model so
        # /v1/adapters/activate + the per-request `adapter` field switch the
        # served weights (previously validated + tracked but never applied).
        peft_adapter_names: set = set()
        if adapter_map:
            from rich.markup import escape as _esc

            def _set_served_tokenizer(updated) -> None:
                nonlocal tokenizer
                tokenizer = updated

            try:
                model_obj, peft_adapter_names = _load_named_adapters(
                    model_obj,
                    adapter_map,
                    tokenizer=tokenizer,
                    model_path=str(model_path),
                    trust_remote_code=resolved_trust,
                    on_tokenizer=_set_served_tokenizer,
                )
            except Exception as exc:  # noqa: BLE001 — surface any PEFT or vocab error
                console.print(
                    f"[red]Failed to load --adapters:[/] {_esc(str(exc))}"
                )
                raise typer.Exit(1) from exc
            console.print(
                "[green]Adapters ready:[/] "
                + ", ".join(sorted(peft_adapter_names))
            )

        # v0.71.10 #201 — install the activation-steering decode hook. The
        # handle persists for the server's lifetime (process-global model).
        if steer is not None:
            from rich.markup import escape as _esc

            from soup_cli.utils.steering import (
                install_steering_hook,
                load_steering_artifact,
                resolve_steering_dir,
            )

            try:
                steer_dir = resolve_steering_dir(steer)
                loaded_steer = load_steering_artifact(steer_dir)
                install_steering_hook(
                    model_obj, loaded_steer, strength=steer_strength
                )
            except (TypeError, ValueError, OSError) as exc:
                console.print(f"[red]--steer:[/] {_esc(str(exc))}")
                raise typer.Exit(2) from exc
            console.print(
                f"[green]Steering active:[/] {_esc(loaded_steer.name)} "
                f"({_esc(loaded_steer.method)}, layer {loaded_steer.layer}, "
                f"strength {steer_strength})"
            )

        # v0.71.12 #221 — load a VeRA / VB-LoRA bank + install the per-user
        # decode hook. The active user is selected per request via X-User-Id.
        loaded_bank = None
        if bank is not None:
            from rich.markup import escape as _esc

            from soup_cli.utils.vector_bank import (
                apply_bank_to_serve,
                load_bank,
            )

            try:
                bank_obj = load_bank(bank)
                loaded_bank = apply_bank_to_serve(bank_obj)
                loaded_bank.install_serve_hook(
                    model_obj, strength=bank_strength
                )
            except (TypeError, ValueError, OSError) as exc:
                console.print(f"[red]--bank:[/] {_esc(str(exc))}")
                raise typer.Exit(2) from exc
            console.print(
                f"[green]Vector bank active:[/] {_esc(loaded_bank.name)} "
                f"({len(loaded_bank._user_vectors)} users, "
                f"dim={loaded_bank.vector_dim}, strength={bank_strength})"
            )

        # Load draft model for speculative decoding (transformers backend)
        draft_model = None
        draft_tokenizer = None
        draft_uses_uad = False
        if speculative_model:
            from rich.markup import escape as _esc

            _spec_display = _esc(str(speculative_model))
            console.print(
                Panel(
                    f"[bold yellow]WARNING:[/] Loading draft model: "
                    f"[bold]{_spec_display}[/]\n"
                    "If this model contains custom code, it will execute "
                    "on this machine.\n"
                    "Only use models you trust.",
                    title="Speculative Decoding",
                    border_style="yellow",
                )
            )
            draft_model = _load_draft_model(speculative_model, device)
            draft_tokenizer = _load_draft_tokenizer(
                speculative_model, trust_remote_code=resolved_trust
            )

            try:
                draft_uses_uad = _draft_uses_uad(tokenizer, draft_tokenizer)
            except RuntimeError as exc:
                console.print(f"[red]Error: {_esc(str(exc))}[/]")
                raise typer.Exit(1) from exc
            if draft_uses_uad:
                console.print(
                    f"[green]Cross-tokenizer speculative decoding enabled:[/] "
                    f"draft={_spec_display}, tokens={num_speculative_tokens} "
                    "(Universal Assisted Decoding)"
                )
            else:
                console.print(
                    f"[green]Speculative decoding enabled:[/] draft={_spec_display}, "
                    f"tokens={num_speculative_tokens}"
                )

        if speculative_model:
            console.print(
                "[yellow]Note: streaming with speculative decoding on the "
                "transformers backend generates the full response before "
                "streaming begins. Use --backend vllm for true streaming "
                "with speculative decoding.[/]"
            )

        # Build structured-output constraint
        from soup_cli.utils.paths import is_under_cwd
        from soup_cli.utils.structured_output import build_constraint

        schema_obj = None
        if json_schema:
            import json as _json
            schema_path = Path(json_schema)
            if not is_under_cwd(schema_path):
                console.print(
                    f"[red]JSON schema path must stay under the current "
                    f"working directory: {json_schema}[/]"
                )
                raise typer.Exit(1)
            if not schema_path.exists():
                console.print(f"[red]JSON schema file not found: {json_schema}[/]")
                raise typer.Exit(1)
            try:
                schema_obj = _json.loads(schema_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                console.print(f"[red]Failed to read JSON schema: {exc}[/]")
                raise typer.Exit(1)

        try:
            constraint = build_constraint(
                structured_mode, schema_obj, regex_pattern
            )
        except ValueError as exc:
            console.print(f"[red]{exc}[/]")
            raise typer.Exit(1)

        # Build tracer (no-op if SDK missing or disabled)
        from soup_cli.utils.tracing import build_tracer

        tracer = build_tracer(enabled=trace, endpoint=trace_endpoint)

        # v0.40.3 (#33 (b)) — passive request log.
        trace_log_writer = None
        if trace_log is not None:
            from soup_cli.monitoring.trace_logger import TraceLogWriter

            try:
                trace_log_writer = TraceLogWriter(
                    trace_log, cap_mb=trace_log_cap_mb,
                )
            except (TypeError, ValueError) as exc:
                from rich.markup import escape as _escape

                console.print(f"[red]--trace-log:[/] {_escape(str(exc))}")
                raise typer.Exit(1) from exc
            console.print(
                f"[green]Request trace log:[/] {trace_log_writer.path} "
                f"(cap {trace_log_cap_mb} MB)"
            )

        # v0.53.9 #98 — validate reasoning parser name once at startup.
        resolved_reasoning_parser: Optional[str] = None
        if reasoning_parser:
            from soup_cli.utils.reasoning_parser import validate_parser_name

            try:
                resolved_reasoning_parser = validate_parser_name(reasoning_parser)
            except (TypeError, ValueError) as exc:
                console.print(f"[red]--reasoning-parser:[/] {exc}")
                raise typer.Exit(1) from exc

        # v0.71.1 #230 — auto-capture thumbs feedback into a local-rl SQLite.
        record_thumbs_db: Optional[str] = None
        if record_thumbs is not None:
            from rich.markup import escape as _escape

            from soup_cli.utils.local_rl import init_local_rl_db, validate_db_path

            try:
                validate_db_path(record_thumbs)
                init_local_rl_db(record_thumbs)
            except (TypeError, ValueError) as exc:
                console.print(f"[red]--record-thumbs:[/] {_escape(str(exc))}")
                raise typer.Exit(1) from exc
            record_thumbs_db = record_thumbs
            console.print(f"[green]Thumbs feedback log:[/] {_escape(record_thumbs)}")

        runtime_adapter_dir: Optional[str] = None
        if adapter_dir is not None:
            runtime_adapter_dir = os.path.realpath(adapter_dir)
            console.print(
                "[green]Runtime adapter loading:[/] POST /v1/adapters/load accepts adapters "
                f"from {for_terminal(runtime_adapter_dir)} (needs --tool-auth-token)"
            )

        # POST /v1/feedback appends loop-format feedback records to this file.
        feedback_log_writer = None
        if feedback_log is not None:
            from soup_cli.monitoring.feedback_log import FeedbackLogWriter

            try:
                feedback_log_writer = FeedbackLogWriter(feedback_log)
            except (TypeError, ValueError) as exc:
                from rich.markup import escape as _escape

                console.print(f"[red]--feedback-log:[/] {_escape(str(exc))}")
                raise typer.Exit(1) from exc
            console.print(f"[green]Feedback log:[/] {for_terminal(str(feedback_log_writer.path))}")

        app = _create_app(
            model_obj=model_obj,
            tokenizer=tokenizer,
            device=device,
            model_name=str(model_path.name),
            max_tokens_default=max_tokens_default,
            draft_model=draft_model,
            draft_tokenizer=draft_tokenizer,
            draft_uses_uad=draft_uses_uad,
            num_speculative_tokens=num_speculative_tokens,
            adapter_map=adapter_map if adapter_map else None,
            peft_adapter_names=peft_adapter_names,
            output_constraint=constraint,
            enable_dashboard=dashboard,
            tracer=tracer,
            trace_log_writer=trace_log_writer,
            reasoning_parser=resolved_reasoning_parser,
            record_thumbs_db=record_thumbs_db,
            feedback_log_writer=feedback_log_writer,
            auth_token=tool_auth_token,
            host=host,
            loaded_bank=loaded_bank,
            mole_runtime=mole_runtime,
            kv_cache_generate_kwargs=(
                _plain_kv_kwargs(resolved_kv_runtime.generate_kwargs)
                if resolved_kv_runtime
                else None
            ),
            adapter_dir=runtime_adapter_dir,
            trust_remote_code=resolved_trust,
        )

    console.print(
        Panel(
            f"URL:       [bold]http://{host}:{port}[/]\n"
            f"Backend:   [bold]{backend_label}[/]\n"
            f"Endpoints: [bold]/v1/chat/completions[/], [bold]/v1/models[/], [bold]/health[/]\n\n"
            f"Example:\n"
            f"  curl http://localhost:{port}/v1/chat/completions \\\n"
            f'    -H "Content-Type: application/json" \\\n'
            f"    -d '{{"
            f'"model": "{model_path.name}", '
            f'"messages": [{{"role": "user", "content": "Hello!"}}]'
            f"}}'\n\n"
            f"Press [bold]Ctrl+C[/] to stop.",
            title="Starting server" if backend == "mlx" else "[bold green]Server Ready[/]",
        )
    )

    import uvicorn

    uvicorn.run(app, host=host, port=port, log_level="warning")


def _recorded_serve_base_revision(model_path: Path, base_model: str) -> str | None:
    from soup_cli.utils.run_provenance import recorded_adapter_base, recorded_base_kwargs

    adapter = str(model_path)
    if recorded_adapter_base(adapter) != base_model:
        return None
    return recorded_base_kwargs(adapter, base_model).get("revision")


def _report_serve_base_revision(revision: str | None) -> None:
    if revision is None:
        console.print("[dim]Base revision: unknown (legacy, local source or base override)[/]")
    else:
        console.print(f"[dim]Base revision: {revision} (recorded run)[/]")


def _serve_vllm(
    model_path: Path,
    base_model: Optional[str],
    is_adapter: bool,
    max_tokens_default: int,
    tensor_parallel: int,
    gpu_memory_utilization: float,
    speculative_model: Optional[str] = None,
    num_speculative_tokens: int = 5,
    enable_prefix_caching: bool = False,
    quantization: Optional[str] = None,
    trust_remote_code: bool = False,
    max_model_len: Optional[int] = None,
    enable_dashboard: bool = False,
    host: str = "127.0.0.1",
):
    """Set up vLLM engine and create FastAPI app.

    ``host`` is the address the server binds; the app checks ``Origin`` against it.
    """
    from soup_cli.utils.vllm import create_vllm_app, create_vllm_engine

    base_revision = None
    if is_adapter and base_model:
        base_revision = _recorded_serve_base_revision(model_path, base_model)
        if base_revision is not None:
            from vllm import envs

            if envs.VLLM_USE_MODELSCOPE:
                base_revision = None
        _report_serve_base_revision(base_revision)

    console.print("[dim]Initializing vLLM engine...[/]")
    engine, engine_model_name = create_vllm_engine(
        model_path=str(model_path),
        base_model=base_model,
        is_adapter=is_adapter,
        tensor_parallel_size=tensor_parallel,
        gpu_memory_utilization=gpu_memory_utilization,
        speculative_model=speculative_model,
        num_speculative_tokens=num_speculative_tokens,
        enable_prefix_caching=enable_prefix_caching,
        quantization=quantization,
        trust_remote_code=trust_remote_code,
        max_model_len=max_model_len,
        base_revision=base_revision,
    )
    console.print("[bold green]vLLM engine ready![/]")

    adapter_path = str(model_path) if is_adapter else None

    # #332 — the served model's own chat template. Loaded from the adapter /
    # model dir first (soup writes the tokenizer beside the adapter), then the
    # base model. A failure here is announced, never silent: falling back to
    # the legacy role-prefixed prompt is what made Llama-3.1-8B loop.
    tokenizer = _load_serve_tokenizer(
        model_path=model_path,
        base_model=base_model,
        trust_remote_code=trust_remote_code,
        base_revision=base_revision,
    )
    if tokenizer is None:
        console.print(
            "[yellow]Warning:[/] no tokenizer could be loaded for this model — "
            "falling back to a generic 'User:/Assistant:' prompt. Chat-tuned "
            "models can run on past their stop token with this format."
        )
    elif not getattr(tokenizer, "chat_template", None):
        console.print(
            "[yellow]Warning:[/] this model ships no chat template — using the "
            "generic 'User:/Assistant:' prompt format."
        )
    else:
        console.print("[green]Chat template:[/] applying the model's own template.")

    app = create_vllm_app(
        engine=engine,
        engine_model_name=engine_model_name,
        model_name=str(model_path.name),
        adapter_path=adapter_path,
        max_tokens_default=max_tokens_default,
        tokenizer=tokenizer,
        enable_dashboard=enable_dashboard,
        host=host,
    )

    return app


def _load_serve_tokenizer(
    model_path: Path,
    base_model: Optional[str],
    trust_remote_code: bool = False,
    *,
    base_revision: Optional[str] = None,
):
    """Load the tokenizer whose chat template the vLLM backend applies (#332).

    Returns None when neither the model dir nor the base model yields one —
    the caller warns and the prompt builder degrades to the legacy format.
    """
    from transformers import AutoTokenizer

    candidates = [str(model_path)]
    if base_model and str(base_model) != str(model_path):
        candidates.append(str(base_model))

    for candidate in candidates:
        try:
            revision_kwargs = (
                {"revision": base_revision}
                if base_revision is not None and candidate != str(model_path) else {}
            )
            return AutoTokenizer.from_pretrained(
                candidate, trust_remote_code=trust_remote_code, **revision_kwargs
            )
        except Exception as exc:  # noqa: BLE001 — any load failure is a fallback
            logger.debug("tokenizer load failed for %s: %s", candidate, exc)
    return None


# Backends whose FastAPI app actually serves /metrics (#333). ``--dashboard``
# on anything else used to no-op in silence.
_METRICS_BACKENDS = frozenset({"transformers", "vllm"})
# The binds `soup serve` accepts without --tool-auth-token (the same three
# spellings the refusal in serve() and _check_tool_auth compare against).
_LOOPBACK_BINDS = frozenset({"127.0.0.1", "localhost", "::1"})
# What /v1/tools/python and /v1/tools/bash answer, on any bind, when the server
# was started without --tool-auth-token: the 401 detail names the fix.
_CODE_TOOL_TOKEN_REQUIRED = (
    "Authentication required: /v1/tools/python and /v1/tools/bash need a token on "
    "every bind. Start soup serve with --tool-auth-token <secret> (or set "
    "SOUP_TOOL_AUTH_TOKEN) and send 'Authorization: Bearer <secret>'."
)
# What POST /v1/adapters/load answers, on any bind, when the server was started without
# --tool-auth-token: it loads files into the serving process, so it takes a token everywhere.
_ADAPTER_LOAD_TOKEN_REQUIRED = (
    "Authentication required: POST /v1/adapters/load needs a token on every bind. "
    "Start soup serve with --tool-auth-token <secret> (or set SOUP_TOOL_AUTH_TOKEN) "
    "and send 'Authorization: Bearer <secret>'."
)
# The request header with which the loop asks for an answer that is not recorded: the
# paraphrase step of `soup loop` (docs/serving-and-export.md). Honoured only with a valid tool
# token, on every bind, and echoed in the response so that the caller can tell a server that
# honours it from an older one that would have recorded the call.
# soup_cli.utils.loop_paraphrase sends and checks the same two strings.
_INTERNAL_HEADER = "X-Soup-Internal"
_INTERNAL_LOOP_CHECK = "loop-check"
# What a chat request carrying that header answers (401) when the server was started without
# --tool-auth-token: there is no token to check it against, so the header is refused.
_INTERNAL_TOKEN_REQUIRED = (
    "Authentication required: X-Soup-Internal is honoured only with a valid tool token. "
    "Start soup serve with --tool-auth-token <secret> (or set SOUP_TOOL_AUTH_TOKEN) and send "
    "'Authorization: Bearer <secret>', or leave the header out."
)
# ... and when the token sent is missing or wrong.
_INTERNAL_TOKEN_INVALID = (
    "Invalid or missing bearer token: X-Soup-Internal is honoured only with a valid tool "
    "token. Send 'Authorization: Bearer <secret>' (soup serve --tool-auth-token), or leave "
    "the header out."
)
# What a chat request answers (400) for a value of that header other than "loop-check".
_INTERNAL_VALUE_UNKNOWN = "Unknown X-Soup-Internal value: the only one is 'loop-check'."
# What /v1/tools/python and /v1/tools/bash answer (501) when their sandbox is not
# available or cannot start, whatever the cause; the cause goes to the debug log.
_PYTHON_SANDBOX_UNAVAILABLE = "python sandbox requires OS-level isolation"
_BASH_SANDBOX_UNAVAILABLE = "bash sandbox requires OS-level isolation"
# Appended to every non-loopback notice: the server has no TLS of its own.
_PLAIN_HTTP_NOTE = (
    "travel as plain HTTP (soup serve has no TLS): terminate TLS in a proxy in front."
)


def _require_token_rule(token: str) -> None:
    """Exit 2 unless ``token`` follows the rule ``soup ui`` and ``soup mcp serve`` apply.

    The rule is ``utils.qr_url.validate_token``. The message names the option, the
    environment variable and the rule; it never repeats the value.
    """
    from soup_cli.utils.qr_url import validate_token

    try:
        validate_token(token)
    except ValueError as exc:
        console.print(
            "[red]Error:[/] --tool-auth-token (or SOUP_TOOL_AUTH_TOKEN): "
            f"{for_terminal(exc)}. Generate one with: "
            'python -c "import secrets; print(secrets.token_urlsafe(32))"'
        )
        raise typer.Exit(code=2) from exc


def _code_tool_exit_code(result: Any) -> int:
    """The ``exit_code`` both code-tool routes report for a finished sandbox run.

    124 for a timeout, 1 for an output overflow or a missing return code,
    otherwise the process's own code. A timeout wins over an overflow.
    """
    if result.timed_out:
        return 124
    if result.output_exceeded or result.returncode is None:
        return 1
    return result.returncode


def _non_loopback_notices(host: str, backend: str) -> list[str]:
    """What an operator binding beyond loopback should know about the token.

    Empty for a loopback bind. The lines describe the server as it is: a
    non-loopback bind is refused without ``--tool-auth-token``, which reads as
    if the token covered every route, and it does not.

    * transformers: the token is checked on the tool, thumbs, feedback and
      adapter routes only. On a wildcard bind those routes cannot compare ``Host``
      with a bound name either, which is the second line.
    * vLLM / SGLang / MII: their apps have no such routes and are never handed
      the token, so no route checks it.

    Either way the first line ends by saying that the server speaks plain HTTP.

    The host is user input printed before anything validates it, so it goes
    through ``for_terminal``.
    """
    if host in _LOOPBACK_BINDS:
        return []
    from soup_cli.utils.local_request_guard import is_wildcard_bind

    where = f"bound to '{for_terminal(host)}', not loopback"
    backend_name = backend.lower()
    if backend_name != "transformers":
        return [
            f"{where}, and the {for_terminal(backend_name)} backend has no tool or "
            "adapter routes, so no route checks --tool-auth-token: every route "
            "(generation included) will answer every client that can reach this port "
            "without a token. Put a proxy that authenticates in front if that is not "
            f"intended. Requests {_PLAIN_HTTP_NOTE}"
        ]
    notices = [
        f"{where}. --tool-auth-token is checked on the tool, thumbs, feedback and adapter "
        "routes only: /v1/chat/completions, /v1/messages, /v1/models, /health and /metrics "
        "answer every client that can reach this port without a token. Put a proxy "
        "that authenticates in front if that is not intended. Requests, the bearer "
        f"token included, {_PLAIN_HTTP_NOTE}"
    ]
    if is_wildcard_bind(host):
        notices.append(
            "a wildcard bind has no single name, so the Host header is not compared: "
            "the tool, thumbs, feedback and adapter routes check only that an Origin header, "
            "when sent, names the same host as Host."
        )
    return notices


def _dashboard_warning(backend: str) -> Optional[str]:
    """Return the operator warning for ``--dashboard`` on a backend that does
    not serve ``/metrics``, or None when the backend does."""
    if backend in _METRICS_BACKENDS:
        return None
    return (
        f"--dashboard: the {backend} backend does not serve /metrics — "
        "no metrics will be collected. Use --backend transformers or vllm "
        "for the dashboard."
    )


def _serve_sglang(
    model_path: Path,
    base_model: Optional[str],
    is_adapter: bool,
    max_tokens_default: int,
    tensor_parallel: int,
    gpu_memory_utilization: float,
    trust_remote_code: bool = False,
    host: str = "127.0.0.1",
):
    """Set up SGLang runtime and create FastAPI app.

    ``host`` is the address the server binds; the app checks ``Origin`` against it.
    """
    from soup_cli.utils.sglang import create_sglang_app, create_sglang_runtime

    base_revision = None
    if is_adapter and base_model:
        # Cover ModelScope settings recognized by the old loader and the newer server args.
        use_modelscope = os.getenv("SGLANG_USE_MODELSCOPE", "").lower() in ("true", "1", "yes", "y")
        if not use_modelscope:
            base_revision = _recorded_serve_base_revision(model_path, base_model)
        _report_serve_base_revision(base_revision)

    if trust_remote_code:
        console.print(
            Panel(
                f"[bold yellow]WARNING:[/] Loading model via SGLang: "
                f"[bold]{model_path}[/]\n"
                "trust_remote_code is ENABLED for this run.\n"
                "If this model contains custom code, it will execute "
                "on this machine.\nOnly use models you trust.",
                title="SGLang Runtime",
                border_style="yellow",
            )
        )
    else:
        console.print(
            Panel(
                f"Loading model via SGLang: [bold]{model_path}[/]\n"
                "trust_remote_code is disabled (default). A model that needs "
                "custom code\nwill fail to load -- re-run with "
                "--trust-remote-code if you trust the source.",
                title="SGLang Runtime",
                border_style="cyan",
            )
        )
    console.print("[dim]Initializing SGLang runtime...[/]")
    runtime, runtime_model_name, lora_name = create_sglang_runtime(
        model_path=str(model_path),
        base_model=base_model,
        is_adapter=is_adapter,
        tensor_parallel_size=tensor_parallel,
        mem_fraction_static=gpu_memory_utilization,
        trust_remote_code=trust_remote_code,
        base_revision=base_revision,
    )
    console.print("[bold green]SGLang runtime ready![/]")

    # Load the tokenizer whose chat template the shared prompt builder applies
    # (#360). It must match what create_sglang_runtime used to load this very
    # model a few lines above: a mismatch means a custom-code model loads no
    # tokenizer, tokenizer becomes None, and the #360 prompt fix silently
    # degrades to the legacy format for exactly the models whose chat template
    # matters most. That pairing used to be a literal True on both sides; both
    # now follow serve.py's single resolved gate instead.
    tokenizer = _load_serve_tokenizer(
        model_path=model_path,
        base_model=base_model,
        trust_remote_code=trust_remote_code,
        base_revision=base_revision,
    )

    # A failure here is announced, never silent -- the same three-branch
    # contract vLLM has at _serve_vllm. Falling back to the legacy
    # role-prefixed prompt is what made Llama-3.1-8B loop, and on SGLang that
    # fallback used to happen with nothing printed at all.
    if tokenizer is None:
        console.print(
            "[yellow]Warning:[/] no tokenizer could be loaded for this model — "
            "falling back to a generic 'User:/Assistant:' prompt. Chat-tuned "
            "models can run on past their stop token with this format."
        )
    elif not getattr(tokenizer, "chat_template", None):
        console.print(
            "[yellow]Warning:[/] this model ships no chat template — using the "
            "generic 'User:/Assistant:' prompt format."
        )
    else:
        console.print("[green]Chat template:[/] applying the model's own template.")

    app = create_sglang_app(
        runtime=runtime,
        runtime_model_name=runtime_model_name,
        model_name=str(model_path.name),
        max_tokens_default=max_tokens_default,
        tokenizer=tokenizer,
        # The name the adapter was registered under; every request has to name
        # it, or SGLang answers from the base model (#1724).
        lora_name=lora_name,
        host=host,
    )

    return app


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
    kv_cache_dtype: Optional[str] = None,
):
    """Load model and tokenizer.

    ``kv_cache_dtype`` (v0.71.14 #140) selects the model compute dtype so the
    transformers DynamicCache runs in it: ``"bfloat16"`` → bf16, ``"float16"``
    → fp16, else the default (float16; float32 on ``device="cpu"``). The
    bf16/f16 ``kv_cache_type`` values map here; q8_0 uses
    a quantized cache via generate kwargs and leaves the model dtype unchanged.
    """
    from soup_cli.utils.mlx_embedding import refuse_embedding_artifact

    refuse_embedding_artifact(model_path)
    refuse_embedding_artifact(base_model)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from soup_cli.utils.gpu import resolve_inference_device_map_and_dtype

    device_map, default_dtype = resolve_inference_device_map_and_dtype(device)
    if kv_cache_dtype == "bfloat16":
        load_dtype = torch.bfloat16
    elif kv_cache_dtype == "float16":
        load_dtype = torch.float16
    else:
        load_dtype = default_dtype

    if is_adapter:
        from peft import PeftModel

        from soup_cli.utils.adapter_vocab import prepare_adapter_vocab

        console.print(f"[dim]Loading base model: {for_terminal(base_model)}...[/]")
        base = AutoModelForCausalLM.from_pretrained(
            base_model,
            trust_remote_code=trust_remote_code,
            device_map=device_map,
            dtype=load_dtype,
        )
        tokenizer = prepare_adapter_vocab(
            base, model_path, base_model, trust_remote_code=trust_remote_code,
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        console.print(f"[dim]Loading LoRA adapter: {model_path}...[/]")
        model_obj = PeftModel.from_pretrained(base, model_path)
    else:
        console.print("[dim]Loading tokenizer...[/]")
        tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=trust_remote_code
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        console.print(f"[dim]Loading model: {model_path}...[/]")
        model_obj = AutoModelForCausalLM.from_pretrained(
            model_path,
            trust_remote_code=trust_remote_code,
            device_map=device_map,
            dtype=load_dtype,
        )

    model_obj.eval()
    return model_obj, tokenizer


def _load_named_adapters(
    model_obj,
    adapter_map: Dict[str, str],
    *,
    tokenizer=None,
    model_path: Optional[str] = None,
    trust_remote_code: bool = False,
    on_tokenizer=None,
):
    """Load the ``--adapters name=path`` map into ``model_obj`` for hot-swap.

    Returns ``(model_obj, adapter_names)``. The returned model is a PeftModel
    carrying every named adapter; ``adapter_names`` is the set actually loaded.
    Request-time selection is done by :func:`_adapter_scope`.

    Without this, ``--adapters`` / ``POST /v1/adapters/activate`` / the
    per-request ``adapter`` field were validated + tracked but NEVER applied —
    every request silently ran the startup model (v0.71.33 fix).
    """
    from peft import PeftModel

    from soup_cli.utils.adapter_vocab import (
        prepare_adapter_vocab,
        validate_serving_adapter_compat,
    )

    names = list(adapter_map)
    if not names:
        model_obj.eval()
        return model_obj, set()
    already_peft = isinstance(model_obj, PeftModel)
    if not already_peft:
        first_name = names[0]
        first_path = adapter_map[first_name]
        if hasattr(model_obj, "get_input_embeddings"):
            base_ref = (
                model_path
                or getattr(getattr(model_obj, "config", None), "_name_or_path", None)
                or ""
            )
            resolved_tokenizer = prepare_adapter_vocab(
                model_obj,
                first_path,
                str(base_ref),
                base_tokenizer=tokenizer,
                trust_remote_code=trust_remote_code,
            )
            if resolved_tokenizer is not None:
                tokenizer = resolved_tokenizer
                if tokenizer.pad_token is None:
                    tokenizer.pad_token = tokenizer.eos_token
                if on_tokenizer is not None:
                    on_tokenizer(tokenizer)
        for name in names[1:]:
            validate_serving_adapter_compat(
                model_obj,
                adapter_map[name],
                tokenizer=tokenizer,
                trust_remote_code=trust_remote_code,
            )
        # Wrap the plain base model into a multi-adapter PeftModel only after all pass.
        model_obj = PeftModel.from_pretrained(
            model_obj, first_path, adapter_name=first_name
        )
        console.print(f"[dim]Loaded adapter '{first_name}' from {first_path}[/]")
        for name in names[1:]:
            path = adapter_map[name]
            model_obj.load_adapter(path, adapter_name=name)
            console.print(f"[dim]Loaded adapter '{name}' from {path}[/]")
    else:
        for name in names:
            validate_serving_adapter_compat(
                model_obj,
                adapter_map[name],
                tokenizer=tokenizer,
                trust_remote_code=trust_remote_code,
            )
        for name in names:
            path = adapter_map[name]
            model_obj.load_adapter(path, adapter_name=name)
            console.print(f"[dim]Loaded adapter '{name}' from {path}[/]")
    model_obj.eval()
    return model_obj, set(names)


# --- POST /v1/adapters/load (runtime adapter loading) -------------------------------
# At most this many adapters are added to one process through the route; adapters given
# with --adapters at startup do not count.
_MAX_RUNTIME_ADAPTERS = 16
# The route's JSON body is a name and a path; anything bigger is not a request for it.
_ADAPTER_LOAD_MAX_BODY_BYTES = 64 * 1024
_ADAPTER_NAME_MAX_CHARS = 64
_ADAPTER_PATH_MAX_CHARS = 4096
# The pattern of /v1/adapters/activate/{name}, matched in full (``$`` would let a trailing
# newline through).
_ADAPTER_NAME_PATTERN = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9\-]*")


def _parse_adapter_load_body(raw: bytes):
    """``(name, path)`` from the JSON body of POST /v1/adapters/load, or ``None`` if invalid."""
    try:
        body = json.loads(raw)
    except (ValueError, RecursionError):  # ValueError covers JSONDecodeError, bad UTF-8
        return None
    if not isinstance(body, dict):
        return None
    name, path = body.get("name"), body.get("path")
    if not isinstance(name, str) or not isinstance(path, str):
        return None
    if len(name) > _ADAPTER_NAME_MAX_CHARS or not _ADAPTER_NAME_PATTERN.fullmatch(name):
        return None
    if not path or "\x00" in path or len(path) > _ADAPTER_PATH_MAX_CHARS:
        return None
    return name, path


def _is_filesystem_root(path: str) -> bool:
    """Whether ``path`` resolves to the top of a filesystem (``/``, a drive root, a share root).

    Everything is "inside" such a directory, so it cannot serve as the ``--adapter-dir``
    containment root.
    """
    real = os.path.realpath(path)
    drive, tail = os.path.splitdrive(real)
    if drive and not tail.strip("\\/"):
        return True  # a drive root, or a UNC share root with nothing after the share
    return os.path.dirname(real) == real


def _is_remote_or_drive_relative(path: str) -> bool:
    """Windows only: a UNC path (two leading slashes and a host) or a drive-relative one.

    ``os.path.realpath`` on a UNC path contacts the share (an NTLM handshake with whatever
    host the client named) before any containment test can say no; a path such as ``C:foo``
    means "relative to the current directory of drive C:", which is not the working
    directory. Both are refused before they are resolved. On POSIX these are ordinary
    file names.
    """
    if os.name != "nt":
        return False
    drive, tail = os.path.splitdrive(path)
    if not drive:
        return False
    if drive.startswith(("\\\\", "//")):
        return True
    return not tail.startswith(("\\", "/"))


def _resolve_inside(path: str, root: str):
    """``os.path.realpath(path)`` if it lies inside ``root`` (a real path), else ``None``.

    Relative paths resolve against the process's working directory, and a symlink that
    leaves ``root`` fails here because ``realpath`` follows it. A UNC or drive-relative path
    on Windows is ``None`` without being resolved.
    """
    from soup_cli.utils.paths import is_under

    if _is_remote_or_drive_relative(path):
        return None
    try:
        resolved = os.path.realpath(path)
    except (OSError, ValueError):
        return None
    return resolved if is_under(resolved, root) else None


def _model_has_adapter(model_obj, name: str) -> bool:
    """Whether the served PEFT model already carries an adapter called ``name``.

    ``soup serve --model ./adapter`` serves a PeftModel whose adapter is called "default",
    which no ``--adapters`` map lists: loading under that name would overwrite it.
    """
    peft_config = getattr(model_obj, "peft_config", None)
    return isinstance(peft_config, Mapping) and name in peft_config


def _load_runtime_adapter(
    model_obj,
    path: str,
    name: str,
    *,
    tokenizer=None,
    trust_remote_code: bool = False,
):
    """Add the LoRA adapter at ``path`` to ``model_obj`` as ``name``; return the model to serve.

    A plain model is wrapped in a PeftModel (a new object, which the caller must serve from
    then on); a PeftModel gets the adapter added to itself. The adapter is not activated.
    Raises on pickle weights (they would execute on load), incompatible vocabularies, or any
    PEFT failure, and a failed add does not leave a half-registered adapter behind.
    """
    from peft import PeftModel

    from soup_cli.utils.adapter_vocab import validate_serving_adapter_compat
    from soup_cli.utils.strict_safetensors import assert_safe_top_level_weights

    assert_safe_top_level_weights(path)
    validate_serving_adapter_compat(
        model_obj,
        path,
        tokenizer=tokenizer,
        trust_remote_code=trust_remote_code,
    )
    if not isinstance(model_obj, PeftModel):
        model_obj = PeftModel.from_pretrained(model_obj, path, adapter_name=name)
    else:
        was_there = name in model_obj.peft_config
        try:
            model_obj.load_adapter(path, adapter_name=name)
        except Exception:
            # PEFT registers the adapter before it reads the weights; drop it again so the
            # name is free for a corrected adapter. One that was already loaded stays.
            if not was_there and name in model_obj.peft_config:
                try:
                    model_obj.delete_adapter(name)
                except Exception:  # noqa: BLE001 — the load error is the one to report
                    logger.warning("could not discard adapter %r after a failed load", name)
            raise
    model_obj.eval()
    return model_obj


_ADAPTER_UNAVAILABLE = "Selected adapter is no longer available; retry with a loaded adapter"


class _AdapterUnavailableError(RuntimeError):
    """The captured selection cannot be applied; this is not a canary outcome."""


class _StreamDisconnectedError(Exception):
    """Wake a blocked token iterator without waiting for its generation worker."""


class _AdapterReservation:
    """One admitted choice, owned by the response until generation claims it."""

    def __init__(self, name, lock, counts, adapter_map, names, *, pinned=False):
        self.name = name
        self.applied = None
        self.started = False
        self._lock = lock
        self._counts = counts
        self._adapter_map = adapter_map
        self._names = names
        self._pinned = pinned
        self._state = "pending"
        self.stop_event = threading.Event()
        self._disconnected = False
        self._wakeup = None
        if pinned:
            counts[name] = counts.get(name, 0) + 1

    def _release(self):
        if self._pinned:
            remaining = self._counts[self.name] - 1
            if remaining:
                self._counts[self.name] = remaining
            else:
                del self._counts[self.name]
        self._state = "released"

    def cancel_pending(self):
        with self._lock:
            if self._state == "pending":
                self._release()

    def disconnect(self):
        with self._lock:
            self._disconnected = True
            if self._state == "pending":
                self._release()
            wakeup = self._wakeup
        self.stop_event.set()
        if wakeup is not None:
            wakeup()

    def set_wakeup(self, wakeup):
        with self._lock:
            self._wakeup = wakeup
            disconnected = self._disconnected
        if disconnected and wakeup is not None:
            wakeup()

    @contextlib.contextmanager
    def generation(self):
        with self._lock:
            if self._state != "pending":
                raise _AdapterUnavailableError(_ADAPTER_UNAVAILABLE)
            self._state = "generation"
        try:
            yield
        finally:
            with self._lock:
                self._release()

    def validate(self):
        with self._lock:
            if self.name and (
                self.name not in self._adapter_map or self.name not in self._names
            ):
                raise _AdapterUnavailableError(_ADAPTER_UNAVAILABLE)

    def start_generation(self):
        with self._lock:
            if self._disconnected:
                raise _AdapterUnavailableError(_ADAPTER_UNAVAILABLE)
            self.started = True


@contextlib.contextmanager
def _adapter_scope(
    model, lock, names, requested, active, *, always_lock=False, model_getter=None,
    reservation=None,
):
    """Select the LoRA adapter for one generation, serialized by ``lock``.

    ``requested`` (request body ``adapter`` field) overrides ``active`` (the
    ``/v1/adapters/activate`` selection). A name not in ``names`` (or ``None``)
    runs the base model with adapters disabled. No-op when no named adapters
    were loaded (``names`` empty), so the ordinary single-model serve path is
    completely unaffected -- unless ``always_lock`` (``soup serve
    --adapter-dir``): then even a generation with no adapter loaded holds the
    lock, because ``POST /v1/adapters/load`` may turn the model into a
    PeftModel under that lock at any moment, and a generation running
    outside it would see the model half wrapped. ``model_getter`` re-reads
    the model once the lock is held: a request that queued behind that first
    load holds the unwrapped object, which has no ``disable_adapter``. The scope
    yields the effective model for the caller to generate with.

    The lock spans the whole generation because the PeftModel is process-global
    and ``set_adapter`` mutates shared state — two concurrent requests on
    different adapters would otherwise race. Every path runs generation inside
    this scope, on the thread that calls ``generate``: a streamed reply takes it
    on its worker thread, so the lock is held for exactly the length of the
    generation and released by the thread that took it, however the client leaves.
    """
    ownership = reservation.generation() if reservation else contextlib.nullcontext()
    with ownership:
        if lock is None or (
            not names and not always_lock and (reservation is None or not reservation.name)
        ):
            yield model
            return
        # A reservation freezes admission's choice, including the explicit base sentinel.
        name = reservation.name if reservation else (active if requested is None else requested)
        with lock:
            if model_getter is not None:
                model = model_getter()
            if reservation is not None:
                reservation.validate()
            if name and name in names and hasattr(model, "set_adapter"):
                model.set_adapter(name)
                if reservation is not None:
                    reservation.applied = name
                yield model
            elif hasattr(model, "disable_adapter"):
                with model.disable_adapter():
                    yield model
            else:
                yield model


def _write_conversation_record(
    writer,
    *,
    response_id: str,
    conversation_id: Optional[str],
    model_name: str,
    messages: List[Dict[str, Any]],
    response_text: str,
    finish_reason: Any,
    started: Optional[float],
    prompt_tokens: Any,
    completion_tokens: Any,
    adapter: Optional[str],
    canary_bucket: Optional[str],
) -> None:
    """Append the version 1 conversation record of one answer; no-op without a writer.

    ``started`` is the ``time.perf_counter()`` mark taken before generation. A passive
    log: a failure is logged at debug level and never reaches the client.
    """
    if writer is None:
        return
    try:
        writer.record_conversation(
            response_id=response_id,
            conversation_id=conversation_id,
            model=model_name,
            messages=messages,
            response=response_text,
            adapter=adapter,
            canary_bucket=canary_bucket,
            finish_reason=finish_reason,
            latency_ms=(
                (time.perf_counter() - started) * 1000 if started is not None else None
            ),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )
    except Exception:  # noqa: BLE001 — passive log never blocks an answer
        logger.debug("conversation record %s failed", response_id, exc_info=True)


async def _read_capped_body(request, limit: int) -> bytes:
    """Read a request body of at most ``limit`` bytes; 413 as soon as it is larger.

    The declared ``Content-Length`` is checked first, then the bytes actually received,
    so a missing or understated header (chunked upload) cannot get past the cap.
    """
    from fastapi import HTTPException

    too_large = HTTPException(status_code=413, detail="Request body too large")
    declared = request.headers.get("content-length")
    if declared is not None:
        try:
            if int(declared) > limit:
                raise too_large
        except ValueError:
            pass  # not a number: the byte count below still enforces the cap
    chunks: List[bytes] = []
    received = 0
    async for chunk in request.stream():
        received += len(chunk)
        if received > limit:
            raise too_large
        chunks.append(chunk)
    return b"".join(chunks)


def _load_draft_model(speculative_model: str, device: str):
    """Load a smaller draft model for speculative decoding."""
    import os
    import re

    from rich.markup import escape
    from transformers import AutoModelForCausalLM

    from soup_cli.utils.gpu import resolve_inference_device_map_and_dtype

    # SSRF protection: block URL-based model paths
    if re.match(r'^https?://', speculative_model):
        console.print(
            "[red]Speculative model must be a local path or HuggingFace model ID, "
            "not a URL.[/]"
        )
        raise typer.Exit(1)

    # A locally-registered draft (soup draft distill, v0.71.33) can be selected
    # here via --auto-spec. Refuse pickle / PyTorch-classic weights before
    # from_pretrained torch.load's them — a poisoned ~/.soup/drafts.json entry
    # must not become a load-time RCE.
    if os.path.isdir(speculative_model):
        from soup_cli.utils.strict_safetensors import assert_safe_top_level_weights

        assert_safe_top_level_weights(speculative_model)

    device_map, dtype = resolve_inference_device_map_and_dtype(device)
    console.print(f"[dim]Loading draft model: {escape(speculative_model)}...[/]")
    draft = AutoModelForCausalLM.from_pretrained(
        speculative_model,
        device_map=device_map,
        dtype=dtype,
    )
    draft.eval()
    return draft


def _load_draft_tokenizer(speculative_model: str, trust_remote_code: bool = False):
    """Load the tokenizer for a draft model if available."""
    import re

    from transformers import AutoTokenizer

    if re.match(r'^https?://', speculative_model):
        return None
    try:
        return AutoTokenizer.from_pretrained(
            speculative_model,
            trust_remote_code=trust_remote_code,
        )
    except Exception:
        return None


def _plain_kv_kwargs(mapping: Any) -> Dict[str, Any]:
    """Deep-convert a (possibly MappingProxyType-nested) mapping to plain dicts.

    The v0.71.14 #140 ``kv_cache_type`` runtime stores ``generate_kwargs`` as
    immutable ``MappingProxyType`` (incl. a nested ``cache_config``). transformers
    ``generate`` builds the quantized cache from a plain ``cache_config`` dict,
    so convert before threading it in.
    """
    out: Dict[str, Any] = {}
    for key, value in dict(mapping).items():
        if isinstance(value, Mapping):
            out[key] = _plain_kv_kwargs(value)
        else:
            out[key] = value
    return out


def _stop_event_criteria(stop_event):
    """A ``StoppingCriteriaList`` that ends generation once ``stop_event`` is set.

    The event lives in this closure, not on the instance, so a copy of the list
    (a deep copy included) watches the same event.
    """
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList

    class _StopOnEvent(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            return torch.full(
                (input_ids.shape[0],),
                stop_event.is_set(),
                device=input_ids.device,
                dtype=torch.bool,
            )

    return StoppingCriteriaList([_StopOnEvent()])


def _stop_strings_criteria(tokenizer, stop_strings, prompt_length: int):
    """A ``StoppingCriteriaList`` that ends generation once the reply holds a stop string.

    The reply is what ``_generate_response`` returns: every token after the prompt,
    decoded and stripped. The whole reply is decoded each step, as the reply streamer
    does, because a window of the last few tokens would not decode the way the same
    tokens do in context (see ``_reply_streamer_class``), and the match has to be on the
    text that is cut. Generation ends after the token that completes the stop string; the
    caller cuts the text.
    """
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList

    from soup_cli.utils.stop_strings import find_stop

    stops = tuple(stop_strings)

    class _StopOnString(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            new_ids = input_ids[0, prompt_length:].tolist()
            reply = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
            return torch.full(
                (input_ids.shape[0],),
                find_stop(reply, stops) is not None,
                device=input_ids.device,
                dtype=torch.bool,
            )

    return StoppingCriteriaList([_StopOnString()])


class _ClientInputError(ValueError):
    """The request's own content could not be turned into a prompt: a 4xx, not a server fault.

    Raised from generation for a problem with what the client sent. The canary counts only
    server-side generation errors as failures, so a client cannot raise a canary's error rate
    by sending input that fails.
    """


def _draft_uses_uad(tokenizer, draft_tokenizer) -> bool:
    """Resolve whether a loaded pair needs Universal Assisted Decoding."""
    if draft_tokenizer is None:
        return False
    from soup_cli.utils.draft import same_tokenizer, supports_universal_assisted_decoding

    if same_tokenizer(tokenizer, draft_tokenizer):
        return False
    if not supports_universal_assisted_decoding():
        raise RuntimeError(
            "Target model and draft model have different tokenizers, which requires "
            "Universal Assisted Decoding. The installed transformers version does not "
            "support cross-tokenizer speculative decoding. Please upgrade transformers."
        )
    return True


def _generate_response(
    model,
    tokenizer,
    messages: list[dict],
    max_tokens: int = 512,
    temperature: float = 0.7,
    top_p: float = 0.9,
    stream: bool = False,
    assistant_model=None,
    assistant_tokenizer=None,
    num_assistant_tokens: int = 5,
    logits_processor=None,
    ngram_config: Any = None,
    kv_cache_generate_kwargs: Optional[Dict[str, Any]] = None,
    streamer: Any = None,
    stop_event: Any = None,
    stop_strings: Any = (),
    draft_uses_uad: Optional[bool] = None,
):
    """Generate a response from the model.

    ``streamer`` (a ``transformers`` streamer) receives each token as it is
    produced; the full reply is still returned. ``stop_event`` (a
    ``threading.Event``) ends generation after the current token once it is set.
    Both are only passed by the streaming SSE path, never for a plain reply.

    ``stop_strings`` (#2549) ends generation after the token that completes one of
    them, on the plain ``generate`` path only: assisted decoding (a draft model or
    n-gram lookup) and beam search keep generating, and the caller's cut still removes
    the stop string. The reply returned is NOT cut here; the caller cuts it with
    ``cut_at_stop`` so it learns which stop string matched.
    """
    import torch

    from soup_cli.utils.vllm import (
        encode_chat_prompt,
        generation_eos_ids,
        token_finish_reason,
    )

    # Apply chat template. #332 — THE shared builder; the vLLM backend calls
    # the same function so the two backends cannot drift apart again. #781 —
    # encoded without re-adding the special tokens the template rendered.
    try:
        inputs = encode_chat_prompt(
            messages, tokenizer, fallback_on_error=True, return_tensors="pt"
        )
    except (ValueError, TypeError, KeyError) as exc:
        raise _ClientInputError("the messages could not be turned into a prompt") from exc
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
            gen_kwargs["top_p"] = top_p
        if assistant_model is not None:
            gen_kwargs["assistant_model"] = assistant_model
            gen_kwargs["num_assistant_tokens"] = num_assistant_tokens
            if draft_uses_uad is None:
                draft_uses_uad = _draft_uses_uad(tokenizer, assistant_tokenizer)
            if draft_uses_uad:
                gen_kwargs["tokenizer"] = tokenizer
                gen_kwargs["assistant_tokenizer"] = assistant_tokenizer
        # v0.33.0 #53 — structured-output LogitsProcessor list (may be empty).
        if logits_processor:
            gen_kwargs["logits_processor"] = logits_processor
        if streamer is not None:
            gen_kwargs["streamer"] = streamer
        criteria = []
        if stop_event is not None:
            criteria.extend(_stop_event_criteria(stop_event))
        if stop_strings and assistant_model is None and ngram_config is None and _can_stream(model):
            criteria.extend(
                _stop_strings_criteria(tokenizer, stop_strings, input_ids.shape[1])
            )
        if criteria:
            from transformers import StoppingCriteriaList

            gen_kwargs["stopping_criteria"] = StoppingCriteriaList(criteria)
        # v0.53.6 #104 — n-gram speculative decoding (transformers backend).
        # Mutually exclusive with a real draft `assistant_model`.
        if ngram_config is not None and assistant_model is None:
            # HF Transformers >= 4.38 supports prompt-lookup decoding via
            # `prompt_lookup_num_tokens`. We expose `num_draft_tokens` as
            # the user-facing knob; n-gram size + prompt_lookup_max are
            # validated upstream by `validate_ngram_config`.
            try:
                gen_kwargs["prompt_lookup_num_tokens"] = int(
                    ngram_config.num_draft_tokens
                )
            except (TypeError, AttributeError):
                # Schema gate at construction time enforces shape; this
                # is defence-in-depth.
                pass

        # v0.71.14 #140 — KV-cache-type generate kwargs (quantized cache for
        # q8_0). bf16/f16 map to the model load dtype, not here, so this is
        # empty for those. Merged last so it can't be clobbered.
        if kv_cache_generate_kwargs:
            gen_kwargs.update(kv_cache_generate_kwargs)

        outputs = model.generate(**gen_kwargs)

    new_tokens = outputs[0][input_ids.shape[1]:]
    response = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    prompt_tokens = input_ids.shape[1]
    completion_tokens = len(new_tokens)
    # #2361 — read from the raw ids: decoding above drops the end token.
    finish_reason = token_finish_reason(
        new_tokens, max_tokens, generation_eos_ids(model, tokenizer)
    )

    return response, prompt_tokens, completion_tokens, finish_reason


def _create_app(
    model_obj,
    tokenizer,
    device: str,
    model_name: str,
    max_tokens_default: int,
    draft_model=None,
    draft_tokenizer=None,
    num_speculative_tokens: int = 5,
    adapter_map: Optional[Dict[str, str]] = None,
    peft_adapter_names: Optional[set] = None,
    output_constraint: Optional[Dict] = None,
    enable_dashboard: bool = False,
    tracer=None,
    trace_log_writer=None,
    ngram_config: Any = None,
    web_search_config: Any = None,
    web_search_backend: Any = None,
    auth_token: Optional[str] = None,
    host: str = "127.0.0.1",
    reasoning_parser: Optional[str] = None,
    record_thumbs_db: Optional[str] = None,
    loaded_bank: Any = None,
    mole_runtime: Any = None,
    kv_cache_generate_kwargs: Optional[Dict[str, Any]] = None,
    canary_state_path: Optional[str] = None,
    canary_stats_path: Optional[str] = None,
    adapter_dir: Optional[str] = None,
    feedback_log_writer=None,
    native_runtime: Any = None,
    draft_uses_uad: Optional[bool] = None,
    trust_remote_code: bool = False,
):
    """Create the FastAPI application with OpenAI-compatible endpoints.

    Args:
        auth_token: Bearer token for the v0.53.7 tool endpoints
            (``/v1/tools/python``, ``/v1/tools/bash`` and
            ``/v1/tools/web_search``), ``/v1/thumbs``, ``/v1/feedback`` and the
            adapter routes.
            When set, callers must supply ``Authorization: Bearer <token>``.
            When ``None`` (default), ``/v1/tools/python`` and ``/v1/tools/bash``
            answer 401 on every bind; the other routes take no token on a
            loopback bind and answer 401 on any other.
        adapter_dir: The one directory ``POST /v1/adapters/load`` may load adapters
            from, resolved once here. ``None`` (default) switches the route off (404).
            The route takes ``auth_token`` on every bind, like the code-tool routes.
        trace_log_writer: Writes one version 1 conversation record per answer
            (see ``docs/loop-formats.md``); every answer carries a ``response_id``
            whether or not it is set.
        feedback_log_writer: Where ``POST /v1/feedback`` appends feedback records;
            the route answers 404 when it is ``None``.
    """
    import secrets as _secrets
    import threading as _threading

    from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
    from fastapi import Path as FPath
    from fastapi.concurrency import run_in_threadpool
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import StreamingResponse
    from pydantic import BaseModel as PydanticBaseModel
    from pydantic import Field

    from soup_cli.monitoring.feedback_log import IssuedResponseIds
    from soup_cli.utils.local_request_guard import (
        browser_origin_dependency,
        check_local_request,
        check_own_origin,
    )

    # Direct app construction also resolves the pair once, before accepting requests.
    if draft_uses_uad is None:
        draft_uses_uad = draft_model is not None and _draft_uses_uad(tokenizer, draft_tokenizer)

    def _check_local_request(request: Request) -> None:
        """Refuse tool / state-changing calls whose Host or Origin names another site."""
        refusal = check_local_request(
            host, request.headers.get("host"), request.headers.get("origin")
        )
        if refusal is not None:
            status_code, detail = refusal
            raise HTTPException(status_code=status_code, detail=detail)

    def _check_own_origin(request: Request) -> None:
        """Refuse a browser request whose Origin is not this server's own (POST /v1/feedback)."""
        refusal = check_own_origin(request.headers.get("host"), request.headers.get("origin"))
        if refusal is not None:
            status_code, detail = refusal
            raise HTTPException(status_code=status_code, detail=detail)

    # The response ids this process handed out: POST /v1/feedback accepts only these.
    issued_response_ids = IssuedResponseIds()

    # Origin-only check on the generation routes and the adapter listing: a request
    # whose Origin names another site gets 403. Host is not checked, so a reverse
    # proxy can front these routes under its own hostname. The vLLM, SGLang and MII
    # apps use the same dependency on their generation routes.
    _check_browser_origin = browser_origin_dependency(host)

    def _check_tool_auth(authorization: Optional[str]) -> None:
        """v0.53.7 H-A: gate tool endpoints when host is exposed or auth_token is set."""
        if host not in {"127.0.0.1", "localhost", "::1"} and not auth_token:
            raise HTTPException(
                status_code=401,
                detail="Authentication required on non-loopback host",
                headers={"WWW-Authenticate": "Bearer"},
            )
        if not auth_token:
            return
        expected = f"Bearer {auth_token}"
        if not authorization or not _secrets.compare_digest(
            authorization.encode("utf-8"), expected.encode("utf-8")
        ):
            raise HTTPException(
                status_code=401,
                detail="Invalid or missing bearer token",
                headers={"WWW-Authenticate": "Bearer"},
            )

    def _check_code_tool_auth(authorization: Optional[str]) -> None:
        """The python and bash tool routes take a token on every bind, loopback included."""
        if not auth_token:
            raise HTTPException(
                status_code=401,
                detail=_CODE_TOOL_TOKEN_REQUIRED,
                headers={"WWW-Authenticate": "Bearer"},
            )
        _check_tool_auth(authorization)

    def _check_adapter_load_auth(authorization: Optional[str]) -> None:
        """POST /v1/adapters/load takes a token on every bind, loopback included."""
        if not auth_token:
            raise HTTPException(
                status_code=401,
                detail=_ADAPTER_LOAD_TOKEN_REQUIRED,
                headers={"WWW-Authenticate": "Bearer"},
            )
        _check_tool_auth(authorization)

    def _check_internal_request(value: Optional[str], authorization: Optional[str]) -> bool:
        """Whether this chat request is the loop's own check (``X-Soup-Internal: loop-check``).

        ``False`` without the header. With it, a valid tool token is required on every bind,
        loopback included: otherwise any caller could ask for an answer that is not recorded.
        A server without ``--tool-auth-token`` therefore refuses the header.
        """
        if value is None:
            return False
        if not auth_token:
            raise HTTPException(
                status_code=401,
                detail=_INTERNAL_TOKEN_REQUIRED,
                headers={"WWW-Authenticate": "Bearer"},
            )
        expected = f"Bearer {auth_token}"
        if not authorization or not _secrets.compare_digest(
            authorization.encode("utf-8"), expected.encode("utf-8")
        ):
            raise HTTPException(
                status_code=401,
                detail=_INTERNAL_TOKEN_INVALID,
                headers={"WWW-Authenticate": "Bearer"},
            )
        if value.strip() != _INTERNAL_LOOP_CHECK:
            raise HTTPException(status_code=400, detail=_INTERNAL_VALUE_UNKNOWN)
        return True

    from collections.abc import AsyncIterator
    from contextlib import asynccontextmanager

    from soup_cli.utils.canary_router import BufferedCanaryOutcomes, CanaryStateCache
    from soup_cli.utils.metrics import ServerMetrics

    canary_state = CanaryStateCache(canary_state_path)
    canary_outcomes = BufferedCanaryOutcomes(canary_stats_path, state_cache=canary_state)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        try:
            if native_runtime is not None:
                await native_runtime.start()
            yield
        finally:
            try:
                if native_runtime is not None:
                    await native_runtime.aclose()
            finally:
                try:
                    canary_outcomes.close()
                except (OSError, TypeError, ValueError):
                    logger.warning("canary shutdown flush failed", exc_info=True)

    app = FastAPI(title="Soup Inference Server", version="1.0.0", lifespan=lifespan)
    app.state.canary_outcomes = canary_outcomes

    # Loopback-only CORS, and three layers behind it:
    #   * CORS limits which browser pages may READ a response. It does not stop
    #     one being SENT: a `text/plain` body is a simple request, so it is
    #     never preflighted, and Starlette parses it as JSON regardless.
    #   * `_check_browser_origin` (Origin only) refuses cross-site BROWSER
    #     requests to the generation routes and the adapter listing, so a page
    #     the operator merely visits cannot burn GPU time or enumerate loaded
    #     adapters. No Origin means no browser, so a proxy / curl / SDK passes.
    #   * `_check_local_request` (Host AND Origin) covers the tool, thumbs, feedback
    #     and adapter-mutation routes, which no reverse proxy needs to rename.
    # None of the three covers a non-browser client, which sends no Origin at
    # all and can name the bind address in Host — for those, on a non-loopback
    # bind, the bearer token checked by `_check_tool_auth` is the only thing
    # protecting these routes. The python and bash tool routes take that token
    # on every bind, loopback included (`_check_code_tool_auth`).
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
        # A page on localhost can only read this response header if it is exposed.
        expose_headers=[_RESPONSE_ID_HEADER],
    )

    if native_runtime is not None:
        from soup_cli.utils.mlx_serve import install_native_routes

        app.state.native_runtime = native_runtime
        install_native_routes(
            app, native_runtime, model_name=model_name, max_tokens_default=max_tokens_default,
            browser_guard=_check_browser_origin,
        )
        return app

    # Shared metrics bucket — always created so /metrics works whether or
    # not --dashboard is enabled.
    metrics = ServerMetrics()
    # Active adapter name (None = base model). Protected by a lock because
    # FastAPI runs sync handlers in a threadpool.
    active_state: Dict[str, Optional[str]] = {"active": None}
    active_lock = _threading.Lock()

    # --- Request/Response models ---

    class ChatMessage(PydanticBaseModel):
        role: str
        content: str

    class ChatCompletionRequest(PydanticBaseModel):
        model: str = model_name
        messages: list[ChatMessage]
        temperature: float = Field(default=0.7, ge=0.0, le=2.0)
        top_p: float = Field(default=0.9, ge=0.0, le=1.0)
        max_tokens: Optional[int] = Field(default=None, ge=1, le=16384)
        stream: bool = False
        adapter: Optional[str] = Field(
            default=None,
            description="Adapter name to use (from --adapters flag).",
        )
        conversation_id: Optional[str] = Field(
            default=None,
            min_length=1,
            max_length=512,
            description="Stable key used by the soup loop canary router.",
        )
        # #2549 — a string, a list of at most four strings, or null. Typed Any on
        # purpose: the handler checks it with parse_stop so a bad value is a 400 that
        # names the field, not the 422 pydantic would answer with.
        stop: Any = Field(
            default=None,
            description="Stop string, or up to 4 of them; the reply is cut before the first.",
        )

    # Resolved adapter map (name → path)
    _adapter_map = adapter_map or {}
    # v0.71.33 — adapters actually loaded into the PeftModel + the lock that
    # serializes set_adapter + generate (the model is process-global).
    _peft_adapter_names = peft_adapter_names or set()
    _generation_lock = threading.Lock()

    # v0.71.12 #221 — VeRA / VB-LoRA bank loaded at startup (or None). The
    # active user is selected per request via the X-User-Id header.
    _loaded_bank = loaded_bank
    # v0.71.17 #259 — serve-time MoLE runtime (or None). When set, the chat
    # handler routes generation through the per-token gate-blend decode loop.
    _mole_runtime = mole_runtime
    # POST /v1/adapters/load: the one directory adapters may come from, resolved once so a
    # symlink re-pointed later cannot move it (None: the route is off); the names added
    # through the route (for the cap); and a lock that makes two loads take turns, so the
    # name and cap checks cannot race. The load itself also takes `_generation_lock`.
    _adapter_root = os.path.realpath(adapter_dir) if adapter_dir else None
    _runtime_adapters: List[str] = []
    _adapter_load_lock = threading.Lock()
    _reservation_lock = threading.Lock()
    _adapter_reservations: Dict[str, int] = {}

    class _ReservedStreamingResponse(StreamingResponse):
        def __init__(self, content, *, reservation, **kwargs):
            super().__init__(content, **kwargs)
            self.reservation = reservation
            self._reply_iterator = content

        async def __call__(self, scope, receive, send):
            import anyio

            try:
                # Always watch receive, including ASGI 2.4. Cancellation must wake
                # a shielded next() before the task group can wait for it to exit.
                async with anyio.create_task_group() as group:
                    async def stream():
                        try:
                            await self.stream_response(send)
                        finally:
                            group.cancel_scope.cancel()

                    try:
                        group.start_soon(stream)
                        await self.listen_for_disconnect(receive)
                    finally:
                        self.reservation.disconnect()
                        group.cancel_scope.cancel()
            finally:
                # Close the sync body explicitly, including send failures after a yield.
                with anyio.CancelScope(shield=True):
                    await anyio.to_thread.run_sync(self._reply_iterator.close)
            if self.background is not None:
                await self.background()

    # --- Endpoints ---

    def _active_snapshot() -> Optional[str]:
        with active_lock:
            return active_state["active"]

    _canary_warnings: set[str] = set()
    _canary_warning_lock = threading.Lock()

    def _warn_canary_once(message: str, *, exc_info: bool = False) -> None:
        with _canary_warning_lock:
            if message in _canary_warnings:
                return
            _canary_warnings.add(message)
        logger.warning(message, exc_info=exc_info)

    def _canary_adapter(conversation_id: Optional[str]):
        """Resolve one automatic canary route, or preserve normal activation."""
        if not conversation_id or _mole_runtime is not None or not _peft_adapter_names:
            return None, None
        from soup_cli.utils.canary_router import CanaryPolicy, route

        try:
            state = canary_state.get()
            with _canary_warning_lock:
                _canary_warnings.discard("canary policy unavailable")
            if state is None or state.canary_active is None or not state.canary_traffic_pct:
                return None, None
            policy = CanaryPolicy(
                stable=state.stable_name(),
                canary=state.canary_active,
                traffic_pct=float(state.canary_traffic_pct),
            )
            decision = route(policy, conversation_id)
        except (FileNotFoundError, OSError, TypeError, ValueError):
            _warn_canary_once("canary policy unavailable", exc_info=True)
            return None, None
        if decision.bucket == "canary":
            if decision.adapter not in _peft_adapter_names:
                _warn_canary_once(f"canary adapter {decision.adapter!r} is not loaded")
                return None, None
            return decision.adapter, (policy, decision.bucket, state.canary_rollout_id)
        if decision.adapter in _peft_adapter_names:
            return decision.adapter, (policy, decision.bucket, state.canary_rollout_id)
        # The stable model normally is the unadapted base. An empty explicit
        # selection makes _adapter_scope disable adapters even if a manual
        # full-cutover adapter is active.
        return "", (policy, decision.bucket, state.canary_rollout_id)

    def _reserve_adapter(requested, conversation_id, internal):
        with _reservation_lock:
            if requested and requested not in _adapter_map and requested not in _peft_adapter_names:
                raise HTTPException(
                    status_code=404,
                    detail=(
                        "Unknown adapter. Use GET /v1/adapters to list available adapters."
                        if _adapter_map else "No adapters loaded."
                    ),
                )
            tracking = None
            if requested is None and not internal:
                routed, tracking = _canary_adapter(conversation_id)
                if tracking is not None:
                    requested = routed
            active = _active_snapshot()
            name = active if requested is None else requested
            if name and (name not in _adapter_map or name not in _peft_adapter_names):
                raise HTTPException(status_code=409, detail=_ADAPTER_UNAVAILABLE)
            reservation = _AdapterReservation(
                name, _reservation_lock, _adapter_reservations, _adapter_map, _peft_adapter_names,
                pinned=name in _runtime_adapters,
            )
            return reservation, tracking, active

    def _record_canary_outcome(tracking, ok: bool) -> None:
        if tracking is None:
            return

        policy, bucket, rollout_id = tracking
        try:
            canary_outcomes.record(
                policy,
                bucket,
                ok,
                rollout_id=rollout_id,
            )
        except (OSError, TypeError, ValueError):
            _warn_canary_once("canary outcome write failed", exc_info=True)

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "model": model_name,
            "device": device,
            "active_adapter": _active_snapshot(),
        }

    @app.get("/metrics")
    def metrics_endpoint():
        """Dashboard + Prometheus-style JSON scrape."""
        return metrics.snapshot()

    @app.get("/v1/adapters", dependencies=[Depends(_check_browser_origin)])
    def list_adapters(authorization: Optional[str] = Header(default=None)):
        """List loaded LoRA adapters (names only, no paths for security)."""
        _check_tool_auth(authorization)
        current = _active_snapshot()
        return {
            "adapters": [
                {"name": name, "active": name == current}
                # A snapshot: POST /v1/adapters/load adds to the map from another thread.
                for name in list(_adapter_map)
            ],
            "active": current,
        }

    @app.post("/v1/adapters/activate/{name}", dependencies=[Depends(_check_local_request)])
    def activate_adapter(
        name: str = FPath(..., pattern=r"^[a-zA-Z0-9][a-zA-Z0-9\-]*$"),
        authorization: Optional[str] = Header(default=None),
    ):
        """Hot-swap the active adapter. Name must be in the loaded map."""
        # Before the 404s: an unauthenticated caller must not learn which
        # adapter names are loaded by reading "unknown adapter" off a probe.
        _check_tool_auth(authorization)
        with _reservation_lock:
            if not _adapter_map:
                raise HTTPException(
                    status_code=404, detail="No adapters loaded."
                )
            if name not in _adapter_map:
                raise HTTPException(
                    status_code=404,
                    detail="Unknown adapter. Use GET /v1/adapters to list available adapters.",
                )
            with active_lock:
                active_state["active"] = name
        return {"active": name, "status": "ok"}

    @app.post("/v1/adapters/deactivate", dependencies=[Depends(_check_local_request)])
    def deactivate_adapter(authorization: Optional[str] = Header(default=None)):
        """Return to base model (clear active adapter)."""
        _check_tool_auth(authorization)
        with active_lock:
            active_state["active"] = None
        return {"active": None, "status": "ok"}

    def _evictable_runtime_adapter() -> Optional[str]:
        """The oldest runtime adapter nothing depends on, or ``None``.

        Protected: the active adapter, and what ``loop.yaml`` names as the canary, as production
        (the stable side of keyed traffic) and as production's rollback target. If the loop's
        state cannot be read, nothing is evicted.
        """
        protected = {_active_snapshot()}
        try:
            state = canary_state.get()
        except (FileNotFoundError, OSError, TypeError, ValueError):
            return None
        if state is not None:
            protected.update({
                state.canary_active, state.production_name, state.previous_production_name,
            })
        for candidate in _runtime_adapters:
            if candidate not in protected and not _adapter_reservations.get(candidate):
                return candidate
        return None

    def _evict_runtime_adapter() -> None:
        """Choose and unload under load → generation → reservation locks."""
        with _reservation_lock:
            victim = _evictable_runtime_adapter()
            if victim is None:
                raise HTTPException(
                    status_code=409,
                    detail=(
                        f"runtime adapter limit reached ({_MAX_RUNTIME_ADAPTERS}); every "
                        "loaded adapter is reserved by queued/running requests, active, "
                        "production, its rollback target or the canary"
                    ),
                )
            try:
                model_obj.delete_adapter(victim)
            except Exception:
                logger.exception("runtime adapter %r could not be unloaded", victim)
                raise HTTPException(
                    status_code=409,
                    detail=(
                        f"runtime adapter limit reached ({_MAX_RUNTIME_ADAPTERS}); the oldest "
                        "adapter could not be unloaded"
                    ),
                ) from None
            _peft_adapter_names.discard(victim)
            _adapter_map.pop(victim, None)
            _runtime_adapters.remove(victim)

    def _load_adapter_blocking(name: str, path: str) -> Dict[str, str]:
        """Checks d-i of POST /v1/adapters/load. Runs in a worker thread: PEFT is slow."""
        nonlocal model_obj
        resolved = _resolve_inside(path, _adapter_root)
        if resolved is None:
            raise HTTPException(status_code=403, detail="adapter path is outside --adapter-dir")
        from soup_cli.utils.mlx_embedding import refuse_embedding_artifact
        from soup_cli.utils.mlx_reward import SCORING_ONLY, refuse_reward_artifact

        try:
            refuse_embedding_artifact(resolved)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        try:
            refuse_reward_artifact(resolved)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=SCORING_ONLY) from exc
        if not os.path.isfile(os.path.join(resolved, "adapter_config.json")):
            raise HTTPException(status_code=400, detail="not a LoRA adapter directory")
        with _adapter_load_lock:
            if (
                name in _adapter_map
                or name in _peft_adapter_names
                or _model_has_adapter(model_obj, name)
            ):
                raise HTTPException(status_code=409, detail="adapter name already loaded")
            for unsupported, feature in (
                (_mole_runtime, "--mole"),
                (_loaded_bank, "--bank"),
            ):
                if unsupported is not None:
                    raise HTTPException(
                        status_code=409,
                        detail=f"runtime adapter loading is not supported with {feature}",
                    )
            # Check the victim only after taking the generation lock: admission and
            # activation may have changed its protection while this load was queued.
            with _generation_lock:
                from soup_cli.utils.adapter_vocab import (
                    AdapterVocabMismatchError,
                    validate_serving_adapter_compat,
                )

                try:
                    validate_serving_adapter_compat(
                        model_obj,
                        resolved,
                        tokenizer=tokenizer,
                        trust_remote_code=trust_remote_code,
                    )
                except AdapterVocabMismatchError as exc:
                    logger.warning(
                        "POST /v1/adapters/load: incompatible vocabulary for adapter %r: %s",
                        name,
                        exc,
                    )
                    raise HTTPException(status_code=400, detail=str(exc)) from None
                if len(_runtime_adapters) >= _MAX_RUNTIME_ADAPTERS:
                    _evict_runtime_adapter()
                try:
                    loaded = _load_runtime_adapter(model_obj, resolved, name)
                except Exception:
                    logger.exception(
                        "POST /v1/adapters/load: adapter %r could not be loaded from %r",
                        name,
                        resolved,
                    )
                    raise HTTPException(
                        status_code=400, detail="adapter could not be loaded"
                    ) from None
                # Publish together only after load succeeds; a wrapped base is a new object.
                with _reservation_lock:
                    model_obj = loaded
                    _peft_adapter_names.add(name)
                    _adapter_map[name] = resolved
                    _runtime_adapters.append(name)
        return {"name": name, "status": "loaded"}

    @app.post("/v1/adapters/load", dependencies=[Depends(_check_local_request)])
    async def load_adapter(
        request: Request, authorization: Optional[str] = Header(default=None)
    ):
        """Add a LoRA adapter from --adapter-dir to the running server (not activated)."""
        # Security first: before the route says whether it is enabled, and before the body
        # is read, an unauthenticated caller learns nothing.
        _check_adapter_load_auth(authorization)
        if _adapter_root is None:
            raise HTTPException(
                status_code=404,
                detail=(
                    "runtime adapter loading is not enabled; "
                    "start soup serve with --adapter-dir"
                ),
            )
        # The body is read by hand, not declared as a model: a malformed one must answer
        # 400 "Invalid request" (not FastAPI's 422), and `curl -d` sends it labelled as a form.
        chunks, size = [], 0
        async for chunk in request.stream():
            size += len(chunk)
            if size > _ADAPTER_LOAD_MAX_BODY_BYTES:
                raise HTTPException(status_code=400, detail="Invalid request")
            chunks.append(chunk)
        parsed = _parse_adapter_load_body(b"".join(chunks))
        if parsed is None:
            raise HTTPException(status_code=400, detail="Invalid request")
        return await run_in_threadpool(_load_adapter_blocking, *parsed)

    @app.get("/v1/models")
    def list_models():
        return {
            "object": "list",
            "data": [
                {
                    "id": model_name,
                    "object": "model",
                    "owned_by": "soup",
                }
            ],
        }

    @app.post("/v1/chat/completions", dependencies=[Depends(_check_browser_origin)])
    def chat_completions(
        request: ChatCompletionRequest,
        response: Response,
        x_user_id: Optional[str] = Header(default=None, alias="X-User-Id"),
        x_conversation_id: Optional[str] = Header(
            default=None, alias="X-Conversation-Id"
        ),
        x_soup_internal: Optional[str] = Header(default=None, alias=_INTERNAL_HEADER),
        authorization: Optional[str] = Header(default=None),
    ):
        # Every answer gets an id (docs/serving-and-export.md): the `id` field stays the
        # OpenAI-style "chatcmpl-..." one; `response_id` (body) and X-Response-Id
        # (header) carry the id the trace log and POST /v1/feedback use.
        # The loop's own check (X-Soup-Internal, with a valid tool token) is answered but
        # not recorded: no conversation record, no canary routing, no canary statistics.
        internal = _check_internal_request(x_soup_internal, authorization)
        reply, response_id = _run_chat(
            request, x_user_id, x_conversation_id, internal=internal
        )
        response.headers[_RESPONSE_ID_HEADER] = response_id
        if internal:
            response.headers[_INTERNAL_HEADER] = _INTERNAL_LOOP_CHECK
        return reply

    def _run_chat(
        request: ChatCompletionRequest,
        x_user_id: Optional[str],
        x_conversation_id: Optional[str],
        internal: bool = False,
        *,
        frames_factory: Any = None,
        report: Optional[dict] = None,
    ):
        """Answer one chat request; returns ``(reply, response_id)``.

        ``reply`` is the response dict, or a ``StreamingResponse`` when the request
        asked for a stream. ``/v1/messages`` calls this too.
        ``internal`` marks the loop's own check (``chat_completions`` has verified the
        token): the answer is not written to the trace log and the request is never routed
        to a canary bucket, so it is not counted in the canary statistics either; it is
        answered as unkeyed traffic is, by the stable side.

        ``frames_factory`` (``response_id -> frames``) picks the wire format of a streamed
        reply (the OpenAI chunks when ``None``, the Anthropic events for ``/v1/messages``);
        ``report`` receives the stop string that ended a plain reply as
        ``report["stop_sequence"]``.
        """
        response_id = str(uuid.uuid4())
        record_writer = None if internal else trace_log_writer
        # #2549 — refuse a bad stop value before anything runs.
        try:
            stops = parse_stop(request.stop, field="stop")
        except StopStringError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        # v0.71.12 #221 — select the active VeRA / VB-LoRA user for this
        # request. set_active_user(None) (or an unknown id) self-clears, so
        # a request without the X-User-Id header never inherits the previous
        # request's per-user steering.
        if _loaded_bank is not None:
            _loaded_bank.set_active_user(x_user_id)

        messages = [{"role": msg.role, "content": msg.content} for msg in request.messages]
        max_tokens = request.max_tokens or max_tokens_default

        # Public empty values mean omitted; the router's empty sentinel means base.
        requested_adapter = request.adapter or None
        conversation_id = request.conversation_id or x_conversation_id
        reservation, canary_tracking, active_adapter = _reserve_adapter(
            requested_adapter, conversation_id, internal
        )
        canary_bucket = canary_tracking[1] if canary_tracking is not None else None
        if request.stream:
            try:
                if not internal:
                    issued_response_ids.add(response_id)
                stream_started = time.perf_counter()
                from soup_cli.utils.structured_output import (
                    build_logits_processors,
                )
                processors = build_logits_processors(
                    output_constraint, tokenizer,
                )
                reply = _ReservedStreamingResponse(
                    _stream_response(
                        model_obj, tokenizer, messages,
                        max_tokens=max_tokens,
                        temperature=request.temperature,
                        top_p=request.top_p,
                        model_name=model_name,
                        assistant_model=draft_model,
                        assistant_tokenizer=draft_tokenizer,
                        draft_uses_uad=draft_uses_uad,
                        num_assistant_tokens=num_speculative_tokens,
                        trace_log_writer=record_writer,
                        started=stream_started,
                        kv_cache_generate_kwargs=kv_cache_generate_kwargs,
                        mole_runtime=_mole_runtime,
                        loaded_bank=_loaded_bank,
                        x_user_id=x_user_id,
                        adapter_lock=_generation_lock,
                        adapter_names=_peft_adapter_names,
                        always_lock=_adapter_root is not None,
                        model_getter=lambda: model_obj,
                        requested_adapter=requested_adapter,
                        active_adapter=active_adapter,
                        canary_outcome=(
                            lambda ok: _record_canary_outcome(canary_tracking, ok)
                        ),
                        logits_processor=processors or None,
                        ngram_config=ngram_config,
                        reasoning_parser=reasoning_parser,
                        response_id=response_id,
                        conversation_id=conversation_id,
                        reservation=reservation,
                        canary_bucket=canary_bucket,
                        stop=stops,
                        frames=frames_factory(response_id) if frames_factory else None,
                    ),
                    reservation=reservation,
                    media_type="text/event-stream",
                    headers={
                        _RESPONSE_ID_HEADER: response_id,
                        **({_INTERNAL_HEADER: _INTERNAL_LOOP_CHECK} if internal else {}),
                    },
                )
                return reply, response_id

            except BaseException:
                reservation.cancel_pending()
                raise

        import contextlib as _contextlib

        started = time.perf_counter()
        completion_tokens = 0  # ensure defined on error paths for metrics
        # Use ExitStack so tracer span + track_request both get correct
        # exception propagation (__exit__ sees exc info, span marked error).
        with _contextlib.ExitStack() as stack:
            stack.callback(reservation.cancel_pending)
            stack.enter_context(metrics.track_request())
            if tracer is not None:
                stack.enter_context(tracer.start_as_current_span("chat.completion"))
            try:
                try:
                    # v0.33.0 #53 — build LogitsProcessor list per request.
                    # Cheap (~us); per-request build keeps the descriptor
                    # mutable via /v1/output_constraint endpoints in future.
                    from soup_cli.utils.structured_output import (
                        build_logits_processors,
                    )
                    processors = build_logits_processors(
                        output_constraint, tokenizer,
                    )
                    if _mole_runtime is not None:
                        # v0.71.17 #259 — per-token MoLE gate-blend decode.
                        (
                            response_text,
                            prompt_tokens,
                            completion_tokens,
                            finish_reason,
                        ) = _mole_runtime.generate_text(
                            messages,
                            max_tokens=max_tokens,
                            temperature=request.temperature,
                            top_p=request.top_p,
                        )
                    else:
                        # v0.71.33 — select the request's LoRA adapter (base =
                        # disabled) under the generation lock for the duration
                        # of generate().
                        with _adapter_scope(
                            model_obj, _generation_lock, _peft_adapter_names,
                            requested_adapter, active_adapter,
                            always_lock=_adapter_root is not None,
                            model_getter=lambda: model_obj,
                            reservation=reservation,
                        ) as selected_model:
                            reservation.start_generation()
                            (
                                response_text,
                                prompt_tokens,
                                completion_tokens,
                                finish_reason,
                            ) = _generate_response(
                                selected_model, tokenizer, messages,
                                max_tokens=max_tokens,
                                temperature=request.temperature,
                                top_p=request.top_p,
                                assistant_model=draft_model,
                                assistant_tokenizer=draft_tokenizer,
                                draft_uses_uad=draft_uses_uad,
                                num_assistant_tokens=num_speculative_tokens,
                                logits_processor=processors or None,
                                ngram_config=ngram_config,
                                kv_cache_generate_kwargs=kv_cache_generate_kwargs,
                                # Reasoning blocks are cut out of the finished text, so a
                                # stop string is looked for after that, not mid-generation.
                                stop_strings=stops if reasoning_parser is None else (),
                            )
                except _AdapterUnavailableError:
                    raise HTTPException(status_code=409, detail=_ADAPTER_UNAVAILABLE) from None
                except _ClientInputError as exc:
                    # The client's input, not a server fault: no canary failure is recorded.
                    logger.info("request refused: %s", exc)
                    raise HTTPException(status_code=400, detail="Invalid request: messages")
                except Exception:
                    _record_canary_outcome(canary_tracking, False)
                    logger.exception("Generation error")
                    raise HTTPException(status_code=500, detail="Internal server error")

                metrics.record_tokens(completion_tokens)

                # v0.53.9 #98 — strip reasoning-trace blocks if configured.
                if reasoning_parser is not None:
                    from soup_cli.utils.reasoning_parser import strip_reasoning

                    response_text = strip_reasoning(
                        response_text, reasoning_parser,
                    )

                # #2549 — cut the reply before the first stop string; the stop string
                # itself is not returned and the reply ended on it, whatever else ended it.
                response_text, matched_stop = cut_at_stop(response_text, stops)
                if matched_stop is not None:
                    finish_reason = "stop"
                if report is not None:
                    report["stop_sequence"] = matched_stop

                # output_constraint is validated upstream; v0.33.0 #53 wires
                # it through outlines / lm-format-enforcer into the generate
                # loop. If neither library is installed, build_logits_processors
                # returns an empty list and generation runs free-form.
                pass

                # v0.40.3 (#33 (b)) — passive request log; never breaks
                # the request handler on disk / serialisation issues. One version 1
                # conversation record per answer, under the id the client gets back.
                _write_conversation_record(
                    record_writer,
                    response_id=response_id,
                    conversation_id=conversation_id,
                    model_name=model_name,
                    messages=messages,
                    response_text=response_text,
                    finish_reason=finish_reason,
                    started=started,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    adapter=reservation.applied,
                    canary_bucket=canary_bucket,
                )

                result = {
                    "id": f"chatcmpl-{uuid.uuid4().hex[:8]}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": model_name,
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": response_text,
                            },
                            "finish_reason": finish_reason,
                        }
                    ],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": prompt_tokens + completion_tokens,
                    },
                    "response_id": response_id,
                }
                _record_canary_outcome(canary_tracking, True)
                if not internal:
                    issued_response_ids.add(response_id)
                return result, response_id
            finally:
                # Always record latency so tail-latency percentiles include
                # error paths (prevents blind spots on the dashboard).
                metrics.record_latency((time.perf_counter() - started) * 1000)

    # ----- v0.53.6 #102 — Anthropic /v1/messages route -----
    # Reuses the v0.45.0 utils/anthropic_messages converter + the existing
    # chat_completions handler. Live on transformers backend only this
    # release (vLLM /v1/messages tracked for v0.53.7).
    @app.post("/v1/messages", dependencies=[Depends(_check_browser_origin)])
    def anthropic_messages(
        payload: dict,
        response: Response,
        x_user_id: Optional[str] = Header(default=None, alias="X-User-Id"),
        x_conversation_id: Optional[str] = Header(
            default=None, alias="X-Conversation-Id"
        ),
    ) -> dict:
        from soup_cli.utils.anthropic_messages import (
            from_anthropic,
            validate_anthropic_payload,
        )

        # v0.53.7 #102: streaming live (Anthropic event shape).
        wants_stream = isinstance(payload, dict) and bool(payload.get("stream"))

        # #2549 — stop_sequences is checked before the generic conversion below, which
        # answers "Invalid request" without saying why: a client has to learn which
        # field is wrong. The message names the field and repeats nothing of the value.
        try:
            stops = parse_stop(
                payload.get("stop_sequences") if isinstance(payload, dict) else None,
                field="stop_sequences",
                allow_string=False,
            )
        except StopStringError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        try:
            validate_anthropic_payload(payload)
            openai_payload = from_anthropic(payload)
            # ``stream`` picks the wire format below: the same generation as
            # /v1/chat/completions, sent as Anthropic events instead of OpenAI chunks.
            openai_payload["stream"] = wants_stream
            openai_payload["stop"] = list(stops)
            request = ChatCompletionRequest(**openai_payload)
        except (TypeError, ValueError) as exc:
            # Security: do not echo internal validator/converter details
            # to the HTTP body. Log server-side for operator debugging.
            logger.debug("/v1/messages invalid request: %s", exc)
            raise HTTPException(status_code=400, detail="Invalid request")
        except Exception as exc:  # noqa: BLE001 — pydantic ValidationError shape
            logger.debug("/v1/messages pydantic error: %s", exc)
            raise HTTPException(status_code=400, detail="Invalid request")

        out_model = openai_payload.get("model", model_name)

        if wants_stream:
            # #2515 — the events leave as the model generates, from the generator the
            # OpenAI stream uses; stop_reason and the token counts close the stream.
            # The reply carries the answer's id (X-Response-Id header, and
            # message.response_id in message_start) as /v1/chat/completions does.
            stream_reply, _stream_response_id = _run_chat(
                request, x_user_id, x_conversation_id,
                frames_factory=lambda rid: _AnthropicStreamFrames(
                    out_model, response_id=rid
                ),
            )
            stream_reply.headers["Cache-Control"] = "no-store"
            stream_reply.headers["X-Accel-Buffering"] = "no"
            return stream_reply

        report: dict = {}
        chat_response, response_id = _run_chat(
            request, x_user_id, x_conversation_id, report=report
        )

        # Map OpenAI chat response back to Anthropic shape.
        text = ""
        if isinstance(chat_response, dict):
            try:
                text = chat_response["choices"][0]["message"]["content"]
            except (KeyError, IndexError, TypeError):
                text = ""
        usage = (
            chat_response.get("usage", {}) if isinstance(chat_response, dict) else {}
        )

        msg_id = (
            chat_response.get("id", "")
            if isinstance(chat_response, dict)
            else ""
        )
        in_tokens = int(usage.get("prompt_tokens", 0) or 0)
        out_tokens = int(usage.get("completion_tokens", 0) or 0)
        # #2361 — a run cut off at max_tokens is ``max_tokens``, not a turn end.
        finish_reason = None
        if isinstance(chat_response, dict):
            try:
                finish_reason = chat_response["choices"][0]["finish_reason"]
            except (KeyError, IndexError, TypeError):
                finish_reason = None
        stop_sequence = report.get("stop_sequence")
        stop_reason = _anthropic_stop_reason(finish_reason, stop_sequence)

        response.headers[_RESPONSE_ID_HEADER] = response_id
        return {
            "id": msg_id,
            "type": "message",
            "role": "assistant",
            "model": out_model,
            "content": [{"type": "text", "text": text}],
            "stop_reason": stop_reason,
            "stop_sequence": stop_sequence,
            "usage": {
                "input_tokens": in_tokens,
                "output_tokens": out_tokens,
            },
            "response_id": response_id,
        }

    # ----- v0.53.6 #103 / v0.53.7 — Server-side tool endpoints (live) -----
    # python / bash route through the RLVR sandbox (v0.25.0 + v0.33.0 #21
    # OS-level isolation). web_search enforces a domain allowlist; default
    # is deny-all per the v0.45.0 Part B schema.
    tool_max_code_len = 64 * 1024
    tool_max_query_len = 1024
    tool_max_results = 16

    def _code_tool_reply(result, unavailable: str) -> dict:
        """The reply of both code-tool routes for a result their sandbox returned.

        A result whose child never started is answered like a sandbox that could
        not start (501, the route's fixed sentence), never as a run. The strict
        sandbox functions raise instead of returning one; this keeps that so.
        """
        if result.launch_failed:
            raise HTTPException(status_code=501, detail=unavailable)
        return {
            "stdout": result.stdout,
            "stderr": result.stderr,
            "exit_code": _code_tool_exit_code(result),
            "timed_out": result.timed_out,
        }

    @app.post("/v1/tools/python", dependencies=[Depends(_check_local_request)])
    def tool_python(
        payload: dict,
        authorization: Optional[str] = Header(default=None),
    ) -> dict:
        _check_code_tool_auth(authorization)
        if not isinstance(payload, dict):
            raise HTTPException(status_code=400, detail="Invalid request")
        code = payload.get("code")
        if not isinstance(code, str) or not code:
            raise HTTPException(status_code=400, detail="Invalid request")
        if len(code) > tool_max_code_len:
            raise HTTPException(status_code=400, detail="Invalid request")
        from soup_cli.trainer.rewards import (
            SandboxIsolationError,
            _get_isolation_strategy,
            _run_code_sandbox_process,
        )

        # Same requirement as /v1/tools/bash: run only where the host
        # provides OS-level isolation (namespaces / sandbox-exec), and only
        # when that isolation is actually set up for the run (strict).
        if _get_isolation_strategy() == "best-effort":
            raise HTTPException(status_code=501, detail=_PYTHON_SANDBOX_UNAVAILABLE)
        try:
            result = _run_code_sandbox_process(code, strict_namespaces=True)
        except SandboxIsolationError as exc:
            logger.debug("/v1/tools/python sandbox could not start: %r", exc)
            raise HTTPException(status_code=501, detail=_PYTHON_SANDBOX_UNAVAILABLE)
        except Exception as exc:  # noqa: BLE001
            logger.debug("/v1/tools/python sandbox error: %s", exc)
            raise HTTPException(status_code=500, detail="Internal server error")
        return _code_tool_reply(result, _PYTHON_SANDBOX_UNAVAILABLE)

    @app.post("/v1/tools/bash", dependencies=[Depends(_check_local_request)])
    def tool_bash(
        payload: dict,
        authorization: Optional[str] = Header(default=None),
    ) -> dict:
        _check_code_tool_auth(authorization)
        if not isinstance(payload, dict):
            raise HTTPException(status_code=400, detail="Invalid request")
        command = payload.get("command")
        if not isinstance(command, str) or not command:
            raise HTTPException(status_code=400, detail="Invalid request")
        if len(command) > tool_max_code_len:
            raise HTTPException(status_code=400, detail="Invalid request")
        from soup_cli.trainer.rewards import _get_isolation_strategy, _run_bash_sandbox

        if _get_isolation_strategy() == "best-effort":
            raise HTTPException(status_code=501, detail=_BASH_SANDBOX_UNAVAILABLE)
        try:
            result = _run_bash_sandbox(command)
        except (NotImplementedError, PermissionError, subprocess.SubprocessError) as exc:
            # The sandbox could not start. Its message (an errno string, a path)
            # stays in the server's log; the caller gets the fixed sentence.
            logger.debug("/v1/tools/bash sandbox could not start: %r", exc)
            raise HTTPException(status_code=501, detail=_BASH_SANDBOX_UNAVAILABLE)
        except Exception as exc:  # noqa: BLE001
            logger.debug("/v1/tools/bash sandbox error: %s", exc)
            raise HTTPException(status_code=500, detail="Internal server error")
        return _code_tool_reply(result, _BASH_SANDBOX_UNAVAILABLE)

    @app.post("/v1/tools/web_search", dependencies=[Depends(_check_local_request)])
    def tool_web_search(
        payload: dict,
        authorization: Optional[str] = Header(default=None),
    ) -> dict:
        _check_tool_auth(authorization)
        if not isinstance(payload, dict):
            raise HTTPException(status_code=400, detail="Invalid request")
        query = payload.get("query")
        if not isinstance(query, str) or not query:
            raise HTTPException(status_code=400, detail="Invalid request")
        if len(query) > tool_max_query_len:
            raise HTTPException(status_code=400, detail="Invalid request")
        max_results = payload.get("max_results", 5)
        if isinstance(max_results, bool) or not isinstance(max_results, int):
            raise HTTPException(status_code=400, detail="Invalid request")
        if max_results < 1 or max_results > tool_max_results:
            raise HTTPException(status_code=400, detail="Invalid request")

        # Domain allowlist is threaded into the server constructor — when
        # absent, default to deny-all per the v0.45.0 schema.
        cfg = getattr(app.state, "web_search_config", None)
        allowlist: tuple = ()
        if cfg is not None and hasattr(cfg, "domain_allowlist"):
            allowlist = tuple(cfg.domain_allowlist)
        if not allowlist:
            raise HTTPException(
                status_code=403, detail="web_search disabled (empty domain allowlist)"
            )
        # The actual search backend is operator-configurable — v0.53.7 ships
        # the security gate + 403 default and a SearXNG-style placeholder
        # that returns an empty result set when no upstream is configured.
        # Operators wanting a live search engine can patch
        # ``app.state.web_search_backend`` with a callable
        # ``(query, max_results, allowlist) -> list[dict]``.
        backend = getattr(app.state, "web_search_backend", None)
        results: list = []
        if callable(backend):
            try:
                raw_results = backend(query, max_results, allowlist)
            except Exception as exc:  # noqa: BLE001
                logger.debug("/v1/tools/web_search backend error: %s", exc)
                raise HTTPException(
                    status_code=500, detail="Internal server error"
                )
            for r in (raw_results or [])[:max_results]:
                if isinstance(r, dict) and "url" in r:
                    # Re-check domain allowlist for backend results.
                    url = r.get("url", "")
                    if not isinstance(url, str):
                        continue
                    from urllib.parse import urlparse

                    host = urlparse(url).hostname or ""
                    host = host.lower()
                    allowed = False
                    for entry in allowlist:
                        if entry.startswith("."):
                            if host == entry[1:] or host.endswith(entry):
                                allowed = True
                                break
                        elif host == entry:
                            allowed = True
                            break
                    if allowed:
                        # M-D: strip null bytes from snippet so a backend
                        # cannot inject embedded NULs through to clients.
                        snippet = str(r.get("snippet", "")).replace("\x00", "")
                        results.append(
                            {
                                "url": url,
                                "snippet": snippet[:512],
                            }
                        )
        return {"results": results}

    @app.post("/v1/thumbs", dependencies=[Depends(_check_local_request)])
    def record_thumb_endpoint(
        payload: dict,
        authorization: Optional[str] = Header(default=None),
    ) -> dict:
        """v0.71.1 #230 — record thumbs-up/down feedback into local-rl SQLite.

        Stateless by design: the client POSTs the full {prompt, response,
        thumb} (mirrors the ``soup local-rl record`` CLI). Returns 404 when
        ``--record-thumbs`` was not passed at startup.
        """
        _check_tool_auth(authorization)
        db = getattr(app.state, "record_thumbs_db", None)
        if not db:
            raise HTTPException(
                status_code=404, detail="thumbs recording not enabled"
            )
        if not isinstance(payload, dict):
            raise HTTPException(status_code=400, detail="Invalid request")
        prompt = payload.get("prompt")
        response = payload.get("response")
        thumb = payload.get("thumb")
        if (
            not isinstance(prompt, str)
            or not isinstance(response, str)
            or not isinstance(thumb, str)
        ):
            raise HTTPException(status_code=400, detail="Invalid request")
        from soup_cli.utils.local_rl import record_thumb

        try:
            record_thumb(db_path=db, prompt=prompt, response=response, thumb=thumb)
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail="Invalid request") from exc
        return {"status": "ok", "thumb": thumb}

    @app.post(
        "/v1/feedback",
        dependencies=[Depends(_check_local_request), Depends(_check_own_origin)],
    )
    async def record_feedback_endpoint(
        request: Request,
        authorization: Optional[str] = Header(default=None),
    ) -> dict:
        """Append one feedback record (docs/loop-formats.md) about an earlier answer.

        ``response_id`` is the id the answer came back with (``response_id`` in the
        body, ``X-Response-Id`` header); an id this process did not issue is a 404
        ``unknown response_id`` (the trace log is not read). A browser request from
        another origin is a 403, a log at its size cap a 507. Answers 404 when
        ``--feedback-log`` was not passed.
        """
        from soup_cli.monitoring.feedback_log import (
            MAX_BODY_BYTES,
            FeedbackLogFullError,
            FeedbackValidationError,
            build_record,
            validate_feedback,
        )

        # Same order as /v1/thumbs: the token is checked before anything about the
        # server (enabled or not) or the body is revealed.
        _check_tool_auth(authorization)
        writer = getattr(app.state, "feedback_log_writer", None)
        if writer is None:
            raise HTTPException(
                status_code=404,
                detail="feedback recording not enabled; start soup serve with --feedback-log",
            )
        body = await _read_capped_body(request, MAX_BODY_BYTES)
        try:
            payload = json.loads(body)
        except (ValueError, RecursionError):
            raise HTTPException(status_code=400, detail="Invalid request: body") from None
        try:
            fields = validate_feedback(payload)
        except FeedbackValidationError as exc:
            raise HTTPException(
                status_code=400, detail=f"Invalid request: {exc.field}"
            ) from None
        if fields["response_id"] not in issued_response_ids:
            raise HTTPException(status_code=404, detail="unknown response_id")
        record = build_record(fields)
        try:
            await run_in_threadpool(writer.append, record)
        except FeedbackLogFullError as exc:
            logger.warning("feedback log is full: %s", for_terminal(str(exc.path)))
            raise HTTPException(
                status_code=507,
                detail=(
                    f"feedback log is full: {for_terminal(str(exc.path))} has reached its "
                    f"size cap ({exc.max_bytes} bytes); nothing was stored"
                ),
            ) from None
        except OSError:
            logger.exception("feedback record could not be written")
            raise HTTPException(status_code=500, detail="Internal server error") from None
        return {"status": "ok", "id": record["id"]}

    # Expose dashboard intent + constraint on the app for tests + introspection
    app.state.enable_dashboard = enable_dashboard
    app.state.output_constraint = output_constraint
    app.state.trace_log_writer = trace_log_writer
    app.state.feedback_log_writer = feedback_log_writer
    app.state.issued_response_ids = issued_response_ids
    app.state.web_search_config = web_search_config
    app.state.web_search_backend = web_search_backend
    app.state.record_thumbs_db = record_thumbs_db
    return app


def _sanitise_sse_field(value: str, *, max_len: int) -> str:
    """v0.53.7 M-A: strip CR/LF/NUL + cap len before embedding in SSE.

    SSE wire framing uses ``\\n`` boundaries; a ``\\n`` in a header-derived
    field would close the data block early and allow a caller-controlled
    new event to be injected into the stream.
    """
    if not isinstance(value, str):
        return ""
    cleaned = value.replace("\r", "").replace("\n", "").replace("\x00", "")
    return cleaned[:max_len]


def _anthropic_stop_reason(finish_reason: Optional[str], stop_sequence: Optional[str]) -> str:
    """Anthropic's ``stop_reason`` for how a reply ended.

    A stop sequence that matched is ``stop_sequence``, whatever else ended the run (#2549);
    a run cut off at ``max_tokens`` is ``max_tokens`` (#2361); anything else is ``end_turn``.
    """
    if stop_sequence is not None:
        return "stop_sequence"
    return "max_tokens" if finish_reason == "length" else "end_turn"


def _count_prompt_tokens(tokenizer, messages) -> int:
    """How many tokens the prompt for ``messages`` takes, for ``message_start``'s usage.

    The same rendering and tokenization ``_generate_response`` uses. The count is only
    reported, never relied on, so a tokenizer that cannot be asked reports ``0``.
    """
    from soup_cli.utils.vllm import encode_chat_prompt

    try:
        inputs = encode_chat_prompt(
            messages, tokenizer, fallback_on_error=True, return_tensors="pt"
        )
        return int(inputs["input_ids"].shape[1])
    except Exception:  # noqa: BLE001 - usage numbers must not fail a reply
        logger.debug("could not count the prompt tokens", exc_info=True)
        return 0


class _OpenAIStreamFrames:
    """The ``chat.completion.chunk`` SSE frames of a streamed ``/v1/chat/completions`` reply."""

    needs_prompt_tokens = False

    def __init__(self, model_name: str, response_id: Optional[str] = None) -> None:
        self._model_name = model_name
        self._response_id = response_id
        self._chat_id = f"chatcmpl-{uuid.uuid4().hex[:8]}"
        self._created = int(time.time())

    def _chunk(self, delta: dict, finish_reason: Optional[str]) -> str:
        chunk = {
            "id": self._chat_id,
            "object": "chat.completion.chunk",
            "created": self._created,
            "model": self._model_name,
            "choices": [
                {
                    "index": 0,
                    "delta": delta,
                    "finish_reason": finish_reason,
                }
            ],
        }
        # The id the trace log and POST /v1/feedback use rides in every chunk, next to
        # the OpenAI-style ``id`` above.
        if self._response_id is not None:
            chunk["response_id"] = self._response_id
        return f"data: {json.dumps(chunk)}\n\n"

    def start(self, prompt_tokens: int) -> list[str]:
        return []

    def text(self, text: str) -> str:
        return self._chunk({"content": text}, None)

    def error(self, message="Internal server error") -> str:
        return f"data: {json.dumps({'error': message})}\n\n"

    def end(
        self, finish_reason: Optional[str], completion_tokens: int, stop_sequence: Optional[str]
    ) -> list[str]:
        return [self._chunk({}, finish_reason), "data: [DONE]\n\n"]


class _AnthropicStreamFrames:
    """The Anthropic Messages SSE events of a streamed ``/v1/messages`` reply (#2515).

    The sequence is the one the Anthropic SDKs expect: ``message_start``, one
    ``content_block_start``, a ``content_block_delta`` per piece of text,
    ``content_block_stop``, ``message_delta`` carrying ``stop_reason`` and the output
    token count, then ``message_stop``. A failure after the stream has started is an
    ``error`` event, which ends the stream.
    """

    needs_prompt_tokens = True

    def __init__(self, model: str, response_id: Optional[str] = None) -> None:
        # M-A: sanitise caller-influenced fields before SSE embedding.
        self._model = _sanitise_sse_field(model, max_len=200)
        self._msg_id = f"chatcmpl-{uuid.uuid4().hex[:8]}"
        self._response_id = response_id

    @staticmethod
    def _frame(event_type: str, data: dict) -> str:
        return f"event: {event_type}\ndata: {json.dumps(data)}\n\n"

    def start(self, prompt_tokens: int) -> list[str]:
        envelope: dict = {
            "id": self._msg_id,
            "type": "message",
            "role": "assistant",
            "content": [],
            "model": self._model,
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {"input_tokens": int(prompt_tokens), "output_tokens": 0},
        }
        if self._response_id:
            envelope["response_id"] = self._response_id
        return [
            self._frame("message_start", {"type": "message_start", "message": envelope}),
            self._frame(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "text", "text": ""},
                },
            ),
        ]

    def text(self, text: str) -> str:
        return self._frame(
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": text},
            },
        )

    def error(self, message="Internal server error") -> str:
        return self._frame(
            "error",
            {
                "type": "error",
                "error": {"type": "api_error", "message": message},
            },
        )

    def end(
        self, finish_reason: Optional[str], completion_tokens: int, stop_sequence: Optional[str]
    ) -> list[str]:
        return [
            self._frame("content_block_stop", {"type": "content_block_stop", "index": 0}),
            self._frame(
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {
                        "stop_reason": _anthropic_stop_reason(finish_reason, stop_sequence),
                        "stop_sequence": stop_sequence,
                    },
                    "usage": {"output_tokens": int(completion_tokens)},
                },
            ),
            self._frame("message_stop", {"type": "message_stop"}),
        ]


# The worker thread of a streamed reply, and how long to wait on it once the reply has
# ended. The cap only keeps a generate() that wedged after its last token from hanging
# a request that is already finished. Closing the stream never waits on the worker.
_STREAM_WORKER_NAME = "soup-serve-generate"
_STREAM_JOIN_SECONDS = 60.0


@functools.lru_cache(maxsize=1)
def _reply_streamer_class():
    """The ``TextIteratorStreamer`` subclass a streamed reply uses (built on first use)."""
    from transformers import TextIteratorStreamer

    class _ReplyStreamer(TextIteratorStreamer):
        """``TextIteratorStreamer`` without the token-cache reset after a newline.

        ``TextStreamer`` empties its cache after every newline, so the first token of
        the next line is decoded on its own. A SentencePiece (Llama-2-style) decoder
        drops the leading space of whatever token starts the text it is given, so a
        line that starts with a space or an indent loses it. Here the cache keeps the
        whole reply, so every piece sent is a slice of the same decode that produces
        the plain reply.

        It decodes the whole reply on every token, as the stock streamer does inside
        a line. A bounded window of left context would be cheaper, but it is exact
        only if the tokenizer decodes a window the way it decodes the same tokens in
        context, and that is the property that fails here: the decoder drops the
        leading space of the first token of any text it is given. A piece that is not
        a slice of the final decode is what this class exists to avoid, so the cost
        is accepted.
        """

        def put(self, value):
            if len(value.shape) > 1 and value.shape[0] > 1:
                raise ValueError("TextStreamer only supports batch size 1")
            if len(value.shape) > 1:
                value = value[0]
            if self.skip_prompt and self.next_tokens_are_prompt:
                self.next_tokens_are_prompt = False
                return
            self.token_cache.extend(value.tolist())
            text = self.tokenizer.decode(self.token_cache, **self.decode_kwargs)
            if text and self._is_chinese_char(ord(text[-1])):
                end = len(text)
            else:
                # Up to the last space or newline: a word that is still being
                # written may change with the next token, so it is held back.
                end = max(text.rfind(" "), text.rfind("\n")) + 1
            if end > self.print_len:
                self.on_finalized_text(text[self.print_len:end])
                self.print_len = end

    return _ReplyStreamer


def _can_stream(model) -> bool:
    """False for a model whose generation config makes ``generate`` refuse a streamer.

    transformers raises on a streamer combined with beam search, and ``TextStreamer``
    takes a batch of one, so ``num_beams`` or ``num_return_sequences`` above 1 keeps
    the reply generated in full.
    """
    config = getattr(model, "generation_config", None)
    for name in ("num_beams", "num_return_sequences"):
        value = getattr(config, name, 1)
        if isinstance(value, int) and value > 1:
            return False
    return True


class _StripEmitter:
    """Apply ``str.strip()`` to a reply that arrives in pieces.

    The plain reply is ``decode(...).strip()``. Leading whitespace is dropped
    until the first visible character; trailing whitespace is held back until
    more text follows it, so the text sent is always a prefix of the stripped
    reply and the whitespace at the very end is never sent.
    """

    def __init__(self) -> None:
        self._started = False
        self._held = ""

    def feed(self, piece: str) -> str:
        if not self._started:
            piece = piece.lstrip()
            if not piece:
                return ""
            self._started = True
        text = self._held + piece
        body = text.rstrip()
        self._held = text[len(body):]
        return body


def _iter_generated_text(tokenizer, generate, outcome: dict, stop_event=None, reservation=None):
    """Run ``generate`` on a worker thread and yield its text as it is produced.

    ``generate(streamer=..., stop_event=...)`` is called on a new thread, in a copy
    of the caller's ``contextvars`` context (a request-local selection such as the
    per-user bank must be visible to it). Pieces come from a ``TextIteratorStreamer``
    that holds a word back until it is complete and keeps the whole reply in its
    token cache (see ``_reply_streamer_class``). A caller that passes its own
    ``stop_event`` can set it to end generation early and still read the stream to its
    end, as ``_stream_response`` does once a stop string has been reached; closing this
    generator sets it too, as below.
    ``generate``'s return value lands in ``outcome["result"]``; an exception it
    raised is re-raised here once the text that came before it has been yielded.

    The worker always ends the queue in a ``finally``, however ``generate`` ends, so
    the loop below cannot wait on a thread that has already died. There is no read
    timeout: one would only measure how long a big model takes to finish a word, and
    cut off a slow but healthy reply. Closing this generator (the client went away)
    sets the stop event, which ends ``generate`` after its current token, and returns
    at once: the worker finishes that token and releases the adapter lock on its own
    thread. When the reply ends normally the worker is joined.
    """
    import contextvars

    streamer = _reply_streamer_class()(tokenizer, skip_prompt=True, skip_special_tokens=True)
    if stop_event is None:
        stop_event = threading.Event()
    failure: list = []

    def worker() -> None:
        try:
            outcome["result"] = generate(streamer=streamer, stop_event=stop_event)
        except BaseException as exc:  # noqa: BLE001 - re-raised on the consumer's thread
            failure.append(exc)
        finally:
            streamer.text_queue.put(streamer.stop_signal)

    thread = threading.Thread(
        target=contextvars.copy_context().run,
        args=(worker,),
        name=_STREAM_WORKER_NAME,
        # A generate() that never returns must not keep the interpreter from exiting.
        daemon=True,
    )
    disconnected = object()
    if reservation is not None:
        reservation.set_wakeup(lambda: streamer.text_queue.put(disconnected))
    try:
        thread.start()
        while True:
            piece = streamer.text_queue.get()
            if piece is disconnected:
                raise _StreamDisconnectedError
            if piece is streamer.stop_signal:
                break
            yield piece
    except BaseException:
        # GeneratorExit (the stream was closed), or any other exception thrown in.
        # Never wait here: this generator can be closed on the server's event-loop
        # thread. The worker stops after its current token and releases the adapter
        # lock on its own thread.
        stop_event.set()
        raise
    finally:
        if reservation is not None:
            reservation.set_wakeup(None)
    stop_event.set()
    thread.join(_STREAM_JOIN_SECONDS)
    if thread.is_alive():
        logger.warning(
            "stream generation thread still running %.0fs after the reply ended",
            _STREAM_JOIN_SECONDS,
        )
    if failure:
        # pop, not failure[0]: the list sits in the worker frame's closure and the
        # exception's traceback holds that frame, so leaving the exception in the list
        # makes a cycle that keeps a failed generation's frames (input ids, KV cache,
        # activations) alive until the next full garbage collection.
        raise failure.pop()


def _stream_response(
    model, tokenizer, messages,
    max_tokens, temperature, top_p, model_name,
    assistant_model=None, assistant_tokenizer=None, num_assistant_tokens=5,
    trace_log_writer=None, started=None,
    kv_cache_generate_kwargs=None,
    mole_runtime=None,
    loaded_bank=None, x_user_id=None,
    adapter_lock=None, adapter_names=None, always_lock=False,
    requested_adapter=None, active_adapter=None,
    canary_outcome=None,
    logits_processor=None,
    ngram_config=None,
    reasoning_parser=None,
    response_id=None, conversation_id=None,
    trace_adapter=None, canary_bucket=None,
    stop=(),
    frames=None,
    model_getter=None,
    reservation=None,
    draft_uses_uad: Optional[bool] = None,
):
    """Generator that yields SSE chunks for streaming responses.

    A plain request streams: ``generate`` runs on a worker thread and each piece of
    text is sent as it is produced. Four kinds of request still generate the whole
    reply first and send it afterwards, because streaming them is not safe:

    * ``reasoning_parser`` cuts reasoning blocks out of the finished text;
    * ``mole_runtime`` blends adapters in its own decode loop, not in ``generate``;
    * a draft model or n-gram lookup (assisted decoding) is not streamed here, as
      ``soup serve`` has always told the user (see the note printed at startup);
    * a model whose generation config sets beam search or several return
      sequences, which ``generate`` refuses to combine with a streamer
      (``_can_stream``).

    ``stop`` (#2549) are the stop strings: the reply is cut before the first one. While
    streaming, text that could be the start of a stop string is held back (see
    ``StopFilter``), generation is ended as soon as one is complete, and the held text
    follows when the reply ends without a match. Every other request is cut after the
    reply is complete.

    ``frames`` is the wire format (#2515): ``_OpenAIStreamFrames`` for
    ``/v1/chat/completions`` (the default), ``_AnthropicStreamFrames`` for
    ``/v1/messages``. The generation, the stripping, the stop handling and the
    full-generation cases above are the same for both.

    ``response_id`` (a fresh uuid when not given) rides in every OpenAI chunk next to the
    OpenAI-style ``id`` (and in ``message_start`` of an Anthropic stream, as
    ``message.response_id``, when the frames were built with it). The conversation record
    is written once the answer is generated, before the remaining chunks and the final
    chunk go out. A client that disconnects while tokens are streaming still leaves the
    record its id refers to: the text it was sent, with ``finish_reason``
    ``"client_disconnected"``.
    """
    if response_id is None:
        response_id = str(uuid.uuid4())
    if frames is None:
        frames = _OpenAIStreamFrames(model_name, response_id=response_id)
    stops = tuple(stop)
    stopper = StopFilter(stops)
    prompt_tokens_for_log = None
    completion_tokens_for_log = 0
    sent = ""  # the text already sent while the reply was being generated
    try:
        for frame in frames.start(
            _count_prompt_tokens(tokenizer, messages) if frames.needs_prompt_tokens else 0
        ):
            yield frame
        # v0.71.17 #260 — re-select the per-user bank inside the generator's own
        # context. set_active_user runs in the sync endpoint thread, but this
        # generator is iterated later by the async event loop in a DIFFERENT
        # contextvars.Context, so the endpoint's selection is not visible here.
        # Re-set so streamed requests still apply per-user steering (and fail
        # closed to no-steering for an unknown / absent id). The worker thread
        # below runs in a copy of this context, so it sees the selection too.
        if loaded_bank is not None:
            loaded_bank.set_active_user(x_user_id)
        if mole_runtime is not None:
            # v0.71.17 #259 — MoLE blends per-token via a custom decode loop;
            # generate the full text then simulate streaming.
            (
                response_text, prompt_tokens_for_log, completion_tokens_for_log,
                finish_reason,
            ) = mole_runtime.generate_text(
                messages,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
            )
        else:
            def generate(**streaming):
                # v0.71.33 — select the request's LoRA adapter under the generation
                # lock (resolved in the endpoint, applied here where generate runs).
                # Entered on whichever thread calls generate, so the lock is taken
                # and released by the same thread.
                with _adapter_scope(
                    model, adapter_lock, adapter_names,
                    requested_adapter, active_adapter,
                    always_lock=always_lock,
                    model_getter=model_getter,
                    reservation=reservation,
                ) as selected_model:
                    if reservation is not None:
                        reservation.start_generation()
                    return _generate_response(
                        selected_model, tokenizer, messages,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        assistant_model=assistant_model,
                        assistant_tokenizer=assistant_tokenizer,
                        draft_uses_uad=draft_uses_uad,
                        num_assistant_tokens=num_assistant_tokens,
                        logits_processor=logits_processor,
                        ngram_config=ngram_config,
                        kv_cache_generate_kwargs=kv_cache_generate_kwargs,
                        **streaming,
                    )

            if (
                reasoning_parser is None
                and assistant_model is None
                and ngram_config is None
                and _can_stream(model)
            ):
                outcome: dict = {}
                stop_event = reservation.stop_event if reservation else threading.Event()
                pieces = _iter_generated_text(
                    tokenizer, generate, outcome, stop_event, reservation=reservation,
                )
                emitter = _StripEmitter()
                try:
                    for piece in pieces:
                        # After a stop string only the end of the stream is wanted:
                        # what the model still says is read and dropped.
                        text = stopper.feed(emitter.feed(piece))
                        if text:
                            sent += text
                            yield frames.text(text)
                        if stopper.matched is not None:
                            stop_event.set()
                except (GeneratorExit, _StreamDisconnectedError) as exc:
                    # Client gone mid-stream: stop generate() first, then leave the record
                    # its response_id refers to, holding the text it was actually sent.
                    pieces.close()
                    if started is not None and (reservation is None or reservation.started):
                        _write_conversation_record(
                            trace_log_writer,
                            response_id=response_id,
                            conversation_id=conversation_id,
                            model_name=model_name,
                            messages=messages,
                            response_text=sent,
                            finish_reason="client_disconnected",
                            started=started,
                            prompt_tokens=None,
                            completion_tokens=None,
                            adapter=(
                                reservation.applied if reservation is not None else trace_adapter
                            ),
                            canary_bucket=canary_bucket,
                        )
                    if isinstance(exc, GeneratorExit):
                        raise
                    return
                finally:
                    # Client gone (GeneratorExit): close the text iterator now, which
                    # sets the stop event for generate(). It does not wait for the worker.
                    pieces.close()
                (
                    response_text, prompt_tokens_for_log, completion_tokens_for_log, finish_reason,
                ) = outcome["result"]
            else:
                (
                    response_text, prompt_tokens_for_log, completion_tokens_for_log, finish_reason,
                ) = generate()
    except _AdapterUnavailableError:
        yield frames.error(_ADAPTER_UNAVAILABLE)
        return
    except _ClientInputError as exc:
        # The client's input, not a server fault: the stream ends in an error frame, and no
        # canary failure is recorded.
        logger.info("request refused: %s", exc)
        yield frames.error()
        return
    except Exception:
        if canary_outcome is not None:
            canary_outcome(False)
        logger.exception("Stream generation error")
        yield frames.error()
        return

    if canary_outcome is not None:
        canary_outcome(True)

    # Strip reasoning blocks if configured
    if reasoning_parser is not None:
        from soup_cli.utils.reasoning_parser import strip_reasoning

        response_text = strip_reasoning(
            response_text, reasoning_parser,
        )

    # #2549 — the finished reply, cut before the first stop string. When the stop string
    # was reached while streaming, this is what was sent; when it was not (the
    # streamer held text back, or the request is not streamed), what follows below sends
    # the rest of this text, never what comes after the stop string.
    response_text, matched_stop = cut_at_stop(response_text, stops)
    matched_stop = stopper.matched or matched_stop
    if matched_stop is not None:
        finish_reason = "stop"

    # v0.40.3 (#33 (b)) — passive request log on the streaming path, as a version 1
    # conversation record. Latency is measured from the BEFORE-generation mark passed
    # in by the chat_completions handler. Skipped if the writer is None or `started`
    # is missing; errors are swallowed (passive log). Written before the remaining
    # chunks and the final chunk, so the record exists by the time the client has
    # the whole answer and its response_id. It holds the reply as cut at a stop string.
    if started is not None:
        _write_conversation_record(
            trace_log_writer,
            response_id=response_id,
            conversation_id=conversation_id,
            model_name=model_name,
            messages=messages,
            response_text=response_text,
            finish_reason=finish_reason,
            started=started,
            prompt_tokens=prompt_tokens_for_log,
            completion_tokens=completion_tokens_for_log,
            adapter=reservation.applied if reservation is not None else trace_adapter,
            canary_bucket=canary_bucket,
        )

    if not sent:
        # Nothing went out while generating (reasoning parser, draft model, n-gram,
        # MoLE, a generate() that never called the streamer, or an empty reply):
        # send the finished reply word by word.
        words = response_text.split(" ")
        for idx, word in enumerate(words):
            yield frames.text(word if idx == 0 else f" {word}")
    elif response_text.startswith(sent):
        # Whatever the streamer did not release; the stripped reply is what counts.
        if len(response_text) > len(sent):
            yield frames.text(response_text[len(sent):])
    else:
        # The incremental decode and the final decode disagree (a tokenizer that
        # decodes a suffix differently from the same text in context): what was
        # already sent stays sent.
        logger.debug("streamed text differs from the final decode; nothing more is sent")

    # Final chunk(s): the finish reason, and for Anthropic the token count too.
    # An engine that did not report the completion count leaves it None: the Anthropic
    # ``message_delta`` still needs a number, and the conversation record above kept the None.
    yield from frames.end(
        finish_reason, int(completion_tokens_for_log or 0), matched_stop
    )
