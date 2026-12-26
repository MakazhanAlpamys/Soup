"""v0.44.0 Part D — `soup quantize` standalone (ergonomic alias for `soup export`).

Prints the equivalent `soup export ...` invocation. We intentionally do NOT
in-process call `commands.export.export` because Typer commands aren't
designed for re-entry from another command — pre-validation of arguments,
signal handlers, and Rich Console lifetimes can interact badly. The user
gets a copy-pasteable command instead.
"""

from __future__ import annotations

import shlex
from types import MappingProxyType

import typer
from rich.console import Console
from rich.text import Text

from soup_cli.commands.export import GGUF_QUANT_TYPES
from soup_cli.config.deprecation import EXPORT_FORMATS_REMOVED_IN
from soup_cli.utils.terminal import strip_control

console = Console()

VALID_FORMATS = frozenset({"gguf", "onnx", "tensorrt"})

_EXPORT_GGUF_TYPES = {name: name for name in GGUF_QUANT_TYPES}
GGUF_QUANT_FOR_BITS: MappingProxyType[int, str] = MappingProxyType(
    {
        4: _EXPORT_GGUF_TYPES["q4_k_m"],
        5: _EXPORT_GGUF_TYPES["q5_k_m"],
        8: _EXPORT_GGUF_TYPES["q8_0"],
        16: _EXPORT_GGUF_TYPES["f16"],
    }
)


def quantize(
    model_path: str = typer.Argument(
        ...,
        help="Source checkpoint (safetensors directory or single .safetensors).",
    ),
    to: str = typer.Option(
        "gguf",
        "--to",
        help="Target format: gguf | onnx | tensorrt.",
    ),
    bits: int = typer.Option(
        4,
        "--bits",
        help="Quantization bits (gguf: 4, 5, 8, or 16; 1-16 accepted for onnx/tensorrt).",
    ),
    output: str = typer.Option(
        None,
        "--output",
        "-o",
        help="Destination directory (default: <model_path>-<to>).",
    ),
) -> None:
    """Quantize a model - ergonomic alias for `soup export --format <to>`.

    Example:
      soup quantize ./out --to gguf --bits 4
    """
    canonical = to.lower().strip()
    if canonical not in VALID_FORMATS:
        console.print(
            Text(
                f"--to must be one of {sorted(VALID_FORMATS)}; got {strip_control(repr(to))}",
                style="red",
            )
        )
        if canonical in ("awq", "gptq"):
            console.print(
                f"[yellow]--to {canonical} was removed in v{EXPORT_FORMATS_REMOVED_IN}.[/]"
            )
        raise typer.Exit(code=2)
    if isinstance(bits, bool) or not isinstance(bits, int):
        console.print("[red]--bits must be int[/]")
        raise typer.Exit(code=2)
    if not (1 <= bits <= 16):
        console.print("[red]--bits must be in [1, 16][/]")
        raise typer.Exit(code=2)
    if canonical == "gguf" and bits not in GGUF_QUANT_FOR_BITS:
        supported = ", ".join(str(width) for width in GGUF_QUANT_FOR_BITS)
        console.print(
            f"[red]--bits {bits} has no GGUF quantization type; "
            f"supported widths are {supported}[/]"
        )
        raise typer.Exit(code=2)
    parts = ["soup", "export", "--model", model_path, "--format", canonical]
    if canonical == "gguf":
        parts.extend(["--quant", GGUF_QUANT_FOR_BITS[bits]])
    if output:
        parts.extend(["--output", output])
    rendered = " ".join(shlex.quote(part) for part in parts)
    console.print("[cyan]Run:[/]")
    console.print(Text(f"  {strip_control(rendered)}", style="bold"), soft_wrap=True)
    console.print(
        "[dim]Tip: `soup export --help` lists every advanced quantization flag.[/]"
    )
