"""soup migrate - import configs from LLaMA-Factory, Axolotl, and Unsloth."""

import json
import os
from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax
from rich.text import Text

from soup_cli.utils.paths import paste_arg
from soup_cli.utils.terminal import for_terminal, strip_control, terminal_text

console = Console()

SUPPORTED_SOURCES = ("llamafactory", "axolotl", "unsloth")


def _next_train_hint(
    output: object,
    *,
    windows_separators: bool | None = None,
) -> Text:
    """Format the follow-up training command as one portable argument or prose."""
    if windows_separators is None:
        windows_separators = os.sep == "\\"
    spelled = paste_arg(output, windows_separators=windows_separators)
    if spelled is None:
        return Text(
            "Next: pass the path above as --config to soup train. Quote it for your shell.",
            style="dim",
        )
    return terminal_text(f"Next: soup train --config {spelled}", "dim")


def migrate(
    source: str = typer.Option(
        ...,
        "--from",
        help="Source tool: llamafactory, axolotl, or unsloth",
    ),
    config_file: str = typer.Argument(
        ...,
        help="Path to the source config file (.yaml or .ipynb)",
    ),
    output: str = typer.Option(
        "soup.yaml",
        "--output",
        "-o",
        help="Output path for generated soup.yaml",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Print generated config without writing to file",
    ),
    yes: bool = typer.Option(
        False,
        "--yes",
        "-y",
        help="Skip confirmation prompts",
    ),
):
    """Import a config from LLaMA-Factory, Axolotl, or Unsloth notebook."""
    from soup_cli.migrate.common import (
        config_to_yaml,
        validate_input_path,
        validate_output_path,
    )

    # Validate source
    if source not in SUPPORTED_SOURCES:
        console.print(
            f"[red]Unknown source: {for_terminal(source)}[/]\n"
            f"Supported: {', '.join(SUPPORTED_SOURCES)}",
            emoji=False,
        )
        raise typer.Exit(1)

    # Validate input path
    input_path = Path(config_file)
    try:
        input_path = validate_input_path(input_path)
    except ValueError as exc:
        console.print(f"[red]{for_terminal(exc)}[/]", emoji=False)
        raise typer.Exit(1)

    # Keep the permissive content check for explicit .jsonl files. For every
    # other suffix, require two complete JSON objects on separate lines so a
    # single JSON config or notebook is not mistaken for training data.
    suffix = input_path.suffix.lower()
    is_jsonl = (
        suffix == ".jsonl" and _looks_like_jsonl(input_path)
    ) or (
        suffix != ".jsonl"
        and _looks_like_jsonl(input_path, require_multiple_objects=True)
    )
    if is_jsonl:
        console.print(
            f"[red]Expected a {source} YAML config; got JSONL "
            f"({for_terminal(input_path.name)}) — did you pass the wrong file?[/]",
            emoji=False,
        )
        console.print(
            "[dim]Tip: `soup migrate` migrates competitor *configs*, not "
            "training data. Pass the .yaml / .ipynb file instead.[/]"
        )
        raise typer.Exit(2)

    # Validate output path
    output_path = Path(output)
    if not dry_run:
        try:
            output_path = validate_output_path(output_path)
        except ValueError as exc:
            console.print(f"[red]{for_terminal(exc)}[/]", emoji=False)
            raise typer.Exit(1)

    # Run migration
    try:
        if source == "llamafactory":
            from soup_cli.migrate.llamafactory import migrate_llamafactory
            result = migrate_llamafactory(input_path)
        elif source == "axolotl":
            from soup_cli.migrate.axolotl import migrate_axolotl
            result = migrate_axolotl(input_path)
        elif source == "unsloth":
            from soup_cli.migrate.unsloth import migrate_unsloth
            result = migrate_unsloth(input_path)
    except ValueError as exc:
        console.print(f"[red]Migration failed:[/] {for_terminal(exc)}", emoji=False)
        raise typer.Exit(1)

    # Show warnings (untrusted config values: a Panel body is parsed as markup and
    # emoji codes, which console.print(emoji=False) does not reach)
    migration_warnings = result.get("_warnings", [])
    if migration_warnings:
        warning_text = "\n".join(f"  [yellow]![/] {for_terminal(w)}" for w in migration_warnings)
        console.print(Panel(
            Text.from_markup(warning_text, emoji=False),
            title="[yellow]Migration Warnings[/]",
            border_style="yellow",
        ))

    # Generate YAML
    yaml_str = config_to_yaml(result)

    # Validate output with schema before printing / writing
    from soup_cli.config.loader import load_config_from_string

    try:
        loaded_cfg = load_config_from_string(yaml_str)
    except Exception as exc:
        console.print(
            f"[red]Generated config failed schema validation: {for_terminal(exc)}[/]",
            emoji=False,
        )
        raise typer.Exit(1)

    task_val = getattr(loaded_cfg, "task", "unknown")
    quant_val = getattr(loaded_cfg.training, "quantization", "none")
    lora_obj = getattr(loaded_cfg.training, "lora", None)
    lora_r_val = getattr(lora_obj, "r", "none") if lora_obj is not None else "none"

    # Show generated config
    console.print(Panel(
        Syntax(yaml_str, "yaml", theme="monokai"),
        title=f"[bold green]Generated soup.yaml[/] (from {source})",
        subtitle=(
            f"[dim]Resolved: task={task_val}, "
            f"quantization={quant_val}, lora.r={lora_r_val}[/]"
        ),
    ))

    if dry_run:
        console.print("[dim]Dry run -- no file written.[/]")
        return

    # Check for existing file
    if output_path.exists() and not yes:
        # Click prints the prompt as plain text, so only the controls are stripped.
        confirm = typer.confirm(
            f"File '{strip_control(output)}' already exists. Overwrite?"
        )
        if not confirm:
            console.print("[yellow]Aborted.[/]")
            raise typer.Exit(0)

    # Write output
    output_path.write_text(yaml_str, encoding="utf-8")
    display_output = for_terminal(output, single_line=True)
    console.print(f"[green]\u2713[/] Config written to [bold]{display_output}[/]", emoji=False)
    console.print(_next_train_hint(output), soft_wrap=True)


def _looks_like_jsonl(path: Path, *, require_multiple_objects: bool = False) -> bool:
    """Inspect a bounded prefix for explicit or structurally identifiable JSONL.

    ``utf-8-sig``, not ``utf-8``: a UTF-8 BOM decodes to U+FEFF, which
    ``str.strip()`` does not remove because it is not whitespace, so a BOM'd
    JSONL file would sniff as *not* JSONL and silently lose the friendly
    error. Windows tooling writes that BOM by default, PowerShell's
    ``Out-File`` included (#675 review).

    Each of at most 64 line reads is bounded because a file with no newline is one single line. An
    unbounded line iteration pulled a measured 240.9 MB peak for a 120 MB
    one-liner. Unknown suffixes use the stricter mode: two non-blank lines must
    each be complete JSON objects, which separates JSONL from one JSON document.
    """
    try:
        with open(path, "r", encoding="utf-8-sig", errors="replace") as fh:
            object_count = 0
            for _ in range(64):
                line = fh.readline(65536)
                if not line:
                    break
                stripped = line.strip()
                if not stripped:
                    continue
                if not require_multiple_objects:
                    return stripped.startswith("{")
                if not line.endswith("\n") and len(line) >= 65536:
                    return False
                try:
                    value = json.loads(stripped)
                except json.JSONDecodeError:
                    return False
                if not isinstance(value, dict):
                    return False
                object_count += 1
                if object_count == 2:
                    return True
    except OSError:
        return False
    return False
