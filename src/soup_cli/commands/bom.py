"""soup bom — CycloneDX ML-BOM + SPDX AI emitter (v0.59.0 Part A)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.markup import escape
from rich.text import Text

from soup_cli.commands._common import refuse_output_over_input
from soup_cli.utils.bom import BomEntry, attach_energy, render_bom, write_bom
from soup_cli.utils.energy import EnergyMeasurement
from soup_cli.utils.paths import enforce_under_cwd_and_no_symlink
from soup_cli.utils.terminal import strip_control

console = Console()

_EXIT_ATTACH_FAILED = 1
_EXIT_USAGE = 2

app = typer.Typer(
    no_args_is_help=True,
    help="Emit CycloneDX ML-BOM + SPDX AI BOMs from registry entries (v0.59.0).",
)


@app.command("emit")
def emit_cmd(
    name: str = typer.Option(..., "--name", help="Model / adapter name."),
    version: str = typer.Option("0.1.0", "--version", help="Model version string."),
    base_model: str = typer.Option(
        ..., "--base-model", help="HF repo id of the base model.",
    ),
    base_sha: str = typer.Option(..., "--base-sha", help="SHA-256 of the base model."),
    config_sha: str = typer.Option(
        ..., "--config-sha", help="SHA-256 of the resolved soup.yaml config.",
    ),
    data_sha: Optional[str] = typer.Option(
        None, "--data-sha", help="SHA-256 of the training dataset.",
    ),
    task: str = typer.Option("sft", "--task", help="Training task (sft / dpo / grpo / ...)."),
    license_id: Optional[str] = typer.Option(
        None, "--license",
        help="License: an SPDX id (e.g. Apache-2.0, MIT; case-insensitive), an SPDX "
             "expression (Apache-2.0 OR MIT), or any other name.",
    ),
    fmt: str = typer.Option(
        "cyclonedx", "--format", "-f",
        help="Output BOM format: cyclonedx | spdx | both.",
    ),
    output: Optional[str] = typer.Option(
        None, "--output", "-o",
        help=("Output file path (cwd-contained). When --format=both, "
              "this is the prefix and Soup writes <prefix>.cdx.json + "
              "<prefix>.spdx.json."),
    ),
    energy_path: Optional[str] = typer.Option(
        None, "--energy", "-e",
        help="Path to energy measurement JSON.",
    ),
    attach_to_registry: Optional[str] = typer.Option(
        None, "--attach-to-registry",
        help="Attach the emitted BOM file(s) to a registry entry id (needs --output).",
    ),
) -> None:
    """Emit a CycloneDX + SPDX BOM from CLI-supplied SHAs."""
    fmt_lc = fmt.lower()
    if fmt_lc not in {"cyclonedx", "spdx", "both"}:
        console.print(
            Text(
                f"Unsupported --format: {strip_control(fmt)} (use cyclonedx | spdx | both)",
                style="red",
            )
        )
        raise typer.Exit(2)

    # --output must not land on --energy, including the derived names under
    # --format both. Checked before anything is written (#3717).
    if output is not None and energy_path is not None:
        if fmt_lc == "both":
            targets = [
                ("--output", output + ".cdx.json"),
                ("--output", output + ".spdx.json"),
            ]
        else:
            targets = [("--output", output)]
        refuse_output_over_input(
            [("--energy", energy_path)], targets, console=console, exit_code=_EXIT_USAGE,
        )

    measurement = None
    if energy_path is not None:
        try:
            validated = enforce_under_cwd_and_no_symlink(energy_path, "--energy")
        except ValueError as exc:
            console.print(Text(f"Energy path rejected: {strip_control(exc)}", style="red"))
            raise typer.Exit(2)
        if not Path(validated).is_file():
            console.print(Text(f"Energy file not found: {strip_control(validated)}", style="red"))
            raise typer.Exit(2)
        try:
            raw = Path(validated).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            console.print(Text(f"Cannot read energy file: {strip_control(exc)}", style="red"))
            raise typer.Exit(2)
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            console.print(f"[red]Malformed JSON in energy file: {escape(str(exc))}[/]")
            raise typer.Exit(2)
        try:
            measurement = EnergyMeasurement(**parsed)
        except (TypeError, ValueError) as exc:
            console.print(
                Text(f"Invalid energy measurement: {strip_control(exc)}", style="red")
            )
            raise typer.Exit(2)

    try:
        entry = BomEntry(
            name=name,
            version=version,
            base_model=base_model,
            base_sha=base_sha,
            config_sha=config_sha,
            data_sha=data_sha,
            task=task,
            license=license_id,
            parents=(),
            artifacts=(),
            created_at=datetime.now(tz=timezone.utc).isoformat(),
        )
    except (TypeError, ValueError) as exc:
        console.print(f"[red]Invalid BOM input: {escape(str(exc))}[/]")
        raise typer.Exit(2)

    if measurement is not None:
        entry = attach_energy(entry, measurement)

    if fmt_lc == "both":
        if output is None:
            console.print(
                "[red]--format=both requires --output prefix (writes "
                "<prefix>.cdx.json + <prefix>.spdx.json)[/]"
            )
            raise typer.Exit(2)
        try:
            cdx_path = write_bom(entry, "cyclonedx", output + ".cdx.json")
            spdx_path = write_bom(entry, "spdx", output + ".spdx.json")
        except (TypeError, ValueError) as exc:
            console.print(Text(f"Write failed: {strip_control(exc)}", style="red"))
            raise typer.Exit(2)
        console.print(
            Text.assemble(
                ("Wrote CycloneDX BOM", "green"), " -> ", strip_control(cdx_path), "\n",
                ("Wrote SPDX BOM", "green"), " -> ", strip_control(spdx_path),
            )
        )
        if attach_to_registry is not None:
            _attach_bom(attach_to_registry, [cdx_path, spdx_path])
        return

    if output is None:
        # Print to stdout — nothing on disk to attach.
        if attach_to_registry is not None:
            console.print(
                "[red]--attach-to-registry needs --output "
                "(nothing written to attach).[/]"
            )
            raise typer.Exit(_EXIT_USAGE)
        # Machine-readable BOM JSON: raw stdout, not console.print — Rich
        # folds long lines and parses ``[...]`` as markup when piped (issue #1468).
        typer.echo(render_bom(entry, fmt_lc))
        return

    try:
        written = write_bom(entry, fmt_lc, output)
    except (TypeError, ValueError) as exc:
        console.print(Text(f"Write failed: {strip_control(exc)}", style="red"))
        raise typer.Exit(2)
    console.print(
        Text.assemble((f"Wrote BOM ({fmt_lc})", "green"), " -> ", strip_control(written))
    )
    if attach_to_registry is not None:
        _attach_bom(attach_to_registry, [written])


def _attach_bom(registry_id: str, paths: list[str]) -> None:
    """Attach emitted BOM file(s) to a registry entry as kind ``bom``.

    A requested registry attachment is part of command success: lookup or
    attachment failures exit non-zero after leaving the BOM on disk.
    """
    try:
        from soup_cli.registry.attach import attach_artifact
    except ImportError as exc:
        console.print(
            f"[red]Error:[/] could not import registry attach helper: {escape(str(exc))}"
        )
        raise typer.Exit(_EXIT_ATTACH_FAILED) from exc
    for path in paths:
        try:
            attach_artifact(registry_id, path=path, kind="bom")
        except Exception as exc:  # noqa: BLE001
            console.print(
                Text.assemble(
                    ("Error:", "red"), " could not attach to registry: ", strip_control(exc)
                )
            )
            raise typer.Exit(_EXIT_ATTACH_FAILED) from exc
        console.print(
            Text.assemble(
                ("Attached", "green"), " bom to registry entry ",
                (strip_control(registry_id), "bold"), " ", (f"({strip_control(path)})", "dim"),
            )
        )
