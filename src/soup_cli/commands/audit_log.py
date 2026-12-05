"""soup audit-log — HIPAA/SOC2 JSONL audit log CLI (v0.59.0 Part D)."""

from __future__ import annotations

import json
from typing import Optional

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table
from rich.text import Text

from soup_cli.utils.audit_log import RotateError, _rotate, default_log_path, read_audit_tail
from soup_cli.utils.terminal import for_terminal, strip_control

console = Console()

app = typer.Typer(
    no_args_is_help=True,
    help="HIPAA/SOC2-shaped JSONL audit log (v0.59.0).",
)


@app.command("tail")
def tail_cmd(
    limit: int = typer.Option(50, "--limit", help="Max records to show (1-100000)."),
    path: Optional[str] = typer.Option(
        None, "--path",
        help="Override audit log path (default: $SOUP_AUDIT_LOG_PATH "
             "or ~/.soup/audit.jsonl).",
    ),
    json_out: bool = typer.Option(
        False, "--json", help="Emit raw JSONL instead of a table.",
    ),
) -> None:
    """Show the most recent audit records."""
    try:
        records = read_audit_tail(path, limit=limit)
    except (TypeError, ValueError) as exc:
        console.print(f"[red]Invalid arguments: {escape(str(exc))}[/]")
        raise typer.Exit(2)
    if json_out:
        for r in records:
            # Machine-readable JSONL: raw stdout, not console.print — Rich
            # folds lines at the console width when piped and parses ``[...]``
            # as markup, corrupting/breaking the output (issue #1468).
            typer.echo(json.dumps(r))
        return
    if not records:
        console.print("[dim]No audit records.[/]")
        return
    table = Table(title="soup audit-log tail")
    for header in ("timestamp", "command", "exit", "operator", "host"):
        table.add_column(header)
    for r in records:
        # Every field is whatever the log file holds, so each cell is a Text: never read
        # as markup or emoji codes.
        table.add_row(
            Text(strip_control(str(r.get("timestamp", "")))),
            Text(strip_control(str(r.get("command", "")))),
            Text(strip_control(str(r.get("exit_code", "")))),
            Text(strip_control(str(r.get("operator_id", "")))),
            Text(strip_control(str(r.get("host_id", "")))),
        )
    console.print(table)


@app.command("rotate")
def rotate_cmd(
    path: Optional[str] = typer.Option(
        None, "--path", help="Override audit log path.",
    ),
    cap_mb: int = typer.Option(
        100, "--cap-mb", min=1, max=10000, help="Rotation cap in MiB.",
    ),
) -> None:
    """Force a rotation pass at the current cap."""
    target = path if path is not None else default_log_path()
    try:
        rotated = _rotate(target, cap_bytes=cap_mb * 1024 * 1024)
    except (TypeError, ValueError) as exc:
        console.print(f"[red]Rotate failed: {escape(str(exc))}[/]")
        raise typer.Exit(2)
    except RotateError as exc:
        # A log over the cap that stayed where it was is a failure, not "nothing to
        # do": a cron job relying on this pass must hear about it (#3689).
        if exc.size is None:
            what = f"{for_terminal(target)} could not be checked against the {cap_mb} MiB cap"
        else:
            what = f"{for_terminal(target)} is over the {cap_mb} MiB cap but could not be rotated"
        console.print(f"[red]Rotate failed: {what}: {for_terminal(str(exc))}[/]", emoji=False)
        raise typer.Exit(1)
    if rotated:
        console.print(
            f"[green]Rotated {for_terminal(target)} -> {for_terminal(target)}.1[/]", emoji=False
        )
    else:
        console.print("[dim]No rotation needed.[/]")
