"""soup lock — shared run lockfile (v0.67.0 Part E).

Subcommands:

- ``soup lock write``: render a ``soup.lock`` from operator-supplied
  base-model / dataset / env hashes.
- ``soup lock check``: compare a tracked ``soup.lock`` against a
  freshly-computed closure; exit 2 on drift, 3 on usage/missing lock.
- ``soup lock show``: print a tracked lock.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

import typer
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.text import Text

from soup_cli.utils.exit_codes import EXIT_GATE_FAILED, EXIT_USAGE_ERROR, GateCommand
from soup_cli.utils.terminal import for_terminal, strip_control

console = Console()

app = typer.Typer(no_args_is_help=True, help="Shared run lockfile")


def _derive_env_hash(env_lock: str, *, exit_code: int) -> str:
    """Return the env hash of ``env_lock``, as ``soup env lock`` wrote it.

    Shared by ``write`` and ``check`` (#3653) so both derive the same hash from
    the same file. A missing, unreadable or out-of-cwd env lock prints the
    reason and exits with ``exit_code`` (2 for ``write``, 3 for ``check``).
    """
    from soup_cli.utils.env_lock import compute_env_hash
    from soup_cli.utils.env_lock import read_lock as read_env_lock

    try:
        env_lock_obj = read_env_lock(env_lock)
    except FileNotFoundError as exc:
        console.print(
            f"[red]--env-hash not provided and {for_terminal(env_lock)} not found.[/]\n"
            "Either pass --env-hash <64-hex> explicitly, or run "
            "`soup env lock` first to create soup-env.lock.",
            emoji=False,
        )
        raise typer.Exit(exit_code) from exc
    except (TypeError, ValueError) as exc:
        console.print(f"[red]{for_terminal(exc)}[/]", emoji=False)
        raise typer.Exit(exit_code) from exc
    return compute_env_hash(env_lock_obj)


@app.command(name="write")
def write_lock_cmd(
    base_model: str = typer.Option(..., "--base-model", help="HF model id / path"),
    base_sha: str = typer.Option(..., "--base-sha", help="64-hex base-model SHA"),
    dataset_sha: str = typer.Option(..., "--dataset-sha", help="64-hex dataset SHA"),
    env_hash: Optional[str] = typer.Option(
        None,
        "--env-hash",
        help="64-hex env hash. If omitted, auto-derived from --env-lock "
        "(soup-env.lock) via `soup env lock`.",
    ),
    env_lock: str = typer.Option(
        "soup-env.lock",
        "--env-lock",
        help="Path to a soup-env.lock to auto-derive --env-hash from "
        "(used only when --env-hash is omitted).",
    ),
    output: str = typer.Option("soup.lock", "--output", "-o", help="Output path"),
):
    """Render a ``soup.lock`` from the base/dataset/env hashes.

    When ``--env-hash`` is omitted, it is auto-derived from ``--env-lock``
    (default ``soup-env.lock``) so an operator who ran ``soup env lock`` does
    not have to copy the hash by hand (v0.71.1 #224).
    """
    from soup_cli import __version__
    from soup_cli.utils.soup_lock import SoupLock, compute_lock_closure, write_lock

    # v0.71.1 #224 — auto-glue: derive the env hash from soup-env.lock when
    # the operator did not pass --env-hash explicitly. Treat an empty string
    # the same as omitted so `--env-hash ""` auto-derives rather than tripping
    # the generic 64-hex closure error.
    if not env_hash:
        env_hash = _derive_env_hash(env_lock, exit_code=2)

    try:
        closure = compute_lock_closure(
            base_model_sha=base_sha,
            dataset_sha=dataset_sha,
            env_hash=env_hash,
        )
        lock = SoupLock(
            soup_version=__version__,
            base_model=base_model,
            base_model_sha=base_sha,
            dataset_sha=dataset_sha,
            env_hash=env_hash,
            closure_sha=closure,
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        write_lock(lock, output)
    except (TypeError, ValueError) as exc:
        console.print(f"[red]{for_terminal(exc)}[/]", emoji=False)
        raise typer.Exit(2) from exc
    except OSError as exc:
        console.print(
            f"[red]Could not write lock file {for_terminal(output)}: {for_terminal(exc)}[/]",
            emoji=False,
        )
        raise typer.Exit(1) from exc

    console.print(
        Panel(
            Text.assemble(
                "Lock:        ",
                (strip_control(output), "bold"),
                "\nBase:        ",
                (strip_control(base_model), "bold"),
                "\nClosure SHA: ",
                (f"{closure[:12]}…", "bold"),
            ),
            title="soup.lock written",
        )
    )


@app.command(name="show")
def show_lock_cmd(
    path: str = typer.Argument("soup.lock", help="Path to soup.lock"),
):
    """Print a tracked lock file."""
    from soup_cli.utils.soup_lock import read_lock

    try:
        lock = read_lock(path)
    except (FileNotFoundError, TypeError, ValueError) as exc:
        console.print(f"[red]{for_terminal(exc)}[/]", emoji=False)
        raise typer.Exit(EXIT_USAGE_ERROR) from exc

    # The version, the base model and the date come from the file; the shas are
    # checked as 64 hex characters. The title is a Text so the path is not read as markup.
    console.print(
        Panel(
            Text.assemble(
                "Soup version:    ",
                (strip_control(lock.soup_version), "bold"),
                "\nBase model:      ",
                (strip_control(lock.base_model), "bold"),
                "\nBase SHA:        ",
                (f"{lock.base_model_sha[:16]}…", "bold"),
                "\nDataset SHA:     ",
                (f"{lock.dataset_sha[:16]}…", "bold"),
                "\nEnv hash:        ",
                (f"{lock.env_hash[:16]}…", "bold"),
                "\nClosure SHA:     ",
                (f"{lock.closure_sha[:16]}…", "bold"),
                "\nCreated at:      ",
                (strip_control(lock.created_at), "bold"),
            ),
            title=Text(f"soup.lock — {strip_control(path)}"),
        )
    )


@app.command(name="check", cls=GateCommand)
def check_lock_cmd(
    path: str = typer.Argument("soup.lock", help="Path to tracked soup.lock"),
    base_sha: str = typer.Option(..., "--base-sha", help="64-hex current base-model SHA"),
    dataset_sha: str = typer.Option(..., "--dataset-sha", help="64-hex current dataset SHA"),
    env_hash: Optional[str] = typer.Option(
        None,
        "--env-hash",
        help="64-hex current env hash. If omitted, derived from --env-lock "
        "(soup-env.lock) the same way `soup lock write` derives it.",
    ),
    base_model: str = typer.Option(..., "--base-model", help="Current base model id"),
    env_lock: str = typer.Option(
        "soup-env.lock",
        "--env-lock",
        help="Path to the current soup-env.lock to derive --env-hash from "
        "(used only when --env-hash is omitted).",
    ),
):
    """Refuse with exit 2 if the lock has drifted from current state.

    When ``--env-hash`` is omitted, the current env hash is derived from
    ``--env-lock`` (default ``soup-env.lock``, written by ``soup env lock``),
    exactly as ``soup lock write`` derives it (#3653).
    """
    from soup_cli import __version__
    from soup_cli.utils.soup_lock import (
        SoupLock,
        check_lock_drift,
        compute_lock_closure,
        read_lock,
    )

    try:
        expected = read_lock(path)
    except (FileNotFoundError, TypeError, ValueError) as exc:
        console.print(f"[red]{for_terminal(exc)}[/]", emoji=False)
        raise typer.Exit(EXIT_USAGE_ERROR) from exc

    # #3653: read after the tracked lock, so a missing soup.lock keeps its message.
    if not env_hash:
        env_hash = _derive_env_hash(env_lock, exit_code=EXIT_USAGE_ERROR)

    try:
        closure = compute_lock_closure(
            base_model_sha=base_sha,
            dataset_sha=dataset_sha,
            env_hash=env_hash,
        )
        # Use the existing soup_version + created_at from `expected` so the
        # comparison stays content-only (drift only counts the 5 content
        # fields per `check_lock_drift`).
        actual = SoupLock(
            soup_version=expected.soup_version,
            base_model=base_model,
            base_model_sha=base_sha,
            dataset_sha=dataset_sha,
            env_hash=env_hash,
            closure_sha=closure,
            created_at=expected.created_at,
        )
    except (TypeError, ValueError) as exc:
        console.print(f"[red]{for_terminal(exc)}[/]", emoji=False)
        raise typer.Exit(EXIT_USAGE_ERROR) from exc

    drift = check_lock_drift(expected, actual)
    display_path = strip_control(path)
    if drift.ok:
        console.print(
            Panel(
                Text.assemble(
                    "Lock:        ",
                    (display_path, "bold"),
                    "\nStatus:      ",
                    ("OK", "green"),
                    " — closure matches",
                ),
                title="soup lock check",
            )
        )
        return

    console.print(
        Panel(
            Text.assemble(
                "Lock:    ",
                (display_path, "bold"),
                "\nStatus:  ",
                ("DRIFT", "red"),
            ),
            title="soup lock check",
        )
    )
    for change in drift.changes:
        console.print(f"  [red]- {escape(change)}[/]")
    if __version__ != expected.soup_version:
        console.print(
            f"[yellow]Note: soup version changed "
            f"({for_terminal(expected.soup_version)} -> {escape(__version__)})[/]",
            emoji=False,
        )
    raise typer.Exit(EXIT_GATE_FAILED)
