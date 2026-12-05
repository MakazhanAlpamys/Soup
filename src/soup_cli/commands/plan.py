"""`soup plan` — Terraform-shape pre-flight summary (v0.64.0 Part B).

Renders the cost / ETA / SHA / peak-VRAM summary for a planned training
run and writes ``soup.tfstate`` for ``soup apply`` to consult.
"""

from __future__ import annotations

import datetime as _dt
import os
from typing import TYPE_CHECKING, Tuple

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from soup_cli.utils.paths import is_under_cwd, paste_arg
from soup_cli.utils.terminal import strip_control, terminal_text
from soup_cli.utils.terraform_plan import (
    DEFAULT_STATE_FILE,
    TrainingState,
    build_plan,
    write_state,
)
from soup_cli.utils.yaml_limits import MAX_CONFIG_BYTES, load_yaml_file_limited

if TYPE_CHECKING:
    from soup_cli.config.schema import SoupConfig

console = Console()


def _load_yaml_config(
    path: str, *, minillm_on_policy: bool = False
) -> Tuple[dict, "SoupConfig"]:
    """The config's mapping and the ``SoupConfig`` validated from it.

    The plan's hashes come from the mapping; the peak-VRAM estimate prices the
    ``SoupConfig``, so ``soup plan`` validates the config once (#2306).
    """
    import stat as _stat

    import yaml

    if not isinstance(path, str):
        raise TypeError(f"config path must be str, got {type(path).__name__}")
    if "\x00" in path:
        raise ValueError("config path must not contain null bytes")
    if not is_under_cwd(path):
        raise ValueError(f"config {path!r} is outside cwd")
    # TOCTOU defence: reject symlink at the YAML path BEFORE open so a
    # pre-placed `soup.yaml -> /etc/shadow` cannot redirect the read.
    try:
        if os.path.lexists(path):
            st = os.lstat(path)
            if _stat.S_ISLNK(st.st_mode):
                raise ValueError("config path must not be a symlink")
        data = load_yaml_file_limited(path, f"config {path!r}", max_bytes=MAX_CONFIG_BYTES)
    except FileNotFoundError:
        raise
    except UnicodeDecodeError as exc:
        raise ValueError(
            f"Config {path!r} is not valid UTF-8: {exc.reason} at byte {exc.start}"
        ) from exc
    except yaml.YAMLError as exc:
        detail = " ".join(str(getattr(exc, "problem", None) or exc).split())[:200]
        mark = getattr(exc, "problem_mark", None)
        if mark is not None:
            detail += f" (line {mark.line + 1}, column {mark.column + 1})"
        raise ValueError(f"Config {path!r} is not valid YAML: {detail}") from exc
    except OSError as exc:
        raise ValueError(
            f"Config {path!r} cannot be read: {exc.strerror or type(exc).__name__}"
        ) from exc
    if not isinstance(data, dict):
        raise ValueError("config must parse to a dict")
    # The loader's own checks, so the plan refuses what `soup train` refuses,
    # with the same lines (exit 1). The plan is still built from ``data``.
    from soup_cli.config.loader import validate_config_mapping

    if minillm_on_policy:
        training = data.get("training")
        if not isinstance(training, dict):
            training = {}
        data = {**data, "training": {**training, "minillm_on_policy": True}}
    return data, validate_config_mapping(data)


def plan_cmd(
    config: str = typer.Option(
        "soup.yaml", "--config", "-c", help="Path to soup.yaml."
    ),
    state_file: str = typer.Option(
        DEFAULT_STATE_FILE,
        "--state",
        help="Path to write the state file (default: ./soup.tfstate).",
    ),
    minillm_on_policy: bool = typer.Option(
        False, "--minillm-on-policy",
        help="Use on-policy MiniLLM; requires training.minillm_enabled=true on task=distill.",
    ),
) -> None:
    """Render a pre-flight training plan + write ``soup.tfstate``."""
    from soup_cli.utils.model_shape import HUB_REQUEST_LINE

    try:
        cfg, soup_config = _load_yaml_config(config, minillm_on_policy=minillm_on_policy)
    except FileNotFoundError:
        console.print(terminal_text(f"Config not found: {config}", "red"))
        raise typer.Exit(1) from None
    except (TypeError, ValueError) as exc:
        console.print(terminal_text(exc, "red"))
        raise typer.Exit(2) from exc

    try:
        plan = build_plan(
            cfg,
            soup_config=soup_config,
            on_hub_request=lambda: console.print(f"[dim]{HUB_REQUEST_LINE}[/]"),
        )
    except (TypeError, ValueError) as exc:
        console.print(terminal_text(exc, "red"))
        raise typer.Exit(2) from exc

    state = TrainingState(
        plan=plan,
        applied=False,
        applied_at=None,
        run_id=None,
    )
    try:
        write_state(state, state_file)
    except (TypeError, ValueError) as exc:
        console.print(terminal_text(exc, "red"))
        raise typer.Exit(2) from exc

    table = Table(title="Training plan")
    table.add_column("Field")
    table.add_column("Value")
    table.add_row("base", terminal_text(plan.base))
    table.add_row("task", terminal_text(plan.task))
    table.add_row("config_sha", terminal_text(plan.config_sha[:16] + "..."))
    table.add_row("dataset_sha", terminal_text(plan.dataset_sha[:16] + "..."))
    table.add_row("estimated_cost", f"${plan.estimated_cost_usd:.4f}")
    table.add_row("estimated_minutes", f"{plan.estimated_minutes:.1f}")
    peak = terminal_text(
        f"{plan.peak_vram_gb:.1f}"
        if plan.peak_vram_gb is not None
        else f"unknown: {plan.peak_vram_reason or ''}"
    )
    training = cfg.get("training")
    offloading = training.get("activation_offloading") if isinstance(training, dict) else None
    if plan.peak_vram_gb is not None and offloading:
        # #2327: the figure charges every saved tensor as resident.
        peak.append(
            terminal_text(
                f"\ntraining.activation_offloading: {offloading} is not "
                "modelled; activations are charged as resident", "dim",
            )
        )
    table.add_row("peak_vram_gb", peak)
    table.add_row("spot_price_usd_per_hour", f"${plan.spot_price_usd_per_hour:.2f}")
    console.print(table)
    console.print(
        Panel(
            Text.assemble(
                terminal_text(f"Plan written to {state_file}.", "green"),
                "\nReview the numbers, then run `soup apply` to record the plan.",
            ),
            title="plan",
            border_style="green",
        )
    )


def _apply_train_hint(
    config: object,
    *,
    minillm_on_policy: bool = False,
    windows_separators: bool | None = None,
) -> Text:
    """Format the post-apply training command as one portable argument or prose."""
    if windows_separators is None:
        windows_separators = os.sep == "\\"
    spelled = paste_arg(config, windows_separators=windows_separators)
    if spelled is None:
        flag_note = " with --minillm-on-policy" if minillm_on_policy else ""
        return Text.assemble(
            "\nConfig: ",
            terminal_text(strip_control(config, single_line=True), "bold"),
            f"\nNow run soup train using the config path above as --config{flag_note}. "
            "Quote it for your shell.",
        )
    train_flag = " --minillm-on-policy" if minillm_on_policy else ""
    return Text.assemble(
        "\nNow run: ",
        terminal_text(f"soup train --config {spelled}{train_flag}", "bold"),
    )


def apply_cmd(
    config: str = typer.Option(
        "soup.yaml", "--config", "-c", help="Path to soup.yaml."
    ),
    state_file: str = typer.Option(
        DEFAULT_STATE_FILE,
        "--state",
        help="Path to the state file written by `soup plan`.",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Verify drift and exit without marking the plan as applied.",
    ),
    minillm_on_policy: bool = typer.Option(
        False, "--minillm-on-policy",
        help="Use on-policy MiniLLM; requires training.minillm_enabled=true on task=distill.",
    ),
) -> None:
    """Record the reviewed training plan, refusing on drift (v0.64.0)."""
    from soup_cli.utils.terraform_plan import build_plan, detect_drift, read_state

    try:
        cfg, _ = _load_yaml_config(config, minillm_on_policy=minillm_on_policy)
    except FileNotFoundError:
        console.print(terminal_text(f"Config not found: {config}", "red"))
        raise typer.Exit(1) from None
    except (TypeError, ValueError) as exc:
        console.print(terminal_text(exc, "red"))
        raise typer.Exit(2) from exc

    try:
        state = read_state(state_file)
    except FileNotFoundError:
        console.print(
            terminal_text(f"No state file at {state_file}; run `soup plan` first.", "red")
        )
        raise typer.Exit(1) from None
    except (TypeError, ValueError) as exc:
        console.print(terminal_text(exc, "red"))
        raise typer.Exit(2) from exc

    try:
        # Drift compares hashes, never the estimate, so the model is not read (no Hub request).
        plan_now = build_plan(cfg, estimate_vram=False)
    except (TypeError, ValueError) as exc:
        console.print(terminal_text(exc, "red"))
        raise typer.Exit(2) from exc

    drift = detect_drift(state, plan_now)
    if drift.has_drift:
        fields = ", ".join(drift.changed_fields)
        console.print(
            Panel(
                Text.assemble(
                    ("Drift detected.", "red"),
                    terminal_text(f" Plan no longer matches state: {fields}\n"),
                    "Run `soup plan` again to refresh, then re-apply.",
                ),
                title="apply",
                border_style="red",
            )
        )
        raise typer.Exit(3)

    if dry_run:
        console.print(
            Panel(
                f"[green]Dry-run.[/] No drift detected; would proceed.\n"
                f"Expected cost: ${plan_now.estimated_cost_usd:.4f} | "
                f"ETA: {plan_now.estimated_minutes:.1f} min",
                title="apply",
                border_style="green",
            )
        )
        return

    # Mark state applied; the operator starts the actual training run.
    new_state = TrainingState(
        plan=state.plan,
        applied=True,
        applied_at=_dt.datetime.now(_dt.timezone.utc).isoformat(),
        run_id=None,
    )
    try:
        write_state(new_state, state_file)
    except (TypeError, ValueError) as exc:
        console.print(terminal_text(exc, "red"))
        raise typer.Exit(2) from exc

    console.print(
        Panel(
            Text.assemble(
                terminal_text(f"Plan locked in {state_file}.", "green"),
                _apply_train_hint(config, minillm_on_policy=minillm_on_policy),
                "\nThis records the plan; it does not start training.",
            ),
            title="apply",
            border_style="green",
        )
    )


__all__ = ["apply_cmd", "plan_cmd"]
