"""soup runs — experiment tracking commands."""

from __future__ import annotations

import json
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.markup import escape as markup_escape
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from soup_cli.utils.code_revision import CodeRevision
from soup_cli.utils.run_cost import format_cost_usd
from soup_cli.utils.terminal import for_terminal, strip_control

console = Console()

app = typer.Typer(no_args_is_help=False, invoke_without_command=True)


def _recorded_code_revision(run: dict) -> CodeRevision:
    """Validate stored provenance too: a local database can be edited."""
    dirty = run.get("code_dirty")
    if type(dirty) is int and dirty in (0, 1):
        dirty = bool(dirty)
    try:
        return CodeRevision(commit=run.get("code_commit"), dirty=dirty)
    except ValueError:
        return CodeRevision()


def _code_state(run: dict) -> str:
    """Do not mistake an older or malformed observation for a clean tree."""
    dirty = _recorded_code_revision(run).dirty
    if dirty is None:
        return "unknown"
    return "dirty" if dirty else "clean"


def _filter_runs_by_cwd(
    runs: Iterable[dict], cwd: str, limit: int = -1
) -> list[dict]:
    """Return only runs whose output_dir is under ``cwd``.

    Runs with no ``output_dir`` are dropped. Comparisons use
    ``os.path.realpath + commonpath`` for Windows 8.3 short-name safety
    (project-wide path-containment convention).
    """
    cwd_real = os.path.realpath(cwd)
    kept: list[dict] = []
    for run in runs:
        out = run.get("output_dir")
        if not out:
            continue
        try:
            cand = os.path.realpath(out)
            if os.path.commonpath([cand, cwd_real]) == cwd_real:
                kept.append(run)
                if len(kept) == limit:
                    break
        except (ValueError, OSError):
            # Different drives on Windows / unreadable path — skip.
            continue
    return kept


@app.callback(invoke_without_command=True)
def list_runs(
    ctx: typer.Context,
    limit: int = typer.Option(20, "--limit", "-l", help="Max runs to show"),
    cwd_only: bool = typer.Option(
        False,
        "--cwd-only",
        help=(
            "Only show runs whose output_dir is under the current "
            "working directory (default: show all in ~/.soup/experiments.db)."
        ),
    ),
):
    """List all training runs.

    By default lists every run from the global ``~/.soup/experiments.db``.
    Use ``--cwd-only`` to restrict to runs anchored under the current
    directory.
    """
    if ctx.invoked_subcommand is not None:
        return

    from soup_cli.experiment.tracker import ExperimentTracker

    tracker = ExperimentTracker()
    if cwd_only:
        cwd = os.getcwd()
        runs = tracker.list_runs(
            limit=limit, select_runs=lambda rows: _filter_runs_by_cwd(rows, cwd, limit)
        )
    else:
        runs = tracker.list_runs(limit=limit)

    if not runs:
        console.print("[dim]No runs found. Train a model with:[/] [bold]soup train[/]")
        raise typer.Exit()

    table = Table(title="Training Runs")
    table.add_column("Run ID", style="bold cyan", no_wrap=True)
    table.add_column("Name")
    table.add_column("Model", max_width=30)
    table.add_column("Task")
    table.add_column("Status")
    table.add_column("Loss", justify="right")
    table.add_column("Steps", justify="right")
    table.add_column("Duration", justify="right")
    table.add_column("Date", no_wrap=True)

    for run in runs:
        # Format status with color
        status = run["status"]
        if status == "completed":
            status_str = "[green]completed[/]"
        elif status == "failed":
            status_str = "[red]failed[/]"
        else:
            # Show the real status (e.g. 'terminated' reconciled from a dead
            # watcher, issue #401) — never hardcode 'running' for a row that is
            # no longer running.
            status_str = f"[yellow]{status}[/]"

        # Format loss. `is not None`, not truthiness: a measured 0.0 is a loss and must
        # show, while NULL (a run that observed none) shows nothing.
        loss_str = ""
        if run.get("initial_loss") is not None and run.get("final_loss") is not None:
            loss_str = f"{run['initial_loss']:.3f} -> {run['final_loss']:.3f}"

        # Format duration
        duration_str = ""
        if run.get("duration_secs"):
            secs = run["duration_secs"]
            if secs >= 3600:
                duration_str = f"{secs / 3600:.1f}h"
            elif secs >= 60:
                duration_str = f"{secs / 60:.0f}m"
            else:
                duration_str = f"{secs:.0f}s"

        # Format date (just date + time, no seconds)
        date_str = run["created_at"][:16].replace("T", " ")

        # Shorten run_id for display
        short_id = run["run_id"]

        # experiment_name / base_model / task are config-derived: Text, not str, so a
        # crafted value is neither parsed as markup nor turned into an emoji.
        table.add_row(
            Text(strip_control(str(short_id))),
            Text(strip_control(str(run.get("experiment_name") or ""))),
            Text(strip_control(str(run.get("base_model") or ""))),
            Text(strip_control(str(run.get("task") or ""))),
            status_str,
            loss_str,
            str(run.get("total_steps") or ""),
            duration_str,
            date_str,
        )

    console.print(table)


@app.command()
def show(
    run_id: str = typer.Argument(..., help="Run ID (or prefix) to show"),
    plot: bool = typer.Option(True, "--plot/--no-plot", help="Show training curves"),
):
    """Show run details and available loss and training score curves."""
    from soup_cli.experiment.tracker import ExperimentTracker, run_lookup_failure

    tracker = ExperimentTracker()
    run = tracker.get_run(run_id)

    if not run:
        console.print(f"[red]{run_lookup_failure(tracker, run_id)}[/]", emoji=False)
        console.print("[dim]Use [bold]soup runs[/] to see all runs.[/]")
        raise typer.Exit(1)

    # Format status. Enumerated rather than a catch-all "else: running" —
    # that fallback used to print "running" for a "terminated" row too,
    # since _reconcile_orphaned_run (#401) and a "launching" MCP row both
    # fell through it silently (#764/#767 review).
    status = run["status"]
    if status == "completed":
        status_str = "[green]completed[/]"
    elif status == "failed":
        status_str = "[red]failed[/]"
    elif status == "stopped":
        status_str = "[yellow]stopped[/]"
    elif status == "terminated":
        status_str = "[red]terminated[/]"
    elif status == "launching":
        status_str = "[dim]launching[/]"
    else:
        status_str = "[yellow]running[/]"

    # Format duration
    duration_str = "-"
    if run.get("duration_secs"):
        secs = run["duration_secs"]
        hours = int(secs // 3600)
        minutes = int((secs % 3600) // 60)
        duration_str = f"{hours}h {minutes}m" if hours > 0 else f"{minutes}m"

    # A reinforcement-style run's training reward, shown under its loss; no line for a run
    # that logged none (every SFT-style run), so their output is what it always was.
    reward = _fmt_reward(tracker.get_reward_summary(run["run_id"]))

    # Build info panel — config-derived fields go through for_terminal and the
    # panel text is parsed with emoji codes off: escape() alone leaves ":name:"
    # codes and control characters in the text.
    info_lines = [
        f"Run ID:     [bold]{for_terminal(run['run_id'])}[/]",
        f"Name:       {for_terminal(run.get('experiment_name') or '-')}",
        f"Status:     {status_str}",
        f"Date:       {run['created_at'][:19].replace('T', ' ')}",
    ]
    # error_message (#764/#767): written by fail_run since #764, but read by
    # nothing until now — a failed run's "why" was sitting in the database
    # with no surface to show it.
    if run.get("error_message"):
        # error_message is exception text, not a config-derived string --
        # it can carry a remote error body verbatim, so it gets control-byte
        # stripping (for_terminal) rather than markup escaping alone (#767).
        info_lines.append(f"Error:      {for_terminal(run['error_message'])}")
    info_lines.extend([
        "",
        f"Model:      [bold]{for_terminal(run.get('base_model') or '-')}[/]",
        f"Revision:   {for_terminal(run.get('base_revision') or 'unknown')}",
        f"Identity:   {for_terminal(run.get('base_revision_source') or 'unknown')}",
        f"Commit:     {for_terminal(_recorded_code_revision(run).commit or 'unknown')}",
        f"State:      {_code_state(run)}",
        f"Task:       {for_terminal(run.get('task') or '-')}",
        f"Device:     {for_terminal(run.get('device_name') or '-')} "
        f"({for_terminal(run.get('device') or '-')})",
        f"GPU Memory: {for_terminal(run.get('gpu_memory') or '-')}",
        "",
        f"Loss:       {_fmt_loss(run)}",
        *([f"Reward:     {reward}"] if reward else []),
        f"Steps:      {run.get('total_steps') or '-'}",
        f"Duration:   {duration_str}",
        f"Cost:       {_fmt_cost(run)}",
        f"Output:     {for_terminal(run.get('output_dir') or '-')}",
    ])
    console.print(
        Panel(Text.from_markup("\n".join(info_lines), emoji=False), title="Run Details")
    )

    # Config section
    if run.get("config_json"):
        try:
            config = json.loads(run["config_json"])
            config_str = json.dumps(config, indent=2, default=str)
            # Truncate long configs
            if len(config_str) > 1500:
                config_str = config_str[:1500] + "\n..."
            # json.dumps already escapes control characters, so Text only has to
            # stop Rich from reading the JSON as markup or emoji codes.
            console.print(Panel(Text(config_str), title="Config"))
        except json.JSONDecodeError:
            pass

    # Eval results
    eval_results = tracker.get_eval_results(run_id=run["run_id"])
    if eval_results:
        eval_table = Table(title="Evaluation Results")
        eval_table.add_column("Benchmark", style="bold")
        eval_table.add_column("Score", justify="right")
        for result in eval_results:
            eval_table.add_row(
                Text(strip_control(str(result["benchmark"]))), f"{result['score']:.4f}"
            )
        console.print(eval_table)

    if plot:
        metrics = tracker.get_metrics(run["run_id"])
        if metrics:
            _plot_loss_curve(metrics)
            _plot_training_score_curves(metrics)


@app.command(short_help="Compare two local training runs side by side.")
def compare(
    run_1: str = typer.Argument(..., help="First run ID (or prefix)"),
    run_2: str = typer.Argument(..., help="Second run ID (or prefix)"),
):
    """Compare two local training runs side by side. The summary includes stored dataset
    SHA-256 hashes and the Code commit and Code state startup observations. The
    config table shows differing paths and labels fields absent
    from one run as not stored. If either full config is unavailable, the command
    identifies that run and skips the config table. The evaluation table uses the
    latest stored score for each benchmark and shows the right-minus-left delta
    when both runs have a score.
    """
    from soup_cli.experiment.tracker import ExperimentTracker, run_lookup_failure
    from soup_cli.registry.diff import config_diff, eval_delta

    tracker = ExperimentTracker()
    r1 = tracker.get_run(run_1)
    r2 = tracker.get_run(run_2)

    if not r1:
        console.print(f"[red]{run_lookup_failure(tracker, run_1)}[/]", emoji=False)
        raise typer.Exit(1)
    if not r2:
        console.print(f"[red]{run_lookup_failure(tracker, run_2)}[/]", emoji=False)
        raise typer.Exit(1)

    # Run ids, names, models and config values are stored text: every cell is a
    # Text, so none is parsed as markup or turned into an emoji.
    table = Table(title="Run Comparison")
    table.add_column("Metric", style="bold")
    table.add_column(Text(strip_control(r1["run_id"][:20])), justify="right")
    table.add_column(Text(strip_control(r2["run_id"][:20])), justify="right")

    rows = [
        ("Name", r1.get("experiment_name") or "-", r2.get("experiment_name") or "-"),
        ("Model", r1.get("base_model") or "-", r2.get("base_model") or "-"),
        ("Task", r1.get("task") or "-", r2.get("task") or "-"),
        ("Device", r1.get("device_name") or "-", r2.get("device_name") or "-"),
        ("Status", r1.get("status") or "-", r2.get("status") or "-"),
        ("Code commit", _recorded_code_revision(r1).commit or "unknown",
         _recorded_code_revision(r2).commit or "unknown"),
        ("Code state", _code_state(r1), _code_state(r2)),
        ("Dataset SHA-256", r1.get("training_data_sha256") or "unknown",
         r2.get("training_data_sha256") or "unknown"),
        ("Initial Loss", _fmt_float(r1.get("initial_loss")), _fmt_float(r2.get("initial_loss"))),
        ("Final Loss", _fmt_float(r1.get("final_loss")), _fmt_float(r2.get("final_loss"))),
        ("Steps", str(r1.get("total_steps") or "-"), str(r2.get("total_steps") or "-")),
        ("Duration", _fmt_duration(r1.get("duration_secs")),
         _fmt_duration(r2.get("duration_secs"))),
    ]
    # The training reward of a reinforcement-style run, under the loss rows. Added only when
    # one of the two runs has logged a reward (the other shows "-"): two SFT-style runs get
    # the table they always got.
    rewards = [tracker.get_reward_summary(run["run_id"]) for run in (r1, r2)]
    if any(rewards):
        at = next(i for i, row in enumerate(rows) if row[0] == "Final Loss") + 1
        rows[at:at] = [
            ("Initial Reward", *(_fmt_float(r["first"] if r else None) for r in rewards)),
            ("Final Reward", *(_fmt_float(r["last"] if r else None) for r in rewards)),
        ]

    # Keep the familiar summary, then compare the complete stored config below.
    c1, c2 = _stored_run_config(r1), _stored_run_config(r2)
    training1 = (c1 or {}).get("training", {})
    training2 = (c2 or {}).get("training", {})
    training1 = training1 if isinstance(training1, dict) else {}
    training2 = training2 if isinstance(training2, dict) else {}
    rows.extend([
        ("Epochs", str(training1.get("epochs", "-")), str(training2.get("epochs", "-"))),
        ("Learning Rate", str(training1.get("lr", "-")), str(training2.get("lr", "-"))),
        ("Batch Size", str(training1.get("batch_size", "-")),
         str(training2.get("batch_size", "-"))),
        ("Quantization", str(training1.get("quantization", "-")),
         str(training2.get("quantization", "-"))),
    ])

    lora1 = training1.get("lora", {})
    lora2 = training2.get("lora", {})
    lora1 = lora1 if isinstance(lora1, dict) else {}
    lora2 = lora2 if isinstance(lora2, dict) else {}
    rows.extend([
        ("LoRA r", str(lora1.get("r", "-")), str(lora2.get("r", "-"))),
        ("LoRA alpha", str(lora1.get("alpha", "-")), str(lora2.get("alpha", "-"))),
    ])

    for label, val1, val2 in rows:
        # Highlight differences
        style = "yellow" if val1 != val2 else ""
        table.add_row(
            label,
            Text(strip_control(val1), style=style),
            Text(strip_control(val2), style=style),
        )

    console.print(table)

    if c1 is None or c2 is None:
        for run, config in ((r1, c1), (r2, c2)):
            if config is None:
                run_id = strip_control(run["run_id"])
                console.print(
                    Text(f"Config comparison unavailable: config for {run_id} not stored.")
                )
    else:
        changes = config_diff(c1, c2)
        if not changes:
            console.print("No config differences.")
        else:
            config_table = Table(title="Config Differences")
            for heading in ("Path", "Kind", "Left", "Right"):
                config_table.add_column(heading)
            for change in changes:
                config_table.add_row(
                    Text(strip_control(change.path)),
                    "changed" if change.kind == "changed" else "not stored",
                    _config_cell(change.left, missing=change.kind == "added"),
                    _config_cell(change.right, missing=change.kind == "removed"),
                )
            console.print(config_table)

    deltas = eval_delta(
        tracker.get_eval_results(run_id=r1["run_id"]),
        tracker.get_eval_results(run_id=r2["run_id"]),
    )
    if not deltas:
        console.print("No stored evaluation scores.")
    else:
        eval_table = Table(title="Evaluation Comparison")
        eval_table.add_column("Benchmark")
        for heading in ("Left", "Right", "Delta (right - left)"):
            eval_table.add_column(heading, justify="right")
        for row in deltas:
            eval_table.add_row(
                Text(strip_control(str(row["benchmark"]))),
                f"{row['left']:.4f}" if row["left"] is not None else "-",
                f"{row['right']:.4f}" if row["right"] is not None else "-",
                f"{row['delta']:+.4f}" if row["delta"] is not None else "-",
            )
        console.print(eval_table)


def _stored_run_config(run: dict) -> Optional[dict]:
    """Read recorded JSON, without inventing defaults for historical runs."""
    try:
        config = json.loads(run.get("config_json"))
    except (TypeError, ValueError):
        return None
    return config if isinstance(config, dict) else None


def _config_cell(value: object, *, missing: bool) -> Text:
    """Keep missing distinct from JSON null, and stored text literal."""
    return Text("<not stored>" if missing else strip_control(json.dumps(value, ensure_ascii=False)))


@app.command()
def delete(
    run_id: str = typer.Argument(..., help="Run ID (or prefix) to delete"),
    force: bool = typer.Option(False, "--force", "-f", help="Skip confirmation"),
):
    """Delete a training run and its metrics."""
    from soup_cli.experiment.tracker import ExperimentTracker, run_lookup_failure

    tracker = ExperimentTracker()
    run = tracker.get_run(run_id)

    if not run:
        console.print(f"[red]{run_lookup_failure(tracker, run_id)}[/]", emoji=False)
        raise typer.Exit(1)

    if not force:
        # typer.confirm prints through click, not Rich: only the strip applies.
        if not typer.confirm(f"Delete run {strip_control(run['run_id'])}?"):
            raise typer.Exit()

    tracker.delete_run(run["run_id"])
    console.print(f"[green]Deleted run: {for_terminal(run['run_id'])}[/]", emoji=False)


def _checkpoint_step(checkpoint: Path) -> Optional[int]:
    """The step of a ``checkpoint-<step>`` directory, or None for another name."""
    try:
        return int(checkpoint.name.split("-")[-1])
    except ValueError:
        return None


def _checkpoint_to_keep(
    metrics: list[dict], checkpoint_steps: set[int]
) -> tuple[Optional[int], bool]:
    """The step of the checkpoint ``runs clean`` leaves whole, and whether it is a fallback.

    It is the checkpoint with the lowest finite loss recorded at its step. The
    comparison is made among the checkpoints: the run's lowest loss is often
    logged between two of them, and requiring an exact match left no
    checkpoint whole. When no checkpoint has a recorded loss (a run shorter
    than ``logging_steps`` records none at all, #1225), the latest checkpoint
    is kept, so the run can still be resumed.
    """
    import math

    at_checkpoints = [
        row
        for row in metrics
        if row.get("step") in checkpoint_steps
        and isinstance(row.get("loss"), (int, float))
        and math.isfinite(row["loss"])
    ]
    if at_checkpoints:
        return min(at_checkpoints, key=lambda row: row["loss"])["step"], False
    if checkpoint_steps:
        return max(checkpoint_steps), True
    return None, False


def _resolved_output_dir(run: dict) -> Optional[Path]:
    """A run's recorded output directory as ``runs clean`` compares it, or None."""
    out_dir_str = run.get("output_dir")
    if not out_dir_str:
        return None
    try:
        return Path(os.path.realpath(out_dir_str))
    except (OSError, ValueError):
        return None


@app.command()
def clean(
    run_id: Optional[str] = typer.Argument(
        None, help="Run ID (or prefix) to clean. Omit if --all is used."
    ),
    all_runs: bool = typer.Option(False, "--all", help="Cleanup all historical runs."),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Estimate space savings without deleting."
    ),
    force: bool = typer.Option(False, "--force", "-f", help="Skip confirmation"),
    keep_weights: bool = typer.Option(
        True, "--keep-weights/--no-keep-weights",
        help=(
            "Keep intermediate model weights and delete only optimizer and scheduler "
            "states (default). --no-keep-weights deletes whole non-best checkpoints."
        ),
    ),
):
    """Intelligently clean up redundant checkpoint files to reclaim disk space.

    The checkpoint with the lowest loss recorded at its step is left whole; when
    no checkpoint has a recorded loss, the latest one is.
    """
    import shutil

    from soup_cli.experiment.tracker import ExperimentTracker, run_lookup_failure

    tracker = ExperimentTracker()

    if all_runs and run_id:
        raise typer.BadParameter("Cannot use --all and RUN_ID together.")

    if all_runs:
        runs_to_clean = tracker.list_runs(limit=100000)
    elif run_id:
        run = tracker.get_run(run_id)
        if not run:
            console.print(f"[red]{run_lookup_failure(tracker, run_id)}[/]", emoji=False)
            raise typer.Exit(1)
        runs_to_clean = [run]
    else:
        console.print("[red]Must specify RUN_ID or use --all[/]")
        console.print("[dim]Example: soup runs clean run_2026...[/]")
        raise typer.Exit(1)

    if not runs_to_clean:
        console.print("[yellow]No runs to clean.[/]")
        raise typer.Exit()

    # Cross-platform containment: project convention requires
    # os.path.realpath + commonpath because Path.resolve() + relative_to()
    # silently mismatches on Windows 8.3 short names.
    from soup_cli.utils.paths import is_under_cwd

    total_bytes_to_reclaim = 0
    files_to_delete = []
    dirs_to_delete = []

    # Several runs can share one output directory (#2724). Each directory is
    # pruned once, so no path is listed, counted or deleted twice.
    runs_by_dir: dict[Path, list[dict]] = {}
    for run in runs_to_clean:
        output_dir = _resolved_output_dir(run)
        if output_dir is None or not is_under_cwd(output_dir) or not output_dir.exists():
            continue
        runs_by_dir.setdefault(output_dir, []).append(run)

    # Every run recorded at a directory keeps its best checkpoint, including
    # runs that are not being cleaned: `runs clean B` must not prune A's best.
    # Each directory's list starts from the runs being cleaned, so they are
    # protected even when `list_runs` does not return them.
    cleaned_ids = {run["run_id"] for runs in runs_by_dir.values() for run in runs}
    runs_at_dir = {output_dir: list(runs) for output_dir, runs in runs_by_dir.items()}
    recorded_runs = runs_to_clean if all_runs else tracker.list_runs(limit=100000)
    for run in recorded_runs:
        output_dir = _resolved_output_dir(run)
        if output_dir in runs_at_dir and run["run_id"] not in cleaned_ids:
            runs_at_dir[output_dir].append(run)

    for output_dir, runs_here in runs_at_dir.items():
        checkpoints = [d for d in output_dir.glob("checkpoint-*") if d.is_dir()]
        steps = {step for step in map(_checkpoint_step, checkpoints) if step is not None}
        keep_steps = set()
        for run in runs_here:
            keep_step, fallback = _checkpoint_to_keep(tracker.get_metrics(run["run_id"]), steps)
            if keep_step is not None:
                keep_steps.add(keep_step)
            if fallback and run["run_id"] in cleaned_ids:
                console.print(
                    f"[dim]{for_terminal(run['run_id'])}: no checkpoint has a recorded loss; "
                    f"keeping the latest, checkpoint-{keep_step}, whole.[/]",
                    emoji=False,
                )
        for ckpt in checkpoints:
            if _checkpoint_step(ckpt) in keep_steps:
                continue

            if keep_weights:
                for opt_file in ckpt.glob("optimizer*.pt"):
                    total_bytes_to_reclaim += opt_file.stat().st_size
                    files_to_delete.append(opt_file)
                for opt_file in ckpt.glob("optimizer*.safetensors"):
                    total_bytes_to_reclaim += opt_file.stat().st_size
                    files_to_delete.append(opt_file)
                for sch_file in ckpt.glob("scheduler.pt"):
                    total_bytes_to_reclaim += sch_file.stat().st_size
                    files_to_delete.append(sch_file)
            else:
                size = sum(f.stat().st_size for f in ckpt.rglob('*') if f.is_file())
                total_bytes_to_reclaim += size
                dirs_to_delete.append(ckpt)

    if total_bytes_to_reclaim == 0:
        console.print(
            "[green]No disposable checkpoint files found. "
            "Storage is already optimized.[/]"
        )
        raise typer.Exit()

    gb_to_reclaim = total_bytes_to_reclaim / (1024 ** 3)

    if dry_run:
        console.print(f"[bold]Dry Run:[/] Would reclaim [green]{gb_to_reclaim:.2f} GB[/] "
                      f"from {len(files_to_delete)} files "
                      f"and {len(dirs_to_delete)} directories.")
        for d in dirs_to_delete:
            console.print(f"  [red]Delete dir:[/]\t{for_terminal(d)}", emoji=False)
        for f in files_to_delete:
            console.print(f"  [red]Delete file:[/]\t{for_terminal(f)}", emoji=False)
        raise typer.Exit()

    if not force:
        console.print(f"Ready to reclaim [green]{gb_to_reclaim:.2f} GB[/] by pruning checkpoints.")
        if not typer.confirm("Do you want to proceed?"):
            raise typer.Exit()

    for f in files_to_delete:
        try:
            f.unlink()
        except OSError as e:
            console.print(
                f"[yellow]Warning:[/] Failed to delete file {for_terminal(f)}: {for_terminal(e)}",
                emoji=False,
            )
    for d in dirs_to_delete:
        try:
            shutil.rmtree(d)
        except OSError as e:
            console.print(
                f"[yellow]Warning:[/] Failed to delete directory {for_terminal(d)}: "
                f"{for_terminal(e)}",
                emoji=False,
            )

    console.print(f"[green]Successfully reclaimed {gb_to_reclaim:.2f} GB.[/]")


def _fmt_loss(run: dict) -> str:
    """Format loss as 'initial -> final'."""
    init = run.get("initial_loss")
    final = run.get("final_loss")
    if init is not None and final is not None:
        return f"{init:.4f} -> {final:.4f}"
    return "-"


def _fmt_reward(summary: Optional[dict]) -> Optional[str]:
    """The ``Reward:`` value of ``soup runs show``: ``first -> last (N steps)``.

    None for a run with no logged reward, so the line is left out for every non-RL run.
    """
    if not summary:
        return None
    count = summary["steps"]
    noun = "step" if count == 1 else "steps"
    if count == 1:
        return f"{summary['last']:.4f} ({count} {noun})"
    return f"{summary['first']:.4f} -> {summary['last']:.4f} ({count} {noun})"


def _fmt_float(val: Optional[float]) -> str:
    """Format a float or return '-'."""
    if val is not None:
        return f"{val:.4f}"
    return "-"


@app.command()
def replay(
    run_id: str = typer.Argument(..., help="Run ID (or prefix) to replay."),
    plot: bool = typer.Option(True, "--plot/--no-plot", help="Render loss curve"),
):
    """Replay a completed run's metrics — re-renders summary + loss curve."""
    from soup_cli.experiment.tracker import ExperimentTracker, run_lookup_failure
    from soup_cli.utils.replay import downsample, summarise

    tracker = ExperimentTracker()
    run = tracker.get_run(run_id)
    if run is None:
        console.print(f"[red]{run_lookup_failure(tracker, run_id)}[/]", emoji=False)
        raise typer.Exit(1)

    metrics = tracker.get_metrics(run["run_id"])
    summary = summarise(metrics)

    rendered = [
        f"Run ID:     [bold]{for_terminal(run['run_id'])}[/]",
        f"Status:     {for_terminal(run.get('status') or '-')}",
        f"Steps:      {summary.first_step or '-'} → {summary.last_step or '-'}"
        f" ({summary.total_rows} rows)",
    ]
    if summary.initial_loss is not None and summary.final_loss is not None:
        rendered.append(f"Loss:       {summary.initial_loss:.4f} → {summary.final_loss:.4f}")
    if summary.min_loss is not None and summary.min_loss_step is not None:
        rendered.append(
            f"Best:       {summary.min_loss:.4f} @ step {summary.min_loss_step}"
        )
    rendered.append(f"Cost:       {_fmt_cost(run)}")
    console.print(
        Panel(Text.from_markup("\n".join(rendered), emoji=False), title="Replay")
    )

    if plot and metrics:
        sampled = downsample(metrics)
        _plot_loss_curve(sampled)


def _fmt_cost(run: dict) -> str:
    """Render the per-run cost estimate. Falls back to a dash + label hint."""
    cost = run.get("cost_usd")
    label = run.get("cost_gpu_label")
    rendered = format_cost_usd(cost)
    if cost is not None and label:
        return f"{rendered} ({label})"
    return rendered


def _fmt_duration(secs: Optional[float]) -> str:
    """Format duration in seconds to human-readable string."""
    if secs is None:
        return "-"
    if secs >= 3600:
        return f"{secs / 3600:.1f}h"
    if secs >= 60:
        return f"{secs / 60:.0f}m"
    return f"{secs:.0f}s"


def _plot_loss_curve(metrics: list[dict]) -> None:
    """Render a loss-over-steps chart in the terminal using plotext."""
    try:
        import plotext as plt
    except ImportError:
        console.print(
            "[yellow]Install plotext for terminal charts:[/] "
            "[bold]pip install plotext[/]"
        )
        return

    valid = [m for m in metrics if m.get("loss") is not None]
    steps = [m["step"] for m in valid]
    losses = [m["loss"] for m in valid]

    if not steps:
        if any(m.get("reward") is not None for m in metrics):
            # PPO rows hold a reward and no loss: say so rather than imply nothing was logged.
            console.print("[dim]No loss data to plot: this run recorded a reward and no loss.[/]")
        else:
            console.print("[dim]No loss data to plot.[/]")
        return

    from soup_cli.utils.plotext_compat import render_line

    render_line(
        plt,
        steps,
        losses,
        console=console,
        label="loss",
        title="Training Loss",
        xlabel="Step",
        ylabel="Loss",
    )


def _plot_training_score_curves(metrics: list[dict]) -> None:
    """Plot score summaries over their logging windows, ending at each step."""
    try:
        import plotext as plt
    except ImportError:
        # The loss curve already prints the installation hint.
        return

    from soup_cli.experiment.reward_columns import finite_reward
    from soup_cli.utils.plotext_compat import render_line

    train = [
        row for row in metrics
        if row.get("kind") == "train" and finite_reward(row.get("reward")) is not None
    ]
    for key, label, title in (
        ("reward", "Mean score", "Training mean score"),
        ("reward_std", "Recorded spread", "Training recorded spread"),
    ):
        steps = []
        values = []
        for row in train:
            value = finite_reward(row.get(key))
            if value is not None:
                steps.append(row["step"])
                values.append(value)
        if steps:
            render_line(
                plt, steps, values, console=console, label=label, title=title,
                xlabel="Step", ylabel=label,
            )


@app.command(name="curriculum-curve")
def curriculum_curve(
    run_id: str = typer.Argument(..., help="Run ID (or prefix)."),
    history_path: str = typer.Option(
        None, "--history",
        help="Override path to curriculum_history.jsonl (default: under run output_dir).",
    ),
    width: int = typer.Option(10, "--width", min=4, max=200, help="Per-bucket column width."),
) -> None:
    """v0.48.0 (BETA) — visualise dynamic curriculum bucket weights."""
    import json
    import os
    import stat as _stat

    from soup_cli.experiment.tracker import ExperimentTracker, run_lookup_failure
    from soup_cli.utils.curriculum_dynamic import parse_history_jsonl, render_curve
    from soup_cli.utils.paths import is_under_cwd

    tracker = ExperimentTracker()
    run = tracker.get_run(run_id)
    if run is None:
        console.print(f"[red]{run_lookup_failure(tracker, run_id)}[/]", emoji=False)
        raise typer.Exit(1)

    if history_path is None:
        out_dir = str(run.get("output_dir") or ".")
        if "\x00" in out_dir:
            console.print("[red]run output_dir contains null bytes[/]")
            raise typer.Exit(2)
        candidate = os.path.join(out_dir, "curriculum_history.jsonl")
    else:
        candidate = history_path
    # Symlink check on the ORIGINAL path BEFORE realpath (matches v0.46.0
    # `_reject_symlink_target` pattern — realpath follows the symlink).
    try:
        _st = os.lstat(candidate)
    except FileNotFoundError:
        _st = None
    except OSError as exc:
        console.print(
            f"[red]history path is not stat-able:[/] "
            f"{for_terminal(os.path.basename(candidate))}",
            emoji=False,
        )
        raise typer.Exit(2) from exc
    if _st is not None and _stat.S_ISLNK(_st.st_mode):
        console.print(
            f"[red]history path is a symlink (rejected for safety):[/] "
            f"{for_terminal(os.path.basename(candidate))}",
            emoji=False,
        )
        raise typer.Exit(2)
    real = os.path.realpath(candidate)
    if not is_under_cwd(real):
        console.print("[red]history path is outside cwd[/]")
        raise typer.Exit(2)
    if not os.path.isfile(real):
        console.print(
            f"[yellow]curriculum_history.jsonl not found:[/] "
            f"{for_terminal(os.path.basename(real))}",
            emoji=False,
        )
        raise typer.Exit(1)
    max_history_bytes = 50 * 1024 * 1024  # 50 MB
    if os.path.getsize(real) > max_history_bytes:
        console.print("[red]history file exceeds 50 MB cap[/]")
        raise typer.Exit(2)

    rows = []
    max_lines = 100_000
    try:
        with open(real, "r", encoding="utf-8-sig") as fh:
            for lineno, line in enumerate(fh, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    console.print(
                        f"[red]history malformed: line {lineno} is not valid JSON[/]"
                    )
                    raise typer.Exit(2) from exc
                if len(rows) > max_lines:
                    console.print("[red]history exceeds 100k-row cap[/]")
                    raise typer.Exit(2)
    except UnicodeDecodeError as exc:
        name = strip_control(os.path.basename(candidate))
        console.print(Text(
            f"Cannot read curriculum history {name!r} as UTF-8. Save it as UTF-8 and retry.",
            style="red",
        ))
        raise typer.Exit(1) from exc
    if not rows:
        console.print("[yellow](no curriculum history rows)[/]")
        return
    try:
        normalised = parse_history_jsonl(rows)
        nb = len(normalised[0]["weights"])
        curve = render_curve(normalised, num_buckets=nb, width=width)
    except (ValueError, TypeError) as exc:
        console.print(f"[red]history malformed: {markup_escape(str(exc))}[/]")
        raise typer.Exit(2) from exc
    console.print(curve)
