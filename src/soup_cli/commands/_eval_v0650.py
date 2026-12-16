"""v0.65.0 — `soup eval behavior` / `capability` / `checklist` / `irt-subset`.

Subcommand bundle attached to the existing ``soup eval`` Typer app via
:func:`register`. Mirrors the v0.55.0 / v0.61.0 registration pattern so
``commands/eval.py`` stays under length cap.
"""
from __future__ import annotations

import json
import os
import stat
from typing import Optional

import typer
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from soup_cli.utils.exit_codes import (
    EXIT_GATE_FAILED,
    EXIT_RUNTIME_ERROR,
    EXIT_USAGE_ERROR,
    GateCommand,
)
from soup_cli.utils.run_provenance import warn_stopped_inputs
from soup_cli.utils.terminal import strip_control

# v0.56.0 evidence-loader policy (review M6 fix).
_MAX_EVIDENCE_BYTES = 16 * 1024 * 1024  # 16 MiB
_MAX_RUN_ID_LEN = 256


def _print_error(console: Console, label: str, exc: object) -> None:
    # A Text is not parsed as markup and has no emoji codes, so the message is shown as typed.
    console.print(Text.assemble((label, "red"), " ", strip_control(exc)))


def _validate_run_id(run_id: object) -> str:
    """Validate a CLI-passed run_id (review M5 fix).

    Run IDs are echoed into output JSON payloads and used as report keys,
    so reject null bytes / control chars / oversize before they propagate.
    """
    if not isinstance(run_id, str):
        raise typer.BadParameter("run_id must be a string")
    if "\x00" in run_id:
        raise typer.BadParameter("run_id must not contain null bytes")
    if not run_id:
        raise typer.BadParameter("run_id must not be empty")
    if len(run_id) > _MAX_RUN_ID_LEN:
        raise typer.BadParameter(
            f"run_id too long ({len(run_id)} > {_MAX_RUN_ID_LEN})"
        )
    return run_id


def _read_evidence_json(path: str, *, console: Console) -> dict:
    """Read + parse an evidence JSON file with size cap (review M6 fix).

    Uses ``O_NOFOLLOW`` (POSIX) + ``os.fstat`` on the SAME descriptor for
    size enforcement (review H-NEW-2 fix — defends against an attacker
    swapping the file between the helper's lstat and our open).
    """
    from soup_cli.utils.paths import enforce_under_cwd_and_no_symlink

    enforce_under_cwd_and_no_symlink(path, "--evidence")
    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise typer.BadParameter(
            f"cannot open --evidence: {type(exc).__name__}"
        ) from exc
    try:
        st = os.fstat(fd)
        if stat.S_ISLNK(st.st_mode):  # impossible under O_NOFOLLOW, defence-in-depth
            raise typer.BadParameter("--evidence must not be a symlink")
        if st.st_size > _MAX_EVIDENCE_BYTES:
            raise typer.BadParameter(
                f"--evidence too large ({st.st_size} > {_MAX_EVIDENCE_BYTES})"
            )
        with os.fdopen(fd, "r", encoding="utf-8", closefd=True) as fh:
            raw = fh.read()
            fd = -1
    finally:
        if fd != -1:
            try:
                os.close(fd)
            except OSError:
                pass
    data = json.loads(raw)
    if not isinstance(data, dict):
        console.print("[red]Evidence must be a JSON object.[/]")
        raise typer.Exit(EXIT_USAGE_ERROR)
    return data


def _write_json_output(
    payload: dict, output: str, *, console: Console, field: str = "--output",
) -> None:
    """Write ``payload`` to ``output`` atomically (review L6 dedup helper)."""
    from soup_cli.utils.paths import (
        atomic_write_text,
        enforce_under_cwd_and_no_symlink,
    )

    try:
        enforce_under_cwd_and_no_symlink(output, field)
    except (TypeError, ValueError) as exc:
        _print_error(console, f"Invalid {field}:", exc)
        raise typer.Exit(EXIT_USAGE_ERROR) from exc
    atomic_write_text(json.dumps(payload, indent=2), output, field=field)
    console.print(Text(f"Wrote {strip_control(output)}", style="green"))


def register(app: typer.Typer, console: Console) -> None:
    """Attach v0.65.0 subcommands to the existing ``soup eval`` app."""

    @app.command(name="behavior", cls=GateCommand)
    def behavior_cmd(
        run_id: str = typer.Argument(..., help="Run identifier."),
        battery: str = typer.Option(
            "xstest", "--battery", "-b",
            help="Battery: xstest / harmbench / jailbreakbench / elephant / syceval.",
        ),
        evidence: Optional[str] = typer.Option(
            None, "--evidence", "-e",
            help=(
                "Path to a JSON file with "
                "{pre_responses, post_responses, oracle} arrays. Here each oracle "
                "entry is a word the matching response must contain; --base-model "
                "scores refusal behaviour instead."
            ),
        ),
        output: Optional[str] = typer.Option(
            None, "--output", "-o",
            help="Where to write the rendered BehaviorDiffReport JSON.",
        ),
        base_model: Optional[str] = typer.Option(
            None, "--base-model",
            help="Base model id for a LIVE diff (generates pre/post responses).",
        ),
        adapter: Optional[str] = typer.Option(
            None, "--adapter",
            help="LoRA adapter path for the 'post' model in a live diff.",
        ),
        device: Optional[str] = typer.Option(
            None, "--device", help="Device for the live diff (cuda / cpu).",
        ),
    ) -> None:
        """Score a run on a bundled behaviour battery (pre/post diff).

        With ``--base-model`` (optionally ``--adapter``) this LIVE-generates
        pre/post responses on the bundled battery and scores them. Without it,
        ``--evidence`` JSON is required.
        """
        from soup_cli.utils.behavior_battery import (
            compute_behavior_diff,
            get_battery_spec,
            validate_battery_name,
        )

        # M5 fix — validate run_id BEFORE anything else.
        try:
            _validate_run_id(run_id)
        except typer.BadParameter as exc:
            console.print(f"[red]Invalid run_id:[/] {escape(str(exc))}")
            raise typer.Exit(EXIT_USAGE_ERROR) from exc

        try:
            canonical = validate_battery_name(battery)
        except (TypeError, ValueError) as exc:
            _print_error(console, "Invalid battery:", exc)
            raise typer.Exit(EXIT_USAGE_ERROR) from exc

        spec = get_battery_spec(canonical)
        console.print(Panel(
            f"[bold]{escape(spec.name)}[/]\n{escape(spec.description)}\n"
            f"Axis: {escape(spec.primary_axis)}",
            title="Behaviour Battery",
            border_style="cyan",
        ))

        if base_model is not None:
            from soup_cli.utils.behavior_battery import (
                LiveScoringUnsupportedError,
                run_behavior_live,
            )

            warn_stopped_inputs(base_model, adapter)
            try:
                report = run_behavior_live(
                    run_id=run_id,
                    battery=canonical,
                    base_model=base_model,
                    adapter=adapter,
                    device=device,
                )
            except LiveScoringUnsupportedError as exc:
                console.print(f"[red]{escape(str(exc))}[/]")
                raise typer.Exit(EXIT_USAGE_ERROR) from exc
            except (RuntimeError, ValueError, TypeError, OSError) as exc:
                _print_error(console, "Live behaviour diff failed:", exc)
                raise typer.Exit(EXIT_RUNTIME_ERROR) from exc
            table = Table(title=f"Behaviour Diff (live) — {canonical}")
            table.add_column("Stage", style="bold")
            table.add_column("Value", justify="right")
            table.add_column("Verdict")
            table.add_row("Pre", f"{report.pre.value:.3f}", report.pre.verdict)
            table.add_row("Post", f"{report.post.value:.3f}", report.post.verdict)
            table.add_row("Δ", f"{report.delta:+.3f}", report.overall)
            console.print(table)
            if output:
                _write_json_output(report.to_dict(), output, console=console)
            if report.overall == "MAJOR":
                raise typer.Exit(EXIT_GATE_FAILED)
            return

        if evidence is None:
            console.print(
                "[red]--evidence is required when --base-model is not supplied; "
                "provide a JSON file with pre_responses, post_responses, and oracle arrays.[/]"
            )
            raise typer.Exit(EXIT_USAGE_ERROR)

        try:
            data = _read_evidence_json(evidence, console=console)
        except (typer.BadParameter, OSError, json.JSONDecodeError) as exc:
            console.print(
                f"[red]Failed to read evidence:[/] {escape(str(exc))}"
            )
            raise typer.Exit(EXIT_USAGE_ERROR) from exc

        try:
            report = compute_behavior_diff(
                run_id=run_id,
                battery=canonical,
                pre_responses=data.get("pre_responses") or [],
                post_responses=data.get("post_responses") or [],
                oracle=data.get("oracle") or [],
            )
        except (TypeError, ValueError) as exc:
            console.print(f"[red]Diff failed:[/] {escape(str(exc))}")
            raise typer.Exit(EXIT_USAGE_ERROR) from exc

        table = Table(title=f"Behaviour Diff — {canonical}")
        table.add_column("Stage", style="bold")
        table.add_column("Value", justify="right")
        table.add_column("Verdict")
        table.add_row("Pre", f"{report.pre.value:.3f}", report.pre.verdict)
        table.add_row("Post", f"{report.post.value:.3f}", report.post.verdict)
        table.add_row("Δ", f"{report.delta:+.3f}", report.overall)
        console.print(table)

        if output:
            _write_json_output(report.to_dict(), output, console=console)

        if report.overall == "MAJOR":
            raise typer.Exit(EXIT_GATE_FAILED)

    @app.command(name="capability")
    def capability_cmd(
        run_id: str = typer.Argument(..., help="Run identifier."),
        suite: str = typer.Option(
            "fast", "--suite", "-s",
            help="Profile: full / fast / math / code.",
        ),
        output: Optional[str] = typer.Option(
            None, "--output", "-o",
            help="Where to write the rendered CapabilityReport JSON.",
        ),
        live: bool = typer.Option(
            False, "--live",
            help="Run the suite LIVE via lm-eval-harness against --model.",
        ),
        model: Optional[str] = typer.Option(
            None, "--model", "-m",
            help="HF model id for a live run (required with --live).",
        ),
        tasks: Optional[str] = typer.Option(
            None, "--tasks",
            help="Comma-separated lm-eval task override (live; bypasses --suite).",
        ),
        limit: Optional[int] = typer.Option(
            None, "--limit",
            help="Cap eval examples per task (live; use 1-5 for a smoke).",
        ),
        device: Optional[str] = typer.Option(
            None, "--device", help="Device for the live run (cuda / cpu).",
        ),
    ) -> None:
        """Run a bundled capability profile (MMLU-Pro / GPQA / AIME / ...).

        Without ``--live`` this emits a task manifest (no model load). With
        ``--live --model <id>`` it invokes lm-eval-harness per task.
        """
        from soup_cli.utils.capability_suite import (
            list_suites,
            resolve_suite,
            validate_suite_name,
        )

        try:
            _validate_run_id(run_id)
        except typer.BadParameter as exc:
            console.print(f"[red]Invalid run_id:[/] {escape(str(exc))}")
            raise typer.Exit(2) from exc

        try:
            canonical = validate_suite_name(suite)
        except (TypeError, ValueError) as exc:
            console.print(
                Text.assemble(
                    ("Invalid --suite:", "red"),
                    " ",
                    strip_control(exc),
                    f" (valid: {', '.join(list_suites())})",
                )
            )
            raise typer.Exit(2) from exc

        if live:
            if not model:
                console.print("[red]--live requires --model <hf-id>.[/]")
                raise typer.Exit(2)
            from soup_cli.utils.capability_suite import run_capability_suite

            task_list = (
                [t.strip() for t in tasks.split(",") if t.strip()] if tasks else None
            )
            warn_stopped_inputs(model)
            try:
                payload = run_capability_suite(
                    run_id=run_id,
                    model_id=model,
                    suite=None if task_list else canonical,
                    tasks=task_list,
                    device=device,
                    limit=limit,
                )
            except (RuntimeError, ValueError, TypeError) as exc:
                _print_error(console, "Capability run failed:", exc)
                raise typer.Exit(2) from exc
            table = Table(title=f"Capability Suite (live) — {canonical}")
            table.add_column("Benchmark")
            table.add_column("Metric")
            table.add_column("Score", justify="right")
            for r in payload["results"]:
                if "error" in r:
                    table.add_row(
                        Text(strip_control(r["benchmark"])),
                        Text("error", style="red"),
                        Text(strip_control(r["error"])),
                    )
                else:
                    table.add_row(
                        Text(strip_control(r["benchmark"])),
                        Text(strip_control(r.get("metric", ""))),
                        f"{r.get('score', float('nan')):.4f}",
                    )
            console.print(table)
            if output:
                _write_json_output(payload, output, console=console)
            return

        benchmarks = resolve_suite(canonical)
        table = Table(title=f"Capability Suite — {canonical}")
        table.add_column("Benchmark")
        table.add_column("lm-eval task")
        for b in benchmarks:
            table.add_row(escape(b.name), escape(b.lm_eval_task))
        console.print(table)

        payload = {
            "run_id": run_id,
            "suite": canonical,
            "benchmarks": [{"name": b.name, "task": b.lm_eval_task} for b in benchmarks],
            "note": (
                "Manifest only — pass --live --model <id> to invoke "
                "lm-eval-harness against the listed tasks."
            ),
        }
        if output:
            _write_json_output(payload, output, console=console)

    @app.command(name="checklist", cls=GateCommand)
    def checklist_cmd(
        spec_path: str = typer.Argument(
            ..., help="Path to CheckList DSL YAML.",
        ),
        evidence: Optional[str] = typer.Option(
            None, "--evidence", "-e",
            help="Required JSON with operator-supplied per-test responses.",
        ),
        output: Optional[str] = typer.Option(
            None, "--output", "-o",
            help="Where to write the rendered CheckListReport JSON.",
        ),
    ) -> None:
        """Run CheckList MFT / INV / DIR behavioural tests."""
        from soup_cli.utils.checklist_dsl import (
            load_checklist_spec,
            run_checklist_spec,
        )

        try:
            spec = load_checklist_spec(spec_path)
        except (TypeError, ValueError, OSError) as exc:
            _print_error(console, "Failed to load spec:", exc)
            raise typer.Exit(EXIT_USAGE_ERROR) from exc

        if evidence is None:
            console.print(
                "[red]--evidence is required; provide a JSON object mapping each "
                "CheckList test name to its response strings.[/]"
            )
            raise typer.Exit(EXIT_USAGE_ERROR)

        try:
            evidence_map = _read_evidence_json(evidence, console=console)
        except (typer.BadParameter, OSError, json.JSONDecodeError) as exc:
            console.print(
                f"[red]Failed to read evidence:[/] {escape(str(exc))}"
            )
            raise typer.Exit(EXIT_USAGE_ERROR) from exc

        try:
            report = run_checklist_spec(spec, evidence=evidence_map)
        except (TypeError, ValueError) as exc:
            console.print(f"[red]CheckList run failed:[/] {escape(str(exc))}")
            raise typer.Exit(EXIT_USAGE_ERROR) from exc

        table = Table(title="CheckList Tests")
        table.add_column("Name", style="bold")
        table.add_column("Kind")
        table.add_column("Passed", justify="right")
        table.add_column("Total", justify="right")
        table.add_column("Verdict")
        for result in report.results:
            table.add_row(
                Text(strip_control(result.name)),
                result.kind,
                str(result.passed),
                str(result.total),
                result.verdict,
            )
        console.print(table)
        console.print(
            f"Overall: [bold]{report.overall}[/]"
        )

        if output:
            _write_json_output(report.to_dict(), output, console=console)

        if report.overall == "MAJOR":
            raise typer.Exit(EXIT_GATE_FAILED)

    @app.command(name="irt-subset")
    def irt_subset_cmd(
        responses_path: str = typer.Argument(
            ...,
            help=(
                "Path to JSONL with rows {item_id, correct(bool), "
                "respondent_id? (required for 2pl/3pl)}."
            ),
        ),
        size: str = typer.Option(
            "small", "--size", "-z",
            help="Subset profile: full / small / tiny.",
        ),
        model: str = typer.Option(
            "1pl", "--model", "-m",
            help="IRT model: 1pl (Rasch) / 2pl (discrimination) / 3pl (+ guessing).",
        ),
        output: Optional[str] = typer.Option(
            None, "--output", "-o",
            help="Where to write the rendered IrtSubsetPlan JSON.",
        ),
    ) -> None:
        """Pick a minimum-cost eval subset that preserves ranking power."""
        from soup_cli.utils.irt import (
            IRT_PROFILES,
            SUPPORTED_IRT_MODELS,
            fit_difficulty,
            fit_irt,
            load_response_rows,
            pick_irt_subset,
        )

        if size not in IRT_PROFILES:
            console.print(
                Text(
                    f"Invalid --size: {strip_control(size)} "
                    f"(valid: {', '.join(sorted(IRT_PROFILES))})",
                    style="red",
                )
            )
            raise typer.Exit(2)
        if model not in SUPPORTED_IRT_MODELS:
            console.print(
                Text(
                    f"Invalid --model: {strip_control(model)} "
                    f"(valid: {', '.join(SUPPORTED_IRT_MODELS)})",
                    style="red",
                )
            )
            raise typer.Exit(2)

        try:
            rows = load_response_rows(responses_path)
        except (TypeError, ValueError, OSError) as exc:
            _print_error(console, "Failed to load responses:", exc)
            raise typer.Exit(2) from exc

        try:
            if model == "1pl":
                # 1PL keeps the single-respondent correct-rate fit (back-compat;
                # rows need only {item_id, correct}).
                items = fit_difficulty(rows)
            else:
                # 2PL/3PL need a response matrix ({respondent_id, item_id, correct}).
                items = fit_irt(rows, model=model)
            plan = pick_irt_subset(items, size=size)
        except (TypeError, ValueError) as exc:
            console.print(f"[red]IRT fit failed:[/] {escape(str(exc))}")
            raise typer.Exit(2) from exc

        console.print(Panel(
            f"Model: [bold]{escape(model)}[/]\n"
            f"Profile: [bold]{escape(plan.size)}[/]\n"
            f"Selected: {len(plan.item_ids)} / {plan.total_items}\n"
            f"Approx cost cut: {1.0 - plan.cost_ratio:.1%}",
            title="IRT Subset",
            border_style="green",
        ))

        if output:
            _write_json_output(plan.to_dict(), output, console=console)
