"""soup data forge — Synthetic Data Forge CLI (v0.47.0 Part A / v0.53.7 #111)."""

from __future__ import annotations

from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from soup_cli.commands._common import refuse_nan
from soup_cli.utils.terminal import strip_control

console = Console()


def _default_judge(prompt: str) -> dict:
    """Deterministic offline judge used when no provider is configured.

    Live judge integration (Ollama / Anthropic / vLLM via v0.20.0
    providers) is wired through ``--judge-provider`` in v0.53.7 #111.
    """
    head = prompt.splitlines()[0] if prompt else ""
    return {"text": f"Synthesised answer (offline): {head[:80]}"}


def forge(
    docs: str = typer.Option(
        ..., "--docs", "-d",
        help="Directory of documents (txt/md/json/jsonl, under cwd).",
    ),
    task: str = typer.Option(
        "sft", "--task", "-t",
        help="Forge task: sft | preference | tool.",
    ),
    target_rows: int = typer.Option(
        100, "--target-rows", "-r",
        min=1, max=1_000_000,
        help="Maximum number of synthesised rows.",
    ),
    teacher: str = typer.Option(
        "local-judge", "--teacher",
        help="Label recorded in provenance for the judge backend.",
    ),
    output: str = typer.Option(
        "forge_dataset.jsonl", "--output", "-o",
        help="JSONL output path (under cwd).",
    ),
    provenance: str = typer.Option(
        "forge_provenance.json", "--provenance",
        help="Provenance manifest output path (under cwd).",
    ),
    uncertainty_threshold: float = typer.Option(
        0.0, "--uncertainty-threshold",
        min=0.0, max=1.0, callback=refuse_nan,
        help="Minimum Jaccard-distance score required to keep a synthesised row.",
    ),
    max_chunk_chars: int = typer.Option(
        1000, "--max-chunk-chars",
        min=1, max=64_000,
        help="Maximum chars per document chunk before judge call.",
    ),
    judge_provider: Optional[str] = typer.Option(
        None, "--judge-provider",
        help=(
            "v0.53.7 #111: live judge backend. One of "
            "ollama / anthropic / vllm. Omit for the deterministic "
            "offline stub."
        ),
    ),
    judge_model: str = typer.Option(
        "llama3.1", "--judge-model",
        help="Model name for the live judge provider (default llama3.1).",
    ),
    judge_base_url: Optional[str] = typer.Option(
        None, "--judge-base-url",
        help=(
            "Override base URL for Ollama (localhost-only) / vLLM "
            "(scheme allowlist + loopback). Ignored for Anthropic."
        ),
    ),
    hub: str = typer.Option(
        "hf", "--hub",
        help=(
            "Teacher hub: hf (default) / modelscope / modelers. When non-HF "
            "and --teacher is a repo id (owner/name), the teacher is "
            "pre-fetched from that hub (v0.71.5 #157)."
        ),
    ),
):
    """Run the multi-stage synthetic data pipeline with provenance.

    v0.53.7 #111: ``--judge-provider {ollama, anthropic, vllm}`` swaps the
    offline echo stub for a real judge backend. Ollama is localhost-only,
    Anthropic reads ``ANTHROPIC_API_KEY`` from env, vLLM is
    scheme-allowlist + loopback validated.
    """
    from soup_cli.commands._common import refuse_output_over_input
    from soup_cli.utils.data_forge import (
        _MAX_DOC_CHARS,
        JUDGE_PROVIDERS,
        ForgeJudgeStats,
        build_forge_plan,
        discover_documents,
        make_judge_provider_fn,
        synthesise_forge_rows,
        write_forge_dataset,
        write_provenance,
    )
    from soup_cli.utils.hubs import validate_hub_name

    # Discover names without reading document contents or contacting a teacher.
    try:
        doc_paths = discover_documents(docs)
    except (TypeError, ValueError, FileNotFoundError) as exc:
        console.print(Text.assemble(("Plan failed:", "red"), f" {strip_control(str(exc))}"))
        raise typer.Exit(1) from exc

    refuse_output_over_input(
        [("--docs", docs)] + [("--docs", path) for path in doc_paths],
        [("--output", output), ("--provenance", provenance)],
        console=console,
    )
    refuse_output_over_input(
        [("--output", output)],
        [("--provenance", provenance)],
        console=console,
    )

    try:
        hub_canonical = validate_hub_name(hub)
    except (TypeError, ValueError) as exc:
        console.print(Text(strip_control(str(exc)), style="red"))
        raise typer.Exit(2) from exc

    effective_teacher = teacher
    # v0.71.5 #157 — non-HF hub + repo-id teacher → pre-fetch the teacher from
    # that hub and record the resolved local path in provenance. HF (default)
    # is a no-op: the teacher stays a provenance label.
    if hub_canonical != "hf":
        if "/" in teacher:
            from soup_cli.utils.hubs import prefetch_model_from_hub

            try:
                effective_teacher = prefetch_model_from_hub(
                    teacher, hub_canonical, console=console
                )
            except ImportError as exc:
                console.print(Text(strip_control(str(exc)), style="red"))
                raise typer.Exit(1) from exc
            except (TypeError, ValueError) as exc:
                console.print(
                    Text.assemble(
                        ("Teacher pre-fetch failed:", "red"), f" {strip_control(str(exc))}"
                    )
                )
                raise typer.Exit(1) from exc
        else:
            # Non-HF hub requested but the teacher is not a routable repo id
            # (owner/name) — warn loudly instead of silently ignoring --hub
            # (code-review MEDIUM fix v0.71.5 #157).
            console.print(
                Text.assemble((f"--hub {hub_canonical} ignored:", "yellow"),
                              f" --teacher {strip_control(repr(teacher))} is not a repo id "
                              "(owner/name), so there is nothing to pre-fetch.")
            )

    judge_fn = _default_judge
    if judge_provider is not None:
        canonical = judge_provider.strip().lower()
        if canonical not in JUDGE_PROVIDERS:
            console.print(
                Text.assemble(("Unknown --judge-provider:", "red"),
                              f" {strip_control(judge_provider)}. "
                              f"Choose from {sorted(JUDGE_PROVIDERS)}.")
            )
            raise typer.Exit(2)
        try:
            # #1221: fail each broken call loudly so it is counted and
            # reported, instead of turning into an empty-answer row.
            judge_fn = make_judge_provider_fn(
                canonical,
                model=judge_model,
                base_url=judge_base_url,
                raise_on_error=True,
            )
        except (TypeError, ValueError, ImportError) as exc:
            console.print(
                Text.assemble(
                        ("Failed to build judge backend:", "red"), f" {strip_control(str(exc))}"
                    )
            )
            raise typer.Exit(1) from exc
        # Record the live backend in provenance.
        if teacher == "local-judge":
            effective_teacher = f"{canonical}:{judge_model}"

    try:
        plan = build_forge_plan(
            docs_dir=docs,
            task=task,
            target_rows=target_rows,
            teacher=effective_teacher,
            uncertainty_threshold=uncertainty_threshold,
        )
    except (TypeError, ValueError, FileNotFoundError) as exc:
        console.print(Text.assemble(("Plan failed:", "red"), f" {strip_control(str(exc))}"))
        raise typer.Exit(1) from exc

    judge_stats = ForgeJudgeStats()
    oversized_docs: list[str] = []
    rows = synthesise_forge_rows(
        doc_paths,
        task=plan.task,
        target_rows=plan.target_rows,
        judge=judge_fn,
        teacher=plan.teacher,
        uncertainty_threshold=plan.uncertainty_threshold,
        max_chunk_chars=max_chunk_chars,
        stats=judge_stats,
        oversized_docs=oversized_docs,
    )

    for skipped_path in oversized_docs:
        console.print(
            Text.assemble(
                ("Skipped ", "yellow"),
                (strip_control(skipped_path), "yellow"),
                f": document exceeds the {_MAX_DOC_CHARS:,} character limit.",
                "yellow",
            )
        )

    failure_summary = ""
    if judge_stats.failures:
        if judge_provider is not None:
            from soup_cli.utils.recipe_run import _provider_endpoint_label

            provider_name = judge_provider.strip().lower()
            endpoint = _provider_endpoint_label(provider_name, judge_base_url)
            backend = f"--judge-provider {provider_name} ({endpoint})"
        else:
            backend = "the offline judge"
        failure_summary = (
            f"{judge_stats.failures} of {judge_stats.calls} judge calls failed "
            f"for {backend}; first error: {judge_stats.first_error}"
        )

    if not rows and judge_stats.failures:
        # #1221: a judge that produced nothing usable must fail loudly
        # rather than write a dataset (of empty answers or otherwise).
        console.print(
            Text.assemble(("No usable rows produced:", "red"), f" {strip_control(failure_summary)}")
        )
        raise typer.Exit(1)

    if not rows:
        skipped_note = (
            f" {len(oversized_docs)} document(s) were skipped for exceeding the "
            f"{_MAX_DOC_CHARS:,} character limit."
            if oversized_docs
            else ""
        )
        console.print(
            f"[yellow]No rows produced.{skipped_note}[/] Try a lower "
            "--uncertainty-threshold or check your --docs directory."
        )
        raise typer.Exit(1)

    try:
        dataset_path = write_forge_dataset(rows, output)
        manifest_path = write_provenance(rows, provenance)
    except (TypeError, ValueError) as exc:
        console.print(Text.assemble(("Write failed:", "red"), f" {strip_control(str(exc))}"))
        raise typer.Exit(1) from exc

    judge_line = Text()
    if judge_stats.failures:
        judge_line = (
            Text.assemble("Judge calls: ",
                          (f"{judge_stats.failures} of {judge_stats.calls} failed", "bold yellow"),
                          "\n")
        )
        title = "[bold yellow]Data Forge — synth complete with judge failures[/]"
    else:
        title = "[bold green]Data Forge — synth complete[/]"
    console.print(
        Panel(
            Text.assemble(
                "Task:        ", (plan.task, "bold"),
                "\nDocs scanned:", (f" {plan.num_docs}", "bold"),
                "\nRows kept:   ", (str(len(rows)), "bold"), f" / target {plan.target_rows}\n",
                judge_line,
                "Teacher:     ", (strip_control(plan.teacher), "bold"),
                "\nThreshold:   ", (f"{plan.uncertainty_threshold:.2f}", "bold"),
                "\nDataset:     ", (strip_control(dataset_path), "bold"),
                "\nProvenance:  ", (strip_control(manifest_path), "bold"),
            ),
            title=title,
        )
    )
    if failure_summary:
        console.print(Text.assemble(("Warning:", "yellow"), f" {strip_control(failure_summary)}"))
    if judge_provider is None:
        console.print(
            "[dim]The built-in judge is the deterministic offline stub. "
            "Pass --judge-provider {ollama, anthropic, vllm} to wire a "
            "live backend (v0.53.7 #111).[/]"
        )
    else:
        console.print(
            Text.assemble("Live judge backend: ",
                          (strip_control(judge_provider), "bold"),
                          f" (model: {strip_control(judge_model)}).", style="dim")
        )
