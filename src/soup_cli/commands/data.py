"""soup data — dataset inspection and tools."""

from __future__ import annotations

import json
import ntpath
import os
import random
import sys
from contextlib import contextmanager
from csv import Error as CsvError
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic, sleep
from typing import Annotated, Any, Iterator, NoReturn, Optional

import typer
from rich.console import Console
from rich.table import Table
from rich.text import Text

from soup_cli import __version__
from soup_cli.commands._common import refuse_nan, refuse_output_over_input
from soup_cli.data.loader import (
    SkippedRows,
    SkipTally,
    _resolve_media_entries,
    load_raw_data,
    non_object_row_issue,
)
from soup_cli.data.validator import validate_and_stats
from soup_cli.utils.command_result import (
    CommandResult,
    DataValidateResult,
    ResultReason,
    encode_command_result,
)
from soup_cli.utils.embed import DEFAULT_EMBED_MODEL, embed_texts
from soup_cli.utils.exit_codes import (
    EXIT_GATE_FAILED,
    EXIT_OK,
    EXIT_RUNTIME_ERROR,
    EXIT_USAGE_ERROR,
    GateCommand,
)
from soup_cli.utils.paths import ensure_distinct_paths, is_under_cwd
from soup_cli.utils.redaction import url_without_userinfo
from soup_cli.utils.semdedup import DedupReport, greedy_semdedup
from soup_cli.utils.terminal import for_terminal, terminal_text

console = Console()

app = typer.Typer(no_args_is_help=True)


@app.command()
def inspect(
    path: str = typer.Argument(..., help="Path to dataset file (jsonl, csv, parquet)"),
    rows: int = typer.Option(5, "--rows", "-r", help="Number of sample rows to show"),
    image_dir: Optional[str] = typer.Option(
        None, "--image-dir", help="Directory containing referenced images"
    ),
):
    """Inspect a dataset: show stats and sample rows."""
    file_path = Path(path)
    if not file_path.exists():
        console.print(terminal_text(f"File not found: {file_path}", "red"))
        raise typer.Exit(1)

    console.print(terminal_text(f"Inspecting {file_path}...", "dim"))
    console.print()
    data = load_raw_data(file_path)
    result = validate_and_stats(data)

    # Print stats
    stats_table = Table(title="Dataset Stats")
    stats_table.add_column("Metric", style="bold")
    stats_table.add_column("Value")
    stats_table.add_row("Total samples", str(result["total"]))
    stats_table.add_row("Columns", terminal_text(", ".join(map(str, result["columns"]))))
    stats_table.add_row("Avg length (chars)", str(result["avg_length"]))
    stats_table.add_row("Min length", str(result["min_length"]))
    stats_table.add_row("Max length", str(result["max_length"]))
    stats_table.add_row("Empty fields", str(result["empty_fields"]))
    stats_table.add_row("Duplicates", str(result["duplicates"]))
    console.print(stats_table)

    # Vision stats (if dataset contains images)
    image_root = Path(image_dir) if image_dir else file_path.parent
    _show_vision_stats(data, image_root)

    # Print sample rows
    if rows > 0 and len(data) > 0:
        # Sanitize dataset-derived cells and column names before Rich renders them.

        console.print(f"\n[bold]Sample rows ({min(rows, len(data))}):[/]")
        sample_table = Table(show_lines=True)
        for col in result["columns"][:5]:  # max 5 columns
            sample_table.add_column(terminal_text(col), max_width=60)
        for row in data[: min(rows, len(data))]:
            values = [
                terminal_text(str(row.get(col, ""))[:60])
                for col in result["columns"][:5]
            ]
            sample_table.add_row(*values)
        console.print(sample_table)


@app.command(cls=GateCommand)
def validate(
    path: str = typer.Argument(..., help="Path to dataset file"),
    fmt: str = typer.Option(
        "auto", "--format", "-f",
        help="Expected format: auto, alpaca, sharegpt, chatml, dpo, kto, plaintext",
    ),
    min_valid_fraction: float = typer.Option(
        0.0,
        "--min-valid-fraction",
        min=0.0,
        max=1.0,
        callback=refuse_nan,
        help="Exit 2 when the fraction of valid rows is below this value",
    ),
    result_json: Annotated[
        bool, typer.Option("--result-json", help="Emit a machine-readable result (preview)")
    ] = False,
    as_json: Annotated[
        bool,
        typer.Option(
            "--json",
            help="Print one JSON validation report to stdout; messages go to stderr",
        ),
    ] = False,
):
    """Validate a dataset, returning exit 3 for input errors and 2 for unusable data."""
    if as_json:
        _validate_json_report(path, fmt, min_valid_fraction, result_json=result_json)
        return
    if not result_json:
        outcome = _validate_data(path, fmt, min_valid_fraction, output=console, preview=False)
        if outcome.exit_code != EXIT_OK:
            raise typer.Exit(outcome.exit_code)
        return

    output = Console(stderr=True)
    started_at = datetime.now(UTC)
    started = monotonic()

    def encode(outcome: _DataValidationOutcome) -> bytes:
        status = {
            EXIT_OK: "ok",
            EXIT_RUNTIME_ERROR: "failed",
            EXIT_GATE_FAILED: "blocked",
            EXIT_USAGE_ERROR: "refused",
            130: "cancelled",
        }[outcome.exit_code]
        decision = None
        if outcome.data is not None:
            decision = "valid" if outcome.exit_code == EXIT_OK else "invalid"
        return encode_command_result(CommandResult(
            schema="soup.command_result",
            schema_version=1,
            soup_version=__version__,
            command="data.validate",
            phase="validate",
            status=status,
            exit_code=outcome.exit_code,
            started_at=started_at,
            duration_s=monotonic() - started,
            decision=decision,
            reasons=[outcome.reason] if outcome.reason is not None else [],
            warnings=outcome.warnings,
            data=outcome.data,
        ))

    try:
        outcome = _validate_data(path, fmt, min_valid_fraction, output=output, preview=True)
        encoded = encode(outcome)
    except KeyboardInterrupt:
        output.print("[yellow]Interrupted.[/]")
        outcome = _DataValidationOutcome(130, ResultReason(
            code="soup.cli.interrupted",
            message="Dataset validation was interrupted.",
            fix="Run validation again when intended.",
        ))
        encoded = encode(outcome)
    except Exception as exc:
        error_type = for_terminal(type(exc).__name__, single_line=True)
        output.print(f"[red]Dataset validation failed unexpectedly ({error_type}).[/]")
        outcome = _DataValidationOutcome(EXIT_RUNTIME_ERROR, ResultReason(
            code="soup.cli.execution_failed",
            message="The command could not complete.",
            fix="Check the local diagnostic and correct the environment or input.",
        ))
        encoded = encode(outcome)

    # A write failure is a transport failure. Never attempt a second document.
    sys.stdout.buffer.write(encoded)
    if outcome.exit_code != EXIT_OK:
        raise typer.Exit(outcome.exit_code)


def _validate_json_report(
    path: str, fmt: str, min_valid_fraction: float, *, result_json: bool,
) -> None:
    """``--json`` (#3194): one validation report on stdout, the same exit codes.

    The human messages move to stderr so stdout holds the JSON object alone. The
    report carries the totals the gate decided on, skipped rows included. Input
    errors (exit 3) print no report, as ``soup data leakage --json`` does.
    """
    output = Console(stderr=True)
    if result_json:
        output.print("[red]--json and --result-json cannot be used together.[/]")
        raise typer.Exit(EXIT_USAGE_ERROR)
    outcome = _validate_data(path, fmt, min_valid_fraction, output=output, preview=False)
    if outcome.report is not None:
        typer.echo(json.dumps(outcome.report))
    if outcome.exit_code != EXIT_OK:
        raise typer.Exit(outcome.exit_code)


@dataclass
class _DataValidationOutcome:
    exit_code: int
    reason: ResultReason | None = None
    warnings: list[ResultReason] = field(default_factory=list)
    data: DataValidateResult | None = None
    report: dict[str, Any] | None = None


def _validate_data(
    path: str, fmt: str, min_valid_fraction: float, *, output: Console, preview: bool,
) -> _DataValidationOutcome:
    file_path = Path(path)

    def load_failure(exc: Exception) -> _DataValidationOutcome:
        output.print("[red]Could not load dataset. Check the file type and installed readers.[/]")
        if isinstance(exc, ImportError) and file_path.suffix.lower() == ".parquet":
            output.print("Install pyarrow to read parquet files: pip install pyarrow")
        return _DataValidationOutcome(EXIT_RUNTIME_ERROR, ResultReason(
            code="soup.data.load_failed",
            message="Dataset rows could not be loaded.",
            fix="Check the local file, its type, and the installed readers.",
        ))

    try:
        source_exists = file_path.exists()
    except OSError as exc:
        if not preview:
            raise
        return load_failure(exc)
    if not source_exists:
        location = "" if preview else f": {for_terminal(file_path)}"
        output.print(f"[red]File not found{location}[/]")
        return _DataValidationOutcome(EXIT_USAGE_ERROR, ResultReason(
            code="soup.data.source_missing",
            message="Dataset file was not found.",
            fix="Supply an existing local dataset file.",
        ))

    if fmt != "auto":
        from soup_cli.data.formats import VALID_FORMATS

        if fmt not in VALID_FORMATS:
            label = "" if preview else f": {for_terminal(repr(fmt))}"
            output.print(
                f"[red]Unknown --format{label}[/]\n"
                f"Accepted: auto, {', '.join(VALID_FORMATS)}"
            )
            return _DataValidationOutcome(EXIT_USAGE_ERROR, ResultReason(
                code="soup.data.format_unsupported",
                message="The requested dataset format is unsupported.",
                fix="Select a supported format or auto.",
            ))

    load_issues = SkippedRows()
    row_numbers: list[int] = []
    try:
        data = load_raw_data(
            file_path, issues=load_issues,
            # The shared console unless the caller moved the messages (stderr).
            diagnostics=None if output is console else output,
            row_numbers=row_numbers,
        )
    except (OSError, ValueError, ImportError, CsvError) as exc:
        if not preview:
            raise
        return load_failure(exc)
    # #1887: every row the loader skipped (not an object, or not JSON) is an
    # invalid row for the N/M line, for --min-valid-fraction and for the exit
    # code. The statistics below still describe the retained objects.
    skipped = load_issues.total
    none_remain = f"no object rows remain: {skipped} row(s) skipped (listed above)"
    warnings: list[ResultReason] = []
    if preview and skipped:
        warnings.append(ResultReason(
            code="soup.data.rows_skipped",
            message="The loader skipped invalid rows.",
            fix="Check the local diagnostics and repair the rejected rows.",
            details={"skipped": skipped, "total": len(data) + skipped},
        ))

    # Auto-detect format if not specified
    if fmt == "auto":
        from soup_cli.data.formats import detect_format

        try:
            fmt = detect_format(data)
            output.print(f"[dim]Auto-detected format: {for_terminal(fmt)}[/]")
        except ValueError as exc:
            message = str(exc)
            if not data and skipped:
                message = f"{none_remain}; cannot detect a format. Pass --format to validate."
            output.print(f"[red]{for_terminal(message)}[/]")
            return _DataValidationOutcome(EXIT_USAGE_ERROR, ResultReason(
                code="soup.data.format_undetected",
                message="Dataset format could not be detected.",
                fix="Supply the correct explicit format and check the file.",
            ), warnings=warnings)

    result = validate_and_stats(data, expected_format=fmt, row_numbers=row_numbers or None)
    if preview and result["issues"] and (data or not skipped):
        warnings.append(ResultReason(
            code="soup.data.validation_warnings",
            message="The validator reported dataset issues.",
            fix="Check the local diagnostics and correct the dataset as needed.",
        ))
    if not data and skipped:
        result["issues"] = [none_remain if i == "Dataset is empty" else i
                            for i in result["issues"]]
    # The loader keeps up to _MAX_REASON_SAMPLES messages per kind, so list them all
    # and report the exact remainder.
    load_issue_samples = list(load_issues)
    if load_issues.total > len(load_issue_samples):
        load_issue_samples.append(f"... and {load_issues.total - len(load_issue_samples)} more")
    result["issues"] = load_issue_samples + result["issues"]

    if result["issues"]:
        output.print("[yellow]Issues found:[/]")
        for issue in result["issues"]:
            output.print(f"  [yellow]![/] {for_terminal(issue)}")
    else:
        output.print("[bold green]Dataset is valid![/]")

    valid = result["valid_rows"]
    total = result["total"] + skipped
    valid_fraction = valid / total if total else None
    output.print(f"\n[green]{valid}/{total} rows valid for {for_terminal(fmt)} format[/]")
    # The --json report (#3194): the validator's statistics with the totals and
    # the issue list used for the exit decision below.
    report = {**result, "format": fmt, "total": total, "skipped_rows": skipped}
    payload = None
    if preview:
        payload = DataValidateResult(
            format=fmt, total=total, valid=valid, invalid=total - valid,
            valid_fraction=valid_fraction,
        )

    if total > 0 and valid == 0:
        output.print("[red]Validation failed: no usable rows remain.[/]")
        return _DataValidationOutcome(EXIT_GATE_FAILED, ResultReason(
            code="soup.data.no_usable_rows",
            message="No usable dataset rows remain.",
            fix="Supply usable rows in the selected format.",
        ), warnings=warnings, data=payload, report=report)

    if valid_fraction is not None and valid_fraction < min_valid_fraction:
        output.print(
            f"[red]Validation failed: valid fraction {valid_fraction:.3f} is below "
            f"--min-valid-fraction {min_valid_fraction:.3f}.[/]"
        )
        return _DataValidationOutcome(EXIT_GATE_FAILED, ResultReason(
            code="soup.data.valid_fraction_below_minimum",
            message="The valid row fraction is below the requested minimum.",
            fix="Repair malformed rows and rerun validation.",
            details={"actual": valid_fraction, "minimum": min_valid_fraction},
        ), warnings=warnings, data=payload, report=report)
    return _DataValidationOutcome(EXIT_OK, warnings=warnings, data=payload, report=report)


@app.command()
def convert(
    path: str = typer.Argument(..., help="Input dataset file"),
    to: str = typer.Option(
        ..., "--to", "-t",
        help="Target format: alpaca, sharegpt, chatml",
    ),
    output: str = typer.Option(
        None, "--output", "-o",
        help="Output file path (default: <input>_<format>.jsonl)",
    ),
):
    """Convert a dataset between formats (alpaca, sharegpt, chatml)."""
    from soup_cli.data.formats import (
        CONVERTIBLE_FORMATS,
        detect_format,
        format_to_messages,
        messages_to_format,
    )

    file_path = Path(path)
    if not file_path.exists():
        console.print(f"[red]File not found: {for_terminal(file_path)}[/]")
        raise typer.Exit(1)
    refuse_output_over_input([("the input", path)], [("--output", output)], console=console)
    if output is not None and not is_under_cwd(output):
        console.print(
            f"[red]Output path is outside the working directory: {for_terminal(Path(output))}[/]"
        )
        raise typer.Exit(1)

    if to not in CONVERTIBLE_FORMATS:
        console.print(
            f"[red]Invalid target format: {for_terminal(to)}[/]\n"
            f"Supported: {', '.join(CONVERTIBLE_FORMATS)}"
        )
        raise typer.Exit(1)

    data = load_raw_data(file_path)
    if not data:
        console.print("[red]Dataset is empty.[/]")
        raise typer.Exit(1)

    try:
        src_fmt = detect_format(data)
    except ValueError as exc:
        console.print(terminal_text(exc, "red"))
        console.print(
            "soup data convert reads the source format from the rows and has no --from "
            "option: convert each source file on its own (before merging them), or fix "
            "the rows so one format is detected."
        )
        raise typer.Exit(1) from exc
    console.print(f"[dim]Detected source format: {for_terminal(src_fmt)}[/]")

    if src_fmt == to:
        console.print(
            f"[yellow]Source and target format are both '{for_terminal(to)}'. "
            "Nothing to convert.[/]"
        )
        raise typer.Exit()

    if src_fmt == "dpo":
        console.print("[red]Cannot convert DPO format (preference pairs are not conversations).[/]")
        raise typer.Exit(1)

    # Convert: source -> messages -> target
    converted = []
    failed = 0
    for row in data:
        messages = format_to_messages(row, src_fmt)
        if messages is None:
            failed += 1
            continue
        result = messages_to_format(messages, to)
        if result is None:
            failed += 1
            continue
        converted.append(result)

    if not converted:
        console.print("[red]All rows failed to convert.[/]")
        raise typer.Exit(1)

    # Determine output path
    if output is None:
        output = str(file_path.stem) + f"_{to}.jsonl"
    out_path = Path(output)
    if not is_under_cwd(out_path):
        console.print(
            f"[red]Output path is outside the working directory: {for_terminal(out_path)}[/]"
        )
        raise typer.Exit(1)

    _write_jsonl(out_path, converted)

    console.print(
        f"[green]Converted {len(converted)} rows:[/] "
        f"{for_terminal(src_fmt)} -> {for_terminal(to)}\n"
        f"Output: [bold]{for_terminal(out_path)}[/]"
    )
    if failed > 0:
        console.print(f"[yellow]{failed} rows failed to convert.[/]")


@app.command()
def merge(
    files: list[str] = typer.Argument(..., help="Paths to dataset files to merge"),
    output: str = typer.Option(
        "merged.jsonl", "--output", "-o",
        help="Output file path",
    ),
    shuffle: bool = typer.Option(False, "--shuffle", help="Shuffle after merging"),
):
    """Merge multiple datasets into a single file."""
    refuse_output_over_input(
        [("the input", file_str) for file_str in files],
        [("--output", output)],
        console=console,
    )
    if output is not None and not is_under_cwd(output):
        console.print(
            f"[red]Output path is outside the working directory: {for_terminal(Path(output))}[/]"
        )
        raise typer.Exit(1)
    all_data: list[dict] = []

    for file_str in files:
        file_path = Path(file_str)
        if not file_path.exists():
            console.print(f"[red]File not found: {for_terminal(file_path)}[/]")
            raise typer.Exit(1)
        data = load_raw_data(file_path)
        console.print(f"[dim]Loaded {len(data)} rows from {for_terminal(file_path)}[/]")
        all_data.extend(data)

    if not all_data:
        console.print("[red]No data loaded from any file.[/]")
        raise typer.Exit(1)

    if shuffle:
        random.shuffle(all_data)

    out_path = Path(output)
    if not is_under_cwd(out_path):
        console.print(
            f"[red]Output path is outside the working directory: {for_terminal(out_path)}[/]"
        )
        raise typer.Exit(1)

    _write_jsonl(out_path, all_data)

    console.print(
        f"[green]Merged {len(all_data)} rows from {len(files)} files.[/]\n"
        f"Output: [bold]{for_terminal(out_path)}[/]"
    )


def _row_embed_text(row: dict, field: Optional[str]) -> str:
    """What gets embedded for a row: one field, or all text values joined.

    Mirrors the MinHash branch's text selection so ``--field`` means the
    same thing for both backends. NOTE: ``soup data topics`` deliberately
    picks row text differently — it prefers ``_eval_text.row_text``'s
    assistant-turn extraction, because a topic map should cluster on what
    the model is taught to SAY, whereas dedup must consider the whole row.
    """
    if field:
        return str(row.get(field, ""))
    return " ".join(str(value) for value in row.values() if value)


def _semantic_dedup(
    data: list[dict],
    *,
    threshold: float,
    field: Optional[str],
    embed_model: str,
    device: str,
    out_path: Path,
) -> DedupReport:
    """SemDeDup branch of ``soup data dedup --semantic``."""
    texts = [_row_embed_text(row, field) for row in data]
    try:
        vectors = embed_texts(texts, model_id=embed_model, device=device)
    except ImportError:
        console.print(
            "[red]Semantic dedup needs PyTorch + transformers.[/]\n"
            # \[train] is escaped: Rich would otherwise eat the bracket as a
            # markup tag and print `pip install "soup-cli"` -- a command that
            # installs the package WITHOUT the extra the user is missing.
            # Double quotes, not single: cmd.exe cannot strip `'` and pip then
            # rejects the requirement outright.
            "Install with: [bold]pip install \"soup-cli\\[train]\"[/]"
        )
        raise typer.Exit(1)
    except (ValueError, TypeError) as exc:
        from rich.markup import escape as _esc

        console.print(f"[red]{_esc(str(exc))}[/]")
        raise typer.Exit(1)

    report = greedy_semdedup(vectors, threshold=threshold)
    unique = [data[idx] for idx in report.kept]
    _write_jsonl(out_path, unique)
    console.print(
        f"[green]Semantic dedup complete:[/] {len(data)} -> {len(unique)} rows "
        f"([red]-{len(report.dropped)}[/] near-duplicates)\n"
        f"Output: [bold]{for_terminal(out_path)}[/]"
    )
    return report


def _minhash_highest_threshold(lsh_class: Any, num_perm: int) -> Optional[float]:
    """The highest threshold, in steps of 0.01, that ``lsh_class`` can band.

    Probed against the installed datasketch rather than hard-coded, because
    the limit comes from its band and row search (0.98 at 128 permutations
    with datasketch 2.0). ``None`` when no step builds.
    """
    for hundredths in range(100, -1, -1):
        candidate = hundredths / 100
        try:
            lsh_class(threshold=candidate, num_perm=num_perm)
        except ValueError:
            continue
        return candidate
    return None


@app.command()
def dedup(
    path: str = typer.Argument(..., help="Path to dataset file"),
    output: str = typer.Option(
        None, "--output", "-o",
        help="Output file path (default: <input>_deduped.jsonl)",
    ),
    threshold: float = typer.Option(
        0.8, "--threshold",
        min=0.0,
        max=1.0,
        callback=refuse_nan,
        help="Similarity threshold (0.0-1.0): MinHash Jaccard by default, "
             "embedding cosine under --semantic.",
    ),
    field: str = typer.Option(
        None, "--field", "-f",
        help="Field to hash/embed (default: all text fields concatenated)",
    ),
    semantic: bool = typer.Option(
        False, "--semantic",
        help="Use embedding cosine (SemDeDup) instead of MinHash. Catches "
             "paraphrases MinHash misses. Requires soup-cli\\[train].",
    ),
    embed_model: str = typer.Option(
        DEFAULT_EMBED_MODEL, "--embed-model",
        help="Embedding model used by --semantic.",
    ),
    device: str = typer.Option(
        "auto", "--device", help="Device for --semantic (auto/cpu/cuda)."
    ),
):
    """Remove near-duplicate rows: MinHash (default) or embeddings (--semantic).

    ``--threshold`` is backend-dependent: MinHash Jaccard similarity by
    default, embedding cosine under ``--semantic``.
    """
    file_path = Path(path)
    if not file_path.exists():
        console.print(f"[red]File not found: {for_terminal(file_path)}[/]")
        raise typer.Exit(1)
    refuse_output_over_input([("the input", path)], [("--output", output)], console=console)

    data = load_raw_data(file_path)
    if not data:
        console.print("[red]Dataset is empty.[/]")
        raise typer.Exit(1)

    if field and not any(field in row for row in data):
        console.print(
            f"--field {field!r} is absent from every row; "
            "choose a field present in the dataset.",
            markup=False, highlight=False, emoji=False,
        )
        raise typer.Exit(1)

    # Output resolution + containment is shared by BOTH backends.
    if output is None:
        output = str(file_path.stem) + "_deduped.jsonl"
    out_path = Path(output)
    if not is_under_cwd(out_path):
        console.print(
            f"[red]Output path is outside the working directory: {for_terminal(out_path)}[/]"
        )
        raise typer.Exit(1)

    if semantic:
        console.print(
            f"[dim]Semantic dedup of {len(data)} rows "
            f"(threshold={threshold}, model={for_terminal(embed_model)})...[/]"
        )
        _semantic_dedup(
            data, threshold=threshold, field=field,
            embed_model=embed_model, device=device, out_path=out_path,
        )
        return

    # MinHash branch. The import lives HERE, not at the top of the function:
    # the semantic path must not require the [data] extra it never uses.
    try:
        from datasketch import MinHash, MinHashLSH
    except ImportError:
        console.print(
            "[red]datasketch not installed.[/]\n"
            "Install with: [bold]pip install \"soup-cli\\[data]\"[/]"
        )
        raise typer.Exit(1)

    # MinHash LSH cannot build two or more bands for a threshold near 1.0
    # (#3492). Build it before any row is hashed, and refuse such a value
    # with the highest one the installed datasketch accepts.
    num_perm = 128
    try:
        lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    except ValueError:
        highest = _minhash_highest_threshold(MinHashLSH, num_perm)
        accepted = (
            f"; the highest it accepts (in steps of 0.01) is {highest:.2f}. "
            f"Use {highest:.2f} or lower"
            if highest is not None
            else ". Use a lower value"
        )
        console.print(
            f"--threshold {threshold} is too high for MinHash with {num_perm} "
            f"permutations{accepted}, or --semantic --threshold 1.0 to remove "
            "exact duplicates only.",
            markup=False, highlight=False, emoji=False,
        )
        raise typer.Exit(1) from None

    console.print(f"[dim]Deduplicating {len(data)} rows (threshold={threshold})...[/]")

    # Build MinHash for each row
    minhashes = []

    for idx, row in enumerate(data):
        if field:
            text = str(row.get(field, ""))
        else:
            text = " ".join(str(v) for v in row.values() if v)

        words = text.lower().split()
        shingles = set()
        for i in range(max(1, len(words) - 2)):
            shingles.add(" ".join(words[i: i + 3]))

        mhash = MinHash(num_perm=num_perm)
        for shingle in shingles:
            mhash.update(shingle.encode("utf-8"))

        minhashes.append(mhash)

        try:
            lsh.insert(str(idx), mhash)
        except ValueError:
            pass  # duplicate key, already inserted by LSH

    # Collect unique indices
    seen: set[int] = set()
    unique_indices = []
    for idx in range(len(data)):
        if idx in seen:
            continue
        unique_indices.append(idx)
        results = lsh.query(minhashes[idx])
        for dup_idx_str in results:
            seen.add(int(dup_idx_str))

    unique_data = [data[idx] for idx in unique_indices]
    removed = len(data) - len(unique_data)

    _write_jsonl(out_path, unique_data)

    console.print(
        f"[green]Dedup complete:[/] {len(data)} -> {len(unique_data)} rows "
        f"([red]-{removed}[/] duplicates)\n"
        f"Output: [bold]{for_terminal(out_path)}[/]"
    )


@app.command(name="filter")
def filter_data(
    path: str = typer.Argument(..., help="Path to dataset file"),
    output: str = typer.Option(
        None, "--output", "-o",
        help="Output file path (default: <input>_filtered.jsonl)",
    ),
    perplexity: float = typer.Option(
        None, "--perplexity", "--ppl",
        min=0.0,
        callback=refuse_nan,
        help="Max perplexity threshold (rows above this are removed)",
    ),
    coherence: float = typer.Option(
        None, "--coherence", "--min-coherence",
        min=0.0,
        max=1.0,
        callback=refuse_nan,
        help="Min coherence threshold 0.0-1.0 (rows below this are removed)",
    ),
    perplexity_model: str = typer.Option(
        "gpt2", "--ppl-model",
        help="Model for perplexity scoring (default: gpt2)",
    ),
    field: str = typer.Option(
        None, "--field", "-f",
        help="Field to score (default: all text fields concatenated)",
    ),
    score_only: bool = typer.Option(
        False, "--score-only",
        help="Add scores to data without filtering (writes _scored.jsonl)",
    ),
):
    """Filter dataset by quality: perplexity and/or coherence scoring."""
    file_path = Path(path)
    if not file_path.exists():
        console.print(f"[red]File not found: {for_terminal(file_path)}[/]")
        raise typer.Exit(1)
    refuse_output_over_input([("the input", path)], [("--output", output)], console=console)
    if output is not None and not is_under_cwd(output):
        console.print(
            f"[red]Output path is outside the working directory: {for_terminal(Path(output))}[/]"
        )
        raise typer.Exit(1)

    if perplexity is None and coherence is None and not score_only:
        console.print(
            "[red]Specify at least one filter: --perplexity, --coherence, or --score-only[/]"
        )
        raise typer.Exit(1)

    data = load_raw_data(file_path)
    if not data:
        console.print("[red]Dataset is empty.[/]")
        raise typer.Exit(1)

    # A null value counts as missing, so a field that is null in every row
    # is refused too, before any scorer (or the perplexity model) loads.
    if field and not any(row.get(field) is not None for row in data):
        console.print(
            f"--field {field!r} is absent from every row; "
            "choose a field present in the dataset.",
            markup=False, highlight=False, emoji=False,
        )
        raise typer.Exit(1)

    console.print(f"[dim]Scoring {len(data)} rows...[/]")

    # A row without --field (or with a null there) is not scored on its
    # other fields: it is left out, counted, and named in a warning (#3437).
    scored_idx = [
        idx for idx, row in enumerate(data)
        if not field or row.get(field) is not None
    ]
    missing = len(data) - len(scored_idx)
    texts = []
    for idx in scored_idx:
        row = data[idx]
        if field:
            texts.append(str(row[field]))
        else:
            texts.append(" ".join(str(v) for v in row.values() if v))
    if missing:
        fate = "their scores are null" if score_only else "they are not in the output"
        console.print(
            f"{missing} of {len(data)} rows have no {field!r} and were not scored; {fate}.",
            style="yellow", markup=False, highlight=False, emoji=False,
        )

    def _by_row(scores: list[float]) -> list[Optional[float]]:
        out: list[Optional[float]] = [None] * len(data)
        for idx, score in zip(scored_idx, scores):
            out[idx] = score
        return out

    # Compute coherence scores (lightweight, always computed)
    from soup_cli.utils.quality import compute_coherence_score

    coherence_scores = compute_coherence_score(texts)

    # Compute perplexity scores (requires model, only if requested)
    perplexity_scores = None
    if perplexity is not None or score_only:
        try:
            from soup_cli.utils.quality import compute_perplexity_scores

            console.print(f"[dim]Computing perplexity with {for_terminal(perplexity_model)}...[/]")
            perplexity_scores = compute_perplexity_scores(
                texts, model_name=perplexity_model,
            )
        except ImportError:
            console.print(
                r'[red]Perplexity scoring requires torch and transformers.[/] '
                r'Install with: pip install "soup-cli\[train]"'
            )
            raise typer.Exit(1) from None

    coherence_by_row = _by_row(coherence_scores)
    perplexity_by_row = None if perplexity_scores is None else _by_row(perplexity_scores)

    if score_only:
        # Add scores to each row and write output
        scored_data = []
        for idx, row in enumerate(data):
            scored_row = dict(row)
            scored_row["_coherence_score"] = coherence_by_row[idx]
            if perplexity_by_row is not None:
                ppl = perplexity_by_row[idx]
                scored_row["_perplexity_score"] = None if ppl is None else round(ppl, 2)
            scored_data.append(scored_row)

        if output is None:
            output = str(file_path.stem) + "_scored.jsonl"
        out_path = Path(output)
        if not is_under_cwd(out_path):
            console.print(
                f"[red]Output path is outside the working directory: {for_terminal(out_path)}[/]"
            )
            raise typer.Exit(1)
        _write_jsonl(out_path, scored_data)
        console.print(
            f"[green]Scored {len(scored_data)} rows.[/]\n"
            f"Output: [bold]{for_terminal(out_path)}[/]"
        )
        return

    # Filter
    kept = []
    removed = []
    for idx, row in enumerate(data):
        remove = coherence_by_row[idx] is None  # not scored: no --field value
        if perplexity is not None and perplexity_by_row is not None:
            ppl = perplexity_by_row[idx]
            if ppl is not None and ppl > perplexity:
                remove = True
        coh = coherence_by_row[idx]
        if coherence is not None and coh is not None and coh < coherence:
            remove = True

        if remove:
            removed.append(row)
        else:
            kept.append(row)

    if output is None:
        output = str(file_path.stem) + "_filtered.jsonl"
    out_path = Path(output)
    if not is_under_cwd(out_path):
        console.print(
            f"[red]Output path is outside the working directory: {for_terminal(out_path)}[/]"
        )
        raise typer.Exit(1)
    _write_jsonl(out_path, kept)

    unscored = ""
    if missing:
        verb = "has" if missing == 1 else "have"
        unscored = f"; {missing} {verb} no {for_terminal(repr(field))}"
    console.print(
        f"[green]Filter complete:[/] {len(data)} -> {len(kept)} rows "
        f"([red]-{len(removed)}[/] removed{unscored})\n"
        f"Output: [bold]{for_terminal(out_path)}[/]"
    )
    # Averages are over the scored rows only.
    if perplexity is not None and perplexity_scores:
        avg_ppl = sum(perplexity_scores) / len(perplexity_scores)
        console.print(f"Avg perplexity: [bold]{avg_ppl:.1f}[/] (threshold: {perplexity})")
    if coherence is not None and coherence_scores:
        avg_coh = sum(coherence_scores) / len(coherence_scores)
        console.print(f"Avg coherence:  [bold]{avg_coh:.3f}[/] (threshold: {coherence})")


@app.command()
def stats(
    path: str = typer.Argument(..., help="Path to dataset file"),
):
    """Extended dataset statistics: length distribution, token counts, languages."""
    from soup_cli.data.validator import extended_stats

    file_path = Path(path)
    if not file_path.exists():
        console.print(f"[red]File not found: {for_terminal(file_path)}[/]")
        raise typer.Exit(1)

    data = load_raw_data(file_path)
    if not data:
        console.print("[red]Dataset is empty.[/]")
        raise typer.Exit(1)

    ext_stats = extended_stats(data)

    # Basic info table
    info_table = Table(title=f"Extended Stats: {for_terminal(file_path.name)}")
    info_table.add_column("Metric", style="bold")
    info_table.add_column("Value", justify="right")
    info_table.add_row("Total samples", str(ext_stats["total"]))
    info_table.add_row("", "")
    info_table.add_row("[bold]Length (chars)[/]", "")
    info_table.add_row("  p10", str(ext_stats["length_p10"]))
    info_table.add_row("  p25", str(ext_stats["length_p25"]))
    info_table.add_row("  p50 (median)", str(ext_stats["length_p50"]))
    info_table.add_row("  p75", str(ext_stats["length_p75"]))
    info_table.add_row("  p90", str(ext_stats["length_p90"]))
    info_table.add_row("", "")
    info_table.add_row("[bold]Tokens (approx)[/]", "")
    info_table.add_row("  Average", str(ext_stats["avg_tokens"]))
    info_table.add_row("  Min", str(ext_stats["min_tokens"]))
    info_table.add_row("  Max", str(ext_stats["max_tokens"]))

    if ext_stats["languages"]:
        info_table.add_row("", "")
        info_table.add_row("[bold]Languages (sample)[/]", "")
        for lang, count in sorted(
            ext_stats["languages"].items(), key=lambda x: -x[1]
        ):
            info_table.add_row(f"  {lang}", str(count))

    console.print(info_table)

    # Terminal histogram of lengths
    try:
        import io
        import sys

        import plotext as plt

        lengths = ext_stats["lengths"]
        if lengths:
            # Force UTF-8 stdout on Windows to avoid UnicodeEncodeError
            # plotext uses box-drawing chars (U+2500 etc.) that cp1251/cp1252 can't encode
            original_stdout = sys.stdout
            needs_redirect = (
                sys.platform == "win32"
                and hasattr(sys.stdout, "encoding")
                and (sys.stdout.encoding or "").lower().replace("-", "") != "utf8"
            )
            if needs_redirect:
                try:
                    sys.stdout = io.TextIOWrapper(
                        sys.stdout.buffer, encoding="utf-8", errors="replace",
                    )
                except AttributeError:
                    pass  # no .buffer (e.g. in tests), keep original

            try:
                from soup_cli.utils.plotext_compat import render_histogram

                render_histogram(
                    plt,
                    lengths,
                    console=console,
                    bins=30,
                    title="Text Length Distribution (chars)",
                    xlabel="Length",
                    ylabel="Count",
                )
            finally:
                sys.stdout = original_stdout
    except UnicodeEncodeError:
        console.print(
            "\n[dim]Histogram skipped (encoding issue).[/] "
            "Set PYTHONIOENCODING=utf-8 to enable."
        )
    except ImportError:
        console.print(
            "\n[dim]Install plotext for histograms:[/] [bold]pip install plotext[/]"
        )


def _show_vision_stats(data: list[dict], image_dir: Path | None = None) -> None:
    """Show image statistics if dataset contains image fields."""
    if not any("image" in row for row in data):
        return

    if image_dir is None:
        image_dir = Path.cwd()

    total = len(data)
    has_image = sum(1 for row in data if row.get("image"))
    missing_image = total - has_image

    # Collect image file info
    extensions: dict[str, int] = {}
    entries, _, outside = _resolve_media_entries(
        data, "image", image_dir, source="data.inspect"
    )

    existing = 0
    for row in entries:
        if row is None:
            continue

        img_path = row.get("image")
        if not isinstance(img_path, str):
            continue

        ext = Path(img_path).suffix.lower()
        extensions[ext] = extensions.get(ext, 0) + 1

        if Path(img_path).exists():
            existing += 1

    vision_table = Table(title="Vision Stats")
    vision_table.add_column("Metric", style="bold")
    vision_table.add_column("Value")
    vision_table.add_row("Images referenced", str(has_image))
    vision_table.add_row("Missing image field", str(missing_image))
    vision_table.add_row("Images found on disk", str(existing))
    vision_table.add_row("Images outside image directory", str(outside))

    if extensions:
        ext_str = ", ".join(
            f"{ext} ({count})" for ext, count in sorted(extensions.items())
        )
        vision_table.add_row("Image formats", for_terminal(ext_str))

    console.print(vision_table)


def _write_jsonl(path: Path, data: list[dict]) -> None:
    """Write a list of dicts as JSONL."""
    with open(path, "w", encoding="utf-8") as f:
        for row in data:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


# --- Sampling strategies ---


def _sample_random(data: list[dict], num: int, seed: int | None = None) -> list[dict]:
    """Random sampling without replacement."""
    if num <= 0:
        return []
    rng = random.Random(seed)
    num = min(num, len(data))
    return rng.sample(data, num)


def _sample_diverse(
    data: list[dict], num: int, seed: int | None = None
) -> list[dict]:
    """Cluster-based diverse sampling using TF-IDF + K-means.

    Falls back to random sampling if sklearn is not available.
    """
    if num <= 0:
        return []
    num = min(num, len(data))
    if num >= len(data):
        return list(data)

    # Extract text representations
    texts = [
        " ".join(str(val) for val in row.values() if val) for row in data
    ]

    try:
        from sklearn.cluster import MiniBatchKMeans
        from sklearn.feature_extraction.text import TfidfVectorizer

        vectorizer = TfidfVectorizer(max_features=1000, stop_words="english")
        tfidf_matrix = vectorizer.fit_transform(texts)

        num_clusters = min(num, len(data))
        kmeans = MiniBatchKMeans(
            n_clusters=num_clusters, random_state=seed or 0, n_init=3
        )
        labels = kmeans.fit_predict(tfidf_matrix)

        # Sample one item from each cluster (index-based dedup)
        chosen_indices: list[int] = []
        rng = random.Random(seed)
        for cluster_id in range(num_clusters):
            cluster_indices = [
                idx for idx, label in enumerate(labels) if label == cluster_id
            ]
            if cluster_indices:
                chosen_indices.append(rng.choice(cluster_indices))

        sampled = [data[idx] for idx in chosen_indices]

        # If we need more, fill randomly from remaining
        if len(sampled) < num:
            remaining_indices = list(set(range(len(data))) - set(chosen_indices))
            extra_indices = rng.sample(
                remaining_indices, min(num - len(sampled), len(remaining_indices))
            )
            sampled.extend(data[idx] for idx in extra_indices)

        return sampled[:num]

    except ImportError:
        # Fallback: simple length-based diversity (bucket by text length)
        rng = random.Random(seed)
        indexed = [(idx, len(texts[idx])) for idx in range(len(data))]
        indexed.sort(key=lambda pair: pair[1])
        # Evenly spaced picks across sorted list
        step = max(1, len(indexed) // num)
        picked_indices = [
            indexed[idx * step][0] for idx in range(min(num, len(indexed)))
        ]
        picked = [data[idx] for idx in picked_indices]
        # Fill remainder randomly
        if len(picked) < num:
            remaining_indices = list(set(range(len(data))) - set(picked_indices))
            extra_indices = rng.sample(
                remaining_indices, min(num - len(picked), len(remaining_indices))
            )
            picked.extend(data[idx] for idx in extra_indices)
        return picked[:num]


def _sample_hard(data: list[dict], num: int) -> list[dict]:
    """Sample hardest examples by text length (proxy for complexity).

    Longer texts tend to be more complex / challenging.
    """
    if num <= 0:
        return []
    num = min(num, len(data))
    if num >= len(data):
        return list(data)

    # Score by total text length (proxy for difficulty)
    scored = []
    for row in data:
        text_len = sum(len(str(val)) for val in row.values() if val)
        scored.append((text_len, row))

    # Sort by length descending, take top N
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [row for _, row in scored[:num]]


@app.command(name="sample")
def sample_data(
    path: str = typer.Argument(..., help="Path to dataset file"),
    output: str = typer.Option(
        None, "--output", "-o",
        help="Output file path (default: <input>_sampled.jsonl)",
    ),
    num: int = typer.Option(
        None, "--n", "-n",
        help="Number of samples to select (positive integer)",
    ),
    pct: float = typer.Option(
        None, "--pct",
        help="Percentage of dataset to sample in (0, 100]",
    ),
    strategy: str = typer.Option(
        "random", "--strategy", "-s",
        help="Sampling strategy: random, diverse (TF-IDF + clusters), hard (by length)",
    ),
    seed: int = typer.Option(
        None, "--seed",
        help="Random seed for reproducibility",
    ),
):
    """Sample a subset of a dataset using various strategies."""
    file_path = Path(path)
    if not file_path.exists():
        console.print(f"[red]File not found: {for_terminal(file_path)}[/]")
        raise typer.Exit(1)
    refuse_output_over_input([("the input", path)], [("--output", output)], console=console)

    if num is None and pct is None:
        console.print("[red]Specify either --n (count) or --pct (percentage).[/]")
        raise typer.Exit(1)

    if num is not None and num <= 0:
        console.print("[red]--n must be a positive integer.[/]")
        raise typer.Exit(1)

    if pct is not None:
        import math as _math

        if not _math.isfinite(pct) or not (0.0 < pct <= 100.0):
            console.print("[red]--pct must be a finite number in (0, 100].[/]")
            raise typer.Exit(1)

    # Both sizes given: --pct used to win and --n was dropped silently (#3436).
    if num is not None and pct is not None:
        console.print(
            "[red]Cannot use --n (count) and --pct (percentage) together. Pick one.[/]"
        )
        raise typer.Exit(1)

    if strategy not in ("random", "diverse", "hard"):
        console.print(
            f"[red]Unknown strategy: {for_terminal(strategy)}[/]\n"
            "Supported: [bold]random[/], [bold]diverse[/], [bold]hard[/]"
        )
        raise typer.Exit(1)

    data = load_raw_data(file_path)
    if not data:
        console.print("[red]Dataset is empty.[/]")
        raise typer.Exit(1)

    # Compute sample count
    if pct is not None:
        sample_count = max(1, int(len(data) * pct / 100))
    else:
        sample_count = num

    # Apply strategy
    if strategy == "random":
        sampled = _sample_random(data, sample_count, seed=seed)
    elif strategy == "diverse":
        sampled = _sample_diverse(data, sample_count, seed=seed)
    elif strategy == "hard":
        sampled = _sample_hard(data, sample_count)
    else:
        sampled = _sample_random(data, sample_count, seed=seed)

    # Resolve output path (with path traversal protection on explicit --output)
    # v0.40.1 Part E — include the strategy in the default filename so
    # successive `random` / `diverse` / `hard` runs don't silently overwrite
    # each other.
    if output is None:
        out_path = file_path.parent / f"{file_path.stem}_sampled_{strategy}.jsonl"
    else:
        from soup_cli.utils.paths import is_under_cwd

        out_path = Path(output).resolve()
        # realpath + commonpath (is_under_cwd) — Path.resolve()+relative_to()
        # breaks on Windows 8.3 short names.
        if not is_under_cwd(output):
            console.print("[red]Output path must be under the current working directory.[/]")
            raise typer.Exit(1)

    _write_jsonl(out_path, sampled)

    console.print(
        f"[green]Sampled {len(sampled)} rows[/] from {len(data)} "
        f"(strategy: {for_terminal(strategy)})\n"
        f"Output: [bold]{for_terminal(out_path)}[/]"
    )


@app.command(name="split")
def split_data(
    path: str = typer.Argument(..., help="Path to dataset file"),
    val: int = typer.Option(
        None, "--val",
        help="Validation split: percentage (default) or absolute count (with --absolute)",
    ),
    test: int = typer.Option(
        None, "--test",
        help="Test split: percentage (default) or absolute count (with --absolute)",
    ),
    train: int = typer.Option(
        None, "--train",
        help=(
            "Train split (informational; the train remainder is implied by "
            "--val + --test). Accepted for command parity."
        ),
    ),
    absolute: bool = typer.Option(
        False, "--absolute",
        help="Treat --val/--test as absolute sample counts instead of percentages",
    ),
    seed: int = typer.Option(
        None, "--seed",
        help="Random seed for reproducible splits",
    ),
    stratify: str = typer.Option(
        None, "--stratify",
        help="Field name for stratified splitting (preserves category distribution)",
    ),
    stratify_semantic: bool = typer.Option(
        False, "--stratify-semantic",
        help=(
            "Use semantic clustering (TF-IDF + K-Means) to perform stratified "
            "splitting without requiring a category field"
        ),
    ),
    num_clusters: Optional[int] = typer.Option(
        None, "--num-clusters",
        help="Number of semantic clusters to use for semantic stratified splitting (default: 5)",
    ),
    by_time: Optional[str] = typer.Option(
        None, "--by-time", metavar="FIELD",
        help=(
            "Split by this timestamp field: the oldest rows train, the newest rows test. "
            "Rows with one timestamp stay together. Takes ISO 8601, or epoch seconds or "
            "milliseconds; years, compact dates and date-times (20260102, 20260102120000), "
            "microseconds and nanoseconds as numbers are refused. A ten-digit YYYYMMDDHH is "
            "read as seconds"
        ),
    ),
    embargo_days: Optional[float] = typer.Option(
        None, "--embargo-days", metavar="DAYS",
        help="With --by-time, drop rows closer than this to the first row of the next split",
    ),
):
    """Split dataset into train/val/test files."""
    file_path = Path(path)
    if not file_path.exists():
        console.print(f"[red]File not found: {for_terminal(file_path)}[/]")
        raise typer.Exit(1)

    if val is None and test is None:
        console.print("[red]Specify at least one of --val or --test.[/]")
        raise typer.Exit(1)

    # Reject negatives: a negative val/test slipped past the `>= total` check
    # and produced a negative slice (e.g. --val -10 sent 90 rows to val, 10 to
    # train — a silently inverted split).
    if (val is not None and val < 0) or (test is not None and test < 0):
        console.print("[red]--val and --test must be non-negative.[/]")
        raise typer.Exit(1)

    if (val or 0) == 0 and (test or 0) == 0:
        console.print("[red]Specify at least one positive split (--val or --test).[/]")
        raise typer.Exit(1)

    if not absolute and ((val or 0) + (test or 0) >= 100):
        console.print("[red]Split percentages must sum to less than 100.[/]")
        raise typer.Exit(1)

    if stratify and stratify_semantic:
        console.print("[red]Cannot use --stratify and --stratify-semantic together. Pick one.[/]")
        raise typer.Exit(1)

    if by_time is not None:
        if not by_time.strip():
            console.print("[red]--by-time needs a field name.[/]")
            raise typer.Exit(1)
        for option, given in (
            ("--stratify", bool(stratify)),
            ("--stratify-semantic", stratify_semantic),
            ("--seed", seed is not None),
        ):
            if given:
                console.print(f"[red]--by-time cannot be used with {option}.[/]")
                raise typer.Exit(1)
    elif embargo_days is not None:
        console.print("[red]--embargo-days needs --by-time.[/]")
        raise typer.Exit(1)

    if num_clusters is not None and num_clusters <= 0:
        console.print("[red]--num-clusters must be a positive integer.[/]")
        raise typer.Exit(1)

    if not stratify_semantic and num_clusters is not None:
        console.print(
            "[yellow]Warning: --num-clusters was passed but --stratify-semantic is not enabled. "
            "It will have no effect.[/]"
        )

    data = load_raw_data(file_path)
    if not data:
        console.print("[red]Dataset is empty.[/]")
        raise typer.Exit(1)

    if stratify and not any(isinstance(row, dict) and stratify in row for row in data):
        available_keys: list[str] = []
        seen_keys: set[str] = set()
        for row in data:
            if isinstance(row, dict):
                for key in row:
                    key_str = str(key)
                    if key_str not in seen_keys:
                        seen_keys.add(key_str)
                        available_keys.append(key_str)
                        if len(available_keys) >= 8:
                            break
            if len(available_keys) >= 8:
                break
        keys_hint = (
            f" Available fields: {', '.join(available_keys)}." if available_keys else ""
        )
        console.print(
            terminal_text(
                f"Stratify field '{stratify}' was not found in any row.{keys_hint}",
                "red",
            )
        )
        raise typer.Exit(EXIT_USAGE_ERROR)

    total = len(data)

    # Calculate split sizes
    if absolute:
        val_count = val or 0
        test_count = test or 0
        if val_count + test_count >= total:
            console.print(
                f"[red]val ({val_count}) + test ({test_count}) >= dataset size ({total}).[/]"
            )
            raise typer.Exit(1)
    else:
        val_count = int(total * val / 100) if val else 0
        test_count = int(total * test / 100) if test else 0
        if val_count + test_count >= total:
            console.print(
                f"[red]Split sizes ({val_count} + {test_count}) >= dataset size ({total}).[/]"
            )
            raise typer.Exit(1)
        for option, percentage, count, split_name in (
            ("--val", val, val_count, "validation"),
            ("--test", test, test_count, "test"),
        ):
            if percentage and count == 0:
                console.print(
                    f"[yellow]Warning: {option} {percentage}% rounds to 0 rows; "
                    f"no {split_name} split file will be written. Use a larger percentage "
                    "or --absolute with a valid count.[/]"
                )

    # Perform split
    embargoed = 0
    if by_time is not None:
        from soup_cli.utils.time_split import split_by_time

        try:
            split = split_by_time(data, val_count, test_count, by_time, embargo_days or 0.0)
        except ValueError as exc:
            console.print(f"[red]{for_terminal(exc)}[/]")
            raise typer.Exit(1) from exc
        train_data, val_data, test_data = split.train, split.val, split.test
        embargoed = split.embargoed
    elif stratify:
        train_data, val_data, test_data = _stratified_split(
            data, val_count, test_count, stratify, seed=seed,
        )
    elif stratify_semantic:
        resolved_clusters = num_clusters or 5
        labels = _get_semantic_labels(data, resolved_clusters, seed=seed)
        train_data, val_data, test_data = _stratified_split(
            data, val_count, test_count, labels, seed=seed,
        )
    else:
        train_data, val_data, test_data = _random_split(
            data, val_count, test_count, seed=seed,
        )

    # Write output files
    stem = file_path.stem
    parent = file_path.parent

    train_path = parent / f"{stem}_train.jsonl"
    _write_jsonl(train_path, train_data)

    output_msg = (
        f"[green]Split {total} rows:[/]\n"
        f"  Train: {len(train_data)} -> [bold]{for_terminal(train_path)}[/]"
    )

    if val_data:
        val_path = parent / f"{stem}_val.jsonl"
        _write_jsonl(val_path, val_data)
        output_msg += f"\n  Val:   {len(val_data)} -> [bold]{for_terminal(val_path)}[/]"

    if test_data:
        test_path = parent / f"{stem}_test.jsonl"
        _write_jsonl(test_path, test_data)
        output_msg += f"\n  Test:  {len(test_data)} -> [bold]{for_terminal(test_path)}[/]"

    if embargoed:
        output_msg += f"\n  Embargo: {embargoed} rows dropped"

    console.print(output_msg)

    # A split file this run did not write may be left from an earlier run,
    # and its rows can now be in the train file. Name it; never delete it.
    for split_rows, suffix in ((val_data, "val"), (test_data, "test")):
        leftover = parent / f"{stem}_{suffix}.jsonl"
        if not split_rows and leftover.exists():
            console.print(
                f"[yellow]Warning: {for_terminal(leftover)} is from an earlier run "
                "and was not updated by this one; it may hold rows that are now in "
                f"{for_terminal(train_path)}. Move or delete it before using it as "
                "a held-out set.[/]"
            )


def _random_split(
    data: list, val_count: int, test_count: int, seed: int | None = None,
) -> tuple:
    """Random split into train/val/test."""
    rng = random.Random(seed)
    indices = list(range(len(data)))
    rng.shuffle(indices)

    test_indices = set(indices[:test_count])
    val_indices = set(indices[test_count:test_count + val_count])

    train_data = []
    val_data = []
    test_data = []

    for idx in range(len(data)):
        if idx in test_indices:
            test_data.append(data[idx])
        elif idx in val_indices:
            val_data.append(data[idx])
        else:
            train_data.append(data[idx])

    return train_data, val_data, test_data


def _get_semantic_labels(
    data: list[dict], num_clusters: int, seed: int | None = None
) -> list[str]:
    """Infers semantic category labels using TF-IDF + K-Means."""
    # Medium: row count limit to prevent OOM / slowness on pathological datasets
    if len(data) > 50000:
        console.print(
            f"[red]Semantic stratified splitting is capped at 50,000 rows. "
            f"Got {len(data):,} rows.[/]"
        )
        raise typer.Exit(1)

    # Extract text representations
    texts = [
        " ".join(str(val) for val in row.values() if val) for row in data
    ]

    try:
        from sklearn.cluster import MiniBatchKMeans
        from sklearn.feature_extraction.text import TfidfVectorizer
    except ImportError:
        console.print(
            "[red]Semantic stratified splitting requires scikit-learn.[/]\n"
            "Install with: [bold]pip install \"soup-cli\\[data]\"[/]"
        )
        raise typer.Exit(1)

    try:
        vectorizer = TfidfVectorizer(max_features=1000, stop_words="english")
        tfidf_matrix = vectorizer.fit_transform(texts)
    except ValueError as exc:
        console.print(
            f"[red]Semantic stratified splitting failed: {for_terminal(exc)}[/]\n"
            "Check that your dataset contains vectorizable words (not just stop words)."
        )
        raise typer.Exit(1)

    actual_clusters = min(num_clusters, len(data))
    if actual_clusters <= 1:
        return ["cluster_0"] * len(data)

    kmeans = MiniBatchKMeans(
        n_clusters=actual_clusters, random_state=seed or 0, n_init=3
    )
    labels = kmeans.fit_predict(tfidf_matrix)
    return [f"cluster_{label}" for label in labels]


def _stratify_group_key(value: object) -> tuple[str, object]:
    """Grouping key for one stratify value that keeps JSON scalar types apart.

    A bare ``str()`` would merge JSON ``1`` and ``"1"`` into one group, so the
    key is tagged with the value's type name (``bool`` stays apart from
    ``int`` because ``type(True)`` is ``bool``). Non-scalar values (lists,
    dicts) fall back to a stable JSON rendering so they still group
    deterministically.
    """
    if isinstance(value, (str, int, float, bool)) or value is None:
        return (type(value).__name__, value)
    return ("json", json.dumps(value, sort_keys=True, default=str))


def _stratified_split(
    data: list, val_count: int, test_count: int,
    stratify_keys: str | list[str], seed: int | None = None,
) -> tuple:
    """Stratified split preserving category distribution.

    A separate ``random.Random(seed)`` supplies the tie ranks for both passes.
    With an explicit seed it shares the start of the stream used to shuffle
    the first group, but does not advance the row RNG, so the shuffle within
    each group matches v0.78.0. With ``seed=None``, both RNGs stay unseeded.

    The explicit-field path groups by :func:`_stratify_group_key`, so JSON
    scalars that only differ in type (``1`` vs ``"1"``) stay separate groups;
    the split allocation and the missing-field (``"unknown"``) policy are
    unchanged.
    """
    # Group by stratify keys
    groups: dict[object, list[int]] = {}
    for idx, row in enumerate(data):
        if isinstance(stratify_keys, list):
            key = str(stratify_keys[idx])
        else:
            key = _stratify_group_key(row.get(stratify_keys, "unknown"))
        groups.setdefault(key, []).append(idx)

    rng = random.Random(seed)
    group_keys = list(groups)
    group_capacities = [len(groups[key]) for key in group_keys]
    tie_rank = list(range(len(group_keys)))
    random.Random(seed).shuffle(tie_rank)
    holdout_counts = _largest_remainder_allocation(
        val_count + test_count, group_capacities, tie_rank
    )
    group_test_counts = _largest_remainder_allocation(test_count, holdout_counts, tie_rank)

    train_indices = []
    val_indices = []
    test_indices = []

    for group_index, key in enumerate(group_keys):
        indices = groups[key]
        rng.shuffle(indices)
        group_test = group_test_counts[group_index]
        group_val = holdout_counts[group_index] - group_test

        test_indices.extend(indices[:group_test])
        val_indices.extend(indices[group_test:group_test + group_val])
        train_indices.extend(indices[group_test + group_val:])

    train_data = [data[idx] for idx in train_indices]
    val_data = [data[idx] for idx in val_indices]
    test_data = [data[idx] for idx in test_indices]

    return train_data, val_data, test_data


def _largest_remainder_allocation(
    count: int, capacities: list[int], tie_rank: list[int]
) -> list[int]:
    """Allocate ``count`` proportionally, using ``tie_rank`` only for equal remainders."""
    allocation = [0] * len(capacities)
    total_capacity = sum(capacities)
    target = min(max(count, 0), total_capacity)
    if target == 0 or total_capacity == 0:
        return allocation

    numerators = [target * capacity for capacity in capacities]
    allocation = [
        min(numerator // total_capacity, capacity)
        for numerator, capacity in zip(numerators, capacities, strict=True)
    ]
    remaining = target - sum(allocation)
    remainders = [numerator % total_capacity for numerator in numerators]
    remainder_order = sorted(
        range(len(capacities)),
        key=lambda index: (-remainders[index], tie_rank[index]),
    )
    while remaining:
        progressed = False
        for index in remainder_order:
            if allocation[index] < capacities[index]:
                allocation[index] += 1
                remaining -= 1
                progressed = True
                if remaining == 0:
                    break
        if not progressed:
            break

    return allocation


# ---------------------------------------------------------------------------
# HuggingFace Dataset Hub helpers
# ---------------------------------------------------------------------------


def list_datasets(search: str, sort: str = "downloads", limit: int = 20) -> list:
    """Search HuggingFace Hub for datasets. Returns list of DatasetInfo objects."""
    from huggingface_hub import HfApi

    api = HfApi()
    return list(api.list_datasets(search=search, sort=sort, limit=limit))


def _hf_dataset_info(dataset_id: str) -> dict:
    """Fetch metadata about a HuggingFace dataset."""
    from huggingface_hub import HfApi

    api = HfApi()
    try:
        info = api.dataset_info(dataset_id)
    except Exception as exc:
        raise ValueError(f"Dataset not found: {dataset_id} — {exc}") from exc

    # Extract split sizes
    splits: dict[str, int] = {}
    if hasattr(info, "card_data") and info.card_data:
        ds_info = getattr(info.card_data, "dataset_info", None)
        if ds_info and isinstance(ds_info, dict):
            for config_data in ds_info.values():
                if isinstance(config_data, dict) and "splits" in config_data:
                    for split_name, split_data in config_data["splits"].items():
                        if isinstance(split_data, dict):
                            splits[split_name] = split_data.get("num_examples", 0)

    # Extract feature names
    features: list[str] = []
    if hasattr(info, "card_data") and info.card_data:
        ds_info = getattr(info.card_data, "dataset_info", None)
        if ds_info and isinstance(ds_info, dict):
            for config_data in ds_info.values():
                if isinstance(config_data, dict) and "features" in config_data:
                    feat_list = config_data["features"]
                    if isinstance(feat_list, list):
                        for feat in feat_list:
                            if isinstance(feat, dict) and "name" in feat:
                                features.append(feat["name"])
                    break

    return {
        "id": info.id,
        "description": getattr(info, "description", "") or "",
        "downloads": getattr(info, "downloads", 0) or 0,
        "likes": getattr(info, "likes", 0) or 0,
        "size_bytes": getattr(info, "size", None),
        "splits": splits,
        "features": features,
        "tags": list(info.tags) if info.tags else [],
    }


def _datasets_major_version() -> int | None:
    """Return the installed ``datasets`` package's major version, or None if unreadable."""
    import re

    try:
        import datasets
    except ImportError:
        return None

    match = re.match(r"(\d+)", str(getattr(datasets, "__version__", "")))
    return int(match.group(1)) if match else None


def _hf_download_dataset(
    dataset_id: str,
    split: str = "train",
    samples: int | None = None,
    trust_remote_code: bool = False,
) -> list[dict]:
    """Download a dataset from HuggingFace Hub and return as list of dicts."""
    from datasets import load_dataset

    try:
        ds = load_dataset(
            dataset_id, split=split, streaming=True,
            trust_remote_code=trust_remote_code,
        )
    except Exception as exc:
        raise ValueError(f"Failed to load dataset {dataset_id}: {exc}") from exc

    rows: list[dict] = []
    for idx, row in enumerate(ds):
        if samples is not None and idx >= samples:
            break
        rows.append(dict(row))

    return rows


def _format_size_bytes(size_bytes: int | None) -> str:
    """Format byte count as human-readable string."""
    if size_bytes is None:
        return "unknown"
    if size_bytes == 0:
        return "0 B"
    units = ["B", "KB", "MB", "GB", "TB"]
    unit_idx = 0
    size = float(size_bytes)
    while size >= 1024 and unit_idx < len(units) - 1:
        size /= 1024
        unit_idx += 1
    if unit_idx == 0:
        return f"{int(size)} {units[unit_idx]}"
    return f"{size:.1f} {units[unit_idx]}"


def _format_count(count: int) -> str:
    """Format large numbers with K/M suffix."""
    if count >= 1_000_000:
        return f"{count / 1_000_000:.1f}M"
    if count >= 1_000:
        return f"{count / 1_000:.1f}K"
    return str(count)


# ---------------------------------------------------------------------------
# HuggingFace Dataset Hub CLI commands
# ---------------------------------------------------------------------------

# In search / preview / download / register / unregister / registry / push,
# queries, dataset ids, splits, formats, names, paths, Hub metadata and error
# text come from outside the program, so every line that carries them is
# printed as ``Text``: shown as typed, never read as markup or ``:name:``
# emoji, control characters removed (#2489).


def _refuse(message: object) -> None:
    console.print(terminal_text(message, "red"))


@app.command(name="search")
def search_datasets(
    query: str = typer.Argument(..., help="Search query for HuggingFace datasets"),
    limit: int = typer.Option(20, "--limit", "-l", help="Maximum results to show"),
    sort: str = typer.Option(
        "downloads", "--sort", "-s",
        help="Sort by: downloads, likes, lastModified, trending, createdAt",
    ),
):
    """Search HuggingFace Hub for datasets."""
    valid_sorts = {"downloads", "likes", "lastModified", "trending", "createdAt"}
    if sort not in valid_sorts:
        _refuse(f"Invalid sort: {sort}")
        console.print(f"Valid options: {', '.join(sorted(valid_sorts))}")
        raise typer.Exit(1)

    try:
        datasets = list_datasets(search=query, sort=sort, limit=limit)
    except ImportError:
        console.print(
            "[red]huggingface_hub not available.[/]\n"
            "Install with: [bold]pip install huggingface-hub[/]"
        )
        raise typer.Exit(1)
    except Exception as exc:
        _refuse(f"Search failed: {exc}")
        raise typer.Exit(1)

    if not datasets:
        console.print(terminal_text(f"No datasets found for '{query}'.", "yellow"))
        return

    # A Text title does not pick up the table.title style on its own.
    table = Table(title=terminal_text(f"HuggingFace Datasets: '{query}'", "table.title"))
    table.add_column("Dataset", style="bold cyan", max_width=45)
    table.add_column("Downloads", justify="right")
    table.add_column("Likes", justify="right")
    table.add_column("Tags", max_width=30)

    # HF-hub metadata (ids, tags) is attacker-authored — cells are Text, so it
    # is never read as markup (MarkupError crash / phishing-link injection).
    for ds_item in datasets[:limit]:
        ds_tags = getattr(ds_item, "tags", []) or []
        tag_str = ", ".join(str(t) for t in ds_tags[:5])
        if len(ds_tags) > 5:
            tag_str += "..."
        table.add_row(
            terminal_text(ds_item.id),
            _format_count(getattr(ds_item, "downloads", 0) or 0),
            _format_count(getattr(ds_item, "likes", 0) or 0),
            terminal_text(tag_str),
        )

    console.print(table)
    console.print(f"[dim]Showing {min(limit, len(datasets))} results.[/]")


@app.command(name="preview")
def preview_dataset(
    dataset_id: str = typer.Argument(
        ..., help="HuggingFace dataset ID (e.g. teknium/OpenHermes-2.5)"
    ),
):
    """Preview a remote HuggingFace dataset: metadata, splits, features."""
    try:
        info = _hf_dataset_info(dataset_id)
    except ValueError as exc:
        _refuse(exc)
        raise typer.Exit(1)
    except ImportError:
        console.print(
            "[red]huggingface_hub not available.[/]\n"
            "Install with: [bold]pip install huggingface-hub[/]"
        )
        raise typer.Exit(1)

    # HF-hub metadata (id, description, tags, feature/split names) is
    # attacker-authored — it reaches the table only as Text.
    table = Table(title=terminal_text(f"Dataset: {info['id']}", "table.title"))
    table.add_column("Field", style="bold")
    table.add_column("Value", max_width=80)

    table.add_row("ID", terminal_text(info["id"]))
    desc = info["description"]
    if len(desc) > 200:
        desc = desc[:200] + "..."
    table.add_row("Description", terminal_text(desc) if desc else "[dim]No description[/]")
    table.add_row("Downloads", _format_count(info["downloads"]))
    table.add_row("Likes", _format_count(info["likes"]))
    table.add_row("Size", _format_size_bytes(info["size_bytes"]))

    if info["splits"]:
        splits_str = ", ".join(
            f"{name} ({_format_count(count)})" for name, count in info["splits"].items()
        )
        table.add_row("Splits", terminal_text(splits_str))
    else:
        table.add_row("Splits", "[dim]Not available (use streaming to explore)[/]")

    if info["features"]:
        table.add_row("Features", terminal_text(", ".join(str(f) for f in info["features"])))

    if info["tags"]:
        table.add_row("Tags", terminal_text(", ".join(str(t) for t in info["tags"][:10])))

    console.print(table)


@app.command(name="download")
def download_dataset(
    dataset_id: str = typer.Argument(
        ..., help="HuggingFace dataset ID (e.g. teknium/OpenHermes-2.5)"
    ),
    output: str = typer.Option(
        None, "--output", "-o",
        help="Output file path (default: <dataset-name>.jsonl)",
    ),
    split: str = typer.Option(
        "train", "--split",
        help="Dataset split to download (e.g. train, test, train[:1000])",
    ),
    samples: int = typer.Option(
        None, "--samples", "-n",
        help="Max number of samples to download (streams, no full download)",
    ),
    fmt: str = typer.Option(
        None, "--format", "-f",
        help="Convert to Soup format after download: alpaca, sharegpt, chatml",
    ),
    trust_remote_code: bool = typer.Option(
        False,
        "--trust-remote-code",
        help=(
            "Allow datasets that ship custom Python loaders. Default deny "
            "(v0.36.0). Only enable if you trust the source."
        ),
    ),
    hub: str = typer.Option(
        "hf",
        "--hub",
        help=(
            "Source hub: hf (default) / modelscope / modelers. "
            "Non-HF hubs require the matching SDK (v0.53.8 #130)."
        ),
    ),
):
    """Download a HuggingFace dataset and save as JSONL."""
    # v0.53.8 #130 — validate --hub at the CLI boundary; only `hf` is wired
    # for live dataset download in this release (modelscope / modelers
    # dataset SDKs differ from snapshot_download; live wiring tracked for
    # v0.53.9). Non-HF hubs surface a friendly error.
    from soup_cli.utils.hubs import validate_hub_name

    try:
        hub_canonical = validate_hub_name(hub)
    except (TypeError, ValueError) as exc:
        _refuse(exc)
        raise typer.Exit(code=2) from exc
    # v0.53.10 #153 — non-HF hub live dataset download. ModelScope uses
    # the ``MsDataset`` API (different shape from snapshot_download), so
    # we dispatch here instead of going through utils.hubs.download_repo.
    if hub_canonical != "hf":
        from soup_cli.utils.hubs import download_repo as _download_repo

        try:
            if hub_canonical == "modelscope":
                try:
                    from modelscope.msdatasets import (
                        MsDataset,  # type: ignore[import-not-found]
                    )
                except ImportError as exc:
                    console.print(
                        "[red]modelscope is not installed. "
                        "Install with: pip install modelscope[/]"
                    )
                    raise typer.Exit(1) from exc
                _ms_ds = MsDataset.load(  # noqa: F841 — touched for side effect
                    dataset_id, split=split
                )
                console.print(terminal_text(
                    f"ModelScope dataset {dataset_id} loaded; "
                    "use soup_cli.utils.hubs.download_repo for raw "
                    "snapshot download.",
                    "dim",
                ))
            else:  # modelers
                try:
                    out_dir = _download_repo(
                        hub_canonical,
                        dataset_id,
                        local_dir=str(Path.cwd() / ".soup_hub_cache"
                                      / "datasets"
                                      / dataset_id.replace("/", "__")),
                        repo_type="dataset",
                    )
                except ImportError as exc:
                    _refuse(exc)
                    raise typer.Exit(1) from exc
                console.print(terminal_text(
                    f"Downloaded {dataset_id} from {hub_canonical} → {out_dir}", "green"
                ))
        except (TypeError, ValueError) as exc:
            _refuse(exc)
            raise typer.Exit(2) from exc
        return
    max_download_samples = 1_000_000
    if samples is not None and samples > max_download_samples:
        console.print(
            f"[red]--samples cannot exceed {max_download_samples:,}.[/]"
        )
        raise typer.Exit(1)

    # Resolve output path
    from soup_cli.utils.paths import is_under_cwd

    if output is None:
        ds_name = dataset_id.split("/")[-1] if "/" in dataset_id else dataset_id
        # Strip embedded path separators to prevent traversal
        ds_name = Path(ds_name).name
        out_path = (Path.cwd() / f"{ds_name}.jsonl").resolve()
        # realpath + commonpath (is_under_cwd) — Path.resolve()+relative_to()
        # breaks on Windows 8.3 short names.
        if not is_under_cwd(out_path):
            console.print(
                "[red]Derived output path escapes working directory.[/]"
            )
            raise typer.Exit(1)
    else:
        out_path = Path(output).resolve()
        if not is_under_cwd(output):
            console.print(
                "[red]Output path must be under the current working directory.[/]"
            )
            raise typer.Exit(1)

    if trust_remote_code:
        datasets_major = _datasets_major_version()
        if datasets_major is not None and datasets_major >= 4:
            console.print(
                "[red]--trust-remote-code is refused: the installed "
                f"datasets package (v{datasets_major}.x) dropped "
                "trust_remote_code support upstream, so it would be silently "
                "ignored rather than doing what you asked. Install "
                "datasets<4 if this dataset needs its remote loading "
                "script, or drop --trust-remote-code if it doesn't.[/]"
            )
            raise typer.Exit(1)

        from rich.panel import Panel

        console.print(Panel(
            "[bold yellow]Warning:[/] Downloading this dataset may execute a "
            "remote dataset loading script from HuggingFace Hub.\n\n"
            "Only download datasets from sources you trust.",
            title="Remote Code Warning",
            border_style="yellow",
        ))
    console.print(terminal_text(f"Downloading {dataset_id} (split={split})...", "dim"))

    try:
        data = _hf_download_dataset(
            dataset_id, split=split, samples=samples,
            trust_remote_code=trust_remote_code,
        )
    except ValueError as exc:
        _refuse(exc)
        raise typer.Exit(1)
    except ImportError:
        console.print(
            "[red]datasets library not available.[/]\n"
            "Install with: [bold]pip install datasets[/]"
        )
        raise typer.Exit(1)

    if not data:
        console.print("[red]No data downloaded (dataset may be empty).[/]")
        raise typer.Exit(1)

    # Optional format conversion
    if fmt:
        from soup_cli.data.formats import (
            CONVERTIBLE_FORMATS,
            detect_format,
            format_to_messages,
            messages_to_format,
        )

        if fmt not in CONVERTIBLE_FORMATS:
            _refuse(f"Invalid format: {fmt}")
            console.print(f"Supported: {', '.join(CONVERTIBLE_FORMATS)}")
            raise typer.Exit(1)

        try:
            src_fmt = detect_format(data)
        except ValueError as exc:
            console.print(
                f"[red]{for_terminal(exc)}[/]\n"
                "Omit --format to write the downloaded rows unchanged."
            )
            raise typer.Exit(1) from exc

        if src_fmt != fmt:
            converted = []
            for row in data:
                messages = format_to_messages(row, src_fmt)
                if messages is not None:
                    result = messages_to_format(messages, fmt)
                    if result is not None:
                        converted.append(result)
            if not converted:
                console.print("[red]All rows failed to convert.[/]")
                raise typer.Exit(1)
            left_out = len(data) - len(converted)
            data = converted
            # fmt is one of CONVERTIBLE_FORMATS here.
            console.print(
                terminal_text(f"Converted {len(data)} rows to {fmt} format.", "dim")
            )
            if left_out:
                console.print(terminal_text(
                    f"{left_out} rows were left out because they do "
                    f"not convert to {fmt}.",
                    "yellow",
                ))

    # Apply samples limit if data came from non-streaming path
    if samples is not None and len(data) > samples:
        data = data[:samples]

    _write_jsonl(out_path, data)
    console.print(f"[green]Downloaded {len(data)} rows.[/]")
    console.print(Text.assemble("Output: ", terminal_text(out_path, "bold")))


# ---------------------------------------------------------------------------
# Dataset registry CLI commands
# ---------------------------------------------------------------------------


def _get_registry_path() -> Path:
    """Get the default registry path (~/.soup/datasets.json)."""
    from soup_cli.utils.registry import _default_registry_path

    return _default_registry_path()


@app.command(name="augment")
def augment_data(
    input_path: str = typer.Option(..., "--input", "-i", help="Source JSONL file"),
    output_path: str = typer.Option(
        "augmented.jsonl", "--output", "-o", help="Output JSONL path"
    ),
    strategy: str = typer.Option(
        "rephrase", "--strategy", "-s",
        help="Augmentation strategy: rephrase, translate, style",
    ),
    provider: str = typer.Option(
        "ollama", "--provider", "-p",
        help="LLM provider: ollama, anthropic, vllm",
    ),
    model: str = typer.Option(
        "", "--model", help="Provider model id (default per provider)"
    ),
    base_url: str = typer.Option(
        "", "--base-url", help="Provider base URL (ollama/vllm; defaults to loopback)"
    ),
    count: int = typer.Option(
        2, "--count", "-c", min=1, max=10,
        help="Augmentation multiplier (1-10)",
    ),
    lang: str = typer.Option(
        "", "--lang", help="Comma-separated target languages for translate",
    ),
    styles: str = typer.Option(
        "", "--styles", help="Comma-separated styles for style strategy",
    ),
    requests_per_minute: int = typer.Option(
        60, "--requests-per-minute", min=1, max=600,
        help="Rate limit for provider requests",
    ),
    dedup: bool = typer.Option(
        False, "--dedup", help="Deduplicate augmented + original data",
    ),
):
    """Augment a dataset via LLM (rephrase / translate / style)."""
    from soup_cli.data.augment import STRATEGIES

    if strategy not in STRATEGIES:
        console.print(
            f"[red]Unknown strategy: {for_terminal(strategy)}. "
            f"Options: {', '.join(STRATEGIES.keys())}[/]"
        )
        raise typer.Exit(1)

    # Path containment + symlink rejection via the project-standard helper
    # (realpath + commonpath — NOT Path.resolve()+relative_to, which breaks on
    # Windows 8.3 short names). v0.71.6 #75 hardening of the touched command.
    from soup_cli.utils.paths import enforce_under_cwd_and_no_symlink

    try:
        enforce_under_cwd_and_no_symlink(input_path, "--input")
    except (TypeError, ValueError) as exc:
        console.print(f"[red]{for_terminal(exc)}[/]")
        raise typer.Exit(2) from exc
    if not os.path.lexists(input_path):
        console.print(f"[red]Input file not found: {for_terminal(input_path)}[/]")
        raise typer.Exit(1)
    input_resolved = Path(os.path.realpath(input_path))

    # Before the --output symlink check, so a symlink to the input is reported
    # as the input; the default --output (augmented.jsonl) can be the input too.
    refuse_output_over_input(
        [("--input", input_path)],
        [("--output", output_path)],
        exit_code=2,
        console=console,
    )
    try:
        enforce_under_cwd_and_no_symlink(output_path, "--output")
    except (TypeError, ValueError) as exc:
        console.print(f"[red]{for_terminal(exc)}[/]")
        raise typer.Exit(2) from exc

    # Load data
    data = load_raw_data(input_resolved)
    if not data:
        console.print("[red]Input dataset is empty.[/]")
        raise typer.Exit(1)

    console.print(
        f"[dim]Loaded {len(data)} examples from {for_terminal(input_resolved.name)}[/]"
    )

    # Load provider
    try:
        provider_instance = _load_augment_provider(
            provider, requests_per_minute, model=model, base_url=base_url
        )
    except (TypeError, ValueError, ImportError) as exc:
        console.print(f"[red]{for_terminal(exc)}[/]")
        raise typer.Exit(2) from exc

    from soup_cli.utils.data_forge import ForgeJudgeStats

    stats = ForgeJudgeStats()

    max_entries = 10
    max_entry_len = 32

    def _bounded_list(raw: str, field: str) -> list[str]:
        parts = [s.strip() for s in raw.split(",") if s.strip()]
        if len(parts) > max_entries:
            raise ValueError(
                f"--{field} accepts at most {max_entries} entries"
            )
        for entry in parts:
            if len(entry) > max_entry_len:
                raise ValueError(
                    f"--{field} entries must be <= {max_entry_len} chars"
                )
        return parts

    # Run strategy
    augment_fn = STRATEGIES[strategy]
    try:
        if strategy == "translate":
            target_langs = _bounded_list(lang, "lang")
            augmented = augment_fn(
                data, provider=provider_instance,
                languages=target_langs or None, stats=stats,
            )
        elif strategy == "style":
            target_styles = _bounded_list(styles, "styles")
            augmented = augment_fn(
                data, provider=provider_instance, styles=target_styles or None,
                stats=stats,
            )
        else:
            augmented = augment_fn(
                data, provider=provider_instance, count=count, stats=stats,
            )
    except ValueError as exc:
        console.print(f"[red]{for_terminal(exc)}[/]")
        raise typer.Exit(1)

    failure_summary = ""
    if stats.failures:
        from soup_cli.utils.recipe_run import _provider_endpoint_label

        endpoint = _provider_endpoint_label(provider, base_url or None)
        failure_summary = (
            f"{stats.failures} of {stats.calls} provider calls failed for "
            f"--provider {provider} ({endpoint}); first error: {stats.first_error}"
        )

    if not augmented and stats.failures:
        from rich.markup import escape

        console.print(
            f"[red]No usable rows produced:[/] {escape(failure_summary)}"
        )
        raise typer.Exit(1)

    # Optional dedup
    if dedup:
        seen = set()
        deduped: list[dict] = []
        for row in data + augmented:
            key = json.dumps(row, sort_keys=True)
            if key in seen:
                continue
            seen.add(key)
            deduped.append(row)
        final_rows = deduped
    else:
        final_rows = data + augmented

    # Atomic write (cwd-contained + symlink-rejected) via the shared helper.
    from soup_cli.utils.paths import atomic_write_text

    payload = "".join(
        json.dumps(row, ensure_ascii=False) + "\n" for row in final_rows
    )
    written = atomic_write_text(payload, output_path, field="--output")

    if stats.failures:
        from rich.markup import escape

        console.print(
            f"[yellow]Augmentation complete with provider failures:[/] "
            f"{len(data)} → {len(final_rows)} "
            f"({for_terminal(strategy)} via {for_terminal(provider)})\n"
            f"  Output: {for_terminal(written)}"
        )
        console.print(f"[yellow]Warning:[/] {escape(failure_summary)}")
    else:
        console.print(
            f"[green]Augmentation complete:[/] {len(data)} → {len(final_rows)} "
            f"({for_terminal(strategy)} via {for_terminal(provider)})\n"
            f"  Output: {for_terminal(written)}"
        )


class _AugmentProvider:
    """Adapter exposing ``generate(prompt) -> str`` over a judge-provider fn.

    v0.71.6 #75: ``data augment`` previously imported ``OllamaProvider`` /
    ``AnthropicProvider`` / ``VllmProvider`` classes that never existed in the
    provider modules (they ship *functions*), so every ``--provider`` choice
    raised ``ImportError``. This delegates to the v0.53.7 hardened
    ``make_judge_provider_fn`` (SSRF-validated, env-only Anthropic key) and
    unwraps its ``{"text": ...}`` reply to the ``.generate`` contract the
    augment strategies expect.

    Requests are paced at ``requests_per_minute``, the same
    ``60.0 / requests_per_minute`` minimum interval ``data generate`` uses,
    so the option is actually applied instead of accepted and ignored.
    ``clock`` / ``sleep`` are injectable for tests with a fake clock.
    """

    def __init__(self, fn, requests_per_minute: int = 60, *, clock=monotonic, sleep=sleep) -> None:
        self._fn = fn
        self._min_interval = 60.0 / max(1, requests_per_minute)
        self._clock = clock
        self._sleep = sleep
        self._last_request_time: float | None = None

    def generate(self, prompt: str) -> str:
        from collections.abc import Mapping as _Mapping

        if self._last_request_time is not None:
            elapsed = self._clock() - self._last_request_time
            if elapsed < self._min_interval:
                self._sleep(self._min_interval - elapsed)
        # Stamp before the call, so even a failed request paces the next one.
        self._last_request_time = self._clock()
        reply = self._fn(prompt)
        if isinstance(reply, _Mapping):
            text = reply.get("text", "")
            return text if isinstance(text, str) else ""
        return ""


_AUGMENT_DEFAULT_MODELS = {
    "ollama": "llama3.1",
    "anthropic": "claude-haiku-5-5",
    "vllm": "local",
}


def _load_augment_provider(
    provider: str,
    rpm: int,
    *,
    model: str = "",
    base_url: str = "",
    clock=monotonic,
    sleep=sleep,
):
    """Construct an LLM provider instance with a ``generate(prompt)`` method."""
    from soup_cli.utils.data_forge import JUDGE_PROVIDERS, make_judge_provider_fn

    canonical = provider.strip().lower()
    if canonical not in JUDGE_PROVIDERS:
        raise ValueError(
            f"Unknown provider '{provider}'. Options: {sorted(JUDGE_PROVIDERS)}."
        )
    fn = make_judge_provider_fn(
        canonical,
        model=model or _AUGMENT_DEFAULT_MODELS[canonical],
        base_url=base_url or None,
        raise_on_error=True,
    )
    return _AugmentProvider(fn, requests_per_minute=rpm, clock=clock, sleep=sleep)


@app.command(name="register")
def register_data(
    name_arg: Optional[str] = typer.Argument(
        None, help="Dataset name (positional alternative to --name)",
    ),
    path_arg: Optional[str] = typer.Argument(
        None, help="Path to dataset file (positional alternative to --path)",
    ),
    name: Optional[str] = typer.Option(None, "--name", "-n", help="Dataset name"),
    path: Optional[str] = typer.Option(
        None, "--path", "-p", help="Path to dataset file"
    ),
    fmt: str = typer.Option(
        "auto", "--format", "-f",
        help="Dataset format: alpaca, sharegpt, chatml, dpo, kto, auto",
    ),
):
    """Record a local dataset under a name in ~/.soup/datasets.json (listed by
    'soup data registry'); data.train in soup.yaml takes the file path, not
    the registered name.

    Accepts both ``--name X --path Y`` and positional ``X Y``.
    """
    from soup_cli.data.formats import VALID_FORMATS
    from soup_cli.utils.registry import register_dataset

    # Resolve positional vs option, with conflict detection
    final_name = name if name is not None else name_arg
    final_path = path if path is not None else path_arg
    if final_name is None or final_path is None:
        console.print(
            "[red]Provide both name and path "
            "(positional `<name> <path>` or `--name --path`).[/]"
        )
        raise typer.Exit(2)
    if name is not None and name_arg is not None and name != name_arg:
        console.print("[red]Conflict: --name and positional name differ.[/]")
        raise typer.Exit(2)
    if path is not None and path_arg is not None and path != path_arg:
        console.print("[red]Conflict: --path and positional path differ.[/]")
        raise typer.Exit(2)

    # Path traversal protection — use os.path.realpath + commonpath
    # (project standard; Windows 8.3 short-name safe).
    import os as _os

    from soup_cli.utils.paths import is_under_cwd

    if not is_under_cwd(final_path):
        console.print(
            "[red]Dataset path must be under the current working directory.[/]"
        )
        raise typer.Exit(1)
    resolved = Path(_os.path.realpath(final_path))
    if not resolved.is_file():
        console.print(
            Text.assemble("Dataset file not found: ", terminal_text(final_path), style="red")
        )
        raise typer.Exit(1)
    if fmt != "auto" and fmt not in VALID_FORMATS:
        supported = ", ".join(sorted(VALID_FORMATS))
        console.print(
            Text.assemble(
                "Unknown format '",
                terminal_text(fmt),
                f"'. Use 'auto' or one of: {supported}.",
                style="red",
            )
        )
        raise typer.Exit(1)

    registry_path = _get_registry_path()

    try:
        register_dataset(final_name, str(resolved), fmt, registry_path=registry_path)
    except ValueError as exc:
        _refuse(exc)
        raise typer.Exit(1)

    console.print(Text.assemble(
        "Registered dataset '", terminal_text(final_name, "bold"), "'", style="green"
    ))
    console.print(Text.assemble("  Path: ", terminal_text(final_path)))
    console.print(Text.assemble("  Format: ", terminal_text(fmt)))


@app.command(name="unregister")
def unregister_data(
    name_arg: Optional[str] = typer.Argument(
        None, help="Dataset name (positional alternative to --name)",
    ),
    name: Optional[str] = typer.Option(
        None, "--name", "-n", help="Dataset name to remove"
    ),
):
    """Remove a dataset from the local registry.

    Accepts both ``--name X`` and positional ``X``.
    """
    from soup_cli.utils.registry import unregister_dataset

    final_name = name if name is not None else name_arg
    if final_name is None:
        console.print(
            "[red]Provide a dataset name "
            "(positional `<name>` or `--name`).[/]"
        )
        raise typer.Exit(2)
    if name is not None and name_arg is not None and name != name_arg:
        console.print("[red]Conflict: --name and positional name differ.[/]")
        raise typer.Exit(2)

    registry_path = _get_registry_path()
    removed = unregister_dataset(final_name, registry_path=registry_path)

    if removed:
        console.print(
            terminal_text(f"Removed dataset '{final_name}' from registry.", "green")
        )
    else:
        _refuse(f"Dataset '{final_name}' not found in registry.")
        raise typer.Exit(1)


@app.command(name="from-traces")
def from_traces_cmd(
    logs: str = typer.Option(
        ..., "--logs",
        help=(
            "Trace source: a JSONL file for langchain/openai, or the directory "
            "`soup serve --trace-log` writes for soup-serve (a single file is "
            "refused)"
        ),
    ),
    format: str = typer.Option(
        ..., "--format", help="Trace format: langchain | openai | soup-serve",
    ),
    signal: str = typer.Option(
        "thumbs_up", "--signal",
        help="Signal to extract pairs from: thumbs_up | regenerations | user_edit",
    ),
    output: str = typer.Option(
        "prefs.jsonl", "--output", "-o",
        help="Output path for preference pairs (JSONL)",
    ),
    judge: bool = typer.Option(
        False, "--judge",
        help="Filter pairs via LLM-as-a-judge confidence (v0.40.3 #33).",
    ),
    judge_provider: str = typer.Option(
        "openai", "--judge-provider",
        help="Judge backend: openai | server | ollama. Used with --judge.",
    ),
    judge_model: str = typer.Option(
        "gpt-4o-mini", "--judge-model",
        help="Judge model id (e.g. 'gpt-4o-mini', 'llama3', 'qwen2.5'). Used with --judge.",
    ),
    judge_api_base: Optional[str] = typer.Option(
        None, "--judge-api-base",
        help="Judge API base URL. SSRF-protected. Used with --judge.",
    ),
    min_confidence: float = typer.Option(
        0.7, "--min-confidence",
        help="Drop pairs with judge-confidence below this threshold (0.0 - 1.0).",
    ),
) -> None:
    """Harvest preference pairs from production traces.

    Prominent reminder: traces may contain sensitive user data; review
    before sharing or uploading to external systems.
    """
    import json as _json

    from rich.markup import escape as _escape
    from rich.panel import Panel

    from soup_cli.data.traces import (
        SUPPORTED_FORMATS,
        SUPPORTED_SIGNALS,
        build_pairs,
        parse_langchain,
        parse_openai,
        parse_soup_serve,
    )
    from soup_cli.utils.paths import is_under_cwd as _under_cwd

    if format not in SUPPORTED_FORMATS:
        console.print(
            f"[red]Unknown format '{for_terminal(format)}'. "
            f"Supported: {', '.join(SUPPORTED_FORMATS)}[/]"
        )
        raise typer.Exit(1)
    if signal not in SUPPORTED_SIGNALS:
        console.print(
            f"[red]Unknown signal '{for_terminal(signal)}'. "
            f"Supported: {', '.join(SUPPORTED_SIGNALS)}[/]"
        )
        raise typer.Exit(1)

    logs_path = Path(logs)
    if not _under_cwd(logs_path):
        console.print(f"[red]--logs '{for_terminal(logs)}' is outside cwd - refusing[/]")
        raise typer.Exit(1)
    if not logs_path.exists():
        console.print(f"[red]--logs not found: {for_terminal(logs)}[/]")
        raise typer.Exit(1)
    if format == "soup-serve" and not logs_path.is_dir():
        # #1530: the soup-serve reader walks a directory of *.jsonl logs (one
        # per `soup serve` session); pointed at a single file it silently read
        # nothing and the run ended in a green "Wrote 0 preference pair(s)",
        # exit 0, and an empty output file a pipeline would train from.
        # Refuse — the smaller of the two fixes the issue proposed — and name
        # the option and the shape the reader expects.
        console.print(
            f"[red]--logs '{_escape(logs)}' is not a directory: --format "
            "soup-serve reads the directory `soup serve --trace-log` writes "
            "(one *.jsonl per session), not a single file. Point --logs at "
            "that directory, or read a single JSONL with --format langchain "
            "or openai.[/]"
        )
        raise typer.Exit(1)

    output_path = Path(output)
    if not _under_cwd(output_path):
        console.print(f"[red]--output '{for_terminal(output)}' is outside cwd - refusing[/]")
        raise typer.Exit(1)
    # The default --output (prefs.jsonl) is also a plausible --logs file.
    refuse_output_over_input([("--logs", logs)], [("--output", output)], console=console)

    console.print(Panel(
        "[yellow]Traces may contain sensitive user data.[/]\n"
        "Review the output before sharing or uploading.",
        title="PII reminder", border_style="yellow",
    ))

    max_trace_lines = 100_000  # matches eval / human-eval caps in the project
    events: list[dict] = []
    if format == "soup-serve":
        trace_iter = parse_soup_serve(str(logs_path))
    else:
        if logs_path.is_file():
            with logs_path.open("r", encoding="utf-8-sig") as fh:
                for line_no, line in enumerate(fh, start=1):
                    if line_no > max_trace_lines:
                        console.print(
                            f"[yellow]--logs exceeds cap of {max_trace_lines} "
                            "lines; truncating.[/]"
                        )
                        break
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        events.append(_json.loads(line))
                    except _json.JSONDecodeError:
                        continue
        if format == "langchain":
            trace_iter = parse_langchain(events)
        else:  # openai
            trace_iter = parse_openai(events)

    trace_list = list(trace_iter)
    pairs = list(build_pairs(trace_list, signal=signal))
    if not pairs and not trace_list:
        # #1530: reading zero traces used to fall straight through to the same
        # green "Wrote 0 preference pair(s)" as a completed harvest. Say so and
        # name the path. The zero-pair EXIT CODE is a design question the
        # maintainer has left open, so it is deliberately unchanged here.
        if format == "soup-serve":
            reason = "the directory holds no readable *.jsonl trace files"
        elif logs_path.is_dir():
            # The file readers never opened anything here, so "no line
            # parsed" would misreport a shape problem as a content problem.
            reason = (
                f"--logs is a directory; --format {format} reads a "
                "single JSONL file"
            )
        else:
            article = "an" if format == "openai" else "a"
            reason = f"no line parsed as {article} {format} record"
        console.print(
            f"[yellow]Read 0 trace(s) from --logs '{_escape(logs)}' as format "
            f"{for_terminal(format)}: {for_terminal(reason)}. The output file will be empty.[/]"
        )
    if not pairs and trace_list:
        # #1440: reading traces that match no pair mode used to print a normal
        # green "Wrote 0 preference pair(s)" and exit 0, so an empty output file
        # read as a completed harvest. Name what was read and what was wanted.
        signals = sorted({t.signal for t in trace_list if t.signal != "none"})
        console.print(
            f"[yellow]Read {len(trace_list)} trace(s) but built no pairs for "
            f"--signal {for_terminal(signal)}. "
            + (
                f"Signals present: {for_terminal(', '.join(signals))}. "
                if signals
                else "No trace carried a signal. "
            )
            # The top-level `signal` is a soup-serve-parser fact. The openai and
            # langchain parsers key on `choices` / `feedback` and never read it,
            # so naming it there would be advice the reader cannot act on.
            + (
                "Check the record shape: `soup ingest` writes a top-level "
                "`signal`, and `feedback.rating` is still read as a fallback.[/]"
                if format == "soup-serve"
                else "Check the record shape against the format's parser.[/]"
            )
        )

    if judge:
        # v0.40.3 (#33 (a)) — LLM-judge confidence filter.
        from soup_cli.data.traces.quality import judge_filter_pairs
        from soup_cli.eval.judge import VALID_PROVIDERS, JudgeDownError, JudgeEvaluator

        # Friendly early validation matches the existing CLI conventions —
        # fall through to the constructor only after the obvious typo is caught.
        if judge_provider not in VALID_PROVIDERS:
            console.print(
                f"[red]--judge-provider '{_escape(judge_provider)}' is invalid. "
                f"Choose: {', '.join(sorted(VALID_PROVIDERS))}[/]"
            )
            raise typer.Exit(1)

        try:
            judge_evaluator = JudgeEvaluator(
                provider=judge_provider,
                model=judge_model,
                api_base=judge_api_base,
            )
        except ValueError as exc:
            console.print(f"[red]--judge config error:[/] {_escape(str(exc))}")
            raise typer.Exit(1) from exc

        # Cost-shock warning: each pair → TWO judge calls (chosen + rejected).
        projected = len(pairs) * 2
        console.print(
            f"[yellow]Judge filter will issue ~{projected} backend calls "
            f"({len(pairs)} pairs × 2). Cost depends on provider and model. "
            f"Use --min-confidence to tune throughput.[/]"
        )

        try:
            filtered, report = judge_filter_pairs(
                pairs, judge=judge_evaluator, min_confidence=min_confidence,
            )
        except JudgeDownError as exc:
            console.print(f"[red]--judge stopped:[/] {for_terminal(exc)}")
            raise typer.Exit(1) from exc
        except (TypeError, ValueError) as exc:
            console.print(f"[red]--judge runtime error:[/] {_escape(str(exc))}")
            raise typer.Exit(1) from exc

        console.print(
            f"[green]Judge filter:[/] kept={report.kept} dropped={report.dropped} "
            f"errors={report.errors} (min_confidence={min_confidence:.2f})"
        )
        pairs = filtered

    with output_path.open("w", encoding="utf-8") as fh:
        for pair in pairs:
            fh.write(_json.dumps(pair.to_jsonl_dict(), ensure_ascii=False) + "\n")

    console.print(
        f"[green]Wrote {len(pairs)} preference pair(s)[/] to "
        f"[cyan]{_escape(str(output_path))}[/]"
    )


@app.command(name="review")
def review_cmd(
    input_file: str = typer.Argument(
        ..., metavar="INPUT", help="Path to preference JSONL (chosen/rejected)",
    ),
    sample: int = typer.Option(
        10, "--sample", "-s",
        help="How many pairs to preview (1-100)",
    ),
) -> None:
    """Preview preference pairs for manual review."""
    import json as _json

    from rich.panel import Panel

    sample = max(1, min(int(sample), 100))
    path = Path(input_file)
    if not path.exists():
        console.print(f"[red]File not found:[/] {for_terminal(input_file)}")
        raise typer.Exit(1)

    shown = 0
    non_objects = SkipTally("lines skipped (JSON values that are not objects)")
    with path.open("r", encoding="utf-8-sig") as fh:
        for line_number, line in enumerate(fh, start=1):
            if shown >= sample:
                break
            line = line.strip()
            if not line:
                continue
            try:
                entry = _json.loads(line)
            except _json.JSONDecodeError:
                continue
            if not isinstance(entry, dict):
                non_objects.add(non_object_row_issue(entry, line_number))
                continue
            prompt = str(entry.get("prompt", ""))
            chosen = str(entry.get("chosen", ""))
            rejected = str(entry.get("rejected", ""))
            console.print(Panel(
                f"[bold cyan]Prompt:[/] {for_terminal(prompt[:400])}\n\n"
                f"[green]Chosen:[/] {for_terminal(chosen[:400])}\n\n"
                f"[red]Rejected:[/] {for_terminal(rejected[:400])}",
                title=f"Pair {shown + 1}",
                border_style="blue",
            ))
            shown += 1

    non_objects.finish()
    if shown == 0:
        console.print("[yellow]No pairs found in file.[/]")


@app.command(name="registry")
def list_registry():
    """List all registered datasets."""
    from soup_cli.utils.registry import load_registry

    registry_path = _get_registry_path()
    registry = load_registry(registry_path)

    if not registry:
        console.print("[yellow]No datasets registered.[/]")
        console.print(
            "[dim]Register with: "
            "soup data register --name my-data --path data.jsonl --format alpaca[/]"
        )
        return

    table = Table(title="Registered Datasets")
    table.add_column("Name", style="bold cyan")
    table.add_column("Path")
    table.add_column("Format")

    for ds_name, ds_info in sorted(registry.items()):
        table.add_row(
            terminal_text(ds_name),
            terminal_text(ds_info.get("path", "")),
            terminal_text(ds_info.get("format", "")),
        )

    console.print(table)


@app.command(name="push")
def push_dataset_cmd(
    input_path: str = typer.Option(
        ...,
        "--input",
        "-i",
        help="Path to local JSONL dataset file",
    ),
    hf_dataset: str = typer.Option(
        ...,
        "--hf-dataset",
        help="HuggingFace dataset repo id (e.g. user/my-dataset)",
    ),
    private: bool = typer.Option(
        False, "--private", help="Make the HF dataset repo private",
    ),
    commit_message: str = typer.Option(
        "Upload dataset with Soup CLI",
        "--message",
        help="Commit message for the dataset upload",
    ),
    hub: str = typer.Option(
        "hf",
        "--hub",
        help=(
            "Target hub: hf (default) / modelscope / modelers. Non-HF hubs "
            "upload via the matching SDK (v0.71.5 #157) — repo_type=dataset, "
            "commit message sanitised to first line + 200 chars."
        ),
    ),
):
    """Upload a local JSONL dataset to a model hub as a dataset repo."""
    from soup_cli.utils.hf import (
        get_hf_api,
        hf_login_command,
        resolve_endpoint,
        resolve_token,
        validate_repo_id,
    )
    from soup_cli.utils.hubs import validate_hub_name
    from soup_cli.utils.paths import is_under_cwd

    try:
        hub_canonical = validate_hub_name(hub)
    except (TypeError, ValueError) as exc:
        _refuse(exc)
        raise typer.Exit(2) from exc

    file_path = Path(input_path)
    if not file_path.exists():
        _refuse(f"Dataset file not found: {file_path}")
        raise typer.Exit(1)
    if not file_path.is_file():
        _refuse(f"Expected a file, got a directory: {file_path}")
        raise typer.Exit(1)
    if not is_under_cwd(file_path):
        console.print(
            "[red]Dataset path must stay under the current working directory.[/]"
        )
        raise typer.Exit(1)

    try:
        validate_repo_id(hf_dataset)
    except ValueError as exc:
        # hub_canonical is one of SUPPORTED_HUBS here.
        console.print(Text.assemble(
            terminal_text(f"Invalid --{hub_canonical}-dataset repo id:", "red"),
            " ",
            terminal_text(exc),
        ))
        raise typer.Exit(1) from exc

    # v0.71.5 #157 — non-HF hubs route through the shared upload_repo adapter.
    # ModelScope / Modelers SDKs upload a folder, so the single JSONL is
    # staged into a temp dir and uploaded as a dataset repo.
    if hub_canonical != "hf":
        _push_dataset_non_hf(
            hub_canonical, hf_dataset, file_path, commit_message
        )
        return

    token = resolve_token()
    if token is None:
        console.print(
            "[red]No HuggingFace token found.[/]\n"
            f"Set HF_TOKEN env var or run: [bold]{hf_login_command()}[/]"
        )
        raise typer.Exit(1)

    try:
        endpoint = resolve_endpoint()
    except ValueError as exc:
        console.print(Text.assemble(("HF_ENDPOINT invalid:", "red"), " ", terminal_text(exc)))
        raise typer.Exit(1) from exc

    try:
        api = get_hf_api(token=token, endpoint=endpoint)
    except ImportError as exc:
        _refuse(exc)
        raise typer.Exit(1) from exc

    # Sanitise commit message to a single short line — prevents multi-line
    # injection into HF commit history.
    safe_commit = (commit_message.splitlines()[0][:200] if commit_message else "")
    try:
        api.create_repo(
            repo_id=hf_dataset, repo_type="dataset",
            private=private, exist_ok=True,
        )
        api.upload_file(
            path_or_fileobj=str(file_path),
            path_in_repo=file_path.name,
            repo_id=hf_dataset,
            repo_type="dataset",
            commit_message=safe_commit,
        )
    except Exception as exc:
        _print_upload_failed(exc)
        raise typer.Exit(1) from exc

    # hf_dataset passed validate_repo_id: [A-Za-z0-9._-] and at most one '/'.
    console.print(Text.assemble(
        ("Uploaded to", "green"),
        " ",
        terminal_text(f"https://huggingface.co/datasets/{hf_dataset}"),
    ))


def _print_upload_failed(exc: Exception) -> None:
    console.print(Text.assemble(("Upload failed:", "red"), " ", terminal_text(exc)))


def _push_dataset_non_hf(
    hub: str, repo_id: str, file_path: Path, commit_message: str
) -> None:
    """Upload a single JSONL to a non-HF hub as a dataset (v0.71.5 #157).

    ``upload_repo`` uploads a folder, so the file is staged into a temp dir
    first. ``upload_repo`` already sanitises the commit message (first line +
    200 chars) and validates the repo id shape.
    """
    import shutil
    import tempfile

    from soup_cli.utils.hubs import upload_repo

    # Stage UNDER cwd — `upload_repo` enforces cwd-containment on folder_path
    # (the system tempdir would be rejected).
    staging = tempfile.mkdtemp(prefix=".soup_dataset_push.", dir=os.getcwd())
    try:
        shutil.copy2(str(file_path), os.path.join(staging, file_path.name))
        try:
            upload_repo(
                hub,
                repo_id,
                folder_path=staging,
                commit_message=commit_message,
                repo_type="dataset",
            )
        except ImportError as exc:
            _refuse(exc)
            raise typer.Exit(1) from exc
        except (TypeError, ValueError) as exc:
            _print_upload_failed(exc)
            raise typer.Exit(1) from exc
        except Exception as exc:  # noqa: BLE001 — surface SDK errors generically
            _print_upload_failed(exc)
            raise typer.Exit(1) from exc
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    # hub is one of SUPPORTED_HUBS and repo_id passed validate_repo_id.
    console.print(Text.assemble(
        ("Uploaded", "green"),
        " ",
        terminal_text(file_path.name),
        terminal_text(f" to {hub} dataset "),
        terminal_text(repo_id, "bold"),
    ))


# --- v0.42.0 Part C / F: AOT preprocess + document ingestion ---------------


def _cache_key_dataset_path(cfg) -> str:
    """Dataset-path input fed to make_preprocess_cache_key (#443 list-aware).

    A list data.train folds data.interleave's strategy/probs into the key
    too, since the same file set under a different mixture must not
    collide on a stale, mis-mixed cache entry. Extracted as its own
    function so it can be exercised directly by
    tests/test_issue443_interleave_wiring.py's enumerating test.
    """
    from soup_cli.utils.data_pipeline import preprocess_dataset_key_input

    return preprocess_dataset_key_input(cfg.data)


def _refuse_row(idx: int, row, reason: str, *, split: str = "Train") -> NoReturn:
    """Stop ``soup data preprocess`` on a chat row it cannot tokenize (#1180).

    Numbers the row from 1, as the live SFT path does (``trainer/sft.py``), among
    the rows that survived loading, and quotes the start of its first message so
    it can be found even where that number is not the file's line. Every part of
    the message comes from the dataset, so it goes through ``for_terminal``: a
    role holding ``\\x1b[2J`` would otherwise clear the user's screen.
    """
    preview = label = ""
    messages = row.get("messages") if isinstance(row, dict) else None
    text = (row.get("text") or row.get("content")) if isinstance(row, dict) else None
    if isinstance(messages, list) and messages and isinstance(messages[0], dict):
        first = messages[0]
        role = str(first.get("role"))[:30]
        label, preview = "first message", f"{role!r}: {str(first.get('content', ''))[:60]!r}"
    elif isinstance(text, str):
        # A pretrain row has raw text, not messages.
        label, preview = "text", f"{text[:60]!r}"
    console.print(
        f"[red]{for_terminal(split)} row {idx + 1} cannot be tokenized:[/] "
        f"{for_terminal(reason)}"
        + (f"\n  {label}: {for_terminal(preview)}" if preview else "")
    )
    console.print(
        "Nothing was written. Fix or remove the row and re-run; the cache must hold "
        "every row the training path would train on."
    )
    raise typer.Exit(1)


def _mask_labels_for_cache_row(
    messages, tokenizer, mask_mode: str, max_length: int, input_ids: list
) -> list:
    """Loss mask for one cached chat row, from the live path's own builders (#1054).

    ``mask_mode`` comes from ``preprocess_mask_mode``, which mirrors
    ``data.sft_format.build_format_row``'s selection — so a cache and the
    equivalent live run mask the same tokens. Every flag that reaches the live
    builder has to be read back out of the mode string here: dropping one caches
    a different mask under a key that says otherwise, which is #1054 again.

    Suffixes are matched with ``in``, not ``endswith`` — with both suffixes
    present the mode is ``responses_only+eot+mask_history``, and ``endswith``
    would silently drop the EOT from every such cache.

    The builders tokenize through ``add_special_tokens=False`` while this path is
    pinned to the rendered template's own tokenization, so their mask is aligned
    back onto ``input_ids`` rather than replacing it (``align_labels_to_ids``).
    """
    from soup_cli.data.loss_mask import (
        align_labels_to_ids,
        build_assistant_only_labels,
        build_per_message_train_labels,
    )

    if mask_mode == "full":
        return list(input_ids)
    if mask_mode == "train_field":
        built = build_per_message_train_labels(
            messages, tokenizer, max_length=max_length
        )
    else:
        built = build_assistant_only_labels(
            messages,
            tokenizer,
            max_length=max_length,
            include_eot="+eot" in mask_mode,
            mask_history="+mask_history" in mask_mode,
        )
    return align_labels_to_ids(
        built["input_ids"], built["labels"], input_ids
    )


@contextmanager
def _preprocess_publish_lock(target: Path) -> Iterator[None]:
    """Serialize commit/rollback across processes; keep the lock inode stable."""
    import errno
    import stat
    from time import sleep

    from soup_cli.utils.paths import open_no_follow

    lock_path = target.with_name(".lock_" + target.name)
    descriptor = open_no_follow(
        lock_path, os.O_CREAT | os.O_RDWR | getattr(os, "O_BINARY", 0),
        check_parent=True, refuse_hardlink=True,
    )
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise ValueError("preprocess publication lock must be a regular file")
        deadline = monotonic() + 30.0
        while True:
            try:
                if os.name == "nt":
                    import msvcrt

                    os.lseek(descriptor, 0, os.SEEK_SET)
                    msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as exc:
                if exc.errno not in (errno.EACCES, errno.EAGAIN):
                    raise
                if monotonic() >= deadline:
                    raise TimeoutError("preprocess cache publication is busy; retry") from exc
                sleep(0.02)
        yield
    finally:
        # Closing releases either OS lock. Unlinking would let waiters lock different inodes.
        os.close(descriptor)


def _publish_preprocess_cache(
    dataset: Any, target: Path, metadata: dict, *, overwrite: bool,
) -> bool:
    """Publish complete Arrow/metadata, restoring the previous directory on install failure."""
    import shutil
    import tempfile

    from soup_cli.utils.paths import enforce_under_cwd_and_no_symlink
    from soup_cli.utils.preprocess_arrow import PreparedDatasetDict, validate_staged_arrow

    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".tmp_" + target.name + ".", dir=target.parent))
    try:
        dataset.save_to_disk(str(staging))
        metadata_path = staging / "metadata.json"
        with open(metadata_path, "w", encoding="utf-8") as handle:
            json.dump(metadata, handle, indent=2)
        with open(metadata_path, encoding="utf-8") as handle:
            if json.load(handle) != metadata:
                raise ValueError("preprocess staged metadata does not match")
        if isinstance(dataset, PreparedDatasetDict):
            validate_staged_arrow(
                staging, metadata["row_count"], dataset.features, dataset.split_counts,
            )
        else:
            validate_staged_arrow(staging, metadata["row_count"], dataset.features)

        with _preprocess_publish_lock(target):
            enforce_under_cwd_and_no_symlink(str(target), "preprocess target")
            if target.exists() and not target.is_dir():
                raise ValueError("preprocess target must be a directory")
            if target.exists() and not overwrite:
                console.print(
                    f"[yellow]Target already exists:[/] {for_terminal(target)}\n"
                    "[dim]Re-run with --yes to overwrite.[/]"
                )
                return False
            backup = None
            if target.exists():
                backup = Path(tempfile.mkdtemp(
                    prefix=".backup_" + target.name + ".", dir=target.parent,
                ))
                backup.rmdir()
                os.replace(str(target), str(backup))
            try:
                os.replace(str(staging), str(target))
            except BaseException:
                if backup is not None:
                    try:
                        os.replace(str(backup), str(target))
                    except OSError:
                        console.print(
                            "[red]Could not restore the previous cache; it is retained at[/] "
                            f"{for_terminal(backup)}", soft_wrap=True,
                        )
                        raise
                raise
            if backup is not None:
                try:
                    shutil.rmtree(backup)
                except OSError:
                    console.print(
                        "[yellow]New cache is complete; could not remove previous cache at[/] "
                        f"{for_terminal(backup)}", soft_wrap=True,
                    )
        return True
    finally:
        shutil.rmtree(staging, ignore_errors=True)


_MAX_PREPROCESS_ROWS = 10_000_000


def _tokenize_cache_rows(
    raw_rows, tokenizer, mask_mode, max_length, is_pretrain, tokenizer_name, *, split_label="Train",
):
    # #876: measured once, not per row -- how many leading BOS the tokenizer's
    # post-processor prepends, so the chat path can keep only the template's own.
    bos_added_by_post_processor = None
    if not is_pretrain:
        from soup_cli.data.loss_mask import post_processor_leading_bos_count

        bos_added_by_post_processor = post_processor_leading_bos_count(tokenizer)

    if not is_pretrain and not getattr(tokenizer, "chat_template", None):
        # #1180 review: a whole-dataset problem, reported once rather than blamed
        # on the first row -- removing a row cannot fix it.
        console.print(
            f"[red]The tokenizer for {for_terminal(tokenizer_name)} has no chat_template,[/] "
            "so no chat row can be rendered. Set data.chat_template, or use a base "
            "whose tokenizer ships one. Nothing was written."
        )
        raise typer.Exit(1)

    for idx, row in enumerate(raw_rows):
        if idx >= _MAX_PREPROCESS_ROWS:
            console.print(
                f"[yellow]Reached row cap {_MAX_PREPROCESS_ROWS}, truncating.[/]"
            )
            break
        if is_pretrain:
            # Pretrain uses raw text.
            text = ""
            if isinstance(row, dict):
                text = row.get("text") or row.get("content") or ""
            if not isinstance(text, str):
                continue
            if not text:
                continue
        else:
            # #1180: a chat row that cannot be rendered stops the command, as the
            # live training path stops on it. Skipping it wrote a smaller dataset
            # than the one configured, exited 0, and the cached run trained on it.
            messages = row.get("messages") if isinstance(row, dict) else None
            if not messages:
                _refuse_row(idx, row, "it has no messages", split=split_label)
            try:
                text = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=False
                )
            except Exception as exc:  # noqa: BLE001 — tokenizer template errors vary
                _refuse_row(idx, row, f"{type(exc).__name__}: {exc}", split=split_label)
            if not isinstance(text, str) or not text:
                _refuse_row(
                    idx, row, "the chat template rendered it as empty text", split=split_label,
                )
        try:
            tokens = tokenizer(
                text,
                max_length=max_length,
                truncation=True,
                padding=False,
                return_attention_mask=True,
                # Tokenise exactly as ``main`` (add_special_tokens defaults to
                # True). This keeps ``main``'s truncation reservation — a
                # truncated row still ends on the post-processor's EOS — and the
                # post-processor BOS/EOS. #785 removed the one doubled leading BOS
                # here; #791 then applies TRL's training EOS rule below, both only
                # for the chat path.
            )
        except Exception as exc:  # noqa: BLE001 — tokenizer errors vary
            # Pretrain too (#1182 review, round 3): live pretraining stops on a row
            # the tokenizer rejects -- TRL's map has no per-row skip -- so skipping
            # it here cached fewer rows than the live run trains on.
            _refuse_row(idx, row, f"{type(exc).__name__}: {exc}", split=split_label)
        input_ids = tokens["input_ids"]
        attention_mask = tokens.get("attention_mask", [1] * len(input_ids))
        if not is_pretrain:
            # #785/#788/#876: add_special_tokens=True prepends the post-processor's
            # BOS, which the live path (add_special_tokens=False) never trains on.
            # Keep only the BOS the template itself renders: one for a
            # ``{{ bos_token }}`` template (#785's doubled case), zero for a
            # ``data.chat_template`` preset (#876). Pretrain feeds raw document
            # text with no template, so it keeps ``main``'s encoding untouched.
            from soup_cli.data.loss_mask import (
                append_training_eos,
                strip_post_processor_leading_bos,
            )

            # Decide "was this row truncated" BEFORE removing a BOS. Afterwards a
            # row cut to the budget reads as one token short of it, and the EOS
            # check below would hand it a stop token the live path (append, then
            # truncate) does not have. Only the exact-fit length is ambiguous, so
            # only that row is re-measured without truncation.
            truncated = False
            if len(input_ids) >= max_length:
                try:
                    full = tokenizer(text, truncation=False, verbose=False)
                    truncated = len(full["input_ids"]) > max_length
                except Exception:  # noqa: BLE001 — tokenizer errors vary
                    truncated = True
            input_ids, attention_mask = strip_post_processor_leading_bos(
                tokenizer, input_ids, attention_mask, bos_added_by_post_processor
            )
            # #791: the live training path appends ``eos_token`` (TRL 0.29.1's
            # ``add_eos``, ``sft_trainer.py:1026-1038``) to every chat row that
            # does not already end on it, before tokenizing. This cache path
            # tokenizes directly, so on a template that renders no EOS and a
            # tokenizer whose post-processor appends none (Qwen-shaped) the cached
            # row carried zero stop tokens while the live path trained on one —
            # run-on generation, and silent (the loss curve looks normal and
            # ``soup data doctor`` renders the live path, not the cache). Reproduce
            # the rule in token space so the cache trains on the same EOS count.
            # Only when the row is under the length budget: a row that filled
            # ``max_length`` was truncated, and the live path (append-then-truncate)
            # keeps no trailing EOS there either, so matching it means not pushing
            # the row past the budget.
            if not truncated and len(input_ids) < max_length:
                with_eos = append_training_eos(tokenizer, input_ids)
                if len(with_eos) != len(input_ids):
                    input_ids = with_eos
                    attention_mask = attention_mask + [1]
            # #1054: without a ``labels`` column TRL's collator falls back to
            # ``labels = input_ids`` and the cached run trains on the prompt
            # too, silently diverging from the equivalent live chatml run. Build
            # the mask with the very helpers the live path uses, then align it
            # onto this path's ids, which are left exactly as the tokenization
            # above produced them — only ``labels`` is new here.
            labels = _mask_labels_for_cache_row(
                messages, tokenizer, mask_mode, max_length, input_ids
            )
        else:
            # Pretrain trains on every token by design — no masking.
            labels = list(input_ids)
        yield {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
        }



@app.command(name="preprocess")
def preprocess_dataset(
    config_path: str = typer.Argument(
        ..., help="Path to soup.yaml — uses data.train + tokenizer + max_length"
    ),
    output_dir: str = typer.Option(
        "./.soup-tokenized", "--output", "-o",
        help="Cache directory under cwd",
    ),
    yes: bool = typer.Option(False, "--yes", help="Skip confirmation prompt"),
) -> None:
    """AOT-tokenize a dataset and cache to disk for reuse across runs.

    v0.53.7 #86: live tokenize loop. Lazy-imports ``transformers``/``datasets``,
    iterates ``data.train``, renders each row through chat template (or raw
    text for pretrain), tokenizes with ``max_length=data.max_length`` +
    ``truncation=True``, writes Arrow shards under
    ``<output>/<cache_key>/`` in the existing saved-dataset format. Writes
    ``metadata.json`` with cache_key + row_count + tokenizer_name + max_length.

    Rows capped at 10M to defend against pathological dataset sizes.
    """
    from soup_cli.config.loader import load_config
    from soup_cli.data.chat_templates import resolve_chat_template
    from soup_cli.utils.data_pipeline import (
        make_preprocess_cache_key,
        preprocess_mask_mode,
    )
    from soup_cli.utils.paths import is_under_cwd

    cfg_real = os.path.realpath(config_path)
    if not is_under_cwd(cfg_real):
        console.print(
            f"[red]--config must stay under cwd[/] (got {for_terminal(repr(config_path))})"
        )
        raise typer.Exit(1)
    if not Path(cfg_real).is_file():
        console.print(f"[red]Config not found:[/] {for_terminal(config_path)}")
        raise typer.Exit(1)

    cfg = load_config(cfg_real)
    out_real = os.path.realpath(output_dir)
    if not is_under_cwd(out_real):
        console.print(
            f"[red]--output must stay under cwd[/] (got {for_terminal(repr(output_dir))})"
        )
        raise typer.Exit(1)

    dataset_path = _cache_key_dataset_path(cfg)
    # #1067: render with data.chat_template, as the live path does, and key on it.
    try:
        chat_template = resolve_chat_template(cfg.data.chat_template)
    except KeyError as exc:
        console.print(f"[red]Invalid data.chat_template:[/] {for_terminal(exc.args[0])}")
        raise typer.Exit(1) from exc
    train_display = (
        ", ".join(cfg.data.train) if isinstance(cfg.data.train, list) else cfg.data.train
    )
    mask_mode = preprocess_mask_mode(cfg.data, getattr(cfg, "training", None))
    cache_key = make_preprocess_cache_key(
        dataset_path=dataset_path,
        tokenizer_name=cfg.base,
        max_length=cfg.data.max_length,
        format_name=cfg.data.format,
        chat_template=chat_template,
        mask_mode=mask_mode,
        task=cfg.task,
    )
    target = Path(out_real) / cache_key
    console.print(f"[cyan]Dataset:[/] {for_terminal(train_display)}")
    console.print(f"[cyan]Tokenizer:[/] {for_terminal(cfg.base)}")
    console.print(f"[cyan]max_length:[/] {cfg.data.max_length}")
    console.print(f"[cyan]Loss mask:[/] {mask_mode}")
    console.print(f"[cyan]Cache key:[/] {cache_key}")
    console.print(f"[cyan]Target:[/] {for_terminal(target)}")

    if target.exists() and not yes:
        console.print(
            f"[yellow]Target already exists:[/] {for_terminal(target)}\n"
            "[dim]Re-run with --yes to overwrite.[/]"
        )
        raise typer.Exit(0)

    # Lazy imports — defer heavy deps until the actual tokenize loop runs.
    try:
        from transformers import AutoTokenizer
    except ImportError:
        console.print(
            "[red]transformers not installed.[/] Run: pip install transformers"
        )
        raise typer.Exit(1) from None
    try:
        import datasets  # noqa: F401 -- actionable dependency error before preprocessing
    except ImportError:
        console.print(
            "[red]datasets not installed.[/] Run: pip install datasets"
        )
        raise typer.Exit(1) from None
    from contextlib import ExitStack
    from tempfile import TemporaryDirectory

    from soup_cli.data.preprocess import preprocessing_rows
    from soup_cli.utils.preprocess_arrow import PreparedDataset, PreparedDatasetDict

    tokenizer = AutoTokenizer.from_pretrained(
        cfg.base, trust_remote_code=False
    )
    if chat_template is not None:
        tokenizer.chat_template = chat_template

    with TemporaryDirectory(prefix="soup-preprocess-arrow-") as folder, ExitStack() as stack:
        try:
            dataset = stack.enter_context(preprocessing_rows(cfg.data, cfg.task))
        except (TypeError, ValueError, FileNotFoundError) as exc:
            console.print(f"[red]Failed to load dataset:[/] {for_terminal(exc)}")
            raise typer.Exit(1) from exc
        max_length = int(cfg.data.max_length)
        raw_rows = dataset.get("train", []) if isinstance(dataset, dict) else []
        val_split_ratio = getattr(cfg.data, "val_split", 0) or 0
        has_val_split = (
            isinstance(dataset, dict) and "val" in dataset
            and isinstance(val_split_ratio, (int, float))
            and not isinstance(val_split_ratio, bool) and val_split_ratio > 0
        )
        train_folder = Path(folder) / "train" if has_val_split else Path(folder)
        train_folder.mkdir(exist_ok=True)
        train_ds = PreparedDataset(_tokenize_cache_rows(
            raw_rows, tokenizer, mask_mode, max_length, cfg.task == "pretrain", cfg.base,
        ), train_folder)
        row_count = train_ds.num_rows
        if not row_count:
            console.print(
                "[red]No rows tokenized.[/] Check data.format and tokenizer chat_template."
            )
            raise typer.Exit(1)
        ds: PreparedDataset | PreparedDatasetDict = train_ds
        if has_val_split:
            val_folder = Path(folder) / "val"
            val_folder.mkdir()
            val_ds = PreparedDataset(_tokenize_cache_rows(
                dataset["val"], tokenizer, mask_mode, max_length, cfg.task == "pretrain",
                cfg.base, split_label="Val",
            ), val_folder)
            ds = PreparedDatasetDict({"train": train_ds, "val": val_ds})
        from soup_cli import __version__ as _soup_version
        from soup_cli.utils.data_pipeline import _PREPROCESS_TOKENIZE_SCHEMA

        metadata = {
            "cache_key": cache_key,
            "row_count": row_count,
            "tokenizer_name": cfg.base,
            "max_length": max_length,
            "format": cfg.data.format,
            "chat_template": cfg.data.chat_template,
            "mask_mode": mask_mode,
            "task": cfg.task,
            # #1272: what the gate needs to say why a cache is refused -- the key
            # generation, and the row-set inputs so it can name the fields that differ.
            "key_schema": _PREPROCESS_TOKENIZE_SCHEMA,
            "dataset_key": json.loads(dataset_path),
            "soup_version": _soup_version,
        }
        if not _publish_preprocess_cache(ds, target, metadata, overwrite=yes):
            raise typer.Exit(0)

    if has_val_split:
        console.print(
            f"[green]Wrote {row_count} train + {val_ds.num_rows} val "
            f"tokenized rows to[/] {for_terminal(target)}"
        )
    else:
        console.print(
            f"[green]Wrote {row_count} tokenized rows to[/] {for_terminal(target)}"
        )
    console.print(
        f"[dim]Set data.tokenized_path={for_terminal(target)} + data.format=pre_tokenized "
        "in your soup.yaml to short-circuit tokenization on subsequent runs.[/]"
    )


@app.command(name="ingest")
def ingest_document(
    file: str = typer.Argument(..., help="PDF / DOCX / MD / TXT file"),
    output: str = typer.Option(
        "./ingested.jsonl", "--output", "-o", help="Output JSONL path"
    ),
) -> None:
    """Ingest a document into JSONL with one row per page / heading.

    Lazy-imports the per-format extractor so missing optional deps don't
    break the rest of `soup data --help`.
    Install PDF/DOCX readers with `pip install "soup-cli\\[documents]"`.

    Supported formats:
    - .pdf  → pypdf (documents extra)
    - .docx → python-docx (documents extra)
    - .md   → built-in heading splitter
    - .txt  → built-in
    """
    import stat

    from soup_cli.utils.data_pipeline import detect_ingest_format
    from soup_cli.utils.paths import is_under_cwd

    # Reject symlinks at the input path (TOCTOU defence — mirrors v0.33.0 #22
    # prune_checkpoints policy).
    try:
        lst = os.lstat(file)
    except OSError as exc:
        console.print(f"[red]File not found:[/] {for_terminal(file)}")
        raise typer.Exit(1) from exc
    if stat.S_ISLNK(lst.st_mode):
        console.print(
            f"[red]Input file must not be a symlink[/] (got {for_terminal(repr(file))})"
        )
        raise typer.Exit(1)

    in_real = os.path.realpath(file)
    if not is_under_cwd(in_real):
        console.print(f"[red]Input must stay under cwd[/] (got {for_terminal(repr(file))})")
        raise typer.Exit(1)
    if not Path(in_real).is_file():
        console.print(f"[red]File not found:[/] {for_terminal(file)}")
        raise typer.Exit(1)

    out_real = os.path.realpath(output)
    if not is_under_cwd(out_real):
        console.print("[red]--output must stay under cwd[/]")
        raise typer.Exit(1)

    refuse_output_over_input([("the input", file)], [("--output", output)], console=console)

    try:
        kind = detect_ingest_format(file)
    except ValueError as exc:
        console.print(f"[red]{for_terminal(exc)}[/]")
        raise typer.Exit(1) from exc

    rows: list[dict] = []
    if kind == "txt":
        with open(in_real, encoding="utf-8") as f:
            text = f.read()
        rows.append({"text": text, "source": Path(in_real).name})
    elif kind == "markdown":
        # v0.53.7 #88 — heading-aware split. One row per ATX heading section
        # (``^#{1,6}\s``); preamble before the first heading is emitted as a
        # row with ``section=None`` + ``level=None``. Closes the v0.42.0 #88
        # known limitation.
        from soup_cli.utils.data_pipeline import split_markdown_by_headings

        with open(in_real, encoding="utf-8") as f:
            text = f.read()
        sections = split_markdown_by_headings(text)
        if not sections:
            # Empty markdown file — keep parity with v0.42.0 single-row shape.
            rows.append(
                {
                    "text": "",
                    "section": None,
                    "level": None,
                    "source": Path(in_real).name,
                }
            )
        else:
            for sec in sections:
                rows.append(
                    {
                        "text": sec["text"],
                        "section": sec["section"],
                        "level": sec["level"],
                        "source": Path(in_real).name,
                    }
                )
    elif kind == "pdf":
        try:
            from pypdf import PdfReader
        except ImportError:
            console.print(
                r'[red]pypdf not installed.[/] Run: pip install "soup-cli\[documents]"'
            )
            raise typer.Exit(1) from None
        reader = PdfReader(in_real)
        for index, page in enumerate(reader.pages):
            rows.append({
                "text": page.extract_text() or "",
                "source": Path(in_real).name,
                "page": index,
            })
    elif kind == "docx":
        try:
            from docx import Document
        except ImportError:
            console.print(
                r'[red]python-docx not installed.[/] Run: pip install "soup-cli\[documents]"'
            )
            raise typer.Exit(1) from None
        doc = Document(in_real)
        for index, para in enumerate(doc.paragraphs):
            text = para.text.strip()
            if text:
                rows.append({
                    "text": text,
                    "source": Path(in_real).name,
                    "para": index,
                })
    else:
        console.print(f"[red]Unhandled ingest kind:[/] {kind}")
        raise typer.Exit(1)

    Path(out_real).parent.mkdir(parents=True, exist_ok=True)
    with open(out_real, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    console.print(f"[green]Wrote {len(rows)} rows to[/] {for_terminal(output)}")


@app.command(name="demo")
def demo_bundle(
    name: str = typer.Argument(
        None,
        help="Bundle name (alpaca_demo / sharegpt_demo / dpo_demo / grpo_demo). "
        "Omit to list available bundles.",
    ),
    output: str = typer.Option(
        None,
        "--output",
        "-o",
        help="Destination JSONL path (defaults to ./<name>.jsonl).",
    ),
) -> None:
    """List or copy a bundled demo dataset (v0.43.0).

    `soup data demo` lists available bundles. `soup data demo <name>` copies
    the JSONL fixture to the current directory. Bundles are version-locked
    JSONL fixtures shipped under `examples/data/`.
    """
    from rich.markup import escape as _esc
    from rich.table import Table

    from soup_cli.utils.demo_bundles import (
        copy_bundle_to,
        get_bundle,
        list_bundles,
    )

    if name is None:
        table = Table(title="Available demo bundles", show_lines=False)
        table.add_column("Name", style="cyan")
        table.add_column("Format", style="green")
        table.add_column("Description")
        for bundle in list_bundles():
            table.add_row(bundle.name, bundle.format, bundle.description)
        console.print(table)
        console.print(
            "[dim]Run: soup data demo <name> --output <path>[/]"
        )
        return

    try:
        bundle = get_bundle(name)
    except ValueError as exc:
        console.print(f"[red]{_esc(str(exc))}[/]")
        raise typer.Exit(2) from exc

    target = output or f"./{bundle.name}.jsonl"
    try:
        written = copy_bundle_to(bundle.name, target)
    except FileExistsError as exc:
        console.print(f"[red]{_esc(str(exc))}[/]")
        raise typer.Exit(1) from exc
    except (ValueError, FileNotFoundError) as exc:
        console.print(f"[red]{_esc(str(exc))}[/]")
        raise typer.Exit(1) from exc
    console.print(
        f"[green]Copied bundle '{for_terminal(bundle.name)}' to[/] {_esc(written)}"
    )


@app.command(name="recipe")
def recipe(
    path: str = typer.Argument(..., help="Path to recipe.yaml under cwd"),
    execute: bool = typer.Option(
        False,
        "--execute",
        help=(
            "Run the validated DAG end-to-end (v0.53.7 #106 — live per-node "
            "execution: seed / llm_text / code / judge / validator / sampler)."
        ),
    ),
    output: Optional[str] = typer.Option(
        None,
        "--output",
        "-o",
        help="Output dir for sampler node (required with --execute).",
    ),
    provider: Optional[str] = typer.Option(
        None,
        "--provider",
        help="LLM provider for llm_text/judge nodes: ollama, anthropic, or vllm.",
    ),
    model: Optional[str] = typer.Option(
        None,
        "--model",
        help="Provider model name (defaults to llama3.1).",
    ),
    base_url: Optional[str] = typer.Option(
        None,
        "--base-url",
        help="Provider base URL (Ollama/vLLM; defaults to loopback).",
    ),
    offline: bool = typer.Option(
        False,
        "--offline",
        help="Explicitly allow placeholder generation and accept-all judging.",
    ),
) -> None:
    """Validate a Data Recipe DAG and optionally execute every node."""
    from rich.markup import escape as _escape

    from soup_cli.utils.recipe_dag import load_recipe_yaml

    if execute and output is not None:
        refuse_output_over_input([("the input", path)], [("--output", output)], console=console)
    try:
        dag = load_recipe_yaml(path)
    except FileNotFoundError as exc:
        console.print(f"[red]Recipe not found: {_escape(str(exc))}[/]")
        raise typer.Exit(1) from exc
    except (TypeError, ValueError) as exc:
        console.print(f"[red]Invalid recipe: {_escape(str(exc))}[/]")
        raise typer.Exit(2) from exc

    console.print(
        f"[green]Recipe validated.[/] {len(dag.nodes)} node(s), "
        f"{len(dag.edges)} edge(s)."
    )
    console.print(
        "Topological order: "
        + ", ".join(_escape(name) for name in dag.topo_order)
    )

    if execute:
        # `is None` guard — empty-string `--output ""` is a distinct
        # operator error that should NOT be silently mapped to "missing"
        # (matches v0.40.6 project policy on `is None` over falsy).
        if output is None:
            console.print(
                "[red]--execute requires --output <dir>[/]"
            )
            raise typer.Exit(2)
        # Defence-in-depth: enforce cwd containment at the CLI boundary
        # BEFORE handing off to run_recipe. Today run_recipe is a stub,
        # so this only protects against future v0.53.7 live-runner bugs —
        # the docstring contract on run_recipe.output_dir says
        # cwd-contained, and we never want the live runner to be the
        # first/only enforcement point.
        from soup_cli.utils.paths import is_under_cwd
        from soup_cli.utils.recipe_run import _recipe_write_paths, run_recipe

        if not output or not is_under_cwd(output):
            console.print(
                "[red]--output must be a non-empty path under the current directory[/]"
            )
            raise typer.Exit(2)

        inputs = [("the input", path)] + [
            (f"seed {node.name}.path", node.config["path"])
            for node in dag.nodes
            if node.kind == "seed" and isinstance(node.config.get("path"), str)
        ]
        refuse_output_over_input(
            inputs,
            [("--output", target) for target in _recipe_write_paths(dag, output)],
            console=console,
        )

        if provider is not None and offline:
            console.print("[red]--provider and --offline cannot be used together.[/]")
            raise typer.Exit(2)
        if provider is None and (model is not None or base_url is not None):
            console.print("[red]--model and --base-url require --provider.[/]")
            raise typer.Exit(2)
        if provider is not None:
            from soup_cli.utils.data_forge import JUDGE_PROVIDERS

            provider = provider.strip().lower()
            if provider not in JUDGE_PROVIDERS:
                options = ", ".join(sorted(JUDGE_PROVIDERS))
                console.print(
                    f"[red]Unknown --provider '{_escape(provider)}'; choose: {options}.[/]"
                )
                raise typer.Exit(2)
        has_llm_nodes = any(node.kind in {"llm_text", "judge"} for node in dag.nodes)
        if has_llm_nodes and provider is None and not offline:
            console.print(
                "[red]This recipe contains llm_text or judge nodes. Pass --provider "
                "<ollama|anthropic|vllm>, or explicitly opt in to placeholder output "
                "with --offline.[/]"
            )
            raise typer.Exit(2)
        if offline and has_llm_nodes:
            console.print(
                "[yellow]Offline recipe mode: llm_text writes placeholder text and judge "
                "accepts every row.[/]"
            )

        # v0.53.7 #106: live runner. Per-node handlers + checkpoint + resume
        # land here; ``NotImplementedError`` is no longer raised on the live
        # surface but we keep the catch for defence-in-depth (a future schema
        # change might re-introduce a stub for an unknown node kind).
        try:
            result = run_recipe(
                dag,
                output_dir=output,
                judge_provider=provider,
                judge_model=model,
                judge_base_url=base_url,
                offline=offline,
            )
        except NotImplementedError as exc:
            console.print(f"[yellow]{_escape(str(exc))}[/]")
            raise typer.Exit(2) from exc
        except (TypeError, ValueError) as exc:
            console.print(f"[red]Recipe failed: {_escape(str(exc))}[/]")
            raise typer.Exit(1) from exc
        provider_calls = result.get("provider_call_count", 0)
        provider_failures = result.get("provider_failure_count", 0)
        provider_summary = ""
        if isinstance(provider_calls, int) and provider_calls:
            call_label = "call" if provider_calls == 1 else "calls"
            failure_label = "failure" if provider_failures == 1 else "failures"
            provider_summary = (
                f" {provider_calls} provider {call_label}, "
                f"{provider_failures} {failure_label}."
            )
        console.print(
            f"[green]Recipe executed.[/] "
            f"{len(result.get('completed_nodes', ()))} node(s) completed."
            f"{provider_summary}"
        )
        return

    console.print(
        "[dim]Re-run with --execute --output <dir> to run the DAG.[/]"
    )


# v0.69.0 Part C — Magpie synthetic data generator.
@app.command(name="gen-magpie")
def gen_magpie(
    base: str = typer.Option(..., "--base", help="Aligned chat-tuned base model id"),
    provider: str = typer.Option(..., "--provider", help="ollama | anthropic | vllm"),
    target: int = typer.Option(..., "--target", help="Target row count [1, 1_000_000]"),
    output: str = typer.Option(
        "", "--output", "-o", help="Output JSONL path (required unless --plan-only)"
    ),
    base_url: str = typer.Option(
        "", "--base-url", help="Provider base URL (ollama/vllm; defaults to loopback)"
    ),
    max_tokens: int = typer.Option(
        512, "--max-tokens", help="Max tokens per generation [1, 16384]"
    ),
    quality_filter: bool = typer.Option(
        True,
        "--quality-filter/--no-quality-filter",
        help="Apply non-empty + educational heuristics (not a toxicity classifier)",
    ),
    plan_only: bool = typer.Option(
        False, "--plan-only", help="Validate + print plan; do not generate."
    ),
) -> None:
    """Generate synthetic data from a chat-template prefix.

    Feeds the chat-template prefix only to ``--base`` and harvests user-side
    turns via ``--provider`` (ollama / vllm raw completion). With ``--plan-only``
    only the resolved plan is printed.
    """
    from rich.markup import escape as _escape
    from rich.panel import Panel

    from soup_cli.utils.data_forge import ForgeJudgeStats
    from soup_cli.utils.magpie import (
        MagpieProviderError,
        build_magpie_config,
        magpie_failure_summary,
        run_magpie,
    )

    try:
        cfg = build_magpie_config(
            base=base,
            provider=provider,
            target=target,
            quality_filter=quality_filter,
        )
    except (TypeError, ValueError) as exc:
        console.print(f"[red]{_escape(str(exc))}[/]")
        raise typer.Exit(2) from exc

    console.print(
        Panel(
            f"Base model:     [bold]{_escape(cfg.base_model)}[/]\n"
            f"Provider:       [bold]{_escape(cfg.provider)}[/]\n"
            f"Target rows:    [bold]{cfg.target_rows}[/]\n"
            f"Quality filter: [bold]{for_terminal(cfg.quality_filter)}[/]",
            title="soup data gen-magpie — plan",
        )
    )

    if plan_only:
        return

    if not output:
        console.print("[red]--output is required unless --plan-only is set.[/]")
        raise typer.Exit(2)

    stats = ForgeJudgeStats()
    try:
        result = run_magpie(
            cfg,
            output_path=output,
            base_url=base_url or None,
            max_tokens=max_tokens,
            stats=stats,
        )
    except MagpieProviderError as exc:
        console.print(f"[red]{for_terminal(exc)}[/]")
        raise typer.Exit(1) from exc
    except (TypeError, ValueError, ImportError) as exc:
        console.print(f"[red]{_escape(str(exc))}[/]")
        raise typer.Exit(2) from exc

    console.print(
        Panel(
            f"Rows kept:    [bold]{result.rows_kept}[/]\n"
            f"Filtered:     [bold]{result.rows_filtered}[/]\n"
            f"Duplicates:   [bold]{result.duplicates}[/]\n"
            f"Attempts:     [bold]{result.attempts}[/]\n"
            f"Output:       [bold]{_escape(os.path.relpath(result.output_path))}[/]",
            title="soup data gen-magpie — done",
        )
    )
    if stats.failures:
        console.print(
            "[yellow]Warning:[/] "
            + for_terminal(magpie_failure_summary(stats, cfg.provider, base_url or None))
        )
    if result.rows_kept == 0:
        console.print(
            "[yellow]Warning:[/] 0 rows generated — is the provider reachable "
            "and the model pulled?"
        )


# v0.71.31 — Best-of-N rejection sampling (local/provider sampling + judge).
_BON_MAX_PROMPTS = 100_000
_BON_MAX_JSONL_BYTES = 100 * 1024 * 1024  # 100 MiB
_BON_PROVIDER_SAMPLERS = ("ollama", "vllm")


def _load_bon_model(
    base: str, device: str, trust: bool, revision: Optional[str] = None
):
    """Seam: load ``(model, tokenizer)`` for best-of-n (patched in tests)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    load_kwargs: dict[str, object] = {"trust_remote_code": trust}
    if revision:
        load_kwargs["revision"] = revision
    tok = AutoTokenizer.from_pretrained(base, **load_kwargs)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dev_map = "cpu" if device == "cpu" else "auto"
    model = AutoModelForCausalLM.from_pretrained(
        base, device_map=dev_map, **load_kwargs
    )
    return model, tok


def _prompt_text_or_none(row: dict) -> str | None:
    """Extract one usable prompt without exposing row contents."""
    text = None
    if isinstance(row.get("prompt"), str):
        text = row["prompt"]
    elif isinstance(row.get("instruction"), str):
        text = row["instruction"]
    elif isinstance(row.get("messages"), list):
        users = [
            message.get("content")
            for message in row["messages"]
            if isinstance(message, dict) and message.get("role") == "user"
        ]
        if users and isinstance(users[-1], str):
            text = users[-1]
    if text is None or not text.strip():
        return None
    return text


def _bon_prompt_text(row: dict, line_number: int) -> str:
    """Extract one strict Best-of-N prompt with a private, line-numbered error."""
    text = _prompt_text_or_none(row)
    if text is None:
        raise ValueError(
            f"prompt JSONL line {line_number} has no non-empty prompt, "
            "instruction, or user message"
        )
    return text


def _bon_load_prompt_records(path: str) -> list[tuple[str, int]]:
    """Read prompt JSONL strictly as ``(text, source_line)`` records."""
    from soup_cli.utils.paths import enforce_under_cwd_and_no_symlink

    enforce_under_cwd_and_no_symlink(path, "--prompts path")
    real = os.path.realpath(path)
    if not os.path.isfile(real):
        raise FileNotFoundError(path)
    if os.path.getsize(real) > _BON_MAX_JSONL_BYTES:
        raise ValueError(f"--prompts file exceeds {_BON_MAX_JSONL_BYTES} bytes")
    prompts: list[tuple[str, int]] = []
    with open(real, "r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            if len(prompts) >= _BON_MAX_PROMPTS:
                raise ValueError(f"--prompts file exceeds {_BON_MAX_PROMPTS} rows")
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"prompt JSONL line {line_number} is not valid JSON"
                ) from exc
            if not isinstance(row, dict):
                raise ValueError(f"prompt JSONL line {line_number} must be a JSON object")
            prompts.append((_bon_prompt_text(row, line_number), line_number))
    return prompts


def _evolve_load_prompts(path: str) -> list[str]:
    """Read evolve seeds while preserving its historical skip-invalid policy."""
    from soup_cli.utils.paths import enforce_under_cwd_and_no_symlink

    enforce_under_cwd_and_no_symlink(path, "--input path")
    real = os.path.realpath(path)
    if not os.path.isfile(real):
        raise FileNotFoundError(path)
    if os.path.getsize(real) > _BON_MAX_JSONL_BYTES:
        raise ValueError(f"--input file exceeds {_BON_MAX_JSONL_BYTES} bytes")
    prompts: list[str] = []
    with open(real, "r", encoding="utf-8-sig") as handle:
        for raw_line in handle:
            stripped = raw_line.strip()
            if not stripped:
                continue
            if len(prompts) >= _BON_MAX_PROMPTS:
                raise ValueError(f"--input file exceeds {_BON_MAX_PROMPTS} rows")
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if not isinstance(row, dict):
                continue
            text = _prompt_text_or_none(row)
            if text is not None:
                prompts.append(text)
    return prompts


@app.command(name="best-of-n")
def best_of_n(
    base: str = typer.Option("", "--base", help="Local base model id/path to sample from"),
    prompts: str = typer.Option("", "--prompts", help="JSONL of {prompt|messages} rows"),
    judge: str = typer.Option(
        "", "--judge", help="Judge URL (ollama://|https://|http://localhost)"
    ),
    provider: str = typer.Option("", "--provider", help="Provider sampler: ollama | vllm"),
    model: str = typer.Option("", "--model", help="Provider sampler model id"),
    base_url: str = typer.Option("", "--base-url", help="Provider sampler base URL"),
    n: int = typer.Option(8, "--n", help="Candidates per prompt [2, 64]"),
    output: str = typer.Option(
        "", "--output", "-o", help="Output SFT JSONL (required unless --plan-only)"
    ),
    emit_pairs: str = typer.Option(
        "", "--emit-pairs", help="Also write winner/loser DPO pairs to this JSONL"
    ),
    checkpoint: str = typer.Option(
        "",
        "--checkpoint",
        help="Recovery journal (default: <output-or-artifact>.checkpoint.jsonl)",
    ),
    manifest: str = typer.Option(
        "", "--manifest", help="Commit manifest (default: <output>.manifest.json)"
    ),
    resume: bool = typer.Option(False, "--resume", help="Resume a matching checkpoint"),
    export_candidates: str = typer.Option(
        "", "--export-candidates", help="Sampling-only candidate artifact JSONL"
    ),
    candidate_artifact: str = typer.Option(
        "", "--candidate-artifact", help="Offline candidate artifact to materialize"
    ),
    judgments: str = typer.Option(
        "", "--judgments", help="Offline verified judgments JSONL"
    ),
    temperature: float = typer.Option(1.0, "--temperature", help="Sampling temp [0, 2]"),
    max_new_tokens: int = typer.Option(
        256, "--max-new-tokens", help="Max new tokens per candidate [1, 4096]"
    ),
    device: str = typer.Option("", "--device", help="Local sampler device: cuda | cpu"),
    seed: int = typer.Option(0, "--seed", help="Local sampling seed"),
    revision: str = typer.Option("", "--revision", help="Pinned local model revision"),
    trust_remote_code: bool = typer.Option(
        False, "--trust-remote-code", help="Allow custom model code on local --base"
    ),
    plan_only: bool = typer.Option(False, "--plan-only", help="Validate + print plan"),
) -> None:
    """Best-of-N rejection sampling: sample N per prompt, a judge picks the winner.

    Samples ``--n`` candidates from local ``--base`` (the default) or an Ollama /
    vLLM raw-completion ``--provider``, scores each with ``--judge`` pointwise,
    and writes the winner as an SFT chat row (with ``_best_of_n`` provenance).
    ``--emit-pairs`` additionally writes winner-vs-loser DPO pairs. BOND-lite
    (Best-of-N distillation, v0.71.31; provider sampling #299).
    """
    from rich.markup import escape as _escape
    from rich.panel import Panel

    from soup_cli.utils import best_of_n as bon
    from soup_cli.utils import best_of_n_artifact as bon_artifact
    from soup_cli.utils import best_of_n_checkpoint as bon_checkpoint
    from soup_cli.utils.magpie import make_magpie_generate_fn
    from soup_cli.utils.paths import (
        enforce_under_cwd_and_no_symlink,
    )
    from soup_cli.utils.trust_remote import (
        model_requires_trust_remote_code,
        resolve_trust_remote_code,
    )

    # --- Bounds ---
    if not isinstance(n, int) or isinstance(n, bool) or not (2 <= n <= 64):
        console.print("[red]--n must be between 2 and 64[/]")
        raise typer.Exit(2)
    if not (0.0 <= temperature <= 2.0):
        console.print("[red]--temperature must be in [0, 2][/]")
        raise typer.Exit(2)
    if not (1 <= max_new_tokens <= 4096):
        console.print("[red]--max-new-tokens must be in [1, 4096][/]")
        raise typer.Exit(2)

    offline_mode = bool(candidate_artifact or judgments)
    export_mode = bool(export_candidates)
    if offline_mode and export_mode:
        console.print("[red]offline materialization and --export-candidates are exclusive[/]")
        raise typer.Exit(2)
    if offline_mode:
        from soup_cli.utils import best_of_n_stream as bon_stream

        if not candidate_artifact or not judgments:
            console.print("[red]provide both --candidate-artifact and --judgments[/]")
            raise typer.Exit(2)
        if resume or checkpoint:
            console.print(
                "[red]offline materialization does not support --resume or --checkpoint; "
                "rerun with the same candidate and judgment artifacts[/]"
            )
            raise typer.Exit(2)
        if any(
            (
                base,
                prompts,
                judge,
                provider,
                model,
                base_url,
                device,
                revision,
                trust_remote_code,
                seed != 0,
                checkpoint,
                resume,
                n != 8,
                temperature != 1.0,
                max_new_tokens != 256,
            )
        ):
            console.print(
                "[red]offline materialization does not accept sampling or judge options[/]"
            )
            raise typer.Exit(2)
        if not output and not plan_only:
            console.print("[red]--output is required unless --plan-only is set.[/]")
            raise typer.Exit(2)
        manifest_path = manifest or (f"{output}.manifest.json" if output else "")
        try:
            paths = [candidate_artifact, judgments]
            if output:
                enforce_under_cwd_and_no_symlink(output, "--output path")
                paths.append(output)
            if emit_pairs:
                enforce_under_cwd_and_no_symlink(emit_pairs, "--emit-pairs path")
                paths.append(emit_pairs)
            if manifest_path:
                enforce_under_cwd_and_no_symlink(manifest_path, "--manifest path")
                paths.append(manifest_path)

            ensure_distinct_paths(
                [
                    ("--candidate-artifact", candidate_artifact),
                    ("--judgments", judgments),
                ],
                [
                    (field, path)
                    for field, path in (
                        ("--output", output),
                        ("--emit-pairs", emit_pairs),
                        ("--manifest", manifest_path),
                    )
                    if path
                ],
            )

            if len({os.path.normcase(os.path.realpath(path)) for path in paths}) != len(paths):
                raise ValueError("offline input and output paths must be distinct")
        except (FileNotFoundError, OSError, TypeError, ValueError) as exc:
            console.print(f"[red]Invalid offline artifact: {_escape(str(exc))}[/]")
            raise typer.Exit(2) from exc
        publication_started = False
        try:
            with bon_stream.index_offline_artifacts(
                candidate_artifact, judgments
            ) as offline_index:
                console.print(
                    Panel(
                        f"Candidate groups: [bold]{offline_index.group_count}[/]\n"
                        f"Matched rows:     [bold]{offline_index.group_count}[/]\n"
                        "Network/model:    [bold]disabled[/]",
                        title="soup data best-of-n — offline plan",
                    )
                )
                if plan_only:
                    offline_index.validate_all()
                    return
                staged = bon_stream.stage_offline_datasets(
                    offline_index, output, emit_pairs
                )
                if staged.sft_count != offline_index.group_count:
                    staged.cleanup()
                    raise ValueError(
                        "judgments must cover every candidate group exactly once"
                    )
                publication_started = True
                try:
                    stale_dpo = ""
                    if not emit_pairs and os.path.lexists(manifest_path):
                        stale_dpo = bon_artifact.find_committed_sibling_dpo(
                            manifest_path, sft_path=output
                        )
                    manifest_bytes = bon_artifact.offline_manifest_from_digests(
                        candidate_artifact_sha256=offline_index.candidate_sha256,
                        judgments_sha256=offline_index.judgments_sha256,
                        sft_path=output,
                        sft_sha256=staged.sft_sha256,
                        sft_count=staged.sft_count,
                        dpo_path=emit_pairs,
                        dpo_sha256=staged.dpo_sha256,
                        dpo_count=staged.dpo_count,
                    ).encode("utf-8")
                    bon_stream.publish_staged_datasets(
                        staged,
                        output,
                        emit_pairs,
                        manifest_path=manifest_path,
                        manifest_bytes=manifest_bytes,
                        stale_dpo_path=stale_dpo,
                    )
                finally:
                    staged.cleanup()
                sft_count = staged.sft_count
                dpo_count = staged.dpo_count
        except (FileNotFoundError, OSError, TypeError, ValueError) as exc:
            if not publication_started:
                console.print(f"[red]Invalid offline artifact: {_escape(str(exc))}[/]")
                raise typer.Exit(2) from exc
            console.print(f"[red]Failed to write output: {_escape(str(exc))}[/]")
            raise typer.Exit(1) from exc
        body = (
            f"SFT rows:   [bold]{sft_count}[/]\n"
            f"Output:     [bold]{_escape(os.path.relpath(output))}[/]"
        )
        if emit_pairs:
            body += (
                f"\nDPO pairs:  [bold]{dpo_count}[/]\n"
                f"Pairs out:  [bold]{_escape(os.path.relpath(emit_pairs))}[/]"
            )
        body += f"\nManifest:   [bold]{_escape(os.path.relpath(manifest_path))}[/]"
        console.print(Panel(body, title="soup data best-of-n — offline done"))
        return

    if export_mode:
        if judge or output or emit_pairs or manifest:
            console.print(
                "[red]--export-candidates cannot be combined with judge or final outputs[/]"
            )
            raise typer.Exit(2)
    elif not judge:
        console.print("[red]--judge is required for the online workflow[/]")
        raise typer.Exit(2)
    if not prompts:
        console.print("[red]--prompts is required for sampling[/]")
        raise typer.Exit(2)

    evaluator = None
    if not export_mode:
        from soup_cli.eval.gate import _parse_judge_url
        from soup_cli.eval.judge import JudgeEvaluator

        # JudgeEvaluator construction validates the URL against SSRF.
        try:
            judge_provider, judge_model_id, api_base = _parse_judge_url(judge)
            evaluator = JudgeEvaluator(
                provider=judge_provider, model=judge_model_id, api_base=api_base
            )
        except (ValueError, TypeError) as exc:
            console.print(f"[red]Invalid --judge: {_escape(str(exc))}[/]")
            raise typer.Exit(2) from exc

    checkpoint_path = ""
    manifest_path = ""
    if not export_mode:
        checkpoint_path = checkpoint or (f"{output}.checkpoint.jsonl" if output else "")
        manifest_path = manifest or (f"{output}.manifest.json" if output else "")

    # --- Prompt and output paths ---
    try:
        prompt_records = _bon_load_prompt_records(prompts)
        if output:
            enforce_under_cwd_and_no_symlink(output, "--output path")
        if emit_pairs:
            enforce_under_cwd_and_no_symlink(emit_pairs, "--emit-pairs path")
        if checkpoint_path:
            enforce_under_cwd_and_no_symlink(checkpoint_path, "--checkpoint path")
        if manifest_path:
            enforce_under_cwd_and_no_symlink(manifest_path, "--manifest path")
        if export_candidates:
            enforce_under_cwd_and_no_symlink(
                export_candidates, "--export-candidates path"
            )
            checkpoint_path = checkpoint or f"{export_candidates}.checkpoint.jsonl"
            enforce_under_cwd_and_no_symlink(checkpoint_path, "--checkpoint path")
            export_paths = [prompts, export_candidates, checkpoint_path]
            if len(
                {os.path.normcase(os.path.realpath(path)) for path in export_paths}
            ) != len(export_paths):
                raise ValueError(
                    "prompt source, candidate artifact, and checkpoint paths "
                    "must be distinct"
                )
        ensure_distinct_paths(
            [("--prompts", prompts)],
            [
                (field, path)
                for field, path in (
                    ("--output", output),
                    ("--emit-pairs", emit_pairs),
                    ("--checkpoint", checkpoint_path),
                    ("--manifest", manifest_path),
                    ("--export-candidates", export_candidates),
                )
                if path
            ],
        )
    except (FileNotFoundError, TypeError, ValueError) as exc:
        console.print(f"[red]{_escape(str(exc))}[/]")
        raise typer.Exit(2) from exc
    if not prompt_records:
        console.print("[red]--prompts produced no usable rows[/]")
        raise typer.Exit(2)
    prompt_list = [prompt for prompt, _source_line in prompt_records]
    if resume and not export_mode and not output:
        console.print("[red]--resume requires --output[/]")
        raise typer.Exit(2)

    # --- Sampler selection ---
    generate_fn = None
    sampling_provider = ""
    trust = False
    if provider:
        if base:
            console.print("[red]--base and --provider are mutually exclusive[/]")
            raise typer.Exit(2)
        if device or revision or trust_remote_code or seed != 0:
            console.print(
                "[red]--device, --revision, --seed and --trust-remote-code "
                "apply only to local --base[/]"
            )
            raise typer.Exit(2)
        sampling_provider = provider.strip().lower()
        if sampling_provider == "anthropic":
            console.print(
                "[red]anthropic has no raw-completion endpoint; "
                "--provider must be ollama or vllm[/]"
            )
            raise typer.Exit(2)
        if sampling_provider not in _BON_PROVIDER_SAMPLERS:
            console.print("[red]--provider must be ollama or vllm[/]")
            raise typer.Exit(2)
        try:
            generate_fn = make_magpie_generate_fn(
                sampling_provider,
                model=model,
                base_url=base_url or None,
                temperature=temperature,
                max_tokens=max_new_tokens,
            )
        except (TypeError, ValueError, ImportError) as exc:
            console.print(f"[red]{_escape(str(exc))}[/]")
            raise typer.Exit(2) from exc
    else:
        if not base:
            console.print("[red]either local --base or --provider is required[/]")
            raise typer.Exit(2)
        if model or base_url:
            console.print("[red]--model and --base-url require --provider[/]")
            raise typer.Exit(2)
        trust = resolve_trust_remote_code(
            base,
            requested=trust_remote_code,
            console=console,
            requires_remote_code=model_requires_trust_remote_code(base) or False,
        )

    sampler_label = f"{sampling_provider}:{model}" if generate_fn is not None else base
    if generate_fn is not None:
        default_endpoint = {
            "ollama": "http://localhost:11434",
            "vllm": "http://localhost:8000",
        }[sampling_provider]
        sampler_spec = {
            "kind": "provider",
            "provider": sampling_provider,
            "model": model,
            "n": n,
            "temperature": temperature,
            "max_new_tokens": max_new_tokens,
        }
        sampler_identity = bon_artifact.sampler_identity_fingerprint(
            "provider-endpoint", base_url or default_endpoint
        )
    else:
        is_local_path = os.path.exists(base) or os.path.isabs(base) or ntpath.isabs(base)
        public_model = "<local-model>" if is_local_path else base
        model_identity = os.path.realpath(base) if is_local_path else base
        model_fingerprint_parts = [
            "local-model",
            model_identity,
            revision or "unspecified",
        ]
        if is_local_path and export_mode:
            model_fingerprint_parts.append(
                bon_artifact.local_model_content_fingerprint(base)
            )
        sampler_spec = {
            "kind": "local",
            "model": public_model,
            "revision": revision or "unspecified",
            "n": n,
            "temperature": temperature,
            "max_new_tokens": max_new_tokens,
            "device": device or "auto",
            "seed": seed,
            "trust_remote_code": trust,
        }
        sampler_identity = bon_artifact.sampler_identity_fingerprint(
            *model_fingerprint_parts
        )

    digest = ""
    if not export_mode:
        digest = bon_checkpoint.run_digest(
            prompt_list,
            {
                "base": base,
                "provider": sampling_provider,
                "model": model,
                "base_url": base_url,
                "n": n,
                "temperature": temperature,
                "max_new_tokens": max_new_tokens,
                "device": device,
                "revision": revision,
                "seed": seed,
                "trust_remote_code": trust,
                "judge": judge,
                "emit_pairs": bool(emit_pairs),
            },
        )

    judge_label = url_without_userinfo(judge) if judge else "offline artifact"
    console.print(
        Panel(
            f"Sampler:      [bold]{_escape(sampler_label)}[/]\n"
            f"Prompts:      [bold]{len(prompt_records)}[/]\n"
            f"N candidates: [bold]{n}[/]\n"
            f"Judge:        [bold]{for_terminal(judge_label)}[/]\n"
            f"Checkpoint:   [bold]"
            f"{_escape(os.path.relpath(checkpoint_path)) if checkpoint_path else '-'}[/]",
            title="soup data best-of-n — plan",
        )
    )
    if plan_only:
        return
    if not export_mode and not output:
        console.print("[red]--output is required unless --plan-only is set.[/]")
        raise typer.Exit(2)

    dev = device or None
    if export_mode:
        from soup_cli.utils import best_of_n_stream as bon_stream

        checkpoint_path = checkpoint or f"{export_candidates}.checkpoint.jsonl"
        completed = 0
        try:
            completed = bon_stream.prepare_candidate_checkpoint(
                checkpoint_path,
                prompt_records,
                sampler_spec,
                sampler_identity,
                resume=resume,
            )
            local_model = None
            tokenizer = None
            local_torch = None
            if generate_fn is None and completed < len(prompt_list):
                import torch

                local_torch = torch
                if revision:
                    local_model, tokenizer = _load_bon_model(
                        base, device, trust, revision=revision
                    )
                else:
                    local_model, tokenizer = _load_bon_model(base, device, trust)
            for index in range(completed, len(prompt_records)):
                prompt, source_line = prompt_records[index]
                if local_torch is not None:
                    local_torch.manual_seed(bon_checkpoint.prompt_seed(seed, index))
                candidates = bon.sample_candidates(
                    local_model,
                    tokenizer,
                    prompt,
                    n=n,
                    temperature=temperature,
                    max_new_tokens=max_new_tokens,
                    device=dev,
                    generate_fn=generate_fn,
                )
                group = bon_artifact.build_candidate_group(
                    prompt,
                    index,
                    candidates,
                    sampler_spec,
                    source_line=source_line,
                )
                bon_stream.append_candidate_group(checkpoint_path, group)
                completed = index + 1
            bon_stream.publish_candidate_checkpoint(
                checkpoint_path,
                export_candidates,
                prompt_records,
                sampler_spec,
                sampler_identity,
            )
        except Exception as exc:
            console.print(
                "[red]Candidate export failed before publication.[/]\n"
                f"Reason:           [bold]{_escape(str(exc))}[/]\n"
                f"Completed groups: [bold]{completed}/{len(prompt_list)}[/]\n"
                f"Resume with: [bold]--resume --checkpoint "
                f"{_escape(os.path.relpath(checkpoint_path))}[/]"
            )
            raise typer.Exit(1) from exc
        console.print(
            Panel(
                f"Candidate groups: [bold]{completed}[/]\n"
                f"Output:           [bold]{_escape(os.path.relpath(export_candidates))}[/]\n"
                f"Checkpoint:       [bold]{_escape(os.path.relpath(checkpoint_path))}[/]",
                title="soup data best-of-n — candidates exported",
            )
        )
        return

    completed_entries = []
    try:
        targets = [output, checkpoint_path, manifest_path]
        if emit_pairs:
            targets.append(emit_pairs)
        if len({os.path.normcase(os.path.realpath(path)) for path in targets}) != len(
            targets
        ):
            raise ValueError(
                "output, pairs, checkpoint, and manifest paths must be distinct"
            )
        if resume:
            completed_entries = bon_checkpoint.load_checkpoint(
                checkpoint_path, digest=digest, total=len(prompt_list)
            )
        else:
            bon_checkpoint.initialise_checkpoint(
                checkpoint_path, digest=digest, total=len(prompt_list)
            )
    except (FileNotFoundError, OSError, TypeError, ValueError) as exc:
        console.print(f"[red]Invalid checkpoint: {_escape(str(exc))}[/]")
        raise typer.Exit(2) from exc

    local_model = None
    tokenizer = None
    local_torch = None
    if generate_fn is None and len(completed_entries) < len(prompt_list):
        import torch

        local_torch = torch
        if revision:
            local_model, tokenizer = _load_bon_model(
                base, device, trust, revision=revision
            )
        else:
            local_model, tokenizer = _load_bon_model(base, device, trust)

    sft_rows = [entry[0] for entry in completed_entries]
    pair_rows = [entry[1] for entry in completed_entries if entry[1] is not None]
    assert evaluator is not None
    for index in range(len(completed_entries), len(prompt_records)):
        prompt, source_line = prompt_records[index]
        try:
            if local_torch is not None:
                # Bind stochastic sampling to the prompt index rather than the
                # process RNG position so an interrupted/resumed run produces
                # the same candidates as an uninterrupted run (#549).
                local_torch.manual_seed(bon_checkpoint.prompt_seed(seed, index))
            candidates = bon.sample_candidates(
                local_model,
                tokenizer,
                prompt,
                n=n,
                temperature=temperature,
                max_new_tokens=max_new_tokens,
                device=dev,
                generate_fn=generate_fn,
            )
            pick = bon.judge_pick_best(prompt, candidates, evaluator)
            row = bon.build_sft_row(prompt, pick, judge_model=judge)
            row["_best_of_n"]["source_line"] = source_line
            if generate_fn is not None:
                row["_best_of_n"]["sampler"] = {
                    "provider": sampling_provider,
                    "model": model,
                }
            pair = bon.build_dpo_pair(prompt, pick, candidates) if emit_pairs else None
            bon_checkpoint.append_checkpoint(
                checkpoint_path, index=index, sft=row, dpo=pair
            )
        except bon.BestOfNRuntimeError as exc:
            from soup_cli.eval.judge import JudgeUnavailableError

            if isinstance(exc.__cause__, JudgeUnavailableError):
                lost = exc.__cause__.for_rows(
                    len(prompt_list) - index, len(prompt_list), "prompts"
                )
                console.print(f"[red]{for_terminal(lost)}[/]")
            console.print(
                f"[red]Best-of-N stopped after {index}/{len(prompt_list)} prompts.[/]\n"
                f"Resume with [bold]--resume[/]; checkpoint: "
                f"[bold]{_escape(os.path.relpath(checkpoint_path))}[/]"
            )
            raise typer.Exit(1) from exc
        except ValueError:
            # Deterministic validation failures (for example a non-finite
            # judge score) cannot be repaired by resuming. Preserve the
            # established fail-closed ValueError contract instead of
            # presenting a misleading recovery instruction.
            raise
        except Exception as exc:
            console.print(
                f"[red]Best-of-N stopped after {index}/{len(prompt_list)} prompts.[/]\n"
                f"Resume with [bold]--resume[/]; checkpoint: "
                f"[bold]{_escape(os.path.relpath(checkpoint_path))}[/]"
            )
            raise typer.Exit(1) from exc
        sft_rows.append(row)
        if pair is not None:
            pair_rows.append(pair)

    # Snapshot every prior target before replacement, commit the manifest last,
    # and restore the complete old generation if any publication step fails.
    sft_text = bon_checkpoint.dataset_text(sft_rows)
    pair_text = bon_checkpoint.dataset_text(pair_rows)
    try:
        bon_checkpoint.publish_generation(
            sft_path=output,
            sft_text=sft_text,
            pair_path=emit_pairs,
            pair_text=pair_text,
            manifest_path=manifest_path,
            manifest_text_value=bon_checkpoint.manifest_text(
                digest=digest,
                sft_path=output,
                sft_text=sft_text,
                sft_count=len(sft_rows),
                pair_path=emit_pairs,
                pair_text=pair_text,
                pair_count=len(pair_rows),
            ),
        )
    except (OSError, ValueError, TypeError) as exc:
        console.print(f"[red]Failed to write output: {_escape(str(exc))}[/]")
        raise typer.Exit(1) from exc
    sft_count = len(sft_rows)
    pair_count = len(pair_rows)

    body = (
        f"SFT rows:   [bold]{sft_count}[/]\n"
        f"Output:     [bold]{_escape(os.path.relpath(output))}[/]"
    )
    if emit_pairs:
        body += (
            f"\nDPO pairs:  [bold]{pair_count}[/]\n"
            f"Pairs out:  [bold]{_escape(os.path.relpath(emit_pairs))}[/]"
        )
    body += f"\nManifest:   [bold]{_escape(os.path.relpath(manifest_path))}[/]"
    console.print(Panel(body, title="soup data best-of-n — done"))


# v0.71.31 — Evol-Instruct (WizardLM depth/breadth) instruction evolution.
@app.command(name="evolve")
def evolve(
    input_path: str = typer.Option(
        ..., "--input", help="Seed JSONL ({prompt|instruction|messages} per row)"
    ),
    provider: str = typer.Option(..., "--provider", help="ollama | vllm"),
    model: str = typer.Option(..., "--model", help="Provider model id"),
    strategy: str = typer.Option("depth", "--strategy", help="depth | breadth"),
    rounds: int = typer.Option(1, "--rounds", help="Evolution rounds [1, 5]"),
    output: str = typer.Option(
        "", "--output", "-o", help="Output JSONL (required unless --plan-only)"
    ),
    base_url: str = typer.Option("", "--base-url", help="Provider base URL"),
    temperature: float = typer.Option(1.0, "--temperature", help="Sampling temp [0, 2]"),
    max_tokens: int = typer.Option(512, "--max-tokens", help="Max tokens [1, 16384]"),
    plan_only: bool = typer.Option(False, "--plan-only", help="Validate + print plan"),
) -> None:
    """Evol-Instruct: deepen (depth) or diversify (breadth) seed instructions.

    Reads ``--input`` seeds, evolves each for ``--rounds`` rounds via a live
    ``--provider`` (ollama / vllm raw completion), and writes evolved user-turn
    rows (``{"messages": [...], "_evolve": {...}}``). Completes the synthetic
    suite (Magpie / Forge / Persona / evolve). (v0.71.31)
    """
    from rich.markup import escape as _escape
    from rich.panel import Panel

    from soup_cli.utils.data_forge import ForgeJudgeStats
    from soup_cli.utils.evolve import STRATEGIES, run_evolve
    from soup_cli.utils.magpie import magpie_failure_summary, make_magpie_generate_fn
    from soup_cli.utils.paths import atomic_write_text, enforce_under_cwd_and_no_symlink

    if strategy not in STRATEGIES:
        console.print(
            f"[red]--strategy must be one of {', '.join(STRATEGIES)}; "
            f"got {for_terminal(repr(strategy))}[/]"
        )
        raise typer.Exit(2)
    if not isinstance(rounds, int) or isinstance(rounds, bool) or not (1 <= rounds <= 5):
        console.print("[red]--rounds must be in [1, 5][/]")
        raise typer.Exit(2)

    refuse_output_over_input(
        [("--input", input_path)],
        [("--output", output)],
        exit_code=2,
        console=console,
    )
    try:
        seeds = _evolve_load_prompts(input_path)
        if output:
            enforce_under_cwd_and_no_symlink(output, "--output path")
        stats = ForgeJudgeStats()
        generate_fn = make_magpie_generate_fn(
            provider,
            model=model,
            base_url=base_url or None,
            temperature=temperature,
            max_tokens=max_tokens,
            stats=stats,
        )
    except (FileNotFoundError, TypeError, ValueError, ImportError) as exc:
        console.print(f"[red]{_escape(str(exc))}[/]")
        raise typer.Exit(2) from exc
    if not seeds:
        console.print("[red]--input produced no usable seed instructions[/]")
        raise typer.Exit(2)

    console.print(
        Panel(
            f"Seeds:     [bold]{len(seeds)}[/]\n"
            f"Provider:  [bold]{_escape(provider)}[/]\n"
            f"Strategy:  [bold]{_escape(strategy)}[/]\n"
            f"Rounds:    [bold]{rounds}[/]",
            title="soup data evolve — plan",
        )
    )
    if plan_only:
        return
    if not output:
        console.print("[red]--output is required unless --plan-only is set.[/]")
        raise typer.Exit(2)

    evolved_rows = run_evolve(seeds, strategy, rounds, generate_fn)
    if not evolved_rows and stats.failures:
        console.print(
            "[red]No usable rows produced:[/] "
            + for_terminal(magpie_failure_summary(stats, provider, base_url or None))
        )
        raise typer.Exit(1)
    out_lines = [
        json.dumps(
            {
                "messages": [{"role": "user", "content": row.instruction}],
                "_evolve": {
                    "seed": row.seed,
                    "strategy": row.strategy,
                    "round": row.round,
                },
            },
            ensure_ascii=False,
        )
        for row in evolved_rows
    ]
    try:
        atomic_write_text(
            ("\n".join(out_lines) + "\n") if out_lines else "", output, field="output"
        )
    except (OSError, ValueError, TypeError) as exc:
        console.print(f"[red]Failed to write output: {_escape(str(exc))}[/]")
        raise typer.Exit(1) from exc

    console.print(
        Panel(
            f"Evolved rows: [bold]{len(evolved_rows)}[/]\n"
            f"Output:       [bold]{_escape(os.path.relpath(output))}[/]",
            title="soup data evolve — done",
        )
    )
    if stats.failures:
        console.print(
            "[yellow]Warning:[/] "
            + for_terminal(magpie_failure_summary(stats, provider, base_url or None))
        )
    if not evolved_rows:
        console.print(
            "[yellow]Warning:[/] 0 rows — is the provider reachable and the "
            "model pulled? (all evolutions may have been eliminated)"
        )


# v0.69.0 Part D — Persona-Hub diversity sampler.
@app.command(name="persona-mix")
def persona_mix(
    prompts: str = typer.Option(..., "--prompts", help="JSONL file with one prompt per row"),
    n: int = typer.Option(..., "--n", help="Number of rows to emit [1, 1_000_000]"),
    output: str = typer.Option(..., "--output", help="Output JSONL path"),
    personas: str = typer.Option(
        "", "--personas", help="Optional JSONL of personas (defaults to bundled set)"
    ),
    styles: str = typer.Option(
        "", "--styles", help="Optional JSONL of styles (defaults to bundled set)"
    ),
    seed: int = typer.Option(0, "--seed", help="Deterministic seed"),
) -> None:
    """Sample a prompt × persona × style matrix.

    Reads ``--prompts`` (JSONL with ``prompt`` field per row); writes
    ``--output`` JSONL with ``{prompt, persona, style}`` rows. When
    ``--personas`` / ``--styles`` are omitted the bundled diversity set is used.
    """
    inputs = [("--prompts", prompts)]
    if personas:
        inputs.append(("--personas", personas))
    if styles:
        inputs.append(("--styles", styles))
    refuse_output_over_input(inputs, [("--output", output)], console=console)

    import os
    import tempfile

    from rich.markup import escape as _escape
    from rich.panel import Panel

    from soup_cli.utils.paths import enforce_under_cwd_and_no_symlink
    from soup_cli.utils.persona_hub import (
        list_bundled_personas,
        list_bundled_styles,
        sample_persona_matrix,
    )

    max_jsonl_bytes = 100 * 1024 * 1024  # 100 MiB cap on field inputs
    max_values = 100_000  # cap matches persona_hub._MAX_LIST_LEN

    def _load_jsonl_field(path: str, field: str) -> list:
        # Delegate to centralised TOCTOU helper (v0.59.0).
        enforce_under_cwd_and_no_symlink(path, f"--{field}s path")
        if not os.path.lexists(path):
            raise FileNotFoundError(path)
        real = os.path.realpath(path)
        if not os.path.isfile(real):
            raise FileNotFoundError(real)
        if os.path.getsize(real) > max_jsonl_bytes:
            raise ValueError(
                f"--{field}s file exceeds {max_jsonl_bytes} bytes"
            )
        values: list = []
        with open(real, "r", encoding="utf-8") as handle:
            for raw_line in handle:
                stripped = raw_line.strip()
                if not stripped:
                    continue
                if len(values) >= max_values:
                    raise ValueError(
                        f"--{field}s file exceeds {max_values} entries"
                    )
                try:
                    row = json.loads(stripped)
                except json.JSONDecodeError:
                    continue
                val = row.get(field) if isinstance(row, dict) else None
                if isinstance(val, str) and val:
                    values.append(val)
        return values

    try:
        prompt_list = _load_jsonl_field(prompts, "prompt")
        if not prompt_list:
            raise ValueError("prompts file produced no rows with a 'prompt' field")
        persona_list = (
            _load_jsonl_field(personas, "persona")
            if personas
            else list(list_bundled_personas())
        )
        if not persona_list:
            raise ValueError("personas file produced no rows with a 'persona' field")
        style_list = (
            _load_jsonl_field(styles, "style")
            if styles
            else list(list_bundled_styles())
        )
        if not style_list:
            raise ValueError("styles file produced no rows with a 'style' field")

        # Output containment + TOCTOU symlink rejection at the write target.
        enforce_under_cwd_and_no_symlink(output, "--output")
        rows = sample_persona_matrix(
            prompts=prompt_list,
            personas=persona_list,
            styles=style_list,
            n=n,
            seed=seed,
        )
    except (FileNotFoundError, TypeError, ValueError) as exc:
        console.print(f"[red]{_escape(str(exc))}[/]")
        raise typer.Exit(2) from exc

    # Atomic write via tempfile + os.replace.
    parent = os.path.dirname(os.path.realpath(output)) or "."
    fd, tmp_path = tempfile.mkstemp(prefix=".soup.", suffix=".tmp", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        os.replace(tmp_path, output)
    except OSError:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise

    console.print(
        Panel(
            f"Rows written: [bold]{len(rows)}[/]\n"
            f"Output:       [bold]{_escape(output)}[/]",
            title="soup data persona-mix",
        )
    )


# v0.69.0 Part E — Brain-rot detector.
@app.command(name="brain-rot")
def brain_rot_cmd(
    data: str = typer.Argument(..., help="Path to JSONL dataset"),
    strict: bool = typer.Option(
        False, "--strict", help="Exit 3 on MAJOR verdict (CI gate mode)"
    ),
    max_major_fraction: float = typer.Option(
        0.25, "--max-major-fraction", help="Strict-mode MAJOR-row fraction cap [0, 1]"
    ),
    lang: str = typer.Option(
        "en",
        "--lang",
        help=(
            "Per-language heuristic bundle: "
            "en | es | fr | de | ru | auto. Closes issue #234."
        ),
    ),
) -> None:
    """Score a dataset for brain-rot per arXiv 2510.13928.

    Reports a per-row OK/MINOR/MAJOR verdict + an aggregate verdict. With
    ``--strict`` the command exits 3 when the MAJOR fraction exceeds
    ``--max-major-fraction`` (default 25%), so CI pipelines can refuse
    training on excessive slop. ``--lang`` selects a per-language
    low-effort-token + clickbait-phrase bundle (closes #234); ``--lang auto``
    routes through the optional ``langdetect`` package (``\\[data-pro]`` extras)
    and falls back silently to English when detection is unavailable.
    """
    import math as _math
    import os

    from rich.markup import escape as _escape
    from rich.table import Table

    from soup_cli.utils.brain_rot import (
        refuse_if_rotten,
        score_dataset_brain_rot,
    )
    from soup_cli.utils.brain_rot_lang import validate_lang_code
    from soup_cli.utils.paths import enforce_under_cwd_and_no_symlink

    max_brain_rot_bytes = 1_073_741_824  # 1 GiB
    max_brain_rot_rows = 1_000_000

    # Validate --max-major-fraction at the CLI boundary so a flag of NaN /
    # inf / bool / out-of-range is rejected BEFORE the heavy scoring pass
    # (security review M2).
    if isinstance(max_major_fraction, bool):
        console.print("[red]--max-major-fraction must be a number, not bool[/]")
        raise typer.Exit(2)
    if not isinstance(max_major_fraction, (int, float)):
        console.print("[red]--max-major-fraction must be a number[/]")
        raise typer.Exit(2)
    if not _math.isfinite(float(max_major_fraction)):
        console.print("[red]--max-major-fraction must be finite[/]")
        raise typer.Exit(2)
    if not (0.0 <= float(max_major_fraction) <= 1.0):
        console.print("[red]--max-major-fraction must be in [0.0, 1.0][/]")
        raise typer.Exit(2)

    # Validate --lang at the CLI boundary so unknown ISO codes / typos
    # fail fast with exit 2 (matches v0.41.0 / v0.51.0 / v0.65.0 strict
    # CLI-boundary policy; closes #234).
    try:
        lang_canonical = validate_lang_code(lang)
    except (TypeError, ValueError) as exc:
        console.print(f"[red]{_escape(str(exc))}[/]")
        raise typer.Exit(2) from exc

    if not isinstance(data, str) or not data:
        console.print("[red]data path must be a non-empty string[/]")
        raise typer.Exit(2)
    try:
        enforce_under_cwd_and_no_symlink(data, "data path")
    except (TypeError, ValueError) as exc:
        console.print(f"[red]{_escape(str(exc))}[/]")
        raise typer.Exit(2) from exc
    if not os.path.lexists(data):
        console.print(f"[red]data file not found: {_escape(data)}[/]")
        raise typer.Exit(2)
    real = os.path.realpath(data)
    if not os.path.isfile(real):
        console.print(f"[red]data file not found: {_escape(real)}[/]")
        raise typer.Exit(2)
    if os.path.getsize(real) > max_brain_rot_bytes:
        console.print(
            f"[red]data file exceeds {max_brain_rot_bytes} bytes[/]"
        )
        raise typer.Exit(2)

    rows: list = []
    with open(real, "r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            if line_no > max_brain_rot_rows:
                console.print(
                    f"[red]data file exceeds {max_brain_rot_rows} rows[/]"
                )
                raise typer.Exit(2)
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                rows.append(row)

    report = score_dataset_brain_rot(rows, lang=lang_canonical)

    table = Table(title="Brain-rot report")
    table.add_column("Metric")
    table.add_column("Value")
    table.add_row("Rows scored", str(report.num_rows))
    table.add_row("Mean score", f"{report.mean_score:.3f}")
    table.add_row("Verdict OK", str(report.num_ok))
    table.add_row("Verdict MINOR", str(report.num_minor))
    table.add_row("Verdict MAJOR", str(report.num_major))
    table.add_row("Overall", report.overall_verdict)
    table.add_row("Lang", _escape(lang_canonical))
    console.print(table)

    if strict:
        try:
            refuse_if_rotten(
                rows,
                max_major_fraction=max_major_fraction,
                lang=lang_canonical,
            )
        except (TypeError, ValueError) as exc:
            console.print(f"[red]{_escape(str(exc))}[/]")
            raise typer.Exit(3) from exc


@app.command(name="leakage", cls=GateCommand)
def leakage(
    train: str = typer.Option(..., "--train", help="Training JSONL under cwd."),
    evaluation: str = typer.Option(..., "--eval", help="Evaluation JSONL under cwd."),
    samples: int = typer.Option(5, "--samples", min=0, max=20, help="Maximum example pairs."),
    as_json: bool = typer.Option(False, "--json", help="Print a machine-readable JSON report."),
    near_duplicates: bool = typer.Option(
        False, "--near-duplicates",
        help="Look for lexical near-duplicates with the optional data extra.",
    ),
    threshold: Optional[str] = typer.Option(
        None, "--threshold", metavar="FLOAT",
        help="Minimum Jaccard score, greater than 0 and at most 1 (default 0.8).",
    ),
    permutations: Optional[str] = typer.Option(
        None, "--permutations", metavar="INT",
        help="MinHash permutations, 16 to 256 (default 128).",
    ),
    seed: Optional[str] = typer.Option(
        None, "--seed", metavar="INT", help="MinHash seed, 0 to 4294967295 (default 1).",
    ),
):
    """Check input-text overlap without writing datasets.

    Exit 0 when clean, 2 on overlap and 3 on unusable input.
    """
    from soup_cli.utils.data_leakage import NearDuplicateOptions, check_leakage, load_near_rows
    from soup_cli.utils.data_score import load_jsonl_rows

    try:
        if near_duplicates:
            near = NearDuplicateOptions.from_cli(threshold, permutations, seed)
            train_rows = load_near_rows(train, "--train")
            eval_rows = load_near_rows(evaluation, "--eval")
        else:
            if any(value is not None for value in (threshold, permutations, seed)):
                raise ValueError("--threshold, --permutations and --seed require --near-duplicates")
            near = None
            train_rows = load_jsonl_rows(train, strict=True)
            eval_rows = load_jsonl_rows(evaluation, strict=True)
        report = check_leakage(train_rows, eval_rows, samples=samples, near=near)
    except MemoryError as error:
        detail = str(error).strip() or "out of memory while checking leakage; use a smaller split"
        console.print(f"[red]Leakage input error: {for_terminal(detail)}[/]", emoji=False)
        raise typer.Exit(EXIT_USAGE_ERROR) from error
    except (TypeError, ValueError, OSError) as error:
        console.print(f"[red]Leakage input error: {for_terminal(error)}[/]", emoji=False)
        raise typer.Exit(EXIT_USAGE_ERROR) from error

    if as_json:
        typer.echo(json.dumps(report, ensure_ascii=False))
    else:
        table = Table(title="Train/eval input-text overlap")
        table.add_column("Metric")
        table.add_column("Value")
        table.add_row("Train records", str(report["train_rows"]))
        table.add_row("Eval records", str(report["eval_rows"]))
        table.add_row("Matched eval records", str(report["overlap_eval_rows"]))
        table.add_row("Overlap", f"{report['overlap_percent']:.2f}%")
        if near is not None:
            table.add_row("Matching", f"Exact + lexical, Jaccard ≥ {near.threshold:g}")
        console.print(table)
        for pair in report["samples"]:
            match = f" ({pair['method']}, score {pair['score']:.3f})" if near is not None else ""
            console.print(
                f"Train record {pair['train_row']} / eval record {pair['eval_row']}{match}: "
                f"{for_terminal(pair['prompt_preview'])}", emoji=False,
            )
    if report["overlap_eval_rows"]:
        raise typer.Exit(EXIT_GATE_FAILED)
