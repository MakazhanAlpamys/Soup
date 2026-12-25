"""Quant-Lobotomy Checker (v0.26.0 Part D).

Orchestrates a before/after eval comparison: run the same suite against two
model backends (safetensors / gguf / awq / gptq / mlx) and surface the delta.
Focused on the 'did quantization eat accuracy?' question.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Literal, Optional, Union

from soup_cli.utils.paths import is_under_cwd as _is_under_cwd

if TYPE_CHECKING:
    from rich.table import Table

    from soup_cli.eval.custom import EvalTask
    from soup_cli.eval.quant_performance import PerformanceComparison


def classify_delta(delta: float, *, minor: float = 0.02, major: float = 0.05) -> str:
    """Return one of OK / MINOR / MAJOR based on absolute drop in score."""
    if delta >= 0:
        return "OK"
    # Count-derived scores can subtract to just below an exact threshold.
    drop = round(-delta, 9)
    if drop < minor:
        return "OK"
    if drop < major:
        return "MINOR"
    return "MAJOR"


@dataclass(frozen=True)
class QuantCheckRow:
    task: str
    before: float
    after: float
    delta: float
    verdict: str


@dataclass(frozen=True)
class QuantCheckResult:
    rows: list[QuantCheckRow]
    stub: bool = False
    performance: "PerformanceComparison | None" = None

    def to_json(self) -> str:
        payload: dict[str, Any] = {
            "rows": [asdict(r) for r in self.rows],
        }
        if self.stub:
            payload["stub"] = True
        if self.performance is not None:
            payload["performance"] = asdict(self.performance)
        return json.dumps(payload, indent=2)


def _score_eval_tasks(tasks: "list[EvalTask]", generate_fn: Callable[[str], str]) -> float:
    """Average score of an already-loaded task list through ``generate_fn``."""
    from soup_cli.eval.custom import score_task

    total = 0.0
    for task in tasks:
        output = generate_fn(task.prompt)
        total += float(score_task(task, output).score)
    return total / len(tasks)


def run_quant_check(
    *,
    before_gen: Callable[[str], str],
    after_gen: Callable[[str], str],
    tasks_file: str = "",
    task_name: str = "default",
    stub: bool = False,
    tasks: Optional["list[EvalTask]"] = None,
) -> QuantCheckResult:
    """Score the same tasks through both models and return the row.

    ``tasks`` (a list already loaded with :func:`soup_cli.eval.custom.load_eval_tasks`,
    e.g. pre-parsed by the CLI so a bad file is refused before any model is
    loaded) takes precedence; when it is ``None`` the file named by
    ``tasks_file`` is loaded here, as before. Providing neither source, or
    an empty task list, raises ``ValueError``: a check that scores zero
    tasks would report before == after == 0.0 and measure nothing.
    """
    if tasks is None:
        if not tasks_file:
            raise ValueError("run_quant_check needs tasks or tasks_file")

        from soup_cli.eval.custom import load_eval_tasks

        tasks = load_eval_tasks(tasks_file)
    if not tasks:
        raise ValueError("No eval tasks to score")
    # Scoring uses scalar task fields. Copy each task before invoking caller callbacks.
    tasks = [replace(task) for task in tasks]
    before = _score_eval_tasks(tasks, before_gen)
    after = _score_eval_tasks(tasks, after_gen)
    return _quality_result(before, after, task_name=task_name, stub=stub)


def _quality_result(
    before: float, after: float, *, task_name: str = "default", stub: bool = False,
) -> QuantCheckResult:
    delta = after - before
    verdict = classify_delta(delta)
    return QuantCheckResult(
        rows=[QuantCheckRow(
            task=task_name, before=before, after=after,
            delta=delta, verdict=verdict,
        )],
        stub=stub,
    )


def run_performance_quant_check(
    *, before_factory: Callable, after_factory: Callable, tasks: "list[EvalTask]",
    device: str, warmup: int = 1, repeats: int = 3, task_name: str = "default",
) -> QuantCheckResult:
    """Opt-in sequential model lifetimes; quality scoring still uses one answer/task."""
    from soup_cli.eval.quant_performance import compare_performance, measure_model, validate_budgets

    validate_budgets(warmup, repeats)
    if not tasks:
        raise ValueError("No eval tasks to score")
    tasks = [replace(task) for task in tasks]
    before_score, before = measure_model(
        before_factory, tasks, device=device, warmup=warmup, repeats=repeats,
    )
    after_score, after = measure_model(
        after_factory, tasks, device=device, warmup=warmup, repeats=repeats,
    )
    delta = after_score - before_score
    return QuantCheckResult(
        rows=[QuantCheckRow(task_name, before_score, after_score, delta, classify_delta(delta))],
        performance=compare_performance(before, after, warmup=warmup, repeats=repeats),
    )


# ---------------------------------------------------------------------------
# Rich rendering helpers
# ---------------------------------------------------------------------------


def render_table(result: QuantCheckResult) -> "Table":
    """Render a QuantCheckResult as a Rich Table (for the CLI)."""
    from rich.table import Table

    title = "Quant check"
    if result.stub:
        title = "Quant check [yellow](deterministic stub - not a live measurement)[/]"
    table = Table(title=title)
    table.add_column("Task", style="cyan")
    table.add_column("Before", justify="right")
    table.add_column("After", justify="right")
    table.add_column("Delta", justify="right")
    table.add_column("Verdict")
    for row in result.rows:
        verdict = row.verdict
        colored = {
            "OK": f"[green]{verdict}[/]",
            "MINOR": f"[yellow]{verdict}[/]",
            "MAJOR": f"[red]{verdict}[/]",
        }.get(verdict, verdict)
        table.add_row(
            row.task,
            f"{row.before:.3f}",
            f"{row.after:.3f}",
            f"{row.delta:+.3f}",
            colored,
        )
    if result.performance is not None:
        from soup_cli.eval.quant_performance import performance_note, performance_rows

        table.add_section()
        for label, before, after, delta in performance_rows(result.performance):
            table.add_row(label, before, after, delta, "INFO")
        table.caption = performance_note(result.performance)
    return table


def render_markdown(result: QuantCheckResult) -> str:
    lines = []
    if result.stub:
        lines.append(
            "> **Warning**: Deterministic stub scoring — not a live model measurement.\n"
        )
    lines.extend([
        "| Task | Before | After | Delta | Verdict |",
        "|------|--------|-------|-------|---------|",
    ])
    for row in result.rows:
        lines.append(
            f"| {row.task} | {row.before:.3f} | {row.after:.3f} | "
            f"{row.delta:+.3f} | {row.verdict} |"
        )
    if result.performance is not None:
        from soup_cli.eval.quant_performance import performance_note, performance_rows

        lines.extend(["", "| Performance | Before | After | Change |",
                      "|---|---:|---:|---:|"])
        lines.extend(f"| {label} | {before} | {after} | {delta} |"
                     for label, before, after, delta in performance_rows(result.performance))
        lines.extend(["", performance_note(result.performance)])
    return "\n".join(lines)


FORMAT_RENDERERS: dict[str, Callable[[QuantCheckResult], Union["Table", str]]] = {
    "table": render_table,
    "json": lambda r: r.to_json(),
    "markdown": render_markdown,
}


def render(
    result: QuantCheckResult, *, fmt: Literal["table", "json", "markdown"],
) -> Union["Table", str]:
    renderer = FORMAT_RENDERERS.get(fmt)
    if renderer is None:
        raise ValueError(f"unknown format '{fmt}'. Use table | json | markdown")
    return renderer(result)


def ensure_format(fmt: str) -> None:
    """Validate format string, raise ValueError on unknown."""
    if fmt not in FORMAT_RENDERERS:
        raise ValueError(f"unknown format '{fmt}'. Use table | json | markdown")


def make_model_generator(
    model_path: str,
    *,
    max_new_tokens: int = 256,
    temperature: float = 0.0,
    device: Optional[str] = None,
) -> Callable[[str], str]:
    """Return a ``generate_fn(prompt) -> str`` backed by a transformers model.

    Lazy-loaded so the CLI stays cold-start fast. The model is loaded once
    and reused across calls. ``temperature=0`` enables greedy decoding for
    reproducible eval scores.
    """
    if max_new_tokens < 1 or max_new_tokens > 16384:
        raise ValueError("max_new_tokens must be in [1, 16384]")

    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
    load_kwargs = {}
    if device is not None:
        from soup_cli.utils.gpu import resolve_inference_device_map_and_dtype

        device_map, dtype = resolve_inference_device_map_and_dtype(device)
        load_kwargs = {"device_map": device_map, "dtype": dtype}
    model = AutoModelForCausalLM.from_pretrained(
        model_path, trust_remote_code=False, **load_kwargs,
    )
    model.eval()

    def _generate(prompt: str) -> str:
        if not prompt:
            _generate.last_generated_tokens = 0
            return ""
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True)
        if device is not None:
            inputs = {key: value.to(device) for key, value in inputs.items()}
        do_sample = temperature > 0.0
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=max(temperature, 1e-5),
            pad_token_id=tokenizer.eos_token_id,
        )
        # Strip the prompt prefix from the decoded text.
        new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
        _generate.last_generated_tokens = len(new_tokens)
        return tokenizer.decode(new_tokens, skip_special_tokens=True)

    def _close() -> None:
        nonlocal model, tokenizer
        model = None
        tokenizer = None

    _generate.close = _close
    _generate.last_generated_tokens = None
    _generate.max_new_tokens = max_new_tokens
    _generate.device = device or str(getattr(model, "device", "cpu"))
    _generate.dtype = str(getattr(model, "dtype", "unknown"))
    return _generate


def stub_generator(label: str) -> Callable[[str], str]:
    """Return a deterministic stub generator for tests and CI smoke-checks.

    Used when ``--allow-stub`` is passed and live model loading fails.
    """
    def _stub(prompt: str) -> str:  # noqa: ARG001
        return f"[stub:{label}]"
    return _stub


# ---------------------------------------------------------------------------
# Path containment (realpath + commonpath)
# ---------------------------------------------------------------------------


def is_under_cwd(path: Path) -> bool:
    """Backwards-compat alias — use :func:`soup_cli.utils.paths.is_under_cwd`."""
    return _is_under_cwd(path)


def resolve_model_ref(
    ref: str, *, kinds: Optional[tuple[str, ...]] = None,
) -> Optional[str]:
    """Resolve ``registry://<id>`` to an artifact path, or pass through a file.

    When ``kinds`` is provided, only artifacts whose ``kind`` field matches
    are returned. This prevents picking the wrong artifact when an entry
    has multiple attachments (e.g. adapter + GGUF + safetensors).
    """
    if ref.startswith("registry://"):
        from soup_cli.registry.store import RegistryStore

        with RegistryStore() as store:
            eid = store.resolve(ref)
            if eid is None:
                return None
            arts = store.get_artifacts(eid)
        if not arts:
            return None
        if kinds:
            filtered = [a for a in arts if a.get("kind") in kinds]
            if not filtered:
                return None
            return filtered[0]["path"]
        return arts[0]["path"]
    return ref
