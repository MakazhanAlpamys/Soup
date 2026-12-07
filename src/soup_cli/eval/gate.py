"""Eval-Gated Training (v0.26.0 Part B).

Declarative ``evals/gate.yaml`` suites define per-task thresholds; the gate
runs them at epoch boundaries during training (or post-hoc via
``soup eval gate``) and surfaces pass / fail / regression verdicts.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal, Mapping, Optional

import yaml
from pydantic import BaseModel, Field, ValidationError, field_validator

from soup_cli import __version__
from soup_cli.eval.results import newest_eval_rows
from soup_cli.utils.paths import atomic_write_text, is_under_cwd
from soup_cli.utils.redaction import parse_url_with_safe_error, url_without_userinfo
from soup_cli.utils.yaml_limits import (
    MAX_CONFIG_BYTES,
    duplicate_keys_in_sequence_mappings,
    load_yaml_limited,
    read_text_limited,
)

logger = logging.getLogger(__name__)

# Envelope keys for stamped baseline files (#404).
_BASELINE_SCORES_KEY = "scores"
_BASELINE_PROVENANCE_KEY = "provenance"
_STAMP_SOUP_VERSION = "soup_version"
_STAMP_SCORER_REVISION = "scorer_revision"


@dataclass(frozen=True)
class GateTaskResult:
    name: str
    score: Optional[float]
    threshold: float
    baseline: Optional[float]
    delta: Optional[float]
    passed: bool
    error: Optional[str] = None


@dataclass(frozen=True)
class GateResult:
    passed: bool
    regression: bool
    task_results: list[GateTaskResult]


_THRESHOLD_MIN = 0.0
_THRESHOLD_MAX = 1000.0
_VALID_SCORERS = ("exact", "contains", "answer", "regex", "semantic")


class GateTask(BaseModel):
    """One gate task — e.g. a custom eval + threshold."""

    type: Literal["judge", "custom", "benchmark"] = Field(
        description="Task type: judge | custom | benchmark",
    )
    name: str = Field(description="Task name (used as baseline key)")
    threshold: float = Field(
        ge=_THRESHOLD_MIN, le=_THRESHOLD_MAX,
        description="Minimum score to pass (scale depends on scorer)",
    )
    # type=custom
    tasks: Optional[str] = Field(
        default=None, description="JSONL file of custom eval tasks",
    )
    scorer: Optional[Literal[*_VALID_SCORERS]] = Field(
        default=None, description="Scorer for type=custom",
    )
    # type=judge
    prompts: Optional[str] = Field(
        default=None, description="JSONL prompts for LLM judge",
    )
    judge_model: Optional[str] = Field(
        default=None, description="Judge model URL (e.g. ollama://llama3.1)",
    )
    # type=benchmark
    benchmark: Optional[str] = Field(
        default=None, description="Registered benchmark id (e.g. mini_mmlu)",
    )

    @field_validator("threshold", mode="before")
    @classmethod
    def _numeric_threshold(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("threshold must be a number, not a boolean")
        return value

    @field_validator("name")
    @classmethod
    def _valid_name(cls, value: str) -> str:
        # Same rule as the baseline writer (stamp_baseline_scores) so a
        # suite that could never be stored under --write-baseline is
        # refused at load time, before any model setup (#3122).
        if not value or "\x00" in value:
            raise ValueError("task name must be non-empty and null-free")
        return value

    @field_validator("tasks", "prompts")
    @classmethod
    def _clean_path_fields(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        if "\x00" in value:
            raise ValueError("path field contains null byte")
        return value

    @field_validator("judge_model")
    @classmethod
    def _valid_judge_url(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        # A private IP literal is refused when the suite is parsed, so a
        # suite file cannot name one any more than --judge-model can.
        # (Kept inline here: the net-guard contract test requires this
        # validator itself to call the shared refusal.)
        from soup_cli.utils.net_guard import refuse_private_ip_literal

        parsed = parse_url_with_safe_error(value, label="judge_model URL")
        if parsed.scheme == "https":
            refuse_private_ip_literal(parsed.hostname, label="judge_model URL")
        return _check_judge_model_url(value)


def _check_judge_model_url(value: Optional[str]) -> Optional[str]:
    # Allowlist of schemes — SSRF hardening consistent with the project.
    from soup_cli.utils.net_guard import LOOPBACK_HOSTS, refuse_private_ip_literal

    parsed = parse_url_with_safe_error(value, label="judge_model URL")

    if parsed.scheme == "ollama":
        return value

    if parsed.scheme == "https":
        # A private IP literal is refused when the suite is parsed, so a
        # suite file cannot name one any more than --judge-model can.
        refuse_private_ip_literal(parsed.hostname, label="judge_model URL")
        return value

    if parsed.scheme == "http" and parsed.hostname in LOOPBACK_HOSTS:
        return value

    raise ValueError(
        f"judge_model URL '{url_without_userinfo(value)}' uses disallowed scheme - "
        "use ollama://, https://, or http://localhost"
    )


class EvalSuite(BaseModel):
    """Parsed ``evals/gate.yaml``."""

    suite: str = Field(description="Suite name for display / logs")
    tasks: list[GateTask] = Field(default_factory=list)


class MalformedSuiteError(ValueError):
    """Invalid YAML syntax, root shape or top-level key that must abort training setup."""


class JudgeJSONLError(ValueError):
    """Judge prompts JSONL could not be parsed (coordinates included)."""


def _require_gate_tasks(suite: EvalSuite) -> None:
    if not suite.tasks:
        raise ValueError(
            f"eval-gate suite {suite.suite!r} field 'tasks' must contain at least one task"
        )
    names: set[str] = set()
    for index, task in enumerate(suite.tasks):
        if not isinstance(task.name, str) or not task.name or "\x00" in task.name:
            raise ValueError(
                f"eval-gate suite {suite.suite!r} field tasks[{index}].name "
                "must be a non-empty, null-free string"
            )
        # Same bounds as GateTask, for values assigned after load (#3170).
        threshold = task.threshold
        try:
            finite = not isinstance(threshold, bool) and math.isfinite(threshold)
        except (TypeError, OverflowError):
            finite = False
        if not finite or not _THRESHOLD_MIN <= threshold <= _THRESHOLD_MAX:
            try:
                shown = repr(threshold)
            except ValueError:
                # repr of a very large int refuses past 4300 digits.
                shown = f"<{type(threshold).__name__} too large to display>"
            raise ValueError(
                f"eval-gate suite {suite.suite!r} task {task.name!r} threshold "
                f"{shown} must be a finite number within "
                f"{_THRESHOLD_MIN}-{_THRESHOLD_MAX}"
            )
        if task.scorer is not None and task.scorer not in _VALID_SCORERS:
            raise ValueError(
                f"eval-gate suite {suite.suite!r} task {task.name!r} scorer "
                f"{task.scorer!r} must be one of "
                + ", ".join(repr(name) for name in _VALID_SCORERS)
            )
        if task.name in names:
            raise ValueError(
                f"eval-gate suite {suite.suite!r} repeats task name {task.name!r}"
            )
        names.add(task.name)
        # #3241: a judge_model assigned after the suite is parsed is re-checked
        # with the load-time rule, before any generator call in run_gate.
        if task.judge_model is not None:
            _check_judge_model_url(task.judge_model)


def _suite_error_location(loc: tuple[object, ...]) -> str:
    """Render a pydantic error location as ``tasks[0].name``."""
    rendered: list[str] = []
    for part in loc:
        if isinstance(part, int) and rendered:
            rendered[-1] = f"{rendered[-1]}[{part}]"
        elif isinstance(part, int):
            rendered.append(f"[{part}]")
        else:
            rendered.append(str(part))
    return ".".join(rendered)


def _suite_validation_message(path: str, exc: ValidationError, *, empty: bool) -> str:
    """Name the suite file and each field a pydantic refusal is about.

    An empty document only fails ``suite`` (``tasks`` has a default), so say
    what to write instead of repeating that one missing field.
    """
    if empty:
        return (
            f"eval-gate suite '{path}' is empty: it needs 'suite' (a name) "
            "and 'tasks' (a list of tasks)"
        )
    pieces: list[str] = []
    for err in exc.errors():
        loc = _suite_error_location(tuple(err["loc"]))
        if err["type"] == "missing":
            pieces.append(f"{(loc or 'value')!r} is required")
            continue
        # A validator's own text comes from the original exception in ``ctx``;
        # anything else (a field-type refusal) already reads fine verbatim.
        ctx_error = err.get("ctx", {}).get("error")
        msg = str(ctx_error) if ctx_error is not None else str(err["msg"])
        pieces.append(f"{loc}: {msg}" if loc else msg)
    detail = "; ".join(pieces)
    return f"eval-gate suite '{path}': {detail}"


def load_suite(path: str) -> EvalSuite:
    """Load and validate an eval suite from disk."""
    suite_path = Path(path)
    if not is_under_cwd(suite_path):
        raise ValueError(
            f"eval-gate suite '{path}' is outside cwd - refusing to load"
        )
    if not suite_path.exists():
        raise FileNotFoundError(f"eval-gate suite not found: {path}")
    try:
        what = f"eval-gate suite '{path}'"
        source = read_text_limited(suite_path, what, max_bytes=MAX_CONFIG_BYTES)
        raw = load_yaml_limited(source, what, max_bytes=MAX_CONFIG_BYTES)
        duplicates = duplicate_keys_in_sequence_mappings(
            source,
            what,
            sequence_key="tasks",
            max_bytes=MAX_CONFIG_BYTES,
        )
        if duplicates:
            key, line = duplicates[0]
            raise MalformedSuiteError(
                f"eval-gate suite '{path}' has duplicate key {key!r} "
                f"in a task mapping on line {line}"
            )
    except yaml.YAMLError as exc:
        raise MalformedSuiteError(
            f"eval-gate suite '{path}' is not valid YAML: {exc}"
        ) from exc
    if raw is None:
        data: dict[str, object] = {}
    elif not isinstance(raw, Mapping):
        actual = type(raw).__name__
        raise MalformedSuiteError(
            f"eval-gate suite '{path}' must be a mapping with 'suite' and 'tasks', "
            f"got a {actual}"
        )
    else:
        data = dict(raw)
    empty = raw is None
    for key in data:
        if not isinstance(key, str):
            raise MalformedSuiteError(
                f"eval-gate suite '{path}' has a non-string key {key!r}; "
                "top-level keys must be strings"
            )
    # #2295: a plain ValueError (not MalformedSuiteError) so the training hook
    # keeps warning and leaves the gate inert. The message names the file and
    # each failing field; the chained pydantic report is suppressed so an
    # uncaught SDK traceback does not surface its documentation URL either.
    try:
        suite = EvalSuite(**data)
    except ValidationError as exc:
        raise ValueError(
            _suite_validation_message(path, exc, empty=empty)
        ) from None
    _require_gate_tasks(suite)
    return suite


def current_baseline_stamp() -> dict[str, object]:
    """Soup version + bundled-scorer revision for a baseline provenance stamp."""
    from soup_cli.eval.gate_suites import BUNDLED_SCORER_REVISION

    return {
        _STAMP_SOUP_VERSION: str(__version__),
        _STAMP_SCORER_REVISION: int(BUNDLED_SCORER_REVISION),
    }


def _finite_score(value: object, *, name: str, context: str) -> float:
    """Convert and validate that a score is a finite float (#1865)."""
    try:
        fval = float(value)  # type: ignore[arg-type]
    except OverflowError as exc:
        raise ValueError(
            f"{context}: score for {name!r} is out of range (must be finite)"
        ) from exc
    if not math.isfinite(fval):
        raise ValueError(
            f"{context}: score for {name!r} must be finite"
        )
    return fval


def stamp_baseline_scores(scores: Mapping[str, float]) -> dict[str, object]:
    """Build the stamped baseline envelope (shared writer helper, #404).

    Every Soup producer of a ``--baseline`` JSON file must go through this
    helper (or :func:`write_baseline_file`) so the stamp cannot drift between
    commands.
    """
    if not isinstance(scores, Mapping):
        raise TypeError(f"scores must be a mapping, got {type(scores).__name__}")
    clean: dict[str, float] = {}
    for key, value in scores.items():
        name = str(key)
        if not name or "\x00" in name:
            raise ValueError("baseline score names must be non-empty and null-free")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(
                f"baseline score for {name!r} must be a number, "
                f"got {type(value).__name__}"
            )
        clean[name] = _finite_score(value, name=name, context="baseline score")
    return {
        _BASELINE_SCORES_KEY: clean,
        _BASELINE_PROVENANCE_KEY: current_baseline_stamp(),
    }


def write_baseline_file(path: str, scores: Mapping[str, float]) -> str:
    """Atomically write a stamped baseline JSON file. Returns the path.

    Refuses an empty score map so a stub / failed gate run cannot mint a
    stamped baseline that looks authoritative (#404 / #485). Reading an old
    empty baseline file remains silent via :func:`resolve_baseline`.
    """
    if not isinstance(scores, Mapping):
        raise TypeError(f"scores must be a mapping, got {type(scores).__name__}")
    if len(scores) == 0:
        raise ValueError(
            "refusing to write an empty baseline (no scored tasks); "
            "re-run with a model that produces scores"
        )
    payload = stamp_baseline_scores(scores)
    return atomic_write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        path,
        field="baseline",
    )


def _unique_baseline_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"invalid JSON in baseline file: duplicate JSON object key {key!r}")
        obj[key] = value
    return obj


def _coerce_score_map(raw: Mapping[object, object], *, context: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for key, value in raw.items():
        name = str(key)
        if not name:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(
                f"{context}: score for {name!r} must be a number, "
                f"got {type(value).__name__}"
            )
        out[name] = _finite_score(value, name=name, context=context)
    return out


def _is_stamped_envelope(data: Mapping[object, object]) -> bool:
    if _BASELINE_SCORES_KEY not in data:
        return False
    if not isinstance(data.get(_BASELINE_SCORES_KEY), Mapping):
        return False
    # Envelope keys only — a flat map that happens to include a "scores"
    # numeric entry stays legacy.
    return set(data.keys()) <= {_BASELINE_SCORES_KEY, _BASELINE_PROVENANCE_KEY}


def _envelope_extra_keys(data: Mapping[object, object]) -> list[str]:
    """Extra top-level keys on a scores+provenance-shaped payload."""
    if _BASELINE_SCORES_KEY not in data:
        return []
    if not isinstance(data.get(_BASELINE_SCORES_KEY), Mapping):
        return []
    return sorted(
        str(k)
        for k in data.keys()
        if k not in {_BASELINE_SCORES_KEY, _BASELINE_PROVENANCE_KEY}
    )


def _provenance_warning(provenance: object) -> Optional[str]:
    """Return a single warning message, or None when the stamp matches."""
    from soup_cli.eval.gate_suites import BUNDLED_SCORER_REVISION

    if not isinstance(provenance, Mapping):
        return (
            "--baseline has unknown provenance (no scorer/version stamp). "
            "Re-measure the baseline with the current Soup so both sides share "
            "one scorer scale."
        )
    raw_rev = provenance.get(_STAMP_SCORER_REVISION)
    if raw_rev is None:
        return (
            "--baseline has unknown provenance (no scorer_revision). "
            "Re-measure the baseline with the current Soup so both sides share "
            "one scorer scale."
        )
    if isinstance(raw_rev, bool) or not isinstance(raw_rev, int):
        return (
            "--baseline provenance scorer_revision is malformed; treating it as "
            "unknown provenance. Re-measure the baseline."
        )
    if int(raw_rev) != int(BUNDLED_SCORER_REVISION):
        return (
            f"--baseline scorer_revision={int(raw_rev)} does not match the "
            f"running Soup (scorer_revision={int(BUNDLED_SCORER_REVISION)}). "
            "The stored scores may be on a different scale — re-measure the "
            "baseline, or drop mismatched names from it to force a live base run."
        )
    return None


def _emit_baseline_warning(
    message: str,
    *,
    warn: Optional[Callable[[str], None]],
) -> None:
    if warn is not None:
        warn(message)
        return
    logger.warning("%s", message)


def _row_provenance(row: Mapping[str, object]) -> Optional[dict[str, object]]:
    """Best-effort stamp from one eval_results row's ``details_json``."""
    raw = row.get("details_json")
    if not raw:
        return None
    try:
        details = json.loads(raw) if isinstance(raw, str) else raw
    except (TypeError, ValueError, json.JSONDecodeError):
        return None
    if not isinstance(details, Mapping):
        return None
    prov = details.get(_BASELINE_PROVENANCE_KEY)
    if isinstance(prov, Mapping):
        return dict(prov)
    return None


def resolve_baseline(
    spec: Optional[str],
    *,
    warn: Optional[Callable[[str], None]] = None,
) -> dict[str, float]:
    """Resolve a baseline specifier to a ``{task_name: score}`` map.

    - ``None`` / ``""``: return empty map
    - ``registry://<id>``: look up eval_results for that entry via the
      experiment tracker, keyed by benchmark
    - filesystem path: JSON mapping of ``{name: score}`` **or** a stamped
      envelope ``{"scores": {...}, "provenance": {...}}`` (#404)

    Provenance is checked on read. A correctly stamped baseline matching the
    running scorer revision is silent. An unstamped (pre-existing) baseline
    warns about unknown provenance, and a stamp whose ``scorer_revision``
    disagrees warns about the mismatch. A file baseline warns at most once;
    a registry baseline warns once per distinct problem and names the
    affected benchmarks.
    """
    if not spec:
        return {}

    if spec.startswith("registry://"):
        from soup_cli.registry.store import RegistryStore

        ref = spec[len("registry://"):]
        with RegistryStore() as store:
            # ``resolve`` strips the scheme itself; pass the raw ref so the
            # error path below reports what the user typed.
            entry_id = store.resolve(ref)
            if entry_id is None:
                raise ValueError(
                    f"registry baseline not found: {ref} (use `soup registry list`)"
                )
            rows = store.get_eval_results(entry_id)
        newest = {
            row["benchmark"]: row
            for row in newest_eval_rows(rows)
        }
        scores = _coerce_score_map(
            {name: row["score"] for name, row in newest.items()},
            context="registry baseline",
        )
        # Registry rows predate the stamp (or carry it inside details_json).
        # Checked per benchmark: re-measuring one benchmark says nothing about
        # the scale of another that was not re-measured. Benchmarks sharing a
        # problem share one warning, which names them.
        stale: dict[str, list[str]] = {}
        for name, row in newest.items():
            message = _provenance_warning(_row_provenance(row))
            if message is not None:
                stale.setdefault(message, []).append(name)
        for message, names in stale.items():
            _emit_baseline_warning(
                f"{message} Affected benchmark(s): {', '.join(sorted(names))}.",
                warn=warn,
            )
        return scores

    # Filesystem path
    baseline_path = Path(spec)
    if not is_under_cwd(baseline_path):
        raise ValueError(
            f"baseline file '{spec}' is outside cwd - refusing to load"
        )
    if not baseline_path.exists():
        raise FileNotFoundError(f"baseline file not found: {spec}")
    try:
        data = json.loads(
            baseline_path.read_text(encoding="utf-8"),
            object_pairs_hook=_unique_baseline_object,
        )
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in baseline file: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(
            f"baseline file must be a JSON object mapping name -> score; "
            f"got {type(data).__name__}"
        )

    # Stamped envelope (exact keys) OR scores-mapping with unsupported extras.
    # Extras warn and are ignored so an unrelated numeric ValueError cannot
    # hide the operator-facing message (#404 review MEDIUM 5).
    if isinstance(data.get(_BASELINE_SCORES_KEY), Mapping):
        extra = _envelope_extra_keys(data)
        if extra and not _is_stamped_envelope(data):
            _emit_baseline_warning(
                "--baseline envelope has unsupported extra key(s): "
                f"{', '.join(extra)}. Keep only 'scores' and 'provenance' "
                "(remove the extras) so the file matches the stamped baseline "
                "contract.",
                warn=warn,
            )
        if _is_stamped_envelope(data) or extra:
            scores = _coerce_score_map(
                data[_BASELINE_SCORES_KEY], context="baseline scores"
            )
            message = _provenance_warning(data.get(_BASELINE_PROVENANCE_KEY))
            if message is not None and scores:
                _emit_baseline_warning(message, warn=warn)
            return scores

    # Legacy flat ``{name: score}`` — unknown provenance (#404).
    scores = _coerce_score_map(data, context="baseline file")
    if scores:
        _emit_baseline_warning(
            "--baseline has unknown provenance (unstamped pre-existing file). "
            "Re-measure the baseline with the current Soup so both sides share "
            "one scorer scale.",
            warn=warn,
        )
    return scores


def lost_baseline_coverage(
    scores: Mapping[str, float],
    *,
    required: set[str],
    reference: Mapping[str, float],
    output: str,
) -> list[str]:
    """Tasks whose baseline coverage this write would drop (#2951).

    ``reference`` is the map the run compared against (a ``--baseline`` file or
    ``registry://`` entry), and ``output`` is the file about to be replaced. A
    task the suite still runs that either source already covers, but this run
    could not score, must not disappear from the baseline: the next run would
    have nothing to compare it with, so a regression there would pass.

    The output path is read with the same rules as ``--baseline``; an absent or
    unreadable file counts as no prior coverage, so a corrupt baseline can still
    be replaced.
    """
    if not scores:
        return []
    prior = {name for name in reference if name in required}
    try:
        previous = resolve_baseline(output, warn=lambda _message: None)
    except (FileNotFoundError, ValueError, OSError):
        previous = {}
    prior.update(name for name in previous if name in required)
    return sorted(prior - set(scores))


def _parse_judge_url(judge_model: str) -> tuple[str, str, Optional[str]]:
    """Split a ``judge_model`` URL into ``(provider, model, api_base)``.

    Examples:
      ``ollama://llama3.1`` -> ("ollama", "llama3.1", None)
      ``http://localhost:8000/Qwen2.5`` -> ("server", "Qwen2.5", "http://localhost:8000")
      ``https://api.openai.com/gpt-4o-mini`` -> ("openai", "gpt-4o-mini", "https://api.openai.com")
      ``https://judge.example.com/m`` -> ("server", "m", "https://judge.example.com")
    """

    parsed = parse_url_with_safe_error(judge_model)
    shown = url_without_userinfo(judge_model)

    if parsed.scheme == "ollama":
        return ("ollama", judge_model[len("ollama://"):], None)

    # One loopback set for every outbound gate (#1548): the shared
    # net_guard.LOOPBACK_HOSTS decides ::1 once, here and in every caller.
    from soup_cli.utils.net_guard import LOOPBACK_HOSTS

    if parsed.scheme == "https":
        # Only the OpenAI API host is given the OpenAI provider (and so
        # OPENAI_API_KEY); any other https judge is an OpenAI-compatible
        # server called without that key.
        if (parsed.hostname or "").lower() == "api.openai.com":
            default_provider = "openai"
        else:
            default_provider = "server"
    elif (
        parsed.scheme == "http"
        and parsed.hostname in LOOPBACK_HOSTS
    ):
        default_provider = "server"
    elif parsed.scheme == "http":
        # #2190 — http itself is accepted; what is refused is cleartext to a remote host.
        raise ValueError(
            f"judge_model '{shown}' uses http to a host that is not loopback; "
            f"http is accepted for a loopback host only ({', '.join(sorted(LOOPBACK_HOSTS))}). "
            "Use https://, ollama:// or a loopback http:// URL instead"
        )
    else:
        # In a bare credential spelling, urllib interprets the username as a scheme.
        scheme = parsed.scheme
        if shown != judge_model and not shown.lstrip().lower().startswith(f"{scheme}:/"):
            scheme = ""
        raise ValueError(
            f"judge_model '{shown}' uses unsupported scheme '{scheme}'; "
            "accepted: https://, ollama:// or http:// to a loopback host"
        )

    try:
        base, model = judge_model.rsplit("/", 1)
    except ValueError as exc:
        raise ValueError(
            f"judge_model '{shown}' missing model id"
        ) from exc

    if not model:
        raise ValueError(
            f"judge_model '{shown}' missing model id"
        )

    return (default_provider, model, base)

def _run_judge_task(
    task: GateTask, generate_fn: Callable[[str], str],
) -> float:
    """Run a type=judge task. Generates a completion per prompt, then asks
    the judge model to score the (prompt, response) pair according to the
    evaluator's rubric. Aggregate score is normalised to [0, 1] via min-max.
    """
    if not task.prompts:
        raise ValueError(f"task '{task.name}' is type=judge but 'prompts' is missing")
    if not task.judge_model:
        raise ValueError(
            f"task '{task.name}' is type=judge but 'judge_model' is missing"
        )

    prompts_path = Path(task.prompts)
    if not is_under_cwd(prompts_path):
        raise ValueError(f"prompts file '{task.prompts}' is outside cwd")
    if not prompts_path.exists():
        raise FileNotFoundError(f"prompts file not found: {task.prompts}")

    from soup_cli.eval.judge import JudgeEvaluator

    provider, model, api_base = _parse_judge_url(task.judge_model)
    evaluator = JudgeEvaluator(provider=provider, model=model, api_base=api_base)

    validated_rows: list[tuple[str, str]] = []
    with prompts_path.open("r", encoding="utf-8") as fh:
        for line_number, raw_line in enumerate(fh, start=1):
            row_text = raw_line.rstrip("\r\n")
            stripped = row_text.strip()
            if not stripped:
                continue
            try:
                # Keep the base behavior of parsing surrounding whitespace
                # (including NBSP and other unicode blanks) away, but feed the
                # decoder the content padded back to the same width with ASCII
                # spaces so its column coordinates match the physical row.
                leading = len(row_text) - len(row_text.lstrip())
                trailing = len(row_text) - len(stripped) - leading
                row = json.loads(" " * leading + stripped + " " * trailing)
            except json.JSONDecodeError as exc:
                raise JudgeJSONLError(
                    f"judge task {task.name!r} file {task.prompts!r} "
                    f"line {line_number} column {exc.colno}: {exc.msg}"
                ) from exc
            if not isinstance(row, dict):
                raise ValueError(
                    f"judge task {task.name!r} file {task.prompts!r} line {line_number}: "
                    f"row must be an object, got {type(row).__name__}"
                )
            prompt = row.get("prompt", "")
            if not isinstance(prompt, str):
                raise ValueError(
                    f"judge task {task.name!r} file {task.prompts!r} line {line_number}: "
                    f"field 'prompt' must be a string, got {type(prompt).__name__}"
                )
            category = row.get("category", "default")
            if not isinstance(category, str):
                raise ValueError(
                    f"judge task {task.name!r} file {task.prompts!r} line {line_number}: "
                    f"field 'category' must be a string, got {type(category).__name__}"
                )
            validated_rows.append((prompt, category))

    if not validated_rows:
        raise ValueError(f"No judge prompts found in {task.prompts} for task '{task.name}'")

    items: list[dict] = []
    for prompt, category in validated_rows:
        # #3710: a non-string generator result is not model text. Handing it
        # to the judge would format it as text (a missing result becomes the
        # string "None") and the gate could record a score for it. Refuse it
        # here instead: the task stays unscored with a diagnostic, the gate
        # fails, and the CLI's --write-baseline path keeps the existing
        # baseline. An empty string is valid text and keeps its behavior.
        response = generate_fn(prompt)
        if not isinstance(response, str):
            raise ValueError(
                f"task '{task.name}' judge generation for prompt {prompt[:40]!r} "
                f"returned {type(response).__name__}, expected a string"
            )
        items.append({
            "prompt": prompt,
            "response": response,
            "category": category,
        })

    results = evaluator.evaluate_batch(items)
    # Normalise to [0, 1] using the judge's ACTUAL rubric scale (DEFAULT_RUBRIC
    # is 1-5, not 1-10), via min-max so the rubric floor maps to 0.0.
    scale = evaluator.rubric.get("scale", {}) if isinstance(evaluator.rubric, dict) else {}
    if not isinstance(scale, dict):
        scale = {}

    def _num(value: object, default: float) -> float:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
        return default

    scale_min = _num(scale.get("min", 1), 1.0)
    scale_max = _num(scale.get("max", 5), 5.0)
    span = scale_max - scale_min

    overall = float(getattr(results, "overall_score", scale_min))
    if span > 0:
        normalized = (overall - scale_min) / span
    else:
        normalized = overall
    return max(0.0, min(1.0, normalized))


def _run_benchmark_task(
    task: GateTask, generate_fn: Callable[[str], str],
) -> float:
    """Run a type=benchmark task using the existing forgetting-mini-benchmark."""
    if not task.benchmark:
        raise ValueError(
            f"task '{task.name}' is type=benchmark but 'benchmark' is missing"
        )
    from soup_cli.eval.forgetting import ForgettingDetector

    detector = ForgettingDetector(
        generate_fn=generate_fn,
        benchmark=task.benchmark,
    )
    score = detector.run_baseline()
    if detector.failed_generations == len(detector.benchmark):
        raise ValueError(
            f"Task {task.name!r} has no successful generations for benchmark "
            f"{task.benchmark!r} ({detector.failed_generations} failed)"
        )
    return max(0.0, min(1.0, float(score)))


def _run_custom_task(
    task: GateTask, generate_fn: Callable[[str], str],
) -> float:
    """Run a type=custom task and return its aggregate score in [0, 1]."""
    from dataclasses import replace

    from soup_cli.eval.custom import load_eval_tasks, require_single_answer, score_task

    if not task.tasks:
        raise ValueError(f"task '{task.name}' is type=custom but 'tasks' is missing")
    # #3189: same containment rule as the suite file, baseline and judge
    # prompts — a custom tasks file outside the working directory is refused
    # here, at run time, so a value assigned after load is refused too.
    tasks_path = Path(task.tasks)
    if not is_under_cwd(tasks_path):
        raise ValueError(
            f"task '{task.name}' tasks file '{task.tasks}' "
            "is outside cwd - refusing to load"
        )
    # The loader only takes the scorer as a hint; the override and its checks are here.
    tasks = load_eval_tasks(task.tasks, graded_by=task.scorer)
    if not tasks:
        return 0.0
    # Override scoring if the suite specified one (EvalTask.scoring field)
    if task.scorer == "answer":
        for row, eval_task in enumerate(tasks, start=1):
            require_single_answer(eval_task.expected, f"task '{task.name}' row {row}")
    if task.scorer is not None:
        tasks = [replace(t, scoring=task.scorer) for t in tasks]
    total = 0.0
    for eval_task in tasks:
        output = generate_fn(eval_task.prompt)
        result = score_task(eval_task, output)
        total += float(result.score)
    return total / len(tasks)


def run_gate(
    suite: EvalSuite,
    *,
    generate_fn: Callable[[str], str],
    baseline: Optional[dict[str, float]] = None,
    regression_threshold: float = 0.05,
) -> GateResult:
    """Run every task in ``suite`` and return an aggregate verdict.

    ``generate_fn`` accepts a prompt and returns the model output. Injecting
    this keeps the gate testable without a live model.
    """
    if baseline is None:
        baseline = {}
    elif not isinstance(baseline, Mapping):
        raise TypeError(f"baseline must be a mapping, got {type(baseline).__name__}")
    for base_name, base_val in baseline.items():
        if isinstance(base_val, bool) or not isinstance(base_val, (int, float)):
            raise TypeError(
                f"baseline score for {base_name!r} must be a number, "
                f"got {type(base_val).__name__}"
            )
        _finite_score(
            base_val,
            name=str(base_name),
            context="baseline score",
        )
    _require_gate_tasks(suite)
    try:
        finite_threshold = math.isfinite(regression_threshold)
    except OverflowError:
        finite_threshold = False
    if not finite_threshold:
        raise ValueError("regression_threshold must be finite")
    task_results: list[GateTaskResult] = []
    any_regressed = False
    any_failed_threshold = False

    for task in suite.tasks:
        score: Optional[float]
        error: Optional[str] = None
        try:
            if task.type == "custom":
                score = _run_custom_task(task, generate_fn)
            elif task.type == "judge":
                score = _run_judge_task(task, generate_fn)
            elif task.type == "benchmark":
                score = _run_benchmark_task(task, generate_fn)
            else:
                # Pydantic Literal already restricts task.type, so this is a
                # belt-and-braces fallthrough.
                raise ValueError(f"unknown task type: {task.type}")
        except JudgeJSONLError as exc:
            score = None
            error = f"invalid JSONL: {exc}"
        except (ValueError, FileNotFoundError, OSError, RuntimeError) as exc:
            score = None
            error = str(exc)
        except Exception as exc:  # noqa: BLE001 — surface as score=None, never silent pass
            score = None
            error = f"{type(exc).__name__}: {exc}"

        if score is None:
            # Failed evaluation never silently passes the gate.
            passed_threshold = False
            base_score = baseline.get(task.name)
            delta = None
            regressed = False
        else:
            passed_threshold = score >= task.threshold
            base_score = baseline.get(task.name)
            delta = None
            regressed = False
            if base_score is not None:
                delta = score - base_score
                if delta < -abs(regression_threshold):
                    regressed = True

        if not passed_threshold:
            any_failed_threshold = True
        if regressed:
            any_regressed = True

        task_results.append(GateTaskResult(
            name=task.name,
            score=score,
            threshold=task.threshold,
            baseline=base_score,
            delta=delta,
            passed=passed_threshold and not regressed,
            error=error,
        ))

    return GateResult(
        passed=not (any_failed_threshold or any_regressed),
        regression=any_regressed,
        task_results=task_results,
    )
