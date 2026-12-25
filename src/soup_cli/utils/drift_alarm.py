"""Online-eval drift alarm — rolling KL on output-token distribution.

v0.63.0 Part E — pages when the FT-time reference distribution diverges
from the live production distribution by more than `threshold` KL. Optional
webhook (`--slack-url` / `--discord-url`) composes with v0.30 OpenTelemetry
export so drift events flow into existing observability pipelines.

Why token-distribution KL (not perplexity):
- Perplexity needs the live model — too expensive at every request.
- A whitespace-tokenised output distribution is cheap to maintain, runs in
  ms over a day of traces, and surfaces both behavioural drift ("model now
  outputs JSON when it used to output prose") AND vocabulary drift ("model
  has started repeating the same 20 phrases").

Signal interpretation:
- KL < 0.05: normal drift band, no alert.
- KL 0.05 - 0.2: minor drift, worth a glance.
- KL >= 0.2: major drift, page on-call.

We pick a default threshold of 0.2 to match v0.43.0 Part B `classify_kl_delta`
quant-check thresholds; operators can tune via --threshold.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from typing import Iterable, Mapping, Tuple

from soup_cli.utils.paths import is_under_cwd

# Webhook helpers were lifted into the shared ``utils/webhooks`` module in
# v0.71.5 #207 so every production-trace command can offer --slack-url /
# --discord-url. Re-exported here for back-compat (callers + tests that import
# ``validate_webhook_url`` / ``post_webhook`` from ``drift_alarm``).
from soup_cli.utils.webhooks import post_webhook, validate_webhook_url

_MAX_REFERENCE_ROWS = 1_000_000
_MAX_TEXT_LEN = 1_000_000  # 1 MB / row
# Default smoothing constant for the KL kernel (Laplace-style add-epsilon
# to defend against `log(0)` when a token in `p` is absent from `q`).
_EPS = 1e-9


@dataclass(frozen=True)
class DriftReport:
    """Result of one drift-check pass."""

    kl_divergence: float
    threshold: float
    drift_detected: bool
    n_reference: int
    n_live: int
    top_drift_tokens: Tuple[Tuple[str, float], ...]

    def __post_init__(self) -> None:
        if self.kl_divergence < 0.0:
            raise ValueError("kl_divergence must be >= 0")
        if not math.isfinite(self.kl_divergence):
            raise ValueError("kl_divergence must be finite")
        if self.threshold <= 0:
            raise ValueError("threshold must be > 0")
        if self.n_reference < 0:
            raise ValueError("n_reference must be >= 0")
        if self.n_live < 0:
            raise ValueError("n_live must be >= 0")


def validate_threshold(value: object) -> float:
    """Validate ``threshold`` is a finite positive float."""
    if isinstance(value, bool):
        raise TypeError("threshold must be number, not bool")
    if not isinstance(value, (int, float)):
        raise TypeError(
            f"threshold must be number, got {type(value).__name__}"
        )
    f_val = float(value)
    if not math.isfinite(f_val):
        raise ValueError("threshold must be finite (no NaN / Inf)")
    if f_val <= 0.0:
        raise ValueError(f"threshold must be > 0, got {f_val}")
    if f_val > 100.0:
        raise ValueError(f"threshold must be <= 100, got {f_val}")
    return f_val


def compute_token_distribution(rows: Iterable[object]) -> Mapping[str, float]:
    """Compute a normalised whitespace-token frequency distribution.

    Returns a dict mapping token -> probability summing to 1.0 (empty dict
    when no usable tokens). Skips non-string rows silently to tolerate
    messy JSONL inputs.
    """
    if isinstance(rows, str):
        raise TypeError("rows must be an iterable of strings, not str")
    try:
        iterator = iter(rows)
    except TypeError as exc:
        raise TypeError(
            f"rows must be iterable, got {type(rows).__name__}"
        ) from exc

    counts: dict[str, int] = {}
    total = 0
    for row in iterator:
        if not isinstance(row, str):
            continue
        text = row if len(row) <= _MAX_TEXT_LEN else row[:_MAX_TEXT_LEN]
        for token in text.split():
            counts[token] = counts.get(token, 0) + 1
            total += 1
    if total == 0:
        return {}
    return {tok: cnt / total for tok, cnt in counts.items()}


def _validate_distribution(dist: object, *, name: str) -> Mapping[str, float]:
    if not isinstance(dist, Mapping):
        raise TypeError(
            f"{name} must be a Mapping, got {type(dist).__name__}"
        )
    for tok, prob in dist.items():
        if isinstance(prob, bool):
            raise TypeError(f"{name}[{tok!r}] must be number, not bool")
        if not isinstance(prob, (int, float)):
            raise TypeError(
                f"{name}[{tok!r}] must be number, got {type(prob).__name__}"
            )
        f_prob = float(prob)
        if not math.isfinite(f_prob):
            raise ValueError(f"{name}[{tok!r}] must be finite")
        if f_prob < 0.0:
            raise ValueError(
                f"{name}[{tok!r}] must be >= 0, got {f_prob}"
            )
    return dist


def rolling_kl(p: Mapping[str, float], q: Mapping[str, float]) -> float:
    """Compute KL(p || q) over the union of token vocabularies.

    Laplace-smoothed: missing tokens in q get ``_EPS`` so divergence stays
    finite even on disjoint vocabularies.
    """
    _validate_distribution(p, name="p")
    _validate_distribution(q, name="q")

    kl = 0.0
    for token, p_prob in p.items():
        if p_prob == 0.0:
            continue
        q_prob = float(q.get(token, 0.0))
        q_smooth = q_prob if q_prob > 0.0 else _EPS
        kl += float(p_prob) * math.log(float(p_prob) / q_smooth)
    # Clamp to non-negative (numerical artefacts can drop the tally below 0
    # for near-identical distributions).
    return max(0.0, kl)


def _top_drift_tokens(
    p: Mapping[str, float],
    q: Mapping[str, float],
    *,
    n: int = 5,
) -> Tuple[Tuple[str, float], ...]:
    """Return the top-N tokens by absolute probability delta."""
    keys = set(p) | set(q)
    deltas = []
    for tok in keys:
        p_prob = float(p.get(tok, 0.0))
        q_prob = float(q.get(tok, 0.0))
        deltas.append((tok, abs(p_prob - q_prob)))
    deltas.sort(key=lambda kv: (-kv[1], kv[0]))
    return tuple(deltas[:n])


_TEXT_KEYS = ("output", "response", "text")
_SHOWN_UNREADABLE = 10


def _row_text(obj: dict) -> "str | None":
    return obj.get("output") or obj.get("response") or obj.get("text")


def _read_jsonl_outputs(path: str) -> tuple[list[str], int, list[str]]:
    """Return the texts, the count of unreadable lines and the first few of them.

    #3665: a line that is not JSON, not an object, or has no string under
    ``output`` / ``response`` / ``text`` used to be skipped without a word, so a
    verdict could rest on the few rows that were left. The reader now records
    each one (line number and reason) for ``run_drift_check`` to refuse. Blank
    lines are still skipped, and a row whose keys hold only empty strings is
    still not counted, as before.
    """
    rows: list[str] = []
    unreadable = 0
    shown: list[str] = []

    def _skip(line_no: int, reason: str) -> None:
        nonlocal unreadable
        unreadable += 1
        if len(shown) < _SHOWN_UNREADABLE:
            shown.append(f"line {line_no}: {reason}")

    with open(path, encoding="utf-8-sig") as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError:
                _skip(line_no, "not valid JSON")
                continue
            if not isinstance(obj, dict):
                _skip(line_no, f"a JSON {_json_kind(obj)}, not an object")
                continue
            text = _row_text(obj)
            if isinstance(text, str):
                rows.append(text)
                if len(rows) >= _MAX_REFERENCE_ROWS:
                    break
                continue
            if text is not None:
                key = next(k for k in _TEXT_KEYS if obj.get(k) is text)
                _skip(line_no, f"{key!r} holds a JSON {_json_kind(text)}, not a string")
            elif not any(isinstance(obj.get(k), str) for k in _TEXT_KEYS):
                _skip(line_no, "no string under 'output', 'response' or 'text'")
    return rows, unreadable, shown


def _json_kind(value: object) -> str:
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    if isinstance(value, str):
        return "string"
    return "null"


def _check_path(path: str, *, label: str) -> None:
    if not isinstance(path, str):
        raise TypeError(
            f"{label} must be str, got {type(path).__name__}"
        )
    if not path:
        raise ValueError(f"{label} must be non-empty")
    if "\x00" in path:
        raise ValueError(f"{label} must not contain null bytes")
    if not is_under_cwd(path):
        raise ValueError(f"{label} {path!r} is outside cwd")


def run_drift_check(
    *,
    reference_path: str,
    live_path: str,
    threshold: float,
) -> DriftReport:
    """Compare reference vs live output-token distributions via rolling KL."""
    thr = validate_threshold(threshold)
    _check_path(reference_path, label="reference_path")
    _check_path(live_path, label="live_path")
    if not os.path.isfile(reference_path):
        raise FileNotFoundError(reference_path)
    if not os.path.isfile(live_path):
        raise FileNotFoundError(live_path)

    ref_rows, ref_unreadable, ref_shown = _read_jsonl_outputs(reference_path)
    live_rows, live_unreadable, live_shown = _read_jsonl_outputs(live_path)
    # #1808: with nothing on one side the KL is 0.0 by construction, which read
    # as a green OK with n_live 0. Nothing was compared, so refuse by name: the
    # file, and the keys the reader takes a row's text from.
    for label, path, rows in (("reference", reference_path, ref_rows),
                              ("live", live_path, live_rows)):
        if not rows:
            raise ValueError(
                f"{label} file {os.path.basename(path)!r} has 0 readable rows: each line "
                f"must be a JSON object with its text under 'output', 'response' or "
                f"'text'. Nothing was compared, so no drift verdict is possible."
            )
    # #3665: readable rows mixed with lines the reader could not use. A verdict
    # on what is left can say OK while most of the file carries drifted text,
    # so refuse by name: the side, the file and the first lines with a reason.
    for label, path, unreadable, shown in (
        ("reference", reference_path, ref_unreadable, ref_shown),
        ("live", live_path, live_unreadable, live_shown),
    ):
        if unreadable:
            more = (
                f" (+{unreadable - len(shown)} more)" if unreadable > len(shown) else ""
            )
            raise ValueError(
                f"{label} file {os.path.basename(path)!r} has {unreadable} "
                f"line{'s' if unreadable != 1 else ''} that could not be read: "
                + "; ".join(shown)
                + more
                + ". Each line must be a JSON object with its text under 'output', "
                "'response' or 'text'. A verdict on the remaining rows would leave "
                "these out, so no drift verdict is given."
            )
    ref_dist = compute_token_distribution(ref_rows)
    live_dist = compute_token_distribution(live_rows)
    for label, path, rows, distribution in (
        ("reference", reference_path, ref_rows, ref_dist),
        ("live", live_path, live_rows, live_dist),
    ):
        if not distribution:
            raise ValueError(
                f"{label} file {os.path.basename(path)!r} has {len(rows)} readable "
                f"row{'s' if len(rows) != 1 else ''} but no tokens. "
                "Nothing was compared, so no drift verdict is possible."
            )
    kl = rolling_kl(live_dist, ref_dist)
    return DriftReport(
        kl_divergence=kl,
        threshold=thr,
        drift_detected=kl > thr,
        n_reference=len(ref_rows),
        n_live=len(live_rows),
        top_drift_tokens=_top_drift_tokens(live_dist, ref_dist),
    )


__all__ = [
    "DriftReport",
    "compute_token_distribution",
    "post_webhook",
    "rolling_kl",
    "run_drift_check",
    "validate_threshold",
    "validate_webhook_url",
]
