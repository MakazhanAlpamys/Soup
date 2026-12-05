"""v0.47.0 Part B — Data Quality Moat.

Composite data-quality scorecard. Lighter-weight alternative to
Argilla/Cleanlab — pure-Python heuristics that work without GPUs or
200 MB Presidio models.

Pieces:
- benchmark decontamination via n-gram overlap (MMLU/GSM8K/HumanEval)
- PII detection via narrow regex set (email/phone/SSN/credit-card)
- language detection via small character-frequency heuristic, with
  optional ``langdetect`` fallback for Windows users
- abuse-keyword scoring (a fast, dependency-free heuristic, not a
  toxicity classifier)
- educational-value score via length + lexical-diversity proxy

The CLI surface keeps every subcommand small and JSONL-in / JSONL-out so
operators can compose them.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import stat as _stat
import tempfile
from dataclasses import dataclass
from types import MappingProxyType
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
)

from soup_cli.utils.paths import is_under_cwd

_LOG = logging.getLogger("soup.data_score")

_MAX_TEXT_CHARS = 1_000_000
_MAX_ROWS = 1_000_000
_MAX_FILE_BYTES = 1024 * 1024 * 1024  # 1 GiB
_MAX_PATH_LEN = 4096

# Closed label allowlist for `--benchmarks`. Corpora are not bundled;
# decontamination requires caller-supplied texts.
BENCHMARKS: Mapping[str, str] = MappingProxyType(
    {
        "mmlu": "MMLU multiple-choice questions",
        "gsm8k": "GSM8K grade-school math problems",
        "humaneval": "HumanEval Python coding prompts",
        "truthfulqa": "TruthfulQA short-answer probes",
        "arc": "ARC commonsense science questions",
        "hellaswag": "HellaSwag sentence-completion benchmark",
    }
)


@dataclass(frozen=True)
class ScoreReport:
    total: int
    pii_flagged: int
    toxic_flagged: int
    decontaminated_removed: int
    languages: Mapping[str, int]
    educational_mean: float


# ---------------------------------------------------------------------------
# Validators
# ---------------------------------------------------------------------------


def _require_str(value: Any, *, name: str, max_len: int = _MAX_TEXT_CHARS) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    if "\x00" in value:
        raise ValueError(f"{name} contains a null byte")
    if len(value) > max_len:
        raise ValueError(f"{name} exceeds {max_len} chars")
    return value


def _require_int(value: Any, *, name: str, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int (not bool)")
    if value < low or value > high:
        raise ValueError(f"{name} must be in [{low}, {high}]")
    return value


def _require_unit_float(value: Any, *, name: str) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a float (not bool)")
    if not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric")
    fv = float(value)
    if not math.isfinite(fv) or fv < 0.0 or fv > 1.0:
        raise ValueError(f"{name} must be in [0, 1] and finite")
    return fv


# ---------------------------------------------------------------------------
# N-gram + decontamination
# ---------------------------------------------------------------------------


_TOKEN_RE = re.compile(r"\w+")


def _tokenise(text: str) -> List[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]


def ngram_set(text: Any, *, n: int = 8) -> Set[Tuple[str, ...]]:
    """Return the set of n-grams (length-n tuples) in ``text``.

    Empty result when the token count is < n. Capped on ``text`` size.
    """
    s = _require_str(text, name="text")
    nv = _require_int(n, name="n", low=1, high=32)
    tokens = _tokenise(s)
    if len(tokens) < nv:
        return set()
    return {tuple(tokens[i : i + nv]) for i in range(len(tokens) - nv + 1)}


def ngram_overlap_ratio(a: Any, b: Any, *, n: int = 8) -> float:
    """Containment ratio: fraction of b's n-grams present in a.

    NOTE: this is one-sided recall ``|inter| / |b|``, not symmetric
    Jaccard. ``decontaminate_rows`` reuses this denominator so that a
    short user row reliably triggers when it covers a benchmark
    fragment regardless of how long the row itself is.
    """
    sa = ngram_set(a, n=n)
    sb = ngram_set(b, n=n)
    if not sa or not sb:
        return 0.0
    inter = sa & sb
    return len(inter) / len(sb)


def _extract_row_text(row: Any) -> str:
    from soup_cli.utils.row_text import extract_row_text

    if not isinstance(row, Mapping):
        return ""
    return extract_row_text(row)


def decontaminate_rows(
    rows: Sequence[Any],
    benchmark_texts: Sequence[str],
    *,
    n: int = 8,
    threshold: float = 0.8,
) -> Tuple[List[Mapping[str, Any]], List[int]]:
    """Filter rows whose n-gram overlap with any benchmark text exceeds threshold.

    Returns ``(kept_rows, removed_indices)``. Rows that are not Mapping
    instances are silently dropped from the kept output (their original
    index is also not flagged as decontaminated — they're simply not the
    target of this pipeline).
    """
    _require_int(n, name="n", low=1, high=32)
    _require_unit_float(threshold, name="threshold")
    bench_grams = [ngram_set(t, n=n) for t in benchmark_texts if isinstance(t, str)]

    kept: List[Mapping[str, Any]] = []
    removed: List[int] = []
    for idx, row in enumerate(rows):
        if not isinstance(row, Mapping):
            continue
        if not bench_grams:
            kept.append(row)
            continue
        text = _extract_row_text(row)
        row_grams = ngram_set(text, n=n) if text else set()
        contaminated = False
        for bg in bench_grams:
            if not bg or not row_grams:
                continue
            inter = bg & row_grams
            ratio = len(inter) / len(bg)
            if ratio >= threshold:
                contaminated = True
                break
        if contaminated:
            removed.append(idx)
        else:
            kept.append(row)
    return kept, removed


# ---------------------------------------------------------------------------
# PII
# ---------------------------------------------------------------------------


_PII_SCAN_CAP = 50_000  # Bounds each row; the regex fallback is linear within this cap.


# Narrow regex set — false positives are acceptable for triage; live
# Presidio integration ships behind `[data-pro]` in v0.47.1.
#
# The email matcher starts only at the beginning of a local-part run. Without
# that guard, a long near-miss run can be retried at every word boundary.
# Phone and credit-card patterns use bounded repetitions and no optional inner
# group repetition. The 50 KB cap still applies per row, not per dataset.
_PII_PATTERNS: Tuple[Tuple[str, "re.Pattern[str]"], ...] = (
    ("email", re.compile(r"(?<![\w.+-])[.+-]*\w[\w.+-]*@[\w.-]+\.[A-Za-z]{2,}\b")),
    # Phone: optional leading "+", 7-15 digits with at most one separator
    # between each pair of digits. No nested optional groups.
    ("phone", re.compile(r"(?:\+?\d{1,3}[\s.\-]?)?\d{3}[\s.\-]?\d{3,4}[\s.\-]?\d{0,4}")),
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    # Credit card: exactly 13-19 digits with at most one space/hyphen between
    # consecutive digits. Cap the optional separator to a single char and
    # require the whole run to be word-boundary anchored.
    ("credit_card", re.compile(r"\b\d{4}[\s\-]?\d{4}[\s\-]?\d{4}[\s\-]?\d{1,7}\b")),
)


def _presidio_pii(text: str) -> List[Dict[str, str]] | None:
    """Run Presidio AnalyzerEngine when available (v0.53.10 #113 / ``[data-pro]``).

    Returns ``None`` when the optional ``presidio-analyzer`` package is not
    installed OR when any error fires during analysis. Caller falls back to
    the regex baseline. We DO NOT raise — PII detection is best-effort and
    should never crash the broader scoring pipeline.

    The 32-hit cap + 64-char snippet truncation mirror the regex path so
    downstream consumers get a consistent shape regardless of backend.
    """
    try:
        from presidio_analyzer import AnalyzerEngine  # noqa: PLC0415
    except ImportError:
        return None
    try:
        analyzer = AnalyzerEngine()
        results = analyzer.analyze(text=text, language="en")
    except Exception:  # noqa: BLE001 — fall through to regex baseline
        return None
    if not isinstance(results, list):
        return None
    hits: List[Dict[str, str]] = []
    for res in results:
        kind = getattr(res, "entity_type", None)
        start = getattr(res, "start", None)
        end = getattr(res, "end", None)
        if not isinstance(kind, str) or not isinstance(start, int):
            continue
        if not isinstance(end, int) or end <= start:
            continue
        snippet = text[start:end]
        if len(snippet) > 64:
            snippet = snippet[:61] + "..."
        hits.append({"kind": kind.lower(), "snippet": snippet})
        if len(hits) >= 32:
            break
    return hits


def detect_pii(text: Any) -> List[Dict[str, str]]:
    """Return a list of ``{kind, snippet}`` PII hits.

    Scans only the first ``_PII_SCAN_CAP`` chars of ``text`` to keep regex
    finditer cost bounded regardless of caller input size.

    v0.53.10 #113 — when ``presidio-analyzer`` is installed via the
    ``[data-pro]`` extras, routes through Presidio for broader entity
    coverage (location / dates / IBAN / etc.); otherwise falls back to the
    in-tree 4-regex baseline (email / phone / SSN / credit-card).
    """
    s = _require_str(text, name="text")
    if len(s) > _PII_SCAN_CAP:
        s = s[:_PII_SCAN_CAP]
    # Try Presidio first; silently falls through when absent.
    presidio_hits = _presidio_pii(s)
    if presidio_hits is not None:
        return presidio_hits
    hits: List[Dict[str, str]] = []
    for kind, pat in _PII_PATTERNS:
        for m in pat.finditer(s):
            snippet = m.group(0)
            if len(snippet) > 64:
                snippet = snippet[:61] + "..."
            # Skip phone matches that are too short to be real (regex can
            # match 3-4 digit fragments after the simplification).
            if kind == "phone":
                digits = sum(1 for c in snippet if c.isdigit())
                if digits < 7:
                    continue
            hits.append({"kind": kind, "snippet": snippet})
            if len(hits) >= 32:
                return hits
    return hits


# ---------------------------------------------------------------------------
# Language detection (heuristic)
# ---------------------------------------------------------------------------


# Tiny stopword sets — covers the rough cases without bundling fastText.
# Live fastText / langdetect support gated behind `[data-pro]` extras.
_LANG_STOPWORDS: Mapping[str, frozenset] = MappingProxyType(
    {
        "en": frozenset({
            "the", "and", "of", "to", "in", "is", "that", "for", "on", "with",
            "as", "are", "this", "be", "by", "at", "an", "or", "from", "it",
        }),
        "es": frozenset({
            "el", "la", "los", "las", "de", "que", "y", "en", "un", "es",
            "por", "con", "para", "se", "no", "más", "una", "su", "muy",
        }),
        "fr": frozenset({
            "le", "la", "les", "de", "et", "à", "un", "une", "que", "qui",
            "pour", "dans", "sur", "avec", "ne", "pas", "est", "ce", "des",
        }),
        "de": frozenset({
            "der", "die", "das", "und", "in", "den", "von", "zu", "mit",
            "ist", "im", "für", "auf", "ein", "eine", "auch", "als", "nicht",
        }),
        "pt": frozenset({
            "de", "a", "o", "que", "e", "do", "da", "em", "um", "para",
            "com", "não", "os", "as", "no", "se", "uma", "por", "mais",
        }),
        "ru": frozenset({"и", "в", "не", "что", "на", "с", "по", "это", "как"}),
    }
)

# #2785 — a Cyrillic answer is checked against the text's letters before it is
# returned, on both paths. Neither detector knows Kazakh, so Kazakh rows came back
# ``ru`` (the stopword heuristic, on one shared word) or ``ru`` / ``uk``
# (langdetect, which has no Kazakh profile). Each Cyrillic label either detector
# can return (langdetect's bg, mk, ru, uk) lists the letters outside the Russian
# alphabet that its own alphabet has; when other extra letters are in at least
# 15 % of the row's Cyrillic words, the row is ``unknown`` instead. That covers
# Kazakh ә ғ қ ң ө ұ ү һ and the Kyrgyz, Tatar, Bashkir, Mongolian, Uzbek, Tajik,
# Belarusian and Serbian letters alike, and Ukrainian і ї є ґ under ``ru`` or
# ``bg``. The share keeps one Kazakh place name in a Russian sentence ``ru``.
_RUSSIAN_LETTERS = frozenset("абвгдеёжзийклмнопрстуфхцчшщъыьэюя")
# Share of a row's Cyrillic words (words with at least one Cyrillic letter) that
# must carry a letter outside the Russian alphabet before those letters can rule
# out a Cyrillic label. Measured on the #2785 cases: the five Kazakh rows 46-85 %,
# the Ukrainian sentence 20 %, a Russian sentence with one Kazakh place name 9 %.
_EXTRA_LETTER_MIN_WORD_SHARE = 0.15
_CYRILLIC_ALLOWED_EXTRA: Mapping[str, frozenset] = MappingProxyType(
    {
        "ru": frozenset(),
        "bg": frozenset(),
        "uk": frozenset("іїєґ"),
        "mk": frozenset("ѓѕјљњќџ"),
    }
)
_CYRILLIC_RANGES = ((0x0400, 0x052F), (0x1C80, 0x1C8F), (0xA640, 0xA69F))


def _is_cyrillic(ch: str) -> bool:
    code = ord(ch)
    return any(low <= code <= high for low, high in _CYRILLIC_RANGES)


def _extra_cyrillic_letters(tokens: Sequence[str]) -> Tuple[frozenset, float]:
    """Non-Russian Cyrillic letters in ``tokens`` (lower-cased) and the share
    of Cyrillic words that carry at least one of them."""
    extra: Set[str] = set()
    cyrillic_words = 0
    marked_words = 0
    for token in tokens:
        word_extra = {
            ch for ch in token
            if ch not in _RUSSIAN_LETTERS and ch.isalpha() and _is_cyrillic(ch)
        }
        if word_extra or any(ch in _RUSSIAN_LETTERS for ch in token):
            cyrillic_words += 1
        if word_extra:
            marked_words += 1
            extra |= word_extra
    share = marked_words / cyrillic_words if cyrillic_words else 0.0
    return frozenset(extra), share


def _ruled_out_by_letters(code: str, extra: frozenset) -> bool:
    allowed = _CYRILLIC_ALLOWED_EXTRA.get(code)
    return allowed is not None and not extra <= allowed


def _langdetect_fast(text: str) -> str | None:
    """Probabilistic detection via ``langdetect`` (v0.53.10 #113 / ``[data-pro]``).

    Returns ``None`` when the optional ``langdetect`` package is not
    installed OR when the detector raises (e.g. ``LangDetectException`` on
    too-short input). Caller falls back to the stopword heuristic.

    We rebind langdetect's global RNG to a constant seed so two consecutive
    calls on the same input produce the same code (langdetect is otherwise
    non-deterministic). The seed is reset at every call to keep the heuristic
    deterministic across the test suite.
    """
    try:
        import langdetect  # noqa: PLC0415 — optional dep
    except ImportError:
        return None
    try:
        # ``DetectorFactory.seed = 0`` is the upstream-documented way to make
        # langdetect deterministic; cheap to re-apply.
        langdetect.DetectorFactory.seed = 0
        code = langdetect.detect(text)
    except Exception:  # noqa: BLE001 — fall through to heuristic on any error
        return None
    if not isinstance(code, str) or len(code) < 2:
        return None
    # langdetect returns ISO 639-1 codes (already lowercased). Truncate to
    # the 2-letter prefix to match the heuristic's surface.
    return code[:2].lower()


def detect_language(text: Any) -> str:
    """Return a 2-letter ISO code or ``"unknown"``.

    v0.53.10 #113 — when the optional ``langdetect`` package is installed
    via the ``[data-pro]`` extras, routes through its probabilistic
    detector for broader language coverage; otherwise falls back to the
    pure-Python stopword heuristic (covers en/es/fr/de/pt/ru).

    #2785 — on both paths, a Cyrillic answer that the text's letters rule out
    (``ru`` for Kazakh text, say) becomes ``unknown``. The text is the whole
    row as the callers pass it, user and assistant turns together.
    """
    s = _require_str(text, name="text")
    tokens = _tokenise(s)
    if len(tokens) < 4:
        return "unknown"
    extra, share = _extra_cyrillic_letters(tokens)
    evidence = extra if share >= _EXTRA_LETTER_MIN_WORD_SHARE else frozenset()
    # Try langdetect first; falls through silently when the package is
    # missing or raises (e.g. too-short input).
    fast = _langdetect_fast(s)
    if fast is not None:
        return "unknown" if _ruled_out_by_letters(fast, evidence) else fast
    token_set = set(tokens)
    best_lang = "unknown"
    best_hits = 0
    for lang, stops in _LANG_STOPWORDS.items():
        hits = sum(1 for t in token_set if t in stops)
        if hits > best_hits:
            best_hits = hits
            best_lang = lang
    if best_hits < 1 or _ruled_out_by_letters(best_lang, evidence):
        return "unknown"
    return best_lang


# ---------------------------------------------------------------------------
# Abuse-keyword heuristic
# ---------------------------------------------------------------------------


# Avoid ambiguous process, medical, and security terms such as ``kill``,
# ``die``, and ``attack``. This remains a narrow triage heuristic: keyword
# matches are signals, not a safety verdict.
_ABUSE_KEYWORDS: frozenset[str] = frozenset(
    {
        "abuse",
        "harass",
        "harassment",
        "hate",
        "idiot",
        "loser",
        "murder",
        "pathetic",
        "racist",
        "slur",
        "suffer",
        "violence",
        "worthless",
    }
)


def score_abuse_keywords(text: Any) -> float:
    """Return a [0, 1] abuse-keyword triage score.

    This is intentionally not presented as a toxicity classifier. Ambiguous
    technical and medical action words are excluded. The deliberately small
    keyword set has limited recall and can still flag benign uses of insults.
    """
    s = _require_str(text, name="text")
    tokens = _tokenise(s)
    if not tokens:
        return 0.0
    hits = sum(1 for token in tokens if token in _ABUSE_KEYWORDS)
    # Sub-linear weighting so long benign documents don't accumulate noise.
    score = min(1.0, hits / max(1, len(tokens) ** 0.5))
    return score


def score_toxicity(text: Any) -> float:
    """Compatibility name for :func:`score_abuse_keywords`.

    The function name predates issue #821. Its result is a keyword heuristic,
    not a general toxicity probability.
    """
    return score_abuse_keywords(text)


# ---------------------------------------------------------------------------
# Educational value (length + lexical-diversity proxy)
# ---------------------------------------------------------------------------


def score_educational_value(text: Any) -> float:
    """Return [0, 1] educational-value score.

    Combines (a) log-scale length and (b) type/token ratio as a proxy
    for vocabulary breadth. It is a heuristic, not a FineWeb-Edu classifier.
    """
    s = _require_str(text, name="text")
    tokens = _tokenise(s)
    if not tokens:
        return 0.0
    n = len(tokens)
    unique = len(set(tokens))
    # Length component: ramps up smoothly to 1.0 around 200 tokens.
    import math
    length_score = min(1.0, math.log(1 + n) / math.log(200))
    diversity = unique / n
    # Convex combination keeps both signals in the unit interval.
    return max(0.0, min(1.0, 0.5 * length_score + 0.5 * diversity))


# ---------------------------------------------------------------------------
# Scorecard
# ---------------------------------------------------------------------------


def compute_scorecard(
    rows: Sequence[Any],
    *,
    benchmarks: Sequence[str] = (),
    decontaminate_texts: Optional[Mapping[str, Sequence[str]]] = None,
    benchmark_texts: Optional[Sequence[str]] = None,
    decontaminate_threshold: float = 0.8,
) -> ScoreReport:
    """Compute the composite scorecard over a row sequence.

    ``benchmarks`` is the closed allowlist of benchmark names to consider;
    ``decontaminate_texts`` maps benchmark name → list of texts (caller
    supplies the corpora). ``benchmark_texts`` supplies an operator corpus
    without pretending it is one of the named benchmarks. An explicit corpus
    must be nonempty and each text must have usable 8-grams; None keeps the
    legacy no-comparison behavior. No corpora are bundled.
    """
    _require_unit_float(decontaminate_threshold, name="decontaminate_threshold")
    for b in benchmarks:
        if not isinstance(b, str) or b not in BENCHMARKS:
            raise ValueError(f"unknown benchmark: {b!r}")

    dec_texts: List[str] = []
    if benchmark_texts is not None:
        if isinstance(benchmark_texts, (str, bytes)) or not isinstance(benchmark_texts, Sequence):
            raise TypeError("benchmark_texts must be a sequence of texts, not a string")
        if not benchmark_texts:
            raise ValueError("benchmark_texts must contain usable 8-gram texts")
        for text in benchmark_texts:
            text = _require_str(text, name="benchmark text")
            if not ngram_set(text, n=8):
                raise ValueError("benchmark_texts must contain usable 8-gram texts")
            dec_texts.append(text)
    if decontaminate_texts:
        for b in benchmarks:
            seq = decontaminate_texts.get(b) or []
            dec_texts.extend(t for t in seq if isinstance(t, str))

    total = 0
    pii_flagged = 0
    toxic_flagged = 0
    edu_total = 0.0
    langs: Dict[str, int] = {}
    kept_for_dec: List[Mapping[str, Any]] = []

    for row in rows:
        if not isinstance(row, Mapping):
            continue
        total += 1
        text = _extract_row_text(row)
        if not text:
            continue
        try:
            if detect_pii(text):
                pii_flagged += 1
        except ValueError as exc:
            _LOG.debug("pii failed for row: %s", exc)
        try:
            if score_abuse_keywords(text) >= 0.05:
                toxic_flagged += 1
        except ValueError as exc:
            _LOG.debug("toxicity failed for row: %s", exc)
        try:
            edu_total += score_educational_value(text)
        except ValueError as exc:
            _LOG.debug("edu failed for row: %s", exc)
        try:
            lang = detect_language(text)
        except ValueError as exc:
            _LOG.debug("lang failed for row: %s", exc)
            lang = "unknown"
        langs[lang] = langs.get(lang, 0) + 1
        kept_for_dec.append(row)

    if dec_texts and kept_for_dec:
        _, removed = decontaminate_rows(
            kept_for_dec,
            dec_texts,
            n=8,
            threshold=decontaminate_threshold,
        )
        dec_removed = len(removed)
    else:
        dec_removed = 0

    mean_edu = (edu_total / total) if total else 0.0
    # Freeze the language dict via a MappingProxy so consumers can't mutate it.
    return ScoreReport(
        total=total,
        pii_flagged=pii_flagged,
        toxic_flagged=toxic_flagged,
        decontaminated_removed=dec_removed,
        languages=MappingProxyType(dict(langs)),
        educational_mean=mean_edu,
    )


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------


def _check_input_path(path: Any) -> str:
    if not isinstance(path, str):
        raise TypeError("input path must be a string")
    if not path or "\x00" in path:
        raise ValueError("input path must be a non-empty NUL-free string")
    if len(path) > _MAX_PATH_LEN:
        raise ValueError(f"input path exceeds {_MAX_PATH_LEN} chars")
    if not is_under_cwd(path):
        raise ValueError("input path must stay under cwd")
    try:
        if _stat.S_ISLNK(os.lstat(path).st_mode):
            raise ValueError("input path must not be a symlink")
    except FileNotFoundError:
        raise FileNotFoundError(f"input file not found: {path!r}") from None
    return os.path.realpath(path)


class JsonlLimitError(ValueError):
    """A JSONL file exceeds the reader's byte or record limit."""


def load_jsonl_rows(
    path: Any,
    *,
    strict: bool = False,
    max_file_bytes: Optional[int] = None,
    max_rows: Optional[int] = None,
    on_skip: Optional[Callable[[str, str], None]] = None,
) -> List[Mapping[str, Any]]:
    """Read bounded JSONL under cwd, with optional tighter byte and record caps.

    Over the record cap, both modes raise :class:`JsonlLimitError`; they never
    return part of the file. With ``strict=False`` a line that is not valid
    JSON or not an object is skipped, and ``on_skip(kind, message)`` (if
    given) is called for it, ``kind`` being ``"invalid_json"`` or
    ``"non_object"``. The message names the line, never its contents.
    """
    max_file_bytes = _MAX_FILE_BYTES if max_file_bytes is None else min(
        max_file_bytes, _MAX_FILE_BYTES,
    )
    max_rows = _MAX_ROWS if max_rows is None else min(max_rows, _MAX_ROWS)
    target = _check_input_path(path)
    size = os.path.getsize(target)
    if size > max_file_bytes:
        raise JsonlLimitError(f"file exceeds {max_file_bytes} bytes")
    out: List[Mapping[str, Any]] = []
    with open(target, "r", encoding="utf-8-sig") as fh:
        for line_number, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            if strict and len(out) >= max_rows:
                raise JsonlLimitError(f"file exceeds {max_rows} rows")
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                if strict:
                    raise ValueError(f"line {line_number} is not valid JSON") from exc
                if on_skip is not None:
                    on_skip("invalid_json", f"invalid JSON on line {line_number}: {exc}")
                continue
            if isinstance(row, Mapping):
                # Tolerant mode counts object rows only, so a skipped line
                # past the last row does not push a full file over the cap.
                if len(out) >= max_rows:
                    raise JsonlLimitError(f"file exceeds {max_rows} rows")
                out.append(row)
            elif strict:
                raise ValueError(f"line {line_number} must be a JSON object")
            elif on_skip is not None:
                from soup_cli.data.loader import non_object_row_issue

                on_skip("non_object", non_object_row_issue(row, line_number))
    return out


def write_jsonl_rows(rows: Iterable[Mapping[str, Any]], path: Any) -> str:
    """Atomic JSONL write under cwd. Returns realpath."""
    if not isinstance(path, str):
        raise TypeError("output path must be a string")
    if not path or "\x00" in path:
        raise ValueError("output path must be a non-empty NUL-free string")
    if len(path) > _MAX_PATH_LEN:
        raise ValueError(f"output path exceeds {_MAX_PATH_LEN} chars")
    if not is_under_cwd(path):
        raise ValueError("output path must stay under cwd")
    try:
        if _stat.S_ISLNK(os.lstat(path).st_mode):
            raise ValueError("output path must not be a symlink")
    except FileNotFoundError:
        pass
    target = os.path.realpath(path)

    parent = os.path.dirname(target) or "."
    os.makedirs(parent, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".score-", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        os.replace(tmp, target)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return target


#: v0.53.7 M-J: public alias for ``_extract_row_text`` so external callers
#: (commands/data_score.py) do not import a private name.
extract_row_text = _extract_row_text


__all__ = [
    "BENCHMARKS",
    "ScoreReport",
    "compute_scorecard",
    "decontaminate_rows",
    "detect_language",
    "detect_pii",
    "extract_row_text",
    "load_jsonl_rows",
    "ngram_overlap_ratio",
    "ngram_set",
    "score_educational_value",
    "score_abuse_keywords",
    "score_toxicity",
    "write_jsonl_rows",
]
