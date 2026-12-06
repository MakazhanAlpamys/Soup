"""Data augmentation strategies (Part F of v0.25.0).

Three built-in strategies:
  - rephrase: rewrite each example preserving meaning
  - translate: translate examples to target languages
  - style: rewrite examples in different tonal styles

Each strategy takes an LLM-like provider with a ``generate(prompt, max_tokens)``
method and returns a list of augmented dict rows in the same format as input.
"""

from __future__ import annotations

from typing import Callable, Optional, Protocol

from soup_cli.utils.data_forge import ForgeJudgeStats, _describe_judge_error

MAX_AUGMENT_COUNT = 10
DEFAULT_LANGUAGES = ("ru", "zh", "es")
DEFAULT_STYLES = ("formal", "casual", "technical")


class Provider(Protocol):
    def generate(self, prompt: str, max_tokens: int = 512) -> str: ...


def _validate_count(count: int) -> None:
    if count < 1 or count > MAX_AUGMENT_COUNT:
        raise ValueError(
            f"count must be between 1 and {MAX_AUGMENT_COUNT}, got {count}"
        )


def _text_fields(row: dict) -> dict:
    """Return a copy of ``row`` containing only string fields safe to rewrite."""
    return {k: v for k, v in row.items() if isinstance(v, str)}


CHAT_LIST_KEYS = ("messages", "conversations")
_CHAT_TURN_TEXT_FIELDS = ("content", "value")


def has_rewritable_text(row: dict) -> bool:
    """True if ``_apply_rewrite`` would send any text from ``row`` out."""
    for k, v in row.items():
        if isinstance(v, str) and v:
            return True
        if k in CHAT_LIST_KEYS and isinstance(v, list):
            for turn in v:
                if isinstance(turn, dict):
                    for f in _CHAT_TURN_TEXT_FIELDS:
                        if isinstance(turn.get(f), str) and turn[f]:
                            return True
    return False


def _apply_rewrite(
    row: dict,
    rewrite: Callable[[str], str],
) -> dict | None:
    """Rewrite ``row``; return ``None`` when no field carried text.

    Flat string fields are rewritten as before. Chat rows keep their text in
    a list of turns under ``messages`` (chatml and friends) or
    ``conversations`` (sharegpt); each turn's ``content`` / ``value`` string
    goes through ``rewrite`` once, while roles (``role`` / ``from``), turn
    order and any other keys are preserved. #3708
    """
    new_row = dict(row)
    rewrote = False
    for k, v in row.items():
        if isinstance(v, str):
            if v:
                new_row[k] = rewrite(v)
                rewrote = True
        elif k in CHAT_LIST_KEYS and isinstance(v, list):
            new_turns = []
            for turn in v:
                if isinstance(turn, dict):
                    new_turn = dict(turn)
                    for f in _CHAT_TURN_TEXT_FIELDS:
                        if isinstance(turn.get(f), str) and turn[f]:
                            new_turn[f] = rewrite(turn[f])
                            rewrote = True
                    new_turns.append(new_turn)
                else:
                    new_turns.append(turn)
            new_row[k] = new_turns
    return new_row if rewrote else None


def _call_provider(provider: Provider, prompt: str, stats: ForgeJudgeStats) -> str:
    """Call ``provider.generate`` and count it in ``stats``.

    An empty/whitespace-only reply is a failure too (#1274, mirrors forge's
    #1221 "an empty answer is no answer" rule) — never rewrite a field to "".
    """
    stats.calls += 1
    result = provider.generate(prompt)
    if not isinstance(result, str) or not result.strip():
        raise ValueError("provider returned an empty reply")
    return result


def augment_rephrase(
    examples: list[dict],
    provider: Provider,
    count: int = 2,
    *,
    stats: Optional[ForgeJudgeStats] = None,
) -> list[dict]:
    """Rephrase each example ``count`` times preserving meaning.

    Returns up to ``len(examples) * count`` rows — a variant whose provider
    call fails is dropped (never written with an unrewritten/empty field);
    rows with no text the strategy can rewrite produce no variant; pass
    ``stats`` to see the call/failure counts (#1274).
    """
    _validate_count(count)
    if stats is None:
        stats = ForgeJudgeStats()
    augmented: list[dict] = []
    for row in examples:
        for i in range(count):
            def _rewrite(text: str, _i: int = i) -> str:
                prompt = (
                    f"Rewrite the following text preserving its meaning but using "
                    f"different wording (variant {_i + 1}):\n\n{text}"
                )
                return _call_provider(provider, prompt, stats)
            try:
                variant = _apply_rewrite(row, _rewrite)
            except Exception as exc:  # noqa: BLE001 — provider backends vary
                stats.record_failure(_describe_judge_error(exc))
                continue
            if variant is not None:
                augmented.append(variant)
    return augmented


def augment_translate(
    examples: list[dict],
    provider: Provider,
    languages: list[str] | None = None,
    *,
    stats: Optional[ForgeJudgeStats] = None,
) -> list[dict]:
    """Translate each example into every target language.

    A language variant whose provider call fails is dropped; pass ``stats``
    to see the call/failure counts (#1274).
    """
    if languages is None:
        langs = list(DEFAULT_LANGUAGES)
    else:
        langs = list(languages)
    if not langs:
        raise ValueError("augment_translate requires at least one language")
    if len(langs) > MAX_AUGMENT_COUNT:
        raise ValueError(
            f"too many languages: {len(langs)} > {MAX_AUGMENT_COUNT}"
        )
    if stats is None:
        stats = ForgeJudgeStats()
    augmented: list[dict] = []
    for row in examples:
        for lang in langs:
            def _rewrite(text: str, _lang: str = lang) -> str:
                prompt = (
                    f"Translate the following text into {_lang}, preserving the "
                    f"meaning exactly. Do not add commentary:\n\n{text}"
                )
                return _call_provider(provider, prompt, stats)
            try:
                variant = _apply_rewrite(row, _rewrite)
            except Exception as exc:  # noqa: BLE001 — provider backends vary
                stats.record_failure(_describe_judge_error(exc))
                continue
            if variant is not None:
                augmented.append(variant)
    return augmented


def augment_style(
    examples: list[dict],
    provider: Provider,
    styles: list[str] | None = None,
    *,
    stats: Optional[ForgeJudgeStats] = None,
) -> list[dict]:
    """Rewrite each example in multiple tonal styles.

    A style variant whose provider call fails is dropped; pass ``stats`` to
    see the call/failure counts (#1274).
    """
    if styles is None:
        target_styles = list(DEFAULT_STYLES)
    else:
        target_styles = list(styles)
    if not target_styles:
        raise ValueError("augment_style requires at least one style")
    if len(target_styles) > MAX_AUGMENT_COUNT:
        raise ValueError(
            f"too many styles: {len(target_styles)} > {MAX_AUGMENT_COUNT}"
        )
    if stats is None:
        stats = ForgeJudgeStats()
    augmented: list[dict] = []
    for row in examples:
        for style in target_styles:
            def _rewrite(text: str, _style: str = style) -> str:
                prompt = (
                    f"Rewrite the following in a {_style} tone, preserving "
                    f"meaning:\n\n{text}"
                )
                return _call_provider(provider, prompt, stats)
            try:
                variant = _apply_rewrite(row, _rewrite)
            except Exception as exc:  # noqa: BLE001 — provider backends vary
                stats.record_failure(_describe_judge_error(exc))
                continue
            if variant is not None:
                augmented.append(variant)
    return augmented


STRATEGIES: dict[str, Callable] = {
    "rephrase": augment_rephrase,
    "translate": augment_translate,
    "style": augment_style,
}
