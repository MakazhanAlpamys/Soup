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


# Turn lists that carry a row's text: field -> key holding the turn's text.
# chatml rows (and tool-calling / audio rows, which also keep their text in
# ``messages``) use ``content``; sharegpt rows use ``value`` (#3708).
_CHAT_TURN_TEXT_KEYS = {"messages": "content", "conversations": "value"}


def _turn_text(turn: object, text_key: str) -> str | None:
    """The rewritable string in one chat turn, or ``None`` when there is none.

    Only a non-empty string counts: ``None``, an empty string, or a
    non-string (e.g. a list of content parts) is not rewritable (#3708).
    """
    if (
        isinstance(turn, dict)
        and isinstance(turn.get(text_key), str)
        and turn[text_key]
    ):
        return turn[text_key]
    return None


def _has_rewritable_text(row: dict) -> bool:
    """True when the row has any non-empty string the strategies can rewrite.

    A flat non-empty string field counts, as does a non-empty string
    ``content`` / ``value`` inside a ``messages`` / ``conversations`` turn
    list. Anything else — numbers, empty strings, ``None`` turn content —
    is not rewritable, so such a row produces no variant (#3708).
    """
    for key, value in row.items():
        if isinstance(value, str) and value:
            return True
        text_key = _CHAT_TURN_TEXT_KEYS.get(key)
        if text_key is None or not isinstance(value, list):
            continue
        for turn in value:
            if _turn_text(turn, text_key) is not None:
                return True
    return False


def _apply_rewrite(
    row: dict,
    rewrite: Callable[[str], str],
) -> dict:
    new_row = dict(row)
    for k, v in row.items():
        if isinstance(v, str) and v:
            new_row[k] = rewrite(v)
            continue
        text_key = _CHAT_TURN_TEXT_KEYS.get(k)
        if text_key is None or not isinstance(v, list):
            continue
        # Chat row (#3708): rewrite each turn's text in place, keeping the
        # role, the turn order and every other key exactly as they were.
        new_turns = []
        for turn in v:
            text = _turn_text(turn, text_key)
            if text is None:
                new_turns.append(turn)
            else:
                new_turn = dict(turn)
                new_turn[text_key] = rewrite(text)
                new_turns.append(new_turn)
        new_row[k] = new_turns
    return new_row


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
    call fails is dropped (never written with an unrewritten/empty field),
    and a row with no rewritable text produces no variant at all: it is
    counted in ``stats.skipped`` instead of being copied unchanged (#3708).
    Pass ``stats`` to see the call/failure counts (#1274).
    """
    _validate_count(count)
    if stats is None:
        stats = ForgeJudgeStats()
    augmented: list[dict] = []
    for row in examples:
        if not _has_rewritable_text(row):
            stats.skipped += 1
            continue
        for i in range(count):
            def _rewrite(text: str, _i: int = i) -> str:
                prompt = (
                    f"Rewrite the following text preserving its meaning but using "
                    f"different wording (variant {_i + 1}):\n\n{text}"
                )
                return _call_provider(provider, prompt, stats)
            try:
                augmented.append(_apply_rewrite(row, _rewrite))
            except Exception as exc:  # noqa: BLE001 — provider backends vary
                stats.record_failure(_describe_judge_error(exc))
    return augmented


def augment_translate(
    examples: list[dict],
    provider: Provider,
    languages: list[str] | None = None,
    *,
    stats: Optional[ForgeJudgeStats] = None,
) -> list[dict]:
    """Translate each example into every target language.

    A language variant whose provider call fails is dropped; a row with no
    rewritable text produces no variant and is counted in ``stats.skipped``
    instead of being copied unchanged (#3708). Pass ``stats`` to see the
    call/failure counts (#1274).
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
        if not _has_rewritable_text(row):
            stats.skipped += 1
            continue
        for lang in langs:
            def _rewrite(text: str, _lang: str = lang) -> str:
                prompt = (
                    f"Translate the following text into {_lang}, preserving the "
                    f"meaning exactly. Do not add commentary:\n\n{text}"
                )
                return _call_provider(provider, prompt, stats)
            try:
                augmented.append(_apply_rewrite(row, _rewrite))
            except Exception as exc:  # noqa: BLE001 — provider backends vary
                stats.record_failure(_describe_judge_error(exc))
    return augmented


def augment_style(
    examples: list[dict],
    provider: Provider,
    styles: list[str] | None = None,
    *,
    stats: Optional[ForgeJudgeStats] = None,
) -> list[dict]:
    """Rewrite each example in multiple tonal styles.

    A style variant whose provider call fails is dropped; a row with no
    rewritable text produces no variant and is counted in ``stats.skipped``
    instead of being copied unchanged (#3708). Pass ``stats`` to see the
    call/failure counts (#1274).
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
        if not _has_rewritable_text(row):
            stats.skipped += 1
            continue
        for style in target_styles:
            def _rewrite(text: str, _style: str = style) -> str:
                prompt = (
                    f"Rewrite the following in a {_style} tone, preserving "
                    f"meaning:\n\n{text}"
                )
                return _call_provider(provider, prompt, stats)
            try:
                augmented.append(_apply_rewrite(row, _rewrite))
            except Exception as exc:  # noqa: BLE001 — provider backends vary
                stats.record_failure(_describe_judge_error(exc))
    return augmented


STRATEGIES: dict[str, Callable] = {
    "rephrase": augment_rephrase,
    "translate": augment_translate,
    "style": augment_style,
}
