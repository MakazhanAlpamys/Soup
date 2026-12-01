"""Split rows by time: every row of a later split is strictly newer.

A random split puts rows from after an evaluation row into the training set. When the rows are
dated facts, a model can then be scored on a past whose future it was trained on.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, NamedTuple

_SECONDS_PER_DAY = 86400.0
#: Numbers from here on are milliseconds: as seconds it is the year 5138.
_MILLISECOND_FLOOR = 1e11


class _Dated(NamedTuple):
    when: float
    row: dict


@dataclass(frozen=True)
class TimeSplit:
    """The three splits, oldest first, and the number of rows the embargo dropped."""

    train: list[dict]
    val: list[dict]
    test: list[dict]
    embargoed: int


def parse_timestamp(value: Any) -> float:
    """``value`` as UTC epoch seconds.

    Accepts ISO 8601 text (no offset = UTC) and epoch seconds or milliseconds, as a number or text.
    Raises ``ValueError`` for anything else.
    """
    number: float | None = None
    try:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            number = float(value)
        elif isinstance(value, str):
            text = value.strip()
            # Compact ISO dates (20260102) are digits too: too ambiguous with epoch seconds.
            if text.isdigit() and len(text) == 8:
                raise ValueError("ambiguous")
            try:
                number = float(text)
            except ValueError:
                # Python 3.11+ reads a trailing "Z" itself.
                moment = datetime.fromisoformat(text)
                if moment.tzinfo is None:
                    moment = moment.replace(tzinfo=timezone.utc)
                return moment.timestamp()
    except (ValueError, OverflowError):
        number = None
    if number is None or not math.isfinite(number):
        raise ValueError("not a timestamp (use ISO 8601 or epoch seconds/milliseconds)")
    return number / 1000.0 if abs(number) >= _MILLISECOND_FLOOR else number


def _start_of_tie(dated: list[_Dated], index: int) -> int:
    """Move ``index`` back to the first row that shares its timestamp."""
    while 0 < index < len(dated) and dated[index - 1].when == dated[index].when:
        index -= 1
    return index


def split_by_time(
    rows: list[dict],
    val_count: int,
    test_count: int,
    field: str,
    embargo_days: float = 0.0,
) -> TimeSplit:
    """Oldest rows train, then validation, newest rows test.

    Rows with one timestamp stay together and go to the later split, so a split can be larger than
    asked. ``embargo_days`` drops the rows of an earlier split that are closer than that to the
    first row of the next one.
    """
    if isinstance(embargo_days, bool) or not math.isfinite(embargo_days) or embargo_days < 0:
        raise ValueError("the embargo must be a finite number of days, 0 or more")

    dated = []
    for number, row in enumerate(rows, start=1):
        try:
            dated.append(_Dated(parse_timestamp(row.get(field)), row))
        except ValueError as exc:
            raise ValueError(f"row {number}: field {field!r} is {exc}") from exc
    dated.sort(key=lambda item: item.when)

    total = len(dated)
    test_at = _start_of_tie(dated, total - test_count)
    val_at = _start_of_tie(dated, total - test_count - val_count)
    train, val, test = dated[:val_at], dated[val_at:test_at], dated[test_at:]

    gap = embargo_days * _SECONDS_PER_DAY
    kept_val = [item for item in val if not test or test[0].when - item.when >= gap]
    following = val or test
    kept_train = [item for item in train if following[0].when - item.when >= gap]

    if not kept_train:
        raise ValueError("this split leaves no training rows; use a smaller split or embargo")
    if val_count and not kept_val:
        raise ValueError("this split leaves no validation rows; use a larger --val or no embargo")

    return TimeSplit(
        train=[item.row for item in kept_train],
        val=[item.row for item in kept_val],
        test=[item.row for item in test],
        embargoed=len(train) - len(kept_train) + len(val) - len(kept_val),
    )
