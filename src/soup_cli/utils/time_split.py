"""Split rows by time: every row of a later split is strictly newer.

A random split puts rows from after an evaluation row into the training set. When the rows are
dated facts, a model can then be scored on a past whose future it was trained on.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any, NamedTuple

_SECONDS_PER_DAY = 86400
#: Numbers below this are refused: years and compact dates (20260102) look like them.
_SECOND_FLOOR = 1e8
#: Seconds end here: the year 5138.
_SECOND_CEILING = 1e11
#: Milliseconds, 1979 to 2286. Compact date-times (202601021200, 20260102120000) fall outside.
_MILLISECOND_FLOOR = 3e11
_MILLISECOND_CEILING = 1e13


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

    Accepts ISO 8601 text (no offset = UTC) and epoch seconds (1e8 to 1e11) or milliseconds (3e11
    to 1e13), as a number or text. Raises ``ValueError`` for anything else. A ten-digit
    ``YYYYMMDDHH`` is a valid number of seconds and is read as one.
    """
    number: float | None = None
    try:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            number = float(value)
        elif isinstance(value, str):
            text = value.strip()
            # float() also reads underscores and non-ASCII digits.
            if "_" in text or not text.isascii():
                raise ValueError("not a plain number or ISO 8601")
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
    if number is not None:
        if _SECOND_FLOOR <= abs(number) < _SECOND_CEILING:
            return number
        if _MILLISECOND_FLOOR <= abs(number) < _MILLISECOND_CEILING:
            return number / 1000.0
    raise ValueError(
        "not a timestamp (use ISO 8601, epoch seconds from 1e8 to 1e11 or milliseconds from "
        "3e11 to 1e13)"
    )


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

    if val_count == 0 and test_count == 0:
        raise ValueError("0 validation and 0 test rows; use a larger --val or --test")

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

    # Decimal(str(...)) keeps a typed 0.07 at exactly 6,048 seconds; the float
    # product is 6048.000000000001 and drops rows on the boundary.
    gap = float(Decimal(str(embargo_days)) * _SECONDS_PER_DAY)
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
