"""``soup data split --by-time``: the rows of a later split are strictly newer."""

import json
import re

import pytest
from typer.testing import CliRunner

from soup_cli.cli import app
from soup_cli.utils.time_split import parse_timestamp, split_by_time

runner = CliRunner()
_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def _plain(text):
    return " ".join(_ANSI.sub("", text).split())


def _rows(days):
    return [{"id": index, "ts": f"2026-01-{day:02d}"} for index, day in enumerate(days)]


def _ids(rows):
    return [row["id"] for row in rows]


@pytest.mark.parametrize(
    "value",
    [
        "2026-01-02",
        "2026-01-02T00:00:00",
        "2026-01-02 00:00:00",
        "2026-01-02T00:00:00Z",
        "2026-01-02T00:00:00.000Z",
        "2026-01-02T05:00:00+05:00",
        " 2026-01-02 ",
        1767312000,
        1767312000.0,
        1767312000000,
        "1767312000",
        "1767312000000",
    ],
)
def test_every_spelling_is_the_same_instant(value):
    assert parse_timestamp(value) == 1767312000.0


@pytest.mark.parametrize(
    "value",
    [None, "", "yesterday", True, float("nan"), float("inf"), "nan", [], "01/02/2026",
     "20260102", 20260102, "2026", 2026, 2026.0, 0, "0", 1e8 - 1, -20260102, "1_767_312_000",
     "\u0661\u0667\u0666\u0667\u0663\u0661\u0662\u0660\u0660\u0660",
     20260102120000, "20260102120000", 202601021200, "202601021200", 1e11, "100000000000",
     3e11 - 1, 1e13, "1e13", 1e14, "1e14", 1767312000000000, "1767312000000000",
     1767312000000000000,
     -1767312000000000, 10**400],
)
def test_other_values_are_refused(value):
    with pytest.raises(ValueError, match="not a timestamp"):
        parse_timestamp(value)


@pytest.mark.parametrize(
    ("value", "seconds"),
    [(1e8, 1e8), ("100000000", 1e8), (-1e8, -1e8), (1e11 - 1, 1e11 - 1), (3e11, 3e8),
     ("300000000000", 3e8), (-3e11, -3e8), (1e13 - 1000, 1e10 - 1),
     (2026010212, 2026010212.0)],
)
def test_the_edges_of_the_seconds_and_milliseconds_ranges(value, seconds):
    assert parse_timestamp(value) == seconds


def test_no_validation_and_no_test_rows_is_refused():
    with pytest.raises(ValueError, match="0 validation and 0 test rows"):
        split_by_time(_rows([1, 2, 3]), 0, 0, "ts")


def test_validation_only_split():
    result = split_by_time(_rows([1, 2, 3]), 1, 0, "ts")
    assert (_ids(result.train), _ids(result.val), result.test) == ([0, 1], [2], [])


def test_oldest_rows_train_newest_rows_test():
    result = split_by_time(_rows([5, 1, 3, 2, 4]), 1, 1, "ts")
    assert _ids(result.train) == [1, 3, 2]
    assert _ids(result.val) == [4]
    assert _ids(result.test) == [0]
    assert result.embargoed == 0


def test_equal_timestamps_never_straddle_a_boundary():
    result = split_by_time(_rows([1, 2, 3, 3, 3, 3]), 0, 2, "ts")
    assert _ids(result.train) == [0, 1]
    assert _ids(result.test) == [2, 3, 4, 5]


def test_equal_timestamps_never_straddle_val_and_test():
    result = split_by_time(_rows([1, 2, 3, 3, 4]), 2, 2, "ts")
    assert _ids(result.train) == [0]
    assert _ids(result.val) == [1]
    assert _ids(result.test) == [2, 3, 4]


def test_equal_timestamps_never_straddle_train_and_val():
    result = split_by_time(_rows([1, 2, 2, 3, 4]), 2, 1, "ts")
    assert _ids(result.train) == [0]
    assert _ids(result.val) == [1, 2, 3]
    assert _ids(result.test) == [4]


def test_embargo_keeps_a_validation_row_exactly_at_its_edge():
    result = split_by_time(_rows([1, 3, 5]), 1, 1, "ts", embargo_days=2)
    assert _ids(result.val) == [1]


def test_same_instant_in_two_zones_is_a_tie():
    rows = [
        {"id": 0, "ts": "2026-01-01"},
        {"id": 1, "ts": "2026-01-02T00:00:00Z"},
        {"id": 2, "ts": "2026-01-02T05:00:00+05:00"},
    ]
    assert _ids(split_by_time(rows, 0, 1, "ts").test) == [1, 2]


def test_one_instant_only_is_refused():
    with pytest.raises(ValueError, match="no training rows"):
        split_by_time(_rows([1, 1, 1]), 0, 1, "ts")


def test_ties_that_empty_the_validation_split_are_refused():
    with pytest.raises(ValueError, match="no validation rows"):
        split_by_time(_rows([1, 2, 2, 2]), 1, 1, "ts")


def test_embargo_drops_rows_next_to_both_boundaries():
    result = split_by_time(_rows([1, 4, 5, 8, 9, 10]), 2, 2, "ts", embargo_days=2)
    # val starts on day 5 (cut-off day 3), test on day 9 (cut-off day 7)
    assert _ids(result.train) == [0]
    assert _ids(result.val) == [2]
    assert _ids(result.test) == [4, 5]
    assert result.embargoed == 2


def test_embargo_keeps_a_row_exactly_at_its_edge():
    result = split_by_time(_rows([1, 3, 5]), 0, 1, "ts", embargo_days=2)
    assert _ids(result.train) == [0, 1]


def test_fractional_embargo_keeps_rows_exactly_at_both_edges():
    # 0.07 days is 6,048 seconds; as a float product it is 6048.000000000001,
    # which dropped the rows sitting exactly on each boundary.
    test_at = 1780040000
    rows = [
        {"id": "far_train", "ts": test_at - 2 * 6048 - 1},
        {"id": "train_edge", "ts": test_at - 2 * 6048},
        {"id": "train_inside", "ts": test_at - 2 * 6048 + 1},
        {"id": "val_edge", "ts": test_at - 6048},
        {"id": "val_inside", "ts": test_at - 6048 + 1},
        {"id": "test", "ts": test_at},
    ]
    result = split_by_time(rows, 2, 1, "ts", embargo_days=0.07)
    assert [row["id"] for row in result.train] == ["far_train", "train_edge"]
    assert [row["id"] for row in result.val] == ["val_edge"]
    assert result.embargoed == 2


def test_embargo_that_empties_train_is_refused():
    with pytest.raises(ValueError, match="no training rows"):
        split_by_time(_rows([1, 2, 3]), 0, 1, "ts", embargo_days=30)


@pytest.mark.parametrize("days", [-1, float("nan"), float("inf"), True])
def test_bad_embargo_is_refused(days):
    with pytest.raises(ValueError, match="embargo must be"):
        split_by_time(_rows([1, 2, 3]), 0, 1, "ts", embargo_days=days)


def test_missing_field_names_the_row():
    rows = _rows([1, 2, 3])
    del rows[1]["ts"]
    with pytest.raises(ValueError, match="row 2.*'ts'"):
        split_by_time(rows, 0, 1, "ts")


def _write(tmp_path, rows):
    path = tmp_path / "d.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def _read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_cli_writes_a_time_split(tmp_path):
    path = _write(tmp_path, _rows([5, 1, 3, 2, 4]))
    result = runner.invoke(
        app,
        ["data", "split", str(path), "--test", "20", "--by-time", "ts", "--embargo-days", "1.5"],
    )
    assert result.exit_code == 0, (result.output, repr(result.exception))
    assert _ids(_read(tmp_path / "d_train.jsonl")) == [1, 3, 2]
    assert _ids(_read(tmp_path / "d_test.jsonl")) == [0]
    assert "Embargo: 1 rows dropped" in _plain(result.output)


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--by-time", "ts", "--stratify", "id"], "--by-time cannot be used with --stratify"),
        (["--by-time", "ts", "--stratify-semantic"], "--by-time cannot be used with"),
        (["--by-time", "ts", "--seed", "1"], "--by-time cannot be used with --seed"),
        (["--embargo-days", "1"], "--embargo-days needs --by-time"),
        (["--by-time", "nope"], "row 1"),
        (["--by-time", ""], "--by-time needs a field name"),
    ],
)
def test_cli_refuses_and_writes_nothing(tmp_path, extra, message):
    path = _write(tmp_path, _rows([1, 2, 3, 4, 5]))
    result = runner.invoke(app, ["data", "split", str(path), "--test", "20", *extra])
    assert result.exit_code == 1, (result.output, repr(result.exception))
    assert message in _plain(result.output)
    assert not (tmp_path / "d_train.jsonl").exists()


def test_cli_refuses_a_percentage_that_rounds_to_no_rows(tmp_path):
    path = _write(tmp_path, _rows([1, 2, 3, 4, 5]))
    result = runner.invoke(app, ["data", "split", str(path), "--test", "10", "--by-time", "ts"])
    assert result.exit_code == 1, (result.output, repr(result.exception))
    assert "0 validation and 0 test rows" in _plain(result.output)
    assert not (tmp_path / "d_train.jsonl").exists()
