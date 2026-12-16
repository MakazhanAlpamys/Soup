"""Tests for soup data split — train/val/test splitting."""

import json
from pathlib import Path

import pytest

from tests.conftest import strip_ansi


def _plain(output: str) -> str:
    """ANSI-stripped, whitespace-collapsed CLI output."""
    return " ".join(strip_ansi(output).split())


def _make_jsonl(path: Path, count: int, field: str = "category"):
    """Create a JSONL file with count rows, optional category field."""
    lines = []
    for idx in range(count):
        row = {"text": f"sample {idx}", field: f"cat_{idx % 3}"}
        lines.append(json.dumps(row))
    path.write_text("\n".join(lines), encoding="utf-8")


def _read_jsonl(path: Path) -> list:
    """Read JSONL file and return list of dicts."""
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


# ─── CLI Tests ────────────────────────────────────────────────────────────


class TestDataSplitCLI:
    """Test soup data split command via CLI."""

    def test_split_in_help(self):
        """Data help should mention split subcommand."""
        from typer.testing import CliRunner

        from soup_cli.cli import app

        runner = CliRunner()
        result = runner.invoke(app, ["data", "--help"])
        assert "split" in result.output.lower()

    def test_split_basic_ratio(self, tmp_path):
        """Basic split with --val 20 should produce two files."""
        from typer.testing import CliRunner

        from soup_cli.cli import app

        data_file = tmp_path / "data.jsonl"
        _make_jsonl(data_file, 100)

        runner = CliRunner()
        result = runner.invoke(
            app,
            ["data", "split", str(data_file), "--val", "20"],
        )
        assert result.exit_code == 0

        train_file = tmp_path / "data_train.jsonl"
        val_file = tmp_path / "data_val.jsonl"
        assert train_file.exists()
        assert val_file.exists()

        train_rows = _read_jsonl(train_file)
        val_rows = _read_jsonl(val_file)
        assert len(train_rows) + len(val_rows) == 100
        assert len(val_rows) == 20

    @pytest.mark.parametrize(
        ("flag", "split_name", "output_suffix"),
        [("--val", "validation", "val"), ("--test", "test", "test")],
    )
    def test_positive_percentage_rounding_to_zero_is_reported(
        self, tmp_path, flag, split_name, output_suffix,
    ):
        from typer.testing import CliRunner

        from soup_cli.cli import app

        data_file = tmp_path / "data.jsonl"
        _make_jsonl(data_file, 3)

        result = CliRunner().invoke(
            app, ["data", "split", str(data_file), flag, "10"],
        )
        output = _plain(result.output)
        assert result.exit_code == 0, output
        assert f"--{output_suffix} 10% rounds to 0 rows" in output
        assert split_name in output
        assert "larger percentage" in output and "--absolute" in output

        train_file = tmp_path / "data_train.jsonl"
        omitted_file = tmp_path / f"data_{output_suffix}.jsonl"
        assert len(_read_jsonl(train_file)) == 3
        assert not omitted_file.exists()

    @pytest.mark.parametrize(
        ("flag", "output_suffix"), [("--val", "val"), ("--test", "test")],
    )
    def test_absolute_count_one_still_writes_requested_split(
        self, tmp_path, flag, output_suffix,
    ):
        from typer.testing import CliRunner

        from soup_cli.cli import app

        data_file = tmp_path / "data.jsonl"
        _make_jsonl(data_file, 3)

        result = CliRunner().invoke(
            app, ["data", "split", str(data_file), flag, "1", "--absolute"],
        )
        output = _plain(result.output)
        assert result.exit_code == 0, output
        assert "rounds to 0 rows" not in output
        split_file = tmp_path / f"data_{output_suffix}.jsonl"
        assert len(_read_jsonl(split_file)) == 1

    def test_split_train_val_test(self, tmp_path):
        """Split with --val 10 --test 10 should produce three files."""
        from typer.testing import CliRunner

        from soup_cli.cli import app

        data_file = tmp_path / "data.jsonl"
        _make_jsonl(data_file, 100)

        runner = CliRunner()
        result = runner.invoke(
            app,
            ["data", "split", str(data_file), "--val", "10", "--test", "10"],
        )
        assert result.exit_code == 0

        train_file = tmp_path / "data_train.jsonl"
        val_file = tmp_path / "data_val.jsonl"
        test_file = tmp_path / "data_test.jsonl"
        assert train_file.exists()
        assert val_file.exists()
        assert test_file.exists()

        train_rows = _read_jsonl(train_file)
        val_rows = _read_jsonl(val_file)
        test_rows = _read_jsonl(test_file)
        assert len(train_rows) + len(val_rows) + len(test_rows) == 100
        assert len(val_rows) == 10
        assert len(test_rows) == 10

    def test_split_absolute_counts(self, tmp_path):
        """Split with --absolute should use absolute counts."""
        from typer.testing import CliRunner

        from soup_cli.cli import app

        data_file = tmp_path / "data.jsonl"
        _make_jsonl(data_file, 100)

        runner = CliRunner()
        result = runner.invoke(
            app,
            ["data", "split", str(data_file), "--val", "15", "--absolute"],
        )
        assert result.exit_code == 0

        val_file = tmp_path / "data_val.jsonl"
        val_rows = _read_jsonl(val_file)
        assert len(val_rows) == 15

    def test_split_seed_reproducible(self, tmp_path):
        """Same seed should produce the same split."""
        from typer.testing import CliRunner

        from soup_cli.cli import app

        data_file = tmp_path / "data.jsonl"
        _make_jsonl(data_file, 50)

        runner = CliRunner()

        # First run
        result1 = runner.invoke(
            app,
            ["data", "split", str(data_file), "--val", "20", "--seed", "42"],
        )
        assert result1.exit_code == 0
        val1 = _read_jsonl(tmp_path / "data_val.jsonl")

        # Second run (overwrite)
        result2 = runner.invoke(
            app,
            ["data", "split", str(data_file), "--val", "20", "--seed", "42"],
        )
        assert result2.exit_code == 0
        val2 = _read_jsonl(tmp_path / "data_val.jsonl")

        assert val1 == val2

    def test_split_file_not_found(self, tmp_path):
        """Should error if input file doesn't exist."""
        from typer.testing import CliRunner

        from soup_cli.cli import app

        runner = CliRunner()
        result = runner.invoke(
            app,
            ["data", "split", str(tmp_path / "nope.jsonl"), "--val", "10"],
        )
        assert result.exit_code != 0

    def test_split_no_val_or_test(self, tmp_path):
        """Should error if neither --val nor --test is specified."""
        from typer.testing import CliRunner

        from soup_cli.cli import app

        data_file = tmp_path / "data.jsonl"
        _make_jsonl(data_file, 50)

        runner = CliRunner()
        result = runner.invoke(
            app,
            ["data", "split", str(data_file)],
        )
        assert result.exit_code != 0

    def test_split_empty_dataset(self, tmp_path):
        """Should error on empty dataset."""
        from typer.testing import CliRunner

        from soup_cli.cli import app

        data_file = tmp_path / "data.jsonl"
        data_file.write_text("", encoding="utf-8")

        runner = CliRunner()
        result = runner.invoke(
            app,
            ["data", "split", str(data_file), "--val", "10"],
        )
        assert result.exit_code != 0


# ─── Edge Case Tests ─────────────────────────────────────────────────────


class TestDataSplitEdgeCases:
    """Test edge cases for data split."""

    def test_split_val_pct_too_large(self, tmp_path):
        """val=90 should work but leave 10% for train."""
        from typer.testing import CliRunner

        from soup_cli.cli import app

        data_file = tmp_path / "data.jsonl"
        _make_jsonl(data_file, 100)

        runner = CliRunner()
        result = runner.invoke(
            app,
            ["data", "split", str(data_file), "--val", "90"],
        )
        assert result.exit_code == 0
        train_rows = _read_jsonl(tmp_path / "data_train.jsonl")
        assert len(train_rows) == 10

    def test_split_stratified(self, tmp_path):
        """Stratified split should preserve category distribution."""
        from typer.testing import CliRunner

        from soup_cli.cli import app

        data_file = tmp_path / "data.jsonl"
        _make_jsonl(data_file, 90)  # 30 per category (cat_0, cat_1, cat_2)

        runner = CliRunner()
        result = runner.invoke(
            app,
            [
                "data", "split", str(data_file),
                "--val", "30", "--stratify", "category",
            ],
        )
        assert result.exit_code == 0

        val_rows = _read_jsonl(tmp_path / "data_val.jsonl")
        # Each category should have ~10 samples (30% of 30)
        categories = {}
        for row in val_rows:
            cat = row.get("category", "unknown")
            categories[cat] = categories.get(cat, 0) + 1

        # Each category should be represented
        assert len(categories) == 3
        # Should be roughly equal (~9-10 each from 30, rounding allowed)
        for count in categories.values():
            assert 8 <= count <= 11

    def test_split_absolute_val_exceeds_dataset(self, tmp_path):
        """Should error if absolute val count exceeds dataset size."""
        from typer.testing import CliRunner

        from soup_cli.cli import app

        data_file = tmp_path / "data.jsonl"
        _make_jsonl(data_file, 10)

        runner = CliRunner()
        result = runner.invoke(
            app,
            ["data", "split", str(data_file), "--val", "20", "--absolute"],
        )
        assert result.exit_code != 0


class TestStratifiedSplitExactCounts:
    """Regression coverage for exact global stratified split counts (#2806)."""

    @pytest.mark.parametrize(
        ("val", "test", "absolute", "expected"),
        [
            (1, 1, True, (88, 1, 1)),
            (20, 10, True, (60, 20, 10)),
            (8, 5, False, (79, 7, 4)),
        ],
    )
    def test_exact_global_counts_and_row_conservation(
        self, tmp_path, val, test, absolute, expected
    ):
        from typer.testing import CliRunner

        from soup_cli.cli import app

        data_file = tmp_path / "data.jsonl"
        _make_jsonl(data_file, 90)
        args = [
            "data", "split", str(data_file),
            "--val", str(val),
            "--test", str(test),
            "--stratify", "category",
            "--seed", "42",
        ]
        if absolute:
            args.append("--absolute")

        result = CliRunner().invoke(app, args)
        assert result.exit_code == 0, result.output

        train = _read_jsonl(tmp_path / "data_train.jsonl")
        val_rows = _read_jsonl(tmp_path / "data_val.jsonl")
        test_rows = _read_jsonl(tmp_path / "data_test.jsonl")
        assert (len(train), len(val_rows), len(test_rows)) == expected

        all_text = [
            row["text"] for split in (train, val_rows, test_rows) for row in split
        ]
        assert len(all_text) == len(set(all_text)) == 90
        assert set(all_text) == {f"sample {index}" for index in range(90)}

    def test_small_strata_respect_capacity_and_redistribute(self):
        from soup_cli.commands.data import _stratified_split

        rows = [
            {"id": 0, "category": "one"},
            {"id": 1, "category": "two"},
            {"id": 2, "category": "two"},
            *({"id": index, "category": "large"} for index in range(3, 10)),
        ]

        train, val, test = _stratified_split(
            rows, 3, 2, "category", seed=11
        )

        assert (len(train), len(val), len(test)) == (5, 3, 2)
        capacities = {"one": 1, "two": 2, "large": 7}
        for category, capacity in capacities.items():
            assert sum(
                row["category"] == category for row in val + test
            ) <= capacity
        assert sum(row["category"] == "large" for row in val + test) == 3
        all_ids = [row["id"] for split in (train, val, test) for row in split]
        assert sorted(all_ids) == list(range(len(rows)))
        assert len(all_ids) == len(set(all_ids))

    def test_same_seed_is_deterministic(self):
        from soup_cli.commands.data import _stratified_split

        rows = [
            {"id": index, "category": f"cat_{index % 4}"}
            for index in range(40)
        ]

        first = _stratified_split(rows, 7, 5, "category", seed=29)
        second = _stratified_split(rows, 7, 5, "category", seed=29)

        assert first == second

    def test_no_remainder_ties_preserve_v0780_split(self) -> None:
        from soup_cli.commands.data import _stratified_split

        rows = [
            *({"id": index, "category": "large"} for index in range(7)),
            *({"id": index, "category": "medium"} for index in range(7, 9)),
            {"id": 9, "category": "small"},
        ]
        train, val, test = _stratified_split(rows, 2, 1, "category", seed=42)

        # Neither pass has tied remainders. These ordered IDs come from v0.78.0.
        assert [row["id"] for row in train] == [4, 2, 6, 0, 5, 7, 9]
        assert [row["id"] for row in val] == [3, 8]
        assert [row["id"] for row in test] == [1]

    @pytest.mark.parametrize(
        ("rows_per_group", "val_count", "test_count"),
        [
            pytest.param(1, 3, 0, id="combined-holdout"),
            pytest.param(2, 5, 3, id="test-allocation"),
        ],
    )
    def test_remainder_ties_follow_seed(
        self, rows_per_group: int, val_count: int, test_count: int
    ) -> None:
        from soup_cli.commands.data import _stratified_split

        # Singletons compete for validation; pairs each get one holdout,
        # so only the allocation of test rows breaks ties in the second case.
        rows = [
            {"id": index, "category": f"cat_{index // rows_per_group}"}
            for index in range(8 * rows_per_group)
        ]
        expected_counts = (len(rows) - val_count - test_count, val_count, test_count)
        expected_ids = list(range(len(rows)))
        remainder_groups = []

        for seed in range(10):
            split = _stratified_split(rows, val_count, test_count, "category", seed=seed)
            train, val, test = split
            assert (len(train), len(val), len(test)) == expected_counts
            assert sorted(row["id"] for part in split for row in part) == expected_ids
            assert split == _stratified_split(rows, val_count, test_count, "category", seed=seed)

            partition = test if test_count else val
            remainder_groups.append(frozenset(row["category"] for row in partition))

        assert len(set(remainder_groups)) > 1
        assert remainder_groups[1] != remainder_groups[2]

    def test_semantic_stratification_uses_exact_shared_allocation(
        self, tmp_path, monkeypatch
    ):
        from typer.testing import CliRunner

        from soup_cli.cli import app
        from soup_cli.commands import data as data_command

        data_file = tmp_path / "semantic.jsonl"
        _make_jsonl(data_file, 90)
        labels = [f"cluster_{index % 3}" for index in range(90)]
        monkeypatch.setattr(
            data_command,
            "_get_semantic_labels",
            lambda data, num_clusters, seed=None: labels,
        )

        result = CliRunner().invoke(
            app,
            [
                "data", "split", str(data_file),
                "--val", "1", "--test", "1", "--absolute",
                "--stratify-semantic", "--seed", "5",
            ],
        )
        assert result.exit_code == 0, result.output

        train = _read_jsonl(tmp_path / "semantic_train.jsonl")
        val = _read_jsonl(tmp_path / "semantic_val.jsonl")
        test = _read_jsonl(tmp_path / "semantic_test.jsonl")
        assert (len(train), len(val), len(test)) == (88, 1, 1)
        all_text = [row["text"] for split in (train, val, test) for row in split]
        assert len(all_text) == len(set(all_text)) == 90
        assert set(all_text) == {f"sample {index}" for index in range(90)}


# ─── Security Tests ──────────────────────────────────────────────────────


class TestDataSplitSecurity:
    """Security tests for data split."""

    def test_output_files_in_same_directory(self, tmp_path):
        """Output files should be created in the same directory as input."""
        from typer.testing import CliRunner

        from soup_cli.cli import app

        data_file = tmp_path / "data.jsonl"
        _make_jsonl(data_file, 20)

        runner = CliRunner()
        result = runner.invoke(
            app,
            ["data", "split", str(data_file), "--val", "20"],
        )
        assert result.exit_code == 0

        # Output should be in same dir as input
        assert (tmp_path / "data_train.jsonl").exists()
        assert (tmp_path / "data_val.jsonl").exists()


# ─── Bounds and Validation Tests (#2965) ─────────────────────────────────


class TestDataSplitBoundsValidation:
    """Regression tests for #2965: boundary validation on --val and --test."""

    def test_split_val_zero_rejected(self, tmp_path):
        """--val 0 yields no split at all and must be refused."""
        from typer.testing import CliRunner

        from soup_cli.cli import app

        data_file = tmp_path / "data.jsonl"
        _make_jsonl(data_file, 10)

        runner = CliRunner()
        result = runner.invoke(app, ["data", "split", str(data_file), "--val", "0"])
        assert result.exit_code == 1
        assert "positive split" in _plain(result.output).lower()

    def test_split_test_zero_rejected(self, tmp_path):
        """--test 0 yields no split at all and must be refused."""
        from typer.testing import CliRunner

        from soup_cli.cli import app

        data_file = tmp_path / "data.jsonl"
        _make_jsonl(data_file, 10)

        runner = CliRunner()
        result = runner.invoke(app, ["data", "split", str(data_file), "--test", "0"])
        assert result.exit_code == 1
        assert "positive split" in _plain(result.output).lower()

    def test_split_both_zero_rejected(self, tmp_path):
        """--val 0 --test 0 yields no split at all and must be refused."""
        from typer.testing import CliRunner

        from soup_cli.cli import app

        data_file = tmp_path / "data.jsonl"
        _make_jsonl(data_file, 10)

        runner = CliRunner()
        result = runner.invoke(
            app,
            ["data", "split", str(data_file), "--val", "0", "--test", "0"],
        )
        assert result.exit_code == 1
        assert "positive split" in _plain(result.output).lower()

    def test_split_val_zero_absolute_rejected(self, tmp_path):
        """--val 0 with --absolute yields no split and must be refused."""
        from typer.testing import CliRunner

        from soup_cli.cli import app

        data_file = tmp_path / "data.jsonl"
        _make_jsonl(data_file, 10)

        runner = CliRunner()
        result = runner.invoke(
            app,
            ["data", "split", str(data_file), "--val", "0", "--absolute"],
        )
        assert result.exit_code == 1
        assert "positive split" in _plain(result.output).lower()

    def test_split_test_zero_absolute_rejected(self, tmp_path):
        """--test 0 with --absolute yields no split and must be refused."""
        from typer.testing import CliRunner

        from soup_cli.cli import app

        data_file = tmp_path / "data.jsonl"
        _make_jsonl(data_file, 10)

        runner = CliRunner()
        result = runner.invoke(
            app,
            ["data", "split", str(data_file), "--test", "0", "--absolute"],
        )
        assert result.exit_code == 1
        assert "positive split" in _plain(result.output).lower()

    def test_split_both_zero_absolute_rejected(self, tmp_path):
        """--val 0 --test 0 with --absolute yields no split and must be refused."""
        from typer.testing import CliRunner

        from soup_cli.cli import app

        data_file = tmp_path / "data.jsonl"
        _make_jsonl(data_file, 10)

        runner = CliRunner()
        result = runner.invoke(
            app,
            ["data", "split", str(data_file), "--val", "0", "--test", "0", "--absolute"],
        )
        assert result.exit_code == 1
        assert "positive split" in _plain(result.output).lower()

    def test_split_negative_rejected(self, tmp_path):
        """Negative split values must be refused."""
        from typer.testing import CliRunner

        from soup_cli.cli import app

        data_file = tmp_path / "data.jsonl"
        _make_jsonl(data_file, 10)

        runner = CliRunner()
        result = runner.invoke(app, ["data", "split", str(data_file), "--val", "-5"])
        assert result.exit_code == 1
        assert "non-negative" in _plain(result.output)

    def test_split_percentage_sum_exceeds_100_rejected(self, tmp_path):
        """Percentages summing to >= 100 must be refused before row slicing."""
        from typer.testing import CliRunner

        from soup_cli.cli import app

        data_file = tmp_path / "data.jsonl"
        _make_jsonl(data_file, 2)

        runner = CliRunner()
        result = runner.invoke(
            app,
            ["data", "split", str(data_file), "--val", "90", "--test", "40"],
        )
        assert result.exit_code == 1
        plain = _plain(result.output)
        assert "Split percentages must sum to less than 100" in plain

    def test_split_percentage_100_rejected(self, tmp_path):
        """--val 100 leaves no rows for train and must be refused."""
        from typer.testing import CliRunner

        from soup_cli.cli import app

        data_file = tmp_path / "data.jsonl"
        _make_jsonl(data_file, 10)

        runner = CliRunner()
        result = runner.invoke(app, ["data", "split", str(data_file), "--val", "100"])
        assert result.exit_code == 1
        plain = _plain(result.output)
        assert "Split percentages must sum to less than 100" in plain

    def test_split_percentage_sum_100_rejected(self, tmp_path):
        """--val 50 --test 50 leaves 0% for train and must be refused."""
        from typer.testing import CliRunner

        from soup_cli.cli import app

        data_file = tmp_path / "data.jsonl"
        _make_jsonl(data_file, 10)

        runner = CliRunner()
        result = runner.invoke(
            app,
            ["data", "split", str(data_file), "--val", "50", "--test", "50"],
        )
        assert result.exit_code == 1
        plain = _plain(result.output)
        assert "Split percentages must sum to less than 100" in plain

    def test_split_val_zero_with_test_allowed(self, tmp_path):
        """--val 0 with a positive --test keeps meaning no val split."""
        from typer.testing import CliRunner

        from soup_cli.cli import app

        data_file = tmp_path / "data.jsonl"
        _make_jsonl(data_file, 20)

        runner = CliRunner()
        result = runner.invoke(
            app,
            ["data", "split", str(data_file), "--val", "0", "--test", "10", "--seed", "42"],
        )
        assert result.exit_code == 0
        assert (tmp_path / "data_train.jsonl").exists()
        assert (tmp_path / "data_test.jsonl").exists()
        assert not (tmp_path / "data_val.jsonl").exists()

        train_rows = _read_jsonl(tmp_path / "data_train.jsonl")
        test_rows = _read_jsonl(tmp_path / "data_test.jsonl")
        assert len(train_rows) == 18
        assert len(test_rows) == 2
        expected_test = ["sample 5", "sample 19"]
        expected_train = [f"sample {i}" for i in range(20) if i not in (5, 19)]
        assert [r["text"] for r in train_rows] == expected_train
        assert [r["text"] for r in test_rows] == expected_test

    def test_split_test_zero_with_val_allowed(self, tmp_path):
        """--test 0 with a positive --val keeps meaning no test split."""
        from typer.testing import CliRunner

        from soup_cli.cli import app

        data_file = tmp_path / "data.jsonl"
        _make_jsonl(data_file, 20)

        runner = CliRunner()
        result = runner.invoke(
            app,
            ["data", "split", str(data_file), "--val", "10", "--test", "0", "--seed", "42"],
        )
        assert result.exit_code == 0
        assert (tmp_path / "data_train.jsonl").exists()
        assert (tmp_path / "data_val.jsonl").exists()
        assert not (tmp_path / "data_test.jsonl").exists()

        train_rows = _read_jsonl(tmp_path / "data_train.jsonl")
        val_rows = _read_jsonl(tmp_path / "data_val.jsonl")
        assert len(train_rows) == 18
        assert len(val_rows) == 2
        expected_val = ["sample 5", "sample 19"]
        expected_train = [f"sample {i}" for i in range(20) if i not in (5, 19)]
        assert [r["text"] for r in train_rows] == expected_train
        assert [r["text"] for r in val_rows] == expected_val



class TestDataSplitLeftoverFiles:
    """#3362: a split file this run did not write is named, never deleted."""

    @staticmethod
    def _split(*args: str):
        from typer.testing import CliRunner

        from soup_cli.cli import app

        result = CliRunner().invoke(app, ["data", "split", "data.jsonl", *args])
        output = _plain(result.output)
        assert result.exit_code == 0, output
        return output

    @staticmethod
    def _warning(name: str) -> str:
        return (
            f"Warning: {name} is from an earlier run and was not updated by "
            "this one; it may hold rows that are now in data_train.jsonl. "
            "Move or delete it before using it as a held-out set."
        )

    def test_test_only_run_names_the_earlier_val_file(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        _make_jsonl(tmp_path / "data.jsonl", 10)
        self._split("--val", "20", "--seed", "1")
        val_file = tmp_path / "data_val.jsonl"
        earlier_val = val_file.read_bytes()

        output = self._split("--test", "20", "--seed", "2")

        assert self._warning("data_val.jsonl") in output
        assert "data_test.jsonl is from an earlier run" not in output
        assert val_file.read_bytes() == earlier_val
        assert len(_read_jsonl(tmp_path / "data_test.jsonl")) == 2
        assert len(_read_jsonl(tmp_path / "data_train.jsonl")) == 8

    def test_val_rounding_to_zero_names_the_earlier_test_file(
        self, tmp_path, monkeypatch,
    ):
        monkeypatch.chdir(tmp_path)
        _make_jsonl(tmp_path / "data.jsonl", 10)
        self._split("--test", "20", "--seed", "2")
        test_file = tmp_path / "data_test.jsonl"
        earlier_test = test_file.read_bytes()

        output = self._split("--val", "5", "--seed", "3")

        assert "--val 5% rounds to 0 rows" in output
        assert self._warning("data_test.jsonl") in output
        assert "data_val.jsonl" not in output
        assert not (tmp_path / "data_val.jsonl").exists()
        assert test_file.read_bytes() == earlier_test
        assert len(_read_jsonl(tmp_path / "data_train.jsonl")) == 10

    def test_report_sequence_names_both_earlier_files(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        _make_jsonl(tmp_path / "data.jsonl", 10)
        self._split("--val", "20", "--seed", "1")
        self._split("--test", "20", "--seed", "2")
        earlier = {
            name: (tmp_path / name).read_bytes()
            for name in ("data_val.jsonl", "data_test.jsonl")
        }

        output = self._split("--val", "5", "--seed", "3")

        assert self._warning("data_val.jsonl") in output
        assert self._warning("data_test.jsonl") in output
        for name, content in earlier.items():
            assert (tmp_path / name).read_bytes() == content

    def test_rerun_that_writes_the_split_overwrites_it_without_a_warning(
        self, tmp_path, monkeypatch,
    ):
        monkeypatch.chdir(tmp_path)
        _make_jsonl(tmp_path / "data.jsonl", 10)
        self._split("--val", "20", "--seed", "1")

        output = self._split("--val", "20", "--seed", "2")

        assert "from an earlier run" not in output
        train = [row["text"] for row in _read_jsonl(tmp_path / "data_train.jsonl")]
        val = [row["text"] for row in _read_jsonl(tmp_path / "data_val.jsonl")]
        assert len(val) == 2
        assert sorted(train + val) == sorted(f"sample {idx}" for idx in range(10))

    def test_first_run_in_a_clean_directory_has_no_warning(
        self, tmp_path, monkeypatch,
    ):
        monkeypatch.chdir(tmp_path)
        _make_jsonl(tmp_path / "data.jsonl", 10)

        output = self._split("--test", "20", "--seed", "2")

        assert "from an earlier run" not in output
        assert not (tmp_path / "data_val.jsonl").exists()


class TestMissingStratifyField:
    """#3517: --stratify must fail with exit 3 when no row contains the field."""

    def test_absent_stratify_field_exits_3_and_writes_no_split_files(self, tmp_path, monkeypatch):
        from typer.testing import CliRunner

        from soup_cli.cli import app

        monkeypatch.chdir(tmp_path)
        rows = [{"id": i, "category": "a" if i < 4 else "b"} for i in range(8)]
        src = tmp_path / "typo.jsonl"
        src.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

        result = CliRunner().invoke(
            app,
            [
                "data", "split", str(src),
                "--absolute", "--val", "2", "--test", "2", "--seed", "42",
                "--stratify", "categroy",
            ],
        )
        assert result.exit_code == 3, result.output
        out = _plain(result.output)
        assert "categroy" in out
        assert "id" in out and "category" in out
        for suffix in ("train", "val", "test"):
            assert not (tmp_path / f"typo_{suffix}.jsonl").exists()

    def test_absent_stratify_preserves_existing_splits_and_escapes_markup(
        self, tmp_path, monkeypatch
    ):
        from typer.testing import CliRunner

        from soup_cli.cli import app

        monkeypatch.chdir(tmp_path)
        src = tmp_path / "data.jsonl"
        _make_jsonl(src, 8)
        sentinel = b'{"existing": true}\n'
        existing_train = tmp_path / "data_train.jsonl"
        existing_train.write_bytes(sentinel)

        result = CliRunner().invoke(
            app,
            ["data", "split", str(src), "--val", "25", "--stratify", "[red]bad:rocket:"],
        )
        assert result.exit_code == 3, result.output
        out = _plain(result.output)
        assert "[red]bad:rocket:" in out
        assert existing_train.read_bytes() == sentinel

    def test_partial_stratify_field_and_controls_keep_existing_behavior(
        self, tmp_path, monkeypatch
    ):
        from collections import Counter

        from typer.testing import CliRunner

        from soup_cli.cli import app

        monkeypatch.chdir(tmp_path)
        # Partially populated field still splits and groups missing rows under "unknown".
        partial = tmp_path / "partial.jsonl"
        partial_rows = [
            {"id": i, "category": "a"} if i < 4 else {"id": i}
            for i in range(8)
        ]
        partial.write_text(
            "".join(json.dumps(row) + "\n" for row in partial_rows), encoding="utf-8"
        )
        res_partial = CliRunner().invoke(
            app,
            [
                "data", "split", str(partial),
                "--absolute", "--val", "2", "--seed", "42", "--stratify", "category",
            ],
        )
        assert res_partial.exit_code == 0, res_partial.output
        val_groups = Counter(
            row.get("category", "unknown") for row in _read_jsonl(tmp_path / "partial_val.jsonl")
        )
        assert val_groups == {"a": 1, "unknown": 1}

        # Exact-match control from report: balanced a/b validation labels.
        correct = tmp_path / "correct.jsonl"
        full_rows = [{"id": i, "category": "a" if i < 4 else "b"} for i in range(8)]
        correct.write_text(
            "".join(json.dumps(row) + "\n" for row in full_rows), encoding="utf-8"
        )
        res_ok = CliRunner().invoke(
            app,
            [
                "data", "split", str(correct),
                "--absolute", "--val", "2", "--test", "2", "--seed", "42",
                "--stratify", "category",
            ],
        )
        assert res_ok.exit_code == 0, res_ok.output
        ok_val = Counter(row["category"] for row in _read_jsonl(tmp_path / "correct_val.jsonl"))
        assert ok_val == {"a": 1, "b": 1}


class TestStratifyKeepsJsonTypesDistinct:
    """#3731: --stratify must not merge the JSON integer 1 and the string "1"."""

    def test_two_row_val_takes_one_row_per_json_type(self, tmp_path, monkeypatch):
        from collections import Counter

        from typer.testing import CliRunner

        from soup_cli.cli import app

        monkeypatch.chdir(tmp_path)
        rows = [{"id": i, "category": 1 if i < 5 else "1"} for i in range(10)]
        src = tmp_path / "mixed.jsonl"
        src.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

        result = CliRunner().invoke(
            app,
            [
                "data", "split", str(src),
                "--absolute", "--val", "2", "--test", "0", "--seed", "42",
                "--stratify", "category",
            ],
        )
        assert result.exit_code == 0, result.output

        val_rows = _read_jsonl(tmp_path / "mixed_val.jsonl")
        assert len(val_rows) == 2
        types = Counter(type(row["category"]).__name__ for row in val_rows)
        assert types == {"int": 1, "str": 1}
        # Output retains the original JSON types.
        assert all(
            (row["category"] == 1) != (row["category"] == "1") for row in val_rows
        )

    def test_unhashable_json_container_categories_stay_distinct(self, tmp_path, monkeypatch):
        """The json.dumps fallback must also keep [1] and ["1"] separate."""
        from collections import Counter

        from typer.testing import CliRunner

        from soup_cli.cli import app

        monkeypatch.chdir(tmp_path)
        rows = [{"id": i, "category": [1] if i < 5 else ["1"]} for i in range(10)]
        src = tmp_path / "mixed.jsonl"
        src.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

        result = CliRunner().invoke(
            app,
            [
                "data", "split", str(src),
                "--absolute", "--val", "2", "--test", "0", "--seed", "42",
                "--stratify", "category",
            ],
        )
        assert result.exit_code == 0, result.output

        val_rows = _read_jsonl(tmp_path / "mixed_val.jsonl")
        assert len(val_rows) == 2
        rendered = Counter(json.dumps(row["category"]) for row in val_rows)
        assert rendered == {"[1]": 1, '["1"]': 1}

    def test_output_preserves_original_json_types(self, tmp_path, monkeypatch):
        from typer.testing import CliRunner

        from soup_cli.cli import app

        monkeypatch.chdir(tmp_path)
        rows = [{"id": i, "category": 1 if i < 5 else "1"} for i in range(10)]
        src = tmp_path / "mixed.jsonl"
        src.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

        result = CliRunner().invoke(
            app,
            ["data", "split", str(src), "--val", "20", "--stratify", "category"],
        )
        assert result.exit_code == 0, result.output
        val_rows = _read_jsonl(tmp_path / "mixed_val.jsonl")
        assert {row["category"] for row in val_rows} == {1, "1"}
        train_rows = _read_jsonl(tmp_path / "mixed_train.jsonl")
        assert all(row["category"] in (1, "1") for row in train_rows)
