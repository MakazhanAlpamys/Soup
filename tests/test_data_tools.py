"""Tests for data tools: convert, merge, dedup, stats, and reverse format conversion."""

import json
from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from soup_cli.cli import app
from soup_cli.data.formats import (
    format_to_messages,
    messages_to_format,
)
from soup_cli.data.validator import extended_stats
from tests.conftest import strip_ansi

runner = CliRunner()


def _collapsed(text: str) -> str:
    """ANSI-stripped, whitespace-collapsed CLI output, safe to substring-match."""
    return " ".join(strip_ansi(text).split())


# --- Reverse format conversion tests ---


def test_messages_to_alpaca():
    """Convert messages → alpaca format."""
    row = {"messages": [
        {"role": "user", "content": "What is AI?"},
        {"role": "assistant", "content": "AI is artificial intelligence."},
    ]}
    result = messages_to_format(row, "alpaca")
    assert result["instruction"] == "What is AI?"
    assert result["output"] == "AI is artificial intelligence."


def test_messages_to_alpaca_with_system():
    """System message should be preserved in alpaca format."""
    row = {"messages": [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi!"},
    ]}
    result = messages_to_format(row, "alpaca")
    assert result["system"] == "You are helpful."
    assert result["instruction"] == "Hello"
    assert result["output"] == "Hi!"


def test_messages_to_sharegpt():
    """Convert messages → sharegpt format."""
    row = {"messages": [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi!"},
    ]}
    result = messages_to_format(row, "sharegpt")
    assert result["conversations"][0]["from"] == "human"
    assert result["conversations"][0]["value"] == "Hello"
    assert result["conversations"][1]["from"] == "gpt"
    assert result["conversations"][1]["value"] == "Hi!"


def test_messages_to_chatml():
    """Convert messages → chatml should be identity."""
    row = {"messages": [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi!"},
    ]}
    result = messages_to_format(row, "chatml")
    assert result == row


def test_roundtrip_alpaca_to_chatml_to_alpaca():
    """Converting alpaca → chatml → alpaca should preserve content."""
    original = {"instruction": "Explain X", "input": "", "output": "X is amazing."}
    chatml = format_to_messages(original, "alpaca")
    assert chatml is not None
    back = messages_to_format(chatml, "alpaca")
    assert back["instruction"] == original["instruction"]
    assert back["output"] == original["output"]


def test_roundtrip_sharegpt_to_chatml_to_sharegpt():
    """Converting sharegpt → chatml → sharegpt should preserve content."""
    original = {"conversations": [
        {"from": "human", "value": "Hello"},
        {"from": "gpt", "value": "Hi!"},
    ]}
    chatml = format_to_messages(original, "sharegpt")
    assert chatml is not None
    back = messages_to_format(chatml, "sharegpt")
    assert back["conversations"][0]["from"] == "human"
    assert back["conversations"][0]["value"] == "Hello"


def test_messages_to_invalid_format():
    """Invalid target format should raise ValueError."""
    row = {"messages": [{"role": "user", "content": "Hello"}]}
    with pytest.raises(ValueError, match="Cannot convert"):
        messages_to_format(row, "dpo")


# --- Extended stats tests ---


def test_extended_stats_basic():
    """Extended stats should compute percentiles and token counts."""
    data = [
        {"instruction": "short", "output": "ok"},
        {"instruction": "a bit longer instruction here", "output": "response text here"},
        {"instruction": "x" * 200, "output": "y" * 100},
    ]
    result = extended_stats(data)
    assert result["total"] == 3
    assert result["length_p50"] > 0
    assert result["avg_tokens"] > 0
    assert result["min_tokens"] >= 1
    assert len(result["lengths"]) == 3


def test_extended_stats_empty():
    """Extended stats on empty data should return zeros."""
    result = extended_stats([])
    assert result["total"] == 0
    assert result["avg_tokens"] == 0


# --- CLI data command tests ---


@pytest.fixture
def sample_alpaca_file(tmp_path: Path) -> Path:
    """Create a sample alpaca JSONL file."""
    data = [
        {"instruction": "What is AI?", "input": "", "output": "AI is..."},
        {"instruction": "Explain ML", "input": "", "output": "ML is..."},
        {"instruction": "What is DL?", "input": "", "output": "DL is..."},
    ]
    filepath = tmp_path / "sample.jsonl"
    with open(filepath, "w") as f:
        for row in data:
            f.write(json.dumps(row) + "\n")
    return filepath


@pytest.fixture
def sample_sharegpt_file(tmp_path: Path) -> Path:
    """Create a sample sharegpt JSONL file."""
    data = [
        {"conversations": [
            {"from": "human", "value": "Hello"},
            {"from": "gpt", "value": "Hi!"},
        ]},
        {"conversations": [
            {"from": "human", "value": "How are you?"},
            {"from": "gpt", "value": "I'm good!"},
        ]},
    ]
    filepath = tmp_path / "sharegpt.jsonl"
    with open(filepath, "w") as f:
        for row in data:
            f.write(json.dumps(row) + "\n")
    return filepath


def test_convert_command(sample_alpaca_file, tmp_path, monkeypatch):
    """soup data convert should convert alpaca → sharegpt."""
    monkeypatch.chdir(tmp_path)
    output = str(tmp_path / "output.jsonl")
    result = runner.invoke(
        app, ["data", "convert", str(sample_alpaca_file), "--to", "sharegpt", "-o", output]
    )
    assert result.exit_code == 0
    assert "Converted" in result.output

    # Verify output file
    with open(output) as f:
        lines = f.readlines()
    assert len(lines) == 3
    first = json.loads(lines[0])
    assert "conversations" in first


def test_convert_same_format(sample_alpaca_file):
    """Converting to same format should warn and exit."""
    result = runner.invoke(
        app, ["data", "convert", str(sample_alpaca_file), "--to", "alpaca"]
    )
    assert result.exit_code == 0
    assert "Nothing to convert" in result.output


def test_convert_missing_file():
    """Converting nonexistent file should fail."""
    result = runner.invoke(app, ["data", "convert", "nonexistent.jsonl", "--to", "chatml"])
    assert result.exit_code == 1


@pytest.mark.parametrize(
    ("filename", "rows", "target_fmt", "expected_fragment"),
    [
        (
            "mixed.jsonl",
            [
                {"instruction": "Add 2 and 2", "input": "", "output": "4"},
                {"instruction": "Name a colour", "input": "", "output": "Blue"},
                {
                    "messages": [
                        {"role": "user", "content": "Hi"},
                        {"role": "assistant", "content": "Hello!"},
                    ]
                },
            ],
            "chatml",
            "mixes unrelated shapes",
        ),
        ("unk.jsonl", [{"label": 1, "score": 0.9}], "alpaca", "Cannot detect format"),
        ("empty.jsonl", [{}, {}], "chatml", "Cannot detect format"),
        ("markup.jsonl", [{"[red]k": 1}], "chatml", "Cannot detect format"),
    ],
)
def test_convert_undetectable_format_exits_cleanly_without_writing(
    tmp_path, monkeypatch, filename, rows, target_fmt, expected_fragment
):
    """#3513: undetectable format prints an error, exits 1, no traceback, no output written."""
    monkeypatch.chdir(tmp_path)
    src = tmp_path / filename
    src.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )
    out = tmp_path / "out.jsonl"
    result = runner.invoke(app, ["data", "convert", str(src), "--to", target_fmt, "-o", str(out)])
    assert result.exit_code == 1
    assert result.exception is None or isinstance(result.exception, SystemExit)
    plain = " ".join(strip_ansi(result.output).split())
    assert "Traceback" not in plain
    assert expected_fragment in plain
    assert "has no --from option" in plain
    assert not out.exists()


def test_convert_undetectable_format_preserves_existing_output_and_default_path(
    tmp_path, monkeypatch
):
    """#3513: an existing -o file stays byte-identical and no default output is created."""
    monkeypatch.chdir(tmp_path)
    src = tmp_path / "unk.jsonl"
    src.write_text('{"label": 1, "score": 0.9}\n', encoding="utf-8")

    existing = tmp_path / "out.jsonl"
    sentinel = b'{"kept": true}\n'
    existing.write_bytes(sentinel)
    res_with_o = runner.invoke(
        app, ["data", "convert", str(src), "--to", "chatml", "-o", str(existing)]
    )
    assert res_with_o.exit_code == 1
    assert existing.read_bytes() == sentinel

    res_default = runner.invoke(app, ["data", "convert", str(src), "--to", "chatml"])
    assert res_default.exit_code == 1
    assert not (tmp_path / "unk_chatml.jsonl").exists()


def test_merge_command(sample_alpaca_file, sample_sharegpt_file, tmp_path, monkeypatch):
    """soup data merge should merge files."""
    monkeypatch.chdir(tmp_path)
    output = str(tmp_path / "merged.jsonl")
    result = runner.invoke(
        app,
        ["data", "merge", str(sample_alpaca_file), str(sample_sharegpt_file), "-o", output],
    )
    assert result.exit_code == 0
    assert "Merged" in result.output
    assert "5 rows" in strip_ansi(result.output)  # 3 + 2

    with open(output) as f:
        lines = f.readlines()
    assert len(lines) == 5


def test_merge_missing_file(sample_alpaca_file):
    """Merge with nonexistent file should fail."""
    result = runner.invoke(
        app, ["data", "merge", str(sample_alpaca_file), "nonexistent.jsonl"]
    )
    assert result.exit_code == 1


def test_stats_command(sample_alpaca_file):
    """soup data stats should show extended statistics."""
    result = runner.invoke(app, ["data", "stats", str(sample_alpaca_file)])
    assert result.exit_code == 0
    assert "p50" in result.output
    assert "Tokens" in result.output
    assert "Text Length Distribution" in result.output


def test_stats_missing_file():
    """Stats on nonexistent file should fail."""
    result = runner.invoke(app, ["data", "stats", "nonexistent.jsonl"])
    assert result.exit_code == 1


# --- Alpaca refusal at the commands (#2981) ---


def _chatml_row(*turns: tuple[str, str]) -> dict:
    """Build a chatml row from (role, content) turns."""
    return {"messages": [{"role": role, "content": content} for role, content in turns]}


_SINGLE_TURN = _chatml_row(("user", "What is 2+2?"), ("assistant", "4"))
_TWO_TURNS = _chatml_row(
    ("user", "What is 2+2?"),
    ("assistant", "4"),
    ("user", "And what is 3+3?"),
    ("assistant", "6"),
)


@pytest.fixture
def mixed_chatml_file(tmp_path: Path) -> Path:
    """One single-turn row and one two-turn row, as chatml."""
    filepath = tmp_path / "mixed.jsonl"
    with open(filepath, "w") as f:
        for row in (_SINGLE_TURN, _TWO_TURNS):
            f.write(json.dumps(row) + "\n")
    return filepath


@pytest.fixture
def multiturn_chatml_file(tmp_path: Path) -> Path:
    """Two rows, both with two exchanges, as chatml."""
    filepath = tmp_path / "multiturn.jsonl"
    with open(filepath, "w") as f:
        for row in (_TWO_TURNS, _TWO_TURNS):
            f.write(json.dumps(row) + "\n")
    return filepath


def test_convert_alpaca_counts_multiturn_row_as_failed(mixed_chatml_file, tmp_path, monkeypatch):
    """A two-turn row is counted as failed, not shortened to its last exchange."""
    monkeypatch.chdir(tmp_path)
    output = str(tmp_path / "converted.jsonl")
    result = runner.invoke(
        app, ["data", "convert", str(mixed_chatml_file), "--to", "alpaca", "-o", output]
    )
    assert result.exit_code == 0
    assert "1 rows failed to convert." in " ".join(strip_ansi(result.output).split())

    with open(output) as f:
        lines = f.readlines()
    assert len(lines) == 1
    only = json.loads(lines[0])
    assert only["instruction"] == "What is 2+2?"
    assert only["output"] == "4"


def test_convert_alpaca_all_multiturn_rows_fail(multiturn_chatml_file, tmp_path, monkeypatch):
    """When every row has more turns than alpaca holds, convert stops."""
    monkeypatch.chdir(tmp_path)
    output = str(tmp_path / "converted.jsonl")
    result = runner.invoke(
        app, ["data", "convert", str(multiturn_chatml_file), "--to", "alpaca", "-o", output]
    )
    assert result.exit_code == 1
    assert "All rows failed to convert." in _collapsed(result.output)
    assert not Path(output).exists()


@patch("soup_cli.commands.data._hf_download_dataset")
@pytest.mark.parametrize(
    ("rows", "diagnostic"),
    [
        ([{"label": 1, "score": 0.9}], "Cannot detect format at row 0"),
        ([_SINGLE_TURN, {"instruction": "Return 4", "output": "4"}], "mixes unrelated shapes"),
    ],
    ids=["unrecognized", "mixed"],
)
@pytest.mark.parametrize("target_given", [True, False], ids=["convert", "raw"])
def test_download_requires_detectable_source_only_for_conversion(
    mock_download, tmp_path, monkeypatch, rows, diagnostic, target_given,
):
    monkeypatch.chdir(tmp_path)
    mock_download.return_value = rows
    output = tmp_path / "downloaded.jsonl"
    existing = b'{"existing": true}\n'
    output.write_bytes(existing)
    args = ["data", "download", "test/dataset", "-o", str(output)]
    if target_given:
        args.extend(["--format", "alpaca"])

    result = runner.invoke(app, args)

    if target_given:
        assert result.exit_code == 1, (result.output, result.exception)
        message = _collapsed(result.output)
        assert diagnostic in message
        assert "Omit --format" in message
        assert output.read_bytes() == existing
    else:
        assert result.exit_code == 0, (result.output, result.exception)
        written = output.read_text(encoding="utf-8").splitlines()
        assert [json.loads(line) for line in written] == rows


@patch("soup_cli.commands.data._hf_download_dataset")
def test_download_alpaca_reports_left_out_rows(mock_download, tmp_path, monkeypatch):
    """download --format alpaca says how many rows it left out."""
    monkeypatch.chdir(tmp_path)
    mock_download.return_value = [_SINGLE_TURN, _TWO_TURNS]
    output = tmp_path / "downloaded.jsonl"

    result = runner.invoke(
        app,
        ["data", "download", "test/dataset", "--format", "alpaca", "-o", str(output)],
    )
    assert result.exit_code == 0
    assert (
        "1 rows were left out because they do not convert to alpaca."
        in " ".join(strip_ansi(result.output).split())
    )

    lines = output.read_text(encoding="utf-8").strip().split("\n")
    assert len(lines) == 1
    only = json.loads(lines[0])
    assert only["instruction"] == "What is 2+2?"
    assert only["output"] == "4"


@patch("soup_cli.commands.data._hf_download_dataset")
def test_download_alpaca_all_rows_left_out_fails(mock_download, tmp_path, monkeypatch):
    """When no downloaded row converts to alpaca, download stops with exit 1."""
    monkeypatch.chdir(tmp_path)
    mock_download.return_value = [_TWO_TURNS, _TWO_TURNS]
    output = tmp_path / "downloaded.jsonl"

    result = runner.invoke(
        app,
        ["data", "download", "test/dataset", "--format", "alpaca", "-o", str(output)],
    )
    assert result.exit_code == 1
    assert "All rows failed to convert." in _collapsed(result.output)
    assert not output.exists()


# --- Alpaca needs one whole exchange (#3491) ---

_USER_ONLY = _chatml_row(("user", "What is two plus two?"))
_ANSWER_FIRST = _chatml_row(("assistant", "Four."), ("user", "What is two plus two?"))
_SYSTEM_ONLY = _chatml_row(("system", "Be brief."))
_HI = _chatml_row(("user", "Hi"), ("assistant", "Hello!"))


def _write_rows(path: Path, rows: list[dict]) -> Path:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    return path


def test_convert_alpaca_counts_rows_without_one_exchange_as_failed(tmp_path, monkeypatch):
    """No answer, answer first and system only are failed rows, not empty fields."""
    monkeypatch.chdir(tmp_path)
    source = _write_rows(tmp_path / "c.jsonl", [_USER_ONLY, _ANSWER_FIRST, _SYSTEM_ONLY, _HI])
    output = tmp_path / "a.jsonl"

    result = runner.invoke(
        app, ["data", "convert", str(source), "--to", "alpaca", "-o", str(output)]
    )

    assert result.exit_code == 0, (result.output, result.exception)
    message = " ".join(strip_ansi(result.output).split())
    assert "Converted 1 rows" in message
    assert "3 rows failed to convert." in message
    written = output.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line) for line in written] == [
        {"instruction": "Hi", "input": "", "output": "Hello!"}
    ]


def test_convert_alpaca_no_row_with_one_exchange_fails(tmp_path, monkeypatch):
    """A file where no row holds one exchange stops before writing."""
    monkeypatch.chdir(tmp_path)
    source = _write_rows(tmp_path / "c.jsonl", [_USER_ONLY, _ANSWER_FIRST, _SYSTEM_ONLY])
    output = tmp_path / "a.jsonl"

    result = runner.invoke(
        app, ["data", "convert", str(source), "--to", "alpaca", "-o", str(output)]
    )

    assert result.exit_code == 1, (result.output, result.exception)
    assert "All rows failed to convert." in _collapsed(result.output)
    assert not output.exists()


def test_convert_sharegpt_keeps_rows_without_one_exchange(tmp_path, monkeypatch):
    """ShareGPT holds any turn list, so the same rows all convert to it."""
    monkeypatch.chdir(tmp_path)
    source = _write_rows(tmp_path / "c.jsonl", [_USER_ONLY, _ANSWER_FIRST, _SYSTEM_ONLY, _HI])
    output = tmp_path / "s.jsonl"

    result = runner.invoke(
        app, ["data", "convert", str(source), "--to", "sharegpt", "-o", str(output)]
    )

    assert result.exit_code == 0, (result.output, result.exception)
    message = " ".join(strip_ansi(result.output).split())
    assert "Converted 4 rows" in message
    assert "failed to convert" not in message
    assert len(output.read_text(encoding="utf-8").splitlines()) == 4


@patch("soup_cli.commands.data._hf_download_dataset")
def test_download_alpaca_leaves_out_row_without_one_exchange(
    mock_download, tmp_path, monkeypatch,
):
    """download --format alpaca leaves out a row with no answer and says so."""
    monkeypatch.chdir(tmp_path)
    mock_download.return_value = [_USER_ONLY, _HI]
    output = tmp_path / "downloaded.jsonl"

    result = runner.invoke(
        app,
        ["data", "download", "test/dataset", "--format", "alpaca", "-o", str(output)],
    )

    assert result.exit_code == 0, (result.output, result.exception)
    message = " ".join(strip_ansi(result.output).split())
    assert "1 rows were left out because they do not convert to alpaca." in message
    written = output.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line) for line in written] == [
        {"instruction": "Hi", "input": "", "output": "Hello!"}
    ]
