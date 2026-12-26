"""soup data dedup --threshold: range, NaN and the MinHash band limit (#3492).

``--threshold`` had no bounds and no ``refuse_nan``. Under MinHash (the
default) ``MinHashLSH`` cannot build two or more bands near 1.0, so values
inside the documented 0.0-1.0 range (0.985, 0.99, 1.0) ended in a datasketch
traceback, and NaN slipped past datasketch's own range check to the same
traceback. Under ``--semantic`` the out-of-range values were refused by
``greedy_semdedup`` only after every row had been embedded, as an uncaught
``ValueError``.
"""

import json

import pytest
from typer.testing import CliRunner

from soup_cli.commands import data
from tests.conftest import strip_ansi

ROWS = [
    {"instruction": "Add two numbers", "output": "Use the plus sign to add them together."},
    {"instruction": "Add two numbers", "output": "Use the plus sign to add them together."},
    {"instruction": "Name a colour", "output": "Blue is a colour of the sky."},
]


def _run(tmp_path, monkeypatch, *args):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "d.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in ROWS), encoding="utf-8"
    )
    result = CliRunner().invoke(data.app, ["dedup", "d.jsonl", "-o", "out.jsonl", *args])
    return result, " ".join(strip_ansi(result.output).replace("│", " ").split())


def _no_embedding(monkeypatch):
    def fail(*_args, **_kwargs):
        raise AssertionError("rows were embedded")

    monkeypatch.setattr(data, "embed_texts", fail)


def _highest_banded_threshold(lsh_class, num_perm=128):
    """Probe the installed datasketch directly, independent of the command."""
    for hundredths in range(100, -1, -1):
        try:
            lsh_class(threshold=hundredths / 100, num_perm=num_perm)
        except ValueError:
            continue
        return hundredths / 100
    pytest.fail("no threshold builds a MinHashLSH")


# --- out of range or NaN: a usage error before the file is read ---------------


@pytest.mark.parametrize("backend", [[], ["--semantic"]], ids=["minhash", "semantic"])
@pytest.mark.parametrize("value", ["nan", "inf", "-0.5", "1.5"])
def test_out_of_range_or_nan_threshold_is_a_usage_error(tmp_path, monkeypatch, backend, value):
    _no_embedding(monkeypatch)

    def no_read(*_args, **_kwargs):
        raise AssertionError("the dataset was read")

    monkeypatch.setattr(data, "load_raw_data", no_read)

    result, output = _run(tmp_path, monkeypatch, *backend, "--threshold", value)

    assert result.exit_code == 2, output
    shown = "nan" if value == "nan" else str(float(value))
    assert f"Invalid value for '--threshold': {shown} is not in the range 0.0<=x<=1.0." in output
    assert "Traceback" not in output
    assert not (tmp_path / "out.jsonl").exists()


# --- MinHash above what it can band: refused with the highest usable value ----


@pytest.mark.parametrize("value", ["0.99", "1.0"])
def test_minhash_threshold_it_cannot_band_is_refused(tmp_path, monkeypatch, value):
    datasketch = pytest.importorskip("datasketch")
    highest = _highest_banded_threshold(datasketch.MinHashLSH)
    assert highest < float(value)

    result, output = _run(tmp_path, monkeypatch, "--threshold", value)

    assert result.exit_code == 1, output
    assert (
        f"--threshold {float(value)} is too high for MinHash with 128 permutations; "
        f"the highest it accepts (in steps of 0.01) is {highest:.2f}. "
        f"Use {highest:.2f} or lower, or --semantic --threshold 1.0 to remove "
        "exact duplicates only."
    ) in output
    assert "Traceback" not in output
    assert "Deduplicating" not in output
    assert not (tmp_path / "out.jsonl").exists()


def test_the_named_value_is_the_installed_limit(tmp_path, monkeypatch):
    """The value the refusal names builds, and the next step up does not."""
    datasketch = pytest.importorskip("datasketch")
    highest = data._minhash_highest_threshold(datasketch.MinHashLSH, 128)

    assert highest == _highest_banded_threshold(datasketch.MinHashLSH)
    datasketch.MinHashLSH(threshold=highest, num_perm=128)
    with pytest.raises(ValueError):
        datasketch.MinHashLSH(threshold=round(highest + 0.01, 2), num_perm=128)

    result, output = _run(tmp_path, monkeypatch, "--threshold", f"{highest:.2f}")
    assert result.exit_code == 0, output
    assert "3 -> 2 rows" in output


def test_a_minhash_error_that_is_not_a_value_error_is_not_caught(tmp_path, monkeypatch):
    """Only the band ValueError becomes the refusal; nothing else is swallowed."""
    datasketch = pytest.importorskip("datasketch")

    def broken(*_args, **_kwargs):
        raise RuntimeError("unrelated failure")

    monkeypatch.setattr(datasketch, "MinHashLSH", broken)

    result, _output = _run(tmp_path, monkeypatch, "--threshold", "0.8")

    assert isinstance(result.exception, RuntimeError)
    assert not (tmp_path / "out.jsonl").exists()


# --- controls ----------------------------------------------------------------


@pytest.mark.parametrize("value", [None, "0.8"], ids=["default", "0.8"])
def test_minhash_threshold_in_its_range_is_unchanged(tmp_path, monkeypatch, value):
    pytest.importorskip("datasketch")
    args = [] if value is None else ["--threshold", value]

    result, output = _run(tmp_path, monkeypatch, *args)

    assert result.exit_code == 0, output
    assert "3 -> 2 rows" in output
    kept = [
        json.loads(line)
        for line in (tmp_path / "out.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert kept == [ROWS[0], ROWS[2]]


def test_minhash_lower_bound_is_accepted(tmp_path, monkeypatch):
    """0.0 is inside the range: it runs and writes, as before."""
    pytest.importorskip("datasketch")

    result, output = _run(tmp_path, monkeypatch, "--threshold", "0.0")

    assert result.exit_code == 0, output
    assert "Dedup complete" in output
    assert (tmp_path / "out.jsonl").exists()


def test_semantic_threshold_one_still_removes_identical_rows(tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")

    def embed(texts, **_kwargs):
        return np.array(
            [[1.0, 0.0] if "plus sign" in text else [0.0, 1.0] for text in texts],
            dtype=np.float32,
        )

    monkeypatch.setattr(data, "embed_texts", embed)

    result, output = _run(tmp_path, monkeypatch, "--semantic", "--threshold", "1.0")

    assert result.exit_code == 0, output
    assert "3 -> 2 rows" in output
