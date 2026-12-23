"""`soup data mix` rounds probabilities into values the loader rejects (issue #3753).

`render_mix_recipe_yaml` formatted every `data.interleave.probs` entry with
`:.6f`. Six equal weights each became `0.166667` and summed to 1.000002, which
`load_config_from_string` rejects (`interleave.probs must sum to 1.0 (±1e-6)`),
so the recipe `--optimize` writes could not be spliced into `soup.yaml`.
`--apply` repeated the same rounding on an already-accurate recipe, printing
valid weights of 0.0000001 and 0.9999999 as `0.000000` and `1.000000`.

#3753's fix keeps six decimals when they are exact and otherwise emits the
shortest round-tripping float literal (with a `.0` mantissa for exponent
notation so YAML 1.1 still parses it as a float).
"""

from __future__ import annotations

import math

import yaml

from soup_cli.config.loader import load_config_from_string
from soup_cli.utils.data_mix import (
    MixOptimizationReport,
    format_probability,
    render_mix_recipe_yaml,
)

from .conftest import strip_ansi


def _make_files(tmp_path, names):
    for n in names:
        (tmp_path / n).write_text("{}\n")


def _report(datasets, weights, tmp_path) -> MixOptimizationReport:
    return MixOptimizationReport(
        datasets=tuple(str(tmp_path / d) for d in datasets),
        candidates=(),
        best_weights=tuple(weights),
        best_eval_loss=0.123,
        partial=False,
        elapsed_seconds=10.0,
    )


def _splice_into_config(data_block_text: str) -> str:
    return "base: test-base\ntask: sft\n" + data_block_text


def test_format_probability_round_trips_exactly():
    # Six fixed decimals stay when exact, for readability...
    assert format_probability(0.2) == "0.200000"
    # ...and every other value survives a float() round trip unchanged.
    for value in (
        1.0 / 6.0,
        0.0000001,
        0.9999999,
        1e-300,
        0.123456789012345,
    ):
        assert float(format_probability(value)) == value, value
    # Exponent notation must carry a "." mantissa or YAML 1.1 loads it
    # as a string ("1e-07"), not a float.
    assert (
        "e" not in format_probability(0.0000001)
        or "." in (format_probability(0.0000001).split("e")[0])
    )


def test_six_equal_weights_recipe_loads_through_config_schema(tmp_path):
    # The #3753 reproducer: six 1/6 weights previously rendered as
    # 0.166667 six times, summing to 1.000002 — over the loader tolerance.
    weights = [1.0 / 6.0] * 6
    report = _report([f"d{i}.jsonl" for i in range(6)], weights, tmp_path)
    text = render_mix_recipe_yaml(report)
    data_block = text[text.index("data:") :]
    cfg = load_config_from_string(_splice_into_config(data_block))
    assert cfg.data.interleave == {
        "strategy": "probs",
        "probs": weights,
    }


def test_optimizer_weights_survive_the_recipe_round_trip(tmp_path):
    # Ten unequal optimizer weights that already pass validation must come
    # back from the rendered YAML bit-for-bit identical.
    raw = [
        0.10133214,
        0.03949259,
        0.15807396,
        0.26142750,
        0.06767281,
        0.00466507,
        0.12859457,
        0.07255290,
        0.11031794,
        0.05587052,
    ]
    weights = [w / sum(raw) for w in raw]
    assert math.isclose(sum(weights), 1.0, abs_tol=1e-6)
    report = _report([f"d{i}.jsonl" for i in range(10)], weights, tmp_path)
    text = render_mix_recipe_yaml(report)
    data_block = text[text.index("data:") :]
    loaded = yaml.safe_load(data_block)
    assert loaded["data"]["interleave"]["probs"] == weights


def test_apply_prints_sub_six_decimal_weights_unchanged(tmp_path, monkeypatch):
    # --apply must not re-round an accurate recipe: 0.0000001 and 0.9999999
    # previously printed as 0.000000 and 1.000000.
    _make_files(tmp_path, ["a.jsonl", "b.jsonl"])
    monkeypatch.chdir(tmp_path)
    (tmp_path / "rec.yaml").write_text(
        "data:\n"
        "  interleave:\n"
        "    strategy: probs\n"
        "    probs:\n"
        "      - 0.0000001\n"
        "      - 0.9999999\n"
        "  train:\n"
        "    - a.jsonl\n"
        "    - b.jsonl\n"
    )
    from typer.testing import CliRunner

    from soup_cli.cli import app

    runner = CliRunner()
    result = runner.invoke(app, ["data", "mix", "--apply", "rec.yaml"])
    assert result.exit_code == 0, (result.output, repr(result.exception))
    plain = strip_ansi(result.output)
    data_block = plain[plain.index("data:") :]
    loaded = yaml.safe_load(data_block)
    assert loaded["data"]["interleave"]["probs"] == [0.0000001, 0.9999999]
