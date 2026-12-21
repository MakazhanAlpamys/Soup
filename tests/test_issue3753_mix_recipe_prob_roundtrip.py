"""`soup data mix` writes probabilities its own config loader rejects (#3753).

`render_mix_recipe_yaml` emitted every `data.interleave.probs` entry as
`f"{w:.6f}"`. `data_pipeline` validates that block with
`abs(sum(probs) - 1.0) > 1e-6` and `probs[i] in (0.0, 1.0]`, so the rounding
is only safe while it is lossless — which it is not:

* each weight can move by up to 5e-7, so N weights drift the sum by up to
  N * 5e-7; at ten datasets that is 5e-6, five times the tolerance, and
  `soup data mix --optimize` writes a recipe `soup train` cannot load;
* a weight below 5e-7 rounds away to `0.000000`, which the per-entry
  `(0.0, 1.0]` check rejects outright.

`--apply` re-rounded on the way out too, so an accurate recipe on disk was
degraded again when it was printed for splicing.

The fix keeps six decimals wherever that is exact and otherwise defers to
PyYAML's own float representation. The last test below pins why `repr` is
not an adequate fallback: `repr(1e-07)` is `'1e-07'`, which YAML 1.1
resolves to a *string*, not a float.
"""

from __future__ import annotations

import yaml

from soup_cli.config.loader import load_config_from_string
from soup_cli.utils.data_mix import (
    MixOptimizationReport,
    format_mix_probability,
    render_mix_recipe_yaml,
)

from .conftest import strip_ansi


def _report(datasets, weights, tmp_path) -> MixOptimizationReport:
    return MixOptimizationReport(
        datasets=tuple(str(tmp_path / d) for d in datasets),
        candidates=(),
        best_weights=tuple(weights),
        best_eval_loss=0.123,
        partial=False,
        elapsed_seconds=10.0,
    )


def _probs_of(text: str) -> list:
    data_block = text[text.index("data:"):]
    return yaml.safe_load(data_block)["data"]["interleave"]["probs"]


def _load(text: str):
    data_block = text[text.index("data:"):]
    return load_config_from_string("base: test-base\ntask: sft\n" + data_block)


def test_six_equal_weights_still_sum_to_one(tmp_path):
    # Deterministic minimum case, independent of the optimizer or its seed:
    # 1/6 renders as 0.166667, and six of those sum to 1.000002 — 2e-6 out,
    # so the loader rejected the recipe the writer had just produced.
    names = [f"d{i}.jsonl" for i in range(6)]
    report = _report(names, [1 / 6] * 6, tmp_path)
    probs = _probs_of(render_mix_recipe_yaml(report))
    assert len(probs) == 6
    assert abs(sum(probs) - 1.0) <= 1e-6, probs
    _load(render_mix_recipe_yaml(report))


def test_ten_weight_mixture_round_trips_through_the_loader(tmp_path):
    # The shape #3753 reported: ten optimizer weights, each rounded by up to
    # 5e-7, drifting the stored sum past the ±1e-6 tolerance.
    weights = [
        0.1159852729774568,
        0.09220724393431955,
        0.0541514882623851,
        0.25485816075574114,
        0.03352388300029513,
        0.05659634042642881,
        0.12463492650638479,
        0.06791792793134105,
        0.13942927776889913,
        0.060695478436748516,
    ]
    assert abs(sum(weights) - 1.0) <= 1e-6, "fixture must be a valid mixture"
    names = [f"d{i}.jsonl" for i in range(len(weights))]
    text = render_mix_recipe_yaml(_report(names, weights, tmp_path))
    probs = _probs_of(text)
    assert abs(sum(probs) - 1.0) <= 1e-6, probs
    cfg = _load(text)
    assert len(cfg.data.interleave["probs"]) == 10


def test_weight_smaller_than_half_a_microunit_is_not_rounded_away(tmp_path):
    # 0.0000001 used to print as 0.000000, which `probs[i] in (0.0, 1.0]`
    # rejects — the dataset silently lost all of its share.
    report = _report(["a.jsonl", "b.jsonl"], [0.0000001, 0.9999999], tmp_path)
    text = render_mix_recipe_yaml(report)
    probs = _probs_of(text)
    assert all(isinstance(p, float) for p in probs), probs
    assert probs[0] > 0.0, probs
    assert probs == [0.0000001, 0.9999999], probs
    _load(text)


def test_exactly_representable_weights_keep_the_readable_short_form(tmp_path):
    # The six-decimal form is what makes a recipe reviewable by eye; it is
    # only replaced where it would lose information.
    report = _report(["a.jsonl", "b.jsonl"], [0.7, 0.3], tmp_path)
    text = render_mix_recipe_yaml(report)
    assert "      - 0.700000" in text, text
    assert "      - 0.300000" in text, text


def test_format_mix_probability_emits_yaml_floats_not_strings():
    # `repr(1e-07)` is '1e-07'; YAML 1.1 wants a decimal point and a signed
    # exponent, so that resolves to a str and the recipe fails to load for a
    # second reason. Every rendering must parse back as the same float.
    for value in (1e-07, 5e-08, 1 / 3, 0.9999999, 0.25, 1.0):
        rendered = format_mix_probability(value)
        parsed = yaml.safe_load(rendered)
        assert isinstance(parsed, float), (value, rendered, type(parsed))
        assert parsed == value, (value, rendered, parsed)


def test_apply_does_not_re_round_an_accurate_recipe(tmp_path, monkeypatch):
    # `--apply` reformatted the weights it had just read, so splicing the
    # printed block into soup.yaml reintroduced the drift even when the
    # recipe on disk was fine.
    (tmp_path / "a.jsonl").write_text("{}\n")
    (tmp_path / "b.jsonl").write_text("{}\n")
    recipe = (
        "data:\n"
        "  interleave:\n"
        "    strategy: probs\n"
        "    probs:\n"
        "      - 0.1234567891\n"
        "      - 0.8765432109\n"
        "  train:\n"
        '    - "a.jsonl"\n'
        '    - "b.jsonl"\n'
    )
    (tmp_path / "rec.yaml").write_text(recipe)
    monkeypatch.chdir(tmp_path)
    from typer.testing import CliRunner

    from soup_cli.cli import app

    runner = CliRunner(env={"COLUMNS": "300"})
    result = runner.invoke(app, ["data", "mix", "--apply", "rec.yaml"])
    assert result.exit_code == 0, (result.output, repr(result.exception))
    compact = "".join(strip_ansi(result.output).split())
    assert "0.1234567891" in compact, result.output
    assert "0.8765432109" in compact, result.output
