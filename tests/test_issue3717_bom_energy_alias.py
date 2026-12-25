"""#3717: soup bom emit must not write the BOM over its own --energy input."""

from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from soup_cli.cli import app

MEASUREMENT = {
    "energy_kwh": 0.125,
    "co2_kg": 0.05,
    "pue": 1.0,
    "grid_intensity_g_per_kwh": 400.0,
    "source": "meter",
}


def _emit(*extra: str):
    return CliRunner().invoke(
        app,
        [
            "bom", "emit",
            "--name", "sample",
            "--base-model", "org/model",
            "--base-sha", "0" * 64,
            "--config-sha", "1" * 64,
            *extra,
        ],
    )


@pytest.mark.parametrize("fmt", ["cyclonedx", "spdx"])
@pytest.mark.parametrize("spelling", ["energy.json", "./energy.json", "sub/../energy.json"])
def test_single_format_output_over_energy_is_refused(tmp_path, monkeypatch, fmt, spelling):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "sub").mkdir()
    energy = tmp_path / "energy.json"
    original = json.dumps(MEASUREMENT)
    energy.write_text(original, encoding="utf-8")

    result = _emit("--format", fmt, "--energy", "energy.json", "--output", spelling)

    assert result.exit_code == 2, result.output
    assert "--energy" in result.output
    assert energy.read_text(encoding="utf-8") == original


@pytest.mark.parametrize("energy_name", ["report.cdx.json", "report.spdx.json"])
def test_both_format_derived_output_over_energy_is_refused(tmp_path, monkeypatch, energy_name):
    monkeypatch.chdir(tmp_path)
    energy = tmp_path / energy_name
    original = json.dumps(MEASUREMENT)
    energy.write_text(original, encoding="utf-8")

    result = _emit("--format", "both", "--energy", energy_name, "--output", "report")

    assert result.exit_code == 2, result.output
    assert energy.read_text(encoding="utf-8") == original
    # Nothing is half-written: the sibling file must not appear either.
    assert sorted(p.name for p in tmp_path.iterdir()) == [energy_name]


def test_distinct_output_still_writes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    energy = tmp_path / "energy.json"
    original = json.dumps(MEASUREMENT)
    energy.write_text(original, encoding="utf-8")

    result = _emit("--energy", "energy.json", "--output", "out.cdx.json")

    assert result.exit_code == 0, result.output
    assert energy.read_text(encoding="utf-8") == original
    assert "soup:energy_kwh" in (tmp_path / "out.cdx.json").read_text(encoding="utf-8")
