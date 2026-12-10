"""Training Setup reports config defaults and LoRA scaling (#2777)."""

import json
from pathlib import Path

import pytest
import yaml
from rich.console import Console
from typer.testing import CliRunner

from soup_cli.cli import app
from soup_cli.commands import train
from soup_cli.config.schema import SoupConfig
from tests.conftest import strip_ansi


@pytest.fixture
def run_setup(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(train, "console", Console(width=500, height=40, legacy_windows=False))
    Path("train.jsonl").write_text(
        "".join(json.dumps({"text": f"row {i}", "label": i % 2}) + "\n" for i in range(8)),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        train, "get_gpu_info",
        lambda **kwargs: {"memory_total": "fixture", "gpu_count": 0},
    )

    def run(training, *, device="cuda", task="sft", saved=False):
        monkeypatch.setattr(train, "detect_device", lambda **kwargs: (device, "fixture"))
        config = {
            "base": "fixture/base",
            "task": task,
            "data": {"train": "train.jsonl", "format": "plaintext", "max_length": 64},
            "training": training,
            "output": "./output",
        }
        if saved:
            config = SoupConfig(**config).model_dump(mode="json")

        Path("soup.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
        result = CliRunner().invoke(app, [
            "--no-audit-log", "--no-telemetry", "train", "--config", "soup.yaml",
            "--dry-run", "--yes",
        ])

        assert result.exit_code == 0, (result.output, result.exception)
        lines = [
            " ".join(line.strip("│ ").split())
            for line in strip_ansi(result.output).splitlines()
        ]
        assert "Config valid. Ready to train!" in lines
        assert not Path("output").exists()
        return lines

    return run


@pytest.mark.parametrize(
    ("training", "quant_line", "lora_line"),
    [
        pytest.param(
            {}, "Quant: 4bit (default)",
            "LoRA: r=64 (default), alpha=16 (default), scale=0.25",
            id="omitted",
        ),
        pytest.param(
            {"quantization": "4bit", "lora": {"r": 64, "alpha": 16}},
            "Quant: 4bit", "LoRA: r=64, alpha=16, scale=0.25",
            id="explicit-default-values",
        ),
        pytest.param(
            {"lora": {"r": 16}}, "Quant: 4bit (default)",
            "LoRA: r=16, alpha=16 (default), scale=1",
            id="partly-specified-lora",
        ),
        pytest.param(
            {"quantization": "none", "lora": {"r": 16, "alpha": 8, "use_rslora": True}},
            "Quant: none", "LoRA: r=16, alpha=8, scale=2",
            id="rslora",
        ),
        pytest.param(
            {"quantization": "none", "lora": {"r": 0, "alpha": 16}},
            "Quant: none", "LoRA: r=0, alpha=16",
            id="rank-zero",
        ),
        pytest.param(
            {"load_in_8bit": True}, "Quant: 8bit",
            "LoRA: r=64 (default), alpha=16 (default), scale=0.25",
            id="legacy-8bit",
        ),
    ],
)
def test_training_setup_shows_which_values_are_defaults(run_setup, training, quant_line, lora_line):
    lines = run_setup(training)

    assert quant_line in lines
    assert lora_line in lines


def test_cpu_downgrade_is_not_a_default(run_setup):
    lines = run_setup({}, device="cpu")

    assert "Quant: none" in lines
    assert "LoRA: r=64 (default), alpha=16 (default), scale=0.25" in lines


def test_unquantized_classifier_reports_effective_setting(run_setup):
    lines = run_setup({"num_labels": 2, "classifier_kind": "single_label"}, task="classifier")

    assert "Quant: none" in lines
    assert "Head: num_labels=2, kind=single_label" in lines
    assert not any(line.startswith("LoRA:") for line in lines)


def test_saved_config_reports_written_values(run_setup):
    lines = run_setup({}, saved=True)

    assert "Quant: 4bit" in lines
    assert "LoRA: r=64, alpha=16, scale=0.25" in lines


def test_scale_overflow_does_not_break_dry_run(run_setup):
    alpha = 10**320
    lines = run_setup({"quantization": "none", "lora": {"r": 1, "alpha": alpha}})

    assert f"LoRA: r=1, alpha={alpha}, scale=out of range" in lines
