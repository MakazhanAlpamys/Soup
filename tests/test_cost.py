"""Tests for soup cost command."""

import json
import sys
from types import ModuleType, SimpleNamespace

import pytest

from soup_cli.cli import app
from tests.conftest import make_cli_runner, strip_ansi

runner = make_cli_runner()


def test_cost_with_config_file(tmp_path):
    """Test basic cost table output."""
    config_file = tmp_path / "soup.yaml"
    config_file.write_text(
        "base: meta-llama/Llama-3.1-8B-Instruct\n"
        "task: sft\n"
        "data:\n"
        "  train: ./data/train.jsonl\n"
        "  max_length: 2048\n"
        "training:\n"
        "  epochs: 3\n"
        "  batch_size: 4\n"
        "  quantization: 4bit\n"
        "  lora:\n"
        "    r: 64\n"
        "output: ./output\n"
    )
    result = runner.invoke(app, ["cost", "--config", str(config_file)])
    assert result.exit_code == 0
    assert "Training Cost Estimate" in result.output
    assert "Provider" in result.output
    assert "RunPod" in result.output


def test_cost_json_output(tmp_path):
    """Test JSON output for automation."""
    config_file = tmp_path / "soup.yaml"
    config_file.write_text(
        "base: meta-llama/Llama-3.1-8B-Instruct\n"
        "task: sft\n"
        "data:\n"
        "  train: ./data/train.jsonl\n"
        "  max_length: 2048\n"
        "training:\n"
        "  batch_size: 4\n"
        "output: ./output\n"
    )
    result = runner.invoke(app, ["cost", "--config", str(config_file), "--json"])
    assert result.exit_code == 0
    data = json.loads(result.stdout)
    assert isinstance(data, list)
    assert len(data) > 0
    assert "total_cost" in data[0]
    assert "provider" in data[0]


def test_cost_with_gpu_filter(tmp_path):
    """Test filtering by specific GPU."""
    config_file = tmp_path / "soup.yaml"
    config_file.write_text(
        "base: meta-llama/Llama-3.1-8B-Instruct\n"
        "task: sft\n"
        "data:\n"
        "  train: ./data/train.jsonl\n"
        "  max_length: 2048\n"
        "training:\n"
        "  batch_size: 4\n"
        "output: ./output\n"
    )
    result = runner.invoke(app, ["cost", "--config", str(config_file), "--gpu", "H100"])
    assert result.exit_code == 0
    assert "H100" in result.output
    # Filtering to H100 must exclude other GPUs from the pricing table
    assert "RTX 4090" not in result.output


def test_cost_with_unknown_gpu(tmp_path):
    """Test filtering by unknown GPU."""
    config_file = tmp_path / "soup.yaml"
    config_file.write_text(
        "base: meta-llama/Llama-3.1-8B-Instruct\n"
        "task: sft\n"
        "data:\n"
        "  train: ./data/train.jsonl\n"
        "  max_length: 2048\n"
        "training:\n"
        "  batch_size: 4\n"
        "output: ./output\n"
    )
    result = runner.invoke(app, ["cost", "--config", str(config_file), "--gpu", "nonexistent"])
    assert result.exit_code == 1
    assert "No matching GPUs found" in result.output


def test_cost_missing_config():
    """Test cost fails gracefully when config doesn't exist."""
    result = runner.invoke(app, ["cost", "--config", "nonexistent.yaml"])
    assert result.exit_code != 0


def test_cost_applies_validation_split_to_estimated_row_count(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config_file = tmp_path / "soup.yaml"

    estimates = []
    for val_split in (0, 0.25):
        config_file.write_text(
            "base: tiny\ntask: sft\ndata:\n"
            "  train: ./missing.jsonl\n"
            f"  val_split: {val_split}\n",
            encoding="utf-8",
        )
        result = runner.invoke(app, ["cost", "--config", "soup.yaml", "--gpu", "H100", "--json"])
        assert result.exit_code == 0, repr(result.exception)
        [estimate] = json.loads(result.stdout)
        estimates.append(estimate)

    whole, split = estimates
    assert whole["duration_hrs"] > 0
    assert split["duration_hrs"] == pytest.approx(whole["duration_hrs"] * 0.75)
    assert split["total_cost"] == pytest.approx(whole["total_cost"] * 0.75)


def test_cost_warns_when_dataset_unreadable(tmp_path):
    """When dataset cannot be read, user should see a fallback warning."""
    config_file = tmp_path / "soup.yaml"
    # train path points nowhere, so the loader cannot read it
    config_file.write_text(
        "base: meta-llama/Llama-3.1-8B-Instruct\n"
        "task: sft\n"
        "data:\n"
        "  train: ./data/missing_train.jsonl\n"
        "  max_length: 2048\n"
        "training:\n"
        "  batch_size: 4\n"
        "output: ./output\n"
    )
    result = runner.invoke(app, ["cost", "--config", str(config_file)])
    assert result.exit_code == 0
    assert "Could not read training dataset" in result.output


@pytest.mark.parametrize("num_examples", [None, 100], ids=["missing-splits", "known-split"])
@pytest.mark.parametrize("dataset_id", ["example/training-data", "teknium/OpenHermes-2.5"])
def test_cost_with_hub_split_metadata(tmp_path, monkeypatch, num_examples, dataset_id):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("COLUMNS", "100")
    config_file = tmp_path / "soup.yaml"
    config_file.write_text(f"base: tiny\ndata:\n  train: {dataset_id}\n", encoding="utf-8")
    splits = None if num_examples is None else {"train": SimpleNamespace(num_examples=num_examples)}

    requested = []

    def load_dataset_builder(path):
        requested.append(path)
        return SimpleNamespace(info=SimpleNamespace(splits=splits))

    datasets = ModuleType("datasets")
    datasets.load_dataset_builder = load_dataset_builder
    monkeypatch.setitem(sys.modules, "datasets", datasets)

    result = runner.invoke(app, ["cost", "--config", str(config_file), "--gpu", "H100"])

    assert result.exit_code == 0, result.exception
    assert requested == [dataset_id]
    text = " ".join(strip_ansi(result.stdout).split())
    assert "Training Cost Estimate" in text
    assert ("using default of 10,000 examples" in text) == (num_examples is None)


@pytest.mark.parametrize(
    "path, exists",
    [("missing.CSV", False), ("present.tsv", True), ("s3://bucket/dataset", False)],
)
def test_cost_does_not_query_hub_for_non_hub_inputs(tmp_path, monkeypatch, path, exists):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("COLUMNS", "100")
    if exists:
        (tmp_path / path).write_text("text\texample\n", encoding="utf-8")
    config_file = tmp_path / "soup.yaml"
    config_file.write_text(f"base: tiny\ndata:\n  train: {path}\n", encoding="utf-8")

    def unexpected_hub_lookup(path):
        pytest.fail(f"non-Hub input reached the Hub loader: {path}")

    datasets = ModuleType("datasets")
    datasets.load_dataset_builder = unexpected_hub_lookup
    monkeypatch.setitem(sys.modules, "datasets", datasets)

    result = runner.invoke(app, ["cost", "--config", str(config_file)])

    assert result.exit_code == 0, result.exception
    text = " ".join(strip_ansi(result.stdout).split())
    assert "using default of 10,000 examples" in text


def test_cost_shows_variance_disclaimer(tmp_path):
    """Table output must include a variance disclaimer for table consumers."""
    config_file = tmp_path / "soup.yaml"
    config_file.write_text(
        "base: meta-llama/Llama-3.1-8B-Instruct\n"
        "task: sft\n"
        "data:\n"
        "  train: ./data/train.jsonl\n"
        "  max_length: 2048\n"
        "training:\n"
        "  batch_size: 4\n"
        "output: ./output\n"
    )
    result = runner.invoke(app, ["cost", "--config", str(config_file)])
    assert result.exit_code == 0
    assert "estimates are approximate" in result.output
