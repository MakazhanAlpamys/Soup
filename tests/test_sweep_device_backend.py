"""`soup sweep` probes hardware per arm with the arm's backend, as `soup train` does.

In a mixed MLX + PyTorch environment, the bare `detect_device()` / `get_gpu_info()`
probes import PyTorch first and record `mps` for a native MLX arm (#3749). Passing
the arm's backend, like `soup train` already does (#423), keeps each arm's record
honest.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from soup_cli.cli import app

_CONFIG = """\
base: hf/model
task: sft
backend: mlx
data:
  train: ./t.jsonl
  format: auto
output: ./o
"""


@pytest.fixture
def probe_calls(monkeypatch: pytest.MonkeyPatch) -> dict[str, list]:
    """Run real `_run_single` arms against a stub trainer; record each probe's backend."""
    calls: dict[str, list] = {"detect_device": [], "get_gpu_info": []}

    def build_trainer(cfg, device=None):
        trainer = Mock()
        trainer.train.return_value = {
            "initial_loss": 2.0,
            "final_loss": 1.0,
            "total_steps": 1,
            "duration_secs": 0.1,
            "output_dir": "o",
        }
        return trainer

    def detect_device(backend=None):
        calls["detect_device"].append(backend)
        # A backend-aware probe reports the MLX runtime, not PyTorch MPS.
        if backend == "mlx":
            return "mlx", "Apple Silicon (Mocked M4)"
        return "cpu", "CPU"

    def get_gpu_info(backend=None):
        calls["get_gpu_info"].append(backend)
        return {}

    monkeypatch.setenv("COLUMNS", "500")
    monkeypatch.setattr("soup_cli.trainer.dispatch.build_trainer", build_trainer)
    monkeypatch.setattr("soup_cli.data.loader.load_dataset", lambda *a, **kw: {"train": [{}]})
    monkeypatch.setattr("soup_cli.utils.gpu.detect_device", detect_device)
    monkeypatch.setattr("soup_cli.utils.gpu.get_gpu_info", get_gpu_info)
    return calls


def _sweep(tmp_path: Path, *params: str):
    config = tmp_path / "soup.yaml"
    config.write_text(_CONFIG, encoding="utf-8")
    args = ["sweep", "--config", str(config), "--yes"]
    for param in params:
        args += ["--param", param]
    return CliRunner().invoke(app, args)


def test_each_arm_probes_hardware_with_its_own_backend(tmp_path, monkeypatch, probe_calls):
    result = _sweep(tmp_path, "lr=1e-5,2e-5")

    assert result.exit_code == 0, (result.output, repr(result.exception))
    assert probe_calls["detect_device"] == ["mlx", "mlx"], probe_calls
    assert probe_calls["get_gpu_info"] == ["mlx", "mlx"], probe_calls


def test_backend_aware_probe_result_is_what_the_run_records(tmp_path, monkeypatch, probe_calls):
    """The tracker stores the device the backend-aware probe returned, not a bare MPS one."""
    from soup_cli.experiment.tracker import ExperimentTracker

    result = _sweep(tmp_path, "lr=1e-5")

    assert result.exit_code == 0, (result.output, repr(result.exception))
    runs = ExperimentTracker().list_runs()
    assert len(runs) == 1, runs
    assert runs[0]["device"] == "mlx", runs[0]
    assert runs[0]["device_name"] == "Apple Silicon (Mocked M4)", runs[0]
