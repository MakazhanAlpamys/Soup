"""`soup sweep` probes hardware for the arm's backend, as `soup train` does.

On Apple Silicon with both the MLX and PyTorch stacks installed, a sweep arm
with ``backend: mlx`` ran the MLX trainer but recorded ``mps``, because the
arm called ``detect_device()`` / ``get_gpu_info()`` without its backend and
the backend-blind probe found PyTorch's MPS device first.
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


def test_mlx_sweep_arms_probe_and_record_the_mlx_device(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    probed: dict[str, list[str | None]] = {"detect_device": [], "get_gpu_info": []}

    def detect_device(backend: str | None = None) -> tuple[str, str]:
        probed["detect_device"].append(backend)
        if backend == "mlx":
            return "mlx", "Apple Silicon (Apple M4)"
        return "mps", "Apple Silicon (MPS)"

    def get_gpu_info(backend: str | None = None) -> dict:
        probed["get_gpu_info"].append(backend)
        if backend == "mlx":
            return {"memory_total": "16.0 GB (unified)"}
        return {"memory_total": "shared (Apple Silicon)"}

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

    monkeypatch.setenv("COLUMNS", "500")
    monkeypatch.setattr("soup_cli.trainer.dispatch.build_trainer", build_trainer)
    monkeypatch.setattr("soup_cli.data.loader.load_dataset", lambda *a, **kw: {"train": [{}]})
    monkeypatch.setattr("soup_cli.utils.gpu.detect_device", detect_device)
    monkeypatch.setattr("soup_cli.utils.gpu.get_gpu_info", get_gpu_info)

    config = tmp_path / "soup.yaml"
    config.write_text(_CONFIG, encoding="utf-8")
    result = CliRunner().invoke(
        app, ["sweep", "--config", str(config), "--yes", "--param", "lr=1e-5,2e-5"]
    )

    assert result.exit_code == 0, (result.output, repr(result.exception))
    assert probed == {"detect_device": ["mlx", "mlx"], "get_gpu_info": ["mlx", "mlx"]}, probed

    from soup_cli.experiment.tracker import ExperimentTracker

    runs = ExperimentTracker().list_runs()
    assert len(runs) == 2, runs
    assert [run["device"] for run in runs] == ["mlx", "mlx"], runs
    assert [run["gpu_memory"] for run in runs] == ["16.0 GB (unified)"] * 2, runs
