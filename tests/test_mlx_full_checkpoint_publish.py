"""Check dense MLX checkpoint publication without loading or training a model."""

import sys
from types import ModuleType

import pytest

from soup_cli.trainer.mlx_full import save_full_model


@pytest.fixture
def stub_model_writer(monkeypatch):
    mlx_lm = ModuleType("mlx_lm")
    utils = ModuleType("mlx_lm.utils")

    def save_model(path, _model):
        path.mkdir(parents=True, exist_ok=True)
        (path / "model.safetensors").write_bytes(b"synthetic weights")

    def save_config(_config, path):
        path.write_text("{}", encoding="utf-8")

    utils.save_model = save_model
    utils.save_config = save_config
    monkeypatch.setitem(sys.modules, "mlx_lm", mlx_lm)
    monkeypatch.setitem(sys.modules, "mlx_lm.utils", utils)


class StubTokenizer:
    def save_pretrained(self, path):
        (path / "tokenizer.json").write_text("{}", encoding="utf-8")


def test_failed_periodic_checkpoint_leaves_no_published_directory(tmp_path, stub_model_writer):
    checkpoint = tmp_path / "checkpoint-0000002"

    class InterruptedTokenizer:
        def save_pretrained(self, path):
            assert (path / "model.safetensors").is_file()
            raise OSError("simulated disk failure")

    with pytest.raises(OSError, match="simulated disk failure"):
        save_full_model(checkpoint, None, InterruptedTokenizer(), {}, {})

    assert list(tmp_path.iterdir()) == []
    save_full_model(checkpoint, None, StubTokenizer(), {}, {})
    assert {path.name for path in checkpoint.iterdir()} == {
        "model.safetensors", "config.json", "tokenizer.json", "training_config.json",
    }
    assert list(tmp_path.iterdir()) == [checkpoint]


def test_complete_checkpoint_is_visible_only_after_writes_finish(tmp_path, stub_model_writer):
    checkpoint = tmp_path / "run" / "checkpoint-0000002"

    class ObservedTokenizer(StubTokenizer):
        def save_pretrained(self, path):
            assert not checkpoint.exists()
            super().save_pretrained(path)

    save_full_model(checkpoint, None, ObservedTokenizer(), {}, {"completed_updates": 2})
    assert (checkpoint / "training_config.json").is_file()
    assert list(checkpoint.parent.iterdir()) == [checkpoint]


def test_finalize_existing_run_keeps_its_periodic_checkpoint(tmp_path, stub_model_writer):
    checkpoint = tmp_path / "checkpoint-0000002"
    checkpoint.mkdir()
    marker = checkpoint / "model.safetensors"
    marker.write_bytes(b"previous checkpoint")

    save_full_model(tmp_path, None, StubTokenizer(), {}, {})

    assert marker.read_bytes() == b"previous checkpoint"
    assert (tmp_path / "model.safetensors").read_bytes() == b"synthetic weights"


def test_final_tokenizer_write_failure_leaves_existing_run_unchanged(tmp_path, stub_model_writer):
    run = tmp_path / "run"
    checkpoint = run / "checkpoint-0000002"
    checkpoint.mkdir(parents=True)
    (checkpoint / "model.safetensors").write_bytes(b"previous checkpoint")
    (run / "metrics.jsonl").write_text('{"step": 2}\n', encoding="utf-8")
    before = {file.relative_to(run): file.read_bytes() for file in run.rglob("*") if file.is_file()}

    class InterruptedTokenizer(StubTokenizer):
        def save_pretrained(self, path):
            assert (path / "model.safetensors").is_file()
            super().save_pretrained(path)
            raise OSError("simulated disk failure")

    with pytest.raises(OSError, match="simulated disk failure"):
        save_full_model(run, None, InterruptedTokenizer(), {}, {})

    after = {file.relative_to(run): file.read_bytes() for file in run.rglob("*") if file.is_file()}
    assert after == before
    assert list(tmp_path.iterdir()) == [run]
