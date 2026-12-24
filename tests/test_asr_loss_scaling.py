"""asr: gradient accumulation must not scale the loss.

The wrapper trains Whisper with a stock ``Seq2SeqTrainer``. Whisper's ``forward``
takes ``**kwargs``, so Trainer sets ``model_accepts_loss_kwargs`` and skips its
``1 / gradient_accumulation_steps`` division, but the model's loss is a plain
``CrossEntropyLoss`` mean that never reads ``num_items_in_batch``. Left that way,
the logged loss and the gradient came out G times too large (same class as #1444).
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("accelerate")
for _mod in ("peft", "datasets"):
    pytest.importorskip(_mod, reason=f"{_mod} is only in the [train] extra")

_GA = 4


def _run(tmp_path, monkeypatch, ga, asr_lora):
    import numpy as np

    import soup_cli.utils.tts_codec as tts_codec
    from soup_cli.trainer.asr import AsrTrainerWrapper
    from tests.test_distill_classifier_asr_unlearn_checkpointing import (
        _config,
        _tiny_whisper_dir,
    )
    from tests.test_issue1444_prm_raft_loss_scaling import _hide_mps

    def sine(path, *, target_sr):
        seconds = np.arange(target_sr // 2, dtype=np.float32) / target_sr
        return (0.1 * np.sin(2 * np.pi * 220.0 * seconds)).astype(np.float32)

    tmp_path.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(tmp_path)
    base = _tiny_whisper_dir(tmp_path)
    _hide_mps(monkeypatch)
    monkeypatch.setattr(tts_codec, "load_audio_mono", sine)
    cfg = _config(
        "asr",
        base,
        tmp_path / "out",
        False,
        batch_size=1,
        gradient_accumulation_steps=ga,
        logging_steps=1,
        asr_lora=asr_lora,
        lora={"r": 4, "alpha": 8, "dropout": 0.0, "target_modules": ["q_proj", "v_proj"]},
    )
    wrapper = AsrTrainerWrapper(cfg, device="cpu")
    # _GA identical rows at batch_size 1: one optimizer step at G=_GA, whose
    # micro-batch losses all equal the G=1 run's first logged loss.
    rows = [{"audio": f"clip{index}.wav", "text": "hello world"} for index in range(_GA)]
    wrapper.setup({"train": rows})
    wrapper.train()
    entry = next(e for e in wrapper.trainer.state.log_history if "loss" in e)
    return entry["loss"], entry["grad_norm"]


@pytest.mark.parametrize("asr_lora", [False, True], ids=["full", "lora"])
def test_asr_loss_and_grad_norm_match_a_g1_run(tmp_path, monkeypatch, asr_lora):
    g1_loss, g1_norm = _run(tmp_path / "a", monkeypatch, 1, asr_lora)
    g4_loss, g4_norm = _run(tmp_path / "b", monkeypatch, _GA, asr_lora)
    assert g4_loss == pytest.approx(g1_loss, rel=1e-3)
    assert g4_norm == pytest.approx(g1_norm, rel=1e-3)
