"""The native loop against the Hugging Face SFT path on a GPU: bf16 autocast and 4-bit QLoRA.

Training parity, then checkpoint and resume: a resumed native run against the
uninterrupted one (exact), and each path resumed from the other's checkpoint.

``CUDA_VISIBLE_DEVICES=0 pytest -m gpu --no-cov tests/test_native_trainer_parity_gpu.py -s``
on a CUDA machine; skipped everywhere else. One card must be visible: with two,
``transformers.Trainer`` wraps the model in ``DataParallel`` and doubles the batch.

The same comparison and the same tolerances as ``test_native_trainer_parity.py``
(which runs it on the CPU in float32), on a seeded tiny Llama of hidden size 64,
the smallest bitsandbytes can quantize. The measured maxima are printed as one
JSON line per case.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
pytest.importorskip("transformers")
pytest.importorskip("trl")

pytestmark = pytest.mark.gpu

_WORDS = (
    "hello", "world", "hi", "yo", "the", "cat", "sat", "on", "mat", "good", "bad", "answer",
    "question", "soup",
)
#: Between the smallest and the largest pre-clip norm of both cases, so some steps clip.
MAX_GRAD_NORM = 0.9
ONE_CARD = (
    "run with CUDA_VISIBLE_DEVICES=0: two visible cards make Trainer use DataParallel "
    "and double the batch"
)


def _rows(n: int = 13) -> list[dict]:
    """Chat rows made of the words the tiny word-level tokenizer knows."""
    rows = []
    for i in range(n):
        user = " ".join(_WORDS[(i + j) % 14] for j in range(1 + i % 3))
        assistant = " ".join(_WORDS[(3 * i + j) % 14] for j in range(1 + (i * 5) % 11))
        rows.append(
            {
                "messages": [
                    {"role": "user", "content": user},
                    {"role": "assistant", "content": assistant},
                ]
            }
        )
    return rows


@pytest.fixture(scope="module")
def base_dir(tmp_path_factory) -> str:
    from tests.test_v07204 import _tiny_llama_dir, _write_tiny_tokenizer

    out = tmp_path_factory.mktemp("native-parity-gpu")
    weights, _, _ = _tiny_llama_dir(out, n_layers=2, tie=False)
    _write_tiny_tokenizer(weights)
    return str(weights)


def _check(base_dir: str, label: str, *, quantized: bool, **overrides) -> None:
    from tests._native_parity import record_reference
    from tests.test_native_trainer_parity import _assert_parity, _assert_trained, _run_native

    rows = _rows()
    kwargs = {"max_grad_norm": MAX_GRAD_NORM, **overrides}
    trace = record_reference(base_model=base_dir, rows=rows, device="cuda", **kwargs)
    hparams = trace.hparams
    assert hparams["device"].startswith("cuda")
    assert hparams["n_gpu"] == 1, ONE_CARD
    assert hparams["bf16"] is True
    assert (hparams["linear_4bit_layers"] > 0) is quantized
    norms = [step.grad_norm for step in trace.steps]
    retune = f"re-tune MAX_GRAD_NORM: norms {norms}, threshold {MAX_GRAD_NORM}"
    assert any(step.clipped for step in trace.steps), retune
    assert not all(step.clipped for step in trace.steps), retune

    run = _run_native(base_dir, rows, device="cuda", amp_dtype=torch.bfloat16, **kwargs)
    _assert_parity(trace, run, label)
    _assert_trained(trace)


def test_bf16_lora_matches_hf(base_dir):
    _check(base_dir, "gpu-bf16-lora", quantized=False)


def test_qlora_4bit_matches_hf(base_dir):
    pytest.importorskip("bitsandbytes")
    _check(
        base_dir, "gpu-qlora-4bit", quantized=True, extra_training={"quantization": "4bit"}
    )


RESUME_STEPS = (4, 6)  # mid-epoch and epoch boundary: 3 updates per epoch


def _check_resume(base_dir: str, tmp_path, label: str, *, quantized: bool, **overrides) -> None:
    """Checkpoint every update on both paths, then resume each from both.

    ``lora_dropout=0.5`` makes the CUDA RNG state part of what a resume must restore.
    With ``quantized`` the adapter is bf16, the dtype PEFT's ``load_adapter`` upcasts
    unless told not to.
    """
    import json
    import os
    from unittest import mock

    from tests._native_parity import record_reference
    from tests.test_native_trainer_checkpoint import _hf_resume, _train
    from tests.test_native_trainer_parity import (
        ADAPTER_ATOL,
        CONSOLE,
        GRAD_NORM_ATOL,
        LOSS_ATOL,
        LR_ATOL,
    )

    rows = _rows()
    config = {"max_grad_norm": MAX_GRAD_NORM, "device": "cuda", "rows": rows, **overrides}
    saving = {**overrides.get("extra_training", {}), "save_strategy": "steps", "save_steps": 1}

    def native(name: str, resume: str | None = None):
        return _train(
            base_dir, str(tmp_path / name), resume=resume, amp_dtype=torch.bfloat16, **config
        )

    def adapter_gap(left, right) -> float:
        return max(float((left[name].float() - right[name].float()).abs().max()) for name in left)

    def step_gaps(hf_steps, records) -> dict[str, float]:
        assert [hf.step for hf in hf_steps] == [record.step for record in records]
        assert [hf.num_items for hf in hf_steps] == [record.divisor for record in records]
        pairs = list(zip(hf_steps, records))
        return {
            "loss": max(abs(hf.loss - record.loss) for hf, record in pairs),
            "grad_norm": max(abs(hf.grad_norm - record.grad_norm) for hf, record in pairs),
            "lr": max(abs(hf.lr - record.learning_rate) for hf, record in pairs),
        }

    def within(gaps: dict[str, float]) -> None:
        CONSOLE.print(json.dumps({"case": label, **gaps}), soft_wrap=True)
        assert gaps["loss"] <= LOSS_ATOL
        assert gaps["grad_norm"] <= GRAD_NORM_ATOL
        assert gaps["lr"] <= LR_ATOL
        assert gaps["adapter"] <= ADAPTER_ATOL

    reference = native("native")
    dtype = torch.bfloat16 if quantized else torch.float32
    assert {tensor.dtype for tensor in reference.final.values()} == {dtype}
    with mock.patch("soup_cli.trainer.save_args.SAVE_TOTAL_LIMIT", None):
        hf = record_reference(
            base_model=base_dir,
            lora_dropout=0.5,
            work_dir=str(tmp_path / "hf"),
            **{**config, "extra_training": saving},
        )
    assert hf.hparams["n_gpu"] == 1, ONE_CARD
    assert hf.hparams["bf16"] is True
    assert (hf.hparams["linear_4bit_layers"] > 0) is quantized
    within(
        {
            **step_gaps(hf.steps, reference.records),
            "adapter": adapter_gap(hf.final, reference.final),
        }
    )

    for step in RESUME_STEPS:
        native_checkpoint = reference.checkpointer.saved[step - 1]
        hf_checkpoint = os.path.join(str(tmp_path / "hf"), "output", f"checkpoint-{step}")

        resumed = native(f"native-from-native-{step}", native_checkpoint)
        assert resumed.records == reference.records[step:]
        for name, tensor in reference.final.items():
            assert torch.equal(resumed.final[name], tensor), name

        resumed = native(f"native-from-hf-{step}", hf_checkpoint)
        within(
            {
                **step_gaps(hf.steps[step:], resumed.records),
                "adapter": adapter_gap(hf.final, resumed.final),
            }
        )

        trace = _hf_resume(
            base_dir,
            str(tmp_path / f"hf-from-native-{step}"),
            native_checkpoint,
            **{**config, "extra_training": saving},
        )
        within(
            {
                **step_gaps(trace.steps, reference.records[step:]),
                "adapter": adapter_gap(trace.final, reference.final),
            }
        )


def test_bf16_lora_resume_matches_hf(base_dir, tmp_path):
    _check_resume(base_dir, tmp_path, "gpu-bf16-lora-resume", quantized=False)


def test_qlora_4bit_resume_matches_hf(base_dir, tmp_path):
    pytest.importorskip("bitsandbytes")
    _check_resume(
        base_dir,
        tmp_path,
        "gpu-qlora-4bit-resume",
        quantized=True,
        extra_training={"quantization": "4bit"},
    )
