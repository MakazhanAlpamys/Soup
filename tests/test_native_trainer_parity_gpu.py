"""The native loop against the Hugging Face SFT path on a GPU: bf16 autocast and 4-bit QLoRA.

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
