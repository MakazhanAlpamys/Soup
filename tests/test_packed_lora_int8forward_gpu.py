"""``int8_backward: auto_forward`` on the GPU: the kernels against the plain-torch arithmetic of
``int8forward.py``, and the packed step with the int8 gate / up forward against the one without.

GPU tests (``pytest -m gpu --no-cov``, Linux CUDA, WSL2 included), on tiny random models."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
pytest.importorskip("bitsandbytes")
pytest.importorskip("peft")

from tests.test_packed_lora_layers_gpu import (  # noqa: E402
    _free_gpu,  # noqa: F401 - autouse fixture
    batch,
    build,
    make_run,
    packed,
    worst_rel,
)

pytestmark = pytest.mark.gpu

DTYPES = [torch.bfloat16, torch.float16]


def _run(dt=torch.bfloat16, mode="auto_forward", **kwargs):
    model = build(dt, inter=1024, **kwargs)
    ids, mask, labels = batch()
    return model, make_run(model, dt, ids, int8_backward=mode, int8_rounding="nearest"), (
        ids, mask, labels)


@pytest.mark.parametrize("dt", DTYPES)
def test_the_kernels_give_the_plain_torch_arithmetic(dt):
    from soup_cli.kernels.packed_lora import int8forward
    from soup_cli.kernels.packed_lora.triton import int8fwd

    _, run, _ = _run(dt, hidden=256)
    try:
        layer = run.packed.layers[0]
        gen = torch.Generator("cuda").manual_seed(3)
        x = torch.randn(70, 256, generator=gen, device="cuda")
        x[:, 5:40:3] *= 30.0
        x = x.to(dt)
        qx = int8fwd.quant_input(layer, x)
        assert torch.equal(qx[0].top, int8forward.exact_columns(x))
        for index in (4, 5):
            (weight,) = layer.pack.dequant(index, index + 1)
            want = int8forward.quantize_weight(weight, qx[0].scale[index], qx[0].keep)
            assert torch.equal(int8fwd._int8_rows(layer.pack, qx[0], index), want)
            assert torch.equal(int8fwd._exact_columns(layer.pack, qx[0], index, dt),
                               weight[:, qx[0].top])
            got = int8fwd.product(layer, index, qx).float()
            ref = int8forward.reference_product(x, weight, qx[0].top).float()
            assert float((got - ref).norm() / ref.norm()) < 5e-3
            exact = (x.float() @ weight.float().t())
            assert float((got - exact).norm() / exact.norm()) < 0.02
    finally:
        run.close()


@pytest.mark.parametrize("arch", ["qwen2", "qwen3"])
def test_the_step_is_close_to_the_default_one_and_uses_the_int8_forward(arch):
    results = {}
    for mode in ("auto", "auto_forward"):
        model, run, (ids, mask, labels) = _run(mode=mode, arch=arch)
        try:
            results[mode] = packed(model, run, ids, mask, labels)
            used = [hasattr(layer, "int8_fwd") for layer in run.packed.layers]
            assert used == [mode == "auto_forward"] * len(used)
        finally:
            run.close()
    loss, grads = results["auto"]
    loss_fwd, grads_fwd = results["auto_forward"]
    assert loss_fwd != loss
    assert loss_fwd == pytest.approx(loss, rel=2e-3)
    assert worst_rel(grads, grads_fwd) < 0.06


def test_the_exact_columns_stay_those_of_the_first_batch():
    model, run, (ids, mask, labels) = _run()
    try:
        packed(model, run, ids, mask, labels)
        first = [layer.int8_fwd for layer in run.packed.layers]
        packed(model, run, ids.flip(0), mask.flip(0), labels.flip(0))
        assert [layer.int8_fwd for layer in run.packed.layers] == first
        assert len({id(plan) for plan in first}) == len(first)
    finally:
        run.close()


def test_a_narrow_model_gets_a_line_in_the_log():
    _, run, _ = _run()
    try:
        assert any("below a hidden size of 1536" in line for line in run.lines)
        assert any("int8_backward=auto_forward -> on" in line for line in run.lines)
    finally:
        run.close()


def test_a_failed_gradient_check_is_refused_not_skipped(monkeypatch):
    from soup_cli.kernels.packed_lora import int8check
    from soup_cli.kernels.packed_lora.model import UnsupportedError

    monkeypatch.setattr(int8check, "measure", lambda *args, **kwargs: (0.5, 0.9))
    with pytest.raises(UnsupportedError, match="auto_forward needs the int8 backward"):
        _run()


@pytest.mark.parametrize(("name", "text"), [
    ("_int8_rows", "the int8 rows differ"), ("_exact_columns", "the exact columns differ")])
def test_a_wrong_kernel_is_refused_at_start_up(monkeypatch, name, text):
    from soup_cli.kernels.packed_lora.model import UnsupportedError
    from soup_cli.kernels.packed_lora.triton import int8fwd

    real = getattr(int8fwd, name)
    monkeypatch.setattr(int8fwd, name, lambda *args: real(*args) + 1)
    with pytest.raises(UnsupportedError, match=text):
        _run()


def test_a_wrong_sum_is_refused_at_start_up(monkeypatch):
    from soup_cli.kernels.packed_lora.model import UnsupportedError
    from soup_cli.kernels.packed_lora.triton import int8fwd

    real = int8fwd.product
    monkeypatch.setattr(int8fwd, "product", lambda *args: real(*args) * 1.02)
    with pytest.raises(UnsupportedError, match="the product is off by"):
        _run()
