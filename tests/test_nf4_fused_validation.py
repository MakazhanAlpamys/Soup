"""The fused NF4 candidate refuses shapes and quant states it cannot decode (#3455).

No GPU is needed: validation runs before any Triton launch. The supported case
is the layout bitsandbytes writes for nested NF4 at blocksize 64 with state2
blocksize 256; every altered field must be refused with a named reason.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from soup_cli.kernels.packed_lora.nf4_layout import (  # noqa: E402
    validate_input,
    validate_supported,
)


def _state(n: int = 256, k: int = 256):
    absmax = torch.zeros(n * k // 64, dtype=torch.uint8)
    state2 = SimpleNamespace(
        absmax=torch.zeros(absmax.numel() // 256),
        blocksize=256,
        code=torch.arange(256, dtype=torch.uint8),
    )
    return SimpleNamespace(
        shape=(n, k),
        blocksize=64,
        dtype=torch.float16,
        quant_type="nf4",
        nested=True,
        state2=state2,
        absmax=absmax,
        offset=torch.zeros(1),
        code=torch.arange(16, dtype=torch.uint8),
    )


def _packed(n: int = 256, k: int = 256):
    return torch.zeros(n * k // 2, dtype=torch.uint8)


def test_the_supported_layout_is_accepted():
    validate_supported(_packed(), _state())


@pytest.mark.parametrize("shape", [(255, 256), (256, 255), (1, 256)])
def test_a_dimension_not_divisible_by_64_is_refused(shape):
    state = _state()
    state.shape = shape
    with pytest.raises(ValueError, match="divisible by 64"):
        validate_supported(_packed(*shape), state)


def test_a_wrong_blocksize_is_refused():
    state = _state()
    state.blocksize = 128
    with pytest.raises(ValueError, match="blocksize"):
        validate_supported(_packed(), state)


def test_a_wrong_quant_type_is_refused():
    state = _state()
    state.quant_type = "fp8"
    with pytest.raises(ValueError, match="nf4"):
        validate_supported(_packed(), state)


def test_a_non_nested_state_is_refused():
    state = _state()
    state.nested = False
    with pytest.raises(ValueError, match="nested"):
        validate_supported(_packed(), state)


def test_a_wrong_state2_blocksize_is_refused():
    state = _state()
    state.state2.blocksize = 128
    with pytest.raises(ValueError, match="state2 blocksize"):
        validate_supported(_packed(), state)


def test_a_short_packed_weight_is_refused():
    with pytest.raises(ValueError, match="packed weight"):
        validate_supported(_packed()[:-1], _state())


def test_a_wrong_absmax_count_is_refused():
    state = _state()
    state.absmax = state.absmax[:-1]
    with pytest.raises(ValueError, match="absmax"):
        validate_supported(_packed(), state)


def test_a_non_uint8_absmax_is_refused():
    state = _state()
    state.absmax = state.absmax.float()
    with pytest.raises(ValueError, match="uint8"):
        validate_supported(_packed(), state)


def test_a_wrong_state2_count_is_refused():
    state = _state()
    state.state2.absmax = state.state2.absmax[:-1]
    with pytest.raises(ValueError, match="state2 absmax"):
        validate_supported(_packed(), state)


def test_a_non_scalar_offset_is_refused():
    state = _state()
    state.offset = torch.zeros(2)
    with pytest.raises(ValueError, match="scalar offset"):
        validate_supported(_packed(), state)


def test_a_partial_state2_group_is_required():
    """320 blocks need two state2 values: the kernel reads group == block//256.

    Rounding the group count down would refuse the correct two-value state and
    accept a one-value state that the kernel reads past the end of (#3455).
    """
    n, k = 64, 320  # 320 absmax codes -> ceil(320/256) == 2 groups
    state = _state(n, k)
    assert state.absmax.numel() == 320
    state.state2.absmax = torch.zeros(1)
    with pytest.raises(ValueError, match="ceil"):
        validate_supported(_packed(n, k), state)
    state.state2.absmax = torch.zeros(2)
    validate_supported(_packed(n, k), state)


@pytest.mark.parametrize("shape", [(1, 2, 256), (3, 256, 1)])
def test_a_three_dimensional_input_is_refused(shape):
    with pytest.raises(ValueError, match="2-D"):
        validate_input(torch.zeros(shape), 256, "forward input")


def test_a_transposed_input_is_refused():
    with pytest.raises(ValueError, match="contiguous"):
        validate_input(torch.zeros(256, 3).t(), 256, "forward input")


def test_a_wrong_input_width_is_refused():
    with pytest.raises(ValueError, match="width must be 256"):
        validate_input(torch.zeros(3, 128), 256, "forward input")


@pytest.mark.parametrize("dtype", [torch.int64, torch.uint8, torch.bool])
def test_a_non_floating_input_is_refused(dtype):
    with pytest.raises(ValueError, match="dtype must be"):
        validate_input(torch.zeros(3, 256, dtype=dtype), 256, "grad_x input")


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_a_floating_input_is_accepted(dtype):
    validate_input(torch.zeros(3, 256, dtype=dtype), 256, "forward input")


class _StubLaunch:
    """Replacement for a Triton launch: records the kernel arguments on CPU."""

    def __init__(self, calls):
        self.calls = calls

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.calls.append(args)

        return launch


def test_backward_uses_the_saved_state_not_the_live_quant_state(monkeypatch):
    """A refilled quant_state after the forward cannot change the backward.

    Both launches are stubbed, so this runs on a CPU-only host: the packed
    bytes, both scale levels, both codebooks and the offset must come from
    save_for_backward, and ``x`` must not be saved at all.
    """
    from soup_cli.kernels.packed_lora.triton import nf4_fused

    state, packed = _state(), _packed()
    forward_calls: list = []
    backward_calls: list = []
    original_forward = nf4_fused._nf4_forward_kernel
    original_grad_x = nf4_fused._nf4_grad_x_kernel
    monkeypatch.setattr(
        nf4_fused, "_nf4_forward_kernel", _StubLaunch(forward_calls)
    )
    monkeypatch.setattr(
        nf4_fused, "_nf4_grad_x_kernel", _StubLaunch(backward_calls)
    )
    # Simulate a host without Triton: the replaced kernels must still be
    # usable, while the unreplaced ones would raise (tested separately).
    monkeypatch.setattr(nf4_fused, "_TRITON_AVAILABLE", False)
    monkeypatch.setattr(nf4_fused, "_FALLBACK_FORWARD", original_forward)
    monkeypatch.setattr(nf4_fused, "_FALLBACK_GRAD_X", original_grad_x)
    x = torch.zeros(3, 256, requires_grad=True)

    original = (
        state.absmax,
        state.state2.absmax,
        state.state2.code,
        state.offset,
        state.code,
    )
    out = nf4_fused.FusedNF4Linear.apply(x, packed, state)
    saved = tuple(out.grad_fn.saved_tensors)
    assert len(saved) == 6
    assert saved[0] is packed
    for index, tensor in enumerate(original, start=1):
        assert saved[index] is tensor
    assert all(tensor is not x for tensor in saved)  # grad_x does not read x

    # Simulate a streaming slot refill: the live quant_state now describes a
    # different layer. The backward must still use the tensors saved above.
    state.absmax = torch.ones_like(state.absmax)
    state.state2.absmax = torch.ones_like(state.state2.absmax)
    state.state2.code = torch.ones_like(state.state2.code)
    state.offset = torch.ones_like(state.offset)
    state.code = torch.ones_like(state.code)
    out.backward(torch.ones_like(out))

    assert len(forward_calls) == len(backward_calls) == 1
    # launch args: grad_out, packed, absmax, state2_absmax, offset,
    # state2_code, code, out, m, n, k, ...
    got = backward_calls[0]
    # launch order is absmax, state2_absmax, OFFSET, state2_code, code.
    expected = {
        2: original[0],  # absmax
        3: original[1],  # state2.absmax
        4: original[3],  # offset
        5: original[2],  # state2.code
        6: original[4],  # code
    }
    for index, tensor in expected.items():
        assert got[index] is tensor
    assert got[1] is packed


def test_backward_accepts_an_expanded_gradient(monkeypatch):
    """Autograd may pass a non-contiguous grad; the launch check stays inside."""
    from soup_cli.kernels.packed_lora.triton import nf4_fused

    calls: list = []
    monkeypatch.setattr(nf4_fused, "_nf4_forward_kernel", _StubLaunch([]))
    monkeypatch.setattr(nf4_fused, "_nf4_grad_x_kernel", _StubLaunch(calls))
    x = torch.zeros(3, 256, requires_grad=True)
    out = nf4_fused.FusedNF4Linear.apply(x, _packed(), _state())
    grad = torch.ones(3, 1).expand(3, 256)
    assert not grad.is_contiguous()
    out.backward(grad)
    assert calls[0][0].is_contiguous()
    assert calls[0][0].shape == (3, 256)


def test_a_real_launch_names_triton_when_it_is_absent(monkeypatch):
    """Without Triton and without a stub, both launches fail with ImportError."""
    from soup_cli.kernels.packed_lora.triton import nf4_fused

    monkeypatch.setattr(nf4_fused, "_TRITON_AVAILABLE", False)
    monkeypatch.setattr(
        nf4_fused, "_FALLBACK_FORWARD", nf4_fused._nf4_forward_kernel
    )
    monkeypatch.setattr(
        nf4_fused, "_FALLBACK_GRAD_X", nf4_fused._nf4_grad_x_kernel
    )
    state, packed = _state(), _packed()
    with pytest.raises(ImportError, match="Triton"):
        nf4_fused.fused_nf4_linear(torch.zeros(3, 256), packed, state)
    with pytest.raises(ImportError, match="Triton"):
        nf4_fused.fused_nf4_grad_x(torch.zeros(3, 256), packed, state)
