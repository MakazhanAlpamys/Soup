"""The fused QKV path reuses K and V from q_proj's call only for the same call state."""

import copy

import pytest

from tests.test_fast_lora_guards import _Attention


@pytest.fixture
def torch_peft():
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    rng = torch.get_rng_state()
    torch.manual_seed(1165)
    yield torch
    torch.set_rng_state(rng)


def _pair(torch):
    from soup_cli.utils.fast_lora_qkv import patch_fast_lora_qkv

    reference = _Attention.build(torch)
    fast = copy.deepcopy(reference)
    assert patch_fast_lora_qkv(fast) == 1
    return reference, fast


def _hits(attn):
    from soup_cli.utils.fast_lora_qkv import _CACHE_HIT_MARKER

    return getattr(attn, _CACHE_HIT_MARKER, (0, ()))[0]


def test_back_to_back_calls_reuse_the_fused_k_and_v(torch_peft):
    torch = torch_peft
    reference, fast = _pair(torch)
    x = torch.randn(2, 5, 16)
    with torch.no_grad():
        outputs = [fast.q_proj(x), fast.k_proj(x), fast.v_proj(x)]
        expected = [reference.q_proj(x), reference.k_proj(x), reference.v_proj(x)]
    assert _hits(fast) == 2
    for got, want in zip(outputs, expected):
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("change", ["in_place_input", "grad_mode", "adapter_weight"])
def test_a_change_between_q_and_k_recomputes_k_and_v(torch_peft, change):
    torch = torch_peft
    reference, fast = _pair(torch)
    x = torch.randn(2, 5, 16)
    grad = torch.enable_grad if change == "grad_mode" else torch.no_grad
    with torch.no_grad():
        fast.q_proj(x)
    if change == "in_place_input":
        x.add_(1.0)
    elif change == "adapter_weight":
        for model in (reference, fast):
            with torch.no_grad():
                model.k_proj.lora_B["default"].weight.add_(0.5)
                model.v_proj.lora_B["default"].weight.add_(0.5)
    with grad():
        k_out, v_out = fast.k_proj(x), fast.v_proj(x)
        k_want, v_want = reference.k_proj(x), reference.v_proj(x)
    assert _hits(fast) == 0
    torch.testing.assert_close(k_out, k_want, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(v_out, v_want, rtol=1e-5, atol=1e-5)
    if change == "grad_mode":
        assert k_out.requires_grad and v_out.requires_grad


def test_a_change_between_k_and_v_recomputes_v(torch_peft):
    torch = torch_peft
    reference, fast = _pair(torch)
    x = torch.randn(2, 5, 16)
    with torch.no_grad():
        fast.q_proj(x)
        fast.k_proj(x)
        x.add_(1.0)
        v_out = fast.v_proj(x)
        v_want = reference.v_proj(x)
    assert _hits(fast) == 0
    torch.testing.assert_close(v_out, v_want, rtol=1e-5, atol=1e-5)
