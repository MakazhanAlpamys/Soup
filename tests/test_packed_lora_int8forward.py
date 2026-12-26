"""The int8 gate / up forward of ``int8_backward: auto_forward``: its arithmetic and its switch, on
the CPU. The GPU kernels are compared with the same functions in
``test_packed_lora_int8forward_gpu.py``."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from soup_cli.kernels.packed_lora import int8check, int8forward  # noqa: E402
from soup_cli.kernels.packed_lora.config import PackedLoraConfig  # noqa: E402
from soup_cli.kernels.packed_lora.policy import Int8Switch, Policy, Rounding  # noqa: E402


def _inputs(rows=40, n_in=256, n_out=96, spikes=8, size=60.0):
    """x whose first ``spikes`` odd columns carry most of the range, and a random W."""
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(rows, n_in, generator=gen)
    x[:, 1:2 * spikes:2] *= size
    weight = torch.randn(n_out, n_in, generator=gen) * 0.02
    return x, weight


def _error(out, x, weight):
    exact = x @ weight.t()
    return float((out - exact).norm() / exact.norm())


class TestColumns:
    def test_the_number_of_exact_columns_is_64(self):
        assert int8forward.COLUMNS == 64

    def test_the_columns_with_the_largest_mean_are_chosen_in_ascending_order(self):
        x, _ = _inputs()
        top = int8forward.exact_columns(x)
        assert top.numel() == 64
        assert set(range(1, 16, 2)) <= set(top.tolist())
        assert top.tolist() == sorted(top.tolist())

    def test_the_mean_is_of_magnitudes(self):
        x = torch.ones(32, 256) * 0.1
        x[::2, 200], x[1::2, 200] = 9.0, -9.0  # a mean of zero
        assert 200 in int8forward.exact_columns(x).tolist()

    def test_keep_mask_is_zero_in_those_columns_only(self):
        keep = int8forward.keep_mask(torch.tensor([3, 7]), 10)
        assert keep.tolist() == [1, 1, 1, 0, 1, 1, 1, 0, 1, 1]


class TestArithmetic:
    def test_the_weight_is_rounded_to_its_row_step_and_zero_in_the_exact_columns(self):
        weight = torch.tensor([[1.27, -0.5, 0.004, 0.4], [0.0, 0.0, 0.0, 0.0]])
        scale = int8forward.row_scales(weight)
        assert scale[0].item() == pytest.approx(0.01) and scale[1].item() > 0
        keep = torch.tensor([1.0, 1.0, 1.0, 0.0])
        assert int8forward.quantize_weight(weight, scale, keep).tolist() == [
            [127, -50, 0, 0], [0, 0, 0, 0]]

    def test_the_input_scale_ignores_the_exact_columns(self):
        x = torch.tensor([[1.27, -0.5, 100.0]])
        q, scale = int8forward.quantize_input(x, torch.tensor([1.0, 1.0, 0.0]))
        assert q.tolist() == [[127, -50, 0]]
        assert scale.item() == pytest.approx(0.01)

    def test_an_all_zero_row_gives_zeros(self):
        q, scale = int8forward.quantize_input(torch.zeros(1, 4), torch.ones(4))
        assert q.abs().sum() == 0 and scale.item() > 0

    def test_the_product_is_close_to_the_exact_one(self):
        x, weight = _inputs()
        out = int8forward.reference_product(x, weight, int8forward.exact_columns(x))
        assert out.dtype == weight.dtype
        assert _error(out, x, weight) < 0.005

    def test_the_exact_columns_are_what_makes_it_close(self):
        x, weight = _inputs()
        good = int8forward.reference_product(x, weight, int8forward.exact_columns(x))
        quiet = int8forward.reference_product(x, weight, torch.arange(100, 164))
        assert _error(quiet, x, weight) > 3 * _error(good, x, weight)

    def test_the_exact_columns_are_counted_once(self):
        x, weight = _inputs(n_in=64)  # every column is exact
        out = int8forward.reference_product(x, weight, int8forward.exact_columns(x))
        assert torch.allclose(out, x @ weight.t(), rtol=1e-5, atol=1e-5)


class TestProblem:
    def test_a_run_it_can_take(self):
        assert int8forward.problem(True, 2048, 3584) is None

    @pytest.mark.parametrize(("args", "text"), [
        ((True, 16, 3584), "needs more than 16 tokens per step; this run has 16"),
        ((True, 2048, 127), "needs a hidden size of at least 128; this model has 127"),
        ((False, 2048, 3584), "needs the int8 backward, and its start-up gradient check did not"),
    ])
    def test_what_it_refuses_is_named(self, args, text):
        message = int8forward.problem(*args)
        assert message.startswith("training.packed_lora.int8_backward: auto_forward")
        assert text in message

    def test_edges_are_accepted(self):
        assert int8forward.problem(True, 17, 128) is None

    def test_a_narrow_model_is_a_notice_not_a_refusal(self):
        assert int8forward.problem(True, 2048, 1024) is None
        assert ("was not measured to be faster than the default below a hidden size of 1536"
                in int8forward.width_notice(1024))
        assert "this model has 1535" in int8forward.width_notice(1535)
        assert int8forward.width_notice(1536) is None


class TestSwitch:
    def test_the_mode_reaches_the_policy(self):
        block = PackedLoraConfig(enabled=True, int8_backward="auto_forward")
        assert Policy.from_block(block).int8_switch().mode == "auto_forward"

    def test_it_is_off_by_default(self):
        assert PackedLoraConfig(enabled=True).int8_backward == "auto"
        assert not Policy().int8_switch().forward_enabled()

    @pytest.mark.parametrize("mode", ["auto", "on", "stash", "off"])
    def test_no_other_mode_runs_the_forward(self, mode):
        switch = Int8Switch(mode)
        switch.decide(True)
        assert not switch.wants_forward and not switch.forward_enabled()

    def test_the_backward_behaves_as_with_auto(self):
        switch = Int8Switch("auto_forward")
        assert switch.needs_check and switch.enabled() and switch.gemm_enabled()
        assert switch.wants_forward and switch.forward_enabled()
        switch.decide(False, 0.5, 0.9)
        assert not switch.enabled() and not switch.forward_enabled() and switch.wants_forward

    def test_it_stays_on_when_the_check_passes(self):
        switch = Int8Switch("auto_forward")
        switch.decide(True, 0.9991, 0.04)
        assert switch.forward_enabled() and not switch.needs_check

    def test_the_check_is_logged_under_the_mode_that_was_set(self, monkeypatch):
        fake = SimpleNamespace(uses_int8=SimpleNamespace(supported=lambda layer, tokens: True))
        monkeypatch.setitem(sys.modules, "soup_cli.kernels.packed_lora.layers", fake)
        monkeypatch.setattr(int8check, "measure", lambda *args: (0.9999, 0.01))
        lines = []
        packed = SimpleNamespace(layers=[object()], dtype=torch.bfloat16)
        assert int8check.decide(packed, Int8Switch("auto_forward"), Rounding(), lines.append)
        assert lines and lines[0].startswith("int8_backward=auto_forward -> on")
