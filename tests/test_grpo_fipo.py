"""CPU contracts for Future-KL Influenced Policy Optimization."""

from __future__ import annotations

import math
import subprocess
import sys
from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import pytest
import yaml
from pydantic import ValidationError

from soup_cli.config.loader import load_config_from_string
from soup_cli.config.schema import TrainingConfig
from soup_cli.trainer.grpo import make_grpo_trainer_variant
from soup_cli.utils import grpo_variants as variants
from soup_cli.utils.fipo import (
    DEFAULT_FIPO_DECAY_GAMMA,
    FIPOConfig,
    build_fipo_config_from_training_config,
    compute_fipo_loss,
    compute_fipo_weights,
    compute_future_kl_chunked,
    compute_token_kl,
)


@pytest.fixture(scope="module")
def torch():
    return pytest.importorskip("torch")


def test_light_imports():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, soup_cli.utils.fipo, soup_cli.utils.grpo_variants\n"
            "heavy = {'torch', 'transformers', 'peft', 'trl', 'mlx'} & sys.modules.keys()\n"
            "assert not heavy, heavy",
        ],
        check=True,
    )


def test_registry():
    assert "fipo" in variants.SUPPORTED_GRPO_VARIANTS
    assert variants.validate_grpo_variant("FIPO") == "fipo"
    spec = variants.get_variant_spec("fipo")
    assert spec.name == "fipo" and "2603.19835" in spec.description
    assert not spec.requires_delta and not variants.variant_requires_delta("fipo")
    assert spec.live_wired and variants.variant_is_live_wired("fipo")


CUSTOM = {
    "decay_gamma": 0.75,
    "alpha": 2,
    "kl_estimator": "k3",
    "clip_low": 0.4,
    "clip_high": 1.6,
    "max_future_kl": 5,
    "safety_threshold": 8,
    "safety_min_weight": 0.6,
    "chunk_size": 7,
    "include_current": True,
    "clip_eps_low": 0.1,
    "clip_eps_high": 0.3,
    "dual_clip": 3,
}


def _yaml(**overrides):
    return yaml.safe_dump(
        {
            "base": "test-llama",
            "task": "grpo",
            "output": "./out",
            "data": {"train": "./prompts.jsonl", "format": "chatml"},
            "training": {"reward_fn": "accuracy", "grpo_variant": "fipo"},
            **overrides,
        }
    )


@pytest.mark.parametrize("options", [{}, CUSTOM])
def test_config_round_trip(options):
    training = {"reward_fn": "accuracy", "grpo_variant": "fipo"}
    training.update({f"fipo_{key}": value for key, value in options.items()})
    cfg = load_config_from_string(_yaml(training=training))
    expected = FIPOConfig(**options)
    assert build_fipo_config_from_training_config(cfg.training) == expected
    saved = yaml.safe_dump(cfg.model_dump(mode="json", exclude_unset=True))
    assert (
        build_fipo_config_from_training_config(load_config_from_string(saved).training) == expected
    )
    assert DEFAULT_FIPO_DECAY_GAMMA**32 == pytest.approx(0.5)
    with pytest.raises(FrozenInstanceError):
        expected.alpha = 0


@pytest.mark.parametrize("field", CUSTOM)
def test_fields_require_fipo(field):
    key = f"fipo_{field}"
    assert getattr(TrainingConfig(), key) is None
    for variant in (None, "dapo"):
        with pytest.raises(ValidationError, match=key):
            TrainingConfig(grpo_variant=variant, **{key: CUSTOM[field]})


def test_task_backend_and_delta_guards():
    with pytest.raises(ValueError, match="grpo"):
        load_config_from_string(_yaml(task="sft", training={"grpo_variant": "fipo"}))
    with pytest.raises(ValueError, match="mlx"):
        load_config_from_string(_yaml(backend="mlx"))
    with pytest.raises(ValidationError, match="grpo_delta"):
        TrainingConfig(grpo_variant="fipo", grpo_delta=0.2)


INVALID = {
    "decay_gamma": [-0.1, 1.1],
    "alpha": [-1, "1"],
    "kl_estimator": ["bad", 1],
    "clip_low": [0, 1.3],
    "clip_high": [-1, 0.9],
    "max_future_kl": [0],
    "safety_threshold": [0],
    "safety_min_weight": [0, 1.1],
    "chunk_size": [0, 1.0, "2"],
    "include_current": [1, "true", 0],
    "clip_eps_low": [0, 1.1],
    "clip_eps_high": [0, 2],
    "dual_clip": [0, 1],
}


@pytest.mark.parametrize("field", INVALID)
def test_schema_and_kernel_reject_invalid_values(field):
    bad = INVALID[field] + ["", "1", math.nan, math.inf, -math.inf, 10**400]
    if field != "include_current":
        bad += [True, False]
    for value in bad:
        with pytest.raises(ValidationError, match=f"fipo_{field}"):
            TrainingConfig(grpo_variant="fipo", **{f"fipo_{field}": value})
        with pytest.raises((TypeError, ValueError), match=field):
            FIPOConfig(**{field: value})


def test_optional_defaults_and_programmatic_overrides():
    keys = {key for key in TrainingConfig.model_fields if key.startswith("fipo_")}
    assert keys == {f"fipo_{field}" for field in CUSTOM}
    cfg = TrainingConfig(grpo_variant="fipo", **dict.fromkeys(keys))
    assert build_fipo_config_from_training_config(cfg) == FIPOConfig()
    for key in keys:
        copied = TrainingConfig().model_copy()
        object.__setattr__(copied, key, CUSTOM[key.removeprefix("fipo_")])
        assert key not in copied.model_fields_set
        with pytest.raises(ValidationError, match=key):
            TrainingConfig.model_validate(copied)
    copied = cfg.model_copy(update={"fipo_clip_high": 0.5})
    with pytest.raises(ValidationError, match="fipo_clip_low.*fipo_clip_high"):
        TrainingConfig.model_validate(copied)


def test_explicit_inverted_interval():
    with pytest.raises(ValidationError, match="fipo_clip_low.*fipo_clip_high"):
        TrainingConfig(grpo_variant="fipo", fipo_clip_low=0.9, fipo_clip_high=0.8)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", "float64"])
def test_estimators(torch, dtype):
    values = torch.tensor([-0.5, 0, 0.25], dtype=getattr(torch, dtype))
    delta = values.to(torch.float64 if dtype == "float64" else torch.float32)
    for name, expected in (
        ("k1", delta),
        ("k2", 0.5 * delta.square()),
        ("k3", delta.exp() - delta - 1),
    ):
        result = compute_token_kl(values, torch.zeros_like(values), name.upper())
        torch.testing.assert_close(result, expected)
        assert result[1] == 0
        if name != "k1":
            assert (result >= 0).all()
            extreme = torch.tensor([1, -1], dtype=delta.dtype) * torch.finfo(delta.dtype).max
            assert torch.isfinite(compute_token_kl(extreme, extreme * 0, name)).all()


def test_k3_near_zero_and_input_validation(torch):
    delta = torch.tensor([-1e-7, 1e-7, 0.0])
    old = torch.zeros_like(delta)
    result = compute_token_kl(delta, old, "k3")
    torch.testing.assert_close(result, delta.square() / 2, rtol=1e-5, atol=0)
    with pytest.raises(ValueError, match="shape"):
        compute_token_kl(delta, old[:1])
    with pytest.raises(ValueError, match="estimator"):
        compute_token_kl(delta, old, "k4")


@pytest.mark.parametrize("estimator", ["k1", "k2", "k3"])
def test_direction(torch, estimator):
    cfg = FIPOConfig(kl_estimator=estimator.upper(), clip_low=0.1)
    assert cfg.kl_estimator == estimator
    new = torch.tensor([[0, 0.2], [0, -0.2]])
    out = compute_fipo_weights(new, new * 0, torch.ones(2), config=cfg)
    assert out.weights[0, 0] > 1
    assert out.weights[1, 0] < 1 if estimator == "k1" else out.weights[1, 0] > 1
    assert (out.weights[:, 1] == 1).all()


def _oracle(torch, values, gamma, inclusive):
    """Direct quadratic suffix sums, independent of the chunk recurrence."""
    length = values.size(-1)
    powers = torch.tensor([gamma**i for i in range(length)], dtype=torch.float64)
    if length and not inclusive:
        powers[0] = 0
    expected = torch.empty_like(values)
    for start in range(length):
        expected[..., start] = (values[..., start:] * powers[: length - start]).sum(-1)
    return expected


@pytest.mark.parametrize("length", [0, 1, 7, 257, 1024])
@pytest.mark.parametrize("gamma", [0.0, 0.5, DEFAULT_FIPO_DECAY_GAMMA, 0.99, 1.0])
@pytest.mark.parametrize("inclusive", [True, False])
def test_scan_matches_oracle(torch, length, gamma, inclusive):
    values = torch.randn(2, length, generator=torch.Generator().manual_seed(123)) * 0.05
    expected = _oracle(torch, values.double(), gamma, inclusive)
    for data, tol in ((values, 1e-5), (values.double(), 1e-12)):
        for chunk in (1, 4, 16, 128):
            result = compute_future_kl_chunked(
                data, decay_gamma=gamma, chunk_size=chunk, include_current=inclusive
            )
            torch.testing.assert_close(result, expected.to(data.dtype), rtol=0, atol=tol)


def test_long_scan_precision(torch):
    values = torch.ones(4096)
    expected = _oracle(torch, values.double(), DEFAULT_FIPO_DECAY_GAMMA, False)
    result = compute_future_kl_chunked(values, decay_gamma=DEFAULT_FIPO_DECAY_GAMMA)
    torch.testing.assert_close(result.double(), expected, rtol=0, atol=1e-5)


@pytest.mark.parametrize("inclusive", [True, False])
@pytest.mark.parametrize("gamma", [0, 0.75, 1])
def test_scan_mask_gaps(torch, gamma, inclusive):
    mask = torch.tensor([[0, 1, 1, 0, 0, 1, 0], [0] * 7]).bool()
    values = torch.arange(14, dtype=torch.float64).reshape_as(mask)
    clean = values.masked_fill(~mask, 0)
    expected = _oracle(torch, clean, gamma, inclusive).masked_fill(~mask, 0)
    for garbage in [0, 1e30, math.inf, math.nan]:
        result = compute_future_kl_chunked(
            values.masked_fill(~mask, garbage),
            decay_gamma=gamma,
            chunk_size=3,
            valid_mask=mask,
            include_current=inclusive,
        )
        torch.testing.assert_close(result, expected, rtol=0, atol=0)


@pytest.mark.parametrize("inclusive", [False, True])
@pytest.mark.parametrize("gamma", [0.0, 0.5, 1.0])
def test_vector_scan_masked_gaps_and_short_inputs(torch, gamma, inclusive):
    data = torch.tensor([2, math.nan, -math.inf, 4, math.inf, -1], dtype=torch.float64)
    for values in (data[:0], data[:1], data[1:2], data):
        valid = values.isfinite()
        clean = values.masked_fill(~valid, 0)
        expected = _oracle(torch, clean, gamma, inclusive).masked_fill(~valid, 0)
        actual = compute_future_kl_chunked(
            values, decay_gamma=gamma, chunk_size=2, valid_mask=valid, include_current=inclusive
        )
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_scan_autocast_and_non_amp_device(torch):
    values = torch.linspace(0.1, 1.2, 12)
    expected = compute_future_kl_chunked(values, decay_gamma=0.9, chunk_size=4)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = compute_future_kl_chunked(values, decay_gamma=0.9, chunk_size=4)
    assert torch.equal(expected, actual)
    meta = compute_future_kl_chunked(values.to("meta"), decay_gamma=0.9)
    assert meta.shape == values.shape and meta.device.type == "meta"


def test_scan_validation(torch):
    values = torch.zeros(2, 3)
    with pytest.raises(ValueError):
        compute_future_kl_chunked(values[None], decay_gamma=1)
    with pytest.raises(ValueError):
        compute_future_kl_chunked(values, decay_gamma=1, valid_mask=values[0])
    for kwargs in ({"decay_gamma": True}, {"chunk_size": 0}, {"include_current": 1}):
        with pytest.raises((ValueError, TypeError)):
            compute_future_kl_chunked(values, **{"decay_gamma": 1, **kwargs})


def test_pre_range_safety_and_outlier_filter(torch):
    gamma = DEFAULT_FIPO_DECAY_GAMMA
    new = torch.tensor(
        [[0, math.log(12), math.log(raw) / gamma] for raw in (0.85, 0.2, 5, 5)],
        dtype=torch.float64,
    )
    adv = torch.tensor([-1, -1, -1, 1])
    out = compute_fipo_weights(new, new * 0, adv)
    assert out.weights[:, 1].tolist() == pytest.approx([0.85, 0.8, 1, 1.2])
    torch.testing.assert_close(out.future_kl[:3, 0], gamma**2 * new[:3, 2])
    assert out.future_kl[3, 0] == pytest.approx(gamma * new[3, 1] + gamma**2 * new[3, 2])
    assert out.metrics["fipo_safety_clamp_frac"] == 0.25
    assert out.metrics["fipo_outlier_mask_frac"] == 0.25


def test_metrics_use_valid_tokens_only(torch):
    new = torch.tensor([[0, math.log(2), 0, math.inf]], dtype=torch.float64)
    mask = torch.tensor([[1, 1, 1, 0]])
    out = compute_fipo_weights(new, torch.zeros_like(new), torch.ones(1), completion_mask=mask)
    assert out.weights.tolist()[0] == pytest.approx([1.2, 1, 1, 1])
    valid = out.weights[mask.bool()]
    assert out.metrics == pytest.approx(
        {
            "fipo_future_kl_mean": math.log(2) * DEFAULT_FIPO_DECAY_GAMMA / 3,
            "fipo_weight_mean": valid.mean().item(),
            "fipo_weight_std": valid.std(unbiased=False).item(),
            "fipo_weight_clip_frac": 1 / 3,
            "fipo_safety_clamp_frac": 0,
            "fipo_outlier_mask_frac": 0,
            "fipo_ess_ratio": (valid.sum() ** 2 / (3 * valid.square().sum())).item(),
        }
    )


@pytest.mark.parametrize("shape", [(2, 0), (0, 3), (2, 3)])
def test_empty_or_masked(torch, shape):
    new = torch.zeros(shape, requires_grad=True)
    mask = torch.zeros_like(new)
    args = (new, new.detach(), torch.ones(shape[0]))
    out = compute_fipo_weights(*args, completion_mask=mask)
    assert (out.weights == 1).all() and (out.future_kl == 0).all()
    assert out.metrics["fipo_ess_ratio"] == 1
    assert all(math.isfinite(v) for v in out.metrics.values())
    loss = compute_fipo_loss(*args, completion_mask=mask)
    assert loss.item() == 0
    loss.backward()
    assert (new.grad == 0).all()


def test_policy_gradcheck(torch):
    # Finite differences also perturb detached weights. Keep those on a
    # plateau while the policy ratios stay strictly inside the PPO interval.
    new = torch.tensor([[0.02, -0.03, 0.1]], dtype=torch.float64, requires_grad=True)
    old = torch.zeros_like(new)
    adv = torch.tensor([[1.0, -0.5, 0.0]], dtype=new.dtype)
    cfg = FIPOConfig(alpha=5, decay_gamma=1)
    assert torch.autograd.gradcheck(lambda x: compute_fipo_loss(x, old, adv, config=cfg), (new,))
    # Repeat with *unclipped* weights. The final token changes both earlier
    # weights, but its own advantage is zero, so its gradient must be zero.
    loss = compute_fipo_loss(new, old, adv, config=FIPOConfig(decay_gamma=1))
    grad, = torch.autograd.grad(loss, new)
    weights = torch.tensor([[math.exp(0.07), math.exp(0.1), 1.0]], dtype=new.dtype)
    torch.testing.assert_close(grad, -adv * weights * new.detach().exp() / 3)
    assert grad[0, -1].item() == 0


@pytest.mark.parametrize("estimator", ["k1", "k2", "k3"])
@pytest.mark.parametrize("beta", [0.0, 0.1])
def test_nonfinite_padding_is_inert(torch, estimator, beta):
    mask = torch.tensor([[True, False, False, True, False]])
    dirty = torch.tensor([[0.0, math.nan, math.inf, 0.1, -math.inf]])
    cfg = FIPOConfig(kl_estimator=estimator, dual_clip=3, chunk_size=2)

    def evaluate(data):
        new = data.clone().requires_grad_()
        old = data.masked_fill(mask, 0)
        adv = data.clone()
        adv[mask] = torch.tensor([1.0, -0.5])
        kwargs = dict(completion_mask=mask, config=cfg)
        out = compute_fipo_weights(new, old, adv, **kwargs)
        loss = compute_fipo_loss(new, old, adv, beta=beta, reference_logp=old, **kwargs)
        loss.backward()
        assert torch.isfinite(loss) and torch.isfinite(new.grad).all()
        assert (new.grad[~mask] == 0).all()
        assert all(math.isfinite(v) for v in out.metrics.values())
        assert out.metrics["fipo_outlier_mask_frac"] == 0.0
        return loss, new.grad, out.weights, out.future_kl, out.metrics

    clean = dirty.masked_fill(~mask, 0)
    torch.testing.assert_close(evaluate(dirty), evaluate(clean), rtol=0, atol=0)


@pytest.mark.parametrize("sign", [-1, 1])
def test_fp16_weighted_advantage_overflow(torch, sign):
    new = torch.tensor([[0, 0.3]], dtype=torch.float16, requires_grad=True)
    old = torch.zeros_like(new)
    adv = torch.tensor([[sign * 60000, 1]], dtype=new.dtype)
    out = compute_fipo_weights(new, old, adv)
    assert out.weights[0, 0].item() == pytest.approx(1.2, abs=0.001)
    assert torch.isinf(adv * out.weights).any()
    loss = compute_fipo_loss(new, old, adv)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(new.grad).all()
    assert sign * new.grad[0, 0] < 0


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("mask_dtype", ["int64", "bool", "float32"])
def test_mixed_precision_loss(torch, dtype, mask_dtype):
    new = torch.tensor([[0.1, 0.05, -0.1]], dtype=getattr(torch, dtype), requires_grad=True)
    old = torch.zeros_like(new)
    adv = torch.tensor([1.5], dtype=torch.float32)
    mask = torch.tensor([[1, 1, 0]], dtype=getattr(torch, mask_dtype))
    loss = compute_fipo_loss(new, old, adv, completion_mask=mask)
    weight = (DEFAULT_FIPO_DECAY_GAMMA * new[0, 1].float()).exp().to(new.dtype)
    expected = -adv[0] * (new[0, 0].float().exp() * weight + new[0, 1].float().exp()) / 2
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert torch.isfinite(new.grad).all() and new.grad[0, 2] == 0
    assert (new.grad[0, :2] < 0).all()


@pytest.mark.parametrize("shift", [1e35, 1e38, -1e38])
@pytest.mark.parametrize("gamma", [1.0, DEFAULT_FIPO_DECAY_GAMMA])
def test_extreme_suffix_and_metrics(torch, shift, gamma):
    new = torch.full((2, 256), shift)
    cfg = FIPOConfig(decay_gamma=gamma, chunk_size=8)
    out = compute_fipo_weights(new, torch.zeros_like(new), torch.ones(2), config=cfg)
    assert torch.isfinite(out.weights).all() and torch.isfinite(out.future_kl).all()
    assert all(math.isfinite(v) for v in out.metrics.values())
    assert out.metrics["fipo_future_kl_mean"] == pytest.approx(out.future_kl.double().mean().item())
    assert out.future_kl[0, -2].item() == pytest.approx(gamma * shift)


def test_large_clip_floor_keeps_weight_statistics_finite(torch):
    new = torch.zeros((2, 8))
    cfg = FIPOConfig(clip_low=1e30, clip_high=1e31)
    out = compute_fipo_weights(new, new, torch.ones(2), config=cfg)
    assert all(math.isfinite(value) for value in out.metrics.values())
    assert out.metrics["fipo_weight_mean"] == pytest.approx(1e30)
    assert out.metrics["fipo_ess_ratio"] == pytest.approx(1.0)


def test_stop_gradient(torch):
    new = torch.tensor([[0, 0.05, 0.04]], dtype=torch.float64, requires_grad=True)
    old = torch.zeros_like(new, requires_grad=True)
    adv = torch.tensor([[1.0, -0.3, 0.0]], requires_grad=True)
    out = compute_fipo_weights(new, old, adv)
    assert not out.weights.requires_grad and not out.future_kl.requires_grad
    assert out.weights[0, 0] > 1
    loss = compute_fipo_loss(new, old, adv)
    loss.backward()
    expected = -adv.detach() * out.weights * new.detach().exp() / 3
    torch.testing.assert_close(new.grad, expected)
    assert new.grad[0, 2] == 0
    assert old.grad is None and adv.grad is None


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", "float64"])
@pytest.mark.parametrize("dual_clip", [None, 3.0])
def test_extreme_ratios(torch, dtype, dual_clip):
    dtype = getattr(torch, dtype)
    huge = math.log(torch.finfo(dtype).max) + 10
    new = torch.tensor([[500, -500, huge, huge, -500]], dtype=dtype, requires_grad=True)
    old = torch.zeros_like(new)
    adv = torch.tensor([[-5, 1, -3, -5, 1]], dtype=dtype)
    mask = torch.tensor([[1, 1, 1, 0, 0]])
    cfg = FIPOConfig(dual_clip=dual_clip, max_future_kl=1000)
    out = compute_fipo_weights(new, old, adv, completion_mask=mask, config=cfg)
    assert out.weights.dtype == dtype
    assert out.future_kl.dtype == torch.promote_types(dtype, torch.float32)
    assert torch.isfinite(out.weights).all()
    loss = compute_fipo_loss(new, old, adv, config=cfg, completion_mask=mask)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(new.grad).all()
    assert (new.grad[~mask.bool()] == 0).all()


@pytest.mark.parametrize("name, high, delta", [("dapo", 0.28, None), ("two_sided", 0.2, 0.2)])
@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", "float64"])
def test_zero_alpha_bitwise_parity(torch, name, high, delta, dtype):
    new = torch.tensor(
        [[0.3, 0, 0.1], [-0.3, 3, 0.2]], dtype=getattr(torch, dtype), requires_grad=True
    )
    inputs = dict(
        logp_new=new,
        logp_old=torch.zeros_like(new),
        advantages=torch.tensor([1.0, -2.0], dtype=new.dtype),
        completion_mask=torch.tensor([[1, 0, 1], [1, 1, 1]]),
    )
    cfg = FIPOConfig(alpha=0, clip_eps_high=high, clip_low=1.1)
    assert (compute_fipo_weights(**inputs, config=cfg).weights == 1).all()
    actual = variants.apply_variant_loss("fipo", **inputs, fipo_config=cfg)
    expected = variants.apply_variant_loss(name, **inputs, delta=delta)
    assert torch.equal(actual, expected)
    assert torch.equal(torch.autograd.grad(actual, new)[0], torch.autograd.grad(expected, new)[0])


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", "float64"])
@pytest.mark.parametrize("masked", [False, True])
def test_finite_mean_when_sum_overflows(torch, dtype, masked):
    new = torch.full((2, 8), 900.0, dtype=getattr(torch, dtype), requires_grad=True)
    mask = torch.ones_like(new) if masked else None
    loss = compute_fipo_loss(
        new, torch.zeros_like(new), -torch.ones_like(new), completion_mask=mask
    )
    loss.backward()
    assert torch.isfinite(loss) and loss > 0
    assert torch.isfinite(new.grad).all()


def test_half_precision_long_batch_count(torch):
    new = torch.zeros((8, 8192), dtype=torch.float16, requires_grad=True)
    loss = compute_fipo_loss(
        new, new.detach(), torch.ones(8, dtype=new.dtype), completion_mask=torch.ones_like(new)
    )
    assert loss.item() == -1.0
    loss.backward()
    assert (new.grad == -1 / new.numel()).all()


def test_dual_clip(torch):
    ratios = torch.tensor([[6.0, 6.0, 1.1]])
    new = ratios.log().requires_grad_()
    adv = torch.tensor([[-2.0, 2.0, -2.0]])
    cfg = FIPOConfig(dual_clip=3)
    out = compute_fipo_weights(new, new * 0, adv, config=cfg)
    expected = torch.tensor([[3.0, 1.28, 1.1]]) * -adv * out.weights
    loss = compute_fipo_loss(new, torch.zeros_like(new), adv, config=cfg)
    torch.testing.assert_close(loss, expected.mean())
    loss.backward()
    assert new.grad[0, 0] == 0


def test_reference_kl_value_gradient_and_metric(torch):
    new = torch.tensor([[0.2, -0.3, 0.5]], dtype=torch.float64, requires_grad=True)
    ref = torch.tensor([[-1.0, 0.4, 2.0]], dtype=new.dtype, requires_grad=True)
    mask = torch.tensor([[1, 1, 0]])
    adv = torch.tensor([1.0])
    args = (new, torch.zeros_like(new), adv)
    base = compute_fipo_loss(*args, completion_mask=mask)
    assert torch.equal(
        base, compute_fipo_loss(*args, completion_mask=mask, reference_logp=object())
    )
    for beta in (True, -1, math.inf, math.nan):
        with pytest.raises((ValueError, TypeError), match="beta"):
            compute_fipo_loss(*args, beta=beta)
    with pytest.raises(ValueError, match="needs reference_logp"):
        compute_fipo_loss(*args, beta=0.1)
    kwargs = dict(beta=0.3, reference_logp=ref, completion_mask=mask)
    actual = compute_fipo_loss(*args, **kwargs)
    diff = (ref.detach() - new)[mask.bool()]
    kl = (diff.exp() - diff - 1).mean()
    expected = base + 0.3 * kl
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, new)[0], torch.autograd.grad(expected, new)[0]
    )
    metric = variants.variant_kl_metric("fipo", logp_new=new, advantages=adv, **kwargs)
    torch.testing.assert_close(metric, kl)
    assert not metric.requires_grad


class _Base:
    def __init__(self):
        self.model = SimpleNamespace(training=True)
        self.beta = 0.1
        self.current_gradient_accumulation_steps = 4
        self._metrics = {"train": {}, "eval": {}}

    def compute_loss(self, model, inputs, **kwargs):
        return "stock"


def _batch(torch):
    return dict(
        per_token_logps=torch.tensor([[0.0, 0.05, 0.2, 0.3]], requires_grad=True),
        old_per_token_logps=torch.zeros(1, 4),
        ref_per_token_logps=torch.ones(1, 4),
        advantages=torch.ones(1),
        completion_mask=torch.tensor([[1, 1, 1, 0]]),
        tool_mask=torch.tensor([[1, 1, 0, 1]]),
    )


@pytest.mark.parametrize("accelerated", [False, True])
def test_trainer_isolation_and_metrics(torch, accelerated):
    trainers = [make_grpo_trainer_variant(_Base, name)() for name in ("fipo", "FIPO")]
    assert type(trainers[0]) is type(trainers[1])
    trainers[0]._soup_fipo_config = FIPOConfig(alpha=0)
    trainers[1]._soup_fipo_config = FIPOConfig(alpha=2)
    batch = _batch(torch)
    losses = []
    for trainer, alpha in zip(trainers, (0, 2)):
        if accelerated:
            trainer.accelerator = SimpleNamespace(gather=lambda value: value.reshape(-1).repeat(2))
        common = dict(
            logp_new=batch["per_token_logps"],
            advantages=batch["advantages"],
            completion_mask=batch["completion_mask"] * batch["tool_mask"],
            beta=0.1,
            reference_logp=batch["ref_per_token_logps"],
        )
        expected, metrics = compute_fipo_loss(
            **common,
            logp_old=batch["old_per_token_logps"],
            config=FIPOConfig(alpha=alpha),
            return_metrics=True,
        )
        metrics["kl"] = variants.variant_kl_metric("fipo", **common).item()
        for mode in ("train", "eval"):
            trainer.model.training = mode == "train"
            actual = trainer.compute_loss(trainer.model, batch)
            torch.testing.assert_close(actual, expected / (4 if mode == "train" else 1))
            stored = trainer._metrics[mode]
            assert stored.keys() == metrics.keys()
            for key, value in metrics.items():
                assert stored[key] == [pytest.approx(value)]
        losses.append(actual.item())
    assert losses[0] != losses[1]


@pytest.mark.parametrize("layout", ["single", "flat", "matrix"])
def test_rank_metric_means(torch, layout):
    trainer = make_grpo_trainer_variant(_Base, "fipo")()
    trainer.beta = 0
    batch = _batch(torch)
    local = compute_fipo_weights(
        batch["per_token_logps"], batch["old_per_token_logps"], batch["advantages"],
        completion_mask=batch["completion_mask"] * batch["tool_mask"],
    ).metrics
    first = torch.tensor(list(local.values()))
    second = torch.arange(1, len(local) + 1, dtype=first.dtype) / 8
    expected = first if layout == "single" else (first + second) / 2

    def gather(values):
        assert torch.equal(values, first)
        if layout == "single":
            return values
        ranks = torch.stack((values, second))
        return ranks.flatten() if layout == "flat" else ranks

    trainer.accelerator = SimpleNamespace(
        gather=gather, num_processes=1 if layout == "single" else 2
    )
    for mode in ("train", "eval"):
        trainer.model.training = mode == "train"
        trainer.compute_loss(trainer.model, batch)
        assert trainer._metrics[mode] == {
            key: [value] for key, value in zip(local, expected.tolist(), strict=True)
        }


def test_extreme_rank_means(torch):
    trainer = make_grpo_trainer_variant(_Base, "fipo")()
    trainer.beta = 0
    trainer._soup_fipo_config = FIPOConfig(decay_gamma=1, include_current=True)
    trainer.accelerator = SimpleNamespace(num_processes=10, gather=lambda x: x.repeat(10))
    batch = _batch(torch)
    limit = torch.finfo(torch.float32).max
    batch["per_token_logps"] = torch.full((1, 4), limit, requires_grad=True)
    trainer.compute_loss(trainer.model, batch)
    assert trainer._metrics["train"]["fipo_future_kl_mean"] == [limit]


@pytest.mark.parametrize("missing", [False, True])
def test_trainer_fallback_warns_once(torch, caplog, missing):
    trainer = make_grpo_trainer_variant(_Base, "fipo")()
    batch = _batch(torch)
    if missing:
        del batch["advantages"]
    else:
        trainer._soup_fipo_config = object()
    for _ in range(2):
        assert trainer.compute_loss(trainer.model, batch) == "stock"
    assert caplog.text.count("fell back") == 1
    assert "fipo" in caplog.text


def test_wrapper_retains_rollout_logps(torch, tmp_path, monkeypatch):
    """Exercise setup and a shifted policy on a tiny offline TRL rollout."""
    from tests.test_issue1232_grpo_variant_kl import (
        _build_real,
        _generated_batch_off_reference,
        _requires_train_extra,
    )

    _requires_train_extra()
    trainer = _build_real(tmp_path, monkeypatch, "fipo", fipo_alpha=2.0, fipo_clip_low=0.5).trainer
    assert trainer.args.num_iterations == 2
    assert trainer._soup_fipo_config == FIPOConfig(alpha=2.0, clip_low=0.5)
    inputs = _generated_batch_off_reference(trainer)
    assert inputs.get("old_per_token_logps") is not None
    loss = trainer._compute_loss(trainer.model, inputs)
    assert torch.isfinite(loss)
    loss.backward()
    assert not trainer._soup_fallback_warned
    assert trainer._metrics["train"]["fipo_weight_std"][-1] > 0
