"""Future-KL Influenced Policy Optimization (arXiv:2603.19835).

The rollout policy supplies the signed shifts used for credit assignment.
The optional KL penalty against a frozen reference is a separate loss term.
"""

from __future__ import annotations

import math
from contextlib import nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from soup_cli.utils.numeric import float_with_overflow_check

if TYPE_CHECKING:
    from soup_cli.config.schema import TrainingConfig

DEFAULT_FIPO_DECAY_GAMMA = 2.0 ** (-1.0 / 32.0)
VALID_FIPO_KL_ESTIMATORS = frozenset({"k1", "k2", "k3"})


def validate_fipo_kl_estimator(value: object) -> str:
    """Return the canonical estimator name."""
    if not isinstance(value, str) or value.lower() not in VALID_FIPO_KL_ESTIMATORS:
        raise ValueError("fipo_kl_estimator must be k1, k2 or k3")
    return value.lower()


def _finite(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        raise ValueError(f"{name} must be a finite number")
    number = float_with_overflow_check(value, name)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _validate_scan(decay_gamma: float, chunk_size: int, include_current: bool) -> None:
    if not 0 <= _finite("decay_gamma", decay_gamma) <= 1:
        raise ValueError("decay_gamma must be in [0, 1]")
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    _finite("chunk_size", chunk_size)
    if not isinstance(include_current, bool):
        raise ValueError("include_current must be a bool")


@dataclass(frozen=True)
class FIPOConfig:
    """Resolved settings for the FIPO kernel, including its standalone defaults."""

    decay_gamma: float = DEFAULT_FIPO_DECAY_GAMMA
    alpha: float = 1.0
    kl_estimator: str = "k1"
    clip_low: float = 1.0
    clip_high: float = 1.2
    max_future_kl: float = 20.0
    safety_threshold: float = 10.0
    safety_min_weight: float = 0.8
    chunk_size: int = 128
    include_current: bool = False
    clip_eps_low: float = 0.2
    clip_eps_high: float = 0.28
    dual_clip: float | None = None

    def __post_init__(self) -> None:
        _validate_scan(self.decay_gamma, self.chunk_size, self.include_current)
        object.__setattr__(self, "kl_estimator", validate_fipo_kl_estimator(self.kl_estimator))
        if _finite("alpha", self.alpha) < 0:
            raise ValueError("alpha must be non-negative")
        for name in ("clip_low", "clip_high", "max_future_kl", "safety_threshold"):
            if _finite(name, getattr(self, name)) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.clip_low > self.clip_high:
            raise ValueError("fipo_clip_low must be <= fipo_clip_high")
        for name in ("safety_min_weight", "clip_eps_low", "clip_eps_high"):
            if not 0 < _finite(name, getattr(self, name)) <= 1:
                raise ValueError(f"{name} must be in (0, 1]")
        if self.dual_clip is not None and _finite("dual_clip", self.dual_clip) <= 1:
            raise ValueError("dual_clip must be greater than 1")


def build_fipo_config_from_training_config(tcfg: TrainingConfig) -> FIPOConfig:
    """Apply only explicit overrides so zero and False retain their meaning."""
    overrides: dict[str, Any] = {
        "decay_gamma": tcfg.fipo_decay_gamma,
        "alpha": tcfg.fipo_alpha,
        "kl_estimator": tcfg.fipo_kl_estimator,
        "clip_low": tcfg.fipo_clip_low,
        "clip_high": tcfg.fipo_clip_high,
        "max_future_kl": tcfg.fipo_max_future_kl,
        "safety_threshold": tcfg.fipo_safety_threshold,
        "safety_min_weight": tcfg.fipo_safety_min_weight,
        "chunk_size": tcfg.fipo_chunk_size,
        "include_current": tcfg.fipo_include_current,
        "clip_eps_low": tcfg.fipo_clip_eps_low,
        "clip_eps_high": tcfg.fipo_clip_eps_high,
        "dual_clip": tcfg.fipo_dual_clip,
    }
    return FIPOConfig(**{key: value for key, value in overrides.items() if value is not None})


def compute_token_kl(logp_new: Any, logp_old: Any, estimator: str = "k1") -> Any:
    """Estimate token shifts in at least fp32. k1 is signed (Eq. 3)."""
    import torch

    if logp_new.shape != logp_old.shape:
        raise ValueError("logp_new and logp_old must have the same shape")
    estimator = validate_fipo_kl_estimator(estimator)
    dtype = torch.promote_types(logp_new.dtype, torch.float32)
    limit = torch.finfo(dtype).max
    delta = (logp_new.to(dtype) - logp_old.to(dtype)).clamp(-limit, limit)
    if estimator == "k1":
        return delta
    if estimator == "k2":
        limit = math.sqrt(torch.finfo(dtype).max) * 0.5
        return 0.5 * delta.clamp(-limit, limit).square()

    # Schulman's k3 for KL(old || new) under rollout samples. Near zero even
    # expm1(x) can round to x in fp32. Use the series there to retain x²/2.
    delta = delta.clamp_max(math.log(torch.finfo(dtype).max) * 0.5)
    small = delta.abs() < 1e-3
    x = torch.where(small, delta, 0.0)
    series = x.square() * (0.5 + x * (1 / 6 + x * (1 / 24 + x / 120)))
    return torch.where(small, series, torch.expm1(delta) - delta)


def compute_future_kl_chunked(
    token_kl: Any,
    *,
    decay_gamma: float,
    chunk_size: int = 128,
    valid_mask: Any = None,
    include_current: bool = False,
) -> Any:
    """Discounted suffixes of [L] or [B, L] in O(B L C) time for chunk size C.

    A gap consumes distance but contributes nothing. The carry is the inclusive
    discounted sum starting at the first position to the right of this chunk.
    """
    import torch

    _validate_scan(decay_gamma, chunk_size, include_current)
    if token_kl.ndim not in (1, 2):
        raise ValueError("token_kl must have shape [L] or [B, L]")
    dtype = torch.promote_types(token_kl.dtype, torch.float32)
    values = token_kl.to(dtype)
    if valid_mask is not None:
        if valid_mask.shape != values.shape:
            raise ValueError("valid_mask must match the token_kl shape")
        valid_mask = valid_mask.bool()
        values = torch.where(valid_mask, values, 0.0)

    length = values.size(-1)
    if length <= 1 or decay_gamma == 0:
        return values if include_current else torch.zeros_like(values)
    # Bound the entire suffix, including the carry. Scale whole rows together
    # so opposite shifts can still cancel. Ordinary rows have scale exactly 1.
    limit = torch.finfo(dtype).max
    scale = (values.abs().amax(dim=-1, keepdim=True) / (limit / (2 * length))).clamp_min(1)
    values = values / scale
    if decay_gamma == 1:
        result = values.flip(-1).cumsum(-1).flip(-1)
        if not include_current:
            result = torch.cat((result[..., 1:], torch.zeros_like(values[..., :1])), dim=-1)
    else:
        width = min(chunk_size, length)
        steps = torch.arange(width, device=values.device, dtype=dtype)
        distance = steps[:, None] - steps[None, :]
        log_gamma = math.log2(decay_gamma)
        decay = torch.exp2(distance.clamp_min(0) * log_gamma)
        decay.masked_fill_(distance < (0 if include_current else 1), 0)
        carry_scale = torch.exp2((width - steps) * log_gamma)
        result = torch.empty_like(values)
        carry = torch.zeros_like(values[..., :1])
        # AMP would otherwise downcast the matrix product, even for fp32 inputs.
        device = values.device.type
        with (
            torch.autocast(device_type=device, enabled=False)
            if torch.amp.autocast_mode.is_autocast_available(device)
            else nullcontext()
        ):
            for end in range(length, 0, -width):
                start = max(0, end - width)
                size = end - start
                block = values[..., start:end]
                local = block @ decay[:size, :size] + carry * carry_scale[-size:]
                result[..., start:end] = local
                carry = local[..., :1] if include_current else local[..., :1] + block[..., :1]

    result = (result * scale).clamp(-limit, limit)
    return result if valid_mask is None else torch.where(valid_mask, result, 0.0)


@dataclass(frozen=True)
class FIPOWeightOutput:
    """Detached [B, L] policy weights, accumulated shifts and batch statistics."""

    weights: Any
    future_kl: Any
    metrics: dict[str, float]


def _weight_metrics(
    weights: Any, future_kl: Any, valid: Any, unsafe: Any, clipped: Any
) -> dict[str, float]:
    """Population statistics. Ordinary clipping excludes safety overrides."""
    import torch

    count = valid.sum().clamp_min(1)
    masked = torch.where(valid, weights, 0.0)
    # Sum first for ordinary inputs. A finite suffix can still overflow a batch sum.
    limit = torch.finfo(weights.dtype).max
    future_mean = future_kl.sum() / count
    future_mean = torch.where(
        torch.isfinite(future_mean), future_mean, (future_kl / count).sum().clamp(-limit, limit)
    )
    # Rescale only if large custom weights could overflow a sum of squares.
    scale = weights.new_ones(())
    if masked.numel():
        scale = (masked.max() / math.sqrt(limit / (2 * masked.numel()))).clamp_min(1)
        masked = masked / scale
    mean = masked.sum() / count
    variance = torch.where(valid, (masked - mean).square(), 0.0).sum() / count
    # E[w]^2 / E[w^2], with the empty batch assigned neutral ESS.
    second = masked.square().sum() / count
    ess = torch.where(second > 0, mean.square() / second, 1.0).clamp_max(1.0)
    safety_fraction = unsafe.sum().to(weights.dtype) / count
    metrics = {
        "fipo_future_kl_mean": future_mean,
        "fipo_weight_mean": (mean * scale).clamp_max(limit),
        "fipo_weight_std": (variance.sqrt() * scale).clamp_max(limit),
        "fipo_weight_clip_frac": (valid & ~unsafe & clipped).sum().to(weights.dtype) / count,
        "fipo_safety_clamp_frac": safety_fraction,
        "fipo_outlier_mask_frac": safety_fraction,
        "fipo_ess_ratio": ess,
    }
    # Transfer all diagnostics together to avoid synchronizing once per scalar.
    return dict(zip(metrics, torch.stack(list(metrics.values())).tolist(), strict=True))


def _advantages_2d(advantages: Any, logp: Any) -> Any:
    if logp.ndim != 2:
        raise ValueError("FIPO log probabilities must have shape [B, L]")
    if advantages.ndim == 1:
        advantages = advantages.unsqueeze(-1)
    if advantages.shape not in (logp.shape, (logp.size(0), 1)):
        raise ValueError("advantages must have shape [B], [B, 1] or [B, L]")
    return advantages.expand_as(logp)


def compute_fipo_weights(
    logp_new: Any,
    logp_old: Any,
    advantages: Any,
    *,
    completion_mask: Any = None,
    config: FIPOConfig | None = None,
) -> FIPOWeightOutput:
    """Assign future influence without a gradient path into later tokens."""
    import torch

    with torch.no_grad():
        cfg = FIPOConfig() if config is None else config
        if not isinstance(cfg, FIPOConfig):
            raise TypeError("config must be a FIPOConfig")
        adv = _advantages_2d(advantages, logp_new)
        if completion_mask is None:
            valid = torch.ones_like(logp_new, dtype=torch.bool)
        elif completion_mask.shape != logp_new.shape:
            raise ValueError("completion_mask must match the logp_new shape")
        else:
            valid = completion_mask.bool()

        new, old = logp_new.detach(), logp_old.detach()
        if new.shape != old.shape:
            raise ValueError("logp_new and logp_old must have the same shape")
        if completion_mask is not None:
            new = torch.where(valid, new, 0.0)
            old = torch.where(valid, old, 0.0)
            adv = torch.where(valid, adv, 0.0)
        token_kl = compute_token_kl(new, old, cfg.kl_estimator)
        dtype = token_kl.dtype
        delta = token_kl if cfg.kl_estimator == "k1" else new.to(dtype) - old.to(dtype)
        unsafe = valid & (adv < 0) & (delta > math.log(cfg.safety_threshold))
        # Eq. 5 removes contributions from outliers. They still receive a
        # suffix from safe tokens and participate in the policy objective.
        future = compute_future_kl_chunked(
            torch.where(valid & ~unsafe, token_kl, 0.0),
            decay_gamma=cfg.decay_gamma,
            chunk_size=cfg.chunk_size,
            valid_mask=valid,
            include_current=cfg.include_current,
        )
        ceiling = min(
            cfg.max_future_kl,
            0.5 * math.log(torch.finfo(new.dtype).max),
            0.5 * math.log(torch.finfo(dtype).max),
        )
        if cfg.alpha == 0:
            raw = clipped = torch.ones_like(future)
        else:
            alpha = min(cfg.alpha, torch.finfo(dtype).max)
            raw = torch.exp((alpha * future).clamp(-ceiling, ceiling))
            limit = torch.finfo(new.dtype).max
            clipped = raw.clamp(min(cfg.clip_low, limit), min(cfg.clip_high, limit))
        # Eq. 6 must see the raw value, even when the normal floor is 1.
        safe = raw.clamp(cfg.safety_min_weight, 1.0)
        weights = torch.where(unsafe, safe, clipped)
        weights = torch.where(valid, weights, 1.0)
        metrics = _weight_metrics(weights, future, valid, unsafe, raw != clipped)
        return FIPOWeightOutput(weights.to(new.dtype), future, metrics)


def compute_fipo_loss(
    logp_new: Any,
    logp_old: Any,
    advantages: Any,
    *,
    beta: float = 0.0,
    completion_mask: Any = None,
    reference_logp: Any = None,
    config: FIPOConfig | None = None,
    return_metrics: bool = False,
) -> Any | tuple[Any, dict[str, float]]:
    """FIPO clipped policy surrogate with an optional TRL reference penalty."""
    import torch

    from soup_cli.utils.grpo_variants import _masked_mean, _per_token_kl, _validate_beta, _with_kl

    beta_f = _validate_beta(beta)
    cfg = FIPOConfig() if config is None else config
    out = compute_fipo_weights(
        logp_new, logp_old, advantages, completion_mask=completion_mask, config=cfg
    )
    mask = completion_mask.bool() if completion_mask is not None else None
    adv = _advantages_2d(advantages.detach(), logp_new)
    # Promote before multiplication so even 60000 * 1.2 is representable.
    # Keep unit weights in the original precision for exact DAPO parity.
    weights = out.weights
    if cfg.alpha != 0 and weights.dtype == torch.float16:
        weights = weights.float()
    weighted_adv = adv * weights
    if mask is not None:
        weighted_adv = torch.where(mask, weighted_adv, 0.0)
    # Reserve headroom for the clipped ratio (at most 2) in both the
    # surrogate and the gradient that flows back to the policy dtype.
    cap = min(torch.finfo(weighted_adv.dtype).max, torch.finfo(logp_new.dtype).max) / 2
    weighted_adv = weighted_adv.clamp(-cap, cap)
    kl = (
        _per_token_kl("fipo", beta_f, logp_new, reference_logp, mask=mask)
        if beta_f > 0 else None
    )
    # #1609: reserve headroom for the product as well as the exponential.
    max_log_ratio = math.log(torch.finfo(logp_new.dtype).max) - 1.0
    adv_scale = weighted_adv.abs().clamp_min(1.0)
    # The cap above makes ratios up to 1.5 safe even at the largest
    # advantage. Avoid flattening the policy gradient at ratio 1.
    bound = (max_log_ratio - adv_scale.log()).clamp_min(math.log(1.5))
    log_ratio = logp_new - logp_old.detach()
    if mask is not None:
        log_ratio = torch.where(mask, log_ratio, 0.0)
    ratio = torch.exp(torch.clamp_max(log_ratio, bound))
    clipped = ratio.clamp(1.0 - cfg.clip_eps_low, 1.0 + cfg.clip_eps_high)
    objective = torch.min(ratio * weighted_adv, clipped * weighted_adv)
    if cfg.dual_clip is not None:
        # Bound the dual product separately so a large multiplier cannot
        # tighten the importance ratio for positive or small-ratio tokens.
        limit = torch.finfo(weighted_adv.dtype).max
        factor = min(cfg.dual_clip, limit)
        # Half the dtype limit leaves rounding headroom and still exceeds
        # the maximum ratio product (limit / e).
        dual = weighted_adv.clamp(min=-(limit / 2) / factor, max=0) * factor
        objective = torch.where(weighted_adv < 0, torch.maximum(objective, dual), objective)
    token_loss = _with_kl(-objective, kl, beta_f)
    loss = _masked_mean(token_loss, completion_mask, overflow_safe=True)
    return (loss, out.metrics) if return_metrics else loss
