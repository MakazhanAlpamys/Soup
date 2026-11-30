"""Proposed internal Torch objective for v1 teacher-expert capture rows.

This numerical slice neither loads a model nor authorizes a cache for training.
Its caller must verify publication, identities and teacher-process exit first.
No task, CLI, default loss weights or default top-k are introduced here.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from soup_cli.autodistill.contract import CaptureToken


@dataclass(frozen=True)
class CapturedTokenLoss:
    """Token means; weight microbatch means by their counts when accumulating."""

    total: Any
    ce: Any
    kd: Any
    token_count: int


@dataclass(frozen=True)
class _PackedCaptureBatch:
    """Internal tensor-packed capture rows for vectorized chunk slicing."""

    target_ids: Any
    temperatures: Any
    selected_ids: Any
    teacher_log_probs: Any
    teacher_probs: Any
    selected_mask: Any | None
    tail_mass: Any | None
    log_tail_mass: Any | None
    tail_mask: Any | None

    def slice(self, start: int, stop: int) -> _PackedCaptureBatch:
        """Return a zero-copy tensor slice covering ``[start:stop]``."""
        row_slice = slice(start, stop)
        tail_mass = self.tail_mass[row_slice] if self.tail_mass is not None else None
        log_tail_mass = self.log_tail_mass[row_slice] if self.log_tail_mass is not None else None
        tail_mask = self.tail_mask[row_slice] if self.tail_mask is not None else None
        if tail_mask is not None:
            if not bool(tail_mask.any()):
                tail_mass = None
                log_tail_mass = None
                tail_mask = None
            elif bool(tail_mask.all()):
                tail_mask = None
        return _PackedCaptureBatch(
            target_ids=self.target_ids[row_slice],
            temperatures=self.temperatures[row_slice],
            selected_ids=self.selected_ids[row_slice],
            teacher_log_probs=self.teacher_log_probs[row_slice],
            teacher_probs=self.teacher_probs[row_slice],
            selected_mask=self.selected_mask[row_slice] if self.selected_mask is not None else None,
            tail_mass=tail_mass,
            log_tail_mass=log_tail_mass,
            tail_mask=tail_mask,
        )


def _weight(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite non-negative number")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite non-negative number")
    return float(value)


def _validate_capture_rows(
    rows: Sequence[CaptureToken],
    *,
    expected_vocab_size: int | None,
) -> tuple[tuple[CaptureToken, ...], int]:
    if not rows:
        raise ValueError("captures must contain at least one CaptureToken")
    resolved_vocab_size = expected_vocab_size
    validated: list[CaptureToken] = []
    for row in rows:
        if not isinstance(row, CaptureToken):
            raise TypeError("captures must contain CaptureToken instances")
        # Preserve the immutable artifact contract when an in-process copy reaches this boundary.
        row = CaptureToken.model_validate(row.model_dump(by_alias=True), strict=True)
        if row.trajectory_kind != "teacher_expert":
            raise ValueError("this objective accepts teacher_expert captures only")
        if resolved_vocab_size is None:
            resolved_vocab_size = row.vocab_size
        elif row.vocab_size != resolved_vocab_size:
            raise ValueError("student vocabulary does not match the capture")
        if len(row.selected_token_ids) == row.vocab_size and row.tail_mass != 0:
            raise ValueError("full-vocabulary capture must have zero tail mass")
        validated.append(row)
    assert resolved_vocab_size is not None
    return tuple(validated), resolved_vocab_size


def _pack_capture_rows(
    rows: tuple[CaptureToken, ...],
    *,
    vocab_size: int,
    device: Any,
    dtype: Any,
) -> _PackedCaptureBatch:
    import torch

    target_ids = torch.tensor(
        [row.target_token_id for row in rows], dtype=torch.long, device=device,
    )
    temperatures = torch.tensor(
        [row.temperature for row in rows], dtype=dtype, device=device,
    )
    lengths = [len(row.selected_token_ids) for row in rows]
    max_selected = max(lengths)
    min_selected = min(lengths)

    if min_selected == max_selected:
        selected_ids = torch.tensor(
            [row.selected_token_ids for row in rows], dtype=torch.long, device=device,
        )
        teacher_log_probs = torch.tensor(
            [row.teacher_log_probabilities for row in rows], dtype=dtype, device=device,
        )
        selected_mask = None
        teacher_probs = teacher_log_probs.exp()
    else:
        padded_ids: list[list[int]] = []
        padded_log_probs: list[list[float]] = []
        mask_rows: list[list[bool]] = []
        for row, selected_count in zip(rows, lengths):
            pad_len = max_selected - selected_count
            if pad_len == 0:
                padded_ids.append(list(row.selected_token_ids))
                padded_log_probs.append(list(row.teacher_log_probabilities))
                mask_rows.append([True] * max_selected)
            else:
                # Pad with an already-selected id so omitted scatter stays exact.
                pad_id = row.selected_token_ids[0]
                padded_ids.append(list(row.selected_token_ids) + [pad_id] * pad_len)
                padded_log_probs.append(list(row.teacher_log_probabilities) + [0.0] * pad_len)
                mask_rows.append([True] * selected_count + [False] * pad_len)
        selected_ids = torch.tensor(padded_ids, dtype=torch.long, device=device)
        teacher_log_probs = torch.tensor(padded_log_probs, dtype=dtype, device=device)
        selected_mask = torch.tensor(mask_rows, dtype=torch.bool, device=device)
        teacher_probs = teacher_log_probs.exp() * selected_mask

    tail_flags = [
        selected_count < vocab_size and row.tail_mass > 0.0
        for row, selected_count in zip(rows, lengths)
    ]
    any_tail = any(tail_flags)
    if any_tail:
        tail_mass = torch.tensor(
            [row.tail_mass for row in rows], dtype=dtype, device=device,
        )
        log_tail_mass = torch.tensor(
            [math.log(row.tail_mass) if has_tail else 0.0
             for row, has_tail in zip(rows, tail_flags)],
            dtype=dtype, device=device,
        )
        tail_mask = (
            None if all(tail_flags) else torch.tensor(tail_flags, dtype=torch.bool, device=device)
        )
    else:
        tail_mass = None
        log_tail_mass = None
        tail_mask = None

    return _PackedCaptureBatch(
        target_ids=target_ids,
        temperatures=temperatures,
        selected_ids=selected_ids,
        teacher_log_probs=teacher_log_probs,
        teacher_probs=teacher_probs,
        selected_mask=selected_mask,
        tail_mass=tail_mass,
        log_tail_mass=log_tail_mass,
        tail_mask=tail_mask,
    )


def _chunk_sums(
    logits: Any,
    target_ids: Any,
    temperatures: Any,
    selected_ids: Any,
    teacher_log_probs: Any,
    teacher_probs: Any,
    selected_mask: Any | None,
    tail_mass: Any | None,
    log_tail_mass: Any | None,
    tail_mask: Any | None,
) -> Any:
    import torch

    # Keep the double-precision oracle path, and promote fp16/bf16 probability
    # arithmetic to float32. These are logits for captured target positions only.
    values = logits if logits.dtype == torch.float64 else logits.float()
    work_dtype = values.dtype

    # Normalize after removing a common offset: subtracting a raw logit
    # from logsumexp(raw_logits) loses log-probabilities at large offsets.
    # This offset is constant for differentiation; the objective is shift invariant.
    centered = values - values.detach().amax(dim=-1, keepdim=True)
    target_logits = centered.gather(1, target_ids.unsqueeze(1)).squeeze(1)
    ce_sum = (torch.logsumexp(centered, dim=-1) - target_logits).sum()

    scaled = centered / temperatures.to(dtype=work_dtype).unsqueeze(1)
    log_normalizer = torch.logsumexp(scaled, dim=-1)
    log_q = scaled.gather(1, selected_ids) - log_normalizer.unsqueeze(1)
    if selected_mask is not None:
        log_q = torch.where(selected_mask, log_q, 0.0)
    log_p = teacher_log_probs.to(dtype=work_dtype)
    probs = teacher_probs.to(dtype=work_dtype)
    kd_terms = (probs * (log_p - log_q)).sum(dim=-1)

    if tail_mass is not None and log_tail_mass is not None:
        # Subtracting sum(q_selected) from one rounds to zero when the
        # student is confident. Direct logsumexp over omitted logits keeps
        # a finite tail and its gradient even at extreme finite logits.
        if tail_mask is None:
            omitted = scaled.scatter(1, selected_ids, float("-inf"))
            log_q_tail = torch.logsumexp(omitted, dim=-1) - log_normalizer
            kd_terms = kd_terms + tail_mass.to(dtype=work_dtype) * (
                log_tail_mass.to(dtype=work_dtype) - log_q_tail
            )
        else:
            tail_indices = tail_mask.nonzero(as_tuple=True)[0]
            omitted = scaled.index_select(0, tail_indices).scatter(
                1, selected_ids.index_select(0, tail_indices), float("-inf"),
            )
            log_q_tail = torch.logsumexp(omitted, dim=-1) - log_normalizer.index_select(
                0, tail_indices,
            )
            tail_kd = tail_mass.index_select(0, tail_indices).to(dtype=work_dtype) * (
                log_tail_mass.index_select(0, tail_indices).to(dtype=work_dtype) - log_q_tail
            )
            kd_terms = kd_terms.index_add(0, tail_indices, tail_kd)

    sums = torch.stack((ce_sum, kd_terms.sum()))
    if not bool(torch.isfinite(sums).all()):
        raise ValueError("objective is not finite at the working dtype and temperature")
    return sums


def captured_token_loss(
    student_logits: Any,
    captures: Sequence[CaptureToken],
    *,
    ce_weight: float,
    kd_weight: float,
    token_chunk_size: int,
    checkpoint_chunks: bool,
) -> CapturedTokenLoss:
    """Differentiate CE plus coarse-tail forward KL from frozen teacher rows.

    ``student_logits[n]`` must predict the next token after exactly the recorded
    ``captures[n].context_token_ids``. Prompt/pad/masked positions are absent.
    CE uses untempered logits; KD uses each capture's declared temperature with
    no implicit temperature-squared multiplier. Loss weights are explicit.

    The caller supplies student logits of shape [captured_tokens, vocabulary].
    With ``checkpoint_chunks=True``, chunking bounds the objective intermediates
    recomputed at once during backward. Without checkpointing, row intermediates
    are retained through backward. Student logits and model activations are
    already materialized. There is no dense teacher tensor.

    This is not a shard consumer or a training/resume controller: cache and
    process-isolation checks must precede the call. Student rollouts are refused.
    """
    import torch

    ce_weight = _weight(ce_weight, "ce_weight")
    kd_weight = _weight(kd_weight, "kd_weight")
    if ce_weight == kd_weight == 0:
        raise ValueError("at least one objective weight must be positive")
    if isinstance(token_chunk_size, bool) or not isinstance(token_chunk_size, int):
        raise TypeError("token_chunk_size must be a positive integer")
    if token_chunk_size <= 0:
        raise ValueError("token_chunk_size must be a positive integer")
    if not isinstance(checkpoint_chunks, bool):
        raise TypeError("checkpoint_chunks must be bool")
    if not isinstance(student_logits, torch.Tensor) or not student_logits.is_floating_point():
        raise TypeError("student_logits must be a floating-point tensor")
    if student_logits.ndim != 2 or min(student_logits.shape) <= 0:
        raise ValueError("student_logits must have non-empty [tokens, vocabulary] shape")
    if not bool(torch.isfinite(student_logits).all()):
        raise ValueError("student_logits must be finite")

    token_count, vocab_size = student_logits.shape
    work_dtype = torch.float64 if student_logits.dtype == torch.float64 else torch.float32

    rows = tuple(captures)
    if len(rows) != token_count:
        raise ValueError("one capture row is required per student logit position")
    validated_rows, resolved_vocab_size = _validate_capture_rows(
        rows, expected_vocab_size=vocab_size,
    )
    batch = _pack_capture_rows(
        validated_rows,
        vocab_size=resolved_vocab_size,
        device=student_logits.device,
        dtype=work_dtype,
    )

    sums = student_logits.new_zeros(2, dtype=work_dtype)
    for start in range(0, token_count, token_chunk_size):
        stop = min(token_count, start + token_chunk_size)
        chunk_logits = student_logits[start:stop]
        chunk_batch = batch.slice(start, stop)
        chunk_args = (
            chunk_logits,
            chunk_batch.target_ids,
            chunk_batch.temperatures,
            chunk_batch.selected_ids,
            chunk_batch.teacher_log_probs,
            chunk_batch.teacher_probs,
            chunk_batch.selected_mask,
            chunk_batch.tail_mass,
            chunk_batch.log_tail_mass,
            chunk_batch.tail_mask,
        )
        if checkpoint_chunks and student_logits.requires_grad:
            from torch.utils.checkpoint import checkpoint

            chunk = checkpoint(
                _chunk_sums,
                *chunk_args,
                use_reentrant=False,
                preserve_rng_state=False,
            )
        else:
            chunk = _chunk_sums(*chunk_args)
        sums = sums + chunk
    ce, kd = sums / token_count
    total = ce_weight * ce + kd_weight * kd
    if not bool(torch.isfinite(total)):
        raise ValueError("weighted objective is not finite at the working dtype")
    return CapturedTokenLoss(total=total, ce=ce, kd=kd, token_count=token_count)
