# SPDX-License-Identifier: Apache-2.0
#
# Written for Soup.
"""The arithmetic of the int8 gate / up forward (``int8_backward: auto_forward``), in plain torch.

``z = x @ W.T`` is the sum of two products: the :data:`COLUMNS` input columns with the largest mean
``|x|`` of the first batch in the compute dtype, and every other column as an int8 GEMM with one
scale per row of ``x`` and one per row of ``W``. A few columns carry most of a row's range; without
them in the compute dtype the held-out loss moved by about 0.3 %, with 16 of them by up to 0.25 %,
with 64 by at most 0.04 %. The down projection is not run this way: its input has no few such
columns, and its int8 product moved the loss by more than 1 %.

``triton/int8fwd.py`` is the GPU version; the functions here are what it is compared with.
"""

from __future__ import annotations

from typing import Optional

import torch

#: Input columns multiplied exactly. A constant, not a setting; a power of two (a kernel needs it).
COLUMNS = 64
#: Fewer input columns than this and the exact columns are most of the matrix.
MIN_HIDDEN = 2 * COLUMNS
#: Below this hidden size the mode was not measured to be faster end to end.
NOTICE_BELOW = 1536


def exact_columns(x: torch.Tensor) -> torch.Tensor:
    """The indices, ascending, of the columns of ``x`` [rows, n] with the largest mean ``|x|``."""
    mean = x.abs().float().mean(0)
    return mean.argsort(descending=True)[:COLUMNS].sort().values


def keep_mask(top: torch.Tensor, n_in: int) -> torch.Tensor:
    """fp32 [n_in]: 0 for the exact columns, 1 for the rest."""
    keep = torch.ones(n_in, device=top.device)
    keep[top] = 0.0
    return keep


def row_scales(weight: torch.Tensor) -> torch.Tensor:
    """fp32 [n_out]: the int8 step of every row of ``weight`` [n_out, n_in]."""
    top = torch.cat([part.abs().float().amax(1) for part in weight.split(1024)])
    return top.clamp_min(1e-12) / 127.0


def quantize_weight(weight: torch.Tensor, scale: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    """int8 [n_out, n_in], round half to even, zero in the exact columns."""
    parts = []  # in slices: the fp32 copy of a whole gate weight is hundreds of MiB
    for part, step in zip(weight.split(1024), scale.split(1024)):
        scaled = part.float() * (1.0 / step)[:, None] * keep
        parts.append(scaled.round().clamp(-127, 127).to(torch.int8))
    return torch.cat(parts)


def quantize_input(x: torch.Tensor, keep: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(int8 [rows, n], fp32 [rows] scale) of ``x`` without its exact columns."""
    kept = x.float() * keep
    scale = kept.abs().amax(1).clamp_min(1e-12) / 127.0
    return (kept / scale[:, None]).round().to(torch.int8), scale


def reference_product(x: torch.Tensor, weight: torch.Tensor, top: torch.Tensor) -> torch.Tensor:
    """``x @ weight.T`` as the GPU path computes it, in the dtype of ``weight``."""
    keep = keep_mask(top, x.shape[1])
    scale = row_scales(weight)
    x8, x_scale = quantize_input(x, keep)
    w8 = quantize_weight(weight, scale, keep)
    acc = x8.double() @ w8.double().t()  # exact: |acc| < 2**31
    out = acc.float() * (x_scale[:, None] * scale[None, :])
    exact = x[:, top].to(weight.dtype) @ weight[:, top].t()
    return (out + exact.float()).to(weight.dtype)


def problem(int8_on: bool, tokens: int, hidden: int) -> Optional[str]:
    """Why ``auto_forward`` cannot run here, or ``None``."""
    name = "training.packed_lora.int8_backward: auto_forward"
    if tokens <= 16:
        return f"{name} needs more than 16 tokens per step; this run has {tokens}."
    if hidden < MIN_HIDDEN:
        return f"{name} needs a hidden size of at least {MIN_HIDDEN}; this model has {hidden}."
    if not int8_on:
        return (f"{name} needs the int8 backward, and its start-up gradient check did not pass; "
                f"use int8_backward: auto.")
    return None


def width_notice(hidden: int) -> Optional[str]:
    """One line for a model narrower than the mode was measured to pay on."""
    if hidden >= NOTICE_BELOW:
        return None
    return (f"int8 forward was not measured to be faster than the default below a hidden size of "
            f"{NOTICE_BELOW}; this model has {hidden} (int8_backward: auto is the default)")
