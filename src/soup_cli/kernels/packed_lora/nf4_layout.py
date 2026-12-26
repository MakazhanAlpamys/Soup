# SPDX-License-Identifier: Apache-2.0
# Written for Soup (new layout guard for #842), not ported from the challenge.
"""Shape and quant-state layout required by the fused NF4 kernel (#3455).

Kept separate from the Triton module so the refusal boundary can be tested on
a CPU-only host, where Triton is not installed.
"""

from __future__ import annotations

import torch

BLOCK_K = 64
#: The kernels step through the input with dense row-major strides and use
#: ``tl.dot``, which accepts half precision and float32, not integer types.
_INPUT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def validate_supported(packed, quant_state) -> None:
    """Refuse a shape or quant state the kernel cannot decode (#3455).

    The kernel assumes an aligned NF4 layout: both dimensions are multiples of
    BLOCK_K (64, the NF4 blocksize), the state is nested double quant with
    state2 blocksize 256, the first-level absmax holds one code per 64 weights,
    the second-level absmax is indexed in groups of 256 blocks, and the offset
    is the single scalar bitsandbytes stores. An unsupported layout is refused
    before any launch rather than reading out of bounds in the kernel.
    """
    shape = quant_state.shape
    if len(shape) != 2:
        raise ValueError(f"fused NF4 expects a 2-D shape, got {shape}")
    n, k = int(shape[0]), int(shape[1])
    if n % BLOCK_K or k % BLOCK_K:
        raise ValueError(f"fused NF4 needs dimensions divisible by {BLOCK_K}: {n}x{k}")
    if int(quant_state.blocksize) != BLOCK_K:
        raise ValueError(f"fused NF4 needs blocksize {BLOCK_K}, got {quant_state.blocksize}")
    if quant_state.quant_type != "nf4":
        raise ValueError(f"fused NF4 needs quant_type nf4, got {quant_state.quant_type}")
    if not quant_state.nested or int(quant_state.state2.blocksize) != 256:
        raise ValueError("fused NF4 needs nested double quant with state2 blocksize 256")
    if packed.numel() != n * k // 2:
        raise ValueError(f"packed weight has {packed.numel()} bytes, expected {n * k // 2}")
    if quant_state.absmax.numel() != n * k // BLOCK_K:
        raise ValueError("absmax must hold one code per 64 weights")
    if quant_state.absmax.dtype != torch.uint8:
        raise ValueError("absmax codes must be uint8")
    # The kernel reads group = block // 256, so a partial last group is still
    # read and must have a state2 value. Rounding DOWN would both refuse the
    # correct state and allow a short one to be read out of bounds (#3455).
    n_groups = (quant_state.absmax.numel() + 255) // 256
    if quant_state.state2.absmax.numel() != n_groups:
        raise ValueError(
            f"state2 absmax must hold ceil({quant_state.absmax.numel()}/256) = "
            f"{n_groups} values, got {quant_state.state2.absmax.numel()}"
        )
    if quant_state.offset.numel() != 1:
        raise ValueError("bitsandbytes stores one scalar offset per weight")


def validate_input(tensor, width: int, name: str) -> None:
    """Refuse an input the dense row-major kernels cannot read (#3455).

    Both launches index ``x``/``grad_out`` as ``[M, width]`` contiguous rows:
    a 3-D tensor, a transposed view, a wrong width or a non-floating dtype
    would read unrelated memory instead of failing at the launch.
    """
    if tensor.dim() != 2:
        raise ValueError(f"{name} must be 2-D, got {tensor.dim()} dimensions")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    if int(tensor.shape[1]) != int(width):
        raise ValueError(f"{name} width must be {width}, got {tensor.shape[1]}")
    if tensor.dtype not in _INPUT_DTYPES:
        raise ValueError(f"{name} dtype must be fp16/bf16/fp32, got {tensor.dtype}")
