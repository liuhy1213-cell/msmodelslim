# -*- coding: UTF-8 -*-

"""Online Q/K rotations used by the IQuest-Q1 calibration attention."""

import math

import torch


def normalized_hadamard(x: torch.Tensor) -> torch.Tensor:
    """Apply an orthonormal Walsh-Hadamard transform on the last dimension.

    The transform is evaluated in FP32 and rounded only once, back to the input
    dtype.  IQuest-Q1 uses a 128-wide head, but accepting any power-of-two width
    keeps the primitive independently testable.
    """
    width = x.shape[-1]
    if width <= 0 or width & (width - 1):
        raise ValueError(f"Hadamard rotation requires a power-of-two width, got {width}")
    if not x.is_floating_point():
        raise TypeError(f"Hadamard rotation requires a floating tensor, got {x.dtype}")

    input_dtype = x.dtype
    result = x.to(torch.float32)
    stride = 1
    while stride < width:
        original_shape = result.shape
        pairs = result.reshape(*original_shape[:-1], -1, 2 * stride)
        left, right = pairs[..., :stride], pairs[..., stride:]
        result = torch.cat((left + right, left - right), dim=-1).reshape(original_shape)
        stride *= 2
    return (result * (1.0 / math.sqrt(width))).to(input_dtype)


def rotate_qk(x: torch.Tensor, mode: str) -> torch.Tensor:
    """Dispatch the optional online rotation without perturbing ``none``."""
    if mode == "none":
        return x
    if mode == "hadamard":
        return normalized_hadamard(x)
    raise ValueError(f"Unsupported IQuest Q/K rotation: {mode!r}")
