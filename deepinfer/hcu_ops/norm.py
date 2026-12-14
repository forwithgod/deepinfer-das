# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""RMSNorm with optional fused residual add for HCU in Triton (the TileLang norm kernel cannot be lowered there yet)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _rms_norm_kernel(
    x_ptr,
    residual_ptr,
    weight_ptr,
    out_ptr,
    summed_ptr,
    stride_x,
    stride_residual,
    stride_out,
    stride_summed,
    hidden,
    eps,
    out_scale,
    HAS_RESIDUAL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < hidden
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0)
    if HAS_RESIDUAL:
        # The sum is rounded to the input dtype first, like the reference's `x + residual`.
        x = x + tl.load(residual_ptr + row * stride_residual + cols, mask=mask, other=0.0)
        tl.store(summed_ptr + row * stride_summed + cols, x, mask=mask)
    x32 = x.to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x32 * x32, axis=0) / hidden + eps)
    weight = tl.load(weight_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + row * stride_out + cols, (x32 * rstd * (weight * out_scale)).to(out_ptr.dtype.element_ty), mask=mask)


def _rows(t: torch.Tensor) -> torch.Tensor:
    """[..., hidden] as a 2-D view; the last dim must be contiguous."""
    assert t.stride(-1) == 1, f"{t.stride()=}"
    return t.reshape(-1, t.shape[-1])


def rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    residual: torch.Tensor | None,
    eps: float,
    out: torch.Tensor | None = None,
    out_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """y = s * rsqrt(mean(s^2) + eps) * (weight * out_scale) with s = x [+ residual]; returns (y, s if residual)."""
    hidden = x.shape[-1]
    if weight is None:
        weight = torch.ones(hidden, dtype=x.dtype, device=x.device)
    out = torch.empty_like(x) if out is None else out
    summed = torch.empty_like(x) if residual is not None else None
    x2, out2 = _rows(x), _rows(out)
    residual2 = _rows(residual) if residual is not None else x2
    summed2 = _rows(summed) if summed is not None else out2
    # reshape may have copied a non-viewable output; keep writes on the caller's tensor.
    assert out2.data_ptr() == out.data_ptr() and (summed is None or summed2.data_ptr() == summed.data_ptr())
    if x2.shape[0]:
        _rms_norm_kernel[(x2.shape[0],)](
            x2,
            residual2,
            weight,
            out2,
            summed2,
            x2.stride(0),
            residual2.stride(0),
            out2.stride(0),
            summed2.stride(0),
            hidden,
            eps,
            out_scale,
            HAS_RESIDUAL=residual is not None,
            BLOCK=triton.next_power_of_2(hidden),
        )
    return out, summed
