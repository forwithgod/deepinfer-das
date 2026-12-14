# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Per-token x per-channel FP8 (w8a8) GEMM on HCU."""

from __future__ import annotations

import torch
from lightop import quant as _lightop_quant


def per_token_cast(x: torch.Tensor, out: torch.Tensor | None = None, out_sf: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize the last dim to E4M3 with one FP32 scale per row; returns (x_fp8 [M, K], sf [M, 1])."""
    assert x.dim() == 2 and x.stride(-1) == 1, f"{x.shape=}, {x.stride()=}"
    return _lightop_quant.per_token_quant_fp8(x, dtype=torch.float8_e4m3fn, out_q=out, out_scale=out_sf)


def fp8_gemm_nt(
    x: tuple[torch.Tensor, torch.Tensor],
    w: tuple[torch.Tensor, torch.Tensor],
    out: torch.Tensor,
    out_acc: torch.Tensor | None = None,
) -> torch.Tensor:
    """out = (x_fp8 * x_sf) @ (w_fp8 * w_sf).T [+ out_acc].

    x: ([M, K] E4M3, [M] or [M, 1] FP32); w: ([N, K] E4M3, [N] or [N, 1] FP32); out: [M, N] BF16, may be a strided view.
    """
    (a, a_sf), (b, b_sf) = x, w
    m, k = a.shape
    n = b.shape[0]
    assert b.shape[1] == k and out.shape == (m, n), f"{a.shape=}, {b.shape=}, {out.shape=}"
    result = torch._scaled_mm(
        a,
        b.t(),
        scale_a=a_sf.reshape(m, 1).float(),
        scale_b=b_sf.reshape(1, n).float(),
        out_dtype=out.dtype,
    )
    if out_acc is not None:
        result = result + out_acc
    out.copy_(result)
    return out
