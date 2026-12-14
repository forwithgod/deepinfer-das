# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""sglang-style expert scatter + gather for the HCU MoE.

Scatter (DeepEP already reported counts aligned to `expert_alignment`):

    dest = atomic_add(cursor + expert, 1)   # grab the next padded slot of that expert
    out[dest] = recv_x[token]               # copy the row
    dest_index[token, slot] = dest          # remember it for the gather

The atomic only decides *which* padded slot a pair lands in, i.e. the row order
inside an expert block; GEMM is row-wise, so this cannot change any number.

Gather (this file): every token accumulates its topk contributions **in k order in
registers** and writes its output row once.  That is deterministic, unlike
`torch.index_add_`, whose atomic accumulation produces a different fp32 rounding
order on every run.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _ep_scatter_kernel(
    recv_x, sx0,
    recv_topk, st0, st1,
    recv_w, sw0, sw1,
    cursor,
    out, o0,
    row_w,
    m_idx,
    dest, d0, d1,
    num_tokens,
    TOPK: tl.constexpr, HIDDEN: tl.constexpr, HPAD: tl.constexpr,
):
    pid = tl.program_id(0)
    grid = tl.num_programs(0)
    offs = tl.arange(0, HPAD)
    mask = offs < HIDDEN
    for t in range(pid, num_tokens, grid):
        act = tl.load(recv_x + t * sx0 + offs, mask=mask)
        for k in range(TOPK):
            e = tl.load(recv_topk + t * st0 + k)
            if e >= 0:
                d = tl.atomic_add(cursor + e, 1)
                w = tl.load(recv_w + t * sw0 + k)
                tl.store(out + d * o0 + offs, act, mask=mask)
                tl.store(row_w + d, w)
                tl.store(m_idx + d, e)
                tl.store(dest + t * d0 + k, d)


def ep_scatter(
    recv_x: torch.Tensor,          # [T, H] bf16, token-major
    recv_topk: torch.Tensor,       # [T, K] int, -1 = not a local expert
    recv_w: torch.Tensor,          # [T, K] float32
    counts: torch.Tensor,          # [E] int32, aligned per expert
    num_rows: int,
):
    """Return (expanded [M,H], row_weights [M], m_indices [M], dest [T,K])."""
    tokens, hidden = recv_x.shape
    topk = recv_topk.shape[1]
    dev = recv_x.device

    cursor = torch.cumsum(counts, 0, dtype=torch.int32) - counts
    expanded = torch.empty((num_rows, hidden), dtype=recv_x.dtype, device=dev)
    row_w = torch.zeros((num_rows,), dtype=torch.float32, device=dev)
    m_idx = torch.full((num_rows,), -1, dtype=torch.int32, device=dev)
    dest = torch.full((tokens, topk), -1, dtype=torch.int32, device=dev)

    grid = min(tokens, 1024 * 8)
    _ep_scatter_kernel[(grid,)](
        recv_x, recv_x.stride(0),
        recv_topk, recv_topk.stride(0), recv_topk.stride(1),
        recv_w, recv_w.stride(0), recv_w.stride(1),
        cursor,
        expanded, expanded.stride(0),
        row_w,
        m_idx,
        dest, dest.stride(0), dest.stride(1),
        tokens,
        TOPK=topk, HIDDEN=hidden, HPAD=triton.next_power_of_2(hidden),
        num_warps=8,
    )
    return expanded, row_w, m_idx, dest


@triton.jit
def _ep_gather_kernel(
    input_tensor, s0,
    recv_topk, t0, t1,
    recv_w, w0, w1,
    dest, d0, d1,
    out, o0,
    num_tokens, num_rows,
    TOPK: tl.constexpr, HIDDEN: tl.constexpr, BLOCK_D: tl.constexpr,
):
    blk = tl.program_id(0)
    start = tl.program_id(1)
    grid = tl.num_programs(1)
    offs = blk * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = offs < HIDDEN
    for t in range(start, num_tokens, grid):
        acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        for k in range(TOPK):
            e = tl.load(recv_topk + t * t0 + k)
            if e >= 0:
                src = tl.load(dest + t * d0 + k)
                if (src >= 0) and (src < num_rows):
                    w = tl.load(recv_w + t * w0 + k)
                    v = tl.load(input_tensor + src.to(tl.int64) * s0 + offs, mask=mask, other=0.0)
                    acc += v.to(tl.float32) * w
        tl.store(out + t * o0 + offs, acc.to(out.dtype.element_ty), mask=mask)


def ep_gather(
    down_out: torch.Tensor,        # [M, H] bf16, expert-major padded rows
    recv_topk: torch.Tensor,       # [T, K]
    recv_w: torch.Tensor,          # [T, K] float32
    dest: torch.Tensor,            # [T, K] int32 from ep_scatter
    num_tokens: int,
) -> torch.Tensor:
    """sum_k w_k * down_out[dest[t, k]] with a fixed k order (deterministic)."""
    hidden = down_out.shape[1]
    out = torch.empty((num_tokens, hidden), dtype=down_out.dtype, device=down_out.device)
    if num_tokens == 0:
        return out
    block_d = 1024 if hidden % 1024 == 0 else 128
    while hidden % block_d != 0 and block_d > 64:
        block_d //= 2
    grid = (triton.cdiv(hidden, block_d), min(num_tokens, 1024))
    _ep_gather_kernel[grid](
        down_out, down_out.stride(0),
        recv_topk, recv_topk.stride(0), recv_topk.stride(1),
        recv_w, recv_w.stride(0), recv_w.stride(1),
        dest, dest.stride(0), dest.stride(1),
        out, out.stride(0),
        num_tokens, down_out.shape[0],
        TOPK=recv_topk.shape[1], HIDDEN=hidden, BLOCK_D=block_d,
        num_warps=4,
    )
    return out
