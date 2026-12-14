# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Sparse MLA decode over paged FP8 KV caches on HCU.

HCU FlashMLA has no decode kernel for DeepInfer's 528-byte V4.1 records (512 E4M3 + 16 UE8M0, one per 32 values), so
one Triton kernel gathers every query's selected rows from up to two caches, dequantizes them to BF16 and packs the
valid ones first; the BF16 sparse FlashMLA kernel then attends over them with a per-query length.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_ROWS = tl.constexpr(16)


@triton.jit
def _gather_part(
    t,
    count,
    cache_ptr,
    stride_block,
    stride_slot,
    idx_ptr,
    stride_idx,
    len_ptr,
    num_idx,
    out_ptr,
    stride_out_q,
    BLOCK_SIZE: tl.constexpr,
    HAS_LEN: tl.constexpr,
    DIM: tl.constexpr,
    GROUP: tl.constexpr,
):
    limit = num_idx
    if HAS_LEN:
        limit = tl.minimum(tl.load(len_ptr + t), num_idx)
    dims = tl.arange(0, DIM)
    groups = tl.arange(0, DIM // GROUP)
    for start in range(0, num_idx, _ROWS):
        j = start + tl.arange(0, _ROWS)
        slot = tl.load(idx_ptr + t * stride_idx + j, mask=j < num_idx, other=-1)
        valid = (slot >= 0) & (j < limit)
        pos = count + tl.cumsum(valid.to(tl.int32), axis=0) - 1
        slot = tl.where(valid, slot, 0).to(tl.int64)
        record = cache_ptr + (slot // BLOCK_SIZE) * stride_block + (slot % BLOCK_SIZE) * stride_slot
        data = tl.load(record[:, None] + dims[None, :], mask=valid[:, None], other=0).to(tl.float8e4nv, bitcast=True).to(tl.float32)
        exponent = tl.load(record[:, None] + DIM + groups[None, :], mask=valid[:, None], other=127).to(tl.int32)
        scale = (exponent << 23).to(tl.float32, bitcast=True)
        values = tl.reshape(tl.reshape(data, (_ROWS, DIM // GROUP, GROUP)) * scale[:, :, None], (_ROWS, DIM))
        dst = out_ptr + t * stride_out_q + pos.to(tl.int64)[:, None] * DIM + dims[None, :]
        tl.store(dst, values.to(tl.bfloat16), mask=valid[:, None])
        count += tl.sum(valid.to(tl.int32), axis=0)
    return count


@triton.jit
def _gather_kernel(
    cache0,
    sb0,
    ss0,
    idx0,
    si0,
    len0,
    n0,
    cache1,
    sb1,
    ss1,
    idx1,
    si1,
    len1,
    n1,
    out_ptr,
    stride_out_q,
    lengths_ptr,
    BS0: tl.constexpr,
    BS1: tl.constexpr,
    HAS_LEN0: tl.constexpr,
    HAS_LEN1: tl.constexpr,
    HAS_PART1: tl.constexpr,
    DIM: tl.constexpr,
    GROUP: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    count = tl.zeros((), dtype=tl.int32)
    count = _gather_part(t, count, cache0, sb0, ss0, idx0, si0, len0, n0, out_ptr, stride_out_q, BS0, HAS_LEN0, DIM, GROUP)
    if HAS_PART1:
        count = _gather_part(t, count, cache1, sb1, ss1, idx1, si1, len1, n1, out_ptr, stride_out_q, BS1, HAS_LEN1, DIM, GROUP)
    tl.store(lengths_ptr + t, count)


def gather_sparse_kv(
    parts: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]],
    dim: int = 512,
    group: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """parts: up to two (cache [blocks, block_size, 1, dim + dim // group] uint8, slots [total_q, n] int32 (-1 = none),
    optional lengths [total_q]). Returns (kv [total_q, sum n, dim] BF16, valid row count [total_q] int32)."""
    assert 1 <= len(parts) <= 2
    total_q = parts[0][1].shape[0]
    num_rows = sum(indices.shape[1] for _, indices, _ in parts)
    device = parts[0][1].device
    kv = torch.empty((total_q, num_rows, dim), dtype=torch.bfloat16, device=device)
    lengths = torch.empty((total_q,), dtype=torch.int32, device=device)
    args, flags = [], {}
    for i, (cache, indices, length) in enumerate([*parts, parts[0]][:2]):
        assert cache.dtype == torch.uint8 and cache.shape[-1] == dim + dim // group and cache.stride(-1) == 1
        assert indices.stride(-1) == 1
        args += [cache, cache.stride(0), cache.stride(1), indices, indices.stride(0), length if length is not None else lengths, indices.shape[1]]
        flags[f"BS{i}"] = cache.shape[1]
        flags[f"HAS_LEN{i}"] = length is not None
    if total_q:
        _gather_kernel[(total_q,)](*args, kv, kv.stride(0), lengths, HAS_PART1=len(parts) == 2, DIM=dim, GROUP=group, **flags)
    return kv, lengths
