# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Indexer MQA logits on HCU (FP8 Q with per-head FP32 scales, FP8 K with per-token FP32 scales).

logits[m, j] = sum_h relu(q[m, h] . k[t] * q_sf[m, h]) * w[m, h] * k_sf[t], where column j of row m maps to KV token t:

- dense:          t = ks[m] + j,                                   valid while t < ke[m]
- sparse:         t = blocks[m, j // B] * B + ks[m] % B + j % B,   valid while ks[m] <= t < ke[m]
- paged dense:    t = j of the row's request,                      valid while t < context_len[m]
- paged sparse:   t = blocks[m, j // B] * B + j % B,               valid while t < context_len[m]

Paged K lives in FP8_FLOAT32_SF_INDEX_KV_FORMAT pages: [block_size x head_dim E4M3 | block_size x FP32 scale].
Rows are BF16 with a stride padded to 1024 bytes, as the top-k kernel requires. Invalid columns are -inf, except that
dense rows leave columns at or past end - start unwritten (as upstream; the top-k reads only [0, end - start)).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

_MODE_DENSE, _MODE_SPARSE, _MODE_PAGED, _MODE_PAGED_SPARSE = 0, 1, 2, 3
_ROW_ALIGNMENT = 512  # BF16 elements per 1024 bytes
# Per-row kernel (sparse, paged), tuned like the dense one: KV columns per program, E4M3 dot, warps.
_BLOCK_J = 128
_ROW_FP8_DOT = True
_ROW_NUM_WARPS = 2
# Dense prefill, tuned at 8192 x 16384 x 32 heads on gfx938: query rows x heads per K tile, the tile's KV positions, and
# E4M3 operands straight into the dot (E4M3 products are exact in FP32: identical result, twice the speed).
_DENSE_ROWS = 64
_DENSE_BLOCK_N = 256
_DENSE_FP8_DOT = True
_DENSE_NUM_WARPS = 2


@triton.jit
def _mqa_logits_kernel(
    q_ptr,
    q_sf_ptr,
    w_ptr,
    k_ptr,
    k_sf_ptr,
    out_ptr,
    starts_ptr,
    ends_ptr,
    blocks_ptr,
    block_table_ptr,
    request_ptr,
    num_cols,
    stride_q,
    stride_q_sf,
    stride_w,
    stride_out,
    stride_blocks,
    stride_block_table,
    page_bytes,
    MODE: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    SPARSE_BLOCK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK_J: tl.constexpr,
    FP8_DOT: tl.constexpr,
):
    m = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK_J + tl.arange(0, BLOCK_J)
    in_row = cols < num_cols
    end = tl.load(ends_ptr + m)

    if MODE == 0:
        start = tl.load(starts_ptr + m)
        token = start + cols
        valid = in_row & (token < end)
    elif MODE == 1:
        start = tl.load(starts_ptr + m)
        block = tl.load(blocks_ptr + m * stride_blocks + cols // SPARSE_BLOCK, mask=in_row, other=0)
        token = block * SPARSE_BLOCK + start % SPARSE_BLOCK + cols % SPARSE_BLOCK
        valid = in_row & (token >= start) & (token < end)
    elif MODE == 2:
        token = cols
        valid = in_row & (token < end)
    else:
        block = tl.load(blocks_ptr + m * stride_blocks + cols // SPARSE_BLOCK, mask=in_row, other=0)
        token = block * SPARSE_BLOCK + cols % SPARSE_BLOCK
        valid = in_row & (token < end)
    token = tl.where(valid, token, 0)

    dims = tl.arange(0, HEAD_DIM)
    if MODE <= 1:
        k_offsets = token.to(tl.int64)[:, None] * HEAD_DIM + dims[None, :]
        k_sf = tl.load(k_sf_ptr + token, mask=valid, other=0.0)
    else:
        request = tl.load(request_ptr + m)
        page = tl.load(block_table_ptr + request.to(tl.int64) * stride_block_table + token // PAGE_SIZE, mask=valid, other=0)
        page_base = page.to(tl.int64) * page_bytes
        slot = token % PAGE_SIZE
        k_offsets = (page_base + slot * HEAD_DIM)[:, None] + dims[None, :]
        k_sf = tl.load((k_sf_ptr + page_base + PAGE_SIZE * HEAD_DIM + slot * 4).to(tl.pointer_type(tl.float32)), mask=valid, other=0.0)
    k = tl.load(k_ptr + k_offsets, mask=valid[:, None], other=0).to(tl.float8e4nv, bitcast=True)
    if not FP8_DOT:
        k = k.to(tl.bfloat16)

    heads = tl.arange(0, NUM_HEADS)
    q = tl.load(q_ptr + m.to(tl.int64) * stride_q + heads[:, None] * HEAD_DIM + dims[None, :]).to(tl.float8e4nv, bitcast=True)
    if not FP8_DOT:
        q = q.to(tl.bfloat16)
    q_sf = tl.load(q_sf_ptr + m.to(tl.int64) * stride_q_sf + heads)
    w = tl.load(w_ptr + m.to(tl.int64) * stride_w + heads).to(tl.float32)
    scores = tl.dot(q, tl.trans(k))  # [heads, cols]
    scores = tl.maximum(scores * q_sf[:, None], 0.0) * w[:, None]
    logits = tl.sum(scores, axis=0) * k_sf
    logits = tl.where(valid, logits, float("-inf"))
    tl.store(out_ptr + m.to(tl.int64) * stride_out + cols, logits.to(tl.bfloat16), mask=in_row)


def _alloc_logits(num_rows: int, num_cols: int, device: torch.device) -> torch.Tensor:
    stride = triton.cdiv(max(num_cols, 1), _ROW_ALIGNMENT) * _ROW_ALIGNMENT
    return torch.empty((num_rows, stride), dtype=torch.bfloat16, device=device)[:, :num_cols]


def _launch(
    mode: int, q, q_sf, weights, k, k_sf, num_cols, *, starts=None, ends, blocks=None, sparse_block=1, paged=None, block_j=None, fp8_dot=None, num_warps=None
) -> torch.Tensor:
    num_rows, num_heads, head_dim = q.shape
    out = _alloc_logits(num_rows, num_cols, q.device)
    if num_rows == 0 or num_cols == 0:
        return out
    assert q.stride(-1) == 1 and q.stride(-2) == head_dim and q_sf.stride(-1) == 1 and weights.stride(-1) == 1
    dummy = ends
    block_table, requests, page_size, page_bytes = paged if paged is not None else (dummy, dummy, 1, 0)
    block_j = block_j or _BLOCK_J
    _mqa_logits_kernel[(num_rows, triton.cdiv(num_cols, block_j))](
        q.view(torch.uint8),
        q_sf,
        weights,
        k,
        k_sf,
        out,
        starts if starts is not None else dummy,
        ends,
        blocks if blocks is not None else dummy,
        block_table,
        requests,
        num_cols,
        q.stride(0),
        q_sf.stride(0),
        weights.stride(0),
        out.stride(0),
        blocks.stride(0) if blocks is not None else 0,
        block_table.stride(0) if paged is not None else 0,
        page_bytes,
        MODE=mode,
        NUM_HEADS=num_heads,
        HEAD_DIM=head_dim,
        SPARSE_BLOCK=sparse_block,
        PAGE_SIZE=page_size,
        BLOCK_J=block_j,
        FP8_DOT=_ROW_FP8_DOT if fp8_dot is None else fp8_dot,
        num_warps=num_warps or _ROW_NUM_WARPS,
    )
    return out


def _split_q(q: tuple[torch.Tensor, torch.Tensor | None]) -> tuple[torch.Tensor, torch.Tensor]:
    q_fp8, q_sf = q
    q_fp8 = q_fp8.reshape(-1, *q_fp8.shape[-2:])
    if q_sf is None:
        q_sf = torch.ones(q_fp8.shape[:2], dtype=torch.float32, device=q_fp8.device)
    return q_fp8, q_sf.reshape(q_fp8.shape[0], -1).float()


def _split_kv(kv: tuple[torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    k, k_sf = kv
    return k.view(torch.uint8).reshape(k.shape[0], -1), k_sf.reshape(-1).float()


def _paged(kv_cache: torch.Tensor, block_tables: torch.Tensor, requests: torch.Tensor, context_lens: torch.Tensor) -> tuple:
    """kv_cache: [pages, page_size, 1, head_dim + 4] uint8 view over block-sectioned pages.

    Padding rows carry a sentinel request id beyond the block table (their context length is not zero). Point them at row
    0 and give them an empty context, so they read nothing and come out all -inf.

    Returns (block_tables, requests, page_size, page_bytes) and the context lengths to use.
    """
    page_size = kv_cache.shape[1]
    real = (requests >= 0) & (requests < block_tables.shape[0])
    requests = torch.where(real, requests, 0).int()
    context_lens = torch.where(real, context_lens, 0).int()
    return (block_tables, requests, page_size, kv_cache.stride(0)), context_lens


@triton.jit
def _dense_mqa_logits_kernel(
    q_ptr,
    coef_ptr,
    k_ptr,
    k_sf_ptr,
    out_ptr,
    starts_ptr,
    ends_ptr,
    num_rows,
    num_kv,
    stride_out,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    FP8_DOT: tl.constexpr,
):
    """BLOCK_M query rows share one [BLOCK_N, HEAD_DIM] K tile: one [BLOCK_M * heads, BLOCK_N] product per tile.

    Tiles are addressed by absolute KV position; each row writes the columns of its own [start, end) window.
    """
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    in_rows = rows < num_rows
    starts = tl.load(starts_ptr + rows, mask=in_rows, other=2147483647)
    ends = tl.load(ends_ptr + rows, mask=in_rows, other=0)
    n0 = tl.program_id(1) * BLOCK_N
    if n0 >= tl.max(ends, axis=0) or n0 + BLOCK_N <= tl.min(starts, axis=0):
        return

    dims = tl.arange(0, HEAD_DIM)
    qrows = tl.program_id(0) * BLOCK_M * NUM_HEADS + tl.arange(0, BLOCK_M * NUM_HEADS)
    in_qrows = qrows < num_rows * NUM_HEADS
    q = tl.load(q_ptr + qrows.to(tl.int64)[:, None] * HEAD_DIM + dims[None, :], mask=in_qrows[:, None], other=0)
    q = q.to(tl.float8e4nv, bitcast=True)
    if not FP8_DOT:
        q = q.to(tl.bfloat16)
    coef = tl.load(coef_ptr + qrows, mask=in_qrows, other=0.0)

    n = n0 + tl.arange(0, BLOCK_N)
    in_kv = n < num_kv
    k = tl.load(k_ptr + n.to(tl.int64)[:, None] * HEAD_DIM + dims[None, :], mask=in_kv[:, None], other=0)
    k = k.to(tl.float8e4nv, bitcast=True)
    if not FP8_DOT:
        k = k.to(tl.bfloat16)
    k_sf = tl.load(k_sf_ptr + n, mask=in_kv, other=0.0)

    scores = tl.maximum(tl.dot(q, tl.trans(k)), 0.0) * coef[:, None]  # [BLOCK_M * heads, BLOCK_N]
    logits = tl.sum(tl.reshape(scores, (BLOCK_M, NUM_HEADS, BLOCK_N)), axis=1) * k_sf[None, :]
    valid = in_rows[:, None] & (n[None, :] >= starts[:, None]) & (n[None, :] < ends[:, None])
    cols = n[None, :] - starts[:, None]
    tl.store(out_ptr + rows.to(tl.int64)[:, None] * stride_out + cols, logits.to(tl.bfloat16), mask=valid)


def fp8_mqa_logits(q, kv, weights, ks, ke, max_seqlen_k: int, *, rows=None, block_n=None, fp8_dot=None, num_warps=None, num_stages=None) -> torch.Tensor:
    """Columns at or past each row's end - start are left unwritten, as upstream: the top-k reads only [0, end - start)."""
    q_fp8, q_sf = _split_q(q)
    k, k_sf = _split_kv(kv)
    num_rows, num_heads, head_dim = q_fp8.shape
    out = _alloc_logits(num_rows, max_seqlen_k, q_fp8.device)
    if num_rows == 0 or k.shape[0] == 0:
        return out
    # relu(s * q_sf) * w == relu(s) * (q_sf * w): fold both per-head factors.
    coef = (q_sf * weights.float()).contiguous()
    block_m = max(1, (rows or _DENSE_ROWS) // num_heads)
    block_n = block_n or _DENSE_BLOCK_N
    tuning = {key: value for key, value in (("num_warps", num_warps or _DENSE_NUM_WARPS), ("num_stages", num_stages)) if value is not None}
    _dense_mqa_logits_kernel[(triton.cdiv(num_rows, block_m), triton.cdiv(k.shape[0], block_n))](
        q_fp8.view(torch.uint8),
        coef,
        k,
        k_sf,
        out,
        ks.int(),
        ke.int(),
        num_rows,
        k.shape[0],
        out.stride(0),
        NUM_HEADS=num_heads,
        HEAD_DIM=head_dim,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        FP8_DOT=_DENSE_FP8_DOT if fp8_dot is None else fp8_dot,
        **tuning,
    )
    return out


@dataclass
class SparseMetadata:
    starts: torch.Tensor | None
    ends: torch.Tensor
    blocks: torch.Tensor
    block_tables: torch.Tensor | None = None
    requests: torch.Tensor | None = None


def fp8_sparse_mqa_logits(q, kv, weights, metadata: SparseMetadata, num_max_sparse_blocks: int, sparse_block_kv: int) -> torch.Tensor:
    q_fp8, q_sf = _split_q(q)
    k, k_sf = _split_kv(kv)
    num_cols = num_max_sparse_blocks * sparse_block_kv
    return _launch(
        _MODE_SPARSE, q_fp8, q_sf, weights, k, k_sf, num_cols, starts=metadata.starts, ends=metadata.ends, blocks=metadata.blocks, sparse_block=sparse_block_kv
    )


def fp8_paged_mqa_logits(q, kv_cache, weights, context_lens, block_tables, max_model_len: int, indices: torch.Tensor) -> torch.Tensor:
    q_fp8, q_sf = _split_q(q)
    raw = kv_cache.view(torch.uint8)
    paged, ends = _paged(kv_cache, block_tables, indices, context_lens.reshape(-1))
    return _launch(_MODE_PAGED, q_fp8, q_sf, weights, raw, raw, max_model_len, ends=ends, paged=paged)


def fp8_paged_sparse_mqa_logits(q, kv_cache, weights, metadata: SparseMetadata, num_max_sparse_blocks: int, sparse_block_kv: int) -> torch.Tensor:
    q_fp8, q_sf = _split_q(q)
    raw = kv_cache.view(torch.uint8)
    paged, ends = _paged(kv_cache, metadata.block_tables, metadata.requests, metadata.ends)
    return _launch(
        _MODE_PAGED_SPARSE,
        q_fp8,
        q_sf,
        weights,
        raw,
        raw,
        num_max_sparse_blocks * sparse_block_kv,
        ends=ends,
        blocks=metadata.blocks,
        sparse_block=sparse_block_kv,
        paged=paged,
    )
