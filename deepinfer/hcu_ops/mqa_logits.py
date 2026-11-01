"""Indexer MQA logits on HCU (FP8 Q with per-head FP32 scales, FP8 K with per-token FP32 scales).

logits[m, j] = sum_h relu(q[m, h] . k[t] * q_sf[m, h]) * w[m, h] * k_sf[t], where column j of row m maps to KV token t:

- dense:          t = ks[m] + j,                                   valid while t < ke[m]
- sparse:         t = blocks[m, j // B] * B + ks[m] % B + j % B,   valid while ks[m] <= t < ke[m]
- paged dense:    t = j of the row's request,                      valid while t < context_len[m]
- paged sparse:   t = blocks[m, j // B] * B + j % B,               valid while t < context_len[m]

Paged K lives in FP8_FLOAT32_SF_INDEX_KV_FORMAT pages: [block_size x head_dim E4M3 | block_size x FP32 scale].
Rows are BF16 with a stride padded to 1024 bytes, as the top-k kernel requires; invalid columns are -inf.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

_MODE_DENSE, _MODE_SPARSE, _MODE_PAGED, _MODE_PAGED_SPARSE = 0, 1, 2, 3
_ROW_ALIGNMENT = 512  # BF16 elements per 1024 bytes
_BLOCK_J = 64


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
    k = tl.load(k_ptr + k_offsets, mask=valid[:, None], other=0).to(tl.float8e4nv, bitcast=True).to(tl.bfloat16)

    heads = tl.arange(0, NUM_HEADS)
    q = tl.load(q_ptr + m.to(tl.int64) * stride_q + heads[:, None] * HEAD_DIM + dims[None, :]).to(tl.float8e4nv, bitcast=True).to(tl.bfloat16)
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


def _launch(mode: int, q, q_sf, weights, k, k_sf, num_cols, *, starts=None, ends, blocks=None, sparse_block=1, paged=None) -> torch.Tensor:
    num_rows, num_heads, head_dim = q.shape
    out = _alloc_logits(num_rows, num_cols, q.device)
    if num_rows == 0 or num_cols == 0:
        return out
    assert q.stride(-1) == 1 and q.stride(-2) == head_dim and q_sf.stride(-1) == 1 and weights.stride(-1) == 1
    dummy = ends
    block_table, requests, page_size, page_bytes = paged if paged is not None else (dummy, dummy, 1, 0)
    _mqa_logits_kernel[(num_rows, triton.cdiv(num_cols, _BLOCK_J))](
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
        BLOCK_J=_BLOCK_J,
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


def fp8_mqa_logits(q, kv, weights, ks, ke, max_seqlen_k: int) -> torch.Tensor:
    q_fp8, q_sf = _split_q(q)
    k, k_sf = _split_kv(kv)
    return _launch(_MODE_DENSE, q_fp8, q_sf, weights, k, k_sf, max_seqlen_k, starts=ks.int(), ends=ke.int())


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
