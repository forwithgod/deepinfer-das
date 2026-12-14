# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Quantize-and-store of KV rows into paged E4M3 caches on HCU (the TileLang store kernel cannot be lowered there yet).

Each row is split into groups with one scale each, sf = max(amax, 1e-4) / 448 rounded up to a power of two; the scale is
stored as a UE8M0 byte (V4.1 main/SWA records) or as FP32 (indexer pages). Rows with a negative slot are skipped.
Slot 0 collects padding tokens; when several rows target it, which one lands is unspecified (no reader uses it).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_E4M3_MAX = tl.constexpr(448.0)
_AMAX_CLAMP = tl.constexpr(1e-4)


@triton.jit
def _store_kernel(
    x_ptr,
    stride_x,
    slot_ptr,
    data_ptr,
    data_stride_block,
    data_stride_slot,
    sf_ptr,
    sf_stride_block,
    sf_stride_slot,
    BLOCK_SIZE: tl.constexpr,
    DIM: tl.constexpr,
    GROUP: tl.constexpr,
    UE8M0_SF: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(slot_ptr + row).to(tl.int64)
    if slot >= 0:
        num_groups: tl.constexpr = DIM // GROUP
        x = tl.load(x_ptr + row * stride_x + tl.arange(0, DIM)).to(tl.float32)
        x = tl.reshape(x, (num_groups, GROUP))
        sf = tl.maximum(tl.max(tl.abs(x), axis=1), _AMAX_CLAMP) / _E4M3_MAX
        sf = ((sf.to(tl.int32, bitcast=True) + 0x007FFFFF) & 0x7F800000).to(tl.float32, bitcast=True)
        data = tl.minimum(tl.maximum(x * (1.0 / sf)[:, None], -_E4M3_MAX), _E4M3_MAX).to(tl.float8e4nv)
        block, offset = slot // BLOCK_SIZE, slot % BLOCK_SIZE
        dst = data_ptr + block * data_stride_block + offset * data_stride_slot
        tl.store(dst + tl.arange(0, DIM), tl.reshape(data, (DIM,)).to(tl.uint8, bitcast=True))
        sf_dst = sf_ptr + block * sf_stride_block + offset * sf_stride_slot + tl.arange(0, num_groups)
        if UE8M0_SF:
            tl.store(sf_dst, (sf.to(tl.int32, bitcast=True) >> 23).to(tl.uint8))
        else:
            tl.store(sf_dst, sf)


def store_e4m3(kv: torch.Tensor, data: torch.Tensor, sf: torch.Tensor, slot_mapping: torch.Tensor, block_size: int, group: int) -> None:
    """kv: [n, dim] BF16/FP32; data: [blocks, block_size, dim] E4M3 view; sf: [blocks, block_size, dim // group] uint8
    (UE8M0) or FP32 view; slot_mapping: [n] int32."""
    n, dim = kv.shape
    assert kv.stride(-1) == 1 and data.stride(-1) == 1 and sf.stride(-1) == 1 and slot_mapping.is_contiguous()
    assert data.shape[1] == block_size and data.shape[-1] == dim and sf.shape[-1] == dim // group
    assert sf.dtype in (torch.uint8, torch.float32)
    if n == 0:
        return
    _store_kernel[(n,)](
        kv,
        kv.stride(0),
        slot_mapping,
        data.view(torch.uint8),
        data.stride(0),
        data.stride(1),
        sf,
        sf.stride(0),
        sf.stride(1),
        BLOCK_SIZE=block_size,
        DIM=dim,
        GROUP=group,
        UE8M0_SF=sf.dtype == torch.uint8,
    )
