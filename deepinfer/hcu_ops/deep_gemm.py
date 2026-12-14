# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""`deep_gemm` API on HCU, built on HCU `deepgemm`, hipBLASLt (through torch) and Triton.

Only the entry points DeepInfer uses on the per-channel FP8 path exist here. Anything else raises when looked up, so an
SM100-only code path that is still reachable fails at its call site instead of silently computing something else.
"""

from __future__ import annotations

from typing import Any

import deepgemm as _hcu_deepgemm
import torch

from deepinfer.hcu_ops import mqa_logits
from deepinfer.hcu_ops.fp8 import fp8_gemm_nt

_num_sms = 0

# HCU grouped GEMMs (`deepgemm.m_grouped_*_contiguous`) need every expert's rows padded to this many.
_MK_ALIGNMENT_FOR_CONTIGUOUS_LAYOUT = 256


def _device_num_sms() -> int:
    return torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count


def get_num_sms() -> int:
    return _num_sms or _device_num_sms()


def set_num_sms(num_sms: int) -> None:
    global _num_sms
    assert 0 < num_sms <= _device_num_sms(), f"{num_sms=}"
    _num_sms = num_sms


def set_pdl(enabled: bool) -> None:
    """HCU has no programmatic dependent launch."""


def use_deterministic_algorithms(enabled: bool) -> None:
    """The HCU kernels used here have no nondeterministic split-K reductions to switch off."""


def get_tma_aligned_size(x: int, element_size: int) -> int:
    alignment = 16 // element_size
    return (x + alignment - 1) // alignment * alignment


def get_theoretical_mk_alignment_for_contiguous_layout() -> int:
    return _MK_ALIGNMENT_FOR_CONTIGUOUS_LAYOUT


def get_mk_alignment_for_contiguous_layout() -> int:
    return _MK_ALIGNMENT_FOR_CONTIGUOUS_LAYOUT


def set_mk_alignment_for_contiguous_layout(alignment: int) -> None:
    assert alignment == _MK_ALIGNMENT_FOR_CONTIGUOUS_LAYOUT, f"HCU grouped GEMMs need {_MK_ALIGNMENT_FOR_CONTIGUOUS_LAYOUT}, got {alignment}"


def bf16_gemm_nt(a: torch.Tensor, b: torch.Tensor, d: torch.Tensor, c: torch.Tensor | None = None) -> None:
    """d = a @ b.T [+ c]; d may be FP32 for BF16 inputs (the MoE gate) and a strided view."""
    if d.dtype == a.dtype:
        result = torch.mm(a, b.t()) if c is None else torch.addmm(c, a, b.t())
    else:
        result = torch.mm(a.to(d.dtype), b.t().to(d.dtype))
        if c is not None:
            result += c
    d.copy_(result)


cublaslt_gemm_nt = bf16_gemm_nt


def tf32_hc_prenorm_gemm(a: torch.Tensor, b: torch.Tensor, d: torch.Tensor, sqr_sum: torch.Tensor, num_splits: int | None = None) -> None:
    """mHC prenorm GEMM: split-K partials of a @ b.T plus the row squared sums. HCU spells it `pernorm`."""
    if num_splits is None:
        _hcu_deepgemm.tf32_hc_pernorm_gemm(a, b, d, sqr_sum)
    else:
        _hcu_deepgemm.tf32_hc_pernorm_gemm(a, b, d, sqr_sum, num_splits)


def fp8_gemm_nt_channel(
    a: tuple[torch.Tensor, torch.Tensor],
    b: tuple[torch.Tensor, torch.Tensor],
    d: torch.Tensor,
    c: torch.Tensor | None = None,
) -> torch.Tensor:
    return fp8_gemm_nt(a, b, d, c)


# Indexer MQA logits. The schedule metadata of SM100 kernels becomes the arguments the Triton kernel needs.


def fp8_fp4_mqa_logits(q, kv, weights, cu_seq_len_k_start, cu_seq_len_k_end, max_seqlen_k: int, **_: Any) -> torch.Tensor:
    return mqa_logits.fp8_mqa_logits(q, kv, weights, cu_seq_len_k_start, cu_seq_len_k_end, max_seqlen_k)


def get_sparse_mqa_logits_metadata(cu_seq_len_k_start, cu_seq_len_k_end, num_kv_tokens, sparse_kv_block_indices, qk_dtype, sparse_block_kv, **_: Any):
    return mqa_logits.SparseMetadata(cu_seq_len_k_start.int(), cu_seq_len_k_end.int(), sparse_kv_block_indices.int())


def fp8_fp4_sparse_mqa_logits(q, kv, weights, metadata, num_max_sparse_blocks: int, sparse_block_kv: int, **_: Any) -> torch.Tensor:
    return mqa_logits.fp8_sparse_mqa_logits(q, kv, weights, metadata, num_max_sparse_blocks, sparse_block_kv)


def get_paged_mqa_logits_metadata(*_: Any, **__: Any) -> None:
    return None


def fp8_fp4_paged_mqa_logits(q, kv_cache, weights, context_lens, block_tables, metadata, max_model_len: int, *, indices, **_: Any) -> torch.Tensor:
    return mqa_logits.fp8_paged_mqa_logits(q, kv_cache, weights, context_lens, block_tables, max_model_len, indices)


def get_paged_sparse_mqa_logits_metadata(context_lens, block_tables, indices, page_kv, sparse_kv_block_indices, qk_dtype, sparse_block_kv, **_: Any):
    assert page_kv % sparse_block_kv == 0
    return mqa_logits.SparseMetadata(None, context_lens.reshape(-1).int(), sparse_kv_block_indices.int(), block_tables, indices)


def fp8_fp4_paged_sparse_mqa_logits(q, kv_cache, weights, metadata, num_max_sparse_blocks: int, sparse_block_kv: int, **_: Any) -> torch.Tensor:
    return mqa_logits.fp8_paged_sparse_mqa_logits(q, kv_cache, weights, metadata, num_max_sparse_blocks, sparse_block_kv)


def __getattr__(name: str) -> Any:
    if name.startswith("__"):
        raise AttributeError(name)
    raise NotImplementedError(f"deep_gemm.{name} has no HCU implementation; route this call site through the HCU path")
