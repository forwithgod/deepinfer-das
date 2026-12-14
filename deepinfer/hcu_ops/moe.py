# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Expert-parallel MoE on HCU with per-channel FP8 grouped GEMMs, over DeepEP's normal or low-latency kernels.

Normal (prefill): dispatch BF16 tokens -> expand (token, local expert) pairs into expert-sorted rows, each expert padded
to `ROW_ALIGNMENT` -> per-token FP8 -> grouped GEMM (gate/up) -> SwiGLU, routing weight, per-token FP8 -> grouped GEMM
(down) -> sum the pairs back per received token -> combine. The host learns the per-expert counts, so it syncs.
With `DEEPINFER_MOE_SCATTER=1` (default) the layout follows sglang: DeepEP's dispatch reports the per-expert counts
already aligned to `expert_alignment`, one Triton kernel scatters the token rows into those padded slots with an
atomic cursor, and a second one gathers the topk contributions back in a fixed order.

Low-latency (decode): dispatch quantizes to per-token FP8 straight into [local experts, slots, hidden] -> masked grouped
GEMMs with the per-expert counts left on the device -> combine applies the routing weights. Nothing waits on the host,
so it can be captured in a CUDA graph. All EP ranks must pick the same mode in a step.
"""

from __future__ import annotations

import os

import deepgemm
import torch
import torch.distributed as dist
import triton
import triton.language as tl

from deepinfer.hcu_ops.ep_scatter import ep_gather, ep_scatter
from deepinfer.hcu_ops.fp8 import per_token_cast
from deepinfer.hcu_ops.import_hook import import_original

# `deepgemm.m_grouped_*_contiguous` needs every expert's rows padded to this many.
ROW_ALIGNMENT = 256

# sglang-style layout: the counts come back aligned from DeepEP and one scatter kernel
# builds the expert-major padded rows (no torch.sort, no permutes).
_USE_SCATTER = os.environ.get("DEEPINFER_MOE_SCATTER", "1") == "1"

# Fused alternative: one kernel does dispatch -> gate/up GEMM -> SwiGLU + per-token
# quant -> down GEMM -> combine, so it also replaces the low-latency decode path.
_USE_MEGA = os.environ.get("DEEPINFER_MOE_MEGA") == "1"

_FP8_MAX = tl.constexpr(448.0)
_NVL_BUFFER_BYTES = 1 << 30
_NUM_COMM_SMS = 60
# DeepEP low-latency dispatch: E4M3 payload with one scale per token.
_LL_QUANT_FP8 = 2

_buffers: dict[int, object] = {}
_mega_buffers: dict[tuple, object] = {}


def get_mega_buffer(group, num_experts: int, max_tokens_per_rank: int, num_topk: int,
                    hidden: int, intermediate: int):
    """One symmetric MegaMoE buffer per EP group and shape, shared by every MoE layer.

    Allocating per layer would cost ~72 GB per rank at 8k tokens; the fused kernel
    only uses the buffer while a layer runs, so one copy per group is enough.
    """
    key = (id(group), num_experts, max_tokens_per_rank, num_topk, hidden, intermediate)
    if key not in _mega_buffers:
        from deepgemm import mega as mega_moe

        _mega_buffers[key] = mega_moe.get_symm_buffer_for_mega_moe(
            group, num_experts, max_tokens_per_rank, num_topk, hidden, intermediate
        )
    return _mega_buffers[key]


def get_ep_buffer(group: dist.ProcessGroup, num_experts: int, hidden: int, max_ll_tokens_per_rank: int) -> object:
    """One intranode DeepEP buffer per EP group, shared by all MoE layers, serving both normal and low-latency kernels."""
    key = id(group)
    if key not in _buffers:
        deep_ep = import_original("deep_ep")
        deep_ep.Buffer.set_num_sms(_NUM_COMM_SMS)
        num_rdma_bytes = deep_ep.Buffer.get_low_latency_rdma_size_hint(max_ll_tokens_per_rank, hidden, group.size(), num_experts)
        _buffers[key] = deep_ep.Buffer(
            group,
            num_nvl_bytes=_NVL_BUFFER_BYTES,
            num_rdma_bytes=num_rdma_bytes,
            low_latency_mode=True,
            num_qps_per_rank=num_experts // group.size(),
            allow_nvlink_for_low_latency_mode=True,
            explicitly_destroy=True,
        )
        _buffers[key].clean_low_latency_buffer(max_ll_tokens_per_rank, hidden, num_experts)
    return _buffers[key]


@triton.jit
def _swiglu_quant_kernel(
    x_ptr,
    weight_ptr,
    out_ptr,
    sf_ptr,
    inter: tl.constexpr,
    stride_x,
    stride_out,
    clamp_value,
    counts_ptr,
    rows_per_group,
    HAS_WEIGHT: tl.constexpr,
    HAS_CLAMP: tl.constexpr,
    MASKED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    if MASKED:
        # Rows past an expert's count hold no token.
        if row % rows_per_group >= tl.load(counts_ptr + row // rows_per_group):
            return
    cols = tl.arange(0, BLOCK)
    mask = cols < inter
    gate = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(x_ptr + row * stride_x + inter + cols, mask=mask, other=0.0).to(tl.float32)
    if HAS_CLAMP:
        gate = tl.minimum(gate, clamp_value)
        up = tl.minimum(tl.maximum(up, -clamp_value), clamp_value)
    y = gate * tl.sigmoid(gate) * up
    if HAS_WEIGHT:
        y = y * tl.load(weight_ptr + row)
    scale = tl.maximum(tl.max(tl.abs(y), axis=0), 1e-10) / _FP8_MAX
    tl.store(out_ptr + row * stride_out + cols, (y / scale).to(out_ptr.dtype.element_ty), mask=mask)
    tl.store(sf_ptr + row, scale)


def swiglu_per_token_cast(
    x: torch.Tensor,
    row_weights: torch.Tensor | None = None,
    clamp_value: float | None = None,
    group_counts: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """silu(clamp(gate)) * clamp(up) [* row weight], then per-token E4M3; x is [M, 2 * inter] with gate first.

    With group_counts [G], x is G groups of M / G rows and only each group's first group_counts[g] rows are computed.
    """
    assert x.dim() == 2 and x.stride(-1) == 1 and x.shape[1] % 2 == 0
    num_rows, inter = x.shape[0], x.shape[1] // 2
    out = torch.empty((num_rows, inter), dtype=torch.float8_e4m3fn, device=x.device)
    sf = torch.empty((num_rows, 1), dtype=torch.float32, device=x.device)
    if num_rows:
        _swiglu_quant_kernel[(num_rows,)](
            x,
            row_weights if row_weights is not None else sf,
            out,
            sf,
            inter,
            x.stride(0),
            out.stride(0),
            float(clamp_value or 0.0),
            group_counts if group_counts is not None else sf,
            num_rows // group_counts.numel() if group_counts is not None else 1,
            HAS_WEIGHT=row_weights is not None,
            HAS_CLAMP=clamp_value is not None,
            MASKED=group_counts is not None,
            BLOCK=triton.next_power_of_2(inter),
        )
    return out, sf


def pack_expert_weight(weight: torch.Tensor) -> torch.Tensor:
    """(experts, out, in) E4M3 -> the HCU grouped-GEMM layout; frees the input."""
    packed = deepgemm.marlin_fp8_contiguous_weight(weight)
    weight.untyped_storage().resize_(0)
    return packed


class EPMoE:
    """Routed experts of one MoE layer on this EP rank."""

    def __init__(
        self,
        group: dist.ProcessGroup,
        num_experts: int,
        gate_up: torch.Tensor,
        gate_up_sf: torch.Tensor,
        down: torch.Tensor,
        down_sf: torch.Tensor,
        clamp_value: float | None,
        max_ll_tokens_per_rank: int,
        num_topk: int | None = None,
        max_tokens_per_rank: int | None = None,
    ) -> None:
        """gate_up: (local experts, 2 * inter, hidden) E4M3 with gate rows first; down: (local experts, hidden, inter); sfs per output row."""
        self.group = group
        self.num_experts = num_experts
        self.num_local_experts = gate_up.shape[0]
        self.hidden_size = down.shape[1]
        self.clamp_value = clamp_value
        assert gate_up_sf.shape == gate_up.shape[:2] and down_sf.shape == down.shape[:2]
        self.gate_up_sf = gate_up_sf.contiguous()
        self.down_sf = down_sf.contiguous()
        self.gate_up_n = gate_up.shape[1]
        # MegaMoE keeps its own Marlin w6 copy of the experts, packed from the
        # per-channel FP8 weights before they are converted for the other paths.
        self.mega = None
        if _USE_MEGA:
            from deepgemm import mega as mega_moe

            assert num_topk is not None and max_tokens_per_rank is not None, (
                "DEEPINFER_MOE_MEGA=1 needs num_topk and max_tokens_per_rank"
            )
            self.num_topk = int(num_topk)
            self.mega = mega_moe
            self.mega_l1, self.mega_l2 = mega_moe.transform_weights_for_mega_moe(
                (gate_up, gate_up_sf), (down, down_sf)
            )
            self.mega_buffer = get_mega_buffer(
                group,
                num_experts,
                int(max_tokens_per_rank),
                self.num_topk,
                self.hidden_size,
                self.gate_up_n // 2,
            )
        if self.mega is not None:
            # The fused path never reads the framework layout again: release it, keeping
            # the source experts next to the w6 copy does not fit (102.84 GiB + ~29 GiB).
            self.gate_up = self.down = None
            gate_up.untyped_storage().resize_(0)
            down.untyped_storage().resize_(0)
        else:
            self.gate_up = pack_expert_weight(gate_up)
            self.down = pack_expert_weight(down)
        self.max_ll_tokens_per_rank = max_ll_tokens_per_rank
        self.buffer = get_ep_buffer(group, num_experts, self.hidden_size, max_ll_tokens_per_rank)

    def comm_weights(self) -> list[torch.Tensor]:
        """Per-expert tensors (dim 0 = local expert) that EPLB moves when it rearranges experts."""
        if self.mega is not None:
            # MegaMoE keeps its own w6 copy and the framework layout is released, so
            # only the scales can be reported; EPLB must stay disabled in this mode.
            return [self.gate_up_sf, self.down_sf]
        return [self.gate_up, self.down, self.gate_up_sf, self.down_sf]

    def _experts_scatter(self, recv_x, recv_topk_idx, recv_topk_weights, counts):
        """sglang-style layout: DeepEP aligned the counts, one kernel scatters the rows.

        `expert_start_loc` doubles as a running cursor, so each (token, slot) pair
        grabs the next padded slot of its expert and records the destination for the
        gather.  Nothing is sorted and nothing is permuted back.  The atomic only
        decides the row order inside an expert block; the GEMM is row-wise, so no
        number depends on it.
        """
        num_rows = sum(counts)
        dev = recv_x.device
        counts_dev = torch.tensor(counts, dtype=torch.int32, device=dev)
        expanded, row_w, m_idx, dest = ep_scatter(
            recv_x, recv_topk_idx, recv_topk_weights, counts_dev, num_rows
        )

        gate_up_out = torch.empty((num_rows, self.gate_up_n), dtype=torch.bfloat16, device=dev)
        deepgemm.m_grouped_fp8_gemm_nt_contiguous(
            per_token_cast(expanded), (self.gate_up, self.gate_up_sf), gate_up_out, m_idx
        )
        del expanded
        act = swiglu_per_token_cast(gate_up_out, row_w, self.clamp_value)
        del gate_up_out
        down_out = torch.empty((num_rows, self.hidden_size), dtype=torch.bfloat16, device=dev)
        deepgemm.m_grouped_fp8_gemm_nt_contiguous(
            act, (self.down, self.down_sf), down_out, m_idx
        )

        # deterministic gather: every token accumulates its topk in k order in registers,
        # unlike index_add_, whose atomic accumulation changes the fp32 rounding order.
        return ep_gather(down_out, recv_topk_idx, recv_topk_weights.float(), dest, recv_x.shape[0])

    def _experts(self, recv_x: torch.Tensor, recv_topk_idx: torch.Tensor, recv_topk_weights: torch.Tensor, counts: list[int]) -> torch.Tensor:
        """Compute sum_k w_k * expert_k(x) for every received token, over its experts on this rank."""
        if _USE_SCATTER:
            return self._experts_scatter(recv_x, recv_topk_idx, recv_topk_weights, counts)
        num_recv = recv_x.shape[0]
        out = torch.zeros((num_recv, self.hidden_size), dtype=torch.float32, device=recv_x.device)
        num_pairs = sum(counts)
        if num_pairs == 0:
            return out.to(torch.bfloat16)

        # Sort the (token, slot) pairs by expert with misses (-1) last; the dispatch already told the host how many
        # pairs there are, so taking them needs no device sync.
        num_topk = recv_topk_idx.shape[1]
        flat_experts = recv_topk_idx.reshape(-1)
        experts, order = torch.sort(torch.where(flat_experts >= 0, flat_experts, self.num_local_experts), stable=True)
        experts, order = experts[:num_pairs], order[:num_pairs]
        rows = torch.div(order, num_topk, rounding_mode="floor")
        weights = recv_topk_weights.reshape(-1)[order].float()

        padded = [(count + ROW_ALIGNMENT - 1) // ROW_ALIGNMENT * ROW_ALIGNMENT for count in counts]
        # Per expert: start of its pairs, start of its padded rows; one host-to-device copy.
        offsets = torch.tensor([[0, *counts[:-1]], [0, *padded[:-1]]], dtype=torch.int64).cumsum(1).to(recv_x.device, non_blocking=True)
        dest = torch.arange(num_pairs, device=recv_x.device) - offsets[0][experts] + offsets[1][experts]
        num_rows = sum(padded)

        m_indices = torch.full((num_rows,), -1, dtype=torch.int32, device=recv_x.device)
        m_indices[dest] = experts.int()
        row_weights = torch.zeros((num_rows,), dtype=torch.float32, device=recv_x.device)
        row_weights[dest] = weights
        expanded = torch.zeros((num_rows, self.hidden_size), dtype=recv_x.dtype, device=recv_x.device)
        expanded[dest] = recv_x[rows]

        gate_up_out = torch.empty((num_rows, self.gate_up_n), dtype=torch.bfloat16, device=recv_x.device)
        deepgemm.m_grouped_fp8_gemm_nt_contiguous(per_token_cast(expanded), (self.gate_up, self.gate_up_sf), gate_up_out, m_indices)
        del expanded
        act = swiglu_per_token_cast(gate_up_out, row_weights, self.clamp_value)
        del gate_up_out
        down_out = torch.empty((num_rows, self.hidden_size), dtype=torch.bfloat16, device=recv_x.device)
        deepgemm.m_grouped_fp8_gemm_nt_contiguous(act, (self.down, self.down_sf), down_out, m_indices)
        out.index_add_(0, rows, down_out[dest].float())
        return out.to(torch.bfloat16)

    def _mega(self, x: torch.Tensor, topk_idx: torch.Tensor, topk_weights: torch.Tensor) -> torch.Tensor:
        """One fused kernel: dispatch -> gate/up -> SwiGLU+quant -> down -> combine.

        The launcher picks the LL or HT family from the expected tokens per expert,
        so the same call serves prefill and decode.  ``mega_moe_preprocess`` writes
        the quantized activations and the routing into the symmetric buffer.
        """
        num_tokens = x.shape[0]
        if num_tokens == 0:
            return torch.empty((0, self.hidden_size), dtype=torch.bfloat16, device=x.device)
        assert num_tokens <= self.mega_buffer.num_max_tokens_per_rank, (
            f"{num_tokens=} > {self.mega_buffer.num_max_tokens_per_rank=}"
        )
        self.mega.mega_moe_preprocess(x, topk_idx.long(), topk_weights.float(), self.mega_buffer, num_tokens)
        out = torch.empty((num_tokens, self.hidden_size), dtype=torch.bfloat16, device=x.device)
        clamp = float("inf") if self.clamp_value is None else float(self.clamp_value)
        self.mega.fp8_mega_moe(
            out,
            self.mega_l1,
            self.mega_l2,
            self.mega_buffer,
            activation_clamp=clamp,
            fast_math=True,
        )
        return out

    def _low_latency(self, x: torch.Tensor, topk_idx: torch.Tensor, topk_weights: torch.Tensor) -> torch.Tensor:
        (recv_x, recv_sf), counts, handle, _, _ = self.buffer.low_latency_dispatch(
            x,
            topk_idx,
            topk_weights,
            self.max_ll_tokens_per_rank,
            self.num_experts,
            quant_type=_LL_QUANT_FP8,
            quant_group_size=0,
        )
        num_local, num_slots, hidden = recv_x.shape
        counts = counts.int()
        expected_m = max(1, x.shape[0] * topk_idx.shape[1] * self.group.size() // self.num_experts)
        gate_up_out = torch.empty((num_local, num_slots, self.gate_up_n), dtype=torch.bfloat16, device=x.device)
        deepgemm.m_grouped_fp8_gemm_nt_masked(
            (recv_x, recv_sf.reshape(num_local, num_slots)), (self.gate_up, self.gate_up_sf), gate_up_out, counts, expected_m
        )
        act, act_sf = swiglu_per_token_cast(gate_up_out.view(num_local * num_slots, -1), clamp_value=self.clamp_value, group_counts=counts)
        down_out = torch.empty((num_local, num_slots, hidden), dtype=torch.bfloat16, device=x.device)
        deepgemm.m_grouped_fp8_gemm_nt_masked(
            (act.view(num_local, num_slots, -1), act_sf.view(num_local, num_slots)), (self.down, self.down_sf), down_out, counts, expected_m
        )
        combined, _, _ = self.buffer.low_latency_combine(down_out, topk_idx, topk_weights, handle)
        return combined

    def __call__(self, x: torch.Tensor, topk_idx: torch.Tensor, topk_weights: torch.Tensor, low_latency: bool = False) -> torch.Tensor:
        """x: [tokens, hidden] BF16; topk_idx: [tokens, k] physical expert ids (-1 skips); returns the routed-expert sum.

        low_latency needs tokens <= max_ll_tokens_per_rank and must agree across the EP group.
        """
        if self.mega is not None:
            return self._mega(x, topk_idx, topk_weights)
        if low_latency:
            assert x.shape[0] <= self.max_ll_tokens_per_rank, f"{x.shape[0]=} > {self.max_ll_tokens_per_rank=}"
            return self._low_latency(x, topk_idx.long(), topk_weights.float())
        world_size = self.group.size()
        topk_idx = topk_idx.long()
        num_tokens_per_rank, num_tokens_per_rdma_rank, num_tokens_per_expert, is_token_in_rank, _ = self.buffer.get_dispatch_layout(
            topk_idx, self.num_experts
        )
        dispatch_kwargs = {}
        if _USE_SCATTER:
            # DeepEP rounds the reported per-expert counts up to ROW_ALIGNMENT and leaves
            # recv_x compact.  The scatter kernel uses those counts as per-expert slot
            # capacity, which is what it needs.  The padded path instead derives its own
            # offsets from the counts and truncates the sorted pair list with sum(counts),
            # so aligned counts would keep the num_local_experts sentinels and make
            # offsets[0][experts] index out of bounds (unchecked on device -> garbage dest
            # -> the later index_add_ faults).  Ask for alignment only when scattering.
            dispatch_kwargs["expert_alignment"] = ROW_ALIGNMENT
        recv_x, recv_topk_idx, recv_topk_weights, counts, handle, _ = self.buffer.dispatch(
            x,
            num_tokens_per_rank=num_tokens_per_rank,
            num_tokens_per_rdma_rank=num_tokens_per_rdma_rank,
            is_token_in_rank=is_token_in_rank,
            num_tokens_per_expert=num_tokens_per_expert,
            topk_idx=topk_idx,
            topk_weights=topk_weights.float(),
            config=type(self.buffer).get_dispatch_config(world_size),
            **dispatch_kwargs,
        )
        expert_out = self._experts(recv_x, recv_topk_idx, recv_topk_weights, counts)
        combined, _, _ = self.buffer.combine(expert_out, handle, config=type(self.buffer).get_combine_config(world_size))
        return combined
