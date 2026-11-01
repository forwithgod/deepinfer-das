"""Expert-parallel MoE on HCU: DeepEP normal dispatch/combine with per-channel FP8 grouped GEMMs.

Routed experts run as: dispatch BF16 tokens -> expand (token, local expert) pairs into expert-sorted rows, each expert
padded to `ROW_ALIGNMENT` -> per-token FP8 -> grouped GEMM (gate/up) -> SwiGLU, routing weight, per-token FP8 ->
grouped GEMM (down) -> sum the pairs back per received token -> combine.
"""

from __future__ import annotations

import deepgemm
import torch
import torch.distributed as dist
import triton
import triton.language as tl

from deepinfer.hcu_ops.fp8 import per_token_cast
from deepinfer.hcu_ops.import_hook import import_original

# `deepgemm.m_grouped_*_contiguous` needs every expert's rows padded to this many.
ROW_ALIGNMENT = 256
_FP8_MAX = tl.constexpr(448.0)
_NVL_BUFFER_BYTES = 1 << 30
_NUM_COMM_SMS = 60

_buffers: dict[int, object] = {}


def get_ep_buffer(group: dist.ProcessGroup) -> object:
    """One intranode DeepEP buffer per EP group, shared by all MoE layers."""
    key = id(group)
    if key not in _buffers:
        deep_ep = import_original("deep_ep")
        deep_ep.Buffer.set_num_sms(_NUM_COMM_SMS)
        _buffers[key] = deep_ep.Buffer(group, num_nvl_bytes=_NVL_BUFFER_BYTES, num_rdma_bytes=0, num_qps_per_rank=1, explicitly_destroy=True)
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
    HAS_WEIGHT: tl.constexpr,
    HAS_CLAMP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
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
) -> tuple[torch.Tensor, torch.Tensor]:
    """silu(clamp(gate)) * clamp(up) [* row weight], then per-token E4M3; x is [M, 2 * inter] with gate first."""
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
            HAS_WEIGHT=row_weights is not None,
            HAS_CLAMP=clamp_value is not None,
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
        self.gate_up = pack_expert_weight(gate_up)
        self.down = pack_expert_weight(down)
        self.buffer = get_ep_buffer(group)

    def comm_weights(self) -> list[torch.Tensor]:
        """Per-expert tensors (dim 0 = local expert) that EPLB moves when it rearranges experts."""
        return [self.gate_up, self.down, self.gate_up_sf, self.down_sf]

    def _experts(self, recv_x: torch.Tensor, recv_topk_idx: torch.Tensor, recv_topk_weights: torch.Tensor, counts: list[int]) -> torch.Tensor:
        """Compute sum_k w_k * expert_k(x) for every received token, over its experts on this rank."""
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

    def __call__(self, x: torch.Tensor, topk_idx: torch.Tensor, topk_weights: torch.Tensor) -> torch.Tensor:
        """x: [tokens, hidden] BF16; topk_idx: [tokens, k] physical expert ids (-1 skips); returns the routed-expert sum."""
        world_size = self.group.size()
        topk_idx = topk_idx.long()
        num_tokens_per_rank, num_tokens_per_rdma_rank, num_tokens_per_expert, is_token_in_rank, _ = self.buffer.get_dispatch_layout(
            topk_idx, self.num_experts
        )
        recv_x, recv_topk_idx, recv_topk_weights, counts, handle, _ = self.buffer.dispatch(
            x,
            num_tokens_per_rank=num_tokens_per_rank,
            num_tokens_per_rdma_rank=num_tokens_per_rdma_rank,
            is_token_in_rank=is_token_in_rank,
            num_tokens_per_expert=num_tokens_per_expert,
            topk_idx=topk_idx,
            topk_weights=topk_weights.float(),
            config=type(self.buffer).get_dispatch_config(world_size),
        )
        expert_out = self._experts(recv_x, recv_topk_idx, recv_topk_weights, counts)
        combined, _, _ = self.buffer.combine(expert_out, handle, config=type(self.buffer).get_combine_config(world_size))
        return combined
