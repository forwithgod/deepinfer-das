# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""`deep_select.interface.topk` on HCU: the HCU DeepSelect kernel where it applies, PyTorch otherwise."""

from __future__ import annotations

import torch

from deepinfer.hcu_ops.import_hook import import_original

_interface = import_original("deep_select.interface")
globals().update({name: getattr(_interface, name) for name in dir(_interface) if not name.startswith("__") and name != "topk"})
_kernel_topk = _interface.topk
_ROW_STRIDE_BYTES = 1024


def _kernel_supports(input: torch.Tensor, topk: int, sorted: bool) -> bool:
    # The kernel sorts values only for FP32 input, which this HCU build does not take.
    return (
        not sorted
        and input.dtype == torch.bfloat16
        and input.dim() == 2
        and input.stride(-1) == 1
        and input.stride(0) * input.element_size() % _ROW_STRIDE_BYTES == 0
        and 0 < topk <= input.shape[1]
    )


def topk(
    input: torch.Tensor,
    topk: int,
    sorted: bool = False,
    begin: torch.Tensor | None = None,
    end: torch.Tensor | None = None,
    indices_type: torch.dtype = torch.int64,
    sorted_index: bool = False,
    hint: torch.Tensor | None = None,
    output_idx: torch.Tensor | None = None,
    output_idx_offset: torch.Tensor | None = None,
    idx_oob_fill_value: int = 2147483647,
    value_oob_fill_value: float = float("-inf"),
    return_value: bool = True,
    abort_when_nan_found: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Per row, the `topk` largest entries among columns [begin, end); missing slots get the OOB fill values."""
    kwargs = dict(
        sorted=sorted,
        begin=begin,
        end=end,
        indices_type=indices_type,
        sorted_index=sorted_index,
        hint=hint,
        output_idx=output_idx,
        output_idx_offset=output_idx_offset,
        idx_oob_fill_value=idx_oob_fill_value,
        value_oob_fill_value=value_oob_fill_value,
        return_value=return_value,
        abort_when_nan_found=abort_when_nan_found,
    )
    if _kernel_supports(input, topk, sorted):
        return _kernel_topk(input, topk, **kwargs)

    num_rows, num_cols = input.shape
    k = min(topk, num_cols)
    cols = torch.arange(num_cols, device=input.device)
    valid = torch.ones((num_rows, num_cols), dtype=torch.bool, device=input.device)
    if begin is not None:
        valid &= cols >= begin.unsqueeze(1)
    if end is not None:
        valid &= cols < end.unsqueeze(1)
    scores = input.float().masked_fill(~valid, float("-inf"))
    values, indices = torch.topk(scores, k, dim=-1, sorted=sorted or sorted_index)
    found = torch.gather(valid, 1, indices)
    if sorted_index:
        indices = torch.where(found, indices, num_cols).sort(dim=-1).values
        found = indices < num_cols
        values = torch.gather(scores, 1, indices.clamp(max=num_cols - 1))
    if output_idx_offset is not None:
        indices = indices + output_idx_offset.unsqueeze(1)
    indices = torch.where(found, indices, idx_oob_fill_value).to(indices_type)
    values = torch.where(found, values, value_oob_fill_value).to(input.dtype)
    if k < topk:
        pad = topk - k
        indices = torch.cat([indices, indices.new_full((num_rows, pad), idx_oob_fill_value)], dim=1)
        values = torch.cat([values, values.new_full((num_rows, pad), value_oob_fill_value)], dim=1)
    if output_idx is not None:
        output_idx.copy_(indices)
        indices = output_idx
    return (values if return_value else None), indices
