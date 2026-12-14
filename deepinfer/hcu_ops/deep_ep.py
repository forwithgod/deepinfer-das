# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""`deep_ep` on HCU: the installed HCU DeepEP plus the upstream buffer classes DeepInfer uses."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch
import torch.distributed as dist

from deepinfer.hcu_ops.import_hook import import_original

_deep_ep = import_original("deep_ep")
globals().update({name: getattr(_deep_ep, name) for name in dir(_deep_ep) if not name.startswith("__")})

EventHandle = _deep_ep.deep_ep_cpp.EventHandle


def get_physical_domain_size(group: dist.ProcessGroup) -> tuple[int, int]:
    """(number of domains, ranks per domain) of the peer-to-peer domain: HCUs talk over xGMI within one node."""
    ranks_per_node = min(group.size(), torch.cuda.device_count())
    return (group.size() + ranks_per_node - 1) // ranks_per_node, ranks_per_node


def get_num_rdma_alignment() -> int:
    return 128


def get_num_allocation_alignment() -> int:
    return 1 << 21


_FP8_SF_GROUP = 32  # Engram FP8 tables carry one UE8M0 scale per 32 values


class EngramBuffer:
    """Engram n-gram tables sharded by rows across the engram group, fetched by global row id.

    Upstream DeepEP reads remote rows over RDMA. Here every rank keeps its shard in GPU memory; a fetch all-gathers the
    row ids (padded to the largest batch in the group), each rank gathers the rows it owns, and one all-to-all returns them.
    Agreeing on that batch size syncs with the host, so a fetch runs eagerly and cannot be captured in a CUDA graph.
    """

    def __init__(self, group: dist.ProcessGroup, *, use_cpu_rdma_storage: bool = False, **_: Any) -> None:
        assert not use_cpu_rdma_storage, "HCU Engram tables live in GPU memory; set DEEPINFER_ENGRAM_FORCE_GPU_STORAGE"
        self.group = group
        self.rank, self.world_size = group.rank(), group.size()
        self.weights: list[torch.Tensor] = []
        self.sfs: list[torch.Tensor] | None = None

    @staticmethod
    def get_storage_size_hint(
        group: dist.ProcessGroup,
        num_entries_per_layer: Sequence[int],
        hidden_size: int,
        max_num_tokens: int,
        num_entries_per_token: int,
        dtype: torch.dtype,
        num_sf_packs: int = 0,
    ) -> tuple[int, int]:
        """(communication bytes, table bytes) per rank."""
        row_bytes = hidden_size * dtype.itemsize + (hidden_size // _FP8_SF_GROUP if dtype.itemsize == 1 else 0)
        num_layers = len(num_entries_per_layer)
        return group.size() * num_layers * max_num_tokens * num_entries_per_token * row_bytes * 2, sum(num_entries_per_layer) * row_bytes

    @staticmethod
    def get_theoretical_config(*_: Any) -> tuple[int, int, bool]:
        return 0, 0, False

    def set_config(
        self,
        num_entries_per_layer: Sequence[int],
        hidden_size: int,
        max_num_tokens: int,
        num_entries_per_token: int,
        dtype: torch.dtype,
        num_sf_packs: int = 0,
    ) -> None:
        self.num_entries_per_layer = list(num_entries_per_layer)
        self.hidden_size = hidden_size
        self.max_num_tokens = max_num_tokens
        self.num_entries_per_token = num_entries_per_token
        self.dtype = dtype

    def write(self, weights: Sequence[torch.Tensor], sfs: Sequence[torch.Tensor] | None = None) -> None:
        """Take this rank's shards: weights [rows, hidden]; for FP8, sfs [rows, hidden // 32] power-of-two FP32 scales."""
        assert len(weights) == len(self.num_entries_per_layer)
        for weight, rows in zip(weights, self.num_entries_per_layer, strict=True):
            assert weight.is_cuda and weight.shape == (rows, self.hidden_size), f"{weight.shape=}, {rows=}"
        self.weights = [weight.view(torch.uint8) if weight.element_size() == 1 else weight for weight in weights]
        if self.dtype.itemsize == 1:
            assert sfs is not None
            # Keep the UE8M0 exponent bytes only: the scales are exact powers of two.
            self.sfs = [(sf.view(torch.int32) >> 23).to(torch.uint8) for sf in sfs]
            for sf, rows in zip(self.sfs, self.num_entries_per_layer, strict=True):
                assert sf.shape == (rows, self.hidden_size // _FP8_SF_GROUP), f"{sf.shape=}"

    def _rows_per_layer(self, device: torch.device) -> torch.Tensor:
        if getattr(self, "_rows", None) is None:
            self._rows = torch.tensor(self.num_entries_per_layer, dtype=torch.int64, device=device).view(-1, 1, 1)
        return self._rows

    def destroy(self) -> None:
        self.weights, self.sfs = [], None

    def _exchange(self, tables: Sequence[torch.Tensor], local_index: torch.Tensor, owner: torch.Tensor) -> torch.Tensor:
        """Gather `tables[l][local_index[r, l]]` for every requesting rank r and return what this rank asked for."""
        send = torch.stack([table[local_index[:, layer]] for layer, table in enumerate(tables)], dim=1)
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv.view(self.world_size, -1), send.view(self.world_size, -1), group=self.group)
        # recv[src, layer, token, entry] is valid where src owns this rank's id.
        num_layers, num_tokens, num_entries = owner.shape
        layer = torch.arange(num_layers, device=owner.device).view(-1, 1, 1)
        token = torch.arange(num_tokens, device=owner.device).view(1, -1, 1)
        entry = torch.arange(num_entries, device=owner.device).view(1, 1, -1)
        return recv[owner, layer, token, entry]

    def fetch(self, hashes: torch.Tensor, num_padded_tokens: int | None = None, **_: Any) -> list[Callable[[], torch.Tensor]]:
        """hashes: [num_layers, num_tokens, num_entries_per_token] int32 global row ids.

        num_padded_tokens: a size every rank pads to this step; otherwise the ranks agree on the largest batch (a host sync).

        Returns one hook per layer yielding the BF16 embeddings [num_tokens, num_entries_per_token * hidden].
        """
        num_layers, num_tokens, num_entries = hashes.shape
        assert num_layers == len(self.weights) and num_entries == self.num_entries_per_token
        assert num_tokens <= self.max_num_tokens, f"{num_tokens=} > {self.max_num_tokens=}"
        rows = self._rows_per_layer(hashes.device)

        if num_padded_tokens is None:
            max_tokens = hashes.new_tensor(num_tokens, dtype=torch.int64)
            dist.all_reduce(max_tokens, op=dist.ReduceOp.MAX, group=self.group)
            num_padded_tokens = int(max_tokens)
        assert num_tokens <= num_padded_tokens, f"{num_tokens=} > {num_padded_tokens=}"
        padded = hashes.new_zeros((num_layers, num_padded_tokens, num_entries))
        padded[:, :num_tokens] = hashes
        padded = padded.long()
        requested = padded.new_empty((self.world_size, *padded.shape))
        dist.all_gather_into_tensor(requested, padded, group=self.group)

        owned = torch.div(requested, rows, rounding_mode="floor") == self.rank
        local_index = torch.where(owned, requested - self.rank * rows, 0)
        owner = torch.div(padded, rows, rounding_mode="floor")

        values = self._exchange(self.weights, local_index, owner)[:, :num_tokens]
        if self.sfs is None:
            embeds = values
        else:
            exponents = self._exchange(self.sfs, local_index, owner)[:, :num_tokens]
            scales = (exponents.to(torch.int32) << 23).view(torch.float32)
            groups = values.view(torch.float8_e4m3fn).float().unflatten(-1, (-1, _FP8_SF_GROUP))
            embeds = (groups * scales.unsqueeze(-1)).to(torch.bfloat16)
        embeds = embeds.reshape(num_layers, num_tokens, num_entries * self.hidden_size)
        return [lambda layer=layer: embeds[layer] for layer in range(num_layers)]


class _Unported:
    """Upstream DeepEP class without an HCU implementation yet; fails where it is constructed."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError(f"deep_ep.{type(self).__name__} has no HCU implementation")


class EPBuffer(_Unported):
    pass


class BucketBuffer(_Unported):
    pass


class BucketSession(_Unported):
    pass


class EPHandle(_Unported):
    pass
