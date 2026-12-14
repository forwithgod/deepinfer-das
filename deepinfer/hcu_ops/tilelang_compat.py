# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""TileLang language features the SM100 kernels use that the HCU TileLang build lacks, as no-ops."""

from __future__ import annotations

import tilelang.language as T


@T.macro
def _noop() -> None:
    T.evaluate(0)


@T.macro
def _noop_annotation(value: int) -> None:
    T.evaluate(0)


def install() -> None:
    # Programmatic dependent launch does not exist on HCU: kernels simply run in stream order.
    for name in ("pdl_sync", "pdl_trigger"):
        if not hasattr(T, name):
            setattr(T, name, _noop)
    # An occupancy hint only.
    if not hasattr(T, "annotate_min_blocks_per_sm"):
        T.annotate_min_blocks_per_sm = _noop_annotation
