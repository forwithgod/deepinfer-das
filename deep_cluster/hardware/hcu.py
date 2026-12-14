# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Hygon HCU discovery using the KFD topology in sysfs only."""

from __future__ import annotations

import functools
from pathlib import Path


def _path(root: Path, absolute: str) -> Path:
    return root / absolute.lstrip("/")


def _read_properties(path: Path) -> dict[str, str]:
    try:
        lines = path.read_text().splitlines()
    except OSError as error:
        raise OSError(f"cannot read {path}: {error}") from error
    return dict(line.split(maxsplit=1) for line in lines if " " in line)


@functools.cache
def _gpu_nodes(*, _root: Path = Path("/")) -> tuple[dict[str, str], ...]:
    """KFD nodes that are GPUs (CPU nodes report simd_count 0), ordered like HIP device indices."""
    nodes_dir = _path(_root, "/sys/class/kfd/kfd/topology/nodes")
    if not nodes_dir.is_dir() or not _path(_root, "/dev/kfd").exists():
        return ()
    try:
        node_dirs = sorted((path for path in nodes_dir.iterdir() if path.name.isdigit()), key=lambda path: int(path.name))
    except OSError as error:
        raise OSError(f"cannot enumerate {nodes_dir}: {error}") from error
    nodes = (_read_properties(node / "properties") for node in node_dirs if (node / "properties").is_file())
    return tuple(props for props in nodes if int(props.get("simd_count", "0")) > 0)


def device_ids(*, _root: Path = Path("/")) -> tuple[str, ...]:
    return tuple(str(index) for index in range(len(_gpu_nodes(_root=_root))))


def is_available(*, _root: Path = Path("/")) -> bool:
    return bool(_gpu_nodes(_root=_root))


def physical_device_count(*, _root: Path = Path("/")) -> int:
    return len(_gpu_nodes(_root=_root))


def device_numa_node(index: int, *, _root: Path = Path("/")) -> int:
    nodes = _gpu_nodes(_root=_root)
    if index >= len(nodes):
        raise IndexError(f"no hcu device at index {index}")
    minor = nodes[index].get("drm_render_minor")
    path = _path(_root, f"/sys/class/drm/renderD{minor}/device/numa_node")
    if minor is None or not path.is_file():
        raise RuntimeError(f"NUMA metadata is unavailable for hcu device {index}")
    try:
        return int(path.read_text().strip(), 0)
    except OSError as error:
        raise OSError(f"cannot read NUMA node from {path}: {error}") from error
    except ValueError as error:
        raise ValueError(f"cannot parse NUMA node from {path}: {error}") from error


def gfx_target_version(*, index: int = 0, _root: Path = Path("/")) -> int | None:
    """KFD gfx target version, e.g. 90308 for gfx938."""
    nodes = _gpu_nodes(_root=_root)
    if index >= len(nodes):
        return None
    return int(nodes[index].get("gfx_target_version", "0"))
