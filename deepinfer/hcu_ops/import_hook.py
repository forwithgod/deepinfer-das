# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Redirect imports of SM100-only kernel libraries to their HCU adapters.

Installed from `deepinfer/__init__.py` before any model module is imported, so it must not import torch itself.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.util
import sys
from types import ModuleType

# Upstream module name -> HCU adapter module. HCU ships its own `deepgemm` with a different API, never `deep_gemm`.
_REDIRECTS = {
    "deep_gemm": "deepinfer.hcu_ops.deep_gemm",
    # HCU DeepEP has the dispatch/combine `Buffer`; the adapter adds the upstream buffer classes DeepInfer uses.
    "deep_ep": "deepinfer.hcu_ops.deep_ep",
    # HCU DeepSelect takes BF16 rows with 1024-byte strides only; other inputs fall back to torch.
    "deep_select.interface": "deepinfer.hcu_ops.deep_select",
}


class _AliasLoader(importlib.abc.Loader):
    def __init__(self, target: str) -> None:
        self.target = target

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> ModuleType:
        return importlib.import_module(self.target)

    def exec_module(self, module: ModuleType) -> None:
        pass


class _RedirectFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname: str, path: object, target: object = None) -> importlib.machinery.ModuleSpec | None:
        redirect = _REDIRECTS.get(fullname)
        if redirect is None:
            return None
        return importlib.util.spec_from_loader(fullname, _AliasLoader(redirect))


def import_original(name: str) -> ModuleType:
    """Import the installed module `name` itself, bypassing the redirect (for adapters that extend it)."""
    if name in _originals:
        return _originals[name]
    parent, _, _ = name.rpartition(".")
    search_path = importlib.import_module(parent).__path__ if parent else None
    for finder in sys.meta_path:
        if isinstance(finder, _RedirectFinder) or not hasattr(finder, "find_spec"):
            continue
        spec = finder.find_spec(name, search_path)
        if spec is not None:
            break
    else:
        raise ModuleNotFoundError(name)
    module = importlib.util.module_from_spec(spec)
    _originals[name] = module
    # Submodules (`deep_ep.buffer`, ...) import through the package name, so it must point at the original while it executes.
    redirected = sys.modules.get(name)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        if redirected is not None:
            sys.modules[name] = redirected
    return module


_originals: dict[str, ModuleType] = {}


def install() -> None:
    if not any(isinstance(finder, _RedirectFinder) for finder in sys.meta_path):
        sys.meta_path.insert(0, _RedirectFinder())
