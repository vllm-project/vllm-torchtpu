# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Import-free registry for model-owned host-tier offload hooks.

Model directories register lazy ``"module:attr"`` targets from their
import-free ``register()`` hook so shared ``offload/`` code never imports
a model's experimental package directly.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any

_OFFLOAD_HOOKS: dict[str, Any] = {}
_DMA_ROW_GATHER: Any = None
_AUTO_REGISTERED = False


def _resolve(target: Any, *, call: bool = False) -> Any:
    if isinstance(target, str):
        module, sep, attr = target.partition(":")
        if not sep:
            raise ValueError(f"Expected 'module:attr' target, got {target!r}")
        obj = getattr(importlib.import_module(module), attr)
        return obj() if call and callable(obj) else obj
    return target


def _ensure_registered() -> None:
    global _AUTO_REGISTERED
    if _AUTO_REGISTERED:
        return
    _AUTO_REGISTERED = True
    from vllm_torchtpu.models import MODEL_DIRECTORIES

    for name in MODEL_DIRECTORIES:
        pkg = importlib.import_module(f"vllm_torchtpu.models.{name}")
        fn = getattr(pkg, "register_offload_hooks", None)
        if callable(fn):
            fn()


def register_offload_hooks(
    architectures: tuple[str, ...] | list[str], target: Any
) -> None:
    """Register lazy offload hooks for ``architectures``."""
    for arch in architectures:
        _OFFLOAD_HOOKS[arch] = target


def register_dma_row_gather(target: Any) -> None:
    """Register the byte-exact Pallas DMA row gather callable for tier check."""
    global _DMA_ROW_GATHER
    _DMA_ROW_GATHER = target


def _architecture_of(vllm_config: Any) -> str | None:
    model_config = getattr(vllm_config, "model_config", None)
    arch = getattr(model_config, "architecture", None)
    return arch if isinstance(arch, str) else None


def get_offload_hooks(vllm_config: Any) -> Any | None:
    """Return resolved offload hooks for ``vllm_config``, or ``None``."""
    if not _OFFLOAD_HOOKS:
        _ensure_registered()
    arch = _architecture_of(vllm_config)
    if arch is None:
        return None
    target = _OFFLOAD_HOOKS.get(arch)
    if target is None:
        return None
    return _resolve(target, call=True)


def get_default_offload_hooks() -> Any | None:
    """Return the first registered offload hooks (for worker helpers)."""
    if not _OFFLOAD_HOOKS:
        _ensure_registered()
    for target in _OFFLOAD_HOOKS.values():
        return _resolve(target, call=True)
    return None


def get_dma_row_gather() -> Callable[..., Any]:
    """Return the registered byte-exact DMA row gather function."""
    if _DMA_ROW_GATHER is None:
        _ensure_registered()
    if _DMA_ROW_GATHER is None:
        raise RuntimeError("No DMA row gather implementation registered for tier check")
    return _resolve(_DMA_ROW_GATHER)
