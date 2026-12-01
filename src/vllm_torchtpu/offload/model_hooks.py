# SPDX-License-Identifier: Apache-2.0
"""Import-free registry for model-owned host-tier offload and PCP hooks.

Model directories register lazy ``"module:attr"`` targets from their
import-free ``register()`` hook so shared ``offload/`` and ``distributed/``
code never imports a model's experimental package directly.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any

_OFFLOAD_HOOKS: dict[str, Any] = {}
_WHOLE_STEP_PCP_ARCHS: set[str] = set()
_DMA_ROW_GATHER: Any = None
_AUTO_REGISTERED = False


def _resolve(target: Any) -> Any:
    if isinstance(target, str):
        module, sep, attr = target.partition(":")
        if not sep:
            raise ValueError(f"Expected 'module:attr' target, got {target!r}")
        obj = getattr(importlib.import_module(module), attr)
        return obj() if callable(obj) and attr == "get_offload_hooks" else obj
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


def register_whole_step_pcp_architectures(*architectures: str) -> None:
    """Register architectures that keep whole steps under PCP."""
    _WHOLE_STEP_PCP_ARCHS.update(architectures)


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
    return _resolve(target)


def get_default_offload_hooks() -> Any | None:
    """Return the first registered offload hooks (for worker helpers without vllm_config)."""
    if not _OFFLOAD_HOOKS:
        _ensure_registered()
    for target in _OFFLOAD_HOOKS.values():
        return _resolve(target)
    return None


def is_whole_step_pcp_architecture(vllm_config: Any) -> bool:
    """True when ``vllm_config`` names an architecture that keeps whole steps under PCP."""
    if not _WHOLE_STEP_PCP_ARCHS:
        _ensure_registered()
    arch = _architecture_of(vllm_config)
    return arch in _WHOLE_STEP_PCP_ARCHS if arch is not None else False


def get_dma_row_gather() -> Callable[..., Any]:
    """Return the registered byte-exact DMA row gather function."""
    if _DMA_ROW_GATHER is None:
        _ensure_registered()
    if _DMA_ROW_GATHER is None:
        raise RuntimeError("No DMA row gather implementation registered for tier check")
    return _resolve(_DMA_ROW_GATHER)
