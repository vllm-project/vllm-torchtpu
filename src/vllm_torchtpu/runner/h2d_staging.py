# SPDX-License-Identifier: Apache-2.0
"""Standalone async H2D host-buffer lifetime tracking and recycling pool.

Ported from 6279bac315 (#2250 / #2708) into a dedicated runner helper module so
`layers/core/attention_metadata.py` stays untouched. Supports both single-fence
staging and `VLLM_TPU_PREP_PINGPONG` two-slot fencing.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

_DEFAULT_MAX_H2D_BUFFERS = 64


def _noop_release() -> None:
    pass


def init_h2d_staging(runner: Any) -> None:
    """Initialize H2D staging lifetime tracking fields on `runner`."""
    runner._unfenced_h2d_sources = []
    runner._fenced_h2d_sources = []
    runner._fenced_h2d_sources_by_slot = [[], []]
    runner._free_h2d_sources = {}
    runner._registered_h2d_sources = set()


def _ensure_state(runner: Any) -> None:
    if not hasattr(runner, "_unfenced_h2d_sources"):
        init_h2d_staging(runner)


def _recycle_h2d_source(runner: Any, host: torch.Tensor) -> None:
    """Put a registered `zeros_h2d_source` buffer back on the free list."""
    key = (host.numel(), host.dtype)
    free = runner._free_h2d_sources.pop(key, None)
    if free is None:
        free = []
    free.append(host)
    runner._free_h2d_sources[key] = free


def release_unstaged_h2d_source(runner: Any, host: torch.Tensor) -> None:
    """Return a `zeros_h2d_source` buffer that was filled but never uploaded."""
    _ensure_state(runner)
    if id(host) in runner._registered_h2d_sources:
        _recycle_h2d_source(runner, host)


def stage_h2d_upload(runner: Any, host: torch.Tensor) -> torch.Tensor:
    """`host.to(runner.device, non_blocking=True)`, keeping `host` alive until
    the runner's next input-staging fence has been synchronized.
    """
    _ensure_state(runner)
    if hasattr(host, "is_contiguous") and not host.is_contiguous():
        host = host.contiguous()
    if id(host) in runner._registered_h2d_sources:

        def release_cb() -> None:
            _recycle_h2d_source(runner, host)
    else:
        release_cb = _noop_release
    runner._unfenced_h2d_sources.append((host, release_cb))
    return host.to(runner.device, non_blocking=True)


def zeros_h2d_source(
    runner: Any,
    numel: int,
    dtype: torch.dtype = torch.int32,
    max_buffers: int = _DEFAULT_MAX_H2D_BUFFERS,
) -> torch.Tensor:
    """Return a zeroed 1D CPU buffer of `(numel, dtype)`, recycling one
    released by `release_h2d_fence` when available.
    """
    _ensure_state(runner)
    free = runner._free_h2d_sources.get((numel, dtype))
    if free:
        buf = free.pop().zero_()
        if id(buf) in runner._registered_h2d_sources:
            return buf
    else:
        buf = torch.zeros((numel,), dtype=dtype, device="cpu")
    if len(runner._registered_h2d_sources) >= max_buffers:
        for old_key, old_free in list(runner._free_h2d_sources.items()):
            if old_free:
                evicted = old_free.pop(0)
                if not old_free:
                    del runner._free_h2d_sources[old_key]
                runner._registered_h2d_sources.discard(id(evicted))
                break
    if len(runner._registered_h2d_sources) < max_buffers:
        runner._registered_h2d_sources.add(id(buf))
    return buf


def record_h2d_fence(runner: Any, slot: int | None = None) -> None:
    """Move all unfenced H2D host sources under the fence just recorded."""
    _ensure_state(runner)
    unfenced: list[tuple[torch.Tensor, Callable[[], None]]] = runner._unfenced_h2d_sources
    if not unfenced:
        return
    if slot is not None:
        runner._fenced_h2d_sources_by_slot[slot].extend(unfenced)
    else:
        runner._fenced_h2d_sources.extend(unfenced)
    unfenced.clear()


def release_h2d_fence(runner: Any, slot: int | None = None) -> None:
    """Release H2D host sources covered by the fence that just synchronized."""
    _ensure_state(runner)
    if slot is not None:
        bucket = runner._fenced_h2d_sources_by_slot[slot]
    else:
        bucket = runner._fenced_h2d_sources
    if not bucket:
        return
    for _, release_cb in bucket:
        release_cb()
    bucket.clear()
