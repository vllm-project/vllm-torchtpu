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
"""Host-side helpers for the VPS verify path.

All levers here are host-only and do not change compiled device programs:

- ``VLLM_TPU_L4_SAMP_FB_ORDER`` (inline in ``tpu_runner.py``): skips the
  redundant top-k candidate check on the fallback path, where the fallback
  eligibility check already determines whether the chunk uses VPS.
- ``VLLM_TPU_L4_SAMP_SNAP`` (``SampSnap``): caches per-batch VPS host-built
  inputs (fallback row count ``F``, padded sampling-parameter uploads, and
  ``num_active`` upload) and invalidates whenever ``InputBatch.add_request``
  runs or the ``InputBatch`` object changes.
- ``VLLM_TPU_L4_VPS_STATS_ASYNC`` (``AsyncCounts``): copies periodic
  ``VPS_FALLBACK`` counter tensors to the host non-blockingly behind a device
  event, logging them on a later chunk once the copy completes.
"""

from __future__ import annotations

import collections
from collections.abc import Callable
from typing import Any

import torch

MISS = object()


def _event() -> Any:
    """Record a TPU event behind work enqueued so far."""
    ev = torch.tpu.Event()
    ev.record()
    return ev


class AsyncCounts:
    """Non-blocking D2H copies of small device counter tensors gated on events."""

    __slots__ = ("pending", "_event_fn")

    def __init__(self, event_fn: Callable[[], Any] | None = None) -> None:
        self.pending: collections.deque[tuple[Any, torch.Tensor, torch.Tensor, Any]] = (
            collections.deque()
        )
        self._event_fn = event_fn

    def issue(self, tag: Any, dev: torch.Tensor) -> None:
        host = dev.to("cpu", non_blocking=True)
        ev_fn = self._event_fn or _event
        self.pending.append((tag, dev, host, ev_fn()))

    def ready(self, wait: bool = False) -> list[tuple[Any, list[Any]]]:
        out: list[tuple[Any, list[Any]]] = []
        while self.pending:
            tag, _dev, host, ev = self.pending[0]
            if wait:
                ev.synchronize()
            elif not ev.query():
                break
            self.pending.popleft()
            out.append((tag, host.tolist()))
        return out


class _Entry:
    __slots__ = ("rows", "params")

    def __init__(self) -> None:
        self.rows: dict[int, int | None] = {}
        self.params: dict[
            tuple[int, torch.dtype, Any],
            tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        ] = {}


class SampSnap:
    """Per-batch cache of VPS verify host-built inputs.

    Keyed by ``(tuple(req_ids[s:e]), s, e)``. Since a request's sampling rows
    are written only by ``InputBatch.add_request`` (``swap_states`` and
    ``condense`` move rows alongside their request IDs), wrapping the live
    batch's ``add_request`` invalidates the cache on any batch addition.
    """

    def __init__(self, cap: int = 64) -> None:
        self.cap = cap
        self._batch: Any = None
        self._d: dict[tuple[tuple[Any, ...], int, int], _Entry] = {}
        self._nact: dict[int, torch.Tensor] = {}
        self.gen = 0

    def invalidate(self) -> None:
        self.gen += 1
        self._d.clear()

    def _watch(self, batch: Any) -> None:
        if batch is self._batch:
            return
        orig = batch.add_request
        snap = self

        def snap_add_request(*args: Any, **kwargs: Any) -> Any:
            snap.invalidate()
            return orig(*args, **kwargs)

        batch.add_request = snap_add_request
        self._batch = batch
        self.invalidate()

    def _entry(self, batch: Any, s: int, e: int) -> _Entry:
        self._watch(batch)
        key = (tuple(batch.req_ids[s:e]), s, e)
        ent = self._d.get(key)
        if ent is None:
            if len(self._d) >= self.cap:
                self._d.pop(next(iter(self._d)))
            ent = self._d[key] = _Entry()
        return ent

    def get_rows(self, runner: Any, s: int, e: int) -> Any:
        """Cached fallback row count ``F`` for ``[s, e)``, or ``MISS``."""
        return self._entry(runner.input_batch, s, e).rows.get(runner._vps_fb_max, MISS)

    def put_rows(self, runner: Any, s: int, e: int, rows: int | None) -> None:
        self._entry(runner.input_batch, s, e).rows[runner._vps_fb_max] = rows

    def params(
        self,
        runner: Any,
        s: int,
        e: int,
        padded: int,
        dtype: torch.dtype,
        device: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Cached padded ``(temperature, top_k, top_p)`` device uploads."""
        ent = self._entry(runner.input_batch, s, e)
        key = (padded, dtype, device)
        got = ent.params.get(key)
        if got is None:
            got = ent.params[key] = runner._padded_sampling_params(
                s, e, padded, dtype, device
            )
        return got

    def num_active(self, runner: Any, n: int) -> torch.Tensor:
        """Cached ``[n]`` int32 device upload for ``vp_verify_fb``."""
        got = self._nact.get(n)
        if got is None:
            if len(self._nact) >= 4 * self.cap:
                self._nact.clear()
            got = self._nact[n] = runner._upload_unless_unchanged(
                "vps_num_active", torch.tensor([n], dtype=torch.int32)
            )
        return got
