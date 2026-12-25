# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""TPU event fencing for vLLM's `ShmTensorArena` slot retirement.

On non-CUDA platforms, vLLM 0.34.0 skips `cudaHostRegister` (`_pinned = False`)
so `ShmTensorArena.flush_releases()` assumes H2D transfers are synchronous and
releases shared-memory slots immediately once the Python tensor is collected.
TorchTPU's `non_blocking=True` uploads read the host buffer asynchronously on
`pjrt-tpu-tasks`, so retiring a slot without a TPU event fence lets the writer
overwrite live pixels while `XlaLinearize` / `TransferToDevice` is in flight.

This patch records a `torch.tpu.Event` in `ShmTensorArena.flush_releases()` and
keeps each retired slot in `_deferred_releases` until `event.query()` confirms
all prior device transfers have completed. When `torch.tpu.Event` is unavailable
(CPU tests or non-TPU processes), slot release degrades safely to immediate
retirement.
"""

from __future__ import annotations

from typing import Any

import torch
from vllm.distributed.device_communicators import shm_tensor_arena

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# TODO(vllm-project/vllm): Remove this patch once vLLM's ShmTensorArena fences
# non-CUDA async H2D transfers via a platform-generic event hook.
UPSTREAM_FLUSH_RELEASES = shm_tensor_arena.ShmTensorArena.flush_releases
UPSTREAM_RECORD_RELEASE_EVENT = shm_tensor_arena.ShmTensorArena._record_release_event


def _record_tpu_release_event(
    self: shm_tensor_arena.ShmTensorArena,
) -> Any | None:
    """Record a TPU stream event ordered after prior async H2D uploads.

    `torch.tpu.Event` may be a class or a callable factory (for example,
    torch_tpu's decorated factory returning a `torch.Event`). Returns None when
    `torch.tpu.Event` is absent or recording fails (e.g. on CPU-only tests or a
    process with no initialized TPU runtime).
    """
    tpu_mod = getattr(torch, "tpu", None)
    event_factory = getattr(tpu_mod, "Event", None)
    if not callable(event_factory):
        return None
    try:
        event = event_factory()
        event.record()
        return event
    except Exception as exc:
        logger.warning_once(
            "ShmTensorArena TPU release-event fencing unavailable (%s); "
            "falling back to immediate slot release.",
            exc,
        )
        return None


def _flush_releases_with_tpu_fence(self: shm_tensor_arena.ShmTensorArena) -> None:
    """Retire arena slots only after their recorded TPU event completes.

    Adapted from `vllm.distributed.device_communicators.shm_tensor_arena.
    ShmTensorArena.flush_releases` (vLLM 0.34.0). Cannot simply wrap upstream's
    method because upstream gates `_record_release_event()` on `self._pinned`
    (which is always False on non-CUDA), and setting `self._pinned = True`
    would make `__del__()` call `current_platform.cudart().cudaHostUnregister()`.
    """
    if self._deferred_releases:
        still_pending = []
        for deferred_event, idxs in self._deferred_releases:
            if deferred_event.query():
                self._mark_released(idxs)
            else:
                still_pending.append((deferred_event, idxs))
        self._deferred_releases = still_pending

    if not self._pending_release:
        return
    # Drain in place with atomic pops; never rebind `_pending_release` because
    # `get_tensor()` finalizers bind directly to this list instance.
    idxs = []
    while self._pending_release:
        idxs.append(self._pending_release.pop())

    event = self._record_release_event()
    if event is None:
        self._mark_released(idxs)
    else:
        self._deferred_releases.append((event, idxs))


def patch_shm_arena_tpu_fence() -> None:
    """Install TPU event fencing on `ShmTensorArena.flush_releases`."""
    arena_cls = shm_tensor_arena.ShmTensorArena
    arena_cls._record_release_event = _record_tpu_release_event
    arena_cls.flush_releases = _flush_releases_with_tpu_fence
