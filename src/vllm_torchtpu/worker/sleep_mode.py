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
"""Sleep-mode memory release helpers for TPU workers.

TorchTPU has no virtual-memory unmap API like CUDA's ``CuMemAllocator``. Sleep
releases HBM by swapping each tracked tensor's ``.data`` to a zero-element
tensor while keeping the Python tensor object in place (preserving ``dtype``,
``device``, and ``is_inference()``) and recording its pre-sleep shape (plus a
CPU backup for weights not in ``discardable`` and for all buffers) in
``SleepState`` for wake-up restoration.

Only non-empty model and draft tensors on the worker's device (``device_type``)
are tracked, leaving ``meta`` placeholders (for example quantized layers),
empty tensors, and host-resident tensors (for example CPU Engram embedding
tables) untouched. Callers pass deduplicated device KV cache tensors.

Distinct tensor wrappers sharing the same PyTorch storage (for example MTP
draft layers wrapping a shared ``lm_head``, or a reshaped scale buffer and
parameter in ``fused_moe_ep``) are grouped into a single ``WeightRecord`` so
wake-up restores one shared buffer and re-views each entry to its recorded
shape. Grouping keys on ``untyped_storage()._cdata`` (PyTorch's storage-object
identity key) so only tensors backed by the same storage object merge into one
record. Multiple tensors viewing different regions, strided layouts, or dtypes
of one storage (including disjoint slices, transposes, or dtype views) raise
``NotImplementedError``.
"""

from __future__ import annotations

import gc
import math
from collections.abc import Collection, Hashable, Iterable
from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True, slots=True)
class TensorRecord:
    """One tensor object and its pre-sleep shape."""

    tensor: torch.Tensor
    shape: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class WeightRecord:
    """One weight or buffer storage released during sleep.

    ``views[0]`` is the base tensor (preferring a non-parameter buffer when one
    is in the group so its physical layout is preserved on wake-up).
    """

    views: tuple[TensorRecord, ...]
    host_backup: torch.Tensor | None = None

    @property
    def shape(self) -> tuple[int, ...]:
        return self.views[0].shape

    @property
    def nbytes(self) -> int:
        return math.prod(self.shape) * self.views[0].tensor.dtype.itemsize


@dataclass(slots=True)
class SleepState:
    """Records captured during sleep for wake-up restoration."""

    weights: list[WeightRecord]
    kv_caches: list[TensorRecord]

    def weight_bytes(self) -> tuple[int, int]:
        """Return ``(total_bytes, backup_bytes)`` across recorded weight storages."""
        total = 0
        backed_up = 0
        for rec in self.weights:
            size = rec.nbytes
            total += size
            if rec.host_backup is not None:
                backed_up += size
        return total, backed_up


def _iter_model_tensors(
    model: nn.Module,
    draft_model: nn.Module | None,
    device_type: str,
) -> Iterable[tuple[torch.Tensor, bool]]:
    """Yield unique non-empty ``(tensor, is_parameter)`` pairs on ``device_type``."""
    seen: set[int] = set()
    modules = (model, draft_model) if draft_model is not None else (model,)
    for module in modules:
        for param in module.parameters():
            tid = id(param)
            if tid in seen or param.numel() == 0 or param.device.type != device_type:
                continue
            seen.add(tid)
            yield param, True
    for module in modules:
        for buf in module.buffers():
            tid = id(buf)
            if tid in seen or buf.numel() == 0 or buf.device.type != device_type:
                continue
            seen.add(tid)
            yield buf, False


def _storage_region_key(tensor: torch.Tensor) -> Hashable:
    """Key identifying a tensor's slice, layout, and dtype within its storage."""
    if tensor.is_contiguous():
        return (tensor.storage_offset(), tensor.numel(), tensor.dtype)
    return (
        tensor.storage_offset(),
        tuple(tensor.shape),
        tuple(tensor.stride()),
        tensor.dtype,
    )


def record_sleep_state(
    model: nn.Module,
    draft_model: nn.Module | None,
    kv_cache_tensors: Iterable[torch.Tensor],
    *,
    device_type: str,
    discardable: Collection[int] = (),
) -> SleepState:
    """Capture weight and KV cache metadata (and host backups) before release."""
    # Validate before allocating host backups so unsupported multi-region,
    # strided, or mixed-dtype storage views fail cleanly without partial CPU
    # copies.
    grouped: dict[int, list[tuple[torch.Tensor, bool]]] = {}
    storage_region: dict[int, tuple[Hashable, torch.Tensor]] = {}
    for tensor, is_param in _iter_model_tensors(model, draft_model, device_type):
        storage = tensor.untyped_storage()._cdata
        region = _storage_region_key(tensor)
        prev = storage_region.get(storage)
        if prev is not None and prev[0] != region:
            prev_t = prev[1]
            # TODO: Support restoring partial, strided, or mixed-dtype
            # multi-view aliases over one backing storage if a model introduces
            # one.
            raise NotImplementedError(
                "TPU sleep mode does not support multiple tensors viewing "
                "different regions, layouts, or dtypes of one backing storage "
                f"({prev_t.dtype} shape={tuple(prev_t.shape)} "
                f"stride={tuple(prev_t.stride())} offset={prev_t.storage_offset()} "
                f"and {tensor.dtype} shape={tuple(tensor.shape)} "
                f"stride={tuple(tensor.stride())} offset={tensor.storage_offset()})."
            )
        if prev is None:
            storage_region[storage] = (region, tensor)
        grouped.setdefault(storage, []).append((tensor, is_param))

    weights: list[WeightRecord] = []
    for entries in grouped.values():
        # Prefer a non-parameter buffer as lead (views[0]) so layers that stage
        # a reshaped base buffer and view the parameter onto it (for example
        # fused_moe_ep scale tables) preserve the buffer's physical shape.
        ordered = sorted(entries, key=lambda item: item[1])
        lead = ordered[0][0]
        all_params = all(is_param for _, is_param in ordered)
        discard = all_params and lead.untyped_storage().data_ptr() in discardable
        host_backup = None if discard else lead.detach().to("cpu")
        views = tuple(TensorRecord(t, tuple(t.shape)) for t, _ in ordered)
        weights.append(WeightRecord(views=views, host_backup=host_backup))

    kv_caches = [
        TensorRecord(tensor=tensor, shape=tuple(tensor.shape))
        for tensor in kv_cache_tensors
    ]

    return SleepState(weights=weights, kv_caches=kv_caches)


def _release_storage(tensor: torch.Tensor) -> None:
    # Preserve is_inference(): a bare .data swap flips the inference flag.
    with torch.inference_mode(tensor.is_inference()):
        tensor.data = torch.empty(0, dtype=tensor.dtype, device=tensor.device)


def release_sleep_state(state: SleepState) -> None:
    """Swap all recorded KV cache and weight tensors to zero-element storage."""
    for kv_record in state.kv_caches:
        _release_storage(kv_record.tensor)
    for weight_record in state.weights:
        for view in weight_record.views:
            _release_storage(view.tensor)
    # Ported from vllm/device_allocator/cumem.py (CuMemAllocator.sleep, vLLM v0.34.0).
    gc.collect()
