# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experimental raw DMA for packed Engram rows and host hash downloads.

Upload lifecycle adapted from vllm-project/vllm-torchtpu PR #2256,
common/host_transfer.py. Downloads rebind each producer's PJRT buffer.
"""

import ctypes
import math
from typing import Any

import numpy as np
import torch
from torch_tpu._internal import sync
from torch_tpu._internal.compile import tpu_torch_compile
from tpu_sync.api.torch import raw_transfer

from vllm_torchtpu.tracing.annotation import TraceAnnotation


def _host_words(buffer: Any, num_words: int) -> torch.Tensor:
    owner = (ctypes.c_uint8 * buffer.size_bytes).from_address(buffer.data_ptr)
    return torch.frombuffer(owner, dtype=torch.uint8)[: num_words * 4].view(torch.int32)


def _hash_layout(
    shape: tuple[int, ...], layout: Any
) -> tuple[list[int], list[int], list[int]]:
    order, tiles, element_bits = layout
    rank = len(shape)
    if sorted(order) != list(range(rank)) or element_bits not in (0, 32):
        raise NotImplementedError(f"Unsupported Engram hash layout: {layout}")
    if len(tiles) > 1:
        raise NotImplementedError(f"Unsupported Engram hash tiles: {layout}")
    tile = list(tiles[0]) if tiles else []
    if len(tile) > rank or any(size <= 0 for size in tile):
        raise NotImplementedError(f"Unsupported Engram hash tile: {layout}")
    major = list(reversed(order))
    tiled_axes = list(reversed(order[: len(tile)]))
    sizes = dict(zip(tiled_axes, tile))
    outer = [-(-shape[dim] // sizes.get(dim, 1)) for dim in major]
    permutation = []
    for dim in range(rank):
        permutation.append(major.index(dim))
        if dim in sizes:
            permutation.append(rank + tiled_axes.index(dim))
    padded = [outer[major.index(dim)] * sizes.get(dim, 1) for dim in range(rank)]
    return outer + tile, permutation, padded


class PreparedEngramUpload:
    """One immutable device allocation, its host storage and consumer lifetime.

    The device tensor has ``shape`` in its own device layout, so a
    ``[tokens, words]`` slot reaches the compiled stage as it is: a 1-D slot
    viewed as ``[tokens, words]`` costs a relayout program on every step.
    ``acquire()`` returns the words in logical (row-major) order; ``start()``
    places them at their physical offsets in the DMA buffer.
    """

    def __init__(self, shape: tuple[int, ...], device: torch.device) -> None:
        num_words = math.prod(shape)
        probe = torch.arange(num_words, dtype=torch.int32, device="cpu")
        probe.bitwise_xor_(0x13579BDF)
        self.device = probe.view(shape).to(device)
        layout = tpu_torch_compile.get_device_layout_if_materialized(self.device)
        if layout is None:
            raise RuntimeError("Engram raw DMA requires a materialized int32 buffer")
        physical_shape, permutation, padded = _hash_layout(shape, layout)
        physical_words = math.prod(physical_shape)
        self.host_buffer = raw_transfer.RawHostBuffer(physical_words * 4)
        self.transfer = raw_transfer.PreparedTorchRawTransfer(
            self.device, self.host_buffer, unsafe_skip_buffer_lock=False
        )
        physical = _host_words(self.host_buffer, physical_words)
        tiles = physical.numpy().reshape(physical_shape).transpose(permutation)
        self._crop = tuple(slice(0, size) for size in shape)
        if tiles.flags.c_contiguous and list(padded[1:]) == list(shape[1:]):
            # Physical order is logical order: the host writes in place.
            self.host_words = physical[:num_words]
            self._tiles = self._padded = None
        else:
            self.host_words = torch.empty(num_words, dtype=torch.int32)
            self._tiles = tiles
            self._padded = np.zeros(padded, dtype=np.int32)
        self.transfer.d2h()
        if not torch.equal(self._logical_from_host(), probe):
            raise RuntimeError("Engram raw layout validation failed")
        self.pending: Any = None
        self.consumers: list[torch.Tensor] = []
        self.needs_consumer = False

    def _logical_from_host(self) -> torch.Tensor:
        if self._tiles is None:
            return self.host_words
        np.copyto(self._padded.reshape(self._tiles.shape), self._tiles)
        return torch.from_numpy(self._padded[self._crop].reshape(-1))

    def _place_host_words(self) -> None:
        if self._tiles is not None:
            words = self.host_words.numpy().reshape(self._padded[self._crop].shape)
            np.copyto(self._padded[self._crop], words)
            np.copyto(self._tiles, self._padded.reshape(self._tiles.shape))

    def acquire(self) -> torch.Tensor:
        self.wait()
        return self.host_words

    def release_consumers(self) -> None:
        if self.consumers:
            with TraceAnnotation("engram::slot_consumer_wait"):
                sync.synchronize(tensors=self.consumers, wait=True)
            self.consumers = []

    def start(self) -> None:
        if self.needs_consumer:
            raise RuntimeError("Record the Engram consumer before overwriting its slot")
        self.release_consumers()
        self._place_host_words()
        with TraceAnnotation("engram::h2d_submit"):
            self.pending = self.transfer.h2d_async()

    def wait(self) -> None:
        if self.pending is not None:
            with TraceAnnotation("engram::h2d_wait"):
                self.pending.wait()
            self.pending = None

    def activate(self) -> None:
        self.wait()
        self.needs_consumer = True

    def record_consumers(self, tensors: list[torch.Tensor]) -> None:
        if self.needs_consumer:
            if not tensors:
                raise ValueError("Engram slot reuse requires a consumer output")
            self.consumers = tensors
            self.needs_consumer = False

    def copy_from(self, words: torch.Tensor) -> None:
        if words.shape != self.host_words.shape:
            raise ValueError("Engram upload must match the slot's token bucket")
        self.acquire().copy_(words)
        self.start()
        self.wait()


class _DownloadBuffer:
    """Host storage of one hash shape and layout, and the reorder into its
    logical order, both reused by every download of that shape."""

    def __init__(self, shape: tuple[int, ...], layout: Any) -> None:
        self.shape = shape
        self.layout = layout
        self.physical_shape, self.permutation, self.padded = _hash_layout(shape, layout)
        self.physical_words = math.prod(self.physical_shape)
        self.buffer = raw_transfer.RawHostBuffer(self.physical_words * 4)
        self.result: torch.Tensor | None = None
        self.tiles = self.logical = None

    def bind_views(self) -> None:
        """Views of the host storage; a transfer must have bound (allocated)
        it first."""
        words = _host_words(self.buffer, self.physical_words)
        tiles = words.numpy().reshape(self.physical_shape).transpose(self.permutation)
        crop = tuple(slice(0, size) for size in self.shape)
        if tiles.flags.c_contiguous:
            self.result = words.view(self.padded)[crop]
            return
        # Reordering tiles needs a copy: into a reused destination, as numpy's
        # strided copy rather than a chain of per-step tensor ops.
        logical = torch.empty(self.padded, dtype=words.dtype)
        self.tiles = tiles
        self.logical = logical.numpy().reshape(tiles.shape)
        self.result = logical[crop]


class EngramHashDownload:
    """Reuse host storage, rebinding the changing device producer on every call.

    The returned CPU view is valid until the next download of the same bucket.
    Model forwards and their host gathers must be submitted serially.
    """

    def __init__(self) -> None:
        self._buffers: dict[tuple[torch.device, tuple[int, ...]], _DownloadBuffer] = {}

    def copy_to_host(self, hashes: torch.Tensor) -> torch.Tensor:
        if hashes.device.type == "cpu":
            return hashes
        if hashes.numel() == 0:
            return torch.empty(hashes.shape, dtype=hashes.dtype, device="cpu")
        if hashes.dtype != torch.int32:
            raise TypeError("Engram raw hash download requires int32 hashes")
        sync.synchronize(tensors=[hashes], wait=True)
        layout = tpu_torch_compile.get_device_layout_if_materialized(hashes)
        if layout is None:
            raise RuntimeError(
                "Engram raw hash download requires a materialized buffer"
            )
        key = (hashes.device, tuple(hashes.shape))
        storage = self._buffers.get(key)
        if storage is None or storage.layout != layout:
            storage = self._buffers[key] = _DownloadBuffer(key[1], layout)
        # Rebind each step: compiled hashes may use a new device allocation.
        # Binding allocates RawHostBuffer before bind_views views it.
        transfer = raw_transfer.PreparedTorchRawTransfer(
            hashes, storage.buffer, unsafe_skip_buffer_lock=False
        )
        if storage.result is None:
            storage.bind_views()
        with TraceAnnotation("engram::hash_d2h"):
            transfer.d2h()
        if storage.tiles is not None:
            np.copyto(storage.logical, storage.tiles)
        return storage.result
