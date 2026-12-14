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
"""Multi-threaded host copies of large multimodal tensors on their way to the workers.

The pixels of a multimodal request are copied twice on the host after the API
server hands them over: EngineCore writes each large item into the shared-memory
tensor arena (`ShmTensorArena.write_tensor`, with `--enable-shm-tensor-arena`),
and every TP worker concatenates a batch's items into one tensor before its
upload (`MultiModalFlatField._reduce_data`). Both are one-thread `copy_`s: on
a v7x host 6.0 ms to write a 32 MB item and 3-5 ms for each worker to
concatenate a 36 MB batch. Here both run as 4 MiB NumPy copies on
`host_parallel`'s pool; on 16 CPUs of a v6e host that takes the write from 2.0
to 0.9 ms and the concatenation of 35 MiB from 3.8 to 1.6 ms. The copies move
bytes, so the tensors are unchanged.

`write_tensor` is a drop-in for its namesake in `vllm.distributed.
device_communicators.shm_tensor_arena` of vLLM 0.34.0 (the tests pin the
upstream sources by hash), written to move there unchanged.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence

import numpy as np
import torch
from vllm.distributed.device_communicators import shm_tensor_arena
from vllm.multimodal import inputs

from vllm_torchtpu import host_parallel

# TODO(https://github.com/vllm-project/vllm/issues/71938): delete this module
# once vLLM pools these copies; the source pins in its tests fail when either
# upstream function changes.

# The upstream code this module reproduces or wraps; the tests pin their sources.
UPSTREAM_WRITE_TENSOR = shm_tensor_arena.ShmTensorArena.write_tensor
UPSTREAM_FLAT_REDUCE_DATA = inputs.MultiModalFlatField._reduce_data

CHUNK_BYTES = 4 << 20
# Smaller copies stay on the caller's thread: the arena takes items from 8 MB.
MIN_PARALLEL_BYTES = 8 << 20


def copy_bytes_(pairs: Sequence[tuple[torch.Tensor, torch.Tensor]]) -> None:
    """`dst.copy_(src)` for each pair of equal-length 1-D uint8 CPU tensors.

    Large totals are split into `CHUNK_BYTES` NumPy copies on `host_parallel`'s
    pool, which release the GIL and start no OpenMP team.
    """
    if sum(src.numel() for _, src in pairs) < MIN_PARALLEL_BYTES:
        for dst, src in pairs:
            dst.copy_(src)
        return
    arrays = [(dst.numpy(), src.numpy()) for dst, src in pairs]
    host_parallel.run_all(
        functools.partial(np.copyto, dst[i : i + CHUNK_BYTES], src[i : i + CHUNK_BYTES])
        for dst, src in arrays
        for i in range(0, src.size, CHUNK_BYTES)
    )


def concat_rows(
    tensors: Sequence[torch.Tensor], *, pin_memory: bool = False
) -> torch.Tensor:
    """`torch.cat(tensors)` of CPU tensors of one dtype and row shape, copied
    by `copy_bytes_`."""
    out = tensors[0].new_empty(
        (sum(x.shape[0] for x in tensors), *tensors[0].shape[1:]),
        pin_memory=pin_memory,
    )
    flat_out = out.view(-1).view(torch.uint8)
    pairs, offset = [], 0
    for x in tensors:
        flat = x.contiguous().view(-1).view(torch.uint8)
        pairs.append((flat_out[offset : offset + flat.numel()], flat))
        offset += flat.numel()
    copy_bytes_(pairs)
    return out


def write_tensor(self: shm_tensor_arena.ShmTensorArena, t: torch.Tensor) -> int | None:
    """Copy tensor bytes into a free slot; return slot idx or None
    (caller must then fall back to the default pickle path)."""
    nbytes = t.numel() * t.element_size()
    if nbytes > self.slot_bytes:
        return None
    try:
        # Computed before claiming a slot: exotic tensors (e.g. conjugate
        # bit set) raise RuntimeError here, same as `_reduce_tensor`'s
        # identical view -- fail before claiming, not after.
        src = t.detach().reshape(-1).view(torch.uint8)
    except RuntimeError:
        return None
    shm_tensor_arena.memory_fence()
    for probe in range(self.n_slots):
        idx = (self._next_slot + probe) % self.n_slots
        with self._meta(idx) as meta:
            free = meta[0] == 0 or sum(meta[1:]) == self.n_reader
            if not free:
                continue
            meta[0] = 0  # claim
        slot_mv = self._slot(idx, nbytes)
        try:
            dst = torch.frombuffer(slot_mv, dtype=torch.uint8, count=nbytes)
            copy_bytes_([(dst, src)])
        finally:
            slot_mv.release()
        with self._meta(idx) as meta:
            for i in range(1, self.n_reader + 1):
                meta[i] = 0
            shm_tensor_arena.memory_fence()
            meta[0] = 1
            shm_tensor_arena.memory_fence()
        self._next_slot = (idx + 1) % self.n_slots
        return idx
    self._fallbacks += 1
    if self._fallbacks == 1 or self._fallbacks % 100 == 0:
        shm_tensor_arena.logger.info(
            "ShmTensorArena: no free slot (%d bytes, %d fallbacks so far); "
            "falling back to the out-of-band pickle path.",
            nbytes,
            self._fallbacks,
        )
    return None


def _flat_reduce_data(
    self: inputs.MultiModalFlatField,
    batch: list[inputs.NestedTensors],
    *,
    pin_memory: bool,
) -> inputs.NestedTensors:
    """Upstream's concatenation, with the bytes of contiguous CPU items on
    `host_parallel`'s pool when they are concatenated on their leading dimension
    and fill at least `MIN_PARALLEL_BYTES`."""
    tensors = [x for x in batch if isinstance(x, torch.Tensor)]
    if (
        len(batch) > 1
        and self.dim == 0
        and len(tensors) == len(batch)
        and sum(x.nbytes for x in tensors) >= MIN_PARALLEL_BYTES
        and all(
            x.ndim > 0
            and x.is_cpu
            and x.is_contiguous()
            and x.dtype == tensors[0].dtype
            and x.shape[1:] == tensors[0].shape[1:]
            for x in tensors
        )
    ):
        return concat_rows(tensors, pin_memory=pin_memory)
    return UPSTREAM_FLAT_REDUCE_DATA(self, batch, pin_memory=pin_memory)


def patch_mm_host_copies() -> None:
    """Run the arena write and the workers' batch concatenation on
    `host_parallel`'s pool."""
    shm_tensor_arena.ShmTensorArena.write_tensor = write_tensor
    inputs.MultiModalFlatField._reduce_data = _flat_reduce_data
