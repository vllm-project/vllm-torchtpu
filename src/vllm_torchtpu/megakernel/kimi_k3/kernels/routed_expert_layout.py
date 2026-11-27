# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""Repacked layout of the routed experts (``KernelConfig.routed_expert_stream``).

The pre-shard stores each layer's routed experts as Kimi's four native arrays (per core, ``EXPERTS`` = 112 local experts, EP8 x TP4,
latent size ``K`` = 3584, expert width 768 per core)::

    expert_gu   (E, 448, 1536) u32   packed MXFP4 gate | up, 8 values per word along the contraction
    expert_gus  (E, 112, 1536) u8    E8M0 block scales (block 32 along the contraction)
    expert_down (E,  96, 3584) u32   packed MXFP4 down
    expert_ds   (E,  24, 3584) u8    its block scales

The new routed expert stream (:mod:`routed_expert_stream`) reads one DMA per expert and family, so the scales travel with the weights, and it
processes an expert as ``NSL`` = 2 independent entries of ``WS`` = 384 channels (the visit is split in two so the MXU weight pushes of
one entry overlap the next one's DMA). This module host-side repacks the native arrays into that layout::

    expert_gu   (E, 2, 480, 768) u32   rows 0..447: packed gate (cols 0..383) | up (cols 384..767) of the entry;
                                       rows 448..479: scale rows (``GU_SCALE_ROWS``)
    expert_down (E, 104, 3584) u32     rows 0..95: packed, entry ``h`` in rows ``48 h ..``; rows 96..103: the scale rows of both
                                       entries (``DN_SCALE_ROWS``)

The kernel expands the scale rows into one row of f32 multipliers per natural block (``routed_expert_stream._expand_scales``), so the
encoding is chosen for the fewest vector ops per expanded row. A gate/up scale row holds four E8M0 bytes, byte ``j`` of row ``r`` the
scale of natural block ``32 * j + r`` (byte-major, one mask and one shift per byte; the last byte is used by rows 0..15 only). The down
scale rows hold the 24 blocks of both entries (block ``12 h + b``: block ``b`` of entry ``h``): row ``r`` holds block ``r`` as the f32
bits of its multiplier (the byte in bits 23..30), block ``8 + r`` in bits 0..7 and block ``16 + r`` in bits 9..16, all other bits zero:
one mask, one shift or two shifts per expanded row, and one 8-row tile for both entries. The repacked arrays are 1.2% larger than the
native arrays (scale-row padding). ``expert_gus`` / ``expert_ds`` are not read by the stream; the
decoder still allocates the families, so the loader yields small placeholders of ``PLACEHOLDER_SCALE_SHAPE`` per expert.

The prefill shares the decoder's expert tensors only at ``prefill_expert_parallel`` 8 (the aggregate engine), which the repack
would change, so the repacked layout applies at 16 and the aggregate engine keeps Kimi's native layout and loop
(:attr:`KernelConfig.routed_expert_stream`).

With ``KernelConfig.routed_expert_replica_shapes`` the arrays hold :func:`stored_experts` experts a core: its 112, then the replica
slots (:mod:`expert_replicas`), each read from the copied expert's pre-shard at the same TP quarter.
"""

from __future__ import annotations

import numpy as np

from vllm_torchtpu.megakernel.kimi_k3.kernels import expert_replicas

K = 3584  # contraction of gate/up, output of down (the latent size)
WS = 384  # channels of one entry
NSL = 2  # entries per expert (WS * NSL = 768, the expert width per core)
EXPERTS = 112  # local experts per core
GU_SCALE_ROWS, DN_SCALE_ROWS = 32, 8  # scale rows of a gate/up entry, of an expert's down (DMA'd rows are padded to a multiple of 8)
GU_ROWS = K // 8 + GU_SCALE_ROWS  # 480
DN_ROWS = NSL * WS // 8 + DN_SCALE_ROWS  # 104
GU_BLOCKS, DN_BLOCKS = K // 32, WS // 32  # scale blocks per column of an entry: 112 (gate/up), 12 (down)
PLACEHOLDER_SCALE_SHAPE = (32, 128)  # per expert, for the unused expert_gus / expert_ds families
PLACEHOLDER_SCALE_VALUE = 120


def stored_experts() -> int:
    """Experts a core's repacked arrays hold: its own, and the replica slots when replicas are on."""
    return EXPERTS + expert_replicas.slots()


def repacked_gate_up_shape(experts: int | None = None) -> tuple[int, ...]:
    return (stored_experts() if experts is None else experts, NSL, GU_ROWS, 2 * WS)


def repacked_down_shape(experts: int | None = None) -> tuple[int, ...]:
    return (stored_experts() if experts is None else experts, DN_ROWS, K)


def _pack_bytes(scales: np.ndarray, rows: int) -> np.ndarray:
    """(..., B, N) u8 in natural block order, B <= 4 * rows -> (..., rows, N) u32 with byte j of row r = scales[j * rows + r] (zero
    past B)."""
    s = np.zeros((*scales.shape[:-2], 4 * rows, scales.shape[-1]), np.uint32)
    s[..., : scales.shape[-2], :] = scales
    s = s.reshape(*scales.shape[:-2], 4, rows, scales.shape[-1])
    return s[..., 0, :, :] | (s[..., 1, :, :] << 8) | (s[..., 2, :, :] << 16) | (s[..., 3, :, :] << 24)


def _pack_exponents(scales: np.ndarray, rows: int) -> np.ndarray:
    """(..., 3 * rows, N) u8 in natural block order -> (..., rows, N) u32: row r holds block r in bits 23..30 (the f32 bits of its
    multiplier), block rows + r in bits 0..7 and block 2 * rows + r in bits 9..16; the other bits are zero."""
    s = scales.reshape(*scales.shape[:-2], 3, rows, scales.shape[-1]).astype(np.uint32)
    return (s[..., 0, :, :] << 23) | s[..., 1, :, :] | (s[..., 2, :, :] << 9)


def repack_gate_up(gate_up: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """``expert_gu`` (L, E, 448, 1536) u32 + ``expert_gus`` (L, E, 112, 1536) u8 -> (L, E, 2, 480, 768) u32.

    Native columns are the gate quarters then the up quarters (``NSL * WS`` each); entry ``h`` takes gate and up columns
    ``[h * WS, (h + 1) * WS)`` of its half. Filled in place layer by layer (no whole-array intermediates).
    """
    layers, experts = gate_up.shape[:2]
    out = np.zeros((layers, experts, *repacked_gate_up_shape(1)[1:]), np.uint32)
    for layer in range(layers):
        for h in range(NSL):
            gate = slice(h * WS, (h + 1) * WS)
            up = slice(NSL * WS + h * WS, NSL * WS + (h + 1) * WS)
            entry = out[layer, :, h]
            entry[:, : K // 8, :WS] = gate_up[layer, :, :, gate]
            entry[:, : K // 8, WS:] = gate_up[layer, :, :, up]
            entry[:, K // 8 :, :WS] = _pack_bytes(scales[layer, :, :, gate], GU_SCALE_ROWS)
            entry[:, K // 8 :, WS:] = _pack_bytes(scales[layer, :, :, up], GU_SCALE_ROWS)
    return out


def repack_down(down: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """``expert_down`` (L, E, 96, 3584) u32 + ``expert_ds`` (L, E, 24, 3584) u8 -> (L, E, 104, 3584) u32."""
    layers, experts, packed_rows = down.shape[:3]
    out = np.empty((layers, experts, *repacked_down_shape(1)[1:]), np.uint32)
    for layer in range(layers):
        out[layer, :, :packed_rows] = down[layer]
        out[layer, :, packed_rows:] = _pack_exponents(scales[layer], DN_SCALE_ROWS)
    return out


def repack_jobs(rank_dir, read_into, read_array, dtype_of, replica_dirs=()):
    """``(label, nbytes, reader)`` jobs like ``RankDir.expert_parts`` for every expert family, repacked.

    The caller (``rank_loader._expert_jobs``) joins the layer ranges of each family as for the native layout. ``nbytes`` is the host
    memory one job holds (its native input plus its repacked output), which the loader's in-flight budget counts.
    ``replica_dirs``: per replica slot, ``(RankDir, local expert)`` of the expert it copies (:func:`expert_replicas.source`); each
    job appends those experts, the same layers, after the core's own.
    """
    for name, repack, scales_name, expert_words in (
        ("expert_gu", repack_gate_up, "expert_gus", NSL * GU_ROWS * 2 * WS),
        ("expert_down", repack_down, "expert_ds", DN_ROWS * K),
    ):
        spec, scales_spec = rank_dir.spec(name), rank_dir.spec(scales_name)
        shape, scales_shape = tuple(spec["shape"]), tuple(scales_spec["shape"])
        expected = (EXPERTS, K // 8, 2 * NSL * WS) if name == "expert_gu" else (EXPERTS, NSL * WS // 8, K)
        if shape[1:] != expected:
            raise ValueError(
                f"the new routed expert stream supports per-layer {name} of shape {expected} (Kimi-K3.1, EP8 x TP4); "
                f"this pre-shard has {shape[1:]}"
            )
        dtype, scales_dtype = dtype_of(spec["dtype"]), dtype_of(scales_spec["dtype"])
        per_layer = int(np.prod(shape[1:])) * dtype.itemsize
        scales_per_layer = int(np.prod(scales_shape[1:])) * scales_dtype.itemsize
        replicas = len(replica_dirs)
        repacked_per_layer = (EXPERTS + replicas) * expert_words * 4
        count = len(spec["files"])
        scales_file, scales_first = scales_spec["files"][0], scales_spec["layer_ranges"][0][0]
        for index, (filename, (lo, hi)) in enumerate(zip(spec["files"], spec["layer_ranges"])):

            def reader(
                filename=filename, lo=lo, hi=hi, repack=repack, dtype=dtype, shape=shape,
                scales_dtype=scales_dtype, scales_shape=scales_shape, scales_per_layer=scales_per_layer,
                scales_file=scales_file, scales_first=scales_first,
            ):
                weights = read_into(rank_dir.path / filename, 0, np.empty((hi - lo, *shape[1:]), dtype))
                scales = read_array(
                    rank_dir.path / scales_file, (lo - scales_first) * scales_per_layer,
                    (hi - lo, *scales_shape[1:]), scales_dtype,
                )
                if replicas:  # each slot's expert from its group's pre-shard, the same layers and TP quarter
                    copies, copy_scales = [], []
                    for source, local in replica_dirs:
                        source_scales = np.memmap(source.path / scales_file, scales_dtype, "r", shape=scales_shape)
                        copies.append(np.memmap(source.path / filename, dtype, "r", shape=(hi - lo, *shape[1:]))[:, local])
                        copy_scales.append(source_scales[lo - scales_first:hi - scales_first, local])
                    weights = np.concatenate([weights, np.stack(copies, axis=1)], axis=1)
                    scales = np.concatenate([scales, np.stack(copy_scales, axis=1)], axis=1)
                return repack(weights, scales)

            yield f"{name}@{index}/{count}", (hi - lo) * (per_layer * (EXPERTS + replicas) // EXPERTS + repacked_per_layer), reader
    layers = int(rank_dir.spec("expert_gu")["shape"][0])
    for scales_name in ("expert_gus", "expert_ds"):

        def placeholder(layers=layers):
            return np.full((layers, EXPERTS, *PLACEHOLDER_SCALE_SHAPE), PLACEHOLDER_SCALE_VALUE, np.uint8)

        yield f"{scales_name}@0/1", layers * EXPERTS * int(np.prod(PLACEHOLDER_SCALE_SHAPE)), placeholder
