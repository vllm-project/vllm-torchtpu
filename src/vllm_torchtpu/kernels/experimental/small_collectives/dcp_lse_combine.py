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
"""Single-kernel online-LSE DCP attention combine (flat and chip-pair-first).

At decode with context parallelism (`dcp_size = n`), each DCP rank holds an
attention partial ``bf16[T, H, D]`` and log-sum-exp ``f32[T, H]`` over all
``H = n * local`` query heads of its group, and needs the LSE-weighted combine
``bf16[T, local, D]`` for its own ``local`` heads.

The default reduce-scatter path (`cp_lse_ag_out_rs`) runs three steps: an
all-gather of ``lse`` over ``n`` ranks, ``lse_rescale_head_major`` into HBM,
and an ``n``-rank ``bf16`` reduce-scatter. At ``T = 64..80`` on 16 ranks that
pays a latency-bound collective for ``lse``, forces an HBM round-trip between
VMEM attention outputs and VMEM ``o_proj`` inputs, and sends un-folded ``bf16``
partials across all inter-chip links.

This module implements the combine as one TensorCore Pallas kernel in VMEM with
two exchange topologies:

    flat    Every core packs each destination rank's ``(lse, partial)`` slice
            into ``[16 + T * local, D]`` ``int16`` words (a 16-row header tile
            holding up to ``8 * D`` ``f32`` LSE scalars via sublane-preserving
            ``einshape`` + ``bitcast``, followed by token-major ``bf16``
            partials), pushes ``n - 1`` slices in rotated peer order, and runs
            an ``n``-way ``f32`` max-shifted LSE combine rounded once to
            ``bf16``.

    pairs   Two-stage hierarchical online-LSE combine for meshes whose adjacent
            indices ``(2c, 2c + 1)`` are the two cores of chip ``c``:
              Stage 0 (on-chip): Core ``2c + p`` pushes its opposite-parity
                ``(1 - p)`` head-block slices to its on-chip mate ``2c + (1-p)``
                in rotated chip order ``to = (c + 1 + s) % chips`` (zero
                inter-chip ICI traffic).
              Stage 1 (inter-chip, pipelined per block): As each block ``s``
                lands from the mate, core ``2c + p`` combines ``(own, mate)``
                via 2-way ``f32`` online LSE into normalized ``(L_chip, O_chip)``
                and immediately pushes that block to same-parity peer
                ``2 * to + p`` across the torus (halving inter-chip ICI bytes
                while overlapping intra-chip DMA, VPU combine, and inter-chip
                ICI DMA), then runs a ``chips``-way ``f32`` LSE combine into
                ``bf16[T, local, D]``.

With ``live_tokens`` (``int32[1]`` in SMEM, identical across ranks), trailing
padding tokens ``t >= live_tokens`` sit at the end of every token-major block:
both intra-chip and inter-chip DMAs move only ``16 + align16(live * local)``
rows and dead rows past ``live_tokens`` are zeroed.

With ``wire='int8'`` (``pairs`` only, opt-in) Stage 1 sends each chip-merged
block as ``int8`` with one ``f32`` scale per ``(token, head)`` row
(``absmax / 127``, round-half-to-even) instead of ``bf16``: the inter-chip
bytes halve, while the Stage 0 on-chip exchange and the chip's own block stay
``bf16``. A sender at step ``s`` writes into slot ``s`` of the receiver, so
slot ``s`` always holds chip ``(chip - 1 - s) % chips`` and the final merge
knows statically which slots are ``int8``. The scales ride in the block header
next to the LSEs (``f32[8, 2 * hdr_cols]`` bitcast to ``int8[32, ...]``) and
fold into the merge weights in header space, so the receiver does no extra
unpacking. Each received row carries at most ``scale / 2`` absolute error
before weighting; ``reference_pairs_int8_f32`` is the exact oracle.

For larger decode buckets (``96 < T <= 256``, or high-head geometries whose
single-pass VMEM footprint would exceed budget), ``dcp_online_lse_combine``
splits ``T`` into balanced ``16``-token-aligned chunks that each fit within
scoped VMEM and concatenates the combined ``bf16[tc, local, D]`` slices in HBM.
Prefill buckets ``T > 256`` return ``False`` from ``online_lse_combine_supported``
so bandwidth-bound prefill merges keep the chunked reduce-scatter path.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.experimental.moe_tp_decode.all_reduce import (
    check_chip_pairs,
    detect_2x2_diag_xor,
)
from vllm_torchtpu.kernels.experimental.small_collectives.common import (
    LANES,
    MESH,
    wait_bytes_of,
)

# Distinct barrier semaphore group: MoE uses 0, all-reduce / fp8_oproj_ar 5,
# reduce-scatter 7, all-gather 9, small all-to-all 11, sparse MLA send 13,
# rotated collectives 15, prefill row all-gather 17, combine-scatter 19,
# indexer score all-to-all 23. Multi-chunk steps cycle (21, 22, 24, 25).
COLLECTIVE_ID = 21
CHUNK_COLLECTIVE_OFFSETS = (0, 1, 3, 4)
HEADER_ROWS = 16
TILE_ROWS = 16
MAX_SINGLE_PASS_TOKENS = 96
MAX_COMBINE_TOKENS = 256
MAX_COMBINE_CHUNKS = 4
MAX_LIVE_STEPS = 2
DEFAULT_VMEM_LIMIT_BYTES = 32 * 1024 * 1024
VMEM_BUFFER_FRACTION = 0.80
# Inter-chip (Stage 1) wire formats of the pairs mode.
WIRES = ("bf16", "int8")
# int8 sublane tile height: one f32[8, W] header bitcasts to int8[32, W].
Q8_HEADER_ROWS = 32
Q8_MAX = 127.0


@dataclasses.dataclass(frozen=True)
class UvSchedule:
    """Stage order of the ``w_uv`` pairs kernel. ``prefetch_mates`` mate blocks
    are projected and sent before the entry barrier is awaited; in the Stage 1
    loop, mate block ``s + mate_lead`` is projected and sent before merge ``s``;
    ``hop_order`` is the order of the other chips (offsets ``1..chips-1``);
    W_UV head blocks stream ``uv_depth`` ahead of the projection.

    ``relay_diag`` (4 chips on a 2x2 grid; the chip index XOR that names the
    diagonal chip, see ``detect_2x2_diag_xor``; 0 = off) reduces the diagonal
    chip's Stage 1 block at a neighbour instead of sending it over two links:
    each target's rows are split in two halves, the diagonal sends one half to
    each neighbour, which merges it into its own half before sending. Every
    Stage 1 transfer is then one link, and each directed link carries 1.5
    instead of 2 blocks per chip; the relayed halves take one more bf16
    rounding (a 2-way merge), so results are not bitwise the direct ones."""

    prefetch_mates: int = 2
    mate_lead: int = 1
    hop_order: tuple[int, ...] | None = None
    uv_depth: int = 2
    relay_diag: int = 0

    @property
    def relay_masks(self) -> tuple[int, int, int, int]:
        """Stage 1 targets in step order as chip-index XOR masks: the
        diagonal, the two neighbours, this chip."""
        x, y = (m for m in (1, 2, 3) if m != self.relay_diag)
        return (self.relay_diag, x, y, 0)


def _single_pass_vmem_bytes(
    tokens: int,
    num_heads: int,
    num_cores: int,
    vdim: int,
    mode: str,
    wire: str = "bf16",
    fast_pairs: bool = False,
) -> int:
    """Static VMEM buffer bytes required by one unchunked kernel invocation."""
    local = num_heads // num_cores
    part_rows = tokens * local
    block_rows = HEADER_ROWS + part_rows
    part_bytes = tokens * num_heads * vdim * 2
    lse_cols = ((num_heads + LANES - 1) // LANES) * LANES
    lse_bytes = tokens * lse_cols * 4
    if wire == "int8" and mode == "pairs":
        chips = num_cores // 2
        q_rows = Q8_HEADER_ROWS + part_rows
        n_chunks = -(-part_rows // LANES)
        used_blocks = -(-n_chunks // 8)
        hdr_cols = used_blocks * LANES
        if fast_pairs:
            # fast_pairs keeps the 256 KiB chunk_f32 buffer for chunk-level
            # quantization (avoiding 4x XLU max ops per chunk); when
            # local % 8 == 0, remote own blocks are read straight from part_ref,
            # so own_half shrinks to chips headers + 1 own-chip block.
            if local % 8 == 0:
                own_bytes = (
                    chips * HEADER_ROWS * hdr_cols * 2 + block_rows * vdim * 2
                )
            else:
                own_bytes = chips * block_rows * vdim * 2
            scratch_bytes = (
                own_bytes
                + 2 * chips * block_rows * vdim * 2
                + 2 * (chips - 1) * q_rows * vdim
                + LANES * vdim * 4
            )
        else:
            scratch_bytes = (
                3 * chips * block_rows * vdim * 2
                + 2 * (chips - 1) * q_rows * vdim
                + LANES * vdim * 4
            )
    elif mode == "pairs" and fast_pairs and local % 8 == 0:
        chips = num_cores // 2
        n_chunks = -(-part_rows // LANES)
        used_blocks = -(-n_chunks // 8)
        hdr_cols = used_blocks * LANES
        # Compact bf16 fast_pairs: own_hdrs + (chips - 1) remote send buffers +
        # mate_send + mate_recv + chip_recv (own chip writes directly into
        # chip_recv[chip], eliminating the local VMEM copy).
        own_bytes = (
            chips * HEADER_ROWS * hdr_cols * 2
            + (chips - 1) * block_rows * vdim * 2
        )
        scratch_bytes = own_bytes + 3 * chips * block_rows * vdim * 2
    else:
        scratch_slots = 2 * num_cores if mode == "flat" else 4 * (num_cores // 2)
        scratch_bytes = scratch_slots * block_rows * vdim * 2
    local_padded = ((local + 7) // 8) * 8
    out_bytes = tokens * local_padded * vdim * 2
    return part_bytes + lse_bytes + scratch_bytes + out_bytes


def _wire_geometry_ok(
    tokens: int, num_heads: int, num_cores: int, vdim: int, mode: str, wire: str
) -> bool:
    """Whether one single-pass block of ``tokens`` takes the ``wire`` format.
    ``int8`` needs the pairs mode, 32-row aligned blocks, and room for the LSE
    and scale headers side by side within ``vdim`` lanes."""
    if wire == "bf16":
        return True
    if wire != "int8" or mode != "pairs":
        return False
    part_rows = tokens * (num_heads // num_cores)
    n_chunks = -(-part_rows // LANES)
    used_blocks = -(-n_chunks // 8)
    return part_rows % Q8_HEADER_ROWS == 0 and 2 * used_blocks * LANES <= vdim


def _single_pass_supported(
    tokens: int,
    num_heads: int,
    num_cores: int,
    vdim: int,
    mode: str,
    vmem_limit_bytes: int = DEFAULT_VMEM_LIMIT_BYTES,
    max_single_pass_tokens: int = MAX_SINGLE_PASS_TOKENS,
    wire: str = "bf16",
    fast_pairs: bool = False,
) -> bool:
    if tokens < TILE_ROWS or tokens > max_single_pass_tokens or tokens % TILE_ROWS != 0:
        return False
    local = num_heads // num_cores
    if tokens * local > 8 * vdim:
        return False
    if not _wire_geometry_ok(tokens, num_heads, num_cores, vdim, mode, wire):
        return False
    budget = int(vmem_limit_bytes * VMEM_BUFFER_FRACTION)
    return (
        _single_pass_vmem_bytes(
            tokens, num_heads, num_cores, vdim, mode, wire=wire, fast_pairs=fast_pairs
        )
        <= budget
    )


def combine_token_chunks(
    tokens: int,
    num_heads: int,
    num_cores: int,
    vdim: int,
    mode: str = "pairs",
    vmem_limit_bytes: int = DEFAULT_VMEM_LIMIT_BYTES,
    max_single_pass_tokens: int = MAX_SINGLE_PASS_TOKENS,
    wire: str = "bf16",
    fast_pairs: bool = False,
) -> tuple[int, ...]:
    """Balanced ``16``-token chunk sizes for ``dcp_online_lse_combine``, or
    ``()`` when the geometry is unsupported or exceeds ``MAX_COMBINE_TOKENS``."""
    if mode not in ("pairs", "flat") or wire not in WIRES:
        return ()
    if (
        tokens < TILE_ROWS
        or tokens > MAX_COMBINE_TOKENS
        or tokens % TILE_ROWS != 0
        or num_cores < 2
        or num_heads < num_cores
        or num_heads % num_cores != 0
        or vdim < LANES
        or vdim % LANES != 0
    ):
        return ()
    if mode == "pairs" and (num_cores < 4 or num_cores % 2 != 0):
        return ()
    tiles = tokens // TILE_ROWS
    for num_chunks in range(1, min(tiles, MAX_COMBINE_CHUNKS) + 1):
        max_chunk_tokens = -(-tiles // num_chunks) * TILE_ROWS
        q, r = divmod(tiles, num_chunks)
        sizes = tuple(
            ((q + 1) if idx < r else q) * TILE_ROWS for idx in range(num_chunks)
        )
        if _single_pass_supported(
            max_chunk_tokens,
            num_heads,
            num_cores,
            vdim,
            mode,
            vmem_limit_bytes=vmem_limit_bytes,
            max_single_pass_tokens=max_single_pass_tokens,
            wire=wire,
            fast_pairs=fast_pairs,
        ) and all(
            _wire_geometry_ok(size, num_heads, num_cores, vdim, mode, wire)
            for size in set(sizes)
        ):
            return sizes
    return ()


_vmem_buffer_bytes = _single_pass_vmem_bytes


def online_lse_combine_geometry_supported(
    num_heads: int,
    num_cores: int,
    vdim: int,
    mode: str = "pairs",
    vmem_limit_bytes: int = DEFAULT_VMEM_LIMIT_BYTES,
    wire: str = "bf16",
    fast_pairs: bool = False,
) -> bool:
    """Whether every 16-row bucket up to ``MAX_COMBINE_TOKENS`` fits the kernel
    (single-pass up to ``MAX_SINGLE_PASS_TOKENS`` or chunked up to
    ``MAX_COMBINE_TOKENS``) for ``num_heads`` x ``vdim`` over ``num_cores``
    ranks in ``mode`` with the Stage 1 ``wire`` format.

    Takes no token count, so trace-time dispatch can pair it with bucket-edge
    token gates without constraining the symbolic token count.
    """
    return bool(
        combine_token_chunks(
            MAX_COMBINE_TOKENS,
            num_heads,
            num_cores,
            vdim,
            mode=mode,
            vmem_limit_bytes=vmem_limit_bytes,
            wire=wire,
            fast_pairs=fast_pairs,
        )
    )


def online_lse_combine_supported(
    tokens: int,
    num_heads: int,
    num_cores: int,
    vdim: int,
    mode: str = "pairs",
    vmem_limit_bytes: int = DEFAULT_VMEM_LIMIT_BYTES,
    max_single_pass_tokens: int = MAX_SINGLE_PASS_TOKENS,
    wire: str = "bf16",
    fast_pairs: bool = False,
) -> bool:
    """Whether ``[tokens, num_heads, vdim]`` over ``num_cores`` ranks is valid
    for ``dcp_online_lse_combine`` in ``mode`` (``'pairs'`` or ``'flat'``) with
    the Stage 1 ``wire`` format (``'bf16'`` or, pairs only, ``'int8'``)."""
    return bool(
        combine_token_chunks(
            tokens,
            num_heads,
            num_cores,
            vdim,
            mode=mode,
            vmem_limit_bytes=vmem_limit_bytes,
            max_single_pass_tokens=max_single_pass_tokens,
            wire=wire,
            fast_pairs=fast_pairs,
        )
    )


def _uv_kernel_supported(
    num_heads: int, num_cores: int, mode: str, wire: str, fast_pairs: bool
) -> bool:
    """Whether the kernel's schedule can project the latent partial through
    W_UV itself (``w_uv``): the bf16 fast_pairs pairs schedule reading 8-aligned
    head blocks straight from the partial."""
    local = num_heads // num_cores
    return (
        mode == "pairs"
        and fast_pairs
        and wire == "bf16"
        and local % 8 == 0
        and LANES % local == 0
    )


def _live_step_rows(tokens: int, local: int) -> int:
    """Rows of one live-size DMA step of the sized (``live_tokens``) path."""
    step_tokens = max(1, -(-(tokens // TILE_ROWS) // MAX_LIVE_STEPS)) * TILE_ROWS
    return step_tokens * local


def relay_geometry_supported(tokens: int, num_heads: int, num_cores: int) -> bool:
    """Whether ``UvSchedule.relay_diag`` applies: 4 chips, at least two
    128-row chunks per block, and the first half of a block's rows is exactly
    one live-size step (so half 1 is live only when the whole block is)."""
    local = num_heads // num_cores
    part_rows = tokens * local
    if num_cores != 8 or part_rows % LANES or part_rows < 2 * LANES:
        return False
    h0_rows = -(-(part_rows // LANES) // 2) * LANES
    step_rows = _live_step_rows(tokens, local)
    return step_rows >= part_rows or step_rows == h0_rows


def online_lse_combine_uv_supported(
    tokens: int,
    num_heads: int,
    num_cores: int,
    latent_dim: int,
    vdim: int,
    mode: str = "pairs",
    vmem_limit_bytes: int = DEFAULT_VMEM_LIMIT_BYTES,
    max_single_pass_tokens: int = MAX_SINGLE_PASS_TOKENS,
    wire: str = "bf16",
    fast_pairs: bool = False,
    w_itemsize: int = 2,
    uv_schedule: UvSchedule | None = None,
) -> bool:
    """Whether ``dcp_online_lse_combine(..., w_uv=...)`` takes a latent
    ``[tokens, num_heads, latent_dim]`` partial in one kernel call: the
    combine in V space (``vdim``) runs single-pass and its VMEM, plus the
    latent partial's extra width, the projected partial and two W_UV head
    blocks, fits."""
    if not _uv_kernel_supported(num_heads, num_cores, mode, wire, fast_pairs):
        return False
    if combine_token_chunks(
        tokens,
        num_heads,
        num_cores,
        vdim,
        mode=mode,
        vmem_limit_bytes=vmem_limit_bytes,
        max_single_pass_tokens=max_single_pass_tokens,
        wire=wire,
        fast_pairs=fast_pairs,
    ) != (tokens,):
        return False
    local = num_heads // num_cores
    sched = uv_schedule or UvSchedule()
    if sched.relay_diag and not relay_geometry_supported(tokens, num_heads, num_cores):
        return False
    block_bytes = (HEADER_ROWS + tokens * local) * vdim * 2
    extra = (
        tokens * num_heads * (latent_dim - vdim) * 2
        + tokens * num_heads * vdim * 2
        + sched.uv_depth * local * latent_dim * vdim * w_itemsize
        + (4 * block_bytes + 4 * HEADER_ROWS * vdim * 2 if sched.relay_diag else 0)
    )
    budget = int(vmem_limit_bytes * VMEM_BUFFER_FRACTION)
    return (
        _single_pass_vmem_bytes(
            tokens, num_heads, num_cores, vdim, mode, wire=wire, fast_pairs=fast_pairs
        )
        + extra
        <= budget
    )


def mesh_has_chip_pairs(mesh: jax.sharding.Mesh, axis: str) -> bool:
    """Whether every row of ``mesh`` along ``axis`` pairs adjacent indices
    ``(2c, 2c + 1)`` onto the two TensorCores of one TPU chip.

    Returns ``False`` on non-TPU backends (e.g. CPU virtual devices without
    ``coords`` / ``core_on_chip``) or when ``check_chip_pairs`` rejects a row.
    """
    if axis not in mesh.axis_names:
        return False
    n = mesh.shape[axis]
    if n < 4 or n % 2 != 0:
        return False
    axis_pos = mesh.axis_names.index(axis)
    devs = np.moveaxis(mesh.devices, axis_pos, -1).reshape(-1, n)
    for row in devs:
        if not all(hasattr(d, "coords") and hasattr(d, "core_on_chip") for d in row):
            return False
        places = [(tuple(d.coords), int(d.core_on_chip)) for d in row]
        try:
            check_chip_pairs(places)
        except ValueError:
            return False
    return True


def mesh_diag_xor(mesh: jax.sharding.Mesh, axis: str) -> int:
    """The chip-index XOR naming each chip's diagonal peer when every row of
    ``mesh`` along ``axis`` is a chip-paired 2x2 grid of 4 chips with the same
    XOR (``detect_2x2_diag_xor``), else 0."""
    if not mesh_has_chip_pairs(mesh, axis):
        return 0
    n = mesh.shape[axis]
    devs = np.moveaxis(mesh.devices, mesh.axis_names.index(axis), -1).reshape(-1, n)
    diags = {
        detect_2x2_diag_xor([(tuple(d.coords), int(d.core_on_chip)) for d in row])
        for row in devs
    }
    return diags.pop() if len(diags) == 1 else 0


def live_part_sizes(
    count: jax.Array, part_rows: int, step_rows: int = TILE_ROWS
) -> list[tuple[int, jax.Array]]:
    """Static ``(part_size, taken)`` pairs for multiples of ``step_rows`` up to
    ``part_rows`` (always including ``part_rows``)."""
    sizes = list(range(step_rows, part_rows, step_rows))
    if not sizes or sizes[-1] != part_rows:
        sizes.append(part_rows)
    return [(size, count == size) for size in sizes]


def reference_float64(
    partials: np.ndarray | jax.Array,
    lses: np.ndarray | jax.Array,
    live_tokens: int | None = None,
) -> np.ndarray:
    """Exact IEEE float64 LSE-weighted combine across ``world`` ranks, rounded
    once to ``bfloat16`` (returned as float32 numpy array of bf16-rounded
    values, shape ``[world, T, local, D]``).

    Args:
      partials: ``[world, T, H, D]`` partial attention outputs.
      lses: ``[world, T, H]`` float32 log-sum-exp values (``-inf`` when empty).
      live_tokens: optional valid token count ``<= T``; rows ``>= live_tokens``
        are zeroed.
    """
    l64 = np.asarray(lses, dtype=np.float64)
    p64 = np.asarray(jax.device_get(partials).astype(jnp.float32), dtype=np.float64)
    world, tokens, heads, vdim = p64.shape
    local = heads // world
    finite = np.isfinite(l64)
    shift = np.max(np.where(finite, l64, -np.inf), axis=0, keepdims=True)
    shift_safe = np.where(np.isfinite(shift), shift, 0.0)
    weights = np.where(finite, np.exp(l64 - shift_safe), 0.0)
    denom = np.sum(weights, axis=0, keepdims=True)
    norm_w = np.where(denom > 0.0, weights / np.where(denom > 0.0, denom, 1.0), 0.0)
    p_clean = np.where(np.isnan(p64) | ~finite[..., None], 0.0, p64)
    merged = np.sum(p_clean * norm_w[..., None], axis=0)  # [T, H, D]
    if live_tokens is not None:
        merged[max(0, int(live_tokens)) :] = 0.0
    bf16 = jnp.asarray(merged, dtype=jnp.float32).astype(jnp.bfloat16)
    scattered = bf16.reshape(tokens, world, local, vdim).transpose(1, 0, 2, 3)
    return np.asarray(scattered.astype(jnp.float32))


def reference_pairs_f32(
    partials: np.ndarray | jax.Array,
    lses: np.ndarray | jax.Array,
    live_tokens: int | None = None,
) -> np.ndarray:
    """Exact two-stage float32/bfloat16 chip-pair oracle matching ``mode='pairs'``:
    Stage 0 merges ``(2c, 2c + 1)`` in ``float32`` to ``(L_chip f32, O_chip bf16)``,
    Stage 1 merges ``chips`` pairs in ``float32`` to ``bf16[world, T, local, D]``."""
    p_f32 = np.asarray(jax.device_get(partials).astype(jnp.float32), dtype=np.float32)
    l_f32 = np.asarray(lses, dtype=np.float32)
    world, tokens, heads, vdim = p_f32.shape
    assert world % 2 == 0
    chips = world // 2
    local = heads // world

    pa = p_f32[0::2]  # [chips, T, H, D]
    pb = p_f32[1::2]
    la = l_f32[0::2]  # [chips, T, H]
    lb = l_f32[1::2]
    fa = np.isfinite(la)
    fb = np.isfinite(lb)
    m = np.maximum(np.where(fa, la, -np.inf), np.where(fb, lb, -np.inf))
    m_safe = np.where(np.isfinite(m), m, 0.0)
    ea = np.where(fa, np.exp(la - m_safe), 0.0)
    eb = np.where(fb, np.exp(lb - m_safe), 0.0)
    denom = ea + eb
    l_chip = np.where(
        denom > 0.0, m_safe + np.log(np.where(denom > 0.0, denom, 1.0)), -np.inf
    )
    safe_d = np.where(denom > 0.0, denom, np.float32(1.0))
    inv_d = np.where(denom > 0.0, np.float32(1.0) / safe_d, np.float32(0.0))
    pa_clean = np.where(np.isnan(pa) | ~fa[..., None], np.float32(0.0), pa)
    pb_clean = np.where(np.isnan(pb) | ~fb[..., None], np.float32(0.0), pb)
    o_chip_f32 = pa_clean * (ea * inv_d)[..., None] + pb_clean * (eb * inv_d)[..., None]
    o_chip = np.asarray(
        jnp.asarray(o_chip_f32, dtype=jnp.bfloat16).astype(jnp.float32),
        dtype=np.float32,
    )

    fc = np.isfinite(l_chip)
    mc = np.max(np.where(fc, l_chip, -np.inf), axis=0, keepdims=True)
    mc_safe = np.where(np.isfinite(mc), mc, 0.0)
    ec = np.where(fc, np.exp(l_chip - mc_safe), 0.0)
    dc = np.sum(ec, axis=0, keepdims=True)
    inv_dc = np.where(dc > 0.0, np.float32(1.0) / np.where(dc > 0.0, dc, 1.0), 0.0)
    acc = np.zeros((tokens, heads, vdim), dtype=np.float32)
    for c_idx in range(chips):
        acc = acc + o_chip[c_idx] * (ec[c_idx] * inv_dc[0])[..., None]
    if live_tokens is not None:
        acc[max(0, int(live_tokens)) :] = 0.0
    bf16 = jnp.asarray(acc, dtype=jnp.bfloat16)
    scattered = bf16.reshape(tokens, world, local, vdim).transpose(1, 0, 2, 3)
    return np.asarray(scattered.astype(jnp.float32))


def quantize_rows_int8_np(o_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """NumPy twin of ``_quantize_rows_int8`` over the last axis: ``(q, scale)``
    with ``scale = absmax * f32(1 / 127)`` (``1`` on all-zero rows) and
    ``q = clip(rint(o * (1 / scale)), -127, 127)`` in float32."""
    o = np.asarray(o_f32, dtype=np.float32)
    amax = np.max(np.abs(o), axis=-1, keepdims=True)
    scale = np.where(
        amax > 0.0, amax * np.float32(1.0 / Q8_MAX), np.float32(1.0)
    ).astype(np.float32)
    inv = (np.float32(1.0) / scale).astype(np.float32)
    q = np.clip(np.rint(o * inv), -Q8_MAX, Q8_MAX).astype(np.float32)
    return q, scale[..., 0]


def reference_pairs_int8_f32(
    partials: np.ndarray | jax.Array,
    lses: np.ndarray | jax.Array,
    live_tokens: int | None = None,
) -> np.ndarray:
    """Exact float32 oracle of ``mode='pairs'`` with ``wire='int8'``: Stage 0 as
    ``reference_pairs_f32`` but keeping ``O_chip`` in float32; every remote chip
    block is quantized by ``quantize_rows_int8_np`` per ``(token, head)`` row,
    the destination chip's own block is rounded to bf16, and the final merge
    sums the own block first and then slot ``k`` (chip ``(c - 1 - k) % chips``)
    in order, with the scale folded into each int8 slot's weight. Returns
    ``[world, T, local, D]`` bf16-rounded values as float32."""
    p_f32 = np.asarray(jax.device_get(partials).astype(jnp.float32), dtype=np.float32)
    l_f32 = np.asarray(lses, dtype=np.float32)
    world, tokens, heads, vdim = p_f32.shape
    assert world % 2 == 0
    chips = world // 2
    local = heads // world

    pa = p_f32[0::2]
    pb = p_f32[1::2]
    la = l_f32[0::2]
    lb = l_f32[1::2]
    fa = np.isfinite(la)
    fb = np.isfinite(lb)
    m = np.maximum(np.where(fa, la, -np.inf), np.where(fb, lb, -np.inf))
    m_safe = np.where(np.isfinite(m), m, 0.0)
    ea = np.where(fa, np.exp(la - m_safe), 0.0)
    eb = np.where(fb, np.exp(lb - m_safe), 0.0)
    denom = ea + eb
    l_chip = np.where(
        denom > 0.0, m_safe + np.log(np.where(denom > 0.0, denom, 1.0)), -np.inf
    ).astype(np.float32)
    safe_d = np.where(denom > 0.0, denom, np.float32(1.0))
    inv_d = np.where(denom > 0.0, np.float32(1.0) / safe_d, np.float32(0.0))
    wa = (ea * inv_d).astype(np.float32)
    wb = (eb * inv_d).astype(np.float32)
    pa_clean = np.where(np.isnan(pa) | ~fa[..., None], np.float32(0.0), pa)
    pb_clean = np.where(np.isnan(pb) | ~fb[..., None], np.float32(0.0), pb)
    o_chip_f32 = (
        np.where(wa[..., None] > 0.0, pa_clean * wa[..., None], np.float32(0.0))
        + np.where(wb[..., None] > 0.0, pb_clean * wb[..., None], np.float32(0.0))
    ).astype(np.float32)

    out = np.zeros((world, tokens, local, vdim), dtype=np.float32)
    for dst_chip in range(chips):
        order = [dst_chip] + [(dst_chip - 1 - k) % chips for k in range(chips - 1)]
        for parity in range(2):
            d = 2 * dst_chip + parity
            hs = slice(d * local, (d + 1) * local)
            lses_k, parts_k, scales_k = [], [], []
            for idx, c in enumerate(order):
                lses_k.append(l_chip[c, :, hs])
                block = o_chip_f32[c, :, hs, :]
                if idx == 0:
                    parts_k.append(
                        np.asarray(
                            jnp.asarray(block, dtype=jnp.bfloat16).astype(jnp.float32),
                            dtype=np.float32,
                        )
                    )
                    scales_k.append(None)
                else:
                    q, scale = quantize_rows_int8_np(block)
                    parts_k.append(q)
                    scales_k.append(scale)
            finite = [np.isfinite(lk) for lk in lses_k]
            l_max = np.where(finite[0], lses_k[0], -np.inf)
            for k in range(1, chips):
                l_max = np.maximum(l_max, np.where(finite[k], lses_k[k], -np.inf))
            mk_safe = np.where(np.isfinite(l_max), l_max, 0.0).astype(np.float32)
            exps = [
                np.where(finite[k], np.exp(lses_k[k] - mk_safe), 0.0).astype(np.float32)
                for k in range(chips)
            ]
            den = exps[0]
            for k in range(1, chips):
                den = (den + exps[k]).astype(np.float32)
            inv = np.where(
                den > 0.0, np.float32(1.0) / np.where(den > 0.0, den, 1.0), 0.0
            ).astype(np.float32)
            acc = np.zeros((tokens, local, vdim), dtype=np.float32)
            for k in range(chips):
                w = (exps[k] * inv).astype(np.float32)
                if scales_k[k] is not None:
                    w = (w * scales_k[k]).astype(np.float32)
                acc = (
                    acc
                    + np.where(
                        w[..., None] > 0.0, parts_k[k] * w[..., None], np.float32(0.0)
                    )
                ).astype(np.float32)
            if live_tokens is not None:
                acc[max(0, int(live_tokens)) :] = 0.0
            out[d] = np.asarray(
                jnp.asarray(acc, dtype=jnp.bfloat16).astype(jnp.float32),
                dtype=np.float32,
            )
    return out


def _extract_block_lse_col(
    lse_val: jax.Array, h0: int, tokens: int, local: int
) -> jax.Array:
    """Extract token-major ``f32[tokens * local, 1]`` for heads
    ``[h0, h0 + local)`` using only ``(..., 1)`` and ``(..., 128)`` 2D tiles."""
    if local == 1:
        return lse_val[:, h0 : h0 + 1]
    wide = jnp.concatenate(
        [
            jnp.broadcast_to(lse_val[:, h0 + i : h0 + i + 1], (tokens, LANES))
            for i in range(local)
        ],
        axis=1,
    )
    return pltpu.einshape("t(lm)->(tl)m", wide, l=local, m=LANES)[:, :1]


def _pack_lse_header(l_col: jax.Array, part_rows: int, hdr_cols: int) -> jax.Array:
    """Pack 2D column ``f32[part_rows, 1]`` into ``int16[16, hdr_cols]``."""
    n_chunks = -(-part_rows // LANES)
    pad_rows = n_chunks * LANES - part_rows
    l_pad = (
        jnp.pad(l_col, ((0, pad_rows), (0, 0)), constant_values=-jnp.inf)
        if pad_rows > 0
        else l_col
    )
    n_lane_blocks = hdr_cols // LANES
    sub = lax.broadcasted_iota(jnp.int32, (8, LANES), 0)
    lane_blocks = []
    for b in range(n_lane_blocks):
        blk = jnp.full((8, LANES), -jnp.inf, jnp.float32)
        rem = min(8, max(0, n_chunks - b * 8))
        for r in range(rem):
            c = b * 8 + r
            col_c = l_pad[c * LANES : (c + 1) * LANES, :]
            tr_c = jnp.broadcast_to(col_c, (LANES, LANES)).T[:8, :]
            blk = jnp.where(sub == r, tr_c, blk)
        lane_blocks.append(blk)
    hdr_f32 = (
        jnp.concatenate(lane_blocks, axis=1) if len(lane_blocks) > 1 else lane_blocks[0]
    )
    return pltpu.bitcast(hdr_f32, jnp.int16)


def _pack_all_lse_headers(
    lse_val: jax.Array,
    tokens: int,
    num_cores: int,
    local: int,
    used_blocks: int,
) -> list[jax.Array]:
    """Pack all ``num_cores`` destination LSE slices ``f32[tokens, local]`` into
    ``int16[16, used_blocks * LANES]`` header tiles without XLU transposes when
    ``LANES % local == 0``."""
    part_rows = tokens * local
    n_chunks = -(-part_rows // LANES)
    hdr_cols = used_blocks * LANES
    if LANES % local != 0:
        return [
            _pack_lse_header(
                _extract_block_lse_col(lse_val, d * local, tokens, local),
                part_rows,
                hdr_cols,
            )
            for d in range(num_cores)
        ]
    pad_t = (n_chunks * LANES - part_rows) // local
    lse_pad = (
        jnp.pad(lse_val, ((0, pad_t), (0, 0)), constant_values=-jnp.inf)
        if pad_t > 0
        else lse_val
    )
    pad_r = used_blocks * 8 - n_chunks
    tok_per_row = LANES // local
    if tok_per_row % 8 == 0:
        # One relayout per header row for all destinations: header row r of
        # destination d is tokens [r * q, (r + 1) * q) of its heads, token-major.
        lse_rows = lse_pad.reshape(n_chunks, tok_per_row, num_cores * local)
        row_tiles = [
            pltpu.einshape("q(dl)->d(ql)", lse_rows[r], d=num_cores, l=local)
            for r in range(n_chunks)
        ]
    headers: list[jax.Array] = []
    for d in range(num_cores):
        if tok_per_row % 8 == 0:
            chunks_d = jnp.concatenate([rt[d : d + 1] for rt in row_tiles], axis=0)
        else:
            chunks_d = lse_pad[:, d * local : (d + 1) * local].reshape(n_chunks, LANES)
        chunks_p = (
            jnp.pad(chunks_d, ((0, pad_r), (0, 0)), constant_values=-jnp.inf)
            if pad_r > 0
            else chunks_d
        )
        hdr_f32 = (
            chunks_p
            if used_blocks == 1
            else jnp.concatenate(
                [chunks_p[b * 8 : (b + 1) * 8] for b in range(used_blocks)], axis=1
            )
        )
        headers.append(pltpu.bitcast(hdr_f32, jnp.int16))
    return headers


def _header_live_mask(live_elems: jax.Array, used_blocks: int) -> jax.Array:
    """Boolean ``[8, used_blocks * LANES]`` mask matching header element layout."""
    r_iota = lax.broadcasted_iota(jnp.int32, (8, LANES), 0)
    c_iota = lax.broadcasted_iota(jnp.int32, (8, LANES), 1)
    blocks = [
        ((b * 8 + r_iota) * LANES + c_iota) < live_elems for b in range(used_blocks)
    ]
    return blocks[0] if used_blocks == 1 else jnp.concatenate(blocks, axis=1)


def _transpose_weight_headers(
    w_hdrs: list[jax.Array], used_blocks: int
) -> list[list[jax.Array]]:
    """Transpose batches of up to 16 ``f32[8, used_blocks * LANES]`` weight
    headers into ``(128, 128)`` tiles (one transpose per 16 headers per lane
    block, 16 VREGs per tile) so callers can slice one 128-row chunk at a time
    without holding all unpacked ``[part_rows, 1]`` columns live at once."""
    max_batch = LANES // 8
    batches: list[list[jax.Array]] = []
    for start in range(0, len(w_hdrs), max_batch):
        batch = w_hdrs[start : start + max_batch]
        bk = len(batch)
        blocks_tr: list[jax.Array] = []
        for b in range(used_blocks):
            stacked = jnp.concatenate(
                [w[:, b * LANES : (b + 1) * LANES] for w in batch], axis=0
            )
            if 8 * bk < LANES:
                stacked = jnp.pad(stacked, ((0, LANES - 8 * bk), (0, 0)))
            blocks_tr.append(stacked.T)
        batches.append(blocks_tr)
    return batches


def _chunk_weight_col(
    trs: list[list[jax.Array]], sender_idx: int, chunk_idx: int
) -> jax.Array:
    """Slice ``f32[128, 1]`` weights of ``sender_idx`` for 128-row ``chunk_idx``."""
    max_batch = LANES // 8
    batch_idx, in_batch = divmod(sender_idx, max_batch)
    b, r = divmod(chunk_idx, 8)
    col_idx = 8 * in_batch + r
    return trs[batch_idx][b][:, col_idx : col_idx + 1]


def _unpack_weight_headers(
    w_hdrs: list[jax.Array], part_rows: int, used_blocks: int
) -> list[jax.Array]:
    """Unpack ``K`` ``f32[8, used_blocks * LANES]`` weight headers into ``K``
    ``f32[part_rows, 1]`` columns using one ``(128, 128)`` transpose per 16
    headers (instead of ``n_chunks`` transposes per header)."""
    n_chunks = -(-part_rows // LANES)
    trs = _transpose_weight_headers(w_hdrs, used_blocks)
    out: list[jax.Array] = []
    for i in range(len(w_hdrs)):
        cols = [_chunk_weight_col(trs, i, c) for c in range(n_chunks)]
        full_col = jnp.concatenate(cols, axis=0) if len(cols) > 1 else cols[0]
        out.append(full_col[:part_rows, :])
    return out


def _tile_steps(
    c_rows: int, local: int, align: int
) -> list[tuple[int, int, int]]:
    """Partition ``c_rows`` (a multiple of ``align`` and ``local``) into
    ``(off, r_outer, r_inner)`` steps so ``r_outer // local`` prefers 8-token
    sublane units for ``einshape`` and ``r_inner`` caps f32 accumulators at 32
    rows (16 VREGs at ``vdim = 512``)."""
    steps: list[tuple[int, int, int]] = []
    off = 0
    pref_outer = max(32, 8 * local)
    while off < c_rows:
        rem = c_rows - off
        if rem >= pref_outer and pref_outer % align == 0:
            r_outer = pref_outer
        elif rem >= 32 and 32 % local == 0:
            r_outer = 32
        else:
            r_outer = rem
        r_inner = (
            32 if (r_outer >= 32 and r_outer % 32 == 0 and 32 >= align) else r_outer
        )
        steps.append((off, r_outer, r_inner))
        off += r_outer
    return steps


def _row_absmax_128(o_f32: jax.Array, vdim: int) -> jax.Array:
    """Fold ``vdim // 128`` lane blocks of ``|o_f32|`` into ``f32[rows, 128]``
    on VALU without cross-lane XLU ops."""
    a = jnp.abs(o_f32)
    blocks = [a[:, b * LANES : (b + 1) * LANES] for b in range(vdim // LANES)]
    while len(blocks) > 1:
        nxt = [
            jnp.maximum(blocks[i], blocks[i + 1])
            for i in range(0, len(blocks) - 1, 2)
        ]
        if len(blocks) % 2 == 1:
            nxt.append(blocks[-1])
        blocks = nxt
    return blocks[0]


def _clean_part(part_i16: jax.Array, live_mask_col: jax.Array | None) -> jax.Array:
    """Bitcast ``int16[rows, vdim]`` to ``bf16``, widen to ``float32``, and zero
    non-finite values (and dead rows when ``live_mask_col`` is given)."""
    part = pltpu.bitcast(part_i16, jnp.bfloat16).astype(jnp.float32)
    valid = jnp.isfinite(part)
    if live_mask_col is not None:
        valid = valid & live_mask_col
    return jnp.where(valid, part, 0.0)


def _two_block_lse_weights(
    own_hdr: jax.Array,
    mate_hdr: jax.Array,
    live_hdr_mask: jax.Array | None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Header-space 2-way online LSE combine returning ``(l_out, wa_hdr, wb_hdr)``."""
    la = pltpu.bitcast(own_hdr, jnp.float32)
    lb = pltpu.bitcast(mate_hdr, jnp.float32)
    if live_hdr_mask is not None:
        la = jnp.where(live_hdr_mask, la, -jnp.inf)
        lb = jnp.where(live_hdr_mask, lb, -jnp.inf)
    fa = jnp.isfinite(la)
    fb = jnp.isfinite(lb)
    m = jnp.maximum(jnp.where(fa, la, -jnp.inf), jnp.where(fb, lb, -jnp.inf))
    m_safe = jnp.where(jnp.isfinite(m), m, 0.0)
    ea = jnp.where(fa, jnp.exp(la - m_safe), 0.0)
    eb = jnp.where(fb, jnp.exp(lb - m_safe), 0.0)
    denom = ea + eb
    pos = denom > 0.0
    denom_safe = jnp.where(pos, denom, 1.0)
    l_out = jnp.where(pos, m_safe + jnp.log(denom_safe), -jnp.inf)
    inv_d = jnp.where(pos, 1.0 / denom_safe, 0.0)
    return l_out, ea * inv_d, eb * inv_d


def _merge_two_blocks(
    own_hdr: jax.Array,
    own_prt_bf16: jax.Array,
    mate_hdr: jax.Array,
    mate_prt_i16: jax.Array,
    *,
    part_rows: int,
    used_blocks: int,
    live_hdr_mask: jax.Array | None,
    out_f32: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """2-way float32 online-LSE combine of two ``(hdr, part)`` peer blocks,
    running LSE arithmetic directly in ``[8, hdr_cols]`` header space.

    Returns ``(int16 LSE header, int16 bf16 block)``, or with ``out_f32`` the
    ``f32[8, hdr_cols]`` LSE header and the unrounded ``f32[part_rows, vdim]``
    block (the int8 wire quantizes it without a bf16 rounding first)."""
    l_out, wa_hdr, wb_hdr = _two_block_lse_weights(
        own_hdr, mate_hdr, live_hdr_mask
    )
    wa_col, wb_col = _unpack_weight_headers(
        [wa_hdr, wb_hdr], part_rows, used_blocks
    )
    pa = own_prt_bf16.astype(jnp.float32)
    pb = pltpu.bitcast(mate_prt_i16, jnp.bfloat16).astype(jnp.float32)
    o_f32 = jnp.where(wa_col > 0.0, pa * wa_col, 0.0) + jnp.where(
        wb_col > 0.0, pb * wb_col, 0.0
    )
    if out_f32:
        return l_out, o_f32
    o_out = o_f32.astype(jnp.bfloat16)
    return pltpu.bitcast(l_out, jnp.int16), pltpu.bitcast(o_out, jnp.int16)


def _n_slot_weight_headers(
    lses: list[jax.Array],
    scales: list[jax.Array] | None = None,
) -> list[jax.Array]:
    """Max-shifted normalized ``f32[8, hdr_cols]`` weights (with optional int8
    scales folded into slots ``1..``)."""
    num = len(lses)
    finites = [jnp.isfinite(lk) for lk in lses]
    l_max = jnp.where(finites[0], lses[0], -jnp.inf)
    for k in range(1, num):
        l_max = jnp.maximum(l_max, jnp.where(finites[k], lses[k], -jnp.inf))
    m_safe = jnp.where(jnp.isfinite(l_max), l_max, 0.0)
    exps = [jnp.where(finites[k], jnp.exp(lses[k] - m_safe), 0.0) for k in range(num)]
    denom = exps[0]
    for k in range(1, num):
        denom = denom + exps[k]
    inv_d = jnp.where(denom > 0.0, 1.0 / jnp.where(denom > 0.0, denom, 1.0), 0.0)
    if scales is None:
        return [exps[k] * inv_d for k in range(num)]
    return [exps[0] * inv_d] + [
        (exps[k + 1] * inv_d) * scales[k] for k in range(num - 1)
    ]


def _merge_n_slots(
    recv_ref,
    num_senders: int,
    *,
    part_rows: int,
    vdim: int,
    used_blocks: int,
    live_hdr_mask: jax.Array | None,
) -> jax.Array:
    """``num_senders``-way float32 max-shifted LSE combine over ``recv_ref``
    slots ``[num_senders, 16 + part_rows, vdim]``, rounded once to ``bf16``."""
    hdr_cols = used_blocks * LANES
    lses = []
    for k in range(num_senders):
        lk = pltpu.bitcast(
            recv_ref[k, pl.ds(0, HEADER_ROWS), pl.ds(0, hdr_cols)], jnp.float32
        )
        if live_hdr_mask is not None:
            lk = jnp.where(live_hdr_mask, lk, -jnp.inf)
        lses.append(lk)
    w_cols = _unpack_weight_headers(
        _n_slot_weight_headers(lses), part_rows, used_blocks
    )
    acc = jnp.zeros((part_rows, vdim), jnp.float32)
    for k in range(num_senders):
        pk = pltpu.bitcast(
            recv_ref[k, pl.ds(HEADER_ROWS, part_rows), :], jnp.bfloat16
        ).astype(jnp.float32)
        acc = acc + jnp.where(w_cols[k] > 0.0, pk * w_cols[k], 0.0)
    return acc.astype(jnp.bfloat16)


def _merge_n_slots_tiled_into(
    recv_ref,
    out_dst,
    num_senders: int,
    *,
    part_rows: int,
    local: int,
    vdim: int,
    used_blocks: int,
    live_hdr_mask: jax.Array | None,
) -> None:
    """Row-tiled twin of ``_merge_n_slots`` + ``einshape('(tl)d->tld')`` that
    keeps at most one 32-row f32 accumulator tile (16 VREGs at ``vdim=512``)
    live across ``num_senders`` and writes ``bf16[tokens, local, vdim]`` slices
    directly into ``out_dst``."""
    hdr_cols = used_blocks * LANES
    n_chunks = -(-part_rows // LANES)
    lses = []
    for k in range(num_senders):
        lk = pltpu.bitcast(
            recv_ref[k, pl.ds(0, HEADER_ROWS), pl.ds(0, hdr_cols)], jnp.float32
        )
        if live_hdr_mask is not None:
            lk = jnp.where(live_hdr_mask, lk, -jnp.inf)
        lses.append(lk)
    trs = _transpose_weight_headers(_n_slot_weight_headers(lses), used_blocks)
    for c_idx in range(n_chunks):
        w_cs = [_chunk_weight_col(trs, k, c_idx) for k in range(num_senders)]
        c_row0 = c_idx * LANES
        c_rows = min(LANES, part_rows - c_row0)
        for off_o, r_outer, r_inner in _tile_steps(c_rows, local, HEADER_ROWS):
            t0 = (c_row0 + off_o) // local
            t_outer = r_outer // local
            bf16_subs = []
            for sub in range(0, r_outer, r_inner):
                r_sub = off_o + sub
                r_off = c_row0 + r_sub
                acc = jnp.zeros((r_inner, vdim), jnp.float32)
                for k in range(num_senders):
                    pk = pltpu.bitcast(
                        recv_ref[k, pl.ds(HEADER_ROWS + r_off, r_inner), :],
                        jnp.bfloat16,
                    ).astype(jnp.float32)
                    wk = w_cs[k][r_sub : r_sub + r_inner]
                    acc = acc + jnp.where(wk > 0.0, pk * wk, 0.0)
                bf16_subs.append(acc.astype(jnp.bfloat16))
            merged_tile = (
                jnp.concatenate(bf16_subs, axis=0)
                if len(bf16_subs) > 1
                else bf16_subs[0]
            )
            out_dst[pl.ds(t0, t_outer), :, :] = pltpu.einshape(
                "(tl)d->tld", merged_tile, t=t_outer, l=local
            )


def _quantize_rows_int8(o_f32: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Symmetric per-row int8: ``scale = absmax * f32(1 / 127)`` (``1`` on
    all-zero rows), ``q = clip(round_half_even(o * (1 / scale)), -127, 127)``.
    Returns ``(int8[rows, vdim], f32[rows, 1] scale)``."""
    amax = jnp.max(jnp.abs(o_f32), axis=1, keepdims=True)
    scale = jnp.where(amax > 0.0, amax * jnp.float32(1.0 / Q8_MAX), jnp.float32(1.0))
    inv = jnp.float32(1.0) / scale
    q = jnp.clip(jnp.round(o_f32 * inv), -Q8_MAX, Q8_MAX)
    return q.astype(jnp.int32).astype(jnp.int8), scale


def _pack_col_header_f32(
    col: jax.Array, part_rows: int, used_blocks: int, pad: float
) -> jax.Array:
    """Pack ``f32[part_rows, 1]`` into the ``f32[8, used_blocks * LANES]``
    header layout of ``_pack_lse_header`` (row ``c * 128 + j`` at sublane
    ``c % 8`` of lane block ``c // 8``, lane ``j``), padding with ``pad``.
    Each lane block's (up to 8) chunks are first laid side by side in lanes
    ``0..7`` of one ``(128, 128)`` tile, so a lane block costs one transpose."""
    n_chunks = -(-part_rows // LANES)
    pad_rows = n_chunks * LANES - part_rows
    c_pad = (
        jnp.pad(col, ((0, pad_rows), (0, 0)), constant_values=pad)
        if pad_rows > 0
        else col
    )
    lane = lax.broadcasted_iota(jnp.int32, (LANES, LANES), 1)
    lane_blocks = []
    for b in range(used_blocks):
        rem = min(8, max(0, n_chunks - b * 8))
        wide = jnp.full((LANES, LANES), pad, jnp.float32)
        for r in range(rem):
            c = b * 8 + r
            col_c = jnp.broadcast_to(
                c_pad[c * LANES : (c + 1) * LANES, :], (LANES, LANES)
            )
            wide = jnp.where(lane == r, col_c, wide)
        lane_blocks.append(wide.T[:8, :])
    return (
        jnp.concatenate(lane_blocks, axis=1) if len(lane_blocks) > 1 else lane_blocks[0]
    )


def _merge_q8_slots(
    q_recv,
    own_half,
    own_idx: jax.Array,
    num_q: int,
    *,
    part_rows: int,
    vdim: int,
    used_blocks: int,
    live_hdr_mask: jax.Array | None,
) -> jax.Array:
    """Final ``(1 + num_q)``-way float32 max-shifted LSE combine of the chip's
    own bf16 block ``own_half[own_idx]`` (summed first) and the ``num_q`` int8
    slots of ``q_recv`` (``[num_q, 32 + part_rows, vdim]``, header
    ``f32[8, 2 * hdr_cols]`` = LSE | scale) in slot order, each slot's scale
    folded into its weight in header space; rounded once to ``bf16``."""
    hdr_cols = used_blocks * LANES
    lses = [
        pltpu.bitcast(
            own_half[own_idx, pl.ds(0, HEADER_ROWS), pl.ds(0, hdr_cols)], jnp.float32
        )
    ]
    scales = []
    for k in range(num_q):
        hdr = pltpu.bitcast(
            q_recv[k, pl.ds(0, Q8_HEADER_ROWS), pl.ds(0, 2 * hdr_cols)], jnp.float32
        )
        lses.append(hdr[:, :hdr_cols])
        scales.append(hdr[:, hdr_cols:])
    if live_hdr_mask is not None:
        lses = [jnp.where(live_hdr_mask, lk, -jnp.inf) for lk in lses]

    w_cols = _unpack_weight_headers(
        _n_slot_weight_headers(lses, scales), part_rows, used_blocks
    )
    own = pltpu.bitcast(
        own_half[own_idx, pl.ds(HEADER_ROWS, part_rows), :], jnp.bfloat16
    ).astype(jnp.float32)
    acc = jnp.where(w_cols[0] > 0.0, own * w_cols[0], 0.0)
    for k in range(num_q):
        pk = q_recv[k, pl.ds(Q8_HEADER_ROWS, part_rows), :].astype(jnp.float32)
        acc = acc + pk * w_cols[k + 1]
    return acc.astype(jnp.bfloat16)


def _merge_q8_slots_tiled_into(
    q_recv,
    own_half,
    out_dst,
    own_idx: jax.Array,
    num_q: int,
    *,
    part_rows: int,
    local: int,
    vdim: int,
    used_blocks: int,
    live_hdr_mask: jax.Array | None,
) -> None:
    """Row-tiled twin of ``_merge_q8_slots`` + ``einshape('(tl)d->tld')`` that
    accumulates in 32-row f32 tiles and writes directly into ``out_dst``."""
    hdr_cols = used_blocks * LANES
    n_chunks = -(-part_rows // LANES)
    lses = [
        pltpu.bitcast(
            own_half[own_idx, pl.ds(0, HEADER_ROWS), pl.ds(0, hdr_cols)], jnp.float32
        )
    ]
    scales = []
    for k in range(num_q):
        hdr = pltpu.bitcast(
            q_recv[k, pl.ds(0, Q8_HEADER_ROWS), pl.ds(0, 2 * hdr_cols)], jnp.float32
        )
        lses.append(hdr[:, :hdr_cols])
        scales.append(hdr[:, hdr_cols:])
    if live_hdr_mask is not None:
        lses = [jnp.where(live_hdr_mask, lk, -jnp.inf) for lk in lses]

    trs = _transpose_weight_headers(
        _n_slot_weight_headers(lses, scales), used_blocks
    )
    for c_idx in range(n_chunks):
        w_cs = [_chunk_weight_col(trs, k, c_idx) for k in range(num_q + 1)]
        c_row0 = c_idx * LANES
        c_rows = min(LANES, part_rows - c_row0)
        for off_o, r_outer, r_inner in _tile_steps(c_rows, local, Q8_HEADER_ROWS):
            t0 = (c_row0 + off_o) // local
            t_outer = r_outer // local
            bf16_subs = []
            for sub in range(0, r_outer, r_inner):
                r_sub = off_o + sub
                r_off = c_row0 + r_sub
                own = pltpu.bitcast(
                    own_half[own_idx, pl.ds(HEADER_ROWS + r_off, r_inner), :],
                    jnp.bfloat16,
                ).astype(jnp.float32)
                w0 = w_cs[0][r_sub : r_sub + r_inner]
                acc = jnp.where(w0 > 0.0, own * w0, 0.0)
                for k in range(num_q):
                    pk = q_recv[k, pl.ds(Q8_HEADER_ROWS + r_off, r_inner), :].astype(
                        jnp.float32
                    )
                    wk = w_cs[k + 1][r_sub : r_sub + r_inner]
                    acc = acc + pk * wk
                bf16_subs.append(acc.astype(jnp.bfloat16))
            merged_tile = (
                jnp.concatenate(bf16_subs, axis=0)
                if len(bf16_subs) > 1
                else bf16_subs[0]
            )
            out_dst[pl.ds(t0, t_outer), :, :] = pltpu.einshape(
                "(tl)d->tld", merged_tile, t=t_outer, l=local
            )


def _dcp_online_lse_combine_single(
    partial: jax.Array,
    lse: jax.Array,
    *,
    num_cores: int,
    axis: str,
    rank: jax.Array | None = None,
    lane_axis: str | None = None,
    lane: jax.Array | None = None,
    live_tokens: jax.Array | None = None,
    mode: str = "pairs",
    out_vmem: bool = True,
    vmem_limit_bytes: int = DEFAULT_VMEM_LIMIT_BYTES,
    collective_id: int = COLLECTIVE_ID,
    double_barrier: bool = False,
    name_suffix: str = "",
    interpret: bool | pltpu.InterpretParams = False,
    wire: str = "bf16",
    fast_pairs: bool = False,
    w_uv: jax.Array | None = None,
    uv_schedule: UvSchedule | None = None,
) -> jax.Array:
    tokens, num_heads, vdim = partial.shape
    uv = w_uv is not None
    uv_sched = uv_schedule or UvSchedule()
    relay = uv and uv_sched.relay_diag != 0
    if relay:
        assert uv_sched.relay_diag in (1, 2, 3), uv_sched
    if relay and not relay_geometry_supported(tokens, num_heads, num_cores):
        raise ValueError(
            f"UvSchedule.relay_diag needs 4 chips and a live step of half a block: "
            f"tokens={tokens}, heads={num_heads}, cores={num_cores}"
        )
    if uv:
        # The kernel projects the latent partial itself; the exchange is in V.
        latent_dim, vdim = vdim, w_uv.shape[2]
        if not _uv_kernel_supported(num_heads, num_cores, mode, wire, fast_pairs):
            raise ValueError(
                f"w_uv needs the bf16 fast_pairs pairs mode with 8-aligned local "
                f"heads: heads={num_heads}, cores={num_cores}, mode={mode!r}, "
                f"wire={wire!r}, fast_pairs={fast_pairs}"
            )
    local = num_heads // num_cores
    part_rows = tokens * local
    n_chunks = -(-part_rows // LANES)
    used_blocks = -(-n_chunks // 8)
    hdr_cols = used_blocks * LANES
    block_rows = HEADER_ROWS + part_rows
    data_rank = rank is not None
    data_lane = lane_axis is not None and lane is not None
    sized = live_tokens is not None
    q8 = wire == "int8"
    use_fast_pairs = bool(fast_pairs) and mode == "pairs"
    if q8 and not _wire_geometry_ok(tokens, num_heads, num_cores, vdim, mode, wire):
        raise ValueError(
            f"wire='int8' unsupported for mode={mode!r}, tokens={tokens}, "
            f"heads={num_heads}, cores={num_cores}, vdim={vdim}"
        )
    q_block_rows = Q8_HEADER_ROWS + part_rows
    tiled_rows = LANES % local == 0

    def pop_headers(refs_list):
        me = refs_list.pop(0)[0] if data_rank else lax.axis_index(axis)
        if lane_axis is None:
            my_lane = None
        elif data_lane:
            my_lane = refs_list.pop(0)[0]
        elif data_rank:
            # Single-lane mesh (shape[lane_axis] == 1) under torch export:
            # constant 0 avoids emitting lax.axis_index / partition-id.
            my_lane = jnp.int32(0)
        else:
            my_lane = lax.axis_index(lane_axis)
        if sized:
            live = jnp.clip(refs_list.pop(0)[0], 0, tokens)
            live_elems = live * local
            step_rows = _live_step_rows(tokens, local)
            if q8 and step_rows % Q8_HEADER_ROWS != 0:
                step_rows = (
                    (step_rows + Q8_HEADER_ROWS - 1) // Q8_HEADER_ROWS
                ) * Q8_HEADER_ROWS
            if step_rows >= part_rows:
                sizes = None
            else:
                dma_part = jnp.minimum(
                    jnp.maximum(
                        ((live_elems + step_rows - 1) // step_rows) * step_rows,
                        step_rows,
                    ),
                    part_rows,
                )
                sizes = live_part_sizes(dma_part, part_rows, step_rows=step_rows)
            live_hdr_mask = _header_live_mask(live_elems, used_blocks)
        else:
            sizes = None
            live_hdr_mask = None
        return me, my_lane, sizes, live_hdr_mask

    def make_peer_fn(my_lane):
        def peer_id(j):
            if not data_rank and lane_axis is None:
                return (jnp.int32(j),)
            ids = {axis: jnp.int32(j)}
            if lane_axis is not None:
                ids[lane_axis] = my_lane
            return ids

        return peer_id

    def start_barrier(peer_id):
        sem = pltpu.get_barrier_semaphore()
        for j in range(num_cores):
            pl.semaphore_signal(sem, 1, device_id=peer_id(j), device_id_type=MESH)
        return sem

    def wait_barrier(sem, peer_id, barrier2_sem: Any = None):
        pl.semaphore_wait(sem, num_cores)
        if barrier2_sem is not None:
            for j in range(num_cores):
                pl.semaphore_signal(
                    barrier2_sem, 1, device_id=peer_id(j), device_id_type=MESH
                )
            pl.semaphore_wait(barrier2_sem, num_cores)

    def run_barrier(peer_id, barrier2_sem: Any = None):
        sem = start_barrier(peer_id)
        wait_barrier(sem, peer_id, barrier2_sem)

    def slice_block(buf_ref, idx, part_sz):
        total_sz = HEADER_ROWS + part_sz
        if total_sz == block_rows:
            return buf_ref.at[idx]
        return buf_ref.at[idx, pl.ds(0, total_sz)]

    def span_blocks(buf_ref, copies: int, part_sz: int):
        total_sz = HEADER_ROWS + part_sz
        if total_sz == block_rows:
            return buf_ref.at[pl.ds(0, copies)]
        return buf_ref.at[pl.ds(0, copies), pl.ds(0, total_sz)]

    if mode == "flat":

        def flat_kernel(*refs):
            refs_list = list(refs)
            me, my_lane, sizes, live_hdr_mask = pop_headers(refs_list)
            barrier2_sem: Any = refs_list.pop() if double_barrier else None
            out_sem: Any = None
            v_out: Any = None
            if not out_vmem:
                out_sem = refs_list.pop()
                v_out = refs_list.pop()
            (
                part_ref,
                lse_ref,
                out_ref,
                send_buf,
                recv_buf,
                send_sem,
                recv_sem,
                loc_sem,
            ) = refs_list
            peer_id = make_peer_fn(my_lane)
            run_barrier(peer_id, barrier2_sem)

            p_wtld = pltpu.einshape(
                "t(wl)d->w(tl)d", part_ref[...], w=num_cores, l=local
            )
            packed_hdrs = _pack_all_lse_headers(
                lse_ref[...], tokens, num_cores, local, used_blocks
            )
            for d in range(num_cores):
                send_buf[d, pl.ds(0, HEADER_ROWS), pl.ds(0, hdr_cols)] = packed_hdrs[d]
                send_buf[d, pl.ds(HEADER_ROWS, part_rows), :] = pltpu.bitcast(
                    p_wtld[d], jnp.int16
                )

            def launch_flat(part_sz: int):
                dst_mine = slice_block(recv_buf, me, part_sz)
                for s in range(1, num_cores):
                    to = lax.rem(me + s, num_cores)
                    pltpu.make_async_remote_copy(
                        src_ref=slice_block(send_buf, to, part_sz),
                        dst_ref=dst_mine,
                        send_sem=send_sem,
                        recv_sem=recv_sem,
                        device_id=peer_id(to),
                        device_id_type=MESH,
                    ).start()
                pltpu.make_async_copy(
                    slice_block(send_buf, me, part_sz), dst_mine, loc_sem
                ).start()

            def wait_flat(sem, copies: int):
                if sizes is None:
                    wait_bytes_of(span_blocks(recv_buf, copies, part_rows), sem)
                    return
                for part_sz, taken in sizes:

                    @pl.when(taken)
                    def _(part_sz=part_sz):
                        wait_bytes_of(span_blocks(recv_buf, copies, part_sz), sem)

            if sizes is None:
                launch_flat(part_rows)
                wait_bytes_of(span_blocks(recv_buf, num_cores - 1, part_rows), recv_sem)
                wait_bytes_of(span_blocks(recv_buf, 1, part_rows), loc_sem)
            else:
                for part_sz, taken in sizes:

                    @pl.when(taken)
                    def _(part_sz=part_sz):
                        launch_flat(part_sz)
                        wait_bytes_of(
                            span_blocks(recv_buf, num_cores - 1, part_sz), recv_sem
                        )
                        wait_bytes_of(span_blocks(recv_buf, 1, part_sz), loc_sem)

            out_dst = out_ref if out_vmem else v_out
            if tiled_rows:
                _merge_n_slots_tiled_into(
                    recv_buf,
                    out_dst,
                    num_cores,
                    part_rows=part_rows,
                    local=local,
                    vdim=vdim,
                    used_blocks=used_blocks,
                    live_hdr_mask=live_hdr_mask,
                )
            else:
                merged = _merge_n_slots(
                    recv_buf,
                    num_cores,
                    part_rows=part_rows,
                    vdim=vdim,
                    used_blocks=used_blocks,
                    live_hdr_mask=live_hdr_mask,
                )
                out_dst[...] = pltpu.einshape(
                    "(tl)d->tld", merged, t=tokens, l=local
                )
            if out_vmem:
                wait_flat(send_sem, num_cores - 1)
            else:
                out_cp = pltpu.make_async_copy(v_out, out_ref, out_sem)
                out_cp.start()
                wait_flat(send_sem, num_cores - 1)
                out_cp.wait()

        kernel_fn = flat_kernel
        scratch = [
            pltpu.VMEM((num_cores, block_rows, vdim), jnp.int16),
            pltpu.VMEM((num_cores, block_rows, vdim), jnp.int16),
            pltpu.SemaphoreType.DMA,
            pltpu.SemaphoreType.DMA,
            pltpu.SemaphoreType.DMA,
        ]
    else:
        chips = num_cores // 2
        direct_head_slice = local % 8 == 0
        chip_head_slice = not direct_head_slice and (2 * local) % 8 == 0
        compact_own = use_fast_pairs and direct_head_slice

        def pairs_kernel(*refs):
            refs_list = list(refs)
            me, my_lane, sizes, live_hdr_mask = pop_headers(refs_list)
            w_hbm: Any = refs_list.pop(2) if uv else None
            relay_sems: Any = refs_list.pop() if relay else None
            fin_hdr: Any = refs_list.pop() if relay else None
            relay_out: Any = refs_list.pop() if relay else None
            rin: Any = refs_list.pop() if relay else None
            uv_sem: Any = refs_list.pop() if uv else None
            uv_buf: Any = refs_list.pop() if uv else None
            pv_ref: Any = refs_list.pop() if uv else None
            barrier2_sem: Any = refs_list.pop() if double_barrier else None
            out_sem: Any = None
            v_out: Any = None
            if not out_vmem:
                out_sem = refs_list.pop()
                v_out = refs_list.pop()
            q_send: Any = None
            q_recv: Any = None
            chunk_f32: Any = None
            chip_recv: Any = None
            loc_sem: Any = None
            own_hdrs: Any = None
            own_half: Any = None
            if q8 and use_fast_pairs:
                if compact_own:
                    (
                        part_ref,
                        lse_ref,
                        out_ref,
                        own_hdrs,
                        own_half,
                        mate_send,
                        mate_recv,
                        q_send,
                        q_recv,
                        chunk_f32,
                        s0,
                        r0,
                        s1,
                        r1,
                    ) = refs_list
                else:
                    (
                        part_ref,
                        lse_ref,
                        out_ref,
                        own_half,
                        mate_send,
                        mate_recv,
                        q_send,
                        q_recv,
                        chunk_f32,
                        s0,
                        r0,
                        s1,
                        r1,
                    ) = refs_list
            elif q8:
                (
                    part_ref,
                    lse_ref,
                    out_ref,
                    own_half,
                    mate_send,
                    mate_recv,
                    q_send,
                    q_recv,
                    chunk_f32,
                    s0,
                    r0,
                    s1,
                    r1,
                ) = refs_list
            elif use_fast_pairs:
                if compact_own:
                    (
                        part_ref,
                        lse_ref,
                        out_ref,
                        own_hdrs,
                        own_half,
                        mate_send,
                        mate_recv,
                        chip_recv,
                        s0,
                        r0,
                        s1,
                        r1,
                    ) = refs_list
                else:
                    (
                        part_ref,
                        lse_ref,
                        out_ref,
                        own_half,
                        mate_send,
                        mate_recv,
                        chip_recv,
                        s0,
                        r0,
                        s1,
                        r1,
                    ) = refs_list
            else:
                (
                    part_ref,
                    lse_ref,
                    out_ref,
                    own_half,
                    mate_send,
                    mate_recv,
                    chip_recv,
                    s0,
                    r0,
                    s1,
                    r1,
                    loc_sem,
                ) = refs_list
            parity = lax.rem(me, 2)
            mate_p = 1 - parity
            chip = lax.div(me, 2)
            mate = lax.bitwise_xor(me, 1)
            peer_id = make_peer_fn(my_lane)
            if use_fast_pairs:
                bsem = start_barrier(peer_id)
            else:
                bsem = None
                run_barrier(peer_id, barrier2_sem)

            # For q8 fast_pairs, send farthest ICI hops first (e.g. (2,1,3,0) on
            # 4 chips) while writing into fixed receiver slot `d_s - 1` so final
            # merge order is bitwise identical to `fast_pairs=False`.
            hop_order = (
                tuple(sorted(range(1, chips), key=lambda d: -min(d, chips - d))) + (0,)
                if (q8 and use_fast_pairs)
                else tuple(range(1, chips)) + (0,)
            )
            prefetch_mates = 1 if (q8 and use_fast_pairs) else min(2, chips)
            # Mate blocks packed ahead of the Stage 1 merge that needs them.
            mate_lead = prefetch_mates
            uv_depth = 2
            if uv:
                if uv_sched.hop_order is not None:
                    assert sorted(uv_sched.hop_order) == list(range(1, chips))
                    hop_order = tuple(uv_sched.hop_order) + (0,)
                prefetch_mates = min(uv_sched.prefetch_mates, chips)
                mate_lead = min(uv_sched.mate_lead, prefetch_mates)
                uv_depth = uv_sched.uv_depth
            relay_h0_rows = min(part_rows, -(-n_chunks // 2) * LANES)

            def step_chip(step: int) -> jax.Array:
                """The chip whose head block step `step` merges and sends."""
                if relay:
                    return lax.bitwise_xor(chip, uv_sched.relay_masks[step])
                return lax.rem(chip + hop_order[step], chips)

            # w_uv: the head blocks are projected into `pv_ref` in the order the
            # schedule below first reads them (mate blocks as they are packed,
            # own blocks before their mate block is awaited), W_UV streamed from
            # HBM two blocks ahead, so the projection runs under the exchange.
            def head_block(h: Any, rows: Any = None) -> jax.Array:
                """Head block ``[h, h + local)`` of the partial the exchange
                sends, ``[rows or T, local, D]``: the projected one with w_uv
                (one block per leading index: a store at an 8-head offset is
                half a bf16 tile, which Mosaic cannot address)."""
                if uv:
                    blk = pv_ref.at[lax.div(h, local)]
                    return blk[...] if rows is None else blk[rows]
                return part_ref[
                    slice(None) if rows is None else rows, pl.ds(h, local), :
                ]

            uv_order: list[tuple[str, int]] = []
            uv_heads: list[Any] = []
            uv_next = [0]
            if uv:
                uv_order = [("mate", s_pre) for s_pre in range(prefetch_mates)]
                for s in range(chips):
                    if prefetch_mates <= s + mate_lead < chips:
                        uv_order.append(("mate", s + mate_lead))
                    uv_order.append(("own", s))
                for kind, step in uv_order:
                    to_u = step_chip(step)
                    side = mate_p if kind == "mate" else parity
                    uv_heads.append(pl.multiple_of((2 * to_u + side) * local, 8))

            def uv_copy(i: int):
                return pltpu.make_async_copy(
                    w_hbm.at[pl.ds(uv_heads[i], local)],
                    uv_buf.at[i % uv_depth],
                    uv_sem.at[i % uv_depth],
                )

            def project_next(kind: str, step: int):
                i = uv_next[0]
                assert uv_order[i] == (kind, step), (uv_order[i], kind, step)
                uv_next[0] += 1
                uv_copy(i).wait()
                h0 = uv_heads[i]
                p_htc = jnp.swapaxes(part_ref[:, pl.ds(h0, local), :], 0, 1)
                outs = [
                    jnp.dot(
                        p_htc[j],
                        uv_buf[i % uv_depth, j],
                        preferred_element_type=jnp.float32,
                    ).astype(jnp.bfloat16)
                    for j in range(local)
                ]
                pv_ref[lax.div(h0, local)] = jnp.swapaxes(
                    jnp.stack(outs, axis=0), 0, 1
                )
                if i + uv_depth < len(uv_order):
                    uv_copy(i + uv_depth).start()

            if uv:
                for i in range(min(uv_depth, len(uv_order))):
                    uv_copy(i).start()

            def push_mate_step(s: int, to: jax.Array, part_sz: int):
                pltpu.make_async_remote_copy(
                    src_ref=slice_block(mate_send, to, part_sz),
                    dst_ref=slice_block(mate_recv, to, part_sz),
                    send_sem=s0,
                    recv_sem=r0.at[s],
                    device_id=peer_id(mate),
                    device_id_type=MESH,
                ).start()

            def launch_mate(s: int, to: jax.Array):
                if sizes is None:
                    push_mate_step(s, to, part_rows)
                else:
                    for part_sz, taken in sizes:

                        @pl.when(taken)
                        def _(s=s, to=to, part_sz=part_sz):
                            push_mate_step(s, to, part_sz)

            def push_chip_step(s: int, to: jax.Array, is_remote: bool, part_sz: int):
                src_idx = jnp.int32(s) if (compact_own and not q8) else to
                src = slice_block(own_half, src_idx, part_sz)
                dst = slice_block(chip_recv, chip, part_sz)
                if is_remote:
                    pltpu.make_async_remote_copy(
                        src_ref=src,
                        dst_ref=dst,
                        send_sem=s1,
                        recv_sem=r1,
                        device_id=peer_id(2 * to + parity),
                        device_id_type=MESH,
                    ).start()
                else:
                    pltpu.make_async_copy(src, dst, loc_sem).start()

            def wait_blocks(buf_ref, sem, copies: int):
                if sizes is None:
                    wait_bytes_of(span_blocks(buf_ref, copies, part_rows), sem)
                    return
                for part_sz, taken in sizes:

                    @pl.when(taken)
                    def _(part_sz=part_sz):
                        wait_bytes_of(span_blocks(buf_ref, copies, part_sz), sem)

            def slice_q(buf_ref, idx: int, part_sz: int):
                rows = Q8_HEADER_ROWS + part_sz
                if rows == q_block_rows:
                    return buf_ref.at[idx]
                return buf_ref.at[idx, pl.ds(0, rows)]

            def span_q(buf_ref, copies: int, part_sz: int):
                rows = Q8_HEADER_ROWS + part_sz
                if rows == q_block_rows:
                    return buf_ref.at[pl.ds(0, copies)]
                return buf_ref.at[pl.ds(0, copies), pl.ds(0, rows)]

            def push_q_step(slot: int, to: jax.Array, part_sz: int):
                # Slot `slot` on the receiver holds chip (to - 1 - slot) % chips,
                # so the final merge knows every int8 slot statically regardless
                # of hop send order.
                pltpu.make_async_remote_copy(
                    src_ref=slice_q(q_send, slot, part_sz),
                    dst_ref=slice_q(q_recv, slot, part_sz),
                    send_sem=s1,
                    recv_sem=r1,
                    device_id=peer_id(2 * to + parity),
                    device_id_type=MESH,
                ).start()

            def push_q_range(slot: int, to: jax.Array, row0: int, n_rows: int):
                pltpu.make_async_remote_copy(
                    src_ref=q_send.at[slot, pl.ds(row0, n_rows)],
                    dst_ref=q_recv.at[slot, pl.ds(row0, n_rows)],
                    send_sem=s1,
                    recv_sem=r1,
                    device_id=peer_id(2 * to + parity),
                    device_id_type=MESH,
                ).start()

            def wait_q(buf_ref, sem, copies: int):
                if sizes is None:
                    wait_bytes_of(span_q(buf_ref, copies, part_rows), sem)
                    return
                for part_sz, taken in sizes:

                    @pl.when(taken)
                    def _(part_sz=part_sz):
                        wait_bytes_of(span_q(buf_ref, copies, part_sz), sem)

            def read_own_hdr(to: jax.Array):
                if compact_own:
                    return own_hdrs[to, :, :]
                return own_half[to, pl.ds(0, HEADER_ROWS), pl.ds(0, hdr_cols)]

            packed_hdrs = _pack_all_lse_headers(
                lse_ref[...], tokens, num_cores, local, used_blocks
            )
            for i in range(chips):
                h_even = packed_hdrs[2 * i]
                h_odd = packed_hdrs[2 * i + 1]
                h_own_i = jnp.where(parity == 0, h_even, h_odd)
                if compact_own:
                    own_hdrs[i, :, :] = h_own_i
                else:
                    own_half[i, pl.ds(0, HEADER_ROWS), pl.ds(0, hdr_cols)] = h_own_i
                mate_send[i, pl.ds(0, HEADER_ROWS), pl.ds(0, hdr_cols)] = jnp.where(
                    parity == 0, h_odd, h_even
                )

            def pack_mate_block(to: jax.Array):
                if direct_head_slice:
                    h_mate = pl.multiple_of((2 * to + mate_p) * local, 8)
                    if q8 and use_fast_pairs and tokens > 16 and tokens % 16 == 0:
                        for t0 in range(0, tokens, 16):
                            mate_prt = pltpu.einshape(
                                "tld->(tl)d",
                                part_ref[pl.ds(t0, 16), pl.ds(h_mate, local), :],
                            )
                            mate_send[
                                to, pl.ds(HEADER_ROWS + t0 * local, 16 * local), :
                            ] = pltpu.bitcast(mate_prt, jnp.int16)
                    else:
                        mate_prt = pltpu.einshape("tld->(tl)d", head_block(h_mate))
                        mate_send[to, pl.ds(HEADER_ROWS, part_rows), :] = pltpu.bitcast(
                            mate_prt, jnp.int16
                        )
                elif chip_head_slice:
                    h_chip = pl.multiple_of(2 * to * local, 8)
                    pair_prt = pltpu.einshape(
                        "t(ql)d->q(tl)d",
                        part_ref[:, pl.ds(h_chip, 2 * local), :],
                        q=2,
                        l=local,
                    )
                    b_even = pltpu.bitcast(pair_prt[0], jnp.int16)
                    b_odd = pltpu.bitcast(pair_prt[1], jnp.int16)
                    mate_send[to, pl.ds(HEADER_ROWS, part_rows), :] = jnp.where(
                        parity == 0, b_odd, b_even
                    )
                    own_half[to, pl.ds(HEADER_ROWS, part_rows), :] = jnp.where(
                        parity == 0, b_even, b_odd
                    )

            if use_fast_pairs:
                if direct_head_slice or chip_head_slice:
                    # Overlap LSE header + initial mate packing with entry barrier.
                    for s_pre in range(prefetch_mates):
                        if uv:
                            project_next("mate", s_pre)
                        pack_mate_block(step_chip(s_pre))
                    wait_barrier(bsem, peer_id, barrier2_sem)
                    for s_pre in range(prefetch_mates):
                        launch_mate(s_pre, step_chip(s_pre))
                else:
                    p_qctld = pltpu.einshape(
                        "t(cql)d->qc(tl)d", part_ref[...], c=chips, q=2, l=local
                    )
                    for i in range(chips):
                        b_even = pltpu.bitcast(p_qctld[0, i], jnp.int16)
                        b_odd = pltpu.bitcast(p_qctld[1, i], jnp.int16)
                        mate_send[i, pl.ds(HEADER_ROWS, part_rows), :] = jnp.where(
                            parity == 0, b_odd, b_even
                        )
                    wait_barrier(bsem, peer_id, barrier2_sem)
                    for s in range(chips):
                        to = lax.rem(chip + hop_order[s], chips)
                        launch_mate(s, to)
                    for i in range(chips):
                        b_even = pltpu.bitcast(p_qctld[0, i], jnp.int16)
                        b_odd = pltpu.bitcast(p_qctld[1, i], jnp.int16)
                        own_half[i, pl.ds(HEADER_ROWS, part_rows), :] = jnp.where(
                            parity == 0, b_even, b_odd
                        )
            elif direct_head_slice:
                # Stage 0 (pipelined): slice only mate's 8-sublane-aligned heads
                # directly from VMEM `part_ref` in rotated chip order and launch
                # each intra-chip DMA immediately (skipping `own_half` partial
                # staging and all full-block `jnp.where` selects).
                for s in range(chips):
                    to = lax.rem(chip + 1 + s, chips)
                    pack_mate_block(to)
                    launch_mate(s, to)
            elif chip_head_slice:
                # 2 * local is 8-sublane aligned (e.g. 64 heads over 16 cores ->
                # local=4, 8 heads per chip): slice one chip's head pair at a
                # time in rotated chip order and launch each intra-chip DMA
                # immediately without a full-tensor [T, H, D] VMEM relayout.
                for s in range(chips):
                    to = lax.rem(chip + 1 + s, chips)
                    h_chip = pl.multiple_of(2 * to * local, 8)
                    pair_prt = pltpu.einshape(
                        "t(ql)d->q(tl)d",
                        part_ref[:, pl.ds(h_chip, 2 * local), :],
                        q=2,
                        l=local,
                    )
                    b_even = pltpu.bitcast(pair_prt[0], jnp.int16)
                    b_odd = pltpu.bitcast(pair_prt[1], jnp.int16)
                    mate_send[to, pl.ds(HEADER_ROWS, part_rows), :] = jnp.where(
                        parity == 0, b_odd, b_even
                    )
                    launch_mate(s, to)
                    own_half[to, pl.ds(HEADER_ROWS, part_rows), :] = jnp.where(
                        parity == 0, b_even, b_odd
                    )
            else:
                p_qctld = pltpu.einshape(
                    "t(cql)d->qc(tl)d", part_ref[...], c=chips, q=2, l=local
                )
                for i in range(chips):
                    b_even = pltpu.bitcast(p_qctld[0, i], jnp.int16)
                    b_odd = pltpu.bitcast(p_qctld[1, i], jnp.int16)
                    mate_send[i, pl.ds(HEADER_ROWS, part_rows), :] = jnp.where(
                        parity == 0, b_odd, b_even
                    )
                for s in range(chips):
                    to = lax.rem(chip + 1 + s, chips)
                    launch_mate(s, to)
                for i in range(chips):
                    b_even = pltpu.bitcast(p_qctld[0, i], jnp.int16)
                    b_odd = pltpu.bitcast(p_qctld[1, i], jnp.int16)
                    own_half[i, pl.ds(HEADER_ROWS, part_rows), :] = jnp.where(
                        parity == 0, b_even, b_odd
                    )


            def relay_stage1():
                """Stage 1 with the diagonal chip's block relayed (UvSchedule.relay_diag).

                Steps merge, in order, the blocks of the diagonal chip (D role:
                its first-half rows go to the x neighbour, the rest to the y
                neighbour), of the x and y neighbours (the half each receives
                directly), then this chip's own block. Each neighbour's other half
                is merged with the diagonal's half it relays before it is sent.
                """
                x_chip = lax.bitwise_xor(chip, uv_sched.relay_masks[1])
                y_chip = lax.bitwise_xor(chip, uv_sched.relay_masks[2])
                h_rows = (relay_h0_rows, part_rows - relay_h0_rows)
                h_row0 = (0, relay_h0_rows)
                h_chunks = (
                    (0, relay_h0_rows // LANES),
                    (relay_h0_rows // LANES, n_chunks),
                )
                rsem = relay_sems  # [rin x, rin y, fin (x,h0), (x,h1), (y,h0), (y,h1)]
                # Half 1 holds live rows only when the live DMA size is the full
                # block (relay_h0_rows is the live-size step: see relay_supported).
                h1_live = None
                if sizes is not None:
                    for part_sz, taken in sizes:
                        if part_sz > relay_h0_rows:
                            h1_live = taken if h1_live is None else h1_live | taken

                def when_live(half: int, fn):
                    if half == 1 and sizes is not None:
                        pl.when(h1_live)(fn)
                    else:
                        fn()

                def piece_views(blk, hdr, half: int):
                    return (
                        hdr,
                        blk.at[pl.ds(HEADER_ROWS + h_row0[half], h_rows[half])],
                    )

                sent: list[tuple[Any, Any, int]] = []

                def push_piece(src_blk, half: int, dst_blk, dst_hdr, sem, to_chip):
                    src_hdr = src_blk.at[pl.ds(0, HEADER_ROWS)]
                    sh, sd = piece_views(src_blk, src_hdr, half)
                    dh, dd = piece_views(dst_blk, dst_hdr, half)

                    def go():
                        for src, dst in ((sh, dh), (sd, dd)):
                            pltpu.make_async_remote_copy(
                                src_ref=src,
                                dst_ref=dst,
                                send_sem=s1,
                                recv_sem=sem,
                                device_id=peer_id(2 * to_chip + parity),
                                device_id_type=MESH,
                            ).start()

                    when_live(half, go)
                    sent.append((sh, sd, half))

                def wait_piece(blk, hdr, half: int, sem):
                    def go():
                        for v in piece_views(blk, hdr, half):
                            wait_bytes_of(v, sem)

                    when_live(half, go)

                def merge_into(srcs, hdrs, store, chunks):
                    """LSE merge of the rows of `chunks` of the blocks `srcs`
                    (callables row0, rows -> f32), headers `hdrs` (int16)."""
                    if len(srcs) == 2:
                        l_out, wa_hdr, wb_hdr = _two_block_lse_weights(
                            hdrs[0], hdrs[1], live_hdr_mask
                        )
                        w_hdrs = [wa_hdr, wb_hdr]
                    else:
                        lses = []
                        for h in hdrs:
                            lk = pltpu.bitcast(h, jnp.float32)
                            if live_hdr_mask is not None:
                                lk = jnp.where(live_hdr_mask, lk, -jnp.inf)
                            lses.append(lk)
                        l_out = None
                        w_hdrs = _n_slot_weight_headers(lses)
                    trs = _transpose_weight_headers(w_hdrs, used_blocks)
                    for c_idx in range(*chunks):
                        w_cs = [_chunk_weight_col(trs, k, c_idx) for k in range(len(srcs))]
                        c_row0 = c_idx * LANES
                        c_rows = min(LANES, part_rows - c_row0)
                        for off_o, r_outer, r_inner in _tile_steps(
                            c_rows, local, HEADER_ROWS
                        ):
                            subs = []
                            for sub in range(0, r_outer, r_inner):
                                r_sub = off_o + sub
                                r_off = c_row0 + r_sub
                                acc = None
                                for k, src in enumerate(srcs):
                                    wk = w_cs[k][r_sub : r_sub + r_inner]
                                    term = jnp.where(
                                        wk > 0.0, src(r_off, r_inner) * wk, 0.0
                                    )
                                    acc = term if acc is None else acc + term
                                subs.append(acc.astype(jnp.bfloat16))
                            store(c_row0 + off_o, r_outer, subs)
                    return l_out

                def block_rows_f32(blk):
                    return lambda r0, n: pltpu.bitcast(
                        blk[pl.ds(HEADER_ROWS + r0, n), :], jnp.bfloat16
                    ).astype(jnp.float32)

                def store_block(blk):
                    def store(r0, n, subs):
                        tile = jnp.concatenate(subs, axis=0) if len(subs) > 1 else subs[0]
                        blk[pl.ds(HEADER_ROWS + r0, n), :] = pltpu.bitcast(
                            tile, jnp.int16
                        )

                    return store

                def stage0_merge(s: int, to, dst_blk):
                    """Own projected block of chip `to` + mate's block -> dst."""
                    h_own = pl.multiple_of((2 * to + parity) * local, 8)

                    def own_rows(r0, n):
                        return pltpu.einshape(
                            "tld->(tl)d",
                            head_block(h_own, pl.ds(r0 // local, n // local)),
                        ).astype(jnp.float32)

                    l_out = merge_into(
                        [own_rows, block_rows_f32(mate_recv.at[to])],
                        [
                            read_own_hdr(to),
                            mate_recv[to, pl.ds(0, HEADER_ROWS), pl.ds(0, hdr_cols)],
                        ],
                        store_block(dst_blk),
                        (0, n_chunks),
                    )
                    dst_blk[pl.ds(0, HEADER_ROWS), pl.ds(0, hdr_cols)] = pltpu.bitcast(
                        l_out, jnp.int16
                    )

                fin = (chip_recv.at[0], chip_recv.at[1])  # from x, from y
                own_blk = chip_recv.at[2]
                blk_d, blk_x, blk_y = own_half.at[0], own_half.at[1], own_half.at[2]
                merged = (blk_d, blk_x, blk_y, own_blk)
                for s in range(chips):
                    if prefetch_mates <= s + mate_lead < chips:
                        s_nxt = s + mate_lead
                        to_nxt = step_chip(s_nxt)
                        project_next("mate", s_nxt)
                        pack_mate_block(to_nxt)
                        launch_mate(s_nxt, to_nxt)
                    to = step_chip(s)
                    project_next("own", s)
                    wait_blocks(mate_recv, r0.at[s], 1)
                    stage0_merge(s, to, merged[s])
                    if s == 0:  # D role: half 0 to the x neighbour, half 1 to y
                        for half, to_chip in ((0, x_chip), (1, y_chip)):
                            push_piece(blk_d, half, rin.at[half], rin.at[half, pl.ds(0, HEADER_ROWS)], rsem.at[half], to_chip)
                    elif s == 1:  # direct half 0 to the x neighbour (its fin from-x)
                        push_piece(blk_x, 0, fin[0], fin_hdr.at[0], rsem.at[2], x_chip)
                    elif s == 2:  # direct half 1 to the y neighbour (its fin from-y)
                        push_piece(blk_y, 1, fin[1], fin_hdr.at[3], rsem.at[5], y_chip)
                        # Relays: the x neighbour's half 1 is mine + the diagonal's
                        # (relayed to me by y), the y neighbour's half 0 is mine +
                        # the diagonal's (relayed to me by x).
                        for half, blk, to_chip, fin_k, f_hdr, f_sem in (
                            (1, blk_x, x_chip, 0, 1, 3),
                            (0, blk_y, y_chip, 1, 2, 4),
                        ):
                            wait_piece(rin.at[half], rin.at[half, pl.ds(0, HEADER_ROWS)], half, rsem.at[half])

                            def relay_merge(half=half, blk=blk):
                                l_out = merge_into(
                                    [block_rows_f32(blk), block_rows_f32(rin.at[half])],
                                    [
                                        blk[pl.ds(0, HEADER_ROWS), pl.ds(0, hdr_cols)],
                                        rin[half, pl.ds(0, HEADER_ROWS), pl.ds(0, hdr_cols)],
                                    ],
                                    store_block(relay_out.at[half]),
                                    h_chunks[half],
                                )
                                relay_out[half, pl.ds(0, HEADER_ROWS), pl.ds(0, hdr_cols)] = (
                                    pltpu.bitcast(l_out, jnp.int16)
                                )

                            when_live(half, relay_merge)
                            push_piece(relay_out.at[half], half, fin[fin_k], fin_hdr.at[f_hdr], rsem.at[f_sem], to_chip)

                # Final: own + from-x + from-y per half (from-x carries x's own
                # half 0 and the x-relayed half 1; from-y the other way round).
                out_dst = out_ref if out_vmem else v_out
                for half, hx, hy, sx, sy in ((0, 0, 2, 2, 4), (1, 1, 3, 3, 5)):
                    wait_piece(fin[0], fin_hdr.at[hx], half, rsem.at[sx])
                    wait_piece(fin[1], fin_hdr.at[hy], half, rsem.at[sy])

                    def store_out(r0, n, subs):
                        tile = jnp.concatenate(subs, axis=0) if len(subs) > 1 else subs[0]
                        out_dst[pl.ds(r0 // local, n // local), :, :] = pltpu.einshape(
                            "(tl)d->tld", tile, t=n // local, l=local
                        )

                    merge_into(
                        [block_rows_f32(own_blk), block_rows_f32(fin[0]), block_rows_f32(fin[1])],
                        [
                            own_blk[pl.ds(0, HEADER_ROWS), pl.ds(0, hdr_cols)],
                            fin_hdr[hx, :, pl.ds(0, hdr_cols)],
                            fin_hdr[hy, :, pl.ds(0, hdr_cols)],
                        ],
                        store_out,
                        h_chunks[half],
                    )

                # Drain: every mate block and every piece sent.
                if sizes is None:
                    wait_bytes_of(span_blocks(mate_recv, chips, part_rows), s0)
                else:
                    for part_sz, taken in sizes:

                        @pl.when(taken)
                        def _(part_sz=part_sz):
                            wait_bytes_of(span_blocks(mate_recv, chips, part_sz), s0)
                for sh, sd, half in sent:

                    def drain_piece(sh=sh, sd=sd):
                        wait_bytes_of(sh, s1)
                        wait_bytes_of(sd, s1)

                    when_live(half, drain_piece)
                if not out_vmem:
                    out_cp = pltpu.make_async_copy(v_out, out_ref, out_sem)
                    out_cp.start()
                    out_cp.wait()

            if relay:
                relay_stage1()
                assert uv_next[0] == len(uv_order), (uv_next[0], uv_order)
                return

            # Stage 1 (pipelined): as each mate block lands, combine in f32
            # in 32-row sub-tiles (keeping live f32 tiles within physical VREGs)
            # and immediately push over ICI to `2*to+parity`.
            sub_iota = (
                lax.broadcasted_iota(jnp.int32, (8, LANES), 0)
                if (q8 and not use_fast_pairs)
                else None
            )
            for s in range(chips):
                if (
                    use_fast_pairs
                    and (direct_head_slice or chip_head_slice)
                    and prefetch_mates <= s + mate_lead < chips
                ):
                    s_nxt = s + mate_lead
                    to_nxt = lax.rem(chip + hop_order[s_nxt], chips)
                    if uv:
                        project_next("mate", s_nxt)
                    pack_mate_block(to_nxt)
                    launch_mate(s_nxt, to_nxt)
                d_s = hop_order[s]
                to = lax.rem(chip + d_s, chips)
                if uv:
                    project_next("own", s)
                wait_blocks(mate_recv, r0.at[s], 1)
                is_remote = d_s != 0
                q_slot = d_s - 1
                if tiled_rows:
                    h_own = (
                        pl.multiple_of((2 * to + parity) * local, 8)
                        if direct_head_slice
                        else None
                    )
                    l_out, wa_hdr, wb_hdr = _two_block_lse_weights(
                        read_own_hdr(to),
                        mate_recv[to, pl.ds(0, HEADER_ROWS), pl.ds(0, hdr_cols)],
                        live_hdr_mask,
                    )
                    trs2 = _transpose_weight_headers([wa_hdr, wb_hdr], used_blocks)
                    if q8 and is_remote:
                        if use_fast_pairs:
                            def quant_chunk(c_idx: int):
                                wa_c = _chunk_weight_col(trs2, 0, c_idx)
                                wb_c = _chunk_weight_col(trs2, 1, c_idx)
                                c_row0 = c_idx * LANES
                                c_rows = min(LANES, part_rows - c_row0)
                                m128_parts = []
                                for off_o, r_outer, r_inner in _tile_steps(
                                    c_rows, local, Q8_HEADER_ROWS
                                ):
                                    own_bf16 = (
                                        pltpu.einshape(
                                            "tld->(tl)d",
                                            part_ref[
                                                pl.ds(
                                                    (c_row0 + off_o) // local,
                                                    r_outer // local,
                                                ),
                                                pl.ds(h_own, local),
                                                :,
                                            ],
                                        )
                                        if direct_head_slice
                                        else None
                                    )
                                    for sub in range(0, r_outer, r_inner):
                                        r_sub = off_o + sub
                                        r_off = c_row0 + r_sub
                                        pa = (
                                            own_bf16[sub : sub + r_inner].astype(
                                                jnp.float32
                                            )
                                            if own_bf16 is not None
                                            else pltpu.bitcast(
                                                own_half[
                                                    to,
                                                    pl.ds(
                                                        HEADER_ROWS + r_off,
                                                        r_inner,
                                                    ),
                                                    :,
                                                ],
                                                jnp.bfloat16,
                                            ).astype(jnp.float32)
                                        )
                                        pb = pltpu.bitcast(
                                            mate_recv[
                                                to,
                                                pl.ds(HEADER_ROWS + r_off, r_inner),
                                                :,
                                            ],
                                            jnp.bfloat16,
                                        ).astype(jnp.float32)
                                        wa_s = wa_c[r_sub : r_sub + r_inner]
                                        wb_s = wb_c[r_sub : r_sub + r_inner]
                                        o_f32 = jnp.where(
                                            wa_s > 0.0, pa * wa_s, 0.0
                                        ) + jnp.where(wb_s > 0.0, pb * wb_s, 0.0)
                                        chunk_f32[pl.ds(r_sub, r_inner), :] = o_f32
                                        m128_parts.append(
                                            _row_absmax_128(o_f32, vdim)
                                        )
                                m128_all = (
                                    jnp.concatenate(m128_parts, axis=0)
                                    if len(m128_parts) > 1
                                    else m128_parts[0]
                                )
                                amax = jnp.max(m128_all, axis=1, keepdims=True)
                                sc_chunk = jnp.where(
                                    amax > 0.0,
                                    amax * jnp.float32(1.0 / Q8_MAX),
                                    jnp.float32(1.0),
                                )
                                inv_chunk = jnp.float32(1.0) / sc_chunk
                                r_cur = 0
                                while r_cur < c_rows:
                                    r_step_q = min(32, c_rows - r_cur)
                                    o_tile = chunk_f32[pl.ds(r_cur, r_step_q), :]
                                    inv_s = inv_chunk[r_cur : r_cur + r_step_q]
                                    q_val = (
                                        jnp.clip(
                                            jnp.round(o_tile * inv_s),
                                            -Q8_MAX,
                                            Q8_MAX,
                                        )
                                        .astype(jnp.int32)
                                        .astype(jnp.int8)
                                    )
                                    q_send[
                                        q_slot,
                                        pl.ds(
                                            Q8_HEADER_ROWS + c_row0 + r_cur,
                                            r_step_q,
                                        ),
                                        :,
                                    ] = q_val
                                    r_cur += r_step_q
                                return sc_chunk

                            if n_chunks >= 2:
                                half_chunks = n_chunks // 2
                                half_rows = half_chunks * LANES
                                sc_by_chunk: list[Any] = [None] * n_chunks
                                for c_idx in range(half_chunks, n_chunks):
                                    sc_by_chunk[c_idx] = quant_chunk(c_idx)
                                if sizes is None:
                                    push_q_range(
                                        q_slot,
                                        to,
                                        Q8_HEADER_ROWS + half_rows,
                                        part_rows - half_rows,
                                    )
                                else:
                                    for part_sz, taken in sizes:
                                        if part_sz > half_rows:

                                            @pl.when(taken)
                                            def _(
                                                q_slot=q_slot,
                                                to=to,
                                                rem=part_sz - half_rows,
                                            ):
                                                push_q_range(
                                                    q_slot,
                                                    to,
                                                    Q8_HEADER_ROWS + half_rows,
                                                    rem,
                                                )
                                for c_idx in range(half_chunks):
                                    sc_by_chunk[c_idx] = quant_chunk(c_idx)
                                sc_col = jnp.concatenate(sc_by_chunk, axis=0)
                                sc_hdr = _pack_col_header_f32(
                                    sc_col, part_rows, used_blocks, pad=1.0
                                )
                                q_hdr = jnp.concatenate([l_out, sc_hdr], axis=1)
                                q_send[
                                    q_slot,
                                    pl.ds(0, Q8_HEADER_ROWS),
                                    pl.ds(0, 2 * hdr_cols),
                                ] = pltpu.bitcast(q_hdr, jnp.int8)
                                if sizes is None:
                                    push_q_range(
                                        q_slot, to, 0, Q8_HEADER_ROWS + half_rows
                                    )
                                else:
                                    for part_sz, taken in sizes:
                                        low_rows = Q8_HEADER_ROWS + min(
                                            part_sz, half_rows
                                        )

                                        @pl.when(taken)
                                        def _(
                                            q_slot=q_slot,
                                            to=to,
                                            low_rows=low_rows,
                                        ):
                                            push_q_range(q_slot, to, 0, low_rows)
                                continue
                            sc_col = quant_chunk(0)
                            sc_hdr = _pack_col_header_f32(
                                sc_col, part_rows, used_blocks, pad=1.0
                            )
                            q_hdr = jnp.concatenate([l_out, sc_hdr], axis=1)
                            q_send[
                                q_slot,
                                pl.ds(0, Q8_HEADER_ROWS),
                                pl.ds(0, 2 * hdr_cols),
                            ] = pltpu.bitcast(q_hdr, jnp.int8)
                        else:
                            scale_blocks = []
                            for b in range(used_blocks):
                                rem_c = min(8, max(0, n_chunks - b * 8))
                                blk_hdr = jnp.ones((8, LANES), jnp.float32)
                                for r_c in range(rem_c):
                                    c_idx = b * 8 + r_c
                                    wa_c = _chunk_weight_col(trs2, 0, c_idx)
                                    wb_c = _chunk_weight_col(trs2, 1, c_idx)
                                    c_row0 = c_idx * LANES
                                    c_rows = min(LANES, part_rows - c_row0)
                                    m128_parts = []
                                    for off_o, r_outer, r_inner in _tile_steps(
                                        c_rows, local, Q8_HEADER_ROWS
                                    ):
                                        own_bf16 = (
                                            pltpu.einshape(
                                                "tld->(tl)d",
                                                part_ref[
                                                    pl.ds(
                                                        (c_row0 + off_o) // local,
                                                        r_outer // local,
                                                    ),
                                                    pl.ds(h_own, local),
                                                    :,
                                                ],
                                            )
                                            if direct_head_slice
                                            else None
                                        )
                                        for sub in range(0, r_outer, r_inner):
                                            r_sub = off_o + sub
                                            r_off = c_row0 + r_sub
                                            pa = (
                                                own_bf16[sub : sub + r_inner].astype(
                                                    jnp.float32
                                                )
                                                if own_bf16 is not None
                                                else pltpu.bitcast(
                                                    own_half[
                                                        to,
                                                        pl.ds(
                                                            HEADER_ROWS + r_off,
                                                            r_inner,
                                                        ),
                                                        :,
                                                    ],
                                                    jnp.bfloat16,
                                                ).astype(jnp.float32)
                                            )
                                            pb = pltpu.bitcast(
                                                mate_recv[
                                                    to,
                                                    pl.ds(HEADER_ROWS + r_off, r_inner),
                                                    :,
                                                ],
                                                jnp.bfloat16,
                                            ).astype(jnp.float32)
                                            wa_s = wa_c[r_sub : r_sub + r_inner]
                                            wb_s = wb_c[r_sub : r_sub + r_inner]
                                            o_f32 = jnp.where(
                                                wa_s > 0.0, pa * wa_s, 0.0
                                            ) + jnp.where(wb_s > 0.0, pb * wb_s, 0.0)
                                            chunk_f32[pl.ds(r_sub, r_inner), :] = o_f32
                                            m128_parts.append(
                                                _row_absmax_128(o_f32, vdim)
                                            )
                                    m128_all = (
                                        jnp.concatenate(m128_parts, axis=0)
                                        if len(m128_parts) > 1
                                        else m128_parts[0]
                                    )
                                    amax = jnp.max(m128_all, axis=1, keepdims=True)
                                    sc_chunk = jnp.where(
                                        amax > 0.0,
                                        amax * jnp.float32(1.0 / Q8_MAX),
                                        jnp.float32(1.0),
                                    )
                                    inv_chunk = jnp.float32(1.0) / sc_chunk
                                    r_cur = 0
                                    while r_cur < c_rows:
                                        r_step_q = min(32, c_rows - r_cur)
                                        o_tile = chunk_f32[pl.ds(r_cur, r_step_q), :]
                                        inv_s = inv_chunk[r_cur : r_cur + r_step_q]
                                        q_val = (
                                            jnp.clip(
                                                jnp.round(o_tile * inv_s),
                                                -Q8_MAX,
                                                Q8_MAX,
                                            )
                                            .astype(jnp.int32)
                                            .astype(jnp.int8)
                                        )
                                        q_send[
                                            s,
                                            pl.ds(
                                                Q8_HEADER_ROWS + c_row0 + r_cur,
                                                r_step_q,
                                            ),
                                            :,
                                        ] = q_val
                                        r_cur += r_step_q
                                    if c_rows < LANES:
                                        sc_chunk = jnp.pad(
                                            sc_chunk,
                                            ((0, LANES - c_rows), (0, 0)),
                                            constant_values=1.0,
                                        )
                                    tr_sc = jnp.broadcast_to(
                                        sc_chunk, (LANES, LANES)
                                    ).T[:8, :]
                                    blk_hdr = jnp.where(sub_iota == r_c, tr_sc, blk_hdr)
                                scale_blocks.append(blk_hdr)
                            sc_hdr = (
                                jnp.concatenate(scale_blocks, axis=1)
                                if len(scale_blocks) > 1
                                else scale_blocks[0]
                            )
                            q_hdr = jnp.concatenate([l_out, sc_hdr], axis=1)
                            q_send[
                                s, pl.ds(0, Q8_HEADER_ROWS), pl.ds(0, 2 * hdr_cols)
                            ] = pltpu.bitcast(q_hdr, jnp.int8)
                        if sizes is None:
                            push_q_step(q_slot, to, part_rows)
                        else:
                            for part_sz, taken in sizes:

                                @pl.when(taken)
                                def _(q_slot=q_slot, to=to, part_sz=part_sz):
                                    push_q_step(q_slot, to, part_sz)
                        continue

                    if not q8 and use_fast_pairs and not is_remote:
                        own_dst_buf = chip_recv
                        own_dst_idx = chip
                    elif compact_own:
                        own_dst_buf = own_half
                        own_dst_idx = jnp.int32(0) if q8 else jnp.int32(s)
                    else:
                        own_dst_buf = own_half
                        own_dst_idx = to
                    own_dst_buf[own_dst_idx, pl.ds(0, HEADER_ROWS), pl.ds(0, hdr_cols)] = (
                        pltpu.bitcast(l_out, jnp.int16)
                    )
                    for c_idx in range(n_chunks):
                        wa_c = _chunk_weight_col(trs2, 0, c_idx)
                        wb_c = _chunk_weight_col(trs2, 1, c_idx)
                        c_row0 = c_idx * LANES
                        c_rows = min(LANES, part_rows - c_row0)
                        for off_o, r_outer, r_inner in _tile_steps(
                            c_rows, local, HEADER_ROWS
                        ):
                            own_bf16 = (
                                pltpu.einshape(
                                    "tld->(tl)d",
                                    head_block(
                                        h_own,
                                        pl.ds(
                                            (c_row0 + off_o) // local,
                                            r_outer // local,
                                        ),
                                    ),
                                )
                                if direct_head_slice
                                else None
                            )
                            for sub in range(0, r_outer, r_inner):
                                r_sub = off_o + sub
                                r_off = c_row0 + r_sub
                                pa = (
                                    own_bf16[sub : sub + r_inner].astype(jnp.float32)
                                    if own_bf16 is not None
                                    else pltpu.bitcast(
                                        own_half[
                                            to,
                                            pl.ds(HEADER_ROWS + r_off, r_inner),
                                            :,
                                        ],
                                        jnp.bfloat16,
                                    ).astype(jnp.float32)
                                )
                                pb = pltpu.bitcast(
                                    mate_recv[
                                        to, pl.ds(HEADER_ROWS + r_off, r_inner), :
                                    ],
                                    jnp.bfloat16,
                                ).astype(jnp.float32)
                                wa_s = wa_c[r_sub : r_sub + r_inner]
                                wb_s = wb_c[r_sub : r_sub + r_inner]
                                o_f32 = jnp.where(
                                    wa_s > 0.0, pa * wa_s, 0.0
                                ) + jnp.where(wb_s > 0.0, pb * wb_s, 0.0)
                                own_dst_buf[
                                    own_dst_idx, pl.ds(HEADER_ROWS + r_off, r_inner), :
                                ] = pltpu.bitcast(o_f32.astype(jnp.bfloat16), jnp.int16)
                    if q8 or (use_fast_pairs and not is_remote):
                        continue
                    if sizes is None:
                        push_chip_step(s, to, is_remote, part_rows)
                    else:
                        for part_sz, taken in sizes:

                            @pl.when(taken)
                            def _(s=s, to=to, is_remote=is_remote, part_sz=part_sz):
                                push_chip_step(s, to, is_remote, part_sz)
                    continue

                if direct_head_slice:
                    h_own = pl.multiple_of((2 * to + parity) * local, 8)
                    own_prt_bf16 = pltpu.einshape("tld->(tl)d", head_block(h_own))
                else:
                    own_prt_bf16 = pltpu.bitcast(
                        own_half[to, pl.ds(HEADER_ROWS, part_rows), :], jnp.bfloat16
                    )
                if q8 and is_remote:
                    l_f32, o_f32 = _merge_two_blocks(
                        read_own_hdr(to),
                        own_prt_bf16,
                        mate_recv[to, pl.ds(0, HEADER_ROWS), pl.ds(0, hdr_cols)],
                        mate_recv[to, pl.ds(HEADER_ROWS, part_rows), :],
                        part_rows=part_rows,
                        used_blocks=used_blocks,
                        live_hdr_mask=live_hdr_mask,
                        out_f32=True,
                    )
                    q_val, scale_col = _quantize_rows_int8(o_f32)
                    q_hdr = jnp.concatenate(
                        [
                            l_f32,
                            _pack_col_header_f32(
                                scale_col, part_rows, used_blocks, pad=1.0
                            ),
                        ],
                        axis=1,
                    )
                    q_send[
                        q_slot, pl.ds(0, Q8_HEADER_ROWS), pl.ds(0, 2 * hdr_cols)
                    ] = pltpu.bitcast(q_hdr, jnp.int8)
                    q_send[q_slot, pl.ds(Q8_HEADER_ROWS, part_rows), :] = q_val
                    if sizes is None:
                        push_q_step(q_slot, to, part_rows)
                    else:
                        for part_sz, taken in sizes:

                            @pl.when(taken)
                            def _(q_slot=q_slot, to=to, part_sz=part_sz):
                                push_q_step(q_slot, to, part_sz)
                    continue
                c_hdr, c_prt = _merge_two_blocks(
                    read_own_hdr(to),
                    own_prt_bf16,
                    mate_recv[to, pl.ds(0, HEADER_ROWS), pl.ds(0, hdr_cols)],
                    mate_recv[to, pl.ds(HEADER_ROWS, part_rows), :],
                    part_rows=part_rows,
                    used_blocks=used_blocks,
                    live_hdr_mask=live_hdr_mask,
                )
                if not q8 and use_fast_pairs and not is_remote:
                    own_dst_buf = chip_recv
                    own_dst_idx = chip
                elif compact_own:
                    own_dst_buf = own_half
                    own_dst_idx = jnp.int32(0) if q8 else jnp.int32(s)
                else:
                    own_dst_buf = own_half
                    own_dst_idx = to
                own_dst_buf[own_dst_idx, pl.ds(0, HEADER_ROWS), pl.ds(0, hdr_cols)] = (
                    c_hdr
                )
                own_dst_buf[own_dst_idx, pl.ds(HEADER_ROWS, part_rows), :] = c_prt
                if q8 or (use_fast_pairs and not is_remote):
                    # The own-chip block stays bf16 in own_half[own_dst_idx]
                    # (q8) or directly in chip_recv[chip] (bf16 fast_pairs).
                    continue
                if sizes is None:
                    push_chip_step(s, to, is_remote, part_rows)
                else:
                    for part_sz, taken in sizes:

                        @pl.when(taken)
                        def _(s=s, to=to, is_remote=is_remote, part_sz=part_sz):
                            push_chip_step(s, to, is_remote, part_sz)

            out_dst = out_ref if out_vmem else v_out
            if q8:
                wait_q(q_recv, r1, chips - 1)
                own_merge_idx = jnp.int32(0) if compact_own else chip
                if tiled_rows:
                    _merge_q8_slots_tiled_into(
                        q_recv,
                        own_half,
                        out_dst,
                        own_merge_idx,
                        chips - 1,
                        part_rows=part_rows,
                        local=local,
                        vdim=vdim,
                        used_blocks=used_blocks,
                        live_hdr_mask=live_hdr_mask,
                    )
                else:
                    merged = _merge_q8_slots(
                        q_recv,
                        own_half,
                        own_merge_idx,
                        chips - 1,
                        part_rows=part_rows,
                        vdim=vdim,
                        used_blocks=used_blocks,
                        live_hdr_mask=live_hdr_mask,
                    )
                    out_dst[...] = pltpu.einshape(
                        "(tl)d->tld", merged, t=tokens, l=local
                    )
            else:
                if sizes is None:
                    wait_bytes_of(span_blocks(chip_recv, chips - 1, part_rows), r1)
                    if loc_sem is not None:
                        wait_bytes_of(span_blocks(chip_recv, 1, part_rows), loc_sem)
                else:
                    for part_sz, taken in sizes:

                        @pl.when(taken)
                        def _(part_sz=part_sz):
                            wait_bytes_of(
                                span_blocks(chip_recv, chips - 1, part_sz), r1
                            )
                            if loc_sem is not None:
                                wait_bytes_of(
                                    span_blocks(chip_recv, 1, part_sz), loc_sem
                                )

                if tiled_rows:
                    _merge_n_slots_tiled_into(
                        chip_recv,
                        out_dst,
                        chips,
                        part_rows=part_rows,
                        local=local,
                        vdim=vdim,
                        used_blocks=used_blocks,
                        live_hdr_mask=live_hdr_mask,
                    )
                else:
                    merged = _merge_n_slots(
                        chip_recv,
                        chips,
                        part_rows=part_rows,
                        vdim=vdim,
                        used_blocks=used_blocks,
                        live_hdr_mask=live_hdr_mask,
                    )
                    out_dst[...] = pltpu.einshape(
                        "(tl)d->tld", merged, t=tokens, l=local
                    )

            assert uv_next[0] == len(uv_order), (uv_next[0], uv_order)

            def drain_stage1(part_sz: int):
                if q8:
                    wait_bytes_of(span_q(q_send, chips - 1, part_sz), s1)
                else:
                    wait_bytes_of(span_blocks(chip_recv, chips - 1, part_sz), s1)

            def drain_sends():
                if sizes is None:
                    wait_bytes_of(span_blocks(mate_recv, chips, part_rows), s0)
                    drain_stage1(part_rows)
                    return
                for part_sz, taken in sizes:

                    @pl.when(taken)
                    def _(part_sz=part_sz):
                        wait_bytes_of(span_blocks(mate_recv, chips, part_sz), s0)
                        drain_stage1(part_sz)

            if out_vmem:
                drain_sends()
            else:
                out_cp = pltpu.make_async_copy(v_out, out_ref, out_sem)
                out_cp.start()
                drain_sends()
                out_cp.wait()

        kernel_fn = pairs_kernel
        if q8 and use_fast_pairs:
            own_scratch = (
                [
                    pltpu.VMEM((chips, HEADER_ROWS, hdr_cols), jnp.int16),  # own_hdrs
                    pltpu.VMEM((1, block_rows, vdim), jnp.int16),  # own_block
                ]
                if compact_own
                else [pltpu.VMEM((chips, block_rows, vdim), jnp.int16)]  # own_half
            )
            scratch = [
                *own_scratch,
                pltpu.VMEM((chips, block_rows, vdim), jnp.int16),  # mate_send
                pltpu.VMEM((chips, block_rows, vdim), jnp.int16),  # mate_recv
                pltpu.VMEM((chips - 1, q_block_rows, vdim), jnp.int8),  # q_send
                pltpu.VMEM((chips - 1, q_block_rows, vdim), jnp.int8),  # q_recv
                pltpu.VMEM((LANES, vdim), jnp.float32),  # chunk_f32
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA((chips,)),
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA,
            ]
        elif q8:
            scratch = [
                pltpu.VMEM((chips, block_rows, vdim), jnp.int16),  # own_half
                pltpu.VMEM((chips, block_rows, vdim), jnp.int16),  # mate_send
                pltpu.VMEM((chips, block_rows, vdim), jnp.int16),  # mate_recv
                pltpu.VMEM((chips - 1, q_block_rows, vdim), jnp.int8),  # q_send
                pltpu.VMEM((chips - 1, q_block_rows, vdim), jnp.int8),  # q_recv
                pltpu.VMEM((LANES, vdim), jnp.float32),  # chunk_f32
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA((chips,)),
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA,
            ]
        elif use_fast_pairs:
            own_scratch = (
                [
                    pltpu.VMEM((chips, HEADER_ROWS, hdr_cols), jnp.int16),  # own_hdrs
                    pltpu.VMEM(
                        (chips - 1, block_rows, vdim), jnp.int16
                    ),  # remote send buffers
                ]
                if compact_own
                else [pltpu.VMEM((chips, block_rows, vdim), jnp.int16)]  # own_half
            )
            scratch = [
                *own_scratch,
                pltpu.VMEM((chips, block_rows, vdim), jnp.int16),  # mate_send
                pltpu.VMEM((chips, block_rows, vdim), jnp.int16),  # mate_recv
                pltpu.VMEM((chips, block_rows, vdim), jnp.int16),  # chip_recv
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA((chips,)),
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA,
            ]
        else:
            scratch = [
                pltpu.VMEM((chips, block_rows, vdim), jnp.int16),
                pltpu.VMEM((chips, block_rows, vdim), jnp.int16),
                pltpu.VMEM((chips, block_rows, vdim), jnp.int16),
                pltpu.VMEM((chips, block_rows, vdim), jnp.int16),
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA((chips,)),
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA,
            ]

    if not out_vmem:
        scratch = [
            *scratch,
            pltpu.VMEM((tokens, local, vdim), jnp.bfloat16),
            pltpu.SemaphoreType.DMA,
        ]
    if double_barrier:
        scratch = [*scratch, pltpu.SemaphoreType.REGULAR]
    if uv:
        scratch = [
            *scratch,
            pltpu.VMEM((num_cores, tokens, local, vdim), jnp.bfloat16),  # pv_ref
            pltpu.VMEM((uv_sched.uv_depth, local, latent_dim, vdim), w_uv.dtype),
            pltpu.SemaphoreType.DMA((uv_sched.uv_depth,)),
        ]
    if relay:
        scratch = [
            *scratch,
            pltpu.VMEM((2, block_rows, vdim), jnp.int16),  # relayed halves in
            pltpu.VMEM((2, block_rows, vdim), jnp.int16),  # relay merges out
            pltpu.VMEM((4, HEADER_ROWS, vdim), jnp.int16),  # final piece headers
            pltpu.SemaphoreType.DMA((6,)),
        ]

    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)

    scalars = []
    if data_rank:
        scalars.append(jnp.reshape(rank, (-1,))[:1].astype(jnp.int32))
    if data_lane:
        scalars.append(jnp.reshape(lane, (-1,))[:1].astype(jnp.int32))
    if sized:
        scalars.append(jnp.reshape(live_tokens, (-1,))[:1].astype(jnp.int32))

    if uv:
        # The kernel streams W_UV itself. The HBM in_spec alone does not stop XLA's
        # memory-space assignment staging the whole weight (16.8 MB at TP8) into VMEM
        # with a blocking copy before the call; a constraint on the operand aval does
        # (lowered to the custom call's input memory space).
        w_uv_hbm = pltpu.with_memory_space_constraint(w_uv, pltpu.HBM)

    name = (
        f"dcp_online_lse_combine_{mode}_n{num_cores}_t{tokens}_h{num_heads}_d{vdim}"
        + ("_q8" if q8 else "")
        + ("_fp" if use_fast_pairs else "")
        + ("_live" if sized else "")
        + ("_ov" if out_vmem else "")
        + ("_uv" if uv else "")
        + ("_rl" if relay else "")
        + name_suffix
    )
    return pl.pallas_call(
        kernel_fn,
        out_shape=jax.ShapeDtypeStruct((tokens, local, vdim), jnp.bfloat16),
        in_specs=[smem] * len(scalars)
        + [vmem, vmem]
        + ([hbm] if uv else []),
        out_specs=vmem if out_vmem else hbm,
        scratch_shapes=scratch,
        compiler_params=pltpu.CompilerParams(
            collective_id=collective_id,
            vmem_limit_bytes=vmem_limit_bytes,
        ),
        interpret=interpret,
        name=name,
    )(*scalars, partial, lse, *([w_uv_hbm] if uv else []))


def dcp_online_lse_combine(
    partial: jax.Array,
    lse: jax.Array,
    *,
    num_cores: int,
    axis: str,
    rank: jax.Array | None = None,
    lane_axis: str | None = None,
    lane: jax.Array | None = None,
    live_tokens: jax.Array | None = None,
    mode: str = "pairs",
    out_vmem: bool = True,
    vmem_limit_bytes: int = DEFAULT_VMEM_LIMIT_BYTES,
    max_single_pass_tokens: int = MAX_SINGLE_PASS_TOKENS,
    collective_id: int = COLLECTIVE_ID,
    interpret: bool | pltpu.InterpretParams = False,
    wire: str = "bf16",
    fast_pairs: bool = False,
    w_uv: jax.Array | None = None,
    uv_schedule: UvSchedule | None = None,
) -> jax.Array:
    """Combine ``partial`` ``bf16[T, H, D]`` and ``lse`` ``f32[T, H]`` across
    ``num_cores`` ranks of ``axis`` into ``bf16[T, H // num_cores, D]`` inside a
    ``shard_map``.

    Args:
      partial: ``bf16[T, H, D]``, ``T`` a multiple of 16 up to ``256``, ``D`` a
        multiple of 128.
      lse: ``f32[T, H]``, per-token per-head log-sum-exp (``-inf`` when empty).
      num_cores: size of mesh axis ``axis``.
      axis: DCP mesh axis name.
      rank: optional ``int32[1]`` core index on ``axis`` (avoids ``partition-id``
        under SPMD export); ``None`` uses ``lax.axis_index(axis)``.
      lane_axis: optional second mesh axis name (e.g. ``'dcp_lane'``).
      lane: optional ``int32[1]`` index on ``lane_axis`` (when ``lane_axis`` has
        size 1, ``lane`` may be ``None`` and constant ``0`` is used when
        ``rank`` is provided).
      live_tokens: optional ``int32[1]`` valid token count (same across ranks).
      mode: ``'pairs'`` (chip-pair-first 2-stage) or ``'flat'`` (1-stage).
      out_vmem: when ``True`` and ``T`` fits in one single-pass VMEM call, keep
        the ``[T, local, D]`` output in VMEM so a downstream VMEM consumer
        (e.g. ``fp8_uv_oproj_all_reduce`` / ``fp8_oproj_all_reduce``) avoids an
        HBM round-trip. Multi-chunk steps write ``bf16[T, local, D]`` to HBM.
      vmem_limit_bytes: scoped VMEM limit for Mosaic compilation.
      max_single_pass_tokens: largest ``T`` allowed in a single unchunked call.
      collective_id: base barrier semaphore ID (default ``21``).
      interpret: Pallas CPU interpret mode for unit testing.
      wire: Stage 1 (inter-chip) payload format of the pairs mode: ``'bf16'``
        (default, exact as before) or ``'int8'`` (per-row scaled, half the
        inter-chip bytes; see the module docstring).
      fast_pairs: when ``True`` in pairs mode, overlap the entry barrier with
        LSE header and initial mate packing, stagger mate DMAs against Stage-1
        merge/pushes, quantize int8 wire tiles directly in VREGs (dropping
        ``chunk_f32``), batch scale-header transposes, and compact own-chip
        VMEM scratch when ``local % 8 == 0``.
      w_uv: optional ``[H, D, V]`` per-head value up-projection (in HBM). The
        partial is then the latent ``bf16[T, H, D]``: each head block is
        projected to ``V`` inside the kernel, rounded to ``bf16``, and the
        combine runs in ``V``, returning ``bf16[T, H // num_cores, V]``. Only
        where ``online_lse_combine_uv_supported`` holds (one kernel call).
    """
    if partial.ndim != 3 or lse.ndim != 2:
        raise ValueError(
            f"dcp_online_lse_combine expects partial [T, H, D] and lse [T, H], "
            f"got {partial.shape} and {lse.shape}"
        )
    if partial.dtype != jnp.bfloat16 or lse.dtype != jnp.float32:
        raise ValueError(
            f"dcp_online_lse_combine expects bf16 partial and f32 lse, "
            f"got {partial.dtype} and {lse.dtype}"
        )
    tokens, num_heads, vdim = partial.shape
    if lse.shape != (tokens, num_heads):
        raise ValueError(
            f"lse shape {lse.shape} does not match partial {partial.shape[:2]}"
        )
    if w_uv is not None:
        if w_uv.shape[:2] != (num_heads, vdim) or not online_lse_combine_uv_supported(
            tokens,
            num_heads,
            num_cores,
            vdim,
            w_uv.shape[2],
            mode=mode,
            vmem_limit_bytes=vmem_limit_bytes,
            max_single_pass_tokens=max_single_pass_tokens,
            wire=wire,
            fast_pairs=fast_pairs,
            w_itemsize=w_uv.dtype.itemsize,
            uv_schedule=uv_schedule,
        ):
            raise ValueError(
                f"Unsupported dcp_online_lse_combine w_uv geometry: "
                f"partial={partial.shape}, w_uv={w_uv.shape}, cores={num_cores}, "
                f"mode={mode!r}, wire={wire!r}, fast_pairs={fast_pairs}"
            )
        return _dcp_online_lse_combine_single(
            partial,
            lse,
            num_cores=num_cores,
            axis=axis,
            rank=rank,
            lane_axis=lane_axis,
            lane=lane,
            live_tokens=live_tokens,
            mode=mode,
            out_vmem=out_vmem,
            vmem_limit_bytes=vmem_limit_bytes,
            collective_id=collective_id,
            double_barrier=False,
            interpret=interpret,
            wire=wire,
            fast_pairs=fast_pairs,
            w_uv=w_uv,
            uv_schedule=uv_schedule,
        )
    chunks = combine_token_chunks(
        tokens,
        num_heads,
        num_cores,
        vdim,
        mode=mode,
        vmem_limit_bytes=vmem_limit_bytes,
        max_single_pass_tokens=max_single_pass_tokens,
        wire=wire,
        fast_pairs=fast_pairs,
    )
    if not chunks:
        raise ValueError(
            f"Unsupported dcp_online_lse_combine geometry: tokens={tokens}, "
            f"heads={num_heads}, cores={num_cores}, vdim={vdim}, mode={mode!r}, "
            f"wire={wire!r}"
        )

    if len(chunks) == 1:
        return _dcp_online_lse_combine_single(
            partial,
            lse,
            num_cores=num_cores,
            axis=axis,
            rank=rank,
            lane_axis=lane_axis,
            lane=lane,
            live_tokens=live_tokens,
            mode=mode,
            out_vmem=out_vmem,
            vmem_limit_bytes=vmem_limit_bytes,
            collective_id=collective_id,
            double_barrier=False,
            interpret=interpret,
            wire=wire,
            fast_pairs=fast_pairs,
        )

    live_vec = (
        None
        if live_tokens is None
        else jnp.reshape(live_tokens, (-1,))[:1].astype(jnp.int32)
    )
    chunk_outs: list[jax.Array] = []
    offset = 0
    for idx, chunk_tokens in enumerate(chunks):
        chunk_live = (
            None if live_vec is None else jnp.clip(live_vec - offset, 0, chunk_tokens)
        )
        cid_offset = CHUNK_COLLECTIVE_OFFSETS[idx % len(CHUNK_COLLECTIVE_OFFSETS)]
        chunk_cid = (
            collective_id + cid_offset
            if collective_id == COLLECTIVE_ID
            else collective_id
        )
        chunk_outs.append(
            _dcp_online_lse_combine_single(
                partial[offset : offset + chunk_tokens],
                lse[offset : offset + chunk_tokens],
                num_cores=num_cores,
                axis=axis,
                rank=rank,
                lane_axis=lane_axis,
                lane=lane,
                live_tokens=chunk_live,
                mode=mode,
                out_vmem=False,
                vmem_limit_bytes=vmem_limit_bytes,
                collective_id=chunk_cid,
                double_barrier=True,
                name_suffix=f"_c{idx}of{len(chunks)}",
                interpret=interpret,
                wire=wire,
                fast_pairs=fast_pairs,
            )
        )
        offset += chunk_tokens
    return jnp.concatenate(chunk_outs, axis=0)
