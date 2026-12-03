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

For larger decode buckets (``96 < T <= 256``, or high-head geometries whose
single-pass VMEM footprint would exceed budget), ``dcp_online_lse_combine``
splits ``T`` into balanced ``16``-token-aligned chunks that each fit within
scoped VMEM and concatenates the combined ``bf16[tc, local, D]`` slices in HBM.
Prefill buckets ``T > 256`` return ``False`` from ``online_lse_combine_supported``
so bandwidth-bound prefill merges keep the chunked reduce-scatter path.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.experimental.moe_tp_decode.all_reduce import (
    check_chip_pairs,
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
TILED_VMEM_BUFFER_FRACTION = 0.955


def _tiled_vmem_bytes(
    tokens: int,
    max_chunk_tokens: int,
    num_heads: int,
    num_cores: int,
    vdim: int,
    mode: str,
) -> int:
    """Static VMEM buffer bytes required by an in-kernel multi-tile combine."""
    local = num_heads // num_cores
    max_block_rows = HEADER_ROWS + max_chunk_tokens * local
    part_bytes = tokens * num_heads * vdim * 2
    lse_cols = ((num_heads + LANES - 1) // LANES) * LANES
    lse_bytes = tokens * lse_cols * 4
    scratch_slots = 2 * num_cores if mode == "flat" else 4 * (num_cores // 2)
    scratch_bytes = scratch_slots * max_block_rows * vdim * 2
    local_padded = ((local + 7) // 8) * 8
    out_bytes = tokens * local_padded * vdim * 2
    return part_bytes + lse_bytes + scratch_bytes + out_bytes


def _single_pass_vmem_bytes(
    tokens: int,
    num_heads: int,
    num_cores: int,
    vdim: int,
    mode: str,
) -> int:
    """Static VMEM buffer bytes required by one unchunked kernel invocation."""
    local = num_heads // num_cores
    block_rows = HEADER_ROWS + tokens * local
    part_bytes = tokens * num_heads * vdim * 2
    lse_cols = ((num_heads + LANES - 1) // LANES) * LANES
    lse_bytes = tokens * lse_cols * 4
    scratch_slots = 2 * num_cores if mode == "flat" else 4 * (num_cores // 2)
    scratch_bytes = scratch_slots * block_rows * vdim * 2
    local_padded = ((local + 7) // 8) * 8
    out_bytes = tokens * local_padded * vdim * 2
    return part_bytes + lse_bytes + scratch_bytes + out_bytes


def _single_pass_supported(
    tokens: int,
    num_heads: int,
    num_cores: int,
    vdim: int,
    mode: str,
    vmem_limit_bytes: int = DEFAULT_VMEM_LIMIT_BYTES,
    max_single_pass_tokens: int = MAX_SINGLE_PASS_TOKENS,
) -> bool:
    if tokens < TILE_ROWS or tokens > max_single_pass_tokens or tokens % TILE_ROWS != 0:
        return False
    local = num_heads // num_cores
    if tokens * local > 8 * vdim:
        return False
    budget = int(vmem_limit_bytes * VMEM_BUFFER_FRACTION)
    return _single_pass_vmem_bytes(tokens, num_heads, num_cores, vdim, mode) <= budget


def combine_token_chunks(
    tokens: int,
    num_heads: int,
    num_cores: int,
    vdim: int,
    mode: str = "pairs",
    vmem_limit_bytes: int = DEFAULT_VMEM_LIMIT_BYTES,
    max_single_pass_tokens: int = MAX_SINGLE_PASS_TOKENS,
) -> tuple[int, ...]:
    """Balanced ``16``-token chunk sizes for ``dcp_online_lse_combine``, or
    ``()`` when the geometry is unsupported or exceeds ``MAX_COMBINE_TOKENS``."""
    if mode not in ("pairs", "flat"):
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
        if _single_pass_supported(
            max_chunk_tokens,
            num_heads,
            num_cores,
            vdim,
            mode,
            vmem_limit_bytes=vmem_limit_bytes,
            max_single_pass_tokens=max_single_pass_tokens,
        ):
            q, r = divmod(tiles, num_chunks)
            return tuple(
                ((q + 1) if idx < r else q) * TILE_ROWS for idx in range(num_chunks)
            )
    return ()


_vmem_buffer_bytes = _single_pass_vmem_bytes


def online_lse_combine_geometry_supported(
    num_heads: int,
    num_cores: int,
    vdim: int,
    mode: str = "pairs",
    vmem_limit_bytes: int = DEFAULT_VMEM_LIMIT_BYTES,
) -> bool:
    """Whether every 16-row bucket up to ``MAX_COMBINE_TOKENS`` fits the kernel
    (single-pass up to ``MAX_SINGLE_PASS_TOKENS`` or chunked up to
    ``MAX_COMBINE_TOKENS``) for ``num_heads`` x ``vdim`` over ``num_cores``
    ranks in ``mode``.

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
) -> bool:
    """Whether ``[tokens, num_heads, vdim]`` over ``num_cores`` ranks is valid
    for ``dcp_online_lse_combine`` in ``mode`` (``'pairs'`` or ``'flat'``)."""
    return bool(
        combine_token_chunks(
            tokens,
            num_heads,
            num_cores,
            vdim,
            mode=mode,
            vmem_limit_bytes=vmem_limit_bytes,
            max_single_pass_tokens=max_single_pass_tokens,
        )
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
    headers: list[jax.Array] = []
    for d in range(num_cores):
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


def _unpack_weight_headers(
    w_hdrs: list[jax.Array], part_rows: int, used_blocks: int
) -> list[jax.Array]:
    """Unpack ``K`` ``f32[8, used_blocks * LANES]`` weight headers into ``K``
    ``f32[part_rows, 1]`` columns using one ``(128, 128)`` transpose per 16
    headers (instead of ``n_chunks`` transposes per header)."""
    n_chunks = -(-part_rows // LANES)
    max_batch = LANES // 8  # 16 headers of 8 rows fit in one (128, 128) transpose
    out: list[jax.Array] = []
    for start in range(0, len(w_hdrs), max_batch):
        batch = w_hdrs[start : start + max_batch]
        bk = len(batch)
        per_sender_cols: list[list[jax.Array]] = [[] for _ in range(bk)]
        for b in range(used_blocks):
            stacked = jnp.concatenate(
                [w[:, b * LANES : (b + 1) * LANES] for w in batch], axis=0
            )
            if 8 * bk < LANES:
                stacked = jnp.pad(stacked, ((0, LANES - 8 * bk), (0, 0)))
            tr_b = stacked.T  # [128, 128]
            rem = min(8, max(0, n_chunks - b * 8))
            for i in range(bk):
                for r in range(rem):
                    col_idx = 8 * i + r
                    per_sender_cols[i].append(tr_b[:, col_idx : col_idx + 1])
        for cols in per_sender_cols:
            full_col = jnp.concatenate(cols, axis=0) if len(cols) > 1 else cols[0]
            out.append(full_col[:part_rows, :])
    return out


def _clean_part(part_i16: jax.Array, live_mask_col: jax.Array | None) -> jax.Array:
    """Bitcast ``int16[rows, vdim]`` to ``bf16``, widen to ``float32``, and zero
    non-finite values (and dead rows when ``live_mask_col`` is given)."""
    part = pltpu.bitcast(part_i16, jnp.bfloat16).astype(jnp.float32)
    valid = jnp.isfinite(part)
    if live_mask_col is not None:
        valid = valid & live_mask_col
    return jnp.where(valid, part, 0.0)


def _merge_two_blocks(
    own_hdr: jax.Array,
    own_prt_bf16: jax.Array,
    mate_hdr: jax.Array,
    mate_prt_i16: jax.Array,
    *,
    part_rows: int,
    used_blocks: int,
    live_hdr_mask: jax.Array | None,
) -> tuple[jax.Array, jax.Array]:
    """2-way float32 online-LSE combine of two ``(hdr, part)`` peer blocks,
    running LSE arithmetic directly in ``[8, hdr_cols]`` header space."""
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
    wa_col, wb_col = _unpack_weight_headers(
        [ea * inv_d, eb * inv_d], part_rows, used_blocks
    )
    pa = own_prt_bf16.astype(jnp.float32)
    pb = pltpu.bitcast(mate_prt_i16, jnp.bfloat16).astype(jnp.float32)
    o_out = (
        jnp.where(wa_col > 0.0, pa * wa_col, 0.0)
        + jnp.where(wb_col > 0.0, pb * wb_col, 0.0)
    ).astype(jnp.bfloat16)
    return pltpu.bitcast(l_out, jnp.int16), pltpu.bitcast(o_out, jnp.int16)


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

    finites = [jnp.isfinite(lk) for lk in lses]
    l_max = jnp.where(finites[0], lses[0], -jnp.inf)
    for k in range(1, num_senders):
        l_max = jnp.maximum(l_max, jnp.where(finites[k], lses[k], -jnp.inf))
    m_safe = jnp.where(jnp.isfinite(l_max), l_max, 0.0)

    exps = [
        jnp.where(finites[k], jnp.exp(lses[k] - m_safe), 0.0)
        for k in range(num_senders)
    ]
    denom = exps[0]
    for k in range(1, num_senders):
        denom = denom + exps[k]
    inv_d = jnp.where(denom > 0.0, 1.0 / jnp.where(denom > 0.0, denom, 1.0), 0.0)
    w_cols = _unpack_weight_headers(
        [exps[k] * inv_d for k in range(num_senders)], part_rows, used_blocks
    )

    acc = jnp.zeros((part_rows, vdim), jnp.float32)
    for k in range(num_senders):
        pk = pltpu.bitcast(
            recv_ref[k, pl.ds(HEADER_ROWS, part_rows), :], jnp.bfloat16
        ).astype(jnp.float32)
        acc = acc + jnp.where(w_cols[k] > 0.0, pk * w_cols[k], 0.0)
    return acc.astype(jnp.bfloat16)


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
) -> jax.Array:
    tokens, num_heads, vdim = partial.shape
    local = num_heads // num_cores
    part_rows = tokens * local
    n_chunks = -(-part_rows // LANES)
    used_blocks = -(-n_chunks // 8)
    hdr_cols = used_blocks * LANES
    block_rows = HEADER_ROWS + part_rows
    data_rank = rank is not None
    data_lane = lane_axis is not None and lane is not None
    sized = live_tokens is not None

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
            step_tokens = (
                max(1, -(-(tokens // TILE_ROWS) // MAX_LIVE_STEPS)) * TILE_ROWS
            )
            step_rows = step_tokens * local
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

    def run_barrier(peer_id, barrier2_sem: Any = None):
        sem = pltpu.get_barrier_semaphore()
        for j in range(num_cores):
            pl.semaphore_signal(sem, 1, device_id=peer_id(j), device_id_type=MESH)
        pl.semaphore_wait(sem, num_cores)
        if barrier2_sem is not None:
            for j in range(num_cores):
                pl.semaphore_signal(
                    barrier2_sem, 1, device_id=peer_id(j), device_id_type=MESH
                )
            pl.semaphore_wait(barrier2_sem, num_cores)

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

            merged = _merge_n_slots(
                recv_buf,
                num_cores,
                part_rows=part_rows,
                vdim=vdim,
                used_blocks=used_blocks,
                live_hdr_mask=live_hdr_mask,
            )
            relayout = pltpu.einshape("(tl)d->tld", merged, t=tokens, l=local)
            if out_vmem:
                out_ref[...] = relayout
                wait_flat(send_sem, num_cores - 1)
            else:
                v_out[...] = relayout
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

        def pairs_kernel(*refs):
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
            run_barrier(peer_id, barrier2_sem)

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

            def push_chip_step(to: jax.Array, is_remote: bool, part_sz: int):
                src = slice_block(own_half, to, part_sz)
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

            packed_hdrs = _pack_all_lse_headers(
                lse_ref[...], tokens, num_cores, local, used_blocks
            )
            for i in range(chips):
                h_even = packed_hdrs[2 * i]
                h_odd = packed_hdrs[2 * i + 1]
                own_half[i, pl.ds(0, HEADER_ROWS), pl.ds(0, hdr_cols)] = jnp.where(
                    parity == 0, h_even, h_odd
                )
                mate_send[i, pl.ds(0, HEADER_ROWS), pl.ds(0, hdr_cols)] = jnp.where(
                    parity == 0, h_odd, h_even
                )

            if direct_head_slice:
                # Stage 0 (pipelined): slice only mate's 8-sublane-aligned heads
                # directly from VMEM `part_ref` in rotated chip order and launch
                # each intra-chip DMA immediately (skipping `own_half` partial
                # staging and all full-block `jnp.where` selects).
                for s in range(chips):
                    to = lax.rem(chip + 1 + s, chips)
                    h_mate = pl.multiple_of((2 * to + mate_p) * local, 8)
                    mate_prt = pltpu.einshape(
                        "tld->(tl)d", part_ref[:, pl.ds(h_mate, local), :]
                    )
                    mate_send[to, pl.ds(HEADER_ROWS, part_rows), :] = pltpu.bitcast(
                        mate_prt, jnp.int16
                    )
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

            # Stage 1 (pipelined): as each mate block lands, combine in f32
            # into `own_half[to]` and immediately push over ICI to `2*to+parity`.
            for s in range(chips):
                to = lax.rem(chip + 1 + s, chips)
                wait_blocks(mate_recv, r0.at[s], 1)
                if direct_head_slice:
                    h_own = pl.multiple_of((2 * to + parity) * local, 8)
                    own_prt_bf16 = pltpu.einshape(
                        "tld->(tl)d", part_ref[:, pl.ds(h_own, local), :]
                    )
                else:
                    own_prt_bf16 = pltpu.bitcast(
                        own_half[to, pl.ds(HEADER_ROWS, part_rows), :], jnp.bfloat16
                    )
                c_hdr, c_prt = _merge_two_blocks(
                    own_half[to, pl.ds(0, HEADER_ROWS), pl.ds(0, hdr_cols)],
                    own_prt_bf16,
                    mate_recv[to, pl.ds(0, HEADER_ROWS), pl.ds(0, hdr_cols)],
                    mate_recv[to, pl.ds(HEADER_ROWS, part_rows), :],
                    part_rows=part_rows,
                    used_blocks=used_blocks,
                    live_hdr_mask=live_hdr_mask,
                )
                own_half[to, pl.ds(0, HEADER_ROWS), pl.ds(0, hdr_cols)] = c_hdr
                own_half[to, pl.ds(HEADER_ROWS, part_rows), :] = c_prt
                is_remote = s < chips - 1
                if sizes is None:
                    push_chip_step(to, is_remote, part_rows)
                else:
                    for part_sz, taken in sizes:

                        @pl.when(taken)
                        def _(to=to, is_remote=is_remote, part_sz=part_sz):
                            push_chip_step(to, is_remote, part_sz)

            if sizes is None:
                wait_bytes_of(span_blocks(chip_recv, chips - 1, part_rows), r1)
                wait_bytes_of(span_blocks(chip_recv, 1, part_rows), loc_sem)
            else:
                for part_sz, taken in sizes:

                    @pl.when(taken)
                    def _(part_sz=part_sz):
                        wait_bytes_of(span_blocks(chip_recv, chips - 1, part_sz), r1)
                        wait_bytes_of(span_blocks(chip_recv, 1, part_sz), loc_sem)

            merged = _merge_n_slots(
                chip_recv,
                chips,
                part_rows=part_rows,
                vdim=vdim,
                used_blocks=used_blocks,
                live_hdr_mask=live_hdr_mask,
            )
            relayout = pltpu.einshape("(tl)d->tld", merged, t=tokens, l=local)

            def drain_sends():
                if sizes is None:
                    wait_bytes_of(span_blocks(mate_recv, chips, part_rows), s0)
                    wait_bytes_of(span_blocks(chip_recv, chips - 1, part_rows), s1)
                    return
                for part_sz, taken in sizes:

                    @pl.when(taken)
                    def _(part_sz=part_sz):
                        wait_bytes_of(span_blocks(mate_recv, chips, part_sz), s0)
                        wait_bytes_of(span_blocks(chip_recv, chips - 1, part_sz), s1)

            if out_vmem:
                out_ref[...] = relayout
                drain_sends()
            else:
                v_out[...] = relayout
                out_cp = pltpu.make_async_copy(v_out, out_ref, out_sem)
                out_cp.start()
                drain_sends()
                out_cp.wait()

        kernel_fn = pairs_kernel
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

    name = (
        f"dcp_online_lse_combine_{mode}_n{num_cores}_t{tokens}_h{num_heads}_d{vdim}"
        + ("_live" if sized else "")
        + ("_ov" if out_vmem else "")
        + name_suffix
    )
    return pl.pallas_call(
        kernel_fn,
        out_shape=jax.ShapeDtypeStruct((tokens, local, vdim), jnp.bfloat16),
        in_specs=[smem] * len(scalars) + [vmem, vmem],
        out_specs=vmem if out_vmem else hbm,
        scratch_shapes=scratch,
        compiler_params=pltpu.CompilerParams(
            collective_id=collective_id,
            vmem_limit_bytes=vmem_limit_bytes,
        ),
        interpret=interpret,
        name=name,
    )(*scalars, partial, lse)


def _dcp_online_lse_combine_tiled(
    partial: jax.Array,
    lse: jax.Array,
    *,
    chunks: tuple[int, ...],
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
    interpret: bool | pltpu.InterpretParams = False,
) -> jax.Array:
    """Single-kernel multi-tile loop over ``chunks`` inside VMEM.

    Eliminates the multi-kernel launch, per-chunk double barrier, HBM chunk
    outputs, and ``jnp.concatenate`` while sizing communication scratch for
    ``max(chunks)`` instead of ``sum(chunks)``.
    """
    tokens, num_heads, vdim = partial.shape
    local = num_heads // num_cores
    max_ct = max(chunks)
    max_part_rows = max_ct * local
    max_block_rows = HEADER_ROWS + max_part_rows
    data_rank = rank is not None
    data_lane = lane_axis is not None and lane is not None
    sized = live_tokens is not None
    num_tiles = len(chunks)

    tile_offsets: list[int] = []
    acc_off = 0
    for ct in chunks:
        tile_offsets.append(acc_off)
        acc_off += ct

    def pop_headers_base(refs_list):
        me = refs_list.pop(0)[0] if data_rank else lax.axis_index(axis)
        if lane_axis is None:
            my_lane = None
        elif data_lane:
            my_lane = refs_list.pop(0)[0]
        elif data_rank:
            my_lane = jnp.int32(0)
        else:
            my_lane = lax.axis_index(lane_axis)
        total_live = jnp.clip(refs_list.pop(0)[0], 0, tokens) if sized else None
        return me, my_lane, total_live

    def tile_live_info(total_live, offset: int, ct: int):
        part_rows = ct * local
        n_chunks = -(-part_rows // LANES)
        used_blocks = -(-n_chunks // 8)
        hdr_cols = used_blocks * LANES
        if not sized:
            return None, None, part_rows, used_blocks, hdr_cols, jnp.bool_(True)
        tlive = jnp.clip(total_live - offset, 0, ct)
        live_elems = tlive * local
        step_tokens = (
            max(1, -(-(ct // TILE_ROWS) // MAX_LIVE_STEPS)) * TILE_ROWS
        )
        step_rows = step_tokens * local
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
        return (
            sizes,
            live_hdr_mask,
            part_rows,
            used_blocks,
            hdr_cols,
            tlive > 0,
        )

    def make_peer_fn(my_lane):
        def peer_id(j):
            if not data_rank and lane_axis is None:
                return (jnp.int32(j),)
            ids = {axis: jnp.int32(j)}
            if lane_axis is not None:
                ids[lane_axis] = my_lane
            return ids

        return peer_id

    def entry_barrier(peer_id):
        sem = pltpu.get_barrier_semaphore()
        for j in range(num_cores):
            pl.semaphore_signal(sem, 1, device_id=peer_id(j), device_id_type=MESH)
        pl.semaphore_wait(sem, num_cores)

    def inter_tile_barrier(peer_id, t_sem):
        for j in range(num_cores):
            pl.semaphore_signal(t_sem, 1, device_id=peer_id(j), device_id_type=MESH)
        pl.semaphore_wait(t_sem, num_cores)

    def slice_block(buf_ref, idx, part_sz):
        total_sz = HEADER_ROWS + part_sz
        if total_sz == max_block_rows:
            return buf_ref.at[idx]
        return buf_ref.at[idx, pl.ds(0, total_sz)]

    def span_blocks(buf_ref, copies: int, part_sz: int):
        total_sz = HEADER_ROWS + part_sz
        if total_sz == max_block_rows:
            return buf_ref.at[pl.ds(0, copies)]
        return buf_ref.at[pl.ds(0, copies), pl.ds(0, total_sz)]

    if mode == "flat":

        def flat_tiled_kernel(*refs):
            refs_list = list(refs)
            me, my_lane, total_live = pop_headers_base(refs_list)
            inter_sem = refs_list.pop()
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
            dst_out = out_ref if out_vmem else v_out
            peer_id = make_peer_fn(my_lane)
            entry_barrier(peer_id)

            for tidx, (offset, ct) in enumerate(zip(tile_offsets, chunks)):
                sizes, live_hdr_mask, part_rows, used_blocks, hdr_cols, active = (
                    tile_live_info(total_live, offset, ct)
                )

                def run_active_flat(
                    tidx=tidx,
                    offset=offset,
                    ct=ct,
                    sizes=sizes,
                    live_hdr_mask=live_hdr_mask,
                    part_rows=part_rows,
                    used_blocks=used_blocks,
                    hdr_cols=hdr_cols,
                ):
                    if tidx > 0:
                        inter_tile_barrier(peer_id, inter_sem.at[tidx - 1])
                    p_tile = part_ref[pl.ds(offset, ct), :, :]
                    p_wtld = pltpu.einshape(
                        "t(wl)d->w(tl)d", p_tile, w=num_cores, l=local
                    )
                    packed_hdrs = _pack_all_lse_headers(
                        lse_ref[pl.ds(offset, ct), :],
                        ct,
                        num_cores,
                        local,
                        used_blocks,
                    )
                    for d in range(num_cores):
                        send_buf[d, pl.ds(0, HEADER_ROWS), pl.ds(0, hdr_cols)] = (
                            packed_hdrs[d]
                        )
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
                            wait_bytes_of(
                                span_blocks(recv_buf, copies, part_rows), sem
                            )
                            return
                        for part_sz, taken in sizes:

                            @pl.when(taken)
                            def _(part_sz=part_sz):
                                wait_bytes_of(
                                    span_blocks(recv_buf, copies, part_sz), sem
                                )

                    if sizes is None:
                        launch_flat(part_rows)
                        wait_bytes_of(
                            span_blocks(recv_buf, num_cores - 1, part_rows), recv_sem
                        )
                        wait_bytes_of(span_blocks(recv_buf, 1, part_rows), loc_sem)
                    else:
                        for part_sz, taken in sizes:

                            @pl.when(taken)
                            def _(part_sz=part_sz):
                                launch_flat(part_sz)
                                wait_bytes_of(
                                    span_blocks(recv_buf, num_cores - 1, part_sz),
                                    recv_sem,
                                )
                                wait_bytes_of(
                                    span_blocks(recv_buf, 1, part_sz), loc_sem
                                )

                    merged = _merge_n_slots(
                        recv_buf,
                        num_cores,
                        part_rows=part_rows,
                        vdim=vdim,
                        used_blocks=used_blocks,
                        live_hdr_mask=live_hdr_mask,
                    )
                    relayout = pltpu.einshape("(tl)d->tld", merged, t=ct, l=local)
                    dst_out[pl.ds(offset, ct), :, :] = relayout
                    wait_flat(send_sem, num_cores - 1)

                if sized and tidx > 0:

                    @pl.when(active)
                    def _():
                        run_active_flat()

                    @pl.when(~active)
                    def _(offset=offset, ct=ct):
                        dst_out[pl.ds(offset, ct), :, :] = jnp.zeros(
                            (ct, local, vdim), jnp.bfloat16
                        )

                else:
                    run_active_flat()

            if not out_vmem:
                out_cp = pltpu.make_async_copy(v_out, out_ref, out_sem)
                out_cp.start()
                out_cp.wait()

        kernel_fn = flat_tiled_kernel
        scratch: list[Any] = [
            pltpu.VMEM((num_cores, max_block_rows, vdim), jnp.int16),
            pltpu.VMEM((num_cores, max_block_rows, vdim), jnp.int16),
            pltpu.SemaphoreType.DMA,
            pltpu.SemaphoreType.DMA,
            pltpu.SemaphoreType.DMA,
        ]
    else:
        chips = num_cores // 2
        direct_head_slice = local % 8 == 0
        chip_head_slice = not direct_head_slice and (2 * local) % 8 == 0

        def pairs_tiled_kernel(*refs):
            refs_list = list(refs)
            me, my_lane, total_live = pop_headers_base(refs_list)
            inter_sem = refs_list.pop()
            out_sem: Any = None
            v_out: Any = None
            if not out_vmem:
                out_sem = refs_list.pop()
                v_out = refs_list.pop()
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
            dst_out = out_ref if out_vmem else v_out
            parity = lax.rem(me, 2)
            mate_p = 1 - parity
            chip = lax.div(me, 2)
            mate = lax.bitwise_xor(me, 1)
            peer_id = make_peer_fn(my_lane)
            entry_barrier(peer_id)

            for tidx, (offset, ct) in enumerate(zip(tile_offsets, chunks)):
                sizes, live_hdr_mask, part_rows, used_blocks, hdr_cols, active = (
                    tile_live_info(total_live, offset, ct)
                )

                def run_active_pairs(
                    tidx=tidx,
                    offset=offset,
                    ct=ct,
                    sizes=sizes,
                    live_hdr_mask=live_hdr_mask,
                    part_rows=part_rows,
                    used_blocks=used_blocks,
                    hdr_cols=hdr_cols,
                ):
                    if tidx > 0:
                        inter_tile_barrier(peer_id, inter_sem.at[tidx - 1])
                    p_src = part_ref.at[pl.ds(offset, ct)]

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

                    def push_chip_step(to: jax.Array, is_remote: bool, part_sz: int):
                        src = slice_block(own_half, to, part_sz)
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
                            wait_bytes_of(
                                span_blocks(buf_ref, copies, part_rows), sem
                            )
                            return
                        for part_sz, taken in sizes:

                            @pl.when(taken)
                            def _(part_sz=part_sz):
                                wait_bytes_of(
                                    span_blocks(buf_ref, copies, part_sz), sem
                                )

                    packed_hdrs = _pack_all_lse_headers(
                        lse_ref[pl.ds(offset, ct), :],
                        ct,
                        num_cores,
                        local,
                        used_blocks,
                    )
                    for i in range(chips):
                        h_even = packed_hdrs[2 * i]
                        h_odd = packed_hdrs[2 * i + 1]
                        own_half[i, pl.ds(0, HEADER_ROWS), pl.ds(0, hdr_cols)] = (
                            jnp.where(parity == 0, h_even, h_odd)
                        )
                        mate_send[i, pl.ds(0, HEADER_ROWS), pl.ds(0, hdr_cols)] = (
                            jnp.where(parity == 0, h_odd, h_even)
                        )

                    if direct_head_slice:
                        for s in range(chips):
                            to = lax.rem(chip + 1 + s, chips)
                            h_mate = pl.multiple_of((2 * to + mate_p) * local, 8)
                            mate_prt = pltpu.einshape(
                                "tld->(tl)d", p_src[:, pl.ds(h_mate, local), :]
                            )
                            mate_send[to, pl.ds(HEADER_ROWS, part_rows), :] = (
                                pltpu.bitcast(mate_prt, jnp.int16)
                            )
                            launch_mate(s, to)
                    elif chip_head_slice:
                        for s in range(chips):
                            to = lax.rem(chip + 1 + s, chips)
                            h_chip = pl.multiple_of(2 * to * local, 8)
                            pair_prt = pltpu.einshape(
                                "t(ql)d->q(tl)d",
                                p_src[:, pl.ds(h_chip, 2 * local), :],
                                q=2,
                                l=local,
                            )
                            b_even = pltpu.bitcast(pair_prt[0], jnp.int16)
                            b_odd = pltpu.bitcast(pair_prt[1], jnp.int16)
                            mate_send[to, pl.ds(HEADER_ROWS, part_rows), :] = (
                                jnp.where(parity == 0, b_odd, b_even)
                            )
                            launch_mate(s, to)
                            own_half[to, pl.ds(HEADER_ROWS, part_rows), :] = (
                                jnp.where(parity == 0, b_even, b_odd)
                            )
                    else:
                        p_qctld = pltpu.einshape(
                            "t(cql)d->qc(tl)d", p_src[...], c=chips, q=2, l=local
                        )
                        for i in range(chips):
                            b_even = pltpu.bitcast(p_qctld[0, i], jnp.int16)
                            b_odd = pltpu.bitcast(p_qctld[1, i], jnp.int16)
                            mate_send[i, pl.ds(HEADER_ROWS, part_rows), :] = (
                                jnp.where(parity == 0, b_odd, b_even)
                            )
                        for s in range(chips):
                            to = lax.rem(chip + 1 + s, chips)
                            launch_mate(s, to)
                        for i in range(chips):
                            b_even = pltpu.bitcast(p_qctld[0, i], jnp.int16)
                            b_odd = pltpu.bitcast(p_qctld[1, i], jnp.int16)
                            own_half[i, pl.ds(HEADER_ROWS, part_rows), :] = (
                                jnp.where(parity == 0, b_even, b_odd)
                            )

                    for s in range(chips):
                        to = lax.rem(chip + 1 + s, chips)
                        wait_blocks(mate_recv, r0.at[s], 1)
                        if direct_head_slice:
                            h_own = pl.multiple_of((2 * to + parity) * local, 8)
                            own_prt_bf16 = pltpu.einshape(
                                "tld->(tl)d", p_src[:, pl.ds(h_own, local), :]
                            )
                        else:
                            own_prt_bf16 = pltpu.bitcast(
                                own_half[to, pl.ds(HEADER_ROWS, part_rows), :],
                                jnp.bfloat16,
                            )
                        c_hdr, c_prt = _merge_two_blocks(
                            own_half[to, pl.ds(0, HEADER_ROWS), pl.ds(0, hdr_cols)],
                            own_prt_bf16,
                            mate_recv[to, pl.ds(0, HEADER_ROWS), pl.ds(0, hdr_cols)],
                            mate_recv[to, pl.ds(HEADER_ROWS, part_rows), :],
                            part_rows=part_rows,
                            used_blocks=used_blocks,
                            live_hdr_mask=live_hdr_mask,
                        )
                        own_half[to, pl.ds(0, HEADER_ROWS), pl.ds(0, hdr_cols)] = (
                            c_hdr
                        )
                        own_half[to, pl.ds(HEADER_ROWS, part_rows), :] = c_prt
                        is_remote = s < chips - 1
                        if sizes is None:
                            push_chip_step(to, is_remote, part_rows)
                        else:
                            for part_sz, taken in sizes:

                                @pl.when(taken)
                                def _(to=to, is_remote=is_remote, part_sz=part_sz):
                                    push_chip_step(to, is_remote, part_sz)

                    if sizes is None:
                        wait_bytes_of(
                            span_blocks(chip_recv, chips - 1, part_rows), r1
                        )
                        wait_bytes_of(span_blocks(chip_recv, 1, part_rows), loc_sem)
                    else:
                        for part_sz, taken in sizes:

                            @pl.when(taken)
                            def _(part_sz=part_sz):
                                wait_bytes_of(
                                    span_blocks(chip_recv, chips - 1, part_sz), r1
                                )
                                wait_bytes_of(
                                    span_blocks(chip_recv, 1, part_sz), loc_sem
                                )

                    merged = _merge_n_slots(
                        chip_recv,
                        chips,
                        part_rows=part_rows,
                        vdim=vdim,
                        used_blocks=used_blocks,
                        live_hdr_mask=live_hdr_mask,
                    )
                    relayout = pltpu.einshape("(tl)d->tld", merged, t=ct, l=local)
                    dst_out[pl.ds(offset, ct), :, :] = relayout

                    if sizes is None:
                        wait_bytes_of(span_blocks(mate_recv, chips, part_rows), s0)
                        wait_bytes_of(
                            span_blocks(chip_recv, chips - 1, part_rows), s1
                        )
                    else:
                        for part_sz, taken in sizes:

                            @pl.when(taken)
                            def _(part_sz=part_sz):
                                wait_bytes_of(
                                    span_blocks(mate_recv, chips, part_sz), s0
                                )
                                wait_bytes_of(
                                    span_blocks(chip_recv, chips - 1, part_sz), s1
                                )

                if sized and tidx > 0:

                    @pl.when(active)
                    def _():
                        run_active_pairs()

                    @pl.when(~active)
                    def _(offset=offset, ct=ct):
                        dst_out[pl.ds(offset, ct), :, :] = jnp.zeros(
                            (ct, local, vdim), jnp.bfloat16
                        )

                else:
                    run_active_pairs()

            if not out_vmem:
                out_cp = pltpu.make_async_copy(v_out, out_ref, out_sem)
                out_cp.start()
                out_cp.wait()

        kernel_fn = pairs_tiled_kernel
        scratch = [
            pltpu.VMEM((chips, max_block_rows, vdim), jnp.int16),
            pltpu.VMEM((chips, max_block_rows, vdim), jnp.int16),
            pltpu.VMEM((chips, max_block_rows, vdim), jnp.int16),
            pltpu.VMEM((chips, max_block_rows, vdim), jnp.int16),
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
    scratch = [*scratch, pltpu.SemaphoreType.REGULAR((num_tiles - 1,))]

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

    name = (
        f"dcp_online_lse_combine_{mode}_n{num_cores}_t{tokens}_h{num_heads}_d{vdim}"
        + f"_tiled{'x'.join(str(c) for c in chunks)}"
        + ("_live" if sized else "")
        + ("_ov" if out_vmem else "")
    )
    return pl.pallas_call(
        kernel_fn,
        out_shape=jax.ShapeDtypeStruct((tokens, local, vdim), jnp.bfloat16),
        in_specs=[smem] * len(scalars) + [vmem, vmem],
        out_specs=vmem if out_vmem else hbm,
        scratch_shapes=scratch,
        compiler_params=pltpu.CompilerParams(
            collective_id=collective_id,
            vmem_limit_bytes=vmem_limit_bytes,
        ),
        interpret=interpret,
        name=name,
    )(*scalars, partial, lse)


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
    chunks = combine_token_chunks(
        tokens,
        num_heads,
        num_cores,
        vdim,
        mode=mode,
        vmem_limit_bytes=vmem_limit_bytes,
        max_single_pass_tokens=max_single_pass_tokens,
    )
    if not chunks:
        raise ValueError(
            f"Unsupported dcp_online_lse_combine geometry: tokens={tokens}, "
            f"heads={num_heads}, cores={num_cores}, vdim={vdim}, mode={mode!r}"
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
        )

    if len(chunks) == 2 and _tiled_vmem_bytes(
        tokens, max(chunks), num_heads, num_cores, vdim, mode
    ) <= int(vmem_limit_bytes * TILED_VMEM_BUFFER_FRACTION):
        return _dcp_online_lse_combine_tiled(
            partial,
            lse,
            chunks=chunks,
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
            interpret=interpret,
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
            )
        )
        offset += chunk_tokens
    return jnp.concatenate(chunk_outs, axis=0)
