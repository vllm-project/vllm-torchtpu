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
"""Vectorized Pallas VMEM LUT for EPLB expert-to-slot mapping.

Replaces PyTorch ``rep_counts[e]`` + ``slot_table[e, pick]`` and per-expert
``amax`` broadcasts (which XLA lowers to scalar gather fusions or wide
``[M, K, E]`` comparisons) with in-register ``tpu.dynamic_gather`` lane
permutes over the tiny (<= 32 KiB) VMEM-resident placement table.
"""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_LANES = 128
_SMALL_TILE_ROWS = 8
_LARGE_TILE_ROWS = 64


def _gather_128(row_1x128: jax.Array, idx: jax.Array, tile_rows: int) -> jax.Array:
    """Broadcast ``(1, 128)`` to ``(tile_rows, 128)`` and lane-permute."""
    src = jnp.broadcast_to(row_1x128, (tile_rows, _LANES))
    return jnp.take_along_axis(
        src,
        idx,
        axis=1,
        mode="promise_in_bounds",
        wrap_negative_indices=False,
    )


def eplb_to_slots(
    topk_ids: jax.Array,
    slot_table: jax.Array,
    rep_counts: jax.Array,
    *,
    interpret: bool = False,
) -> jax.Array:
    """Map routed ``[M, K]`` int32 expert ids to physical EPLB slots.

    Negative ids pass through unchanged. Out-of-range non-negative ids map to
    ``-1``. Replica selection matches ``expert_placement.to_slots`` bit-for-bit:
    ``pick = (t + k) % rep_counts[e]``.
    """
    if topk_ids.ndim != 2:
        raise ValueError(f"eplb_to_slots expects 2-D topk_ids, got {topk_ids.shape}")
    m, k = topk_ids.shape
    num_experts, max_reps = slot_table.shape
    if max_reps < 1 or max_reps >= _LANES:
        raise ValueError(
            f"eplb_to_slots supports 1 <= max_reps < {_LANES}, got {max_reps}"
        )
    e_pad = ((num_experts + _LANES - 1) // _LANES) * _LANES
    num_chunks = e_pad // _LANES
    if e_pad != num_experts:
        slot_table = jnp.pad(
            slot_table, ((0, e_pad - num_experts), (0, 0)), constant_values=-1
        )
        rep_counts = jnp.pad(rep_counts, (0, e_pad - num_experts), constant_values=1)

    total = m * k
    tile_rows = _LARGE_TILE_ROWS if total >= 8192 else _SMALL_TILE_ROWS
    tile = tile_rows * _LANES
    total_pad = ((total + tile - 1) // tile) * tile
    num_tiles = total_pad // tile

    flat_ids = jnp.reshape(topk_ids.astype(jnp.int32), (total,))
    if total_pad != total:
        flat_ids = jnp.pad(flat_ids, (0, total_pad - total), constant_values=-1)
    ids_3d = flat_ids.reshape(num_tiles, tile_rows, _LANES)

    tbl_t = jnp.transpose(slot_table.astype(jnp.int32), (1, 0)).reshape(
        max_reps, num_chunks, _LANES
    )
    rc_2d = rep_counts.astype(jnp.int32).reshape(num_chunks, _LANES)
    recip_vals = jnp.array(
        [0.0] + [1.0 / r for r in range(1, _LANES)], dtype=jnp.float32
    )

    def _kernel(tbl_ref, rc_ref, recip_ref, ids_ref, out_ref):
        ti = pl.program_id(0)
        e = ids_ref[0]
        safe = jnp.clip(e, 0, num_experts - 1)
        rc_all = rc_ref[...]
        recip_row = recip_ref[...].reshape(1, _LANES)
        offsets = jnp.arange(tile, dtype=jnp.int32).reshape(tile_rows, _LANES)

        if max_reps == 1:
            placed = jnp.full((tile_rows, _LANES), -1, dtype=jnp.int32)
            for c in range(num_chunks):
                base = c * _LANES
                lidx = jnp.clip(safe - base, 0, _LANES - 1)
                got = _gather_128(tbl_ref[0, c : c + 1, :], lidx, tile_rows)
                placed = jnp.where(
                    (e >= base) & (e < base + _LANES) & (e < num_experts),
                    got,
                    placed,
                )
            out_ref[0] = jnp.where(e >= 0, placed, e)
            return

        reps = jnp.ones((tile_rows, _LANES), dtype=jnp.int32)
        for c in range(num_chunks):
            base = c * _LANES
            lidx = jnp.clip(safe - base, 0, _LANES - 1)
            got = _gather_128(rc_all[c : c + 1, :], lidx, tile_rows)
            reps = jnp.where((safe >= base) & (safe < base + _LANES), got, reps)
        reps_clamped = jnp.clip(reps, 1, _LANES - 1)

        # Exact (t + k) % reps via f32 reciprocal + single-step correction
        # (avoids slow integer div/rem inside Mosaic TPU).
        flat_idx = ti * tile + offsets
        t_idx = jax.lax.div(flat_idx, k)
        k_idx = flat_idx - t_idx * k
        pos = t_idx + k_idx
        inv_r = _gather_128(recip_row, reps_clamped, tile_rows)
        q = jnp.floor(pos.astype(jnp.float32) * inv_r).astype(jnp.int32)
        pick = pos - q * reps_clamped
        pick = jnp.where(pick >= reps_clamped, pick - reps_clamped, pick)
        pick = jnp.where(pick < 0, pick + reps_clamped, pick)
        pick = jnp.where(reps_clamped <= 1, 0, pick)

        placed = jnp.full((tile_rows, _LANES), -1, dtype=jnp.int32)
        for p in range(max_reps):
            mask_p = pick == p
            row_p = jnp.full((tile_rows, _LANES), -1, dtype=jnp.int32)
            for c in range(num_chunks):
                base = c * _LANES
                lidx = jnp.clip(safe - base, 0, _LANES - 1)
                got = _gather_128(tbl_ref[p, c : c + 1, :], lidx, tile_rows)
                row_p = jnp.where((safe >= base) & (safe < base + _LANES), got, row_p)
            placed = jnp.where(mask_p, row_p, placed)
        out_ref[0] = jnp.where(
            (e >= 0) & (e < num_experts),
            placed,
            jnp.where(e >= 0, jnp.int32(-1), e),
        )

    out_3d = pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct((num_tiles, tile_rows, _LANES), jnp.int32),
        grid=(num_tiles,),
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec((1, tile_rows, _LANES), lambda i: (i, 0, 0)),
        ],
        out_specs=pl.BlockSpec((1, tile_rows, _LANES), lambda i: (i, 0, 0)),
        compiler_params=pltpu.CompilerParams(disable_bounds_checks=True),
        interpret=interpret,
    )(tbl_t, rc_2d, recip_vals, ids_3d)
    return out_3d.reshape(total_pad)[:total].reshape(m, k)
