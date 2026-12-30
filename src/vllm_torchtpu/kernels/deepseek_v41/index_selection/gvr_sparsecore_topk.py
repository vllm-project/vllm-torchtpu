# Copyright contributors to the vLLM project
# Adapted from sgl-project/sglang-torchtpu
# sglang_tpu/kernels/index_selection/sparsecore_topk.py at da35600352 (PR #3186,
# Apache-2.0). Adaptations: vllm_torchtpu module layout, _get_sc_info() target
# guard, and scheduling_group_id XLA metadata tagging; per-row valid_lengths DMA
# and pilot-stratum bounding is shared with upstream.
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
"""Exact Top-K selection kernel on TPU SparseCore.

Selects the exact Top-K entries per row (in ascending column-index order, with
lowest-index tie-breaking) for score widths up to 1M+ and ``k`` up to 4096
within the SparseCore VMEM budget. Supports per-row ``valid_lengths``,
``exclude_neg_inf``, and optional ``return_values``.
"""

from __future__ import annotations

import functools
import math
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental import xla_metadata
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc

# SparseCore vector and HBM DMA alignment (elements for 32-bit words).
_SC_LANES = 16
_HBM_ALIGN = 128

# Multi-bank HBM tile streaming parameters (elements per tile).
_DMA_BANKS = 4
_SHORT_KEY_TILE = 4096
_WIDE_KEY_TILE = 8192

# In-VMEM candidate pool cap and radix histogram width.
_WIDE_CAPACITY = 16384
_RADIX_BINS = 256

# Wide-row pilot sampling: keep adjacent windows at most _WIDE_CAPACITY apart
# so contiguous bursts >= _WIDE_CAPACITY are sampled at least once, while
# capping total samples at <= capacity / 2.
_PILOT_SLICE = _HBM_ALIGN
_PILOT_MIN_STRATA = 8
_PILOT_MAX_STRATA = _WIDE_CAPACITY // (2 * _PILOT_SLICE)
# Trigger boundary tie-capping when the pilot boundary bucket projects to >= 7/8
# of candidate capacity (14,336), leaving headroom against overflow while avoiding
# overhead on moderate non-overflowing ties.
_TIE_CAP_THRESHOLD_NUM = 7
_TIE_CAP_THRESHOLD_DEN = 8

_LENGTHS_CHUNK = 128

# Reserve 1/4 of SparseCore VMEM (128 KiB on 512 KiB v7x) for compiler temps
# and stack so hot loops compile with zero VMEM spills.
_VMEM_BUDGET_NUMERATOR = 3
_VMEM_BUDGET_DENOMINATOR = 4

# IEEE-754 float32 -> order-preserving uint32 key landmarks.
_F32_SIGN_BIT = 0x80000000
_F32_ABS_MASK = 0x7FFFFFFF
_ORDERED_NAN = 0x00000000
_ORDERED_NEG_INF = 0x007FFFFF
_ORDERED_FINITE_MIN = 0x00800000
_ORDERED_NEG_MIN_NORMAL = 0x7F7FFFFF
_NEG_ZERO_ORDERED = 0x7FFFFFFF
_POS_ZERO_ORDERED = 0x80000000
_ORDERED_POS_MIN_NORMAL = 0x80800000
_ORDERED_POS_INF = 0xFF800000
_CANONICAL_QNAN_F32_BITS = 0x7FC00000


def _cdiv(value, divisor):
    return (value + divisor - 1) // divisor


def _align_up(value: int, alignment: int) -> int:
    return _cdiv(value, alignment) * alignment


def _row_tile_counts(row_len, key_tile: int):
    full_tiles = row_len // key_tile
    tail_len = row_len - full_tiles * key_tile
    num_tiles = full_tiles + jnp.where(tail_len > 0, jnp.int32(1), jnp.int32(0))
    return full_tiles, tail_len, num_tiles


def _pilot_target_pool(k: int, capacity: int) -> int:
    # Geometric midpoint of [k, capacity] gives equal multiplicative headroom
    # against both under-selection (< k) and overflow (> capacity).
    return math.isqrt(k * capacity)


def _get_sc_info():
    """Return SparseCore hardware info for the current TPU target, or ``None``."""
    if jax.default_backend() != "tpu":
        return None
    return pltpu.get_tpu_info().sparse_core


def _ordered_bits(values: jax.Array) -> jax.Array:
    """Map float32 scores to order-preserving uint32 radix keys.

    Flips the sign bit for non-negative values and all bits for negative values,
    maps all NaNs to ``0`` (strictly below ``-inf``), and normalizes ``-0.0`` to
    ``+0.0`` so ties compare equal.

    Args:
        values: Float32 JAX array of scores.

    Returns:
        Uint32 array preserving total float32 order.
    """
    bits = lax.bitcast_convert_type(values, jnp.uint32)
    sign = lax.bitcast_convert_type(
        lax.bitcast_convert_type(bits, jnp.int32) >> jnp.int32(31), jnp.uint32
    )
    ordered = bits ^ (sign | jnp.uint32(_F32_SIGN_BIT))
    is_nan = (ordered > jnp.uint32(_ORDERED_POS_INF)) | (
        ordered < jnp.uint32(_ORDERED_NEG_INF)
    )
    ordered = jnp.where(is_nan, jnp.uint32(_ORDERED_NAN), ordered)
    return jnp.where(
        ordered == jnp.uint32(_NEG_ZERO_ORDERED),
        jnp.uint32(_POS_ZERO_ORDERED),
        ordered,
    )


def _ordered_u32_to_f32(bits: jax.Array) -> jax.Array:
    """Invert ``_ordered_bits`` back to canonical float32 values.

    Args:
        bits: Uint32 array produced by ``_ordered_bits``.

    Returns:
        Float32 array with ``-0.0`` canonicalized to ``+0.0`` and NaN mapped to qNaN.
    """
    raw = jnp.where(
        (bits & jnp.uint32(_F32_SIGN_BIT)) != 0,
        bits ^ jnp.uint32(_F32_SIGN_BIT),
        ~bits,
    )
    raw = jnp.where(
        bits < jnp.uint32(_ORDERED_NEG_INF), jnp.uint32(_CANONICAL_QNAN_F32_BITS), raw
    )
    return lax.bitcast_convert_type(raw, jnp.float32)


class _BufferPlan(NamedTuple):
    padded_width: int
    use_wide: bool
    key_tile: int
    full_hbm_tiles: int
    rem_hbm: int
    capacity: int
    out_dma_width: int
    # Output buffer stride includes a 16-lane guard past k for compressed stores.
    out_stride: int
    lengths_chunk: int
    explicit_vmem_bytes: int


def _vmem_specs(
    *,
    key_tile: int,
    capacity: int,
    out_stride: int,
    lengths_chunk: int,
    use_wide: bool,
    return_values: bool,
    has_lengths: bool,
) -> dict[str, tuple[tuple[int, ...], Any]]:
    """Single source of truth for SparseCore VMEM scratch buffer shapes/dtypes."""
    specs: dict[str, tuple[tuple[int, ...], Any]] = {
        "row_scores": ((_DMA_BANKS * key_tile,), jnp.float32),
        "ordered": ((capacity + _SC_LANES,), jnp.uint32),
        "histogram": ((_RADIX_BINS,), jnp.int32),
        "out_id_bufs": ((2 * out_stride,), jnp.int32),
    }
    if return_values:
        specs["out_val_bufs"] = ((2 * out_stride,), jnp.float32)
    if use_wide:
        # Extra key_tile + 16 slack guards per-tile overflow without per-vector clamps.
        specs["candidate_ids"] = ((capacity + key_tile + _SC_LANES,), jnp.int32)
    if has_lengths:
        specs["lengths_vmem"] = ((lengths_chunk,), jnp.int32)
    return specs


def _plan_buffers(
    width: int, k: int, *, return_values: bool, workers: int = 1
) -> _BufferPlan:
    """Compute tile sizes, alignment, and conservative VMEM footprint for
    ``(width, k)``.

    Args:
        width: Input column count (elements per row).
        k: Survivors per row.
        return_values: Whether float32 value output buffers are allocated.
        workers: Number of SparseCore subcore workers across the device.

    Returns:
        A ``_BufferPlan`` sizing every VMEM scratch buffer and HBM DMA slice.
    """
    padded_width = _align_up(width, _HBM_ALIGN)
    use_wide = padded_width > _WIDE_CAPACITY
    if use_wide:
        key_tile = min(padded_width, _WIDE_KEY_TILE)
        capacity = _WIDE_CAPACITY
    else:
        key_tile = min(padded_width, _SHORT_KEY_TILE)
        capacity = max(_align_up(padded_width, _SC_LANES), _SC_LANES)
    full_hbm_tiles = padded_width // key_tile
    rem_hbm = padded_width - full_hbm_tiles * key_tile
    out_dma_width = _align_up(k, _HBM_ALIGN)
    out_stride = _align_up(k + _SC_LANES, _HBM_ALIGN)
    lengths_chunk = max(_LENGTHS_CHUNK, _align_up(workers, _HBM_ALIGN))

    # Budget conservatively with has_lengths=True so support checks do not depend
    # on whether valid_lengths is passed.
    specs = _vmem_specs(
        key_tile=key_tile,
        capacity=capacity,
        out_stride=out_stride,
        lengths_chunk=lengths_chunk,
        use_wide=use_wide,
        return_values=return_values,
        has_lengths=True,
    )
    vmem_bytes = sum(
        math.prod(shape) * jnp.dtype(dtype).itemsize for shape, dtype in specs.values()
    )
    return _BufferPlan(
        padded_width=padded_width,
        use_wide=use_wide,
        key_tile=key_tile,
        full_hbm_tiles=full_hbm_tiles,
        rem_hbm=rem_hbm,
        capacity=capacity,
        out_dma_width=out_dma_width,
        out_stride=out_stride,
        lengths_chunk=lengths_chunk,
        explicit_vmem_bytes=vmem_bytes,
    )


def _vmem_usage_bytes(width: int, k: int, *, return_values: bool) -> tuple[int, int]:
    """Return ``(explicit_vmem_bytes, key_tile)`` for a shape configuration."""
    plan = _plan_buffers(width, k, return_values=return_values)
    return plan.explicit_vmem_bytes, plan.key_tile


def is_supported(width: int, k: int, *, return_values: bool = False) -> bool:
    """Return whether SparseCore Top-K supports ``(width, k)`` on this target.

    Args:
        width: Input column count per row.
        k: Number of selected elements per row.
        return_values: Whether value output buffers are included in the VMEM check.

    Returns:
        True if the target exposes a 16-lane SparseCore and the buffers fit
        within the 3/4 VMEM headroom budget.
    """
    if width < 1 or not (1 <= k <= width) or k > _WIDE_CAPACITY:
        return False
    sc = _get_sc_info()
    if sc is None or sc.num_lanes != _SC_LANES:
        return False
    plan = _plan_buffers(width, k, return_values=return_values)
    max_bytes = (
        sc.vmem_capacity_bytes * _VMEM_BUDGET_NUMERATOR
    ) // _VMEM_BUDGET_DENOMINATOR
    return plan.explicit_vmem_bytes <= max_bytes


class _Pivot(NamedTuple):
    bucket: jax.Array
    remaining: jax.Array
    total: jax.Array
    bucket_count: jax.Array


class _Selection(NamedTuple):
    total: jax.Array
    lower: jax.Array
    gate: jax.Array
    remaining: jax.Array
    # True when every entry >= gate can be emitted without boundary tie-breaking.
    no_ties: jax.Array
    bucket_count: jax.Array


class _SCRadix256:
    """In-VMEM 256-bin radix histogram, threshold refinement, and ascending emitter."""

    def __init__(self, histogram, *, min_eligible: int):
        self.histogram = histogram
        self.min_eligible = jnp.uint32(min_eligible)
        self.lane_ids = jnp.arange(_SC_LANES, dtype=jnp.int32)

    def positions(self, chunk):
        return chunk * _SC_LANES + self.lane_ids

    def clear(self):
        @plsc.parallel_loop(0, _RADIX_BINS, _SC_LANES, unroll=4)
        def _zero(i):
            self.histogram[pl.ds(i, _SC_LANES)] = jnp.zeros(_SC_LANES, jnp.int32)

    def clear_output(self, out_ids, out_vals=None, *, out_slots: int, start: int = 0):
        if start >= out_slots:
            return

        @plsc.parallel_loop(start, out_slots, _SC_LANES, unroll=4)
        def _clear(i):
            sl = pl.ds(i, _SC_LANES)
            out_ids[sl] = jnp.full(_SC_LANES, -1, jnp.int32)
            if out_vals is not None:
                out_vals[sl] = jnp.full(_SC_LANES, -jnp.inf, jnp.float32)

    def for_chunks(self, length, unroll: int, step_fn, carry=None):
        """Visit ``length`` elements in 16-lane chunks (unmasked body + masked tail)."""

        def _run(count, mask):
            if carry is None:
                return plsc.parallel_loop(0, count, unroll=unroll)(
                    lambda i: step_fn(i, mask)
                )
            return plsc.parallel_loop(0, count, carry=carry, unroll=unroll)(
                lambda i, st: step_fn(i, st, mask)
            )

        if isinstance(length, int) and length % _SC_LANES == 0:
            return _run(length // _SC_LANES, None)
        full = length // _SC_LANES
        res = _run(full, None)
        # Guard slot (+16) makes unconditional tail read/store safe even when aligned.
        tail_mask = self.positions(full) < length
        if carry is None:
            return step_fn(full, tail_mask)
        return step_fn(full, res, tail_mask)

    def add_byte(self, bits, shift=24, *, mask=None, extra=None):
        eligible = bits >= self.min_eligible
        if extra is not None:
            eligible = eligible & extra
        if mask is not None:
            eligible = eligible & mask
        shifted = bits >> jnp.uint32(shift)
        if isinstance(shift, int) and shift == 24:
            raw_digits = shifted
        else:
            raw_digits = shifted & jnp.uint32(0xFF)
        digits = raw_digits.astype(jnp.int32)
        counts, last = plsc.scan_count(digits, mask=eligible)
        plsc.addupdate_scatter(self.histogram, [digits], counts, mask=last)

    def add_top_byte(self, bits, mask=None):
        self.add_byte(bits, 24, mask=mask)

    def pivot(self, quota) -> _Pivot:
        """Find the 8-bit bucket containing the ``quota``-th largest eligible entry."""
        histogram, lane_ids = self.histogram, self.lane_ids

        def _bcast(val):
            return jnp.full((_SC_LANES,), val, jnp.int32)

        def _pick(idx, vals):
            return _bcast(jnp.sum(jnp.where(lane_ids == idx, vals, 0)))

        # Two-level 16x16 scan over the 256-bin histogram (rolled to save bundles).
        group_sums = lax.fori_loop(
            0,
            _SC_LANES,
            lambda g, acc: jnp.where(
                lane_ids == g,
                jnp.sum(histogram[pl.ds(g * _SC_LANES, _SC_LANES)]),
                acc,
            ),
            jnp.zeros(_SC_LANES, jnp.int32),
        )
        group_cum = plsc.cumsum(group_sums)
        total_v, quota_v = _bcast(jnp.sum(group_sums)), _bcast(quota)
        target_v = total_v - quota_v
        g_idx_v = jnp.minimum(
            plsc.all_reduce_population_count(group_cum <= target_v),
            jnp.int32(_SC_LANES - 1),
        )
        prev_v = _pick(g_idx_v - 1, group_cum)
        chunk = plsc.load_gather(histogram, [g_idx_v * _SC_LANES + lane_ids])
        local_cum = prev_v + plsc.cumsum(chunk)
        lane_v = jnp.minimum(
            plsc.all_reduce_population_count(local_cum <= target_v),
            jnp.int32(_SC_LANES - 1),
        )
        rem_v = quota_v - (total_v - _pick(lane_v, local_cum))
        return _Pivot(
            bucket=(g_idx_v * _SC_LANES + lane_v)[0],
            remaining=rem_v[0],
            total=total_v[0],
            bucket_count=_pick(lane_v, chunk)[0],
        )

    def refine_threshold(
        self,
        bits_ref,
        length,
        quota,
        first_pivot: _Pivot,
        *,
        shifts: tuple[int, ...] = (16, 8, 0),
    ) -> _Selection:
        """Refine the radix threshold byte-by-byte after the top-byte pivot."""
        prefix = first_pivot.bucket
        remaining = first_pivot.remaining
        total = first_pivot.total
        keep_all = total <= quota
        no_ties = keep_all | (remaining == first_pivot.bucket_count)
        remaining_bits = jnp.int32(24)
        bucket_count = first_pivot.bucket_count

        for shift in shifts:

            def _run_pass(shift=shift, prefix=prefix, remaining=remaining):
                self.clear()
                prefix_u32 = prefix.astype(jnp.uint32)

                def _acc_chunk(i, mask):
                    bits = lax.bitcast_convert_type(
                        bits_ref[pl.ds(i * _SC_LANES, _SC_LANES)], jnp.uint32
                    )
                    self.add_byte(
                        bits,
                        shift,
                        mask=mask,
                        extra=(bits >> jnp.uint32(shift + 8)) == prefix_u32,
                    )

                self.for_chunks(length, 8, _acc_chunk)
                p = self.pivot(remaining)
                return (
                    (prefix << 8) | p.bucket,
                    p.remaining,
                    jnp.int32(shift),
                    p.remaining == p.bucket_count,
                    p.bucket_count,
                )

            prefix, remaining, remaining_bits, no_ties, bucket_count = lax.cond(
                no_ties,
                lambda p=prefix,
                r=remaining,
                rb=remaining_bits,
                nt=no_ties,
                bc=bucket_count: (
                    p,
                    r,
                    rb,
                    nt,
                    bc,
                ),
                _run_pass,
            )

        lower = prefix.astype(jnp.uint32) << remaining_bits.astype(jnp.uint32)
        gate = jnp.where(
            keep_all, self.min_eligible, jnp.maximum(lower, self.min_eligible)
        )
        return _Selection(
            total=total,
            lower=lower,
            gate=gate,
            remaining=remaining,
            no_ties=no_ties,
            bucket_count=bucket_count,
        )

    def emit(
        self,
        bits_ref,
        length,
        selection: _Selection,
        out_ids,
        ids_fn,
        *,
        out_vals=None,
        out_slots: int,
        clear_k: int = 0,
    ):
        """Emit winning indices (and optional canonical f32 values) ascending."""
        if clear_k > 0:
            tail_start = (clear_k // _SC_LANES) * _SC_LANES
            lax.cond(
                selection.total < clear_k,
                lambda: self.clear_output(out_ids, out_vals, out_slots=out_slots),
                lambda: self.clear_output(
                    out_ids, out_vals, out_slots=out_slots, start=tail_start
                ),
            )
        else:
            self.clear_output(out_ids, out_vals, out_slots=out_slots)

        def _write():
            def _do_whole():
                def _step(i, count, mask):
                    bits = bits_ref[pl.ds(i * _SC_LANES, _SC_LANES)]
                    sel = bits >= selection.gate
                    if mask is not None:
                        sel = sel & mask
                    plsc.store_compressed(
                        out_ids.at[pl.ds(count, _SC_LANES)], ids_fn(i), mask=sel
                    )
                    if out_vals is not None:
                        plsc.store_compressed(
                            out_vals.at[pl.ds(count, _SC_LANES)],
                            _ordered_u32_to_f32(bits),
                            mask=sel,
                        )
                    return count + plsc.all_reduce_population_count(sel)[0]

                return self.for_chunks(length, 4, _step, carry=jnp.int32(0))

            def _do_ranked():
                def _step(i, state, mask):
                    count, ties = state
                    bits = bits_ref[pl.ds(i * _SC_LANES, _SC_LANES)]
                    equal = (bits == selection.lower) & (bits >= self.min_eligible)
                    if mask is not None:
                        equal = equal & mask
                    ranks = plsc.cumsum(equal.astype(jnp.int32)) + ties
                    sel = (bits >= self.min_eligible) & (
                        (bits > selection.lower)
                        | (equal & (ranks <= selection.remaining))
                    )
                    if mask is not None:
                        sel = sel & mask
                    dest_pos = count + plsc.cumsum(sel.astype(jnp.int32)) - 1
                    plsc.store_scatter(out_ids, [dest_pos], ids_fn(i), mask=sel)
                    if out_vals is not None:
                        plsc.store_scatter(
                            out_vals, [dest_pos], _ordered_u32_to_f32(bits), mask=sel
                        )
                    return (
                        count + plsc.all_reduce_population_count(sel),
                        ties + plsc.all_reduce_population_count(equal),
                    )

                init = (
                    jnp.zeros(_SC_LANES, jnp.int32),
                    jnp.zeros(_SC_LANES, jnp.int32),
                )
                return self.for_chunks(length, 4, _step, carry=init)[0][0]

            return lax.cond(selection.no_ties, _do_whole, _do_ranked)

        return lax.cond(selection.total > 0, _write, lambda: jnp.int32(0))


class _RowCtx(NamedTuple):
    source: Any
    row_scores: Any
    ordered: Any
    out_ids: Any
    out_vals: Any
    candidate_ids: Any
    radix: _SCRadix256
    plan: _BufferPlan
    k: int
    row_len: Any
    sem: Any
    exclude_neg_inf: bool


def _visit_tile_vectors(base_vec_step, full_vecs, tail_len, digits, init, *, unroll):
    if init is None:
        plsc.parallel_loop(0, full_vecs, unroll=unroll)(
            lambda i: base_vec_step(i * _SC_LANES, None, None)
        )
    else:
        init = plsc.parallel_loop(0, full_vecs, unroll=unroll, carry=init)(
            lambda i, st: base_vec_step(i * _SC_LANES, None, st)
        )
    if tail_len is not None:
        tail_off = full_vecs * _SC_LANES
        return base_vec_step(tail_off, tail_off + digits < tail_len, init)
    return init


def _copy_tile(ctx: _RowCtx, t, *, wait: bool):
    plan = ctx.plan
    banks, key_tile = ctx.sem.shape[0], plan.key_tile
    slot = t % banks
    src_off = t * key_tile
    dst_off = pl.multiple_of(slot * key_tile, _HBM_ALIGN)

    def _do(length):
        op = pltpu.make_async_copy(
            ctx.source.at[pl.ds(src_off, length)],
            ctx.row_scores.at[pl.ds(dst_off, length)],
            ctx.sem.at[slot],
        )
        op.wait() if wait else op.start()

    if plan.rem_hbm == 0:
        _do(key_tile)
    else:
        lax.cond(
            t < plan.full_hbm_tiles,
            lambda: _do(key_tile),
            lambda: _do(plan.rem_hbm),
        )


def _stream_tiles(
    ctx: _RowCtx,
    step_tile,
    init,
    *,
    unroll_full: int = 8,
    tile_active_fn=None,
):
    """Stream HBM tiles through multi-bank DMA scratch with pipelined refill."""
    banks, key_tile = ctx.sem.shape[0], ctx.plan.key_tile
    digits = ctx.radix.lane_ids
    full_tiles, tail_len, num_tiles = _row_tile_counts(ctx.row_len, key_tile)

    for offset in range(banks):
        pl.when(offset < num_tiles)(
            lambda offset=offset: _copy_tile(ctx, jnp.int32(offset), wait=False)
        )

    def _step_one_tile(t_idx, carry, full_vecs, tail, *, unroll: int, refill: bool):
        _copy_tile(ctx, t_idx, wait=True)
        base = pl.multiple_of((t_idx % banks) * key_tile, _HBM_ALIGN)
        t_off = t_idx * key_tile

        def _go():
            return _visit_tile_vectors(
                lambda off, mask, st: step_tile(t_off, base, off, mask, st),
                full_vecs,
                tail,
                digits,
                carry,
                unroll=unroll,
            )

        if tile_active_fn is None:
            next_carry = _go()
        else:
            next_carry = lax.cond(tile_active_fn(carry), _go, lambda: carry)
        if refill:
            pl.when(t_idx + banks < num_tiles)(
                lambda: _copy_tile(ctx, t_idx + banks, wait=False)
            )
        return next_carry

    carry = lax.fori_loop(
        0,
        full_tiles,
        lambda t, st: _step_one_tile(
            t, st, key_tile // _SC_LANES, None, unroll=unroll_full, refill=True
        ),
        init,
    )

    def _run_tail():
        return _step_one_tile(
            full_tiles, carry, tail_len // _SC_LANES, tail_len, unroll=4, refill=False
        )

    if init is None:
        pl.when(tail_len > 0)(_run_tail)
        return None
    return lax.cond(tail_len > 0, _run_tail, lambda: carry)


def _run_short_resident(ctx: _RowCtx):
    """Select exact Top-K for rows that fit inside the in-VMEM ``ordered`` buffer."""
    ordered, radix = ctx.ordered, ctx.radix
    radix.clear()

    def _stage_vec(t_off, base, off, mask, _st):
        bits = _ordered_bits(ctx.row_scores[pl.ds(base + off, _SC_LANES)])
        ordered[pl.ds(t_off + off, _SC_LANES)] = bits
        radix.add_top_byte(bits, mask=mask)

    _stream_tiles(ctx, _stage_vec, None)
    eff_k = jnp.minimum(jnp.int32(ctx.k), ctx.row_len)
    sel = radix.refine_threshold(ordered, ctx.row_len, eff_k, radix.pivot(eff_k))
    radix.emit(
        ordered,
        ctx.row_len,
        sel,
        ctx.out_ids,
        radix.positions,
        out_vals=ctx.out_vals,
        out_slots=ctx.plan.out_dma_width,
    )


def _run_streaming_fallback(ctx: _RowCtx):
    """Exact multi-pass radix fallback when wide-row candidate filtering
    overflows or under-selects."""
    slack, radix, capacity = ctx.candidate_ids, ctx.radix, ctx.plan.capacity
    min_elig = radix.min_eligible

    def stream_byte(state):
        step, prefix, mask, rank, _active_len, _done = state
        shift = jnp.uint32(24) - step.astype(jnp.uint32) * jnp.uint32(8)
        radix.clear()

        def _count_vec(_t_off, base, off, valid_mask, _st):
            bits = _ordered_bits(ctx.row_scores[pl.ds(base + off, _SC_LANES)])
            radix.add_byte(bits, shift, mask=valid_mask, extra=(bits & mask) == prefix)

        _stream_tiles(ctx, _count_vec, None)
        p = radix.pivot(rank)
        return lax.cond(
            (step == 0) & (p.total <= rank),
            lambda: (
                jnp.int32(4),
                # Sentinel below finite keys so ``bits > threshold`` keeps all finite.
                jnp.uint32(_ORDERED_NEG_INF),
                jnp.uint32(0),
                jnp.int32(ctx.k),
                jnp.int32(0),
                jnp.bool_(True),
            ),
            lambda: (
                step + 1,
                prefix | (p.bucket.astype(jnp.uint32) << shift),
                mask | (jnp.uint32(0xFF) << shift),
                p.remaining,
                p.bucket_count,
                jnp.bool_(False),
            ),
        )

    step, prefix, mask, rank, active_len, keep_all_done = lax.while_loop(
        lambda s: (s[0] < 4) & (s[4] > capacity) & (~s[5]),
        stream_byte,
        (
            jnp.int32(0),
            jnp.uint32(0),
            jnp.uint32(0),
            jnp.int32(ctx.k),
            ctx.row_len,
            jnp.bool_(False),
        ),
    )

    def refine_bucket():
        slack[pl.ds(capacity, _SC_LANES)] = jnp.zeros(_SC_LANES, jnp.int32)

        def _collect_vec(_t_off, base, off, valid_mask, cnt):
            bits = _ordered_bits(ctx.row_scores[pl.ds(base + off, _SC_LANES)])
            active = (bits >= min_elig) & ((bits & mask) == prefix)
            if valid_mask is not None:
                active = active & valid_mask
            plsc.store_compressed(
                slack.at[pl.ds(cnt, _SC_LANES)],
                lax.bitcast_convert_type(bits, jnp.int32),
                mask=active,
            )
            return cnt + plsc.all_reduce_population_count(active)[0]

        cnt = _stream_tiles(
            ctx,
            _collect_vec,
            jnp.int32(0),
            tile_active_fn=lambda kept: kept <= capacity,
        )
        radix.clear()
        radix.for_chunks(
            cnt,
            8,
            lambda i, m: radix.add_top_byte(
                lax.bitcast_convert_type(
                    slack[pl.ds(i * _SC_LANES, _SC_LANES)], jnp.uint32
                ),
                mask=m,
            ),
        )
        sel = radix.refine_threshold(slack, cnt, rank, radix.pivot(rank))
        return (
            jnp.where(sel.no_ties, jnp.maximum(sel.lower, min_elig), sel.lower),
            jnp.where(sel.no_ties, jnp.int32(ctx.k), sel.remaining),
        )

    threshold, needed = lax.cond(
        (~keep_all_done) & (step < 4) & (active_len > rank),
        refine_bucket,
        lambda: (prefix, rank),
    )
    radix.clear_output(ctx.out_ids, ctx.out_vals, out_slots=ctx.plan.out_dma_width)

    def _emit_vec(t_off, base, off, valid_mask, state):
        cnt, ties = state
        bits = _ordered_bits(ctx.row_scores[pl.ds(base + off, _SC_LANES)])
        equal = bits == threshold
        if valid_mask is not None:
            equal = equal & valid_mask
        tie_rank = ties + plsc.cumsum(equal.astype(jnp.int32))
        sel = (bits >= min_elig) & ((bits > threshold) | (equal & (tie_rank <= needed)))
        if valid_mask is not None:
            sel = sel & valid_mask
        plsc.store_compressed(
            ctx.out_ids.at[pl.ds(cnt, _SC_LANES)],
            t_off + off + radix.lane_ids,
            mask=sel,
        )
        if ctx.out_vals is not None:
            plsc.store_compressed(
                ctx.out_vals.at[pl.ds(cnt, _SC_LANES)],
                _ordered_u32_to_f32(bits),
                mask=sel,
            )
        return (
            cnt + plsc.all_reduce_population_count(sel)[0],
            ties + plsc.all_reduce_population_count(equal)[0],
        )

    _stream_tiles(ctx, _emit_vec, (jnp.int32(0), jnp.int32(0)), unroll_full=4)


def _finalize_pilot_cutoff(ctx: _RowCtx, sample_ref, sample_count, sel: _Selection):
    """Derive ``(bound_u32, bound_f32, pilot_ok, track_ties)`` from a 24-bit pilot.

    Only when the pilot boundary bucket projects to ``>= 7/8`` of ``capacity``
    do we run one extra byte-0 radix pass to resolve the exact 32-bit tie value
    and enable tile-level boundary tie capping. Normal rows stay on the 2-pass
    pilot and plain gather path with zero extra per-vector work.
    """
    radix = ctx.radix
    cap_scaled = jnp.int32(ctx.plan.capacity * _TIE_CAP_THRESHOLD_NUM) // jnp.int32(
        _TIE_CAP_THRESHOLD_DEN
    )
    tie_threshold = jnp.maximum(
        jnp.int32(32),
        (cap_scaled * jnp.int32(sample_count)) // ctx.row_len,
    )
    has_heavy_tie = (~sel.no_ties) & (sel.bucket_count >= tie_threshold)

    def _resolve_exact_tie():
        prefix24 = sel.lower >> jnp.uint32(8)
        radix.clear()

        def _acc_byte0(i, mask):
            bits = lax.bitcast_convert_type(
                sample_ref[pl.ds(i * _SC_LANES, _SC_LANES)], jnp.uint32
            )
            radix.add_byte(
                bits,
                0,
                mask=mask,
                extra=(bits >> jnp.uint32(8)) == prefix24,
            )

        radix.for_chunks(sample_count, 8, _acc_byte0)
        p = radix.pivot(sel.remaining)
        exact = sel.lower | p.bucket.astype(jnp.uint32)
        return jnp.maximum(exact, radix.min_eligible)

    gate_u32 = lax.cond(has_heavy_tie, _resolve_exact_tie, lambda: sel.gate)
    min_key = _ORDERED_FINITE_MIN if ctx.exclude_neg_inf else _ORDERED_NEG_INF
    pilot_ok = (gate_u32 >= jnp.uint32(_ORDERED_NEG_INF)) | jnp.bool_(
        ctx.exclude_neg_inf
    )
    clipped = jnp.clip(gate_u32, jnp.uint32(min_key), jnp.uint32(_ORDERED_POS_INF))
    bound_f32 = _ordered_u32_to_f32(clipped)
    is_zero = clipped == jnp.uint32(_POS_ZERO_ORDERED)
    is_normal_or_inf = (clipped <= jnp.uint32(_ORDERED_NEG_MIN_NORMAL)) | (
        clipped >= jnp.uint32(_ORDERED_POS_MIN_NORMAL)
    )
    track_ties = has_heavy_tie & (is_normal_or_inf | is_zero)
    return clipped, bound_f32, pilot_ok, track_ties


def _pilot_bound(ctx: _RowCtx, num_tiles, sample_ref):
    """Estimate a wide-row cutoff from spaced strata while pre-seeding scan DMAs."""
    banks = ctx.sem.shape[0]
    radix = ctx.radix
    with jax.named_scope("topk_sc_pilot"):
        # Space windows at most _WIDE_CAPACITY apart; scales down for valid_lengths.
        strata = jnp.clip(
            _cdiv(ctx.row_len, _WIDE_CAPACITY), _PILOT_MIN_STRATA, _PILOT_MAX_STRATA
        )
        sample_count = strata * _PILOT_SLICE
        stratum = ctx.row_len // strata
        mid_pad = (stratum - _PILOT_SLICE) // 2

        def _pilot_copy(s, *, wait: bool):
            slot = s % banks
            off_s = ((s * stratum + mid_pad) // _HBM_ALIGN) * _HBM_ALIGN
            op = pltpu.make_async_copy(
                ctx.source.at[pl.ds(off_s, _PILOT_SLICE)],
                ctx.row_scores.at[
                    pl.ds(pl.multiple_of(slot * _PILOT_SLICE, _HBM_ALIGN), _PILOT_SLICE)
                ],
                ctx.sem.at[slot],
            )
            op.wait() if wait else op.start()

        for b in range(banks):
            _pilot_copy(jnp.int32(b), wait=False)

        radix.clear()

        def _pilot_step(s, _):
            _pilot_copy(s, wait=True)
            bb = pl.multiple_of((s % banks) * _PILOT_SLICE, _HBM_ALIGN)
            db = s * _PILOT_SLICE

            @plsc.parallel_loop(0, _PILOT_SLICE // _SC_LANES, unroll=8)
            def _stage(i):
                off = i * _SC_LANES
                bits = _ordered_bits(ctx.row_scores[pl.ds(bb + off, _SC_LANES)])
                sample_ref[pl.ds(db + off, _SC_LANES)] = bits
                radix.add_top_byte(bits)

            @pl.when(s + banks < strata)
            def _refill():
                _pilot_copy(s + banks, wait=False)

        lax.fori_loop(0, strata, _pilot_step, None)

        # Pre-seed initial scan DMAs so HBM fetch overlaps with pilot radix refinement.
        for offset in range(banks):
            pl.when(offset < num_tiles)(
                lambda offset=offset: _copy_tile(ctx, jnp.int32(offset), wait=False)
            )

        target_pool = _pilot_target_pool(ctx.k, ctx.plan.capacity)
        pilot_rank = jnp.clip(
            (target_pool * sample_count) // ctx.row_len,
            1,
            jnp.minimum(sample_count, ctx.plan.capacity),
        )
        sel = radix.refine_threshold(
            sample_ref,
            sample_count,
            pilot_rank,
            radix.pivot(pilot_rank),
            shifts=(16, 8),
        )
        cutoff = _finalize_pilot_cutoff(ctx, sample_ref, sample_count, sel)
        return (*cutoff, sample_count, pilot_rank)


def _gather_tile_vals(
    ctx: _RowCtx,
    t_off,
    base,
    cnt_before,
    cnt_after,
    eq_kept,
    bound_u32,
    bound_f32,
    *,
    count_eq: bool,
):
    """Sparsely gather surviving tile scores into ``ordered`` (optionally ties)."""
    digits = ctx.radix.lane_ids
    tile_kept = jnp.where(
        cnt_after <= ctx.plan.capacity, cnt_after - cnt_before, jnp.int32(0)
    )
    is_zero_bound = bound_u32 == jnp.uint32(_POS_ZERO_ORDERED)

    def _chunk(g, eq_acc):
        off_g = g * _SC_LANES
        in_tile = (off_g + digits) < tile_kept
        safe_idx = jnp.where(in_tile, cnt_before + off_g + digits, jnp.int32(0))
        raw_ids = plsc.load_gather(ctx.candidate_ids, [safe_idx], mask=in_tile)
        local_idx = jnp.where(in_tile, raw_ids - t_off, jnp.int32(0))
        vals = plsc.load_gather(ctx.row_scores, [base + local_idx], mask=in_tile)
        plsc.store_compressed(
            ctx.ordered.at[pl.ds(cnt_before + off_g, _SC_LANES)],
            lax.bitcast_convert_type(vals, jnp.uint32),
            mask=in_tile,
        )
        if not count_eq:
            return eq_acc
        eq_mask = jnp.where(
            is_zero_bound,
            (lax.bitcast_convert_type(vals, jnp.int32) & jnp.int32(_F32_ABS_MASK))
            == jnp.int32(0),
            vals == bound_f32,
        )
        return eq_acc + plsc.all_reduce_population_count(eq_mask & in_tile)[0]

    return lax.fori_loop(0, _cdiv(tile_kept, _SC_LANES), _chunk, eq_kept)


def _scan_one_tile(
    ctx: _RowCtx,
    t_off,
    base,
    full_vecs,
    tail_len,
    cnt,
    eq_kept,
    bound_u32,
    bound_f32,
    *,
    unroll: int,
    cap_ties: bool,
    zero_bound: bool = False,
):
    """Filter one VMEM tile with a 1-store loop, optionally capping ties at ``k``."""
    digits = ctx.radix.lane_ids

    def _run_predicate(pred_fn):
        def _vec_step(off, mask, cur_cnt):
            active = pred_fn(ctx.row_scores[pl.ds(base + off, _SC_LANES)])
            if mask is not None:
                active = active & mask
            plsc.store_compressed(
                ctx.candidate_ids.at[pl.ds(cur_cnt, _SC_LANES)],
                t_off + off + digits,
                mask=active,
            )
            return cur_cnt + plsc.all_reduce_population_count(active)[0]

        return _visit_tile_vectors(
            _vec_step, full_vecs, tail_len, digits, cnt, unroll=unroll
        )

    def _gather(cnt_after, *, count_eq: bool):
        return lax.cond(
            cnt_after > cnt,
            lambda: _gather_tile_vals(
                ctx,
                t_off,
                base,
                cnt,
                cnt_after,
                eq_kept,
                bound_u32,
                bound_f32,
                count_eq=count_eq,
            ),
            lambda: eq_kept,
        )

    if not cap_ties:
        cnt_after = _run_predicate(lambda v: v >= bound_f32)
        _gather(cnt_after, count_eq=False)
        return cnt_after, eq_kept

    # Hoisting zero_bound keeps the strict compare at one op (FTZ-safe for subnormals).
    strict_pred = (
        (lambda v: lax.bitcast_convert_type(v, jnp.int32) > jnp.int32(0))
        if zero_bound
        else (lambda v: v > bound_f32)
    )
    use_strict = eq_kept >= jnp.int32(ctx.k)
    cnt_after = lax.cond(
        use_strict,
        lambda: _run_predicate(strict_pred),
        lambda: _run_predicate(lambda v: v >= bound_f32),
    )
    next_eq = lax.cond(
        use_strict,
        lambda: _gather(cnt_after, count_eq=False),
        lambda: _gather(cnt_after, count_eq=True),
    )
    return cnt_after, next_eq


def _scan_candidates(
    ctx: _RowCtx, bound_u32, bound_f32, track_ties, *, seed_ready=True
):
    """Stream HBM tiles through multi-bank scratch and filter against ``bound_f32``.

    ``track_ties`` and ``is_zero`` are hoisted to row-level branches so hot loops
    run a single compare with zero per-vector masking.
    """
    banks, key_tile = ctx.sem.shape[0], ctx.plan.key_tile
    full_tiles, tail_len, num_tiles = _row_tile_counts(ctx.row_len, key_tile)

    def _scan_stream(*, cap_ties: bool, zero_bound: bool, full_unroll: int):
        @pl.when(~seed_ready)
        def _seed():
            for offset in range(banks):
                pl.when(offset < num_tiles)(
                    lambda offset=offset: _copy_tile(ctx, jnp.int32(offset), wait=False)
                )

        def _step_tile(t_idx, state, full_vecs, tail, *, unroll: int, refill: bool):
            cnt, eq_kept = state
            _copy_tile(ctx, t_idx, wait=True)
            base = pl.multiple_of((t_idx % banks) * key_tile, _HBM_ALIGN)
            t_off = t_idx * key_tile
            next_state = lax.cond(
                cnt <= ctx.plan.capacity,
                lambda: _scan_one_tile(
                    ctx,
                    t_off,
                    base,
                    full_vecs,
                    tail,
                    cnt,
                    eq_kept,
                    bound_u32,
                    bound_f32,
                    unroll=unroll,
                    cap_ties=cap_ties,
                    zero_bound=zero_bound,
                ),
                lambda: state,
            )
            if refill:
                pl.when(t_idx + banks < num_tiles)(
                    lambda: _copy_tile(ctx, t_idx + banks, wait=False)
                )
            return next_state

        state = lax.fori_loop(
            0,
            full_tiles,
            lambda t, st: _step_tile(
                t, st, key_tile // _SC_LANES, None, unroll=full_unroll, refill=True
            ),
            (jnp.int32(0), jnp.int32(0)),
        )
        state = lax.cond(
            tail_len > 0,
            lambda: _step_tile(
                full_tiles,
                state,
                tail_len // _SC_LANES,
                tail_len,
                unroll=4,
                refill=False,
            ),
            lambda: state,
        )
        return state[0]

    is_zero = bound_u32 == jnp.uint32(_POS_ZERO_ORDERED)
    with jax.named_scope("topk_sc_candidate_scan"):
        return lax.cond(
            track_ties,
            lambda: lax.cond(
                is_zero,
                lambda: _scan_stream(cap_ties=True, zero_bound=True, full_unroll=8),
                lambda: _scan_stream(cap_ties=True, zero_bound=False, full_unroll=8),
            ),
            lambda: _scan_stream(cap_ties=False, zero_bound=False, full_unroll=16),
        )


def _refine_candidates(ctx: _RowCtx, count, sparse_all_finite):
    """Order candidate values in-VMEM and emit exact ascending Top-K survivors."""
    ordered, radix = ctx.ordered, ctx.radix

    def _zero():
        radix.clear_output(ctx.out_ids, ctx.out_vals, out_slots=ctx.plan.out_dma_width)
        return jnp.bool_(True)

    def _refine():
        with jax.named_scope("topk_sc_candidate_refine"):
            radix.clear()

            def _prep_chunk(i, mask):
                raw = lax.bitcast_convert_type(
                    ordered[pl.ds(i * _SC_LANES, _SC_LANES)], jnp.float32
                )
                bits = _ordered_bits(raw)
                ordered[pl.ds(i * _SC_LANES, _SC_LANES)] = bits
                radix.add_top_byte(bits, mask=mask)

            radix.for_chunks(count, 8, _prep_chunk)
            first_pivot = radix.pivot(jnp.int32(ctx.k))
            exact_ok = (first_pivot.total >= ctx.k) | sparse_all_finite

            def _emit_ok():
                sel = radix.refine_threshold(
                    ordered, count, jnp.int32(ctx.k), first_pivot
                )
                radix.emit(
                    ordered,
                    count,
                    sel,
                    ctx.out_ids,
                    lambda i: ctx.candidate_ids[pl.ds(i * _SC_LANES, _SC_LANES)],
                    out_vals=ctx.out_vals,
                    out_slots=ctx.plan.out_dma_width,
                    clear_k=ctx.k,
                )
                return jnp.bool_(True)

            return lax.cond(exact_ok, _emit_ok, lambda: jnp.bool_(False))

    return lax.cond(count == 0, _zero, _refine)


def _drain_seeded_tiles(ctx: _RowCtx, num_tiles):
    """Drain pre-seeded scan DMAs before returning to the fallback."""
    for offset in range(ctx.sem.shape[0]):
        pl.when(offset < num_tiles)(
            lambda offset=offset: _copy_tile(ctx, jnp.int32(offset), wait=True)
        )


def _run_wide_sampled(ctx: _RowCtx):
    """Pilot-thresholded single-pass candidate scan with exact streaming fallback."""
    half = ctx.plan.capacity // 2
    lazy_retry = (ctx.k + _SC_LANES) <= half
    # Keep samples in the upper half when k leaves room so a cnt < k retry reads
    # them untouched with zero extra VMEM.
    sample_ref = ctx.ordered.at[pl.ds(half, half)] if lazy_retry else ctx.ordered
    _, _, num_tiles = _row_tile_counts(ctx.row_len, ctx.plan.key_tile)
    bound_u32, bound_f32, pilot_ok, track_ties, sample_count, pilot_rank = _pilot_bound(
        ctx, num_tiles, sample_ref
    )

    # Single 2-step while_loop emits _scan_candidates/_refine_candidates once to
    # keep compiled SparseCore code size bounded.
    def _attempt(st):
        attempt, u32, f32, ties, _ = st
        cnt = _scan_candidates(ctx, u32, f32, ties, seed_ready=attempt == 0)
        sparse_ok = ctx.exclude_neg_inf & (u32 <= jnp.uint32(_ORDERED_FINITE_MIN))
        can_finish = (cnt <= ctx.plan.capacity) & ((cnt >= ctx.k) | sparse_ok)
        done = lax.cond(
            can_finish,
            lambda: _refine_candidates(ctx, cnt, sparse_ok),
            lambda: jnp.bool_(False),
        )
        if not lazy_retry:
            return (jnp.int32(2), u32, f32, ties, done)

        def _next_floor():
            ctx.radix.clear()
            ctx.radix.for_chunks(
                sample_count,
                8,
                lambda i, m: ctx.radix.add_top_byte(
                    lax.bitcast_convert_type(
                        sample_ref[pl.ds(i * _SC_LANES, _SC_LANES)], jnp.uint32
                    ),
                    mask=m,
                ),
            )
            retry_rank = jnp.minimum(sample_count, pilot_rank * jnp.int32(2))
            sel = ctx.radix.refine_threshold(
                sample_ref,
                sample_count,
                retry_rank,
                ctx.radix.pivot(retry_rank),
                shifts=(16, 8),
            )
            fl_u32, fl_f32, fl_ok, fl_ties = _finalize_pilot_cutoff(
                ctx, sample_ref, sample_count, sel
            )
            worth = fl_ok & (fl_u32 < u32)
            return (
                jnp.where(worth, jnp.int32(1), jnp.int32(2)),
                jnp.where(worth, fl_u32, u32),
                jnp.where(worth, fl_f32, f32),
                jnp.where(worth, fl_ties, ties),
                done,
            )

        need_retry = (~done) & (attempt == 0) & (cnt < ctx.k) & (~sparse_ok)
        return lax.cond(
            need_retry, _next_floor, lambda: (jnp.int32(2), u32, f32, ties, done)
        )

    init = (jnp.int32(0), bound_u32, bound_f32, track_ties, jnp.bool_(False))

    def _drain_and_skip():
        _drain_seeded_tiles(ctx, num_tiles)
        return init

    finished = lax.cond(
        pilot_ok,
        lambda: lax.while_loop(lambda s: (s[0] < 2) & (~s[4]), _attempt, init),
        _drain_and_skip,
    )[4]
    lax.cond(finished, lambda: None, lambda: _run_streaming_fallback(ctx))


def _select_row(ctx: _RowCtx, *, has_lengths: bool):
    """Dispatch one non-empty row to short-resident or wide-sampled selection."""
    if not ctx.plan.use_wide:
        _run_short_resident(ctx)
        return
    if not has_lengths:
        _run_wide_sampled(ctx)
        return
    lax.cond(
        ctx.row_len <= ctx.plan.capacity,
        lambda: _run_short_resident(ctx),
        lambda: _run_wide_sampled(ctx),
    )


def _make_topk_kernel(
    *,
    rows: int,
    width: int,
    k: int,
    workers: int,
    plan: _BufferPlan,
    mesh,
    has_lengths: bool,
    exclude_neg_inf: bool,
    return_values: bool,
):
    """Build the Pallas SparseCore kernel function for ``sparsecore_topk``."""
    min_eligible = _ORDERED_FINITE_MIN if exclude_neg_inf else _ORDERED_NAN
    rows_per_chunk = plan.lengths_chunk // workers

    vmem_specs = _vmem_specs(
        key_tile=plan.key_tile,
        capacity=plan.capacity,
        out_stride=plan.out_stride,
        lengths_chunk=plan.lengths_chunk,
        use_wide=plan.use_wide,
        return_values=return_values,
        has_lengths=has_lengths,
    )
    scratch_types: dict[str, Any] = {
        name: pltpu.VMEM(shape, dtype) for name, (shape, dtype) in vmem_specs.items()
    }
    scratch_types["tile_dma"] = pltpu.SemaphoreType.DMA((_DMA_BANKS,))
    scratch_types["out_id_sems"] = pltpu.SemaphoreType.DMA((2,))
    if return_values:
        scratch_types["out_val_sems"] = pltpu.SemaphoreType.DMA((2,))
    if has_lengths:
        scratch_types["len_sem"] = pltpu.SemaphoreType.DMA((1,))

    def kernel(scores_ref, lengths_refs, *out_refs):
        worker = lax.axis_index((mesh.core_axis_name, mesh.subcore_axis_name))
        out_vals_hbm, out_ids_hbm = out_refs if return_values else (None, out_refs[0])
        len_ref = lengths_refs[0] if has_lengths else None

        def body(
            row_scores,
            ordered,
            histogram,
            out_id_bufs,
            tile_dma,
            out_id_sems,
            out_val_bufs=None,
            out_val_sems=None,
            candidate_ids=None,
            lengths_vmem=None,
            len_sem=None,
        ):
            radix = _SCRadix256(histogram, min_eligible=min_eligible)

            def _transfer_out(row, slot, *, wait: bool):
                off = pl.multiple_of(slot * plan.out_stride, _HBM_ALIGN)
                pairs = [(out_id_bufs, out_ids_hbm, out_id_sems)]
                if return_values:
                    pairs.append((out_val_bufs, out_vals_hbm, out_val_sems))
                for buf, hbm_ref, sems in pairs:
                    op = pltpu.make_async_copy(
                        buf.at[pl.ds(off, plan.out_dma_width)],
                        hbm_ref.at[row],
                        sems.at[slot],
                    )
                    op.wait() if wait else op.start()

            def _get_row_len(local_idx):
                if not has_lengths:
                    return jnp.int32(width)
                in_chunk = (local_idx % rows_per_chunk) * workers + worker
                return plsc.load_gather(
                    lengths_vmem, [jnp.full((_SC_LANES,), in_chunk, jnp.int32)]
                )[0]

            def step(local_idx, prev_active):
                if has_lengths:

                    @pl.when(local_idx % rows_per_chunk == 0)
                    def _fetch_lengths():
                        assert len_ref is not None and len_sem is not None
                        start = (local_idx // rows_per_chunk) * plan.lengths_chunk
                        pltpu.async_copy(
                            len_ref.at[pl.ds(start, plan.lengths_chunk)],
                            lengths_vmem,
                            len_sem.at[0],
                        ).wait()

                row = local_idx * workers + worker

                def _run_row():
                    # Wait for the output buffer slot from two rows ago before reuse.
                    lax.cond(
                        local_idx >= 2,
                        lambda: _transfer_out(
                            (local_idx - 2) * workers + worker,
                            (local_idx - 2) & 1,
                            wait=True,
                        ),
                        lambda: None,
                    )
                    slot = local_idx & 1
                    off = pl.multiple_of(slot * plan.out_stride, _HBM_ALIGN)
                    out_ids = out_id_bufs.at[pl.ds(off, plan.out_stride)]
                    if return_values:
                        assert out_val_bufs is not None
                        out_vals = out_val_bufs.at[pl.ds(off, plan.out_stride)]
                    else:
                        out_vals = None
                    row_len = _get_row_len(local_idx)
                    ctx = _RowCtx(
                        source=scores_ref.at[row],
                        row_scores=row_scores,
                        ordered=ordered,
                        out_ids=out_ids,
                        out_vals=out_vals,
                        candidate_ids=candidate_ids,
                        radix=radix,
                        plan=plan,
                        k=k,
                        row_len=row_len,
                        sem=tile_dma,
                        exclude_neg_inf=exclude_neg_inf,
                    )
                    if has_lengths:
                        lax.cond(
                            row_len <= 0,
                            lambda: radix.clear_output(
                                out_ids, out_vals, out_slots=plan.out_dma_width
                            ),
                            lambda: _select_row(ctx, has_lengths=True),
                        )
                    else:
                        _select_row(ctx, has_lengths=False)
                    _transfer_out(row, slot, wait=False)
                    return local_idx + 1

                return lax.cond(row < rows, _run_row, lambda: prev_active)

            active_count = lax.fori_loop(0, _cdiv(rows, workers), step, jnp.int32(0))
            for back in (1, 2):

                @pl.when(active_count >= back)
                def _drain(back=back):
                    done_idx = active_count - back
                    _transfer_out(done_idx * workers + worker, done_idx & 1, wait=True)

        pl.run_scoped(body, **scratch_types)

    return kernel


@functools.partial(
    jax.jit,
    static_argnames=("k", "exclude_neg_inf", "return_values", "scheduling_group_id"),
)
def sparsecore_topk(
    scores: jax.Array,
    k: int,
    *,
    valid_lengths: jax.Array | None = None,
    exclude_neg_inf: bool = False,
    return_values: bool = False,
    scheduling_group_id: int | None = None,
):
    """Select exact Top-K survivors per row on TPU SparseCore.

    Args:
        scores: Rank-2 floating-point JAX array ``[rows, width]``.
        k: Static positive integer number of survivors per row (up to ``4096`` on v7x).
        valid_lengths: Optional rank-1 ``int32`` JAX array ``[rows]``; ``None``
            scans all columns.
        exclude_neg_inf: Exclude ``-inf`` and ``NaN``, padding unused slots with ``-1``.
        return_values: Return ``(values, indices)`` instead of ``indices`` only.
        scheduling_group_id: Optional XLA scheduling group ID tagged on output.

    Returns:
        ``int32[rows, k]`` indices in ascending column-index order (or
        ``(float32[rows, k], int32[rows, k])`` when ``return_values=True``),
        padded with ``-1`` / ``-inf``.
    """
    if scores.ndim != 2 or not jnp.issubdtype(scores.dtype, jnp.floating):
        raise ValueError("scores must be a rank-2 floating-point array")
    rows, width = scores.shape
    if not (1 <= k <= width):
        raise ValueError(f"k must be in [1, {width}], got {k}")
    if valid_lengths is not None:
        if valid_lengths.dtype != jnp.int32 or valid_lengths.size != rows:
            raise ValueError("valid_lengths must be int32 with one entry per score row")
        valid_lengths = valid_lengths.reshape((rows,))
    if not is_supported(width, k, return_values=return_values):
        raise ValueError(
            f"Unsupported shape for SparseCore Top-K: width={width}, k={k}, "
            f"return_values={return_values}"
        )
    if scores.dtype != jnp.float32:
        scores = scores.astype(jnp.float32)

    if rows == 0:
        empty_ids = jnp.empty((0, k), dtype=jnp.int32)
        if return_values:
            return jnp.empty((0, k), dtype=jnp.float32), empty_ids
        return empty_ids

    sc = _get_sc_info()
    assert sc is not None
    has_lengths = valid_lengths is not None
    workers = sc.num_cores * sc.num_subcores
    plan = _plan_buffers(width, k, return_values=return_values, workers=workers)

    if plan.padded_width != width:
        scores = jnp.pad(
            scores, ((0, 0), (0, plan.padded_width - width)), constant_values=-jnp.inf
        )

    if has_lengths:
        lengths_arg = (
            jnp.pad(
                jnp.clip(valid_lengths.astype(jnp.int32), 0, width),
                (0, _align_up(rows, plan.lengths_chunk) - rows),
                constant_values=0,
            ),
        )
    else:
        lengths_arg = ()

    mesh = plsc.VectorSubcoreMesh(
        core_axis_name="topk_core",
        subcore_axis_name="topk_subcore",
        num_cores=sc.num_cores,
        num_subcores=sc.num_subcores,
    )
    if return_values:
        out_type = (
            jax.ShapeDtypeStruct((rows, plan.out_dma_width), jnp.float32),
            jax.ShapeDtypeStruct((rows, plan.out_dma_width), jnp.int32),
        )
    else:
        out_type = jax.ShapeDtypeStruct((rows, plan.out_dma_width), jnp.int32)

    kernel = _make_topk_kernel(
        rows=rows,
        width=width,
        k=k,
        workers=workers,
        plan=plan,
        mesh=mesh,
        has_lengths=has_lengths,
        exclude_neg_inf=exclude_neg_inf,
        return_values=return_values,
    )
    out: Any = pl.kernel(
        kernel,
        mesh=mesh,
        out_type=out_type,
        # Retain TensorCore HBM tiling to avoid detile layout copies.
        compiler_params=pltpu.CompilerParams(needs_layout_passes=False),
        name="sparsecore_topk",
    )(scores, lengths_arg)
    if scheduling_group_id is not None:
        out = jax.tree.map(
            lambda x: xla_metadata.set_xla_metadata(
                x, _scheduling_group_id=scheduling_group_id
            ),
            out,
        )

    if return_values:
        return out[0][:, :k], out[1][:, :k]
    return out[:, :k]


__all__ = [
    "is_supported",
    "sparsecore_topk",
]
