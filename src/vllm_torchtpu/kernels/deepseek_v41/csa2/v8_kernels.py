# SPDX-License-Identifier: Apache-2.0
"""TPU v7x CSA2 attention kernels that run faster than the generic ``csa2`` path.

The module covers four independent pieces. Each has a ``can_use_*`` predicate so
callers can fall back to ``csa2`` for shapes the kernels do not support:

* ``gather_cos_sin_colmajor``: gathers ``cos_sin`` rows without copying the table.
* Stage 1 SparseCore gather (``gather_csa2_kv_v8``): collects the selected
  compressed KV rows. The output can be reused by later layers.
* Stage 2 decode (``attend_decode1_v8``): 48 requests with one query token each.
* Pure sliding-window attention (``attend_swa_v8``): layers with compress ratio 0.
"""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

LOG2E = float(np.log2(np.e))


def is_tpu_target() -> bool:
    """True on live TPU devices or during CPU-side TPU export (e.g. TorchTPU
    cpu_export_jax_op).
    """
    if jax.default_backend() == "tpu":
        return True
    try:
        if pltpu.get_tpu_info() is not None:
            return True
    except Exception:
        pass
    return False


def _sparse_core_geometry() -> tuple[int, int, int]:
    """Return (num_cores, num_subcores, num_lanes) for live TPU or CPU TPU export."""
    try:
        info = pltpu.get_tpu_info().sparse_core
        if info is not None:
            return int(info.num_cores), int(info.num_subcores), int(info.num_lanes)
    except Exception:
        pass
    try:
        from jax.experimental.pallas import tpu_sc as plsc

        sc_info = plsc.get_sparse_core_info()
        return int(sc_info.num_cores), int(sc_info.num_subcores), int(sc_info.num_lanes)
    except Exception:
        return 4, 8, SC_LANES


def scale_log2e(scale: float) -> float:
    return float(scale) * LOG2E


def _pad_1d_16(x: jax.Array) -> jax.Array:
    n = x.shape[0]
    pad = ((n + 15) // 16) * 16 - n
    return x if pad == 0 else jnp.pad(x, (0, pad), constant_values=0)


def _unpack_chunk_128_fp8(words_i32: jax.Array) -> jax.Array:
    """INT32 [128, 128] -> FP8 E4M3FN [128, 512] (16 u32 VREGs -> 16 fp8 VREGs).

    Invalid (~ok) rows are marked only by g_scales == -1.0; their words may be stale (SC
    prezero), so the caller masks their logits to -inf and scales P by max(g_scales, 0)
    = 0 (needs finite FP8 bytes in `words`).
    """
    u = words_i32.astype(jnp.uint32)
    b0 = lax.bitcast_convert_type(
        u.astype(jnp.uint16).astype(jnp.uint8), jnp.float8_e4m3fn
    )
    b1 = lax.bitcast_convert_type(
        (u >> jnp.uint32(8)).astype(jnp.uint16).astype(jnp.uint8), jnp.float8_e4m3fn
    )
    b2 = lax.bitcast_convert_type(
        (u >> jnp.uint32(16)).astype(jnp.uint16).astype(jnp.uint8), jnp.float8_e4m3fn
    )
    b3 = lax.bitcast_convert_type(
        (u >> jnp.uint32(24)).astype(jnp.uint16).astype(jnp.uint8), jnp.float8_e4m3fn
    )
    return jnp.concatenate((b0, b1, b2, b3), axis=1)


# Stage 1 SparseCore gather configuration. Every worker keeps SC_SLOTS slots of
# SC_STREAMS concurrent 16-lane indirect streams in flight. The words buffer is
# zeroed once in the prologue and never cleared again, so invalid rows may hold
# stale (finite) words; only ``scales == -1.0`` marks them. DMA semaphores per
# subcore must satisfy slots + 2 * slots * streams <= 64.
SC_SLOTS = 4
SC_STREAMS = 4
SC_LANES = 16
SC_STEP_ROWS = SC_STREAMS * SC_LANES  # 64 rows per step
SC_FULL_UNROLL_STEPS = 9
SC_MAX_DMA_SEMS = 64
SC_SPMEM_MIN_TOKENS = 1024
SC_SPMEM_MAX_BYTES = 256 * 1024
# Flattened main page table (or per-worker slice) held in each subcore's VMEM (128 KiB).
SC_MP_MAX_ENTRIES = 32768


def _normalize_main_banks(words, scales):
    """Validate the main KV banks and return ``(two_bank, words_lo, words_hi, scales_lo,
    scales_hi)``.

    ``words`` and ``scales`` must both be single arrays or both be 2-tuples. Each scale
    bank is flattened to 1D and must have as many rows as the matching word bank. For a
    single bank the ``*_hi`` entries are ``None``.
    """
    words_is_tuple = isinstance(words, (tuple, list))
    scales_is_tuple = isinstance(scales, (tuple, list))
    if words_is_tuple != scales_is_tuple:
        raise ValueError(
            "words and scales must both be single arrays or both be 2-tuples"
        )
    if not words_is_tuple:
        scales_lo = scales.reshape(-1)
        if words.shape[0] != scales_lo.shape[0]:
            raise ValueError(
                f"words rows {words.shape[0]} != scales rows {scales_lo.shape[0]}"
            )
        return False, words, None, scales_lo, None
    if len(words) != 2 or len(scales) != 2:
        raise ValueError(
            "two-bank words and scales must be 2-tuples, "
            f"got lengths {len(words)} and {len(scales)}"
        )
    words_lo, words_hi = words
    scales_lo, scales_hi = (x.reshape(-1) for x in scales)
    if (
        words_lo.shape[0] != scales_lo.shape[0]
        or words_hi.shape[0] != scales_hi.shape[0]
    ):
        raise ValueError(
            "bank row counts differ: "
            f"words ({words_lo.shape[0]}, {words_hi.shape[0]}) vs "
            f"scales ({scales_lo.shape[0]}, {scales_hi.shape[0]})"
        )
    return True, words_lo, words_hi, scales_lo, scales_hi


def _sc_scales_mode(n_tokens: int, scales) -> str:
    """Scales are staged in subcore memory for large gathers, else read per row from
    HBM.

    Two-bank scales (a tuple) are always read per row from HBM.
    """
    if isinstance(scales, (tuple, list)):
        return "hbm"
    nbytes = int(scales.size) * scales.dtype.itemsize
    return (
        "spmem"
        if (n_tokens >= SC_SPMEM_MIN_TOKENS and nbytes <= SC_SPMEM_MAX_BYTES)
        else "hbm"
    )


def _sc_tok_unit() -> int:
    """Token multiple making ``tokens * 512`` divisible by workers * SC_STEP_ROWS."""
    num_cores, num_subcores, _ = _sparse_core_geometry()
    workers = num_cores * num_subcores
    return max(4, math.lcm(workers * SC_STEP_ROWS, 512) // 512)


def _sc_mp_window(T: int, B: int, C_m: int) -> tuple[bool, int]:
    """Return ``(sliced, mp_win_len)``: the page-table entries each subcore keeps in
    VMEM.

    Small tables are staged whole. Larger multi-request tables are sliced per worker:
    worker w only touches the tokens of its row range, i.e. at most ``win_reqs``
    consecutive requests (request ids are non-decreasing in the token index), so it
    stages ``win_reqs * C_m`` entries starting at a 16-aligned offset (+16 slack when
    ``C_m`` is not a multiple of 16).
    """
    mp_full = ((B * C_m + 15) // 16) * 16
    if mp_full <= SC_MP_MAX_ENTRIES or B <= 1:
        return False, mp_full
    num_cores, num_subcores, _ = _sparse_core_geometry()
    workers = num_cores * num_subcores
    unit = _sc_tok_unit()
    t_pad = -(-T // unit) * unit
    rows_per_worker = (t_pad * 512) // workers
    max_toks = (
        rows_per_worker // 512
        if rows_per_worker % 512 == 0
        else rows_per_worker // 512 + 2
    )
    win_reqs = min(B, max_toks)
    win = win_reqs * C_m if C_m % 16 == 0 else ((win_reqs * C_m + 15) // 16 + 1) * 16
    if win >= mp_full:
        return False, mp_full
    return True, win


def _sc_worker_mp_off(
    rb_pad: jax.Array, t_pad: int, mp_len: int, mp_win_len: int
) -> jax.Array:
    """int32 [workers padded to 16]: 16-aligned start of each worker's table slice."""
    num_cores, num_subcores, _ = _sparse_core_geometry()
    workers = num_cores * num_subcores
    rows_per_worker = (t_pad * 512) // workers
    tok_first = (jnp.arange(workers, dtype=jnp.int32) * jnp.int32(rows_per_worker)) >> 9
    r_lo = rb_pad[tok_first]
    off = jnp.clip((r_lo // 16) * 16, jnp.int32(0), jnp.int32(mp_len - mp_win_len))
    return _pad_1d_16(off.astype(jnp.int32))


def _stage1_sc_gather_generic(
    words: jax.Array | tuple[jax.Array, jax.Array],
    scales: jax.Array | tuple[jax.Array, jax.Array],
    mp_flat_pad: jax.Array,
    sel_flat: jax.Array,
    tok_lim_pad: jax.Array,
    tok_rb_pad: jax.Array | None,
    worker_mp_off: jax.Array | None,
    R: int,
    C_m: int,
    B: int,
    *,
    n_tok_pad: int,
    scales_mode: str = "hbm",
    mp_win_len: int | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Stage 1 SparseCore gather of ``n_tok_pad`` tokens x 512 selected rows.

    Per step each subcore resolves 64 logical row ids to physical records (in-kernel
    page-table lookup), then gathers words and scales with indirect DMAs through a
    4-slot x 4-stream ring. Rows that are out of range keep the ``-1.0`` scale sentinel
    and are never read from HBM. ``scales_mode`` "spmem" stages the whole scale vector
    in subcore memory; "hbm" gathers it per row. ``words`` and ``scales`` may each be a
    2-tuple ``(lo, hi)`` of banks: record ids below ``lo.shape[0]`` read from ``lo`` and
    the rest from ``hi`` at ``record - lo.shape[0]``. Two-bank gathers always use "hbm"
    scales, and both banks share one read semaphore per (slot, stream). Returns words
    ``[M, 128]`` int32 and scales ``[M]`` float32 with M = n_tok_pad * 512.
    ``n_tok_pad`` must make M divisible by workers * SC_STEP_ROWS. When
    ``worker_mp_off`` is given, each worker stages only ``mp_flat_pad[off : off +
    mp_win_len]`` (``off = worker_mp_off[wid]``) and the in-kernel page lookup is
    relative to it.

    """
    from jax.experimental.pallas import tpu_sc as plsc

    assert scales_mode in ("hbm", "spmem"), scales_mode
    two_bank, words_lo, words_hi, scales_lo, scales_hi = _normalize_main_banks(
        words, scales
    )
    spmem = scales_mode == "spmem"
    assert not (two_bank and spmem), "two-bank gathers read scales from HBM"
    num_cores, num_subcores, lanes = _sparse_core_geometry()
    assert lanes == SC_LANES, lanes
    workers = num_cores * num_subcores
    streams, slots, step_rows = SC_STREAMS, SC_SLOTS, SC_STEP_ROWS
    assert slots >= 2 and 512 % step_rows == 0
    assert slots + 2 * slots * streams <= SC_MAX_DMA_SEMS
    W = 512
    M = n_tok_pad * W
    rows_per_worker = M // workers
    steps = rows_per_worker // step_rows
    assert steps >= 1 and steps * step_rows * workers == M, (M, workers)
    assert R > 0 and (R & (R - 1)) == 0, f"R must be power of 2, got {R}"
    r_shift = R.bit_length() - 1
    r_mask = R - 1
    max_pg = C_m - 1
    multi = B > 1
    if spmem:
        scales_lo = _pad_1d_16(scales_lo)
    n_sc = scales_lo.shape[0]
    mp_len = mp_flat_pad.shape[0]
    sliced = worker_mp_off is not None
    mp_vmem_len = mp_win_len if sliced else mp_len
    assert mp_vmem_len is not None and mp_vmem_len <= mp_len
    lim_len = tok_lim_pad.shape[0]
    total_recs = words_lo.shape[0] + (0 if words_hi is None else words_hi.shape[0])

    inputs = [words_lo, scales_lo]
    if two_bank:
        inputs += [words_hi, scales_hi]
    inputs += [mp_flat_pad, sel_flat, tok_lim_pad]
    if multi:
        assert tok_rb_pad is not None
        inputs.append(tok_rb_pad)
    if sliced:
        assert multi
        inputs.append(worker_mp_off)

    def sc_kernel(*refs):
        it = iter(refs)
        words_hbm, scales_hbm = next(it), next(it)
        words_hi_hbm, scales_hi_hbm = (next(it), next(it)) if two_bank else (None, None)
        mp_hbm, sel_hbm, lim_hbm = (next(it) for _ in range(3))
        rb_hbm = next(it) if multi else None
        off_hbm = next(it) if sliced else None
        out_w_hbm, out_s_hbm = next(it), next(it)
        mp_vmem, lim_vmem = next(it), next(it)
        rb_vmem = next(it) if multi else None
        off_vmem = next(it) if sliced else None
        sc_vmem = next(it) if spmem else None
        sel_vmem, rec_vmem = next(it), next(it)
        rec_hi_vmem = next(it) if two_bank else None
        w_vmem, s_vmem = next(it), next(it)
        sem_sel, read_sem, write_sem = next(it), next(it), next(it)

        wid = lax.axis_index("core") * num_subcores + lax.axis_index("subcore")
        base_row = wid * rows_per_worker
        zero_i32 = jnp.int32(0)
        neg1_i32 = jnp.int32(-1)
        nine_i32 = jnp.int32(9)
        max_pg_i32 = jnp.int32(max_pg)
        total_recs_i32 = jnp.int32(total_recs)
        mp_vmem_max_i32 = jnp.int32(mp_vmem_len - 1)
        split_i32 = jnp.int32(words_lo.shape[0]) if two_bank else None
        shift_v = jnp.full((lanes,), r_shift, dtype=jnp.int32)
        mask_v = jnp.full((lanes,), r_mask, dtype=jnp.int32)

        if sliced:
            pltpu.sync_copy(off_hbm, off_vmem)
            mp_off = pl.multiple_of(
                plsc.load_gather(off_vmem, [jnp.full((lanes,), wid, jnp.int32)])[0], 16
            )
            pltpu.sync_copy(mp_hbm.at[pl.ds(mp_off, mp_vmem_len)], mp_vmem)
        else:
            mp_off = None
            pltpu.sync_copy(mp_hbm, mp_vmem)
        pltpu.sync_copy(lim_hbm, lim_vmem)
        if multi:
            pltpu.sync_copy(rb_hbm, rb_vmem)
        if spmem:
            pltpu.sync_copy(scales_hbm, sc_vmem)
        for sl in range(slots):
            for s in range(streams):
                w_vmem[sl, s] = jnp.zeros((lanes, 128), dtype=jnp.int32)

        def row_off(i):
            return base_row + i * step_rows

        def meta_copy(i, slot: int):
            return pltpu.make_async_copy(
                sel_hbm.at[pl.ds(row_off(i), step_rows)],
                sel_vmem.at[slot],
                sem_sel.at[slot],
            )

        def resolve(i, slot: int):
            meta_copy(i, slot).wait()
            tok = lax.shift_right_logical(row_off(i), nine_i32)
            tok_16 = jnp.zeros((lanes,), dtype=jnp.int32) + tok
            lim_16 = plsc.load_gather(lim_vmem, [tok_16])
            rb_16 = plsc.load_gather(rb_vmem, [tok_16]) if multi else None
            if sliced:
                assert rb_16 is not None and mp_off is not None
                rb_16 = rb_16 - mp_off
            for s in range(streams):
                sel_k = sel_vmem[slot, pl.ds(s * lanes, lanes)]
                ok_k = (sel_k >= zero_i32) & (sel_k < lim_16)
                sel_safe = jnp.where(ok_k, sel_k, zero_i32)
                pg_idx = jnp.minimum(
                    lax.shift_right_logical(sel_safe, shift_v), max_pg_i32
                )
                rem = lax.bitwise_and(sel_safe, mask_v)
                fpg_raw = rb_16 + pg_idx if multi else pg_idx
                # Clamp so the VMEM gather is in bounds even on partial batches.
                fpg = jnp.clip(fpg_raw, zero_i32, mp_vmem_max_i32)
                pg_id = plsc.load_gather(mp_vmem, [fpg])
                rec_raw = lax.shift_left(pg_id, shift_v) + rem
                valid = (
                    ok_k
                    & (pg_id >= zero_i32)
                    & (rec_raw >= zero_i32)
                    & (rec_raw < total_recs_i32)
                )
                if sliced:
                    in_win = (fpg_raw >= zero_i32) & (fpg_raw <= mp_vmem_max_i32)
                    valid = valid & in_win
                if two_bank:
                    assert rec_hi_vmem is not None
                    rec_vmem[slot, s] = jnp.where(
                        valid & (rec_raw < split_i32), rec_raw, neg1_i32
                    )
                    rec_hi_vmem[slot, s] = jnp.where(
                        valid & (rec_raw >= split_i32), rec_raw - split_i32, neg1_i32
                    )
                else:
                    rec_vmem[slot, s] = jnp.where(valid, rec_raw, neg1_i32)
                    if spmem:
                        sv = plsc.load_gather(
                            sc_vmem, [jnp.maximum(rec_vmem[slot, s], zero_i32)]
                        )
                        s_vmem[slot, s] = jnp.where(valid, sv, jnp.float32(-1.0))

        def gather_copies(slot: int, s: int):
            idx_lo = plsc.Indices(rec_vmem.at[slot, s], ignored_value=-1)
            cps = [
                pltpu.make_async_copy(
                    words_hbm.at[idx_lo], w_vmem.at[slot, s], read_sem.at[slot, s]
                )
            ]
            if not spmem:
                cps.append(
                    pltpu.make_async_copy(
                        scales_hbm.at[idx_lo], s_vmem.at[slot, s], read_sem.at[slot, s]
                    )
                )
            if two_bank:
                assert words_hi_hbm is not None and scales_hi_hbm is not None
                assert rec_hi_vmem is not None
                idx_hi = plsc.Indices(rec_hi_vmem.at[slot, s], ignored_value=-1)
                cps.append(
                    pltpu.make_async_copy(
                        words_hi_hbm.at[idx_hi],
                        w_vmem.at[slot, s],
                        read_sem.at[slot, s],
                    )
                )
                cps.append(
                    pltpu.make_async_copy(
                        scales_hi_hbm.at[idx_hi],
                        s_vmem.at[slot, s],
                        read_sem.at[slot, s],
                    )
                )
            return cps

        def start_gather(slot: int):
            for s in range(streams):
                if not spmem:
                    s_vmem[slot, s] = jnp.full((lanes,), -1.0, dtype=jnp.float32)
                for c in gather_copies(slot, s):
                    c.start()

        def store_copies(i, slot: int, s: int):
            off = row_off(i) + s * lanes
            return (
                pltpu.make_async_copy(
                    w_vmem.at[slot, s],
                    out_w_hbm.at[pl.ds(off, lanes)],
                    write_sem.at[slot, s],
                ),
                pltpu.make_async_copy(
                    s_vmem.at[slot, s],
                    out_s_hbm.at[pl.ds(off, lanes)],
                    write_sem.at[slot, s],
                ),
            )

        def step(i, slot: int, *, wait_prev: bool, do_g: bool, do_m: bool):
            nxtg = (slot + slots - 1) % slots
            for s in range(streams):
                for c in gather_copies(slot, s):
                    c.wait()
                for c in store_copies(i, slot, s):
                    c.start()
            if wait_prev:
                for s in range(streams):
                    for c in store_copies(i - 1, nxtg, s):
                        c.wait()
            if do_g:
                resolve(i + slots - 1, nxtg)
                start_gather(nxtg)
            if do_m:
                meta_copy(i + slots, slot).start()

        for j in range(min(slots, steps)):
            meta_copy(j, j).start()
        for j in range(min(slots - 1, steps)):
            resolve(j, j)
            start_gather(j)

        def static_step(i: int):
            step(
                i,
                i % slots,
                wait_prev=i >= 1,
                do_g=i + slots - 1 < steps,
                do_m=i + slots < steps,
            )

        if steps <= SC_FULL_UNROLL_STEPS:
            for i in range(steps):
                static_step(i)
        else:
            static_step(0)
            n_groups = (steps - 1 - slots) // slots

            def group(g, _):
                i0 = 1 + g * slots
                for k in range(slots):
                    step(i0 + k, (1 + k) % slots, wait_prev=True, do_g=True, do_m=True)
                return None

            lax.fori_loop(0, n_groups, group, None)
            for i in range(1 + slots * n_groups, steps):
                static_step(i)

        last = steps - 1
        for s in range(streams):
            for c in store_copies(last, last % slots, s):
                c.wait()

    scratch = [pltpu.VMEM((mp_vmem_len,), jnp.int32), pltpu.VMEM((lim_len,), jnp.int32)]
    if multi:
        assert tok_rb_pad is not None
        scratch.append(pltpu.VMEM((tok_rb_pad.shape[0],), jnp.int32))
    if sliced:
        assert worker_mp_off is not None
        scratch.append(pltpu.VMEM((worker_mp_off.shape[0],), jnp.int32))
    if spmem:
        scratch.append(pltpu.VMEM((n_sc,), jnp.float32))
    scratch += [
        pltpu.VMEM((slots, step_rows), jnp.int32),
        pltpu.VMEM((slots, streams, lanes), jnp.int32),
    ]
    if two_bank:
        scratch.append(pltpu.VMEM((slots, streams, lanes), jnp.int32))
    scratch += [
        pltpu.VMEM((slots, streams, lanes, 128), jnp.int32),
        pltpu.VMEM((slots, streams, lanes), jnp.float32),
        pltpu.SemaphoreType.DMA((slots,)),
        pltpu.SemaphoreType.DMA((slots, streams)),
        pltpu.SemaphoreType.DMA((slots, streams)),
    ]
    mesh = plsc.VectorSubcoreMesh(
        num_cores=num_cores,
        num_subcores=num_subcores,
        core_axis_name="core",
        subcore_axis_name="subcore",
    )
    return pl.kernel(
        sc_kernel,
        out_type=(
            jax.ShapeDtypeStruct((M, 128), jnp.int32),
            jax.ShapeDtypeStruct((M,), jnp.float32),
        ),
        mesh=mesh,
        scratch_types=tuple(scratch),
        compiler_params=pltpu.CompilerParams(
            use_tc_tiling_on_sc=False,
            needs_layout_passes=True,
            disable_bounds_checks=True,
        ),
        name=(
            f"csa2_sc_gather_{'2b_' if two_bank else ''}"
            f"{scales_mode}{'_mpslice' if sliced else ''}_b{B}_m{M}"
        ),
    )(*inputs)


def _stage1_prep(
    query_start_loc,
    positions,
    compress_ratio: int | None,
    selected,
    main_pages,
    t_pad: int,
):
    """Per-call Stage 1 metadata (one small fused XLA op).

    Returns (sel_flat, mp_flat_pad, lim_pad, rb_pad, tok_lim, req): tok_lim[t] = (pos +
    1) // ratio for live tokens (t < qsl[B]) else 0 (INT32_MAX for live tokens when
    ``compress_ratio`` is None or <= 0); req[t] is the request of token t (None when B
    == 1); rb_pad = req * C_m. ``sel_flat`` is padded with -1 to ``t_pad`` tokens; all
    1D vectors are padded to a multiple of 16.

    """
    T = selected.shape[0]
    B, C_m = main_pages.shape
    pad = t_pad - T
    t_idx = jnp.arange(T, dtype=jnp.int32)
    qsl = query_start_loc.astype(jnp.int32)
    if compress_ratio is not None and compress_ratio > 0:
        tok_lim = jnp.where(
            t_idx < qsl[-1],
            (positions + jnp.int32(1)) // jnp.int32(compress_ratio),
            jnp.int32(0),
        )
    else:
        # Physical records: any non-negative id of a live token is valid
        # (prepare_main_records contract).
        tok_lim = jnp.where(t_idx < qsl[-1], jnp.int32(0x7FFFFFFF), jnp.int32(0))
    req = None
    if B > 1:
        req = jnp.sum(t_idx[:, None] >= qsl[None, 1:B], axis=1, dtype=jnp.int32)
        # Inactive pad tokens (t >= qsl[-1]) keep the last live request's row base
        # instead of jumping to B - 1, so a worker's table slice never has to span the
        # gap on partial / drain batches.
        live = qsl[-1]
        last_req = jnp.where(
            live > jnp.int32(0),
            req[jnp.clip(live - jnp.int32(1), 0, T - 1)],
            jnp.int32(0),
        )
        req = jnp.where(t_idx < live, req, last_req)
    sel = (
        selected
        if pad == 0
        else jnp.pad(selected, ((0, pad), (0, 0)), constant_values=-1)
    )
    lim = tok_lim if pad == 0 else jnp.pad(tok_lim, (0, pad), constant_values=0)
    rb = None
    if req is not None:
        rb = req * jnp.int32(C_m)
        # Edge padding keeps rb non-decreasing over [0, t_pad), which the per-worker
        # window relies on.
        rb = rb if pad == 0 else jnp.pad(rb, (0, pad), mode="edge")
    return (
        sel.reshape((-1,)),
        _pad_1d_16(main_pages.reshape((B * C_m,))),
        _pad_1d_16(lim),
        None if rb is None else _pad_1d_16(rb),
        tok_lim,
        req,
    )


# =============================================================================
# Helpers shared by the TensorCore kernels. Token t belongs to request
# req(t) = clip(#{j < B : qsl[j] <= t} - 1, 0, B - 1) and is active iff t < qsl[B]. Its
# SWA window
# [max(pos - 127, 0, min_vis), pos] lies in the 4 logical pages lp0 .. lp0 + 3 with
# lp0 = max(pos - 127, 0) // 64. Logical page l of request r is physical page
# swa_meta[r, 2 + clip(l - swa_meta[r, 0] // 64, 0, cols - 3)], looked up in-kernel from
# the
# flattened swa_meta (an SMEM input).
# =============================================================================

FIXED_MAX_SWA_COLS = 512  # flattened swa_meta 48 x 512 x 4 B = 96 KiB of SMEM
FIXED_TILE_TABLE = 304  # >= T = 288: at worst one dynamic tile per token
FIXED_LP0_LEN = 64  # SMEM lp0 [B] scratch (B = 48), padded
SINK_ROWS = 64  # sink * log2e broadcast rows (H = 64)


def _sra6(x):
    """floor(x / 64) for an int32 scalar (arithmetic shift: also floors negative x)."""
    return lax.shift_right_arithmetic(x, jnp.int32(6))


def _swa_page_ids(swa_ref, cols: int, r, lp0):
    """(SMEM row base of request r in the flattened swa_meta, physical ids of logical
    pages lp0 .. lp0 + 3).
    """
    base = r * jnp.int32(cols)
    if cols < 3:  # no page column: every window is empty, any page will do
        return base, (jnp.int32(0),) * 4
    req_fp = lax.shift_right_arithmetic(swa_ref[base], jnp.int32(6))
    pids = tuple(
        swa_ref[base + 2 + jnp.clip(lp0 + jnp.int32(i) - req_fp, 0, cols - 3)]
        for i in range(4)
    )
    return base, pids


def _block_lp0_prologue(pos_ref, al, r, nq: int):
    """lp0 of block r = tokens [r*nq, (r+1)*nq) (the minimum window start of the live
    tokens).
    """
    z = jnp.int32(0)
    min_lo, any_live = jnp.int32(1 << 30), jnp.bool_(False)
    for i in range(nq):
        t = r * nq + i
        live = t < al
        lo = jnp.maximum(pos_ref[t] - jnp.int32(127), z)
        min_lo = jnp.where(live, jnp.minimum(min_lo, lo), min_lo)
        any_live = any_live | live
    return jnp.where(any_live, lax.shift_right_arithmetic(min_lo, jnp.int32(6)), z)


def _fixed_zero_prep(qsl_ref, pos_ref, lp0_ref, sink_ref, sink_vmem, B: int, nq: int):
    """Build the per-block first SWA page and the scaled sink table in-kernel.

    lp0_ref[r] = first SWA page of block r; returns is_fast = uniform qsl (qsl ==
    min(arange(B+1) * nq, qsl[B]), 0 <= qsl[B] <= T) and every block's active windows
    inside [lp0*64, lp0*64 + 256). sink_vmem[h, :] = sink[h] * log2(e): 8 sublane-select
    vectors per 8-row block, one store per block (no row loop, no VMEM->VMEM copy).
    """
    T = B * nq
    z = jnp.int32(0)
    al = qsl_ref[B]

    def blk(r, all_fits):
        min_lo, max_p, any_live = jnp.int32(1 << 30), jnp.int32(-1), jnp.bool_(False)
        for i in range(nq):
            t = r * nq + i
            p = pos_ref[t]
            live = t < al
            lo = jnp.maximum(p - jnp.int32(127), z)
            min_lo = jnp.where(live, jnp.minimum(min_lo, lo), min_lo)
            max_p = jnp.where(live, jnp.maximum(max_p, p), max_p)
            any_live = any_live | live
        lp0 = jnp.where(any_live, lax.shift_right_arithmetic(min_lo, jnp.int32(6)), z)
        lp0_ref[r] = lp0
        fits = jnp.logical_not(any_live) | (
            max_p < lax.shift_left(lp0, jnp.int32(6)) + jnp.int32(256)
        )
        return all_fits & fits

    all_fits = lax.fori_loop(0, B, blk, jnp.bool_(True))

    def uni(i, ok):
        return ok & (qsl_ref[i] == jnp.minimum(i * jnp.int32(nq), al))

    uniform = lax.fori_loop(0, B + 1, uni, (al >= z) & (al <= jnp.int32(T)))
    rows8 = lax.broadcasted_iota(jnp.int32, (8, 128), 0)
    l2e = jnp.full((8, 128), LOG2E, jnp.float32)
    for k in range(sink_vmem.shape[0] // 8):
        v = jnp.zeros((8, 128), jnp.float32)
        for i in range(8):
            v = jnp.where(rows8 == i, sink_ref[8 * k + i], v)
        sink_vmem[pl.ds(8 * k, 8), :] = v * l2e
    return uniform & all_fits


def _sink_zero_prep(sink_ref, sink_vmem):
    """sink_vmem[h, :] = sink[h] * log2(e) (decode1 / prefill; same vector build as
    _fixed_zero_prep).
    """
    rows8 = lax.broadcasted_iota(jnp.int32, (8, 128), 0)
    l2e = jnp.full((8, 128), LOG2E, jnp.float32)
    for k in range(sink_vmem.shape[0] // 8):
        v = jnp.zeros((8, 128), jnp.float32)
        for i in range(8):
            v = jnp.where(rows8 == i, sink_ref[8 * k + i], v)
        sink_vmem[pl.ds(8 * k, 8), :] = v * l2e


def _rope_cs_8(x64):
    """(8, 64) f32 cos_sin rows [c0..c31, s0..s31] -> (cos, sin) (8, 128) f32 in the
    inverse-RoPE layout: lanes < 64 identity (cos 1, sin 0); lane 64 + 2j + e: cos c_j,
    sin (+s_j if e == 0 else -s_j) (inverse RoPE). Called once per request / 8-token
    block.
    """
    lane = lax.broadcasted_iota(jnp.int32, (8, 128), 1)
    hi = lane >= jnp.int32(64)
    j = lax.shift_right_logical(
        jnp.maximum(lane - jnp.int32(64), jnp.int32(0)), jnp.int32(1)
    )
    idx_c = jnp.where(hi, j, jnp.int32(0)).astype(jnp.uint32)
    idx_s = jnp.where(hi, jnp.int32(32) + j, jnp.int32(32)).astype(jnp.uint32)
    neg = hi & (lax.bitwise_and(lane - jnp.int32(64), jnp.int32(1)) == jnp.int32(1))
    x128 = jnp.concatenate((x64, x64), axis=1)
    c = jnp.take_along_axis(x128, idx_c, axis=1, mode="promise_in_bounds")
    s = jnp.take_along_axis(x128, idx_s, axis=1, mode="promise_in_bounds")
    cos128 = jnp.where(hi, c, jnp.float32(1.0))
    sin128 = jnp.where(hi, jnp.where(neg, -s, s), jnp.float32(0.0))
    return cos128, sin128


def _build_tile_table(
    qsl_ref,
    pos_ref,
    num_reqs: int,
    active_limit,
    tile_req,
    tile_start,
    tile_len,
    tile_fp0,
    *,
    bq: int,
    tok_lo,
    tok_hi,
):
    """Split each active request's tokens in [tok_lo, tok_hi) into single-owner tiles of
    <= bq consecutive tokens whose SWA windows all fit in [fp0*64, fp0*64 + 256).
    Returns tile count nt.

    """
    zero = jnp.int32(0)
    bq_i32 = jnp.int32(bq)

    def req_body(r, carry):
        nt, cur = carry
        e = jnp.where(
            r == num_reqs - 1, active_limit, jnp.clip(qsl_ref[r + 1], cur, active_limit)
        )

        def tok_body(t, c):
            nt, ts, tl, mlo, mp = c
            p = pos_ref[t]
            lo = jnp.maximum(p - jnp.int32(127), zero)
            nmlo = jnp.minimum(mlo, lo)
            nmp = jnp.maximum(mp, p)
            fits = nmp < lax.shift_left(_sra6(nmlo), jnp.int32(6)) + jnp.int32(256)
            new = (tl == zero) | (tl >= bq_i32) | jnp.logical_not(fits)
            nt = jnp.where(new, nt + 1, nt)
            ts = jnp.where(new, t, ts)
            tl = jnp.where(new, jnp.int32(1), tl + 1)
            mlo = jnp.where(new, lo, nmlo)
            mp = jnp.where(new, p, nmp)
            i = nt - 1
            tile_req[i] = r
            tile_start[i] = ts
            tile_len[i] = tl
            tile_fp0[i] = _sra6(mlo)
            return nt, ts, tl, mlo, mp

        lo = jnp.maximum(cur, tok_lo)
        hi = jnp.maximum(jnp.minimum(e, tok_hi), lo)
        nt, _, _, _, _ = lax.fori_loop(lo, hi, tok_body, (nt, lo, zero, zero, zero))
        return nt, e

    nt, _ = lax.fori_loop(0, num_reqs, req_body, (zero, zero))
    return nt


def _dyn_tile_dma(op: str, swa_copies, row_copies):
    """start / wait the DMAs of one dynamic tile: SWA pages unconditionally, row t only
    if its condition holds (identical conditions on start and wait keep every semaphore
    balanced).
    """
    for c in swa_copies:
        getattr(c, op)()
    for cond, cps in row_copies:

        @pl.when(cond)
        def _(cps=cps):
            for c in cps:
                getattr(c, op)()


def _dyn_tile_loop(nt, in_dma, out_dma, compute, static_copies):
    """Tiles 0 .. nt-1 of the general path. Tile i uses input / output slot i % 2:
    inputs of tile i+1 are fetched while tile i computes, the output of tile i is
    written back while tile i+1 computes.
    """

    @pl.when(nt > 0)
    def _():
        _dyn_tile_dma("start", *in_dma(jnp.int32(0), 0))

    for c in static_copies:
        c.wait()

    def step(i, s: int):
        @pl.when(i < nt)
        def _():
            _dyn_tile_dma("wait", *in_dma(i, s))

            @pl.when(i + 1 < nt)
            def _():
                _dyn_tile_dma("start", *in_dma(i + 1, 1 - s))

            @pl.when(i >= 2)
            def _():
                _dyn_tile_dma("wait", *out_dma(i - 2, s))

            compute(i, s)
            _dyn_tile_dma("start", *out_dma(i, s))

    def pair(k, _):
        step(2 * k, 0)
        step(2 * k + 1, 1)
        return None

    lax.fori_loop(0, (nt + 1) // 2, pair, None)
    for d in (2, 1):
        for s in (0, 1):

            @pl.when((nt >= d) & (jnp.bitwise_and(nt - d, jnp.int32(1)) == s))
            def _(d=d, s=s):
                _dyn_tile_dma("wait", *out_dma(nt - d, s))


def _zero_out_tail(out_ref, zero_buf, sem, lo, hi, depth: int = 8):
    """out_ref[lo .. hi-1] = 0 by row DMAs from a zeroed (>= 1, 64, 512) VMEM buffer, <=
    depth in flight.
    """
    hi = jnp.int32(hi) if isinstance(hi, int) else hi

    @pl.when(lo < hi)
    def _():
        zero_buf[...] = jnp.zeros(zero_buf.shape, zero_buf.dtype)

        def cp(row):
            return pltpu.make_async_copy(
                zero_buf.at[pl.ds(0, 1)], out_ref.at[pl.ds(row, 1)], sem
            )

        def body(row, _):
            cp(row).start()

            @pl.when(row - lo >= depth)
            def _():
                cp(row - depth).wait()

            return None

        lax.fori_loop(lo, hi, body, None)
        lax.fori_loop(
            jnp.maximum(hi - depth, lo), hi, lambda row, _: cp(row).wait(), None
        )


# =============================================================================
# Softmax in the log2 domain. Main logits are scaled by the clamped per-row scale
# max(scale, 0); rows whose scale is negative (-1.0 sentinel) are masked to -inf.
# =============================================================================


def _softmax_rows_combined(
    sm, ss, sink_h, sc_l2e_raw, valid_s8, scale_log2e_val: float
):
    """sm (R, 512) raw main logits, ss (R, 256) raw SWA logits, sink_h (R, 128) sink *
    log2e, sc_l2e_raw (1, 512), valid_s8 (8, 256) SWA key mask; R a multiple of 8.
    Returns bf16 (p_main * main scale, p_swa).
    """
    rows = sm.shape[0]
    neg_inf = jnp.float32(-jnp.inf)
    sc_l2e_clean = jnp.maximum(sc_l2e_raw, jnp.float32(0.0))
    sm = jnp.where(sc_l2e_raw >= jnp.float32(0.0), sm * sc_l2e_clean, neg_inf)
    valid_s = valid_s8 if rows == 8 else jnp.tile(valid_s8, (rows // 8, 1))
    ss = jnp.where(valid_s, ss * jnp.float32(scale_log2e_val), neg_inf)
    m_m = jnp.broadcast_to(jnp.max(sm, axis=1, keepdims=True), (rows, 128))
    m_s = jnp.broadcast_to(jnp.max(ss, axis=1, keepdims=True), (rows, 128))
    m_128 = jnp.maximum(jnp.maximum(m_m, m_s), sink_h)
    e_m = jnp.exp2(sm - jnp.concatenate((m_128, m_128, m_128, m_128), axis=1))
    e_s = jnp.exp2(ss - jnp.concatenate((m_128, m_128), axis=1))
    e_k = jnp.exp2(sink_h - m_128)
    inv_l = jnp.float32(1.0) / (
        jnp.broadcast_to(jnp.sum(e_m, axis=1, keepdims=True), (rows, 128))
        + jnp.broadcast_to(jnp.sum(e_s, axis=1, keepdims=True), (rows, 128))
        + e_k
    )
    inv_l_main = inv_l * jnp.float32(1.0 / scale_log2e_val)
    p_main = e_m * (
        jnp.concatenate((inv_l_main, inv_l_main, inv_l_main, inv_l_main), axis=1)
        * sc_l2e_clean
    )
    p_swa = e_s * jnp.concatenate((inv_l, inv_l), axis=1)
    return p_main.astype(jnp.bfloat16), p_swa.astype(jnp.bfloat16)


def _softmax_rows_swa_only(ss, sink_h, valid_s8, scale_log2e_val: float):
    rows = ss.shape[0]
    neg_inf = jnp.float32(-jnp.inf)
    valid_s = valid_s8 if rows == 8 else jnp.tile(valid_s8, (rows // 8, 1))
    ss = jnp.where(valid_s, ss * jnp.float32(scale_log2e_val), neg_inf)
    m_s = jnp.broadcast_to(jnp.max(ss, axis=1, keepdims=True), (rows, 128))
    m_128 = jnp.maximum(m_s, sink_h)
    e_s = jnp.exp2(ss - jnp.concatenate((m_128, m_128), axis=1))
    e_k = jnp.exp2(sink_h - m_128)
    inv_l = jnp.float32(1.0) / (
        jnp.broadcast_to(jnp.sum(e_s, axis=1, keepdims=True), (rows, 128)) + e_k
    )
    return (e_s * jnp.concatenate((inv_l, inv_l), axis=1)).astype(jnp.bfloat16)


HBM_SPEC = pl.BlockSpec(memory_space=pltpu.HBM)
SMEM_SPEC = pl.BlockSpec(memory_space=pltpu.SMEM)
TC_PARAMS = pltpu.CompilerParams(
    vmem_limit_bytes=48 * 1024 * 1024,
    disable_bounds_checks=True,
    disable_semaphore_checks=True,
)


def _hbm(x):
    return pltpu.with_memory_space_constraint(x, pltpu.HBM)


def gather_cos_sin_colmajor(cos_sin: jax.Array, positions: jax.Array) -> jax.Array:
    """``cos_sin[clip(positions)]`` as float32 ``[T, 64]`` without copying the table.

    ``cos_sin`` is ``[max_pos, 64]`` float32. On TPU the table is read through a
    zero-copy transposed view in 128-position column blocks. One block is cached
    in VMEM, and runs of 8 consecutive positions are transferred together.
    Elsewhere (or for tables whose length is not a multiple of 128) this is a
    plain row gather.
    """
    max_pos = cos_sin.shape[0]
    tokens = positions.shape[0]
    if not (
        is_tpu_target()
        and cos_sin.dtype == jnp.float32
        and max_pos >= 128
        and max_pos % 128 == 0
    ):
        return cos_sin[jnp.clip(positions, 0, max_pos - 1)].astype(jnp.float32)

    def kernel(table, pos, out, tile, rows, tag, sem):
        tag[0] = -1

        def load(position):
            block = pl.multiple_of((position // 128) * 128, 128)

            @pl.when(block != tag[0])
            def miss():
                dma = pltpu.make_async_copy(table.at[:, pl.ds(block, 128)], tile, sem)
                dma.start()
                dma.wait()
                rows[...] = tile[...].T
                tag[0] = block

        def transfer(token, position, count):
            load(position)
            dma = pltpu.make_async_copy(
                rows.at[pl.ds(position & 127, count)], out.at[pl.ds(token, count)], sem
            )
            dma.start()
            dma.wait()

        def one(token):
            transfer(token, jnp.clip(pos[token], 0, max_pos - 1), 1)

        def group(index, carry):
            token = index * 8
            first = pos[token]
            contiguous = (first >= 0) & (first <= max_pos - 8) & ((first & 127) <= 120)
            for offset in range(1, 8):
                contiguous &= pos[token + offset] == first + offset
            lax.cond(
                contiguous,
                lambda: transfer(token, first, 8),
                lambda: lax.fori_loop(
                    0, 8, lambda offset, _: one(token + offset), None
                ),
            )
            return carry

        lax.fori_loop(0, tokens // 8, group, None)
        for token in range(tokens // 8 * 8, tokens):
            one(token)

    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((tokens, 64), jnp.float32),
        grid=(),
        in_specs=(HBM_SPEC, SMEM_SPEC),
        out_specs=HBM_SPEC,
        compiler_params=TC_PARAMS,
        scratch_shapes=(
            pltpu.VMEM((64, 128), jnp.float32),
            pltpu.VMEM((128, 64), jnp.float32),
            pltpu.SMEM((1,), jnp.int32),
            pltpu.SemaphoreType.DMA,
        ),
        name="csa2gather_cos_sin_colmajor",
    )(_hbm(cos_sin.T), positions.astype(jnp.int32))


def _raw_smem(query_start_loc, positions, swa_meta, sink):
    """Raw SMEM operands: qsl [B+1] i32, positions [T] i32, swa_meta flattened [B *
    cols] i32 (reshape only), sink [H] f32. No XLA compute (astype / reshape are no-ops
    on the framework dtypes and the row-major layout).
    """
    return (
        query_start_loc.astype(jnp.int32),
        positions.astype(jnp.int32),
        swa_meta.astype(jnp.int32).reshape((-1,)),
        sink.astype(jnp.float32),
    )


class _SwaPageCopy:
    """Copy one SWA page from the bank that holds it into a shared VMEM target.

    With two banks, ``start`` issues the copy only from the bank selected by ``owner``
    (0 or 1). Every bank's copy moves the same bytes into the same target on the same
    semaphore, so ``wait`` uses the first bank's copy.
    """

    def __init__(self, sources, target, sem, owner):
        self.sources, self.target, self.sem, self.owner = sources, target, sem, owner

    def _copy(self, source):
        return pltpu.make_async_copy(source, self.target, self.sem)

    def start(self):
        if len(self.sources) == 1:
            self._copy(self.sources[0]).start()
            return
        for bank, source in enumerate(self.sources):
            pl.when(self.owner == bank)(self._copy(source).start)

    def wait(self):
        self._copy(self.sources[0]).wait()


def _swa_page_copy(swa_refs, pid, dst, sem) -> _SwaPageCopy:
    """Copy for global page id ``pid`` out of one or two SWA bank refs.

    ``pid`` indexes the banks as if they were concatenated. Each bank's page index is
    clipped into that bank, so the non-owning bank still gets an in-bounds address.
    """
    swa_refs = tuple(swa_refs)
    if len(swa_refs) == 1:
        page = jnp.clip(pid, 0, swa_refs[0].shape[0] - 1)
        return _SwaPageCopy((swa_refs[0].at[page, :, :],), dst, sem, jnp.int32(0))
    split = swa_refs[0].shape[0]
    sources = []
    for bank, ref in enumerate(swa_refs):
        first = split if bank else 0
        page = jnp.clip(pid - first, 0, ref.shape[0] - 1)
        sources.append(ref.at[page, :, :])
    owner = (pid >= split).astype(jnp.int32)
    return _SwaPageCopy(tuple(sources), dst, sem, owner)


def _swa_banks(swa_pages) -> tuple[jax.Array, ...]:
    """The SWA banks as a tuple: one array becomes a 1-tuple, a tuple or list becomes a
    tuple of its banks.
    """
    if isinstance(swa_pages, (tuple, list)):
        return tuple(swa_pages)
    return (swa_pages,)


def _swa_words(swa_pages) -> bool:
    """True for the vLLM word pool int32 [P, 128, 128]; False for the bf16 [P, 64, 512]
    page pool.

    ``swa_pages`` is one pool or a 2-tuple of banks with the same layout; the first bank
    is inspected.

    Word layout: page row 4 * k + seg holds feature columns [128 * seg, 128 * seg + 128)
    of the token pair (2k, 2k + 1); the low 16 bits are token 2k and the high 16 bits
    token 2k + 1.
    """
    bank = _swa_banks(swa_pages)[0]
    if bank.dtype == jnp.int32:
        assert bank.shape[1:] == (128, 128), bank.shape
        return True
    assert bank.dtype == jnp.bfloat16 and bank.shape[1:] == (64, 512), (
        bank.dtype,
        bank.shape,
    )
    return False


def _swa_scratch(swa_is_words: bool, lead: tuple = ()):
    """VMEM slot for a 4-page SWA window (256 KiB in both layouts)."""
    if swa_is_words:
        return pltpu.VMEM((*lead, 4, 128, 128), jnp.int32)
    return pltpu.VMEM((*lead, 256, 512), jnp.bfloat16)


def _swa_dst(slot_ref, p_i: int, swa_is_words: bool):
    """DMA destination of page p_i inside one SWA window slot."""
    if swa_is_words:
        return slot_ref.at[p_i, :, :]
    return slot_ref.at[pl.ds(p_i * 64, 64), :]


def _swa_pair_mask_128(first_pos, min_vis, poss, actives):
    """int32 [128] bitmask over the 128 token pairs (2k, 2k + 1) of a 4-page SWA window.

    The low 16 bits are kept when token 2k is inside the window of any active query, the
    high 16 bits when token 2k + 1 is. Out-of-window rows may hold BF16 NaN/Inf from
    recycled FP8 blocks, so they are zeroed bitwise before QK and PV.
    """
    zero = jnp.int32(0)
    one = jnp.int32(1)
    positions = first_pos + jnp.int32(2) * jnp.arange(128, dtype=jnp.int32)
    low = positions < zero  # all False
    high = low
    for pos, active in zip(poss, actives, strict=True):
        left = jnp.maximum(jnp.maximum(zero, pos - jnp.int32(127)), min_vis)
        right = pos + one
        low = low | (active & (positions >= left) & (positions < right))
        high = high | (active & (positions + one >= left) & (positions + one < right))
    return jnp.where(low, jnp.int32(0xFFFF), zero) | jnp.where(
        high, jnp.int32(-65536), zero
    )


def _swa_halves(slot_ref, swa_is_words: bool, pair_mask=None):
    """Both 256-column head-dim halves of a 4-page SWA window as bf16 [256, 256].

    With pair_mask the out-of-window rows are zeroed in the loaded value. slot_ref is
    never mutated: the generic kernel caches SWA pages across tiles.
    """
    if swa_is_words:
        words = slot_ref[...].reshape(128, 512)
        if pair_mask is not None:
            words = words & pair_mask[:, None]
        kv = pltpu.bitcast(words, jnp.bfloat16)  # [256, 512]
    else:
        kv = slot_ref[...]
        if pair_mask is not None:
            kv = pltpu.bitcast(
                pltpu.bitcast(kv, jnp.int32) & pair_mask[:, None], jnp.bfloat16
            )
    return kv[:, pl.ds(0, 256)], kv[:, pl.ds(256, 256)]


def _scale_row_static(scale_vmem_ref, win, k: int):
    """(1, 512) f32 scale row of token win + k from the [rows, 128] scale tile; win is a
    multiple of 8, k in 0 .. 7.

    One (8, 128) tile holds 1024 consecutive scales, i.e. two tokens of 512 rows each.
    """
    o = 4 * k
    base = win * 4 + (o // 8) * 8
    if not isinstance(base, int):
        base = pl.multiple_of(base, 8)
    blk = scale_vmem_ref[pl.ds(base, 8), :]
    o %= 8
    return jnp.concatenate([blk[o + j : o + j + 1, :] for j in range(4)], axis=1)


# =============================================================================
# Decode kernel: 48 requests x 1 token, ratio > 0. Three requests are in flight
# per step (PV of r - 2, unpack + QK of r, softmax of r - 1). The request table is
# built in-kernel from query_start_loc, and the cos_sin row of token r rides on
# the prefetch of request r into an 8-slot ring.
# =============================================================================


def _decode_req_table(qsl_ref, req_ref, B: int, T: int):
    """req_ref[t] = clip(#{j < B : qsl[j] <= t} - 1, 0, B - 1) for t < T. Difference
    array: every qsl[j] <= T - 1 adds 1 to all t >= max(qsl[j], 0); then a prefix sum.
    O(B + T).
    """
    z = jnp.int32(0)

    def clr(t, _):
        req_ref[t] = z
        return None

    lax.fori_loop(0, T, clr, None)

    def add(j, _):
        q = jnp.maximum(qsl_ref[j], z)

        @pl.when(q < jnp.int32(T))
        def _():
            req_ref[q] = req_ref[q] + jnp.int32(1)

        return None

    lax.fori_loop(0, B, add, None)

    def pre(t, acc):
        acc = acc + req_ref[t]
        req_ref[t] = jnp.clip(acc - jnp.int32(1), z, jnp.int32(B - 1))
        return acc

    lax.fori_loop(0, T, pre, z)


def _decode_req_of(qsl_ref, t, B: int):
    """Same request index for one token by a direct count (prologue tokens 0, 1, before
    the table exists).
    """

    def cnt(j, c):
        return c + (qsl_ref[j] <= t).astype(jnp.int32)

    return jnp.clip(lax.fori_loop(0, B, cnt, jnp.int32(0)) - jnp.int32(1), 0, B - 1)


def _csa2_decode1_kernel(
    q_hbm_ref,  # BF16 [48, 64, 512] HBM
    main_kv_ref,  # INT32 [48, 512, 128] HBM
    scale_hbm_ref,  # FP32 [192, 128] HBM (rows128; -1.0 sentinel for invalid)
    # 1- or 2-tuple of HBM banks: BF16 [P, 64, 512] or INT32 [P, 128, 128]
    swa_pages_ref,
    cos_hbm_ref,  # FP32 [T, 64] HBM (per-token cos_sin)
    qsl_smem,  # INT32 [B + 1] SMEM
    pos_smem,  # INT32 [T] SMEM
    swa_smem,  # INT32 [B * cols] SMEM
    sink_smem,  # FP32 [64] SMEM
    out_ref,  # BF16 [48, 64, 512] HBM
    scale_vmem_ref,  # FP32 [192, 128] VMEM
    sink_vmem_ref,  # FP32 [64, 128] VMEM
    cos_0,
    cos_1,
    cos_2,
    cos_3,
    cos_4,
    cos_5,
    cos_6,
    cos_7,  # (8, 64) f32
    main_raw_0,
    main_raw_1,
    main_raw_2,
    main_raw_3,
    main_raw_4,
    main_raw_5,
    main_raw_6,
    main_raw_7,  # (512, 128) i32
    swa_0,
    swa_1,
    swa_2,
    swa_3,
    swa_4,
    swa_5,
    swa_6,
    swa_7,  # (256, 512) bf16
    fp8_0,
    fp8_1,
    fp8_2,
    fp8_3,  # (512, 512) f8e4m3
    p_main_0,
    p_main_1,  # (64, 512) bf16
    p_swa_0,
    p_swa_1,  # (64, 256) bf16
    o_out_0,
    o_out_1,
    o_out_2,
    o_out_3,
    o_out_4,
    o_out_5,
    o_out_6,
    o_out_7,  # (64, 512) bf16
    q_buf_0,
    q_buf_1,
    q_buf_2,
    q_buf_3,
    q_buf_4,
    q_buf_5,
    q_buf_6,
    q_buf_7,  # (64, 512) bf16
    sem_main,
    sem_swa0,
    sem_swa1,
    sem_swa2,
    sem_swa3,
    sem_out,
    sem_static,
    sem_q,
    sem_cos,
    req_smem,  # INT32 [64] SMEM scratch: req[t]
    *,
    num_reqs: int,
    scale_log2e_val: float,
    swa_cols: int,
    swa_is_words: bool,
):
    assert num_reqs == 48, (
        num_reqs
    )  # prologue / steady / drain bounds are written for B = 48
    cos_bufs = (cos_0, cos_1, cos_2, cos_3, cos_4, cos_5, cos_6, cos_7)
    main_raw_bufs = (
        main_raw_0,
        main_raw_1,
        main_raw_2,
        main_raw_3,
        main_raw_4,
        main_raw_5,
        main_raw_6,
        main_raw_7,
    )
    swa_bufs = (swa_0, swa_1, swa_2, swa_3, swa_4, swa_5, swa_6, swa_7)
    fp8_bufs = (fp8_0, fp8_1, fp8_2, fp8_3)
    p_main_bufs = (p_main_0, p_main_1)
    p_swa_bufs = (p_swa_0, p_swa_1)
    o_out_bufs = (
        o_out_0,
        o_out_1,
        o_out_2,
        o_out_3,
        o_out_4,
        o_out_5,
        o_out_6,
        o_out_7,
    )
    q_bufs = (q_buf_0, q_buf_1, q_buf_2, q_buf_3, q_buf_4, q_buf_5, q_buf_6, q_buf_7)
    swa_sems = (sem_swa0, sem_swa1, sem_swa2, sem_swa3)

    # Per MXU MRB: o_acc (2) + bank0 (3) + bank1 (3) = 8 x (32, 256) = 64 / 256 MRB
    specs = (
        pltpu.ACC(0)((32, 256), jnp.float32),
        pltpu.ACC(0)((32, 256), jnp.float32),  # o0_h0, o0_h1
        pltpu.ACC(1)((32, 256), jnp.float32),
        pltpu.ACC(1)((32, 256), jnp.float32),  # o1_h0, o1_h1
        # bank 0: sm0_h0, sm0_h1, swa0_h0 (MXU0); sm1_h0, sm1_h1, swa1_h1 (MXU1)
        pltpu.ACC(0)((32, 256), jnp.float32),
        pltpu.ACC(0)((32, 256), jnp.float32),
        pltpu.ACC(0)((32, 256), jnp.float32),
        pltpu.ACC(1)((32, 256), jnp.float32),
        pltpu.ACC(1)((32, 256), jnp.float32),
        pltpu.ACC(1)((32, 256), jnp.float32),
        # bank 1: sm0_h0, sm0_h1, swa0_h0 (MXU0); sm1_h0, sm1_h1, swa1_h1 (MXU1)
        pltpu.ACC(0)((32, 256), jnp.float32),
        pltpu.ACC(0)((32, 256), jnp.float32),
        pltpu.ACC(0)((32, 256), jnp.float32),
        pltpu.ACC(1)((32, 256), jnp.float32),
        pltpu.ACC(1)((32, 256), jnp.float32),
        pltpu.ACC(1)((32, 256), jnp.float32),
    )

    def body_with_accs(*accs):
        o0_h0, o0_h1, o1_h0, o1_h1 = accs[:4]
        banks = (accs[4:10], accs[10:16])

        def make_swa_copies(r_idx, slot8: int, req=None):
            rq = req_smem[r_idx] if req is None else req
            lp0 = _sra6(jnp.maximum(pos_smem[r_idx] - jnp.int32(127), jnp.int32(0)))
            _, pids = _swa_page_ids(swa_smem, swa_cols, rq, lp0)
            return tuple(
                _swa_page_copy(
                    swa_pages_ref,
                    pids[p_i],
                    _swa_dst(swa_bufs[slot8], p_i, swa_is_words),
                    swa_sems[p_i].at[slot8],
                )
                for p_i in range(4)
            )

        def make_main_copy(r_idx, slot8: int):
            return pltpu.make_async_copy(
                main_kv_ref.at[r_idx, :, :], main_raw_bufs[slot8], sem_main.at[slot8]
            )

        def make_q_copy(r_idx, slot8: int):
            return pltpu.make_async_copy(
                q_hbm_ref.at[r_idx, :, :], q_bufs[slot8], sem_q.at[slot8]
            )

        def make_cos_copy(r_idx, slot8: int):
            return pltpu.make_async_copy(
                cos_hbm_ref.at[pl.ds(r_idx, 1)],
                cos_bufs[slot8].at[pl.ds(0, 1)],
                sem_cos.at[slot8],
            )

        def start_swa_and_q(r_idx, slot8: int, req=None):
            for c in make_swa_copies(r_idx, slot8, req):
                c.start()
            make_q_copy(r_idx, slot8).start()
            make_cos_copy(r_idx, slot8).start()

        def start_main(r_idx, slot8: int):
            make_main_copy(r_idx, slot8).start()

        def wait_in(r_idx, slot8: int):
            for c in make_swa_copies(r_idx, slot8):
                c.wait()
            make_main_copy(r_idx, slot8).wait()
            make_q_copy(r_idx, slot8).wait()
            make_cos_copy(r_idx, slot8).wait()

        def make_out_copy(r_idx, slot8: int):
            return pltpu.make_async_copy(
                o_out_bufs[slot8], out_ref.at[r_idx, :, :], sem_out.at[slot8]
            )

        c_scale = pltpu.make_async_copy(scale_hbm_ref, scale_vmem_ref, sem_static.at[0])

        for r0 in range(3):
            start_swa_and_q(r0, r0, _decode_req_of(qsl_smem, jnp.int32(r0), num_reqs))
            start_main(r0, r0)
        c_scale.start()
        start_main(3, 3)
        _decode_req_table(qsl_smem, req_smem, num_reqs, q_hbm_ref.shape[0])
        _sink_zero_prep(sink_smem, sink_vmem_ref)

        k_swa_iota = lax.broadcasted_iota(jnp.int32, (8, 256), 1)
        rope_pair_idx = lax.broadcasted_iota(jnp.uint32, (32, 128), 1) ^ jnp.uint32(1)
        active_limit = qsl_smem[num_reqs]
        scale_log2e_f32 = jnp.float32(scale_log2e_val)

        def do_unpack(cur8: int, cur4: int):
            for ck in range(4):
                r0 = ck * 128
                w = main_raw_bufs[cur8][pl.ds(r0, 128), :]
                fp8_bufs[cur4][pl.ds(r0, 128), :] = _unpack_chunk_128_fp8(w)

        def do_main_pv(pv_fp4: int, pv_p2: int):
            pltpu.matmul_push_rhs(
                fp8_bufs[pv_fp4][pl.ds(0, 256), pl.ds(0, 256)], 0, 0, transpose=False
            )
            pltpu.matmul_push_rhs(
                fp8_bufs[pv_fp4][pl.ds(0, 256), pl.ds(256, 256)], 0, 1, transpose=False
            )
            pltpu.matmul_push_rhs(
                fp8_bufs[pv_fp4][pl.ds(256, 256), pl.ds(0, 256)], 1, 0, transpose=False
            )
            pltpu.matmul_push_rhs(
                fp8_bufs[pv_fp4][pl.ds(256, 256), pl.ds(256, 256)],
                1,
                1,
                transpose=False,
            )
            p0_h0 = p_main_bufs[pv_p2][pl.ds(0, 32), pl.ds(0, 256)]
            p0_h1 = p_main_bufs[pv_p2][pl.ds(32, 32), pl.ds(0, 256)]
            pltpu.matmul_acc_lhs(o0_h0, p0_h0, load_staged_rhs=0)
            pltpu.matmul_acc_lhs(o1_h0, p0_h0, load_staged_rhs=0)
            pltpu.matmul_acc_lhs(o0_h1, p0_h1, load_staged_rhs=None)
            pltpu.matmul_acc_lhs(o1_h1, p0_h1, load_staged_rhs=None)
            p1_h0 = p_main_bufs[pv_p2][pl.ds(0, 32), pl.ds(256, 256)]
            p1_h1 = p_main_bufs[pv_p2][pl.ds(32, 32), pl.ds(256, 256)]
            pltpu.matmul_acc_lhs(o0_h0, p1_h0, load_staged_rhs=1)
            pltpu.matmul_acc_lhs(o1_h0, p1_h0, load_staged_rhs=1)
            pltpu.matmul_acc_lhs(o0_h1, p1_h1, load_staged_rhs=None)
            pltpu.matmul_acc_lhs(o1_h1, p1_h1, load_staged_rhs=None)

        def swa_mask_for(r_idx):
            pos = pos_smem[r_idx]
            lp0 = _sra6(jnp.maximum(pos - jnp.int32(127), jnp.int32(0)))
            first_pos = lax.shift_left(lp0, jnp.int32(6))
            min_vis = swa_smem[req_smem[r_idx] * jnp.int32(swa_cols) + 1]
            is_active = r_idx < active_limit
            return _swa_pair_mask_128(first_pos, min_vis, (pos,), (is_active,))

        def do_swa_pv(pv_r, pv_s8: int, pv_p2: int):
            sk0, sk1 = _swa_halves(swa_bufs[pv_s8], swa_is_words, swa_mask_for(pv_r))
            pltpu.matmul_push_rhs(sk0, 0, 0, transpose=False)
            pltpu.matmul_push_rhs(sk1, 0, 1, transpose=False)
            ps_h0 = p_swa_bufs[pv_p2][pl.ds(0, 32), :]
            ps_h1 = p_swa_bufs[pv_p2][pl.ds(32, 32), :]
            pltpu.matmul_acc_lhs(o0_h0, ps_h0, load_staged_rhs=0)
            pltpu.matmul_acc_lhs(o1_h0, ps_h0, load_staged_rhs=0)
            pltpu.matmul_acc_lhs(o0_h1, ps_h1, load_staged_rhs=None)
            pltpu.matmul_acc_lhs(o1_h1, ps_h1, load_staged_rhs=None)

        def do_swa_qk(r_idx, cur8: int, qk_b2: int):
            _, _, swa0_h0, _, _, swa1_h1 = banks[qk_b2]
            k0, k1 = _swa_halves(swa_bufs[cur8], swa_is_words, swa_mask_for(r_idx))
            pltpu.matmul_push_rhs(k0, 0, 0, transpose=True)
            pltpu.matmul_push_rhs(k0, 0, 1, transpose=True)
            pltpu.matmul_push_rhs(k1, 1, 0, transpose=True)
            pltpu.matmul_push_rhs(k1, 1, 1, transpose=True)
            pltpu.matmul_acc_lhs(
                swa0_h0, q_bufs[cur8][pl.ds(0, 32), pl.ds(0, 256)], load_staged_rhs=0
            )
            pltpu.matmul_acc_lhs(
                swa1_h1, q_bufs[cur8][pl.ds(32, 32), pl.ds(0, 256)], load_staged_rhs=0
            )
            pltpu.matmul_acc_lhs(
                swa0_h0, q_bufs[cur8][pl.ds(0, 32), pl.ds(256, 256)], load_staged_rhs=1
            )
            pltpu.matmul_acc_lhs(
                swa1_h1, q_bufs[cur8][pl.ds(32, 32), pl.ds(256, 256)], load_staged_rhs=1
            )

        def do_main_qk(cur8: int, cur4: int, qk_b2: int):
            sm0_h0, sm0_h1, _, sm1_h0, sm1_h1, _ = banks[qk_b2]
            pltpu.matmul_push_rhs(
                fp8_bufs[cur4][pl.ds(0, 256), pl.ds(0, 256)], 0, 0, transpose=True
            )
            pltpu.matmul_push_rhs(
                fp8_bufs[cur4][pl.ds(256, 256), pl.ds(0, 256)], 0, 1, transpose=True
            )
            pltpu.matmul_push_rhs(
                fp8_bufs[cur4][pl.ds(0, 256), pl.ds(256, 256)], 1, 0, transpose=True
            )
            pltpu.matmul_push_rhs(
                fp8_bufs[cur4][pl.ds(256, 256), pl.ds(256, 256)], 1, 1, transpose=True
            )
            q0_h0 = q_bufs[cur8][pl.ds(0, 32), pl.ds(0, 256)]
            q0_h1 = q_bufs[cur8][pl.ds(32, 32), pl.ds(0, 256)]
            pltpu.matmul_acc_lhs(sm0_h0, q0_h0, load_staged_rhs=0)
            pltpu.matmul_acc_lhs(sm1_h0, q0_h0, load_staged_rhs=0)
            pltpu.matmul_acc_lhs(sm0_h1, q0_h1, load_staged_rhs=None)
            pltpu.matmul_acc_lhs(sm1_h1, q0_h1, load_staged_rhs=None)
            q1_h0 = q_bufs[cur8][pl.ds(0, 32), pl.ds(256, 256)]
            q1_h1 = q_bufs[cur8][pl.ds(32, 32), pl.ds(256, 256)]
            pltpu.matmul_acc_lhs(sm0_h0, q1_h0, load_staged_rhs=1)
            pltpu.matmul_acc_lhs(sm1_h0, q1_h0, load_staged_rhs=1)
            pltpu.matmul_acc_lhs(sm0_h1, q1_h1, load_staged_rhs=None)
            pltpu.matmul_acc_lhs(sm1_h1, q1_h1, load_staged_rhs=None)

        def do_epilogue(pv_r, pv_s8: int):
            cos128, sin128 = _rope_cs_8(cos_bufs[pv_s8][...])
            is_active = pv_r < active_limit
            cos_r = jnp.broadcast_to(cos128[0:1, :], (32, 128))
            sin_r = jnp.broadcast_to(sin128[0:1, :], (32, 128))
            for h, (oa0, oa1) in enumerate(((o0_h0, o1_h0), (o0_h1, o1_h1))):
                o_lo = pltpu.matmul_pop(oa0)
                o_hi = pltpu.matmul_pop(oa1)
                tail = o_hi[:, 128:256]
                swapped = jnp.take_along_axis(
                    tail, rope_pair_idx, axis=1, mode="promise_in_bounds"
                )
                rotated = tail * cos_r + swapped * sin_r
                out_f32 = jnp.concatenate((o_lo, o_hi[:, :128], rotated), axis=1)
                out_f32 = jnp.where(is_active, out_f32, jnp.float32(0.0))
                o_out_bufs[pv_s8][pl.ds(h * 32, 32), :] = out_f32.astype(jnp.bfloat16)

        def do_softmax_8(sm_r, sm_b2: int, sm_p2: int, sm_g8, sm_u8: int):
            pos = pos_smem[sm_r]
            lp0 = _sra6(jnp.maximum(pos - jnp.int32(127), jnp.int32(0)))
            req = req_smem[sm_r]
            first_pos = lax.shift_left(lp0, jnp.int32(6))
            min_vis = swa_smem[req * jnp.int32(swa_cols) + 1]
            is_active = sm_r < active_limit
            g8w = sm_g8 * 8
            if not isinstance(g8w, int):
                g8w = pl.multiple_of(g8w, 8)
            sc_l2e_raw = _scale_row_static(scale_vmem_ref, g8w, sm_u8) * scale_log2e_f32
            left = jnp.maximum(jnp.maximum(jnp.int32(0), pos - jnp.int32(127)), min_vis)
            right = pos + jnp.int32(1)
            key_pos = first_pos + k_swa_iota
            valid_s8 = (key_pos >= left) & (key_pos < right) & is_active
            sm0_h0, sm0_h1, swa0_h0, sm1_h0, sm1_h1, swa1_h1 = banks[sm_b2]
            for h, (sm0, sm1, swa_a) in enumerate(
                ((sm0_h0, sm1_h0, swa0_h0), (sm0_h1, sm1_h1, swa1_h1))
            ):
                sm = jnp.concatenate(
                    (pltpu.matmul_pop(sm0), pltpu.matmul_pop(sm1)), axis=1
                )
                ss = pltpu.matmul_pop(swa_a)
                sink_h = sink_vmem_ref[pl.ds(h * 32, 32), :]
                p_main, p_swa = _softmax_rows_combined(
                    sm, ss, sink_h, sc_l2e_raw, valid_s8, scale_log2e_val
                )
                p_main_bufs[sm_p2][pl.ds(h * 32, 32), :] = p_main
                p_swa_bufs[sm_p2][pl.ds(h * 32, 32), :] = p_swa

        # Prologue r = 0 (QK(0) -> bank 0)
        wait_in(0, 0)
        start_swa_and_q(3, 3)
        start_main(4, 4)
        do_unpack(0, 0)
        do_swa_qk(0, 0, 0)
        do_main_qk(0, 0, 0)
        c_scale.wait()

        # Prologue r = 1 (QK(1) -> bank 1; softmax(0) -> p0)
        wait_in(1, 1)
        do_unpack(1, 1)
        do_swa_qk(1, 1, 1)
        do_main_qk(1, 1, 1)
        do_softmax_8(0, 0, 0, 0, 0)
        start_swa_and_q(4, 4)
        start_main(5, 5)

        def run_one(
            r_idx,
            cur8: int,
            pv8: int,
            os8: int,
            pf_swa8: int,
            pf_main8: int,
            cur4: int,
            pv4: int,
            cur2: int,
            sm2: int,
            sm_g8,
            sm_u8: int,
            swa_pf: bool,
            main_pf: bool,
            w_out: bool,
            s_out: bool,
        ):
            """3-request staggered step (d3_qk_before_sm): PV(r-2) + unpack/QK(r) before
            softmax(r-1) + epilogue(r-2).
            """
            wait_in(r_idx, cur8)
            if w_out:
                make_out_copy(r_idx - 10, pv8).wait()
            if s_out:
                make_out_copy(r_idx - 3, os8).start()
            do_main_pv(pv4, cur2)
            do_unpack(cur8, cur4)
            do_swa_pv(r_idx - 2, pv8, cur2)
            do_swa_qk(r_idx, cur8, cur2)
            do_main_qk(cur8, cur4, cur2)
            do_softmax_8(r_idx - 1, sm2, sm2, sm_g8, sm_u8)
            do_epilogue(r_idx - 2, pv8)
            if swa_pf:
                start_swa_and_q(r_idx + 3, pf_swa8)
            if main_pf:
                start_main(r_idx + 4, pf_main8)

        def run_static(r: int):
            sm_r = r - 1
            run_one(
                r,
                r % 8,
                (r - 2) % 8,
                (r - 3) % 8,
                (r + 3) % 8,
                (r + 4) % 8,
                r % 4,
                (r - 2) % 4,
                r % 2,
                sm_r % 2,
                sm_r // 8,
                sm_r % 8,
                r + 3 < num_reqs,
                r + 4 < num_reqs,
                r >= 10,
                r >= 3,
            )

        for r in range(2, 16):
            run_static(r)

        def macro_8(g8, _):
            br = g8 * 8
            for u in range(8):
                sm_g8 = g8 - 1 if u == 0 else g8
                sm_u8 = 7 if u == 0 else u - 1
                run_one(
                    br + u,
                    u,
                    (u - 2) % 8,
                    (u - 3) % 8,
                    (u + 3) % 8,
                    (u + 4) % 8,
                    u % 4,
                    (u - 2) % 4,
                    u % 2,
                    (u - 1) % 2,
                    sm_g8,
                    sm_u8,
                    True,
                    True,
                    True,
                    True,
                )
            return None

        lax.fori_loop(2, num_reqs // 8 - 1, macro_8, None)

        for r in range(num_reqs - 8, num_reqs):
            run_static(r)

        # Drain 1: r = 46 PV + epilogue, r = 47 softmax
        make_out_copy(38, 6).wait()
        make_out_copy(45, 5).start()
        do_main_pv(2, 0)
        do_swa_pv(46, 6, 0)
        do_softmax_8(47, 1, 1, 5, 7)
        do_epilogue(46, 6)

        # Drain 2: r = 47 PV + epilogue
        make_out_copy(39, 7).wait()
        make_out_copy(46, 6).start()
        do_main_pv(3, 1)
        do_swa_pv(47, 7, 1)
        do_epilogue(47, 7)
        make_out_copy(47, 7).start()
        for r_d in range(40, 48):
            make_out_copy(r_d, r_d % 8).wait()

    pl.run_scoped(body_with_accs, *specs)


def _run_decode1_tc(
    q,
    g_words,
    g_scales,
    swa_pages,
    cos_sin,
    query_start_loc,
    positions,
    swa_meta,
    sink,
    *,
    scale: float,
    name: str = "csa2_decode1",
) -> jax.Array:
    cos_sin = gather_cos_sin_colmajor(cos_sin, positions)
    T, H, D = q.shape
    B = 48
    swa_cols = swa_meta.shape[1]
    assert 2 <= swa_cols <= FIXED_MAX_SWA_COLS, swa_meta.shape
    swa_is_words = _swa_words(swa_pages)
    swa_banks = tuple(_hbm(b) for b in _swa_banks(swa_pages))
    scratch_shapes = (
        pltpu.VMEM((192, 128), jnp.float32),
        pltpu.VMEM((SINK_ROWS, 128), jnp.float32),
        *(pltpu.VMEM((8, 64), jnp.float32) for _ in range(8)),
        *(pltpu.VMEM((512, 128), jnp.int32) for _ in range(8)),
        *(_swa_scratch(swa_is_words) for _ in range(8)),
        *(pltpu.VMEM((512, 512), jnp.float8_e4m3fn) for _ in range(4)),
        *(pltpu.VMEM((64, 512), jnp.bfloat16) for _ in range(2)),
        *(pltpu.VMEM((64, 256), jnp.bfloat16) for _ in range(2)),
        *(pltpu.VMEM((64, 512), jnp.bfloat16) for _ in range(8)),
        *(pltpu.VMEM((64, 512), jnp.bfloat16) for _ in range(8)),
        *(pltpu.SemaphoreType.DMA((8,)) for _ in range(9)),
        pltpu.SMEM((64,), jnp.int32),
    )
    return pl.pallas_call(
        functools.partial(
            _csa2_decode1_kernel,
            num_reqs=B,
            scale_log2e_val=scale_log2e(scale),
            swa_cols=swa_cols,
            swa_is_words=swa_is_words,
        ),
        out_shape=pltpu.HBM(shape=(T, H, D), dtype=jnp.bfloat16),
        grid=(),
        in_specs=(
            HBM_SPEC,
            HBM_SPEC,
            HBM_SPEC,
            tuple(HBM_SPEC for _ in swa_banks),
            HBM_SPEC,
        )
        + (SMEM_SPEC,) * 4,
        out_specs=HBM_SPEC,
        scratch_shapes=scratch_shapes,
        compiler_params=TC_PARAMS,
        name=name,
    )(
        _hbm(q),
        _hbm(g_words),
        _hbm(g_scales),
        swa_banks,
        _hbm(cos_sin),
        *_raw_smem(query_start_loc, positions, swa_meta, sink),
    )


# =============================================================================
# Pure sliding-window attention (compress ratio 0), fixed shape T = 288, B = 48 (6
# tokens per request).
# Each request's 4 SWA pages, its q rows and 6 cos_sin rows are prefetched 3 requests
# ahead into a 4-slot ring.
# =============================================================================


def _csa2_swa_verify6_kernel(
    q_hbm_ref,  # BF16 [288, 64, 512] HBM
    # 1- or 2-tuple of HBM banks: BF16 [P, 64, 512] or INT32 [P, 128, 128]
    swa_pages_ref,
    cos_hbm_ref,  # FP32 [T, 64] HBM (per-token cos_sin)
    qsl_smem,
    pos_smem,
    swa_smem,
    sink_smem,
    out_ref,  # BF16 [288, 64, 512] HBM
    sink_vmem_ref,  # FP32 [64, 128] VMEM
    cos_0,
    cos_1,
    cos_2,
    cos_3,
    swa_0,
    swa_1,
    swa_2,
    swa_3,
    p_swa_0,
    p_swa_1,
    o_out_0,
    o_out_1,
    o_out_2,
    o_out_3,
    q_buf_0,
    q_buf_1,
    q_buf_2,
    q_buf_3,
    sem_swa0,
    sem_swa1,
    sem_swa2,
    sem_swa3,
    sem_out,
    sem_q,
    sem_cos,
    tile_req,
    tile_start,
    tile_len,
    tile_fp0,
    lp0_smem,
    *,
    num_reqs: int,
    swa_cols: int,
    scale_log2e_val: float,
    swa_is_words: bool,
):
    assert num_reqs == 48, (
        num_reqs
    )  # warmup / steady / tail bounds are written for B = 48
    T = num_reqs * 6
    cos_bufs = (cos_0, cos_1, cos_2, cos_3)
    swa_bufs = (swa_0, swa_1, swa_2, swa_3)
    p_swa_bufs = (p_swa_0, p_swa_1)
    o_out_bufs = (o_out_0, o_out_1, o_out_2, o_out_3)
    q_bufs = (q_buf_0, q_buf_1, q_buf_2, q_buf_3)
    swa_sems = (sem_swa0, sem_swa1, sem_swa2, sem_swa3)

    # Per MXU MRB: o_acc (96) + s_swa (48) = 144 <= 256
    o_specs_0 = tuple(pltpu.ACC(0)((32, 256), jnp.float32) for _ in range(12))
    swa_specs_0 = tuple(pltpu.ACC(0)((32, 256), jnp.float32) for _ in range(6))
    o_specs_1 = tuple(pltpu.ACC(1)((32, 256), jnp.float32) for _ in range(12))
    swa_specs_1 = tuple(pltpu.ACC(1)((32, 256), jnp.float32) for _ in range(6))

    def body_with_accs(*all_accs):
        a0, a1 = all_accs[:18], all_accs[18:]
        o_acc0 = tuple((a0[2 * t], a0[2 * t + 1]) for t in range(6))
        s_swa_acc0 = tuple((a0[12 + 2 * i], a0[12 + 2 * i + 1]) for i in range(3))
        o_acc1 = tuple((a1[2 * t], a1[2 * t + 1]) for t in range(6))
        s_swa_acc1 = tuple((a1[12 + 2 * i], a1[12 + 2 * i + 1]) for i in range(3))

        def make_swa_copies(r_idx, slot4: int, lp0=None):
            _, pids = _swa_page_ids(
                swa_smem, swa_cols, r_idx, lp0_smem[r_idx] if lp0 is None else lp0
            )
            return tuple(
                _swa_page_copy(
                    swa_pages_ref,
                    pids[p_i],
                    _swa_dst(swa_bufs[slot4], p_i, swa_is_words),
                    swa_sems[p_i].at[slot4],
                )
                for p_i in range(4)
            )

        def cos_row_copy(tok, slot4: int, t: int):
            return pltpu.make_async_copy(
                cos_hbm_ref.at[pl.ds(tok, 1)],
                cos_bufs[slot4].at[pl.ds(t, 1)],
                sem_cos.at[slot4],
            )

        def make_q_copy(r_idx, slot4: int):
            return pltpu.make_async_copy(
                q_hbm_ref.at[pl.ds(r_idx * 6, 6), :, :], q_bufs[slot4], sem_q.at[slot4]
            )

        def start_in(r_idx, slot4: int, lp0=None):
            for c in make_swa_copies(r_idx, slot4, lp0):
                c.start()
            make_q_copy(r_idx, slot4).start()
            for t in range(6):
                cos_row_copy(r_idx * 6 + t, slot4, t).start()

        def wait_in(r_idx, slot4: int):
            for c in make_swa_copies(r_idx, slot4):
                c.wait()
            make_q_copy(r_idx, slot4).wait()
            for t in range(6):
                cos_row_copy(r_idx * 6 + t, slot4, t).wait()

        def make_out_copy(r_idx, slot4: int):
            return pltpu.make_async_copy(
                o_out_bufs[slot4],
                out_ref.at[pl.ds(r_idx * 6, 6), :, :],
                sem_out.at[slot4],
            )

        k_swa_iota = lax.broadcasted_iota(jnp.int32, (8, 256), 1)
        rope_pair_idx = lax.broadcasted_iota(jnp.uint32, (32, 128), 1) ^ jnp.uint32(1)
        active_limit = qsl_smem[num_reqs]
        neg_inf = jnp.float32(-jnp.inf)
        scale_log2e_f32 = jnp.float32(scale_log2e_val)

        def do_swa_qk(cur4: int, pair_mask):
            k0, k1 = _swa_halves(swa_bufs[cur4], swa_is_words, pair_mask)
            pltpu.matmul_push_rhs(k0, 0, 0, transpose=True)
            pltpu.matmul_push_rhs(k0, 0, 1, transpose=True)
            pltpu.matmul_push_rhs(k1, 1, 0, transpose=True)
            pltpu.matmul_push_rhs(k1, 1, 1, transpose=True)
            for i in range(3):
                for h in range(2):
                    lsr = 0 if (i == 0 and h == 0) else None
                    pltpu.matmul_acc_lhs(
                        s_swa_acc0[i][h],
                        q_bufs[cur4][i, pl.ds(h * 32, 32), pl.ds(0, 256)],
                        load_staged_rhs=lsr,
                    )
                    pltpu.matmul_acc_lhs(
                        s_swa_acc1[i][h],
                        q_bufs[cur4][i + 3, pl.ds(h * 32, 32), pl.ds(0, 256)],
                        load_staged_rhs=lsr,
                    )
            for i in range(3):
                for h in range(2):
                    lsr = 1 if (i == 0 and h == 0) else None
                    pltpu.matmul_acc_lhs(
                        s_swa_acc0[i][h],
                        q_bufs[cur4][i, pl.ds(h * 32, 32), pl.ds(256, 256)],
                        load_staged_rhs=lsr,
                    )
                    pltpu.matmul_acc_lhs(
                        s_swa_acc1[i][h],
                        q_bufs[cur4][i + 3, pl.ds(h * 32, 32), pl.ds(256, 256)],
                        load_staged_rhs=lsr,
                    )

        def do_swa_pv(prev4: int, prev2: int, pair_mask):
            sk0, sk1 = _swa_halves(swa_bufs[prev4], swa_is_words, pair_mask)
            pltpu.matmul_push_rhs(sk0, 0, 0, transpose=False)
            pltpu.matmul_push_rhs(sk1, 0, 1, transpose=False)
            for t in range(6):
                lsr = 0 if t == 0 else None
                ps_h0 = p_swa_bufs[prev2][t, pl.ds(0, 32), :]
                ps_h1 = p_swa_bufs[prev2][t, pl.ds(32, 32), :]
                pltpu.matmul_acc_lhs(o_acc0[t][0], ps_h0, load_staged_rhs=lsr)
                pltpu.matmul_acc_lhs(o_acc1[t][0], ps_h0, load_staged_rhs=lsr)
                pltpu.matmul_acc_lhs(o_acc0[t][1], ps_h1, load_staged_rhs=None)
                pltpu.matmul_acc_lhs(o_acc1[t][1], ps_h1, load_staged_rhs=None)

        def softmax_swa_rows(cur2: int, key_pos_swa, min_vis, poss, actives):
            for t in range(6):
                left = jnp.maximum(
                    jnp.maximum(jnp.int32(0), poss[t] - jnp.int32(127)), min_vis
                )
                right = poss[t] + jnp.int32(1)
                valid_s = jnp.tile(
                    (key_pos_swa >= left) & (key_pos_swa < right) & actives[t], (4, 1)
                )
                swa_t = s_swa_acc0[t] if t < 3 else s_swa_acc1[t - 3]
                for h in range(2):
                    ss = pltpu.matmul_pop(swa_t[h])
                    sink_h = sink_vmem_ref[pl.ds(h * 32, 32), :]
                    ss = jnp.where(valid_s, ss * scale_log2e_f32, neg_inf)
                    m_128 = jnp.maximum(
                        jnp.broadcast_to(jnp.max(ss, axis=1, keepdims=True), (32, 128)),
                        sink_h,
                    )
                    e_s = jnp.exp2(ss - jnp.concatenate((m_128, m_128), axis=1))
                    e_k = jnp.exp2(sink_h - m_128)
                    inv_l = jnp.float32(1.0) / (
                        jnp.broadcast_to(jnp.sum(e_s, axis=1, keepdims=True), (32, 128))
                        + e_k
                    )
                    p_swa_bufs[cur2][t, pl.ds(h * 32, 32), :] = (
                        e_s * jnp.concatenate((inv_l, inv_l), axis=1)
                    ).astype(jnp.bfloat16)

        def do_softmax_swa(r_idx, cur2: int):
            first_pos = lax.shift_left(lp0_smem[r_idx], jnp.int32(6))
            min_vis = swa_smem[r_idx * jnp.int32(swa_cols) + 1]
            toks = tuple(r_idx * 6 + t for t in range(6))
            softmax_swa_rows(
                cur2,
                first_pos + k_swa_iota,
                min_vis,
                tuple(pos_smem[tok] for tok in toks),
                tuple(tok < active_limit for tok in toks),
            )

        def epilogue_one(prev4: int, t: int, cos_row, sin_row, is_active):
            cos_r = jnp.broadcast_to(cos_row, (32, 128))
            sin_r = jnp.broadcast_to(sin_row, (32, 128))
            for h in range(2):
                o_lo = pltpu.matmul_pop(o_acc0[t][h])
                o_hi = pltpu.matmul_pop(o_acc1[t][h])
                tail = o_hi[:, 128:256]
                swapped = jnp.take_along_axis(
                    tail, rope_pair_idx, axis=1, mode="promise_in_bounds"
                )
                rotated = tail * cos_r + swapped * sin_r
                out_f32 = jnp.concatenate((o_lo, o_hi[:, :128], rotated), axis=1)
                out_f32 = jnp.where(is_active, out_f32, jnp.float32(0.0))
                o_out_bufs[prev4][t, pl.ds(h * 32, 32), :] = out_f32.astype(
                    jnp.bfloat16
                )

        def do_epilogue(prev_r, prev4: int):
            cos128, sin128 = _rope_cs_8(cos_bufs[prev4][...])
            for t in range(6):
                epilogue_one(
                    prev4,
                    t,
                    cos128[t : t + 1, :],
                    sin128[t : t + 1, :],
                    prev_r * 6 + t < active_limit,
                )

        # ---- prologue shared by both paths: start_in(0..2), then zero-prep behind
        # their RTT ----
        for r in range(3):
            start_in(r, r, _block_lp0_prologue(pos_smem, active_limit, r, 6))
        is_fast = _fixed_zero_prep(
            qsl_smem, pos_smem, lp0_smem, sink_smem, sink_vmem_ref, num_reqs, 6
        )

        def swa_mask_fast(r_idx):
            first_pos = lax.shift_left(lp0_smem[r_idx], jnp.int32(6))
            min_vis = swa_smem[r_idx * jnp.int32(swa_cols) + 1]
            poss = tuple(pos_smem[r_idx * 6 + t] for t in range(6))
            actives = tuple(r_idx * 6 + t < active_limit for t in range(6))
            return _swa_pair_mask_128(first_pos, min_vis, poss, actives)

        def fast_path():
            wait_in(0, 0)
            start_in(3, 3)
            do_swa_qk(0, swa_mask_fast(0))
            do_softmax_swa(0, 0)

            def run_one(r_idx, k: int, pf: bool, w_out: bool, s_out: bool):
                """Request r_idx with k = r_idx % 4 (static); prefetch / output flags
                are compile-time booleans.
                """
                cur4, prev4, prev2_4, cur2, prev2 = (
                    k,
                    (k - 1) % 4,
                    (k - 2) % 4,
                    k % 2,
                    (k - 1) % 2,
                )
                wait_in(r_idx, cur4)
                if w_out:
                    make_out_copy(r_idx - 5, prev4).wait()
                if s_out:
                    make_out_copy(r_idx - 2, prev2_4).start()
                do_swa_pv(prev4, prev2, swa_mask_fast(r_idx - 1))
                do_swa_qk(cur4, swa_mask_fast(r_idx))
                do_epilogue(r_idx - 1, prev4)
                if pf:
                    start_in(r_idx + 3, prev4)
                do_softmax_swa(r_idx, cur2)

            def run_static(r: int):
                run_one(r, r % 4, r + 3 < num_reqs, r >= 5, r >= 2)

            for r in range(1, 8):
                run_static(r)

            def macro_body(g, _):
                # r = 4g .. 4g + 3 for g = 2 .. 10 (r = 8..43, r + 3 <= 46): every
                # prefetch unconditional.
                br = g * 4
                for u in range(4):
                    run_one(br + u, u, True, True, True)
                return None

            lax.fori_loop(2, num_reqs // 4 - 1, macro_body, None)
            for r in range(num_reqs - 4, num_reqs):  # static tail g = 11
                run_static(r)

            # Drain r = 47
            make_out_copy(43, 3).wait()
            make_out_copy(46, 2).start()
            do_swa_pv(3, 1, swa_mask_fast(47))
            do_epilogue(47, 3)
            make_out_copy(47, 3).start()
            for r_d, s_d in ((44, 0), (45, 1), (46, 2), (47, 3)):
                make_out_copy(r_d, s_d).wait()

        def general_path():
            # Any query_start_loc / SWA layout: drain the prologue DMAs, SMEM tile
            # table, then tiles of <= 6 tokens
            # of one request, inputs (SWA pages, q rows, cos rows) double-buffered on
            # slots 0 / 1.
            for r in range(3):
                wait_in(r, r)
            al = jnp.clip(active_limit, 0, T)
            nt = _build_tile_table(
                qsl_smem,
                pos_smem,
                num_reqs,
                al,
                tile_req,
                tile_start,
                tile_len,
                tile_fp0,
                bq=6,
                tok_lo=0,
                tok_hi=al,
            )

            def tile_dma(i, s: int):
                ts, tl = tile_start[i], tile_len[i]
                swa = make_swa_copies(tile_req[i], s, tile_fp0[i])
                rows = tuple(
                    (
                        jnp.int32(t) < tl,
                        (
                            pltpu.make_async_copy(
                                q_hbm_ref.at[pl.ds(jnp.minimum(ts + t, T - 1), 1)],
                                q_bufs[s].at[pl.ds(t, 1)],
                                sem_q.at[s],
                            ),
                            cos_row_copy(jnp.minimum(ts + t, T - 1), s, t),
                        ),
                    )
                    for t in range(6)
                )
                return swa, rows

            def out_dma(i, s: int):
                ts, tl = tile_start[i], tile_len[i]
                return (), tuple(
                    (
                        jnp.int32(t) < tl,
                        (
                            pltpu.make_async_copy(
                                o_out_bufs[s].at[pl.ds(t, 1)],
                                out_ref.at[pl.ds(jnp.minimum(ts + t, T - 1), 1)],
                                sem_out.at[s],
                            ),
                        ),
                    )
                    for t in range(6)
                )

            def compute(i, s: int):
                ts, tl = tile_start[i], tile_len[i]
                key_pos_swa = lax.shift_left(tile_fp0[i], jnp.int32(6)) + k_swa_iota
                min_vis = swa_smem[tile_req[i] * jnp.int32(swa_cols) + 1]
                toks = tuple(jnp.minimum(ts + t, T - 1) for t in range(6))
                poss = tuple(pos_smem[tok] for tok in toks)
                actives = tuple(jnp.int32(t) < tl for t in range(6))
                pair_mask = _swa_pair_mask_128(
                    lax.shift_left(tile_fp0[i], jnp.int32(6)), min_vis, poss, actives
                )
                do_swa_qk(s, pair_mask)
                softmax_swa_rows(0, key_pos_swa, min_vis, poss, actives)
                do_swa_pv(s, 0, pair_mask)
                cos128, sin128 = _rope_cs_8(cos_bufs[s][...])
                for t in range(6):
                    epilogue_one(
                        s,
                        t,
                        cos128[t : t + 1, :],
                        sin128[t : t + 1, :],
                        jnp.int32(t) < tl,
                    )

            _dyn_tile_loop(nt, tile_dma, out_dma, compute, ())
            _zero_out_tail(out_ref, o_out_bufs[2], sem_out.at[2], al, T)

        pl.when(is_fast)(fast_path)
        pl.when(jnp.logical_not(is_fast))(general_path)

    pl.run_scoped(body_with_accs, *(o_specs_0 + swa_specs_0 + o_specs_1 + swa_specs_1))


def _run_swa_verify6_tc(
    q,
    swa_pages,
    cos_sin,
    query_start_loc,
    positions,
    swa_meta,
    sink,
    *,
    scale: float,
    name: str = "csa2_swa_verify6",
) -> jax.Array:
    cos_sin = gather_cos_sin_colmajor(cos_sin, positions)
    T, H, D = q.shape
    B = 48
    swa_is_words = _swa_words(swa_pages)
    swa_banks = tuple(_hbm(b) for b in _swa_banks(swa_pages))
    scratch_shapes = (
        pltpu.VMEM((SINK_ROWS, 128), jnp.float32),
        *(pltpu.VMEM((8, 64), jnp.float32) for _ in range(4)),
        *(_swa_scratch(swa_is_words) for _ in range(4)),
        *(pltpu.VMEM((6, 64, 256), jnp.bfloat16) for _ in range(2)),
        *(pltpu.VMEM((6, 64, 512), jnp.bfloat16) for _ in range(8)),
        *(pltpu.SemaphoreType.DMA((4,)) for _ in range(7)),
        *(pltpu.SMEM((FIXED_TILE_TABLE,), jnp.int32) for _ in range(4)),
        pltpu.SMEM((FIXED_LP0_LEN,), jnp.int32),
    )
    return pl.pallas_call(
        functools.partial(
            _csa2_swa_verify6_kernel,
            num_reqs=B,
            swa_cols=swa_meta.shape[1],
            scale_log2e_val=scale_log2e(scale),
            swa_is_words=swa_is_words,
        ),
        out_shape=pltpu.HBM(shape=(T, H, D), dtype=jnp.bfloat16),
        grid=(),
        in_specs=(HBM_SPEC, tuple(HBM_SPEC for _ in swa_banks), HBM_SPEC)
        + (SMEM_SPEC,) * 4,
        out_specs=HBM_SPEC,
        scratch_shapes=scratch_shapes,
        compiler_params=TC_PARAMS,
        name=name,
    )(
        _hbm(q),
        swa_banks,
        _hbm(cos_sin),
        *_raw_smem(query_start_loc, positions, swa_meta, sink),
    )


# =============================================================================
# Pure sliding-window attention (compress ratio 0), any (T, B). The tokens are split
# into tiles of <= bq tokens of
# one request whose windows share 4 SWA pages. Tiles run through a 4-slot ring; SWA
# pages already resident in a slot
# are not fetched again.
# =============================================================================


def _csa2_generic_swa_tc_kernel(
    *refs,
    bq: int,
    num_reqs: int,
    swa_cols: int,
    num_tokens: int,
    scale_log2e_val: float,
    swa_is_words: bool,
):
    it = iter(refs)
    q_hbm_ref = next(it)
    swa_pages_ref = next(
        it
    )  # 1- or 2-tuple of HBM banks; cached_pid holds global page ids across both banks
    cos_hbm_ref = next(it)
    qsl_smem = next(it)
    pos_smem = next(it)
    swa_smem = next(it)
    sink_smem = next(it)
    out_ref = next(it)

    n_slots = 4
    sink_vmem_ref = next(it)
    cos_bufs = tuple(next(it) for _ in range(n_slots))
    swa_bufs = tuple(next(it) for _ in range(n_slots))
    q_bufs = tuple(next(it) for _ in range(n_slots))
    o_out_bufs = tuple(next(it) for _ in range(n_slots))
    p_swa_buf = next(it)
    swa_sems = tuple(next(it) for _ in range(4))
    sem_out = next(it)
    sem_q = next(it)
    sem_cos = next(it)
    tile_req = next(it)
    tile_start = next(it)
    tile_len = next(it)
    tile_fp0 = next(it)
    cached_pid = next(it)
    swa_inflight = next(it)

    n_swa0 = (bq + 1) // 2
    n_swa1 = bq - n_swa0

    # MRB budget per MXU: o_acc 16 * bq (<= 128) + s_swa 16 * ceil(bq / 2) (<= 64) <=
    # 256.
    o_specs_0 = tuple(pltpu.ACC(0)((32, 256), jnp.float32) for _ in range(bq * 2))
    o_specs_1 = tuple(pltpu.ACC(1)((32, 256), jnp.float32) for _ in range(bq * 2))
    swa_specs_0 = tuple(pltpu.ACC(0)((32, 256), jnp.float32) for _ in range(n_swa0 * 2))
    swa_specs_1 = tuple(pltpu.ACC(1)((32, 256), jnp.float32) for _ in range(n_swa1 * 2))

    def body_with_accs(*all_accs):
        idx = 0
        o0_flat = all_accs[idx : idx + bq * 2]
        idx += bq * 2
        o1_flat = all_accs[idx : idx + bq * 2]
        idx += bq * 2
        s0_flat = all_accs[idx : idx + n_swa0 * 2]
        idx += n_swa0 * 2
        s1_flat = all_accs[idx : idx + n_swa1 * 2]

        o_acc0 = tuple((o0_flat[2 * t], o0_flat[2 * t + 1]) for t in range(bq))
        o_acc1 = tuple((o1_flat[2 * t], o1_flat[2 * t + 1]) for t in range(bq))
        s_swa_acc = tuple(
            (s0_flat[2 * i], s0_flat[2 * i + 1]) for i in range(n_swa0)
        ) + tuple((s1_flat[2 * i], s1_flat[2 * i + 1]) for i in range(n_swa1))

        _sink_zero_prep(sink_smem, sink_vmem_ref)
        for buf in cos_bufs:
            buf[...] = jnp.zeros((8, 64), jnp.float32)
        for k in range(n_slots * 4):
            cached_pid[k] = jnp.int32(-1)
            swa_inflight[k] = jnp.int32(0)

        al = jnp.clip(qsl_smem[num_reqs], jnp.int32(0), jnp.int32(num_tokens))
        nt = _build_tile_table(
            qsl_smem,
            pos_smem,
            num_reqs,
            al,
            tile_req,
            tile_start,
            tile_len,
            tile_fp0,
            bq=bq,
            tok_lo=0,
            tok_hi=num_tokens,
        )

        k_swa_iota = lax.broadcasted_iota(jnp.int32, (8, 256), 1)
        rope_pair_idx = lax.broadcasted_iota(jnp.uint32, (32, 128), 1) ^ jnp.uint32(1)
        max_tok_i32 = jnp.int32(num_tokens - 1)

        def cos_row_copy(tok, s: int, t: int):
            return pltpu.make_async_copy(
                cos_hbm_ref.at[pl.ds(tok, 1)],
                cos_bufs[s].at[pl.ds(t, 1)],
                sem_cos.at[s],
            )

        def rows(op, i, s, output=False):
            """start / wait the q (or output) rows of tile i: one DMA for a full tile,
            one per row otherwise.
            """
            ts, tl = tile_start[i], tile_len[i]

            def transfer(offset, count):
                local = pl.ds(offset, count)
                absolute = pl.ds(ts + offset, count)
                if output:
                    getattr(
                        pltpu.make_async_copy(
                            o_out_bufs[s].at[local], out_ref.at[absolute], sem_out.at[s]
                        ),
                        op,
                    )()
                else:
                    getattr(
                        pltpu.make_async_copy(
                            q_hbm_ref.at[absolute], q_bufs[s].at[local], sem_q.at[s]
                        ),
                        op,
                    )()

            if bq == 1:
                transfer(0, 1)
                if not output:
                    getattr(cos_row_copy(ts, s, 0), op)()
                return
            if bq <= num_tokens:

                @pl.when(tl == bq)
                def full():
                    transfer(0, bq)

            @pl.when(tl != bq)
            def partial():
                for offset in range(bq):

                    @pl.when(offset < tl)
                    def one(offset=offset):
                        transfer(offset, 1)

            if not output:
                for offset in range(bq):

                    @pl.when(offset < tl)
                    def cosine(offset=offset):
                        getattr(cos_row_copy(ts + offset, s, offset), op)()

        def start_in(i, s: int):
            _, pids = _swa_page_ids(swa_smem, swa_cols, tile_req[i], tile_fp0[i])
            for p_i in range(4):
                cidx = s * 4 + p_i
                pid = pids[p_i]
                miss = pid != cached_pid[cidx]
                swa_inflight[cidx] = jnp.where(miss, jnp.int32(1), jnp.int32(0))

                @pl.when(miss)
                def _(cidx=cidx, pid=pid, p_i=p_i):
                    cached_pid[cidx] = pid
                    _swa_page_copy(
                        swa_pages_ref,
                        pid,
                        _swa_dst(swa_bufs[s], p_i, swa_is_words),
                        swa_sems[p_i].at[s],
                    ).start()

            rows("start", i, s)

        def wait_in(i, s: int):
            for p_i in range(4):
                cidx = s * 4 + p_i

                @pl.when(swa_inflight[cidx] != jnp.int32(0))
                def _(cidx=cidx, p_i=p_i):
                    _swa_page_copy(
                        swa_pages_ref,
                        cached_pid[cidx],
                        _swa_dst(swa_bufs[s], p_i, swa_is_words),
                        swa_sems[p_i].at[s],
                    ).wait()

            rows("wait", i, s)

        def out_dma(op: str, i, s: int):
            rows(op, i, s, output=True)

        def do_swa_qk(s: int, pair_mask):
            k0, k1 = _swa_halves(swa_bufs[s], swa_is_words, pair_mask)
            pltpu.matmul_push_rhs(k0, 0, 0, transpose=True)
            if n_swa1 > 0:
                pltpu.matmul_push_rhs(k0, 0, 1, transpose=True)
            pltpu.matmul_push_rhs(k1, 1, 0, transpose=True)
            if n_swa1 > 0:
                pltpu.matmul_push_rhs(k1, 1, 1, transpose=True)
            for stg in range(2):
                for idx_i in range(n_swa0):
                    for h in range(2):
                        lsr = stg if (idx_i == 0 and h == 0) else None
                        pltpu.matmul_acc_lhs(
                            s_swa_acc[idx_i][h],
                            q_bufs[s][idx_i, pl.ds(h * 32, 32), pl.ds(stg * 256, 256)],
                            load_staged_rhs=lsr,
                        )
                        if idx_i < n_swa1:
                            pltpu.matmul_acc_lhs(
                                s_swa_acc[n_swa0 + idx_i][h],
                                q_bufs[s][
                                    n_swa0 + idx_i,
                                    pl.ds(h * 32, 32),
                                    pl.ds(stg * 256, 256),
                                ],
                                load_staged_rhs=lsr,
                            )

        def do_swa_pv(s: int, pair_mask):
            sk0, sk1 = _swa_halves(swa_bufs[s], swa_is_words, pair_mask)
            pltpu.matmul_push_rhs(sk0, 0, 0, transpose=False)
            pltpu.matmul_push_rhs(sk1, 0, 1, transpose=False)
            for t in range(bq):
                lsr = 0 if t == 0 else None
                ps_h0 = p_swa_buf[t, pl.ds(0, 32), :]
                ps_h1 = p_swa_buf[t, pl.ds(32, 32), :]
                pltpu.matmul_acc_lhs(o_acc0[t][0], ps_h0, load_staged_rhs=lsr)
                pltpu.matmul_acc_lhs(o_acc1[t][0], ps_h0, load_staged_rhs=lsr)
                pltpu.matmul_acc_lhs(o_acc0[t][1], ps_h1, load_staged_rhs=None)
                pltpu.matmul_acc_lhs(o_acc1[t][1], ps_h1, load_staged_rhs=None)

        def compute(i, s: int):
            ts, tl = tile_start[i], tile_len[i]
            key_pos_swa = lax.shift_left(tile_fp0[i], jnp.int32(6)) + k_swa_iota
            min_vis = swa_smem[tile_req[i] * jnp.int32(swa_cols) + 1]

            toks = tuple(jnp.minimum(ts + jnp.int32(t), max_tok_i32) for t in range(bq))
            poss = tuple(pos_smem[tok] for tok in toks)
            actives = tuple(jnp.int32(t) < tl for t in range(bq))
            pair_mask = _swa_pair_mask_128(
                lax.shift_left(tile_fp0[i], jnp.int32(6)), min_vis, poss, actives
            )

            do_swa_qk(s, pair_mask)
            for t in range(bq):
                pos = poss[t]
                left = jnp.maximum(
                    jnp.maximum(jnp.int32(0), pos - jnp.int32(127)), min_vis
                )
                right = pos + jnp.int32(1)
                valid_s8 = (key_pos_swa >= left) & (key_pos_swa < right) & actives[t]
                for h in range(2):
                    ss = pltpu.matmul_pop(s_swa_acc[t][h])
                    sink_h = sink_vmem_ref[pl.ds(h * 32, 32), :]
                    p_swa_buf[t, pl.ds(h * 32, 32), :] = _softmax_rows_swa_only(
                        ss, sink_h, valid_s8, scale_log2e_val
                    )
            do_swa_pv(s, pair_mask)
            cos128, sin128 = _rope_cs_8(cos_bufs[s][...])
            for t in range(bq):
                cos_r = jnp.broadcast_to(cos128[t : t + 1, :], (32, 128))
                sin_r = jnp.broadcast_to(sin128[t : t + 1, :], (32, 128))
                is_active = jnp.int32(t) < tl
                for h in range(2):
                    o_lo = pltpu.matmul_pop(o_acc0[t][h])
                    o_hi = pltpu.matmul_pop(o_acc1[t][h])
                    tail = o_hi[:, 128:256]
                    swapped = jnp.take_along_axis(
                        tail, rope_pair_idx, axis=1, mode="promise_in_bounds"
                    )
                    rotated = tail * cos_r + swapped * sin_r
                    out_f32 = jnp.concatenate((o_lo, o_hi[:, :128], rotated), axis=1)
                    out_f32 = jnp.where(is_active, out_f32, jnp.float32(0.0))
                    o_out_bufs[s][t, pl.ds(h * 32, 32), :] = out_f32.astype(
                        jnp.bfloat16
                    )

        for p in range(n_slots - 1):

            @pl.when(nt > p)
            def _(p=p):
                start_in(jnp.int32(p), p)

        def step(i, s: int):
            nxt_s = (s + n_slots - 1) % n_slots

            @pl.when(i < nt)
            def _():
                wait_in(i, s)

                @pl.when(i + n_slots - 1 < nt)
                def _():
                    start_in(i + n_slots - 1, nxt_s)

                @pl.when(i >= n_slots)
                def _():
                    out_dma("wait", i - n_slots, s)

                compute(i, s)
                out_dma("start", i, s)

        def group(k, _):
            for s in range(n_slots):
                step(n_slots * k + s, s)
            return None

        lax.fori_loop(0, (nt + n_slots - 1) // n_slots, group, None)
        for d in range(n_slots, 0, -1):
            for s in range(n_slots):

                @pl.when(
                    (nt >= d) & (jnp.bitwise_and(nt - d, jnp.int32(n_slots - 1)) == s)
                )
                def _(d=d, s=s):
                    out_dma("wait", nt - d, s)

        # Inactive tail rows [qsl[B], T) are never written by a tile: zero them.
        _zero_out_tail(out_ref, o_out_bufs[0], sem_out.at[0], al, num_tokens)

    pl.run_scoped(body_with_accs, *(o_specs_0 + o_specs_1 + swa_specs_0 + swa_specs_1))


def _choose_bq(T: int, B: int) -> int:
    if T <= B:
        return 1
    if T <= 384:
        return 6
    return 8


def _run_generic_swa_tc(
    q,
    swa_pages,
    cos_sin,
    query_start_loc,
    positions,
    swa_meta,
    sink,
    *,
    scale: float,
) -> jax.Array:
    cos_sin = gather_cos_sin_colmajor(cos_sin, positions)
    T, H, D = q.shape
    B, swa_cols = swa_meta.shape
    bq = _choose_bq(T, B)
    n_slots = 4
    swa_is_words = _swa_words(swa_pages)
    swa_banks = tuple(_hbm(b) for b in _swa_banks(swa_pages))
    max_tiles = ((T + 15) // 16) * 16
    scratch_shapes = (
        pltpu.VMEM((SINK_ROWS, 128), jnp.float32),
        *(pltpu.VMEM((8, 64), jnp.float32) for _ in range(n_slots)),
        *(_swa_scratch(swa_is_words) for _ in range(n_slots)),
        *(pltpu.VMEM((bq, 64, 512), jnp.bfloat16) for _ in range(n_slots)),
        *(pltpu.VMEM((bq, 64, 512), jnp.bfloat16) for _ in range(n_slots)),
        pltpu.VMEM((bq, 64, 256), jnp.bfloat16),
        *(
            pltpu.SemaphoreType.DMA((n_slots,)) for _ in range(7)
        ),  # 4 SWA pages, out, q, cos
        *(pltpu.SMEM((max_tiles,), jnp.int32) for _ in range(4)),
        pltpu.SMEM((16,), jnp.int32),  # cached_pid
        pltpu.SMEM((16,), jnp.int32),  # swa_inflight
    )
    return pl.pallas_call(
        functools.partial(
            _csa2_generic_swa_tc_kernel,
            bq=bq,
            num_reqs=B,
            swa_cols=swa_cols,
            num_tokens=T,
            scale_log2e_val=scale_log2e(scale),
            swa_is_words=swa_is_words,
        ),
        out_shape=pltpu.HBM(shape=(T, H, D), dtype=jnp.bfloat16),
        grid=(),
        in_specs=(HBM_SPEC, tuple(HBM_SPEC for _ in swa_banks), HBM_SPEC)
        + (SMEM_SPEC,) * 4,
        out_specs=HBM_SPEC,
        scratch_shapes=scratch_shapes,
        compiler_params=TC_PARAMS,
        name=f"csa2_swa_generic_bq{bq}_t{T}",
    )(
        _hbm(q),
        swa_banks,
        _hbm(cos_sin),
        *_raw_smem(query_start_loc, positions, swa_meta, sink),
    )


# =============================================================================
# Public API
# =============================================================================


def _valid_swa_pages(swa_pages) -> bool:
    """True for one SWA pool or a 2-tuple of banks with identical dtype and trailing
    shape.

    A pool is a bf16 [P, 64, 512] page pool or an int32 [P, 128, 128] word pool with P >
    0.
    """
    banks = tuple(swa_pages) if isinstance(swa_pages, (tuple, list)) else (swa_pages,)
    if len(banks) not in (1, 2):
        return False
    first = banks[0]
    for bank in banks:
        if getattr(bank, "ndim", 0) != 3 or bank.shape[0] <= 0:
            return False
        if bank.dtype != first.dtype or tuple(bank.shape[1:]) != tuple(first.shape[1:]):
            return False
    if first.dtype == jnp.int32:
        return tuple(first.shape[1:]) == (128, 128)
    return first.dtype == jnp.bfloat16 and tuple(first.shape[1:]) == (64, 512)


def _has_sparse_core() -> bool:
    """True on a TPU target exposing SparseCore info with the expected lane count."""
    if not is_tpu_target():
        return False
    info = None
    try:
        info = pltpu.get_tpu_info().sparse_core
    except Exception:
        info = None
    if info is None:
        try:
            from jax.experimental.pallas import tpu_sc as plsc

            info = plsc.get_sparse_core_info()
        except Exception:
            return False
    return info is not None and int(info.num_lanes) == SC_LANES


def can_use_sc_gather_v8(
    selected: jax.Array, main_pages: jax.Array, main_page_records: int
) -> bool:
    """True if ``gather_csa2_kv_v8`` can use the SparseCore kernel.

    Needs 512 selected rows per token, a 2D page table whose per-worker slice fits one
    subcore's VMEM (``_sc_mp_window(...)[1] <= SC_MP_MAX_ENTRIES``), and a power-of-two
    number of records per page.

    """
    return (
        _has_sparse_core()
        and selected.ndim == 2
        and selected.shape[0] > 0
        and selected.shape[1] == 512
        and main_pages.ndim == 2
        and main_pages.shape[0] > 0
        and main_pages.shape[1] > 0
        and main_page_records > 0
        and (main_page_records & (main_page_records - 1)) == 0
        and _sc_mp_window(selected.shape[0], main_pages.shape[0], main_pages.shape[1])[
            1
        ]
        <= SC_MP_MAX_ENTRIES
    )


def gather_csa2_kv_v8(
    words: jax.Array | tuple[jax.Array, jax.Array],
    scales: jax.Array | tuple[jax.Array, jax.Array],
    selected: jax.Array,
    main_pages: jax.Array,
    main_page_records: int,
    query_start_loc: jax.Array,
    positions: jax.Array,
    compress_ratio: int | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Stage 1: gather the selected compressed KV rows of every token.

    ``words`` is int32 [N, 128] (packed FP8 rows) and ``scales`` float32 [N]. Each may
    instead be a 2-tuple of banks ``(lo, hi)`` (both must be tuples); physical record
    ids below ``lo.shape[0]`` read from ``lo`` and the rest from ``hi`` at ``record -
    lo.shape[0]``. ``selected`` [T, 512] holds logical row ids (negative = unused),
    ``main_pages`` [B, C] the physical page id of each request's logical pages, and
    ``main_page_records`` the number of records per page. A row is valid when ``0 <=
    selected < (pos + 1) // compress_ratio``. Returns ``(g_words int32 [T, 512, 128],
    g_scales float32 [T * 4, 128])``. Invalid rows have scale ``-1.0`` and unspecified
    (finite) words; ``g_scales.reshape(T, 512)`` is the per-token row layout. Runs on
    the SparseCore on TPU and as plain XLA gathers elsewhere.

    """
    T, W = selected.shape
    if W != 512:
        raise ValueError(f"expected 512 selected rows per token, got {W}")
    B, C_m = main_pages.shape
    selected = selected.astype(jnp.int32)
    main_pages = main_pages.astype(jnp.int32)
    two_bank, words_lo, words_hi, scales_lo, scales_hi = _normalize_main_banks(
        words, scales
    )
    words = (words_lo, words_hi) if two_bank else words_lo
    scales = (scales_lo, scales_hi) if two_bank else scales_lo
    use_sc = can_use_sc_gather_v8(selected, main_pages, main_page_records)
    unit = _sc_tok_unit() if use_sc else 1
    t_pad = -(-T // unit) * unit
    sel_flat, mp_flat_pad, lim_pad, rb_pad, tok_lim, req = _stage1_prep(
        query_start_loc, positions, compress_ratio, selected, main_pages, t_pad
    )
    if use_sc:
        sliced, mp_win_len = _sc_mp_window(T, B, C_m)
        worker_off = (
            _sc_worker_mp_off(rb_pad, t_pad, mp_flat_pad.shape[0], mp_win_len)
            if sliced
            else None
        )
        g_words, g_scales = _stage1_sc_gather_generic(
            words,
            scales,
            mp_flat_pad,
            sel_flat,
            lim_pad,
            rb_pad,
            worker_off,
            main_page_records,
            C_m,
            B,
            n_tok_pad=t_pad,
            scales_mode=_sc_scales_mode(t_pad, scales),
            mp_win_len=mp_win_len,
        )
        return g_words.reshape((t_pad, W, 128))[:T], g_scales.reshape((t_pad * 4, 128))[
            : T * 4
        ]
    ok = (selected >= 0) & (selected < tok_lim[:, None])
    row = jnp.maximum(selected, 0)
    base = jnp.zeros((T,), jnp.int32) if req is None else req * jnp.int32(C_m)
    page = mp_flat_pad[base[:, None] + jnp.minimum(row // main_page_records, C_m - 1)]
    total_recs = words_lo.shape[0] + (0 if words_hi is None else words_hi.shape[0])
    rec_full = page * main_page_records + row % main_page_records
    valid = ok & (page >= 0) & (rec_full >= 0) & (rec_full < total_recs)
    rec = jnp.where(valid, page * main_page_records + row % main_page_records, 0)
    if two_bank:
        assert words_hi is not None and scales_hi is not None
        split = words_lo.shape[0]
        in_lo = rec < split
        clip_lo = jnp.clip(rec, 0, split - 1)
        clip_hi = jnp.clip(rec - split, 0, words_hi.shape[0] - 1)
        rec_words = jnp.where(in_lo[:, :, None], words_lo[clip_lo], words_hi[clip_hi])
        rec_scales = jnp.where(in_lo, scales_lo[clip_lo], scales_hi[clip_hi])
    else:
        rec_words = words_lo[rec]
        rec_scales = scales_lo[rec]
    g_words = jnp.where(valid[:, :, None], rec_words, jnp.int32(0))
    g_scales = jnp.where(valid, rec_scales, jnp.float32(-1.0)).reshape((T * 4, 128))
    return g_words, g_scales


def gather_csa2_kv_v8_for_csa2(
    words: jax.Array | tuple[jax.Array, jax.Array],
    scales: jax.Array | tuple[jax.Array, jax.Array],
    selected: jax.Array,
    main_pages: jax.Array,
    main_page_records: int,
    query_start_loc: jax.Array,
    positions: jax.Array,
    compress_ratio: int | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """``gather_csa2_kv_v8`` in the layout ``csa2(...)`` consumes.

    Returns ``(g_words int32 [T, 512, 128], g_scales float32 [T, 512] with invalid rows
    set to 0, counts int32 [T])``, where ``counts`` is the number of valid rows of each
    token (the ``main_lengths`` argument of ``csa2``).

    """
    T = selected.shape[0]
    g_words, g_scales_rows128 = gather_csa2_kv_v8(
        words,
        scales,
        selected,
        main_pages,
        main_page_records,
        query_start_loc,
        positions,
        compress_ratio,
    )
    g_scales_2d = g_scales_rows128.reshape(T, 512)
    counts = jnp.sum(g_scales_2d >= 0.0, axis=1, dtype=jnp.int32)
    return g_words, jnp.maximum(g_scales_2d, jnp.float32(0.0)), counts


def can_use_decode1_v8(q: jax.Array, swa_pages, swa_meta: jax.Array) -> bool:
    """True if ``attend_decode1_v8`` supports this decode step (48 requests x 1 token, H
    = 64, D = 512).

    ``swa_pages`` is one SWA pool or a 2-tuple of banks with identical dtype and
    trailing shape.
    """
    return (
        is_tpu_target()
        and tuple(q.shape) == (48, 64, 512)
        and q.dtype == jnp.bfloat16
        and swa_meta.ndim == 2
        and swa_meta.shape[0] == 48
        and 2 <= swa_meta.shape[1] <= FIXED_MAX_SWA_COLS
        and _valid_swa_pages(swa_pages)
    )


def attend_decode1_v8(
    q: jax.Array,
    g_words: jax.Array,
    g_scales: jax.Array,
    swa_pages: jax.Array | tuple[jax.Array, jax.Array],
    swa_meta: jax.Array,
    query_start_loc: jax.Array,
    positions: jax.Array,
    sink: jax.Array,
    cos_sin: jax.Array,
    scale: float,
    *,
    main_lengths: jax.Array | None = None,
) -> jax.Array:
    """Stage 2 for one decode step: SWA window plus pre-gathered main rows, attention
    sink, inverse RoPE.

    ``g_words`` is int32 [48, 512, 128]. ``g_scales`` is float32 [192, 128] or [48, 512]
    and marks invalid rows with ``-1.0``; when ``main_lengths`` [48] is given, rows ``>=
    main_lengths`` are additionally invalidated, so zero-cleaned scales from
    ``gather_csa2_kv_v8_for_csa2`` work too. ``cos_sin`` is the raw [max_pos, 64]
    float32 table, read in-kernel at ``positions``. Check ``can_use_decode1_v8`` first.

    """
    if not can_use_decode1_v8(q, swa_pages, swa_meta):
        raise ValueError(
            "attend_decode1_v8 does not support this input; check can_use_decode1_v8"
        )
    if main_lengths is not None:
        g_scales = jnp.where(
            jnp.arange(512)[None, :] < main_lengths[:, None],
            g_scales.reshape(48, 512),
            jnp.float32(-1.0),
        )
    return _run_decode1_tc(
        q,
        g_words,
        g_scales.reshape(192, 128),
        swa_pages,
        cos_sin,
        query_start_loc,
        positions,
        swa_meta,
        sink,
        scale=scale,
    )


def can_use_swa_v8(q: jax.Array, swa_pages, swa_meta: jax.Array) -> bool:
    """True if ``attend_swa_v8`` supports this input (any T and B with H = 64, D = 512).

    ``swa_pages`` is one SWA pool or a 2-tuple of banks with identical dtype and
    trailing shape.
    """
    return (
        is_tpu_target()
        and q.ndim == 3
        and q.shape[0] > 0
        and q.shape[1] == 64
        and q.shape[2] == 512
        and q.dtype == jnp.bfloat16
        and swa_meta.ndim == 2
        and swa_meta.shape[0] > 0
        and swa_meta.shape[1] >= 2
        and swa_meta.size <= 131072  # 512 KiB SMEM guard
        and _valid_swa_pages(swa_pages)
    )


def attend_swa_v8(
    q: jax.Array,
    swa_pages: jax.Array | tuple[jax.Array, jax.Array],
    swa_meta: jax.Array,
    query_start_loc: jax.Array,
    positions: jax.Array,
    sink: jax.Array,
    cos_sin: jax.Array,
    scale: float,
) -> jax.Array:
    """Pure sliding-window attention (compress ratio 0) with attention sink and inverse
    RoPE.

    ``T = 288, B = 48`` uses a dedicated kernel; every other shape uses the generic
    tiled kernel. ``cos_sin`` is the raw [max_pos, 64] float32 table. Check
    ``can_use_swa_v8`` first.

    """
    if not can_use_swa_v8(q, swa_pages, swa_meta):
        raise ValueError(
            "attend_swa_v8 does not support this input; check can_use_swa_v8"
        )
    B, swa_cols = swa_meta.shape
    if q.shape[0] == 288 and B == 48 and swa_cols <= FIXED_MAX_SWA_COLS:
        return _run_swa_verify6_tc(
            q,
            swa_pages,
            cos_sin,
            query_start_loc,
            positions,
            swa_meta,
            sink,
            scale=scale,
        )
    return _run_generic_swa_tc(
        q, swa_pages, cos_sin, query_start_loc, positions, swa_meta, sink, scale=scale
    )
