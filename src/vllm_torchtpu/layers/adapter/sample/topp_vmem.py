# Copyright 2025 Google LLC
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
"""TPU_SAMPLER_TOPP_VMEM_KERNEL: `topp_mask`'s bfloat16 threshold search in
one Pallas call.

`top_k_top_p.topp_mask` on bfloat16 probabilities with
TPU_SAMPLER_TOPP_BF16_COARSE runs `_float32_bsearch` with ``low_bits=16``:
17 predicate calls, each an XLA fusion
``reduce(select(f32(probs) >= thr, probs, 0))`` to a bfloat16 mass per row,
compared with ``p``. This module holds the rows' probabilities in VMEM and
runs the same 17 steps inside one kernel. Each mass is summed in XLA TPU's
order for that fusion (see `_MASS_ORDER`), so every mass, every predicate
and the threshold are bit-identical to the served search.
"""

from __future__ import annotations

import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

INT32_MIN = -(1 << 31)
NON_SIGN = (1 << 31) - 1
EXP_BITS = (1 << 31) - (1 << 23)
LOW_BITS = 16


# --------------------------------------------------------------------------
# The served search, op for op (pure JAX; the reference for the kernel).
# --------------------------------------------------------------------------


def xla_mass(probs: jax.Array, thr: jax.Array) -> jax.Array:
    """The served predicate's fusion: bf16 ``[rows]`` mass of ``probs >= thr``.
    Matches the served (torch_tpu) numerics only when compiled with
    ``XLA_FLAGS=--xla_allow_excess_precision=false`` (torch_tpu's default)."""
    keep = probs.astype(jnp.float32) >= thr[:, None]
    w = jnp.where(keep, probs, jnp.zeros_like(probs))
    return lax.reduce(w, np.array(0, dtype=probs.dtype), lax.add, (1,))


def _key_to_bits(key):
    """`_monotonic_int32_to_float32_bit_pattern`."""
    return key ^ jnp.where(key < 0, jnp.int32(NON_SIGN), jnp.int32(0))


def search(rows_shape, mass_lt_p, low_bits: int = LOW_BITS):
    """`_float32_bsearch(..., low_bits)` with predicate ``mass_lt_p(thr_f32)``
    (bool, True where the mass of ``probs >= thr`` is below ``p``).
    Returns the float32 threshold. Predicates are carried as int32 0/1 (no
    select between boolean vectors, which Mosaic rejects)."""
    one, zero_i = jnp.int32(1), jnp.int32(0)

    def pred(key):  # int32 1 where the predicate is True
        bits = _key_to_bits(key)
        finite = jnp.where((bits & jnp.int32(EXP_BITS)) != jnp.int32(EXP_BITS), one, zero_i)
        thr = lax.bitcast_convert_type(bits, jnp.float32)
        lt = jnp.where(mass_lt_p(thr), one, zero_i)
        nonneg = jnp.where(bits >= 0, one, zero_i)
        return finite * lt + (one - finite) * nonneg

    zero = jnp.zeros(rows_shape, jnp.int32)
    cur = zero | (pred(zero) * jnp.int32(INT32_MIN))
    for i in range(31 - low_bits):
        bit = jnp.int32(1 << (30 - i))
        cur = cur | ((one - pred(cur | bit)) * bit)
    if low_bits:
        mask = jnp.int32((1 << low_bits) - 1)
        true_low = jnp.where(cur < 0, mask - 1, zero_i)
        t = pred(cur | mask)
        cur = cur | (t * true_low + (one - t) * mask)
    return lax.bitcast_convert_type(_key_to_bits(cur), jnp.float32)


def served_threshold(probs: jax.Array, p: jax.Array) -> jax.Array:
    """`topp_mask`'s COARSE bf16 threshold via 17 XLA reductions (reference)."""
    p = p.astype(jnp.float32)
    return search(
        probs.shape[:1], lambda thr: xla_mass(probs, thr).astype(jnp.float32) < p
    )


# --------------------------------------------------------------------------
# XLA TPU's order for the fusion's reduce bf16[R, 200064] -> bf16[R]
# (learned on v7x with a +2^30 / -2^30 / +1 triplet oracle on the
# torch_tpu-compiled predicate and checked bit for bit; vmemk/NOTES.md).
# torch_tpu compiles with XLA's allow_excess_precision off, so every add is a
# bfloat16 add (float32 add of the two bf16 values, rounded to bf16):
#   * per (row, lane): the 128-wide vocab tiles are cut into windows of
#     ``_WINDOW_TILES[R]`` tiles (XLA's fusion iteration windows); inside a
#     window the tiles are summed in ascending order from a fresh
#     accumulator, then the windows' partials are folded in ascending order;
#   * across the 128 lanes, lane = 8 q + r: for each r an ascending chain
#     over q = 0..15, then (r, r+4), (r, r+2), (r, r+1).
# The window size depends on the row count (XLA's tiling choice), so the
# kernel serves only row counts whose window is in the table (each checked
# on TPU against XLA).
# --------------------------------------------------------------------------

VOCAB_TILE = 128
_WINDOW_TILES = {2: 782, 8: 782, 16: 521, 24: 313, 32: 521}


def window_tiles(rows: int, vocab: int) -> int | None:
    if vocab != 200064:
        return None
    return _WINDOW_TILES.get(rows)


# --------------------------------------------------------------------------
# One row: the served one-row block reaches the predicate fusion as a 1-D
# bf16 [200064] row, which XLA reduces in 1024-value tiles, each one f32 vreg
# [8, 128] holding values 1024 k + 128 s + l at sublane s, lane l (learned
# on v7x against the served fusion; order mutants differ). Bf16 adds:
#   * per (sublane, lane): tile 0 + tile 1, then tiles 2..195 in ascending
#     order (the padded tail adds +0), then the accumulator's initial +0;
#   * across sublanes: ((s0 + s4) + (s2 + s6)) + ((s1 + s5) + (s3 + s7));
#   * across lanes: one float32 cross-lane sum of sublane 0, rounded to bf16.
#     It is not a plain sequential or tree order, so the kernel takes the
#     same lane sum (`jnp.sum` over the lanes of an [8, 128] float32 value)
#     instead of modelling it; the CPU tests model it with CPU XLA's sum.
# --------------------------------------------------------------------------

ROW_TILE = 8 * VOCAB_TILE
_ONE_ROW_TILES = {200064: 196}


def one_row_tiles(vocab: int) -> int | None:
    return _ONE_ROW_TILES.get(vocab)


def xla_order_known(rows: int, vocab: int) -> bool:
    """Whether the kernel has XLA's reduce order for a bf16 [rows, vocab] search."""
    if rows == 1:
        return one_row_tiles(vocab) is not None
    return window_tiles(rows, vocab) is not None


def _rb(v):
    """Round f32 to bf16 (RNE), kept as f32."""
    return v.astype(jnp.bfloat16).astype(jnp.float32)


def _lane_reduce(acc):
    """XLA's cross-lane order (bf16 adds) on ``[rb, 128]`` bf16 values held
    in f32; the row sums in lane 0."""
    c = acc
    for q in range(1, 16):
        c = _rb(c + pltpu.roll(acc, VOCAB_TILE - 8 * q, 1))
    for s in (4, 2, 1):
        c = _rb(c + pltpu.roll(c, VOCAB_TILE - s, 1))
    return c


def _masses(x_ref, thrs, *, ntiles, win, unroll, cmax=None, chunk=8, native=False,
            packed=False):
    """bf16-rounded masses (f32, lane-replicated ``[rb, 128]``) of the rows'
    values ``>= thr`` for each ``thr`` in ``thrs``, in XLA's order. One pass
    over the tiles: the windows' (and thresholds') independent accumulation
    chains advance together, each still summing its tiles in ascending order.

    ``cmax`` (SMEM, optional): per chunk of ``chunk`` tiles (same offset in
    every window) the max over the chunk's values. A chunk whose max is below
    every threshold adds only +0.0 to each accumulator, so it is skipped:
    the sums are unchanged bit for bit.

    ``packed``: ``x_ref`` uint32 [rb, vocab], each word one bf16 value in
    both halves, and two thresholds per bf16 vreg (`_pack_thresholds`): bf16
    compares against the thresholds' bf16 ceilings and bf16 adds, as in
    `_masses_1row_packed`."""
    if packed != (x_ref.dtype == jnp.uint32):
        raise ValueError(f"packed={packed} takes {'uint32' if packed else 'bf16'} rows")
    rb = x_ref.shape[0]
    starts = list(range(0, ntiles, win))
    lens = [min(win, ntiles - st) for st in starts]
    nw = len(starts)
    ops = _pack_thresholds(thrs) if packed else thrs
    nt = len(ops)

    if packed:
        def load(c):
            start = pl.multiple_of(c * VOCAB_TILE, VOCAB_TILE)
            return pltpu.bitcast(x_ref[:, pl.ds(start, VOCAB_TILE)], jnp.bfloat16)
    else:
        def load(c):
            start = pl.multiple_of(c * VOCAB_TILE, VOCAB_TILE)
            return x_ref[:, pl.ds(start, VOCAB_TILE)].astype(jnp.float32)

    if packed:
        def sel(x, t):
            return jnp.where(x >= t, x, jnp.zeros_like(x))

        def add(a, b):
            return a + b
    elif native:  # bf16 accumulators, native bf16 adds
        def sel(x, t):
            return jnp.where(x >= t, x, 0.0).astype(jnp.bfloat16)

        def add(a, b):
            return a + b
    else:  # f32 add of two bf16 values, rounded to bf16
        def sel(x, t):
            return jnp.where(x >= t, x, 0.0)

        def add(a, b):
            return _rb(a + b)

    def add_tile(accs, ws, i):
        accs = list(accs)
        for w in ws:
            x = load(starts[w] + i)
            for t in range(nt):
                accs[w * nt + t] = add(accs[w * nt + t], sel(x, ops[t]))
        return tuple(accs)

    def step(ws):
        return lambda i, accs: add_tile(accs, ws, i)

    accs = []
    for w in range(nw):
        x = load(starts[w])
        accs += [sel(x, t) for t in ops]
    accs = tuple(accs)
    short = min(lens)
    first = 1
    if cmax is not None:
        nchunks = (short - 1) // chunk
        tmin = thrs[0]
        for t in thrs[1:]:
            tmin = jnp.minimum(tmin, t)
        tmin = jnp.min(tmin)

        def chunk_body(j, accs):
            def run(accs):
                for k in range(chunk):
                    accs = add_tile(accs, range(nw), 1 + j * chunk + k)
                return accs

            # skip only when provably below (NaN max or threshold: run)
            return lax.cond(cmax[j] < tmin, lambda a: a, run, accs)

        accs = lax.fori_loop(0, nchunks, chunk_body, accs)
        first = 1 + nchunks * chunk
    accs = lax.fori_loop(first, short, step(range(nw)), accs, unroll=unroll)
    longer = [w for w in range(nw) if lens[w] > short]
    if longer:
        accs = lax.fori_loop(short, max(lens), step(longer), accs, unroll=unroll)
    totals = []
    for t in range(nt):
        if packed:
            total = accs[t]
            for w in range(1, nw):
                total = total + accs[w * nt + t]
            totals += _unpack_halves(total)
            continue
        total = accs[t].astype(jnp.float32)
        for w in range(1, nw):
            total = _rb(total + accs[w * nt + t].astype(jnp.float32))
        totals.append(total)
    out = []
    for total in totals[: len(thrs)]:
        m = _lane_reduce(total)[:, :1]
        out.append(jnp.broadcast_to(m, (rb, VOCAB_TILE)))
    return out


def _masses_1row(x_ref, thrs, *, ntiles, unroll, native=False):
    """`_masses` for one row in XLA's one-row order (above): the bf16-rounded
    mass (f32 [1, 1]) of the row's values ``>= thr`` per ``thr`` (f32
    [1, 128]) in ``thrs``. ``x_ref``: bf16 [8 * ntiles, 128], the row as
    128-value rows, zero padded; tiles 2n and 2n+1 are one [16, 128] load.
    The thresholds' accumulation chains advance together. ``native``: bf16
    accumulators and bf16 adds (one rounding of the exact sum, which equals
    the float32 add's double rounding for two bf16 values)."""

    def load(n):
        start = pl.multiple_of(n * 16, 16)
        return x_ref[pl.ds(start, 16), :].astype(jnp.float32)

    if native:
        def sel(v, t):
            return jnp.where(v >= t, v, 0.0).astype(jnp.bfloat16)

        def add(a, b):
            return a + b
    else:
        def sel(v, t):
            return jnp.where(v >= t, v, 0.0)

        def add(a, b):
            return _rb(a + b)

    v = load(0)
    accs = tuple(add(sel(v[:8], t), sel(v[8:], t)) for t in thrs)

    def body(n, accs):
        v = load(n)
        lo, hi = v[:8], v[8:]
        return tuple(add(add(a, sel(lo, t)), sel(hi, t)) for a, t in zip(accs, thrs))

    accs = lax.fori_loop(1, ntiles // 2, body, accs, unroll=unroll)
    out = []
    for a in accs:
        a = _rb(a.astype(jnp.float32) + 0.0)
        for s in (4, 2, 1):
            a = _rb(a + pltpu.roll(a, s, 0))
        out.append(_rb(jnp.sum(a, axis=1, keepdims=True))[:1])
    return out


def _bf16_ceil_bits(t):
    """High 16 bits of the smallest bf16 >= finite f32 ``t`` (for bf16 ``x``,
    ``f32(x) >= t`` iff ``x >= that bf16``), in the high half of a uint32."""
    bits = lax.bitcast_convert_type(t, jnp.uint32)
    up = ((bits & jnp.uint32(0xFFFF)) != 0) & ((bits >> 31) == 0)
    step = jnp.where(up, jnp.uint32(0x10000), jnp.uint32(0))
    return (bits & jnp.uint32(0xFFFF0000)) + step


def _pack_thresholds(thrs):
    """Thresholds (f32 [r, 128]) two per bf16 [2r, 128] vreg: the first's
    bf16 ceiling in the high halves of the words, the second's in the low
    halves (an odd count repeats the last)."""
    out = []
    for i in range(0, len(thrs), 2):
        a, b = thrs[i], thrs[min(i + 1, len(thrs) - 1)]
        w = _bf16_ceil_bits(a) | (_bf16_ceil_bits(b) >> 16)
        out.append(pltpu.bitcast(w, jnp.bfloat16))
    return out


def _unpack_halves(acc):
    """A packed bf16 accumulator's two chains as f32: high halves, low halves."""
    u = pltpu.bitcast(acc, jnp.uint32)
    halves = (u & jnp.uint32(0xFFFF0000), u << 16)
    return [lax.bitcast_convert_type(h, jnp.float32) for h in halves]


def _masses_1row_packed(x_ref, thrs, *, ntiles, unroll):
    """`_masses_1row` (bf16 adds) with two thresholds per bf16 vreg:
    ``x_ref`` uint32 [8 * ntiles, 128], each word one bf16 value in both
    halves (`_one_row_call`), so a tile is one [16, 128] bf16 vreg whose two
    halves run two thresholds' chains. Compares are bf16 against each
    threshold's bf16 ceiling; every add is the same bf16 add."""

    def load(k):
        start = pl.multiple_of(k * 8, 8)
        return pltpu.bitcast(x_ref[pl.ds(start, 8), :], jnp.bfloat16)

    ts = _pack_thresholds([jnp.broadcast_to(t, (8, VOCAB_TILE)) for t in thrs])

    def sel(x, t):
        return jnp.where(x >= t, x, jnp.zeros_like(x))

    x0, x1 = load(0), load(1)
    accs = tuple(sel(x0, t) + sel(x1, t) for t in ts)

    def body(k, accs):
        x = load(k)
        return tuple(a + sel(x, t) for a, t in zip(accs, ts))

    accs = lax.fori_loop(2, ntiles, body, accs, unroll=unroll)
    out = []
    for a in accs:
        for v in _unpack_halves(a):
            v = _rb(v + 0.0)
            for s in (4, 2, 1):
                v = _rb(v + pltpu.roll(v, s, 0))
            out.append(_rb(jnp.sum(v, axis=1, keepdims=True))[:1])
    return out[: len(thrs)]


def _masses_1row_any(x_ref, thrs, *, packed, native, **kw):
    if packed:
        return _masses_1row_packed(x_ref, thrs, **kw)
    return _masses_1row(x_ref, thrs, native=native, **kw)


def _kernel_1row(p_ref, x_ref, o_ref, *, depth, ntiles, unroll, native, packed):
    """The 17-step search for one row: p_ref / o_ref f32 [1, 128] (top_p and
    the threshold, lane-replicated), x_ref as in `_masses_1row`."""
    p = p_ref[...]
    kw = dict(ntiles=ntiles, unroll=unroll, native=native, packed=packed)
    o_ref[...] = spec_search(
        (1, VOCAB_TILE),
        lambda thrs: [m < p for m in _masses_1row_any(x_ref, thrs, **kw)],
        depth,
    )


def _mass_kernel_1row(t_ref, x_ref, o_ref, *, ntiles, unroll, native, packed):
    kw = dict(ntiles=ntiles, unroll=unroll, native=native, packed=packed)
    mass = _masses_1row_any(x_ref, [t_ref[...]], **kw)[0]
    o_ref[...] = jnp.broadcast_to(mass, (1, VOCAB_TILE))


def _one_row_call(kernel, vec, probs, interpret, packed, **kw):
    """``kernel`` on the bf16 [1, vocab] row laid out as `_masses_1row`
    (``packed``: `_masses_1row_packed`) takes it, with ``vec`` (f32 [1])
    lane-replicated; f32 [1]."""
    vocab = probs.shape[1]
    ntiles = one_row_tiles(vocab)
    if ntiles is None or probs.dtype != jnp.bfloat16:
        raise ValueError(f"no XLA order for bf16 {probs.shape}")
    rows128 = vocab // VOCAB_TILE
    x = jnp.pad(probs.reshape(rows128, VOCAB_TILE), ((0, ntiles * 8 - rows128), (0, 0)))
    if packed:
        x = pack_rows(x)
    kw["packed"] = packed
    v2 = jnp.broadcast_to(vec.astype(jnp.float32)[:, None], (1, VOCAB_TILE))
    return pl.pallas_call(
        functools.partial(kernel, ntiles=ntiles, **kw),
        out_shape=jax.ShapeDtypeStruct((1, VOCAB_TILE), jnp.float32),
        interpret=interpret,
    )(v2, x)[:, 0]


def _chunk_max(x_ref, cmax, *, ntiles, win, chunk):
    """``cmax[j]``: max of the values in tiles ``1 + j*chunk ..`` (+chunk) of
    every window (the chunks `_masses` may skip)."""
    starts = list(range(0, ntiles, win))
    short = min(min(win, ntiles - st) for st in starts)

    def body(j, _):
        m = None
        for st in starts:
            for k in range(chunk):
                c = st + 1 + j * chunk + k
                start = pl.multiple_of(c * VOCAB_TILE, VOCAB_TILE)
                v = x_ref[:, pl.ds(start, VOCAB_TILE)].astype(jnp.float32)
                m = v if m is None else jnp.maximum(m, v)
        cmax[j] = jnp.max(m)
        return 0

    lax.fori_loop(0, (short - 1) // chunk, body, 0)


def _steps(low_bits=LOW_BITS):
    """`search`'s steps as (key(cur), update(cur, pred: python bool))."""
    mask = (1 << low_bits) - 1
    st = [(lambda c: c, lambda c, b: c | jnp.int32(INT32_MIN) if b else c)]
    for i in range(31 - low_bits):
        bit = 1 << (30 - i)
        st.append((lambda c, bit=bit: c | jnp.int32(bit),
                   lambda c, b, bit=bit: c if b else c | jnp.int32(bit)))
    st.append((lambda c: c | jnp.int32(mask),
               lambda c, b: c | jnp.where(c < 0, jnp.int32(mask - 1), jnp.int32(0))
               if b else c | jnp.int32(mask)))
    return st


def spec_search(rows_shape, masses_lt_p, depth: int):
    """`search` evaluating ``depth`` consecutive steps per pass: every key
    the bit-by-bit search could test in those steps (``2**depth - 1``) is
    evaluated at once, then the path the search takes is selected. Same
    keys tested, same decisions, same result as `search` for any predicate."""
    one = jnp.int32(1)

    def preds(keys):
        bits = [_key_to_bits(k) for k in keys]
        thrs = [lax.bitcast_convert_type(b, jnp.float32) for b in bits]
        lts = masses_lt_p(thrs)
        out = []
        for b, lt in zip(bits, lts):
            finite = jnp.where((b & jnp.int32(EXP_BITS)) != jnp.int32(EXP_BITS), one, jnp.int32(0))
            lti = jnp.where(lt, one, jnp.int32(0))
            nonneg = jnp.where(b >= 0, one, jnp.int32(0))
            out.append(finite * lti + (one - finite) * nonneg)
        return out

    steps = _steps()
    cur = jnp.zeros(rows_shape, jnp.int32)
    for g in range(0, len(steps), depth):
        grp = steps[g : g + depth]
        nodes = [((), cur)]  # (path, cur at node) breadth-first
        keys, paths = [], []
        frontier = [((), cur)]
        leaves = {}
        for lvl, (key, upd) in enumerate(grp):
            nxt = []
            for path, c in frontier:
                keys.append(key(c)); paths.append(path)
                for b in (False, True):
                    nxt.append((path + (b,), upd(c, b)))
            frontier = nxt
        leaves = dict(frontier)
        pr = dict(zip(paths, preds(keys)))

        def value(path):
            if path in leaves:
                return leaves[path]
            t = pr[path]
            return t * value(path + (True,)) + (one - t) * value(path + (False,))

        cur = value(())
    return lax.bitcast_convert_type(_key_to_bits(cur), jnp.float32)


def _kernel(
    p_ref, x_ref, o_ref, *scratch, depth, f32, skip, chunk, native, packed=False, **kw
):
    if packed and (f32 or skip):
        raise ValueError("packed thresholds take no f32 copy and no chunk skipping")
    rb = x_ref.shape[0]
    src = x_ref
    scratch = list(scratch)
    if f32:
        xf = scratch.pop(0)
        ntiles = kw["ntiles"]

        def cp(c, _):
            start = pl.multiple_of(c * VOCAB_TILE, VOCAB_TILE)
            xf[:, pl.ds(start, VOCAB_TILE)] = x_ref[:, pl.ds(start, VOCAB_TILE)].astype(jnp.float32)
            return 0

        lax.fori_loop(0, ntiles, cp, 0, unroll=8)
        src = xf
    cmax = None
    if skip:
        cmax = scratch.pop(0)
        _chunk_max(src, cmax, ntiles=kw["ntiles"], win=kw["win"], chunk=chunk)
    p = p_ref[...]
    o_ref[...] = spec_search(
        (rb, VOCAB_TILE),
        lambda thrs: [
            m < p
            for m in _masses(
                src, thrs, cmax=cmax, chunk=chunk, native=native, packed=packed, **kw
            )
        ],
        depth,
    )


def _mass_kernel(
    t_ref, x_ref, o_ref, *scratch, depth, f32, skip, chunk, native, packed=False, **kw
):
    o_ref[...] = _masses(x_ref, [t_ref[...]], native=native, packed=packed, **kw)[0]


def pack_rows(probs):
    """bf16 [rows, n] -> uint32 [rows, n], each word the value in both halves:
    the probabilities' layout for a ``packed`` configuration."""
    u = lax.bitcast_convert_type(probs, jnp.uint16).astype(jnp.uint32)
    return u * jnp.uint32(0x10001)


def _scratch(block_rows, vocab, f32, skip, chunk):
    scratch = [pltpu.VMEM((block_rows, vocab), jnp.float32)] if f32 else []
    if skip:
        scratch.append(pltpu.SMEM((vocab // VOCAB_TILE // chunk + 1,), jnp.float32))
    return scratch


def _call(kernel, vec, probs, block_rows, interpret, f32=False, skip=False, chunk=8,
          native=False, packed=False, **kw):
    rows, vocab = probs.shape
    scratch = _scratch(block_rows, vocab, f32, skip, chunk)
    v2 = jnp.broadcast_to(vec.astype(jnp.float32)[:, None], (rows, VOCAB_TILE))
    if packed:
        probs = pack_rows(probs)
    return pl.pallas_call(
        functools.partial(kernel, f32=f32, skip=skip, chunk=chunk, native=native,
                          packed=packed, **kw),
        grid=(rows // block_rows,),
        in_specs=[
            pl.BlockSpec((block_rows, VOCAB_TILE), lambda i: (i, 0)),
            pl.BlockSpec((block_rows, vocab), lambda i: (i, 0)),
        ],
        out_specs=pl.BlockSpec((block_rows, VOCAB_TILE), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct((rows, VOCAB_TILE), jnp.float32),
        scratch_shapes=scratch,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",), vmem_limit_bytes=56 << 20
        ),
        interpret=interpret,
    )(v2, probs)[:, 0]


def _params(probs, block_rows, win):
    rows, vocab = probs.shape
    win = win or window_tiles(rows, vocab)
    if win is None or rows % block_rows or probs.dtype != jnp.bfloat16:
        raise ValueError(f"no XLA order for bf16 {probs.shape}")
    return dict(ntiles=vocab // VOCAB_TILE, win=win)


# Served defaults per row count. v7x, with the probs' materialization, vs
# XLA's 17 calls: packed, depth 3: 2 rows 24.1 vs 54.8 us, 8: 26.8 vs 55.2,
# 16: 45.9 vs 57.7, 32: 80.0 vs 110.6 (the earlier unpacked depth-2
# defaults: 34.4, 37.2, 50.1, 90.9). 24 rows keep the exos-timed defaults.
_DEFAULTS = {
    2: dict(block_rows=2, depth=3, unroll=16, f32=False, skip=False, chunk=8,
            native=True, packed=True),
    8: dict(block_rows=8, depth=3, unroll=16, f32=False, skip=False, chunk=8,
            native=True, packed=True),
    16: dict(block_rows=16, depth=3, unroll=16, f32=False, skip=False, chunk=8,
             native=True, packed=True),
    24: dict(block_rows=8, depth=2, unroll=8, f32=False, skip=False, chunk=8,
             native=True, packed=False),
    32: dict(block_rows=16, depth=3, unroll=16, f32=False, skip=False, chunk=8,
             native=True, packed=True),
}
# Row counts the served op takes (faster than XLA's 17 calls on exos; 24
# rows is slower and is not a request bucket).
SERVE_ROWS = (1, 2, 8, 16, 32)
# One row (`_kernel_1row`): v7x 6.0 us with the probs' materialization vs
# XLA's 17 calls 32.0 us (unpacked bf16 adds, depth 2: 7.5).
ONE_ROW_DEFAULTS = dict(depth=3, unroll=16, native=True, packed=True)


def vmem_mass(
    probs, thr, *, block_rows=8, unroll=8, win=None, native=False, packed=False,
    interpret=False,
):
    """One mass per row (f32 holding the bf16 value): the probe/test hook."""
    if probs.shape[0] == 1:
        return _one_row_call(_mass_kernel_1row, thr, probs, interpret, packed,
                             unroll=unroll, native=native)
    kw = _params(probs, block_rows, win)
    return _call(_mass_kernel, thr, probs, block_rows, interpret, unroll=unroll, depth=1,
                 native=native, packed=packed, **kw)


@dataclasses.dataclass(frozen=True)
class ThresholdConfig:
    """`vmem_threshold`'s static configuration for ``rows`` x ``vocab`` bf16
    probabilities (`threshold_config`); hashable."""
    rows: int
    vocab: int
    block_rows: int
    depth: int
    unroll: int
    f32: bool
    skip: bool
    chunk: int
    native: bool
    ntiles: int
    win: int
    packed: bool = False

    def body_kw(self) -> dict:
        return dict(depth=self.depth, f32=self.f32, skip=self.skip, chunk=self.chunk,
                    native=self.native, unroll=self.unroll, ntiles=self.ntiles,
                    win=self.win, packed=self.packed)


def threshold_config(
    rows: int, vocab: int = 200064, *, block_rows: int | None = None,
    unroll: int | None = None, depth: int | None = None, f32: bool | None = None,
    skip: bool | None = None, chunk: int | None = None, native: bool | None = None,
    win: int | None = None, packed: bool | None = None,
) -> ThresholdConfig:
    """The served per-row-count defaults (`_DEFAULTS`) with any override, and
    XLA's window for ``rows`` (the whole call's row count, not the block's).
    Raises ValueError where no XLA order is known."""
    d = dict(_DEFAULTS.get(rows, _DEFAULTS[8]))
    for k, v in dict(block_rows=block_rows, unroll=unroll, depth=depth, f32=f32,
                     skip=skip, chunk=chunk, native=native, packed=packed).items():
        if v is not None:
            d[k] = v
    win = win or window_tiles(rows, vocab)
    if win is None or rows % d["block_rows"]:
        raise ValueError(f"no XLA order for bf16 {(rows, vocab)}")
    return ThresholdConfig(rows=rows, vocab=vocab, ntiles=vocab // VOCAB_TILE, win=win, **d)


def threshold_scratch(cfg: ThresholdConfig) -> list:
    """`threshold_body`'s scratch, in order: with ``f32`` a VMEM f32
    [block_rows, vocab] copy of the block; with ``skip`` an SMEM f32
    [vocab / 128 / chunk + 1] chunk-max table. Empty at the served defaults."""
    return _scratch(cfg.block_rows, cfg.vocab, cfg.f32, cfg.skip, cfg.chunk)


def threshold_body(cfg: ThresholdConfig, p_ref, x_ref, o_ref, *scratch):
    """`vmem_threshold`'s kernel on one block of ``cfg.block_rows`` rows inside
    a parent kernel (same ops, same bits): p_ref f32 [block_rows, 128] (each
    row's top_p broadcast over the lanes), x_ref bf16 [block_rows, vocab]
    probabilities (``cfg.packed``: their `pack_rows`, uint32), o_ref f32
    [block_rows, 128] (the row's threshold in every
    lane), all VMEM; ``scratch`` the refs of `threshold_scratch(cfg)` (fully
    rewritten before use, so shareable across blocks and calls)."""
    _kernel(p_ref, x_ref, o_ref, *scratch, **cfg.body_kw())


def threshold_in_parent(cfg: ThresholdConfig, p_ref, x_ref, o_ref, scratch=None):
    """`vmem_threshold` over all ``cfg.rows`` rows (the served grid's blocks
    in order): p_ref / o_ref f32 [rows, 128], x_ref bf16 [rows, vocab]
    (``cfg.packed``: uint32, `pack_rows`).
    ``scratch``: the refs of `threshold_scratch(cfg)`, or None to allocate
    them with pl.run_scoped (nothing to allocate at the served defaults)."""
    b = cfg.block_rows

    def run(*scr):
        for i in range(cfg.rows // b):
            rs = pl.ds(i * b, b)
            threshold_body(cfg, p_ref.at[rs], x_ref.at[rs], o_ref.at[rs], *scr)

    shapes = threshold_scratch(cfg)
    if scratch is None and shapes:
        pl.run_scoped(run, *shapes)
    else:
        run(*(scratch or ()))


def vmem_threshold(
    probs: jax.Array, p: jax.Array, *, block_rows: int | None = None,
    unroll: int | None = None, depth: int | None = None, f32: bool | None = None,
    skip: bool | None = None, chunk: int | None = None, native: bool | None = None,
    win: int | None = None, packed: bool | None = None, interpret: bool = False,
) -> jax.Array:
    """`served_threshold` in one Pallas call: f32 ``[rows]``. The kernel is
    `threshold_body` per block of the grid."""
    rows, vocab = probs.shape
    if probs.dtype != jnp.bfloat16:
        raise ValueError(f"no XLA order for bf16 {probs.shape}")
    if rows == 1:
        kw = dict(depth=depth, unroll=unroll, native=native, packed=packed)
        kw = {**ONE_ROW_DEFAULTS, **{k: v for k, v in kw.items() if v is not None}}
        return _one_row_call(_kernel_1row, p, probs, interpret, **kw)
    cfg = threshold_config(rows, vocab, block_rows=block_rows, unroll=unroll, depth=depth,
                           f32=f32, skip=skip, chunk=chunk, native=native, win=win,
                           packed=packed)
    v2 = jnp.broadcast_to(p.astype(jnp.float32)[:, None], (rows, VOCAB_TILE))
    x = pack_rows(probs) if cfg.packed else probs
    b = cfg.block_rows
    return pl.pallas_call(
        # `threshold_body`'s `_kernel` itself (served Mosaic module name kept).
        functools.partial(_kernel, **cfg.body_kw()),
        grid=(rows // b,),
        in_specs=[
            pl.BlockSpec((b, VOCAB_TILE), lambda i: (i, 0)),
            pl.BlockSpec((b, vocab), lambda i: (i, 0)),
        ],
        out_specs=pl.BlockSpec((b, VOCAB_TILE), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct((rows, VOCAB_TILE), jnp.float32),
        scratch_shapes=threshold_scratch(cfg),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",), vmem_limit_bytes=56 << 20
        ),
        interpret=interpret,
    )(v2, x)[:, 0]


def _rb_np(x):
    b = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
    r = ((b + 0x7FFF + ((b >> 16) & 1)) >> 16).astype(np.uint32) << 16
    return r.astype(np.uint32).view(np.float32)


def model_mass_np(w: np.ndarray, win: int) -> np.ndarray:
    """numpy model of the order above (bf16 adds; returns the bf16 mass as
    f32), ``w`` the selected bf16 values ``[n, 200064]``."""
    n = w.shape[0]
    t = _rb_np(w).reshape(n, -1, VOCAB_TILE)
    total = None
    for s in range(0, t.shape[1], win):
        acc = t[:, s].copy()
        for c in range(s + 1, min(s + win, t.shape[1])):
            acc = _rb_np(acc + t[:, c])
        total = acc if total is None else _rb_np(total + acc)
    g = total.reshape(n, 16, 8)
    ch = g[:, 0]
    for q in range(1, 16):
        ch = _rb_np(ch + g[:, q])
    for s in (4, 2, 1):
        ch = _rb_np(ch[:, :s] + ch[:, s : 2 * s])
    return ch[:, 0]


def model_mass_1row_np(w: np.ndarray, lane_sum=None) -> np.ndarray:
    """numpy model of the one-row order (bf16 mass as f32), ``w`` the
    selected bf16 values ``[200064]``. ``lane_sum``: f32 [128] -> f32, the
    cross-lane sum (default: exact, in float64)."""
    ntiles = _ONE_ROW_TILES[w.shape[-1]]
    t = np.zeros(ntiles * ROW_TILE, np.float32)
    t[: w.shape[-1]] = _rb_np(w)
    t = t.reshape(ntiles, 8, VOCAB_TILE)
    acc = _rb_np(t[0] + t[1])
    for k in range(2, ntiles):
        acc = _rb_np(acc + t[k])
    a = _rb_np(acc + np.float32(0))

    def pair(i, j):
        return _rb_np(a[i] + a[j])

    lanes = _rb_np(_rb_np(pair(0, 4) + pair(2, 6)) + _rb_np(pair(1, 5) + pair(3, 7)))
    if lane_sum is None:
        return _rb_np(np.float32(lanes.astype(np.float64).sum()))
    return _rb_np(np.float32(lane_sum(lanes)))
