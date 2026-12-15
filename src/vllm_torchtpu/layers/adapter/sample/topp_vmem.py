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
    """The served predicate's fusion: bf16 ``[rows]`` mass of ``probs >= thr``."""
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
# (learned on v7x with a +2^30 / -2^30 / +1 triplet oracle and checked
# bit for bit; vmemk/NOTES.md). Every add is float32, one bfloat16 rounding
# at the end:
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
_WINDOW_TILES = {8: 782, 16: 521, 24: 313, 32: 521}


def window_tiles(rows: int, vocab: int) -> int | None:
    if vocab != 200064:
        return None
    return _WINDOW_TILES.get(rows)


def _lane_reduce(acc):
    """XLA's cross-lane order on f32 ``[rb, 128]``; the row sums in lane 0."""
    c = acc
    for q in range(1, 16):
        c = c + pltpu.roll(acc, VOCAB_TILE - 8 * q, 1)
    for s in (4, 2, 1):
        c = c + pltpu.roll(c, VOCAB_TILE - s, 1)
    return c


def _masses(x_ref, thrs, *, ntiles, win, unroll):
    """bf16-rounded masses (f32, lane-replicated ``[rb, 128]``) of the rows'
    values ``>= thr`` for each ``thr`` in ``thrs``, in XLA's order. One pass
    over the tiles: the windows' (and thresholds') independent accumulation
    chains advance together, each still summing its tiles in ascending order."""
    rb = x_ref.shape[0]
    starts = list(range(0, ntiles, win))
    lens = [min(win, ntiles - st) for st in starts]
    nt = len(thrs)

    def load(c):
        start = pl.multiple_of(c * VOCAB_TILE, VOCAB_TILE)
        return x_ref[:, pl.ds(start, VOCAB_TILE)].astype(jnp.float32)

    def sel(x, t):
        return jnp.where(x >= t, x, 0.0)

    def step(ws):
        def body(i, accs):
            accs = list(accs)
            for w in ws:
                x = load(starts[w] + i)
                for t in range(nt):
                    accs[w * nt + t] = accs[w * nt + t] + sel(x, thrs[t])
            return tuple(accs)

        return body

    accs = []
    for w in range(len(starts)):
        x = load(starts[w])
        accs += [sel(x, t) for t in thrs]
    accs = tuple(accs)
    short = min(lens)
    accs = lax.fori_loop(1, short, step(range(len(starts))), accs, unroll=unroll)
    longer = [w for w in range(len(starts)) if lens[w] > short]
    if longer:
        accs = lax.fori_loop(short, max(lens), step(longer), accs, unroll=unroll)
    out = []
    for t in range(nt):
        total = accs[t]
        for w in range(1, len(starts)):
            total = total + accs[w * nt + t]
        m = _lane_reduce(total)[:, :1]
        m = m.astype(jnp.bfloat16).astype(jnp.float32)
        out.append(jnp.broadcast_to(m, (rb, VOCAB_TILE)))
    return out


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


def _kernel(p_ref, x_ref, o_ref, *scratch, depth, f32, **kw):
    rb = x_ref.shape[0]
    src = x_ref
    if f32:
        (xf,) = scratch
        ntiles = kw["ntiles"]

        def cp(c, _):
            start = pl.multiple_of(c * VOCAB_TILE, VOCAB_TILE)
            xf[:, pl.ds(start, VOCAB_TILE)] = x_ref[:, pl.ds(start, VOCAB_TILE)].astype(jnp.float32)
            return 0

        lax.fori_loop(0, ntiles, cp, 0, unroll=8)
        src = xf
    p = p_ref[...]
    o_ref[...] = spec_search(
        (rb, VOCAB_TILE), lambda thrs: [m < p for m in _masses(src, thrs, **kw)], depth
    )


def _mass_kernel(t_ref, x_ref, o_ref, *scratch, depth, f32, **kw):
    o_ref[...] = _masses(x_ref, [t_ref[...]], **kw)[0]


def _call(kernel, vec, probs, block_rows, interpret, f32=False, **kw):
    rows, vocab = probs.shape
    v2 = jnp.broadcast_to(vec.astype(jnp.float32)[:, None], (rows, VOCAB_TILE))
    return pl.pallas_call(
        functools.partial(kernel, f32=f32, **kw),
        grid=(rows // block_rows,),
        in_specs=[
            pl.BlockSpec((block_rows, VOCAB_TILE), lambda i: (i, 0)),
            pl.BlockSpec((block_rows, vocab), lambda i: (i, 0)),
        ],
        out_specs=pl.BlockSpec((block_rows, VOCAB_TILE), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct((rows, VOCAB_TILE), jnp.float32),
        scratch_shapes=[pltpu.VMEM((block_rows, vocab), jnp.float32)] if f32 else [],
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


# Served defaults per row count (exos timing, vmemk/NOTES.md).
_DEFAULTS = {8: dict(block_rows=8, depth=2, unroll=4, f32=False)}


def vmem_mass(probs, thr, *, block_rows=8, unroll=8, win=None, interpret=False):
    """One mass per row (f32 holding the bf16 value): the probe/test hook."""
    kw = _params(probs, block_rows, win)
    return _call(_mass_kernel, thr, probs, block_rows, interpret, unroll=unroll, depth=1, **kw)


def vmem_threshold(
    probs: jax.Array, p: jax.Array, *, block_rows: int | None = None,
    unroll: int | None = None, depth: int | None = None, f32: bool | None = None,
    win: int | None = None, interpret: bool = False,
) -> jax.Array:
    """`served_threshold` in one Pallas call: f32 ``[rows]``."""
    d = dict(_DEFAULTS.get(probs.shape[0], _DEFAULTS[8]))
    for k, v in dict(block_rows=block_rows, unroll=unroll, depth=depth, f32=f32).items():
        if v is not None:
            d[k] = v
    kw = _params(probs, d["block_rows"], win)
    return _call(_kernel, p, probs, d["block_rows"], interpret, f32=d["f32"],
                 unroll=d["unroll"], depth=d["depth"], **kw)


def model_mass_np(w: np.ndarray, win: int) -> np.ndarray:
    """numpy float32 model of the order above (before bf16 rounding), ``w``
    the selected values ``[n, 200064]``."""
    n = w.shape[0]
    t = w.astype(np.float32).reshape(n, -1, VOCAB_TILE)
    total = None
    for s in range(0, t.shape[1], win):
        acc = t[:, s].copy()
        for c in range(s + 1, min(s + win, t.shape[1])):
            acc = acc + t[:, c]
        total = acc if total is None else total + acc
    g = total.reshape(n, 16, 8)
    ch = g[:, 0]
    for q in range(1, 16):
        ch = ch + g[:, q]
    for s in (4, 2, 1):
        ch = ch[:, :s] + ch[:, s : 2 * s]
    return ch[:, 0]
