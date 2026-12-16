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
_WINDOW_TILES = {8: 782, 16: 521, 24: 313, 32: 521}


def window_tiles(rows: int, vocab: int) -> int | None:
    if vocab != 200064:
        return None
    return _WINDOW_TILES.get(rows)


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


def _masses(x_ref, thrs, *, ntiles, win, unroll, cmax=None, chunk=8, native=False):
    """bf16-rounded masses (f32, lane-replicated ``[rb, 128]``) of the rows'
    values ``>= thr`` for each ``thr`` in ``thrs``, in XLA's order. One pass
    over the tiles: the windows' (and thresholds') independent accumulation
    chains advance together, each still summing its tiles in ascending order.

    ``cmax`` (SMEM, optional): per chunk of ``chunk`` tiles (same offset in
    every window) the max over the chunk's values. A chunk whose max is below
    every threshold adds only +0.0 to each accumulator, so it is skipped:
    the sums are unchanged bit for bit."""
    rb = x_ref.shape[0]
    starts = list(range(0, ntiles, win))
    lens = [min(win, ntiles - st) for st in starts]
    nt = len(thrs)
    nw = len(starts)

    def load(c):
        start = pl.multiple_of(c * VOCAB_TILE, VOCAB_TILE)
        return x_ref[:, pl.ds(start, VOCAB_TILE)].astype(jnp.float32)

    if native:  # bf16 accumulators, native bf16 adds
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
                accs[w * nt + t] = add(accs[w * nt + t], sel(x, thrs[t]))
        return tuple(accs)

    def step(ws):
        return lambda i, accs: add_tile(accs, ws, i)

    accs = []
    for w in range(nw):
        x = load(starts[w])
        accs += [sel(x, t) for t in thrs]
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
    out = []
    for t in range(nt):
        total = accs[t].astype(jnp.float32)
        for w in range(1, nw):
            total = _rb(total + accs[w * nt + t].astype(jnp.float32))
        m = _lane_reduce(total)[:, :1]
        out.append(jnp.broadcast_to(m, (rb, VOCAB_TILE)))
    return out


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


def _kernel(p_ref, x_ref, o_ref, *scratch, depth, f32, skip, chunk, native, **kw):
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
            m < p for m in _masses(src, thrs, cmax=cmax, chunk=chunk, native=native, **kw)
        ],
        depth,
    )


def _mass_kernel(t_ref, x_ref, o_ref, *scratch, depth, f32, skip, chunk, native, **kw):
    o_ref[...] = _masses(x_ref, [t_ref[...]], native=native, **kw)[0]


def _scratch(block_rows, vocab, f32, skip, chunk):
    scratch = [pltpu.VMEM((block_rows, vocab), jnp.float32)] if f32 else []
    if skip:
        scratch.append(pltpu.SMEM((vocab // VOCAB_TILE // chunk + 1,), jnp.float32))
    return scratch


def _call(kernel, vec, probs, block_rows, interpret, f32=False, skip=False, chunk=8,
          native=False, **kw):
    rows, vocab = probs.shape
    scratch = _scratch(block_rows, vocab, f32, skip, chunk)
    v2 = jnp.broadcast_to(vec.astype(jnp.float32)[:, None], (rows, VOCAB_TILE))
    return pl.pallas_call(
        functools.partial(kernel, f32=f32, skip=skip, chunk=chunk, native=native, **kw),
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


# Served defaults per row count (exos timing, vmemk/NOTES.md).
_DEFAULTS = {
    8: dict(block_rows=8, depth=2, unroll=8, f32=False, skip=False, chunk=8, native=True),
    16: dict(block_rows=16, depth=2, unroll=8, f32=False, skip=False, chunk=8, native=True),
    24: dict(block_rows=8, depth=2, unroll=8, f32=False, skip=False, chunk=8, native=True),
    32: dict(block_rows=16, depth=2, unroll=8, f32=False, skip=False, chunk=8, native=True),
}
# Row counts the served op takes (faster than XLA's 17 calls on exos; 24
# rows is slower and is not a request bucket).
SERVE_ROWS = (8, 16, 32)


def vmem_mass(probs, thr, *, block_rows=8, unroll=8, win=None, native=False, interpret=False):
    """One mass per row (f32 holding the bf16 value): the probe/test hook."""
    kw = _params(probs, block_rows, win)
    return _call(_mass_kernel, thr, probs, block_rows, interpret, unroll=unroll, depth=1,
                 native=native, **kw)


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

    def body_kw(self) -> dict:
        return dict(depth=self.depth, f32=self.f32, skip=self.skip, chunk=self.chunk,
                    native=self.native, unroll=self.unroll, ntiles=self.ntiles, win=self.win)


def threshold_config(
    rows: int, vocab: int = 200064, *, block_rows: int | None = None,
    unroll: int | None = None, depth: int | None = None, f32: bool | None = None,
    skip: bool | None = None, chunk: int | None = None, native: bool | None = None,
    win: int | None = None,
) -> ThresholdConfig:
    """The served per-row-count defaults (`_DEFAULTS`) with any override, and
    XLA's window for ``rows`` (the whole call's row count, not the block's).
    Raises ValueError where no XLA order is known."""
    d = dict(_DEFAULTS.get(rows, _DEFAULTS[8]))
    for k, v in dict(block_rows=block_rows, unroll=unroll, depth=depth, f32=f32,
                     skip=skip, chunk=chunk, native=native).items():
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
    probabilities, o_ref f32 [block_rows, 128] (the row's threshold in every
    lane), all VMEM; ``scratch`` the refs of `threshold_scratch(cfg)` (fully
    rewritten before use, so shareable across blocks and calls)."""
    _kernel(p_ref, x_ref, o_ref, *scratch, **cfg.body_kw())


def threshold_in_parent(cfg: ThresholdConfig, p_ref, x_ref, o_ref, scratch=None):
    """`vmem_threshold` over all ``cfg.rows`` rows (the served grid's blocks
    in order): p_ref / o_ref f32 [rows, 128], x_ref bf16 [rows, vocab].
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
    win: int | None = None, interpret: bool = False,
) -> jax.Array:
    """`served_threshold` in one Pallas call: f32 ``[rows]``. The kernel is
    `threshold_body` per block of the grid."""
    rows, vocab = probs.shape
    if probs.dtype != jnp.bfloat16:
        raise ValueError(f"no XLA order for bf16 {probs.shape}")
    cfg = threshold_config(rows, vocab, block_rows=block_rows, unroll=unroll, depth=depth,
                           f32=f32, skip=skip, chunk=chunk, native=native, win=win)
    v2 = jnp.broadcast_to(p.astype(jnp.float32)[:, None], (rows, VOCAB_TILE))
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
    )(v2, probs)[:, 0]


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
