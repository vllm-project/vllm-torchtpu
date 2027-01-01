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
runs the same 17 steps inside one kernel. Each mass is summed in XLA TPU v7x's
order for that fusion, so every mass, every predicate and the threshold are
bit-identical to the served search.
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
# Reference search helpers (pure JAX).
# --------------------------------------------------------------------------


def xla_mass(probs: jax.Array, thr: jax.Array) -> jax.Array:
    """The served predicate's fusion: bf16 ``[rows]`` mass of ``probs >= thr``.
    Matches torch_tpu numerics when compiled with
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
        finite = jnp.where(
            (bits & jnp.int32(EXP_BITS)) != jnp.int32(EXP_BITS), one, zero_i
        )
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


# --------------------------------------------------------------------------
# XLA TPU v7x's order for the fusion's reduce bf16[R, 200064] -> bf16[R].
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
# on TPU v7x against XLA).
# --------------------------------------------------------------------------

VOCAB_TILE = 128
_WINDOW_TILES = {2: 782, 8: 782, 16: 521, 32: 521}


def window_tiles(rows: int, vocab: int) -> int | None:
    if vocab != 200064:
        return None
    return _WINDOW_TILES.get(rows)


# --------------------------------------------------------------------------
# One row: the served one-row block reaches the predicate fusion as a 1-D
# bf16 [200064] row, which XLA reduces in 1024-value tiles, each one f32 vreg
# [8, 128] holding values 1024 k + 128 s + l at sublane s, lane l. Bf16 adds:
#   * per (sublane, lane): tile 0 + tile 1, then tiles 2..195 in ascending
#     order (the padded tail adds +0), then the accumulator's initial +0;
#   * across sublanes: ((s0 + s4) + (s2 + s6)) + ((s1 + s5) + (s3 + s7));
#   * across lanes: one float32 cross-lane sum of sublane 0, rounded to bf16.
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


def is_supported_tpu_chip() -> bool:
    """Whether the active TPU generation matches the verified v7x reduce-order
    table (`_WINDOW_TILES`, `_ONE_ROW_TILES`)."""
    try:
        info = pltpu.get_tpu_info()
    except (RuntimeError, ValueError):
        return False
    return info.chip_version == pltpu.ChipVersion.TPU_7X


def _vmem_limit_bytes(
    working_bytes: int, overhead_bytes: int, *, interpret: bool = False
) -> int:
    """Bound scoped VMEM tightly to the kernel's working set, capped within
    the active chip's VMEM capacity (7/8 of capacity, at most 56 MiB)."""
    if interpret:
        return working_bytes + overhead_bytes
    cap = int(pltpu.get_tpu_info().vmem_capacity_bytes)
    cap_limit = min(56 << 20, (cap * 7) // 8)
    return min(cap_limit, working_bytes + overhead_bytes)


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


def pack_rows(probs):
    """bf16 [rows, n] -> uint32 [rows, n], each word the value in both halves."""
    u = lax.bitcast_convert_type(probs, jnp.uint16).astype(jnp.uint32)
    return u * jnp.uint32(0x10001)


def _masses_packed(x_ref, thrs, *, ntiles: int, win: int, unroll: int):
    """bf16-rounded masses (f32, lane-replicated ``[rb, 128]``) of the rows'
    values ``>= thr`` for each ``thr`` in ``thrs``, in XLA v7x's order.
    ``x_ref`` is uint32 ``[rb, vocab]`` (`pack_rows`), packing two thresholds
    per bf16 vreg (`_pack_thresholds`)."""
    rb = x_ref.shape[0]
    starts = list(range(0, ntiles, win))
    lens = [min(win, ntiles - st) for st in starts]
    nw = len(starts)
    ops = _pack_thresholds(thrs)
    nt = len(ops)

    def load(c):
        start = pl.multiple_of(c * VOCAB_TILE, VOCAB_TILE)
        return pltpu.bitcast(x_ref[:, pl.ds(start, VOCAB_TILE)], jnp.bfloat16)

    def sel(x, t):
        return jnp.where(x >= t, x, jnp.zeros_like(x))

    def add_tile(accs, ws, i):
        accs = list(accs)
        for w in ws:
            x = load(starts[w] + i)
            for t in range(nt):
                accs[w * nt + t] = accs[w * nt + t] + sel(x, ops[t])
        return tuple(accs)

    def step(ws):
        return lambda i, accs: add_tile(accs, ws, i)

    accs = []
    for w in range(nw):
        x = load(starts[w])
        accs += [sel(x, t) for t in ops]
    accs = tuple(accs)
    short = min(lens)
    accs = lax.fori_loop(1, short, step(range(nw)), accs, unroll=unroll)
    longer = [w for w in range(nw) if lens[w] > short]
    if longer:
        accs = lax.fori_loop(short, max(lens), step(longer), accs, unroll=unroll)
    totals = []
    for t in range(nt):
        total = accs[t]
        for w in range(1, nw):
            total = total + accs[w * nt + t]
        totals += _unpack_halves(total)
    out = []
    for total in totals[: len(thrs)]:
        m = _lane_reduce(total)[:, :1]
        out.append(jnp.broadcast_to(m, (rb, VOCAB_TILE)))
    return out


def _masses_1row_packed(x_ref, thrs, *, ntiles: int, unroll: int):
    """One-row XLA order (bf16 adds) with two thresholds per bf16 vreg:
    ``x_ref`` uint32 ``[8 * ntiles, 128]``, each word one bf16 value in both
    halves (`pack_rows`), so a tile is one ``[16, 128]`` bf16 vreg whose two
    halves run two thresholds' chains."""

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


def _steps(low_bits: int = LOW_BITS):
    """`search`'s steps as (key(cur), update(cur, pred: python bool))."""
    mask = (1 << low_bits) - 1
    st = [(lambda c: c, lambda c, b: c | jnp.int32(INT32_MIN) if b else c)]
    for i in range(31 - low_bits):
        bit = 1 << (30 - i)
        st.append(
            (
                lambda c, bit=bit: c | jnp.int32(bit),
                lambda c, b, bit=bit: c if b else c | jnp.int32(bit),
            )
        )
    st.append(
        (
            lambda c: c | jnp.int32(mask),
            lambda c, b: (
                c | jnp.where(c < 0, jnp.int32(mask - 1), jnp.int32(0))
                if b
                else c | jnp.int32(mask)
            ),
        )
    )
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
            finite = jnp.where(
                (b & jnp.int32(EXP_BITS)) != jnp.int32(EXP_BITS), one, jnp.int32(0)
            )
            lti = jnp.where(lt, one, jnp.int32(0))
            nonneg = jnp.where(b >= 0, one, jnp.int32(0))
            out.append(finite * lti + (one - finite) * nonneg)
        return out

    steps = _steps()
    cur = jnp.zeros(rows_shape, jnp.int32)
    for g in range(0, len(steps), depth):
        grp = steps[g : g + depth]
        keys, paths = [], []
        frontier = [((), cur)]
        for key, upd in grp:
            nxt = []
            for path, c in frontier:
                keys.append(key(c))
                paths.append(path)
                for b in (False, True):
                    nxt.append((path + (b,), upd(c, b)))
            frontier = nxt
        leaves = dict(frontier)
        pr = dict(zip(paths, preds(keys)))

        def value(path, leaves=leaves, pr=pr):
            if path in leaves:
                return leaves[path]
            t = pr[path]
            return t * value(path + (True,), leaves, pr) + (one - t) * value(
                path + (False,), leaves, pr
            )

        cur = value(())
    return lax.bitcast_convert_type(_key_to_bits(cur), jnp.float32)


def _kernel_1row(p_ref, x_ref, o_ref, *, depth: int, ntiles: int, unroll: int):
    """The 17-step search for one row: p_ref / o_ref f32 ``[1, 128]`` (top_p
    and the threshold, lane-replicated), x_ref uint32 ``[8 * ntiles, 128]``."""
    p = p_ref[...]
    o_ref[...] = spec_search(
        (1, VOCAB_TILE),
        lambda thrs: [
            m < p
            for m in _masses_1row_packed(x_ref, thrs, ntiles=ntiles, unroll=unroll)
        ],
        depth,
    )


def _kernel(p_ref, x_ref, o_ref, *, depth: int, ntiles: int, win: int, unroll: int):
    rb = x_ref.shape[0]
    p = p_ref[...]
    o_ref[...] = spec_search(
        (rb, VOCAB_TILE),
        lambda thrs: [
            m < p
            for m in _masses_packed(x_ref, thrs, ntiles=ntiles, win=win, unroll=unroll)
        ],
        depth,
    )


# Served defaults per row count (TPU v7x, packed bf16, depth 3).
_DEFAULTS = {
    2: dict(block_rows=2, depth=3, unroll=16),
    8: dict(block_rows=8, depth=3, unroll=16),
    16: dict(block_rows=16, depth=3, unroll=16),
    32: dict(block_rows=16, depth=3, unroll=16),
}
SERVE_ROWS = (1, 2, 8, 16, 32)
ONE_ROW_DEFAULTS = dict(depth=3, unroll=16)


def vmem_threshold(
    probs: jax.Array,
    p: jax.Array,
    *,
    interpret: bool = False,
) -> jax.Array:
    """`topp_mask`'s COARSE bf16 threshold in one Pallas call: f32 ``[rows]``."""
    rows, vocab = probs.shape
    if probs.dtype != jnp.bfloat16:
        raise ValueError(f"no XLA order for bf16 {probs.shape}")
    if rows == 1:
        ntiles = one_row_tiles(vocab)
        if ntiles is None:
            raise ValueError(f"no XLA order for bf16 {probs.shape}")
        rows128 = vocab // VOCAB_TILE
        x = jnp.pad(
            probs.reshape(rows128, VOCAB_TILE), ((0, ntiles * 8 - rows128), (0, 0))
        )
        x = pack_rows(x)
        v2 = jnp.broadcast_to(p.astype(jnp.float32)[:, None], (1, VOCAB_TILE))
        vmem_limit = _vmem_limit_bytes(
            ntiles * ROW_TILE * 4, 4 << 20, interpret=interpret
        )
        return pl.pallas_call(
            functools.partial(_kernel_1row, ntiles=ntiles, **ONE_ROW_DEFAULTS),
            out_shape=jax.ShapeDtypeStruct((1, VOCAB_TILE), jnp.float32),
            compiler_params=pltpu.CompilerParams(vmem_limit_bytes=vmem_limit),
            interpret=interpret,
        )(v2, x)[:, 0]

    win = window_tiles(rows, vocab)
    cfg = _DEFAULTS.get(rows)
    if win is None or cfg is None or rows % cfg["block_rows"]:
        raise ValueError(f"no XLA order for bf16 {probs.shape}")
    b = cfg["block_rows"]
    v2 = jnp.broadcast_to(p.astype(jnp.float32)[:, None], (rows, VOCAB_TILE))
    x = pack_rows(probs)
    vmem_limit = _vmem_limit_bytes(2 * b * vocab * 4, 8 << 20, interpret=interpret)
    return pl.pallas_call(
        functools.partial(
            _kernel,
            depth=cfg["depth"],
            ntiles=vocab // VOCAB_TILE,
            win=win,
            unroll=cfg["unroll"],
        ),
        grid=(rows // b,),
        in_specs=[
            pl.BlockSpec((b, VOCAB_TILE), lambda i: (i, 0)),
            pl.BlockSpec((b, vocab), lambda i: (i, 0)),
        ],
        out_specs=pl.BlockSpec((b, VOCAB_TILE), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct((rows, VOCAB_TILE), jnp.float32),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",), vmem_limit_bytes=vmem_limit
        ),
        interpret=interpret,
    )(v2, x)[:, 0]


def _rb_np(x):
    b = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
    r = ((b + 0x7FFF + ((b >> 16) & 1)) >> 16).astype(np.uint32) << 16
    return r.astype(np.uint32).view(np.float32)


def model_mass_np(w: np.ndarray, win: int) -> np.ndarray:
    """NumPy model of the multi-row XLA v7x reduce order (bf16 adds; returns
    the bf16 mass as f32), ``w`` the selected bf16 values ``[n, vocab]``."""
    n = w.shape[0]
    t = _rb_np(w).reshape(n, -1, VOCAB_TILE)
    total = None
    for s in range(0, t.shape[1], win):
        acc = t[:, s].copy()
        for c in range(s + 1, min(s + win, t.shape[1])):
            acc = _rb_np(acc + t[:, c])
        total = acc if total is None else _rb_np(total + acc)
    assert total is not None
    g = total.reshape(n, 16, 8)
    ch = g[:, 0]
    for q in range(1, 16):
        ch = _rb_np(ch + g[:, q])
    for s in (4, 2, 1):
        ch = _rb_np(ch[:, :s] + ch[:, s : 2 * s])
    return ch[:, 0]


def model_mass_1row_np(w: np.ndarray, lane_sum=None) -> np.ndarray:
    """NumPy model of the one-row XLA v7x reduce order (bf16 mass as f32),
    ``w`` the selected bf16 values ``[vocab]``."""
    ntiles = _ONE_ROW_TILES[w.shape[-1]]
    t = np.zeros(ntiles * ROW_TILE, np.float32)
    t[: w.shape[-1]] = _rb_np(w)
    t = t.reshape(ntiles, 8, VOCAB_TILE)
    acc = _rb_np(t[0] + t[1])
    for k in range(2, ntiles):
        acc = _rb_np(acc + t[k])
    a = _rb_np(acc + np.float32(0))
    for s in (4, 2, 1):
        a = _rb_np(a[:s] + a[s : 2 * s])
    row = a[0]
    if lane_sum is not None:
        return _rb_np(lane_sum(row))
    return _rb_np(np.asarray(row, np.float64).sum(dtype=np.float64))
