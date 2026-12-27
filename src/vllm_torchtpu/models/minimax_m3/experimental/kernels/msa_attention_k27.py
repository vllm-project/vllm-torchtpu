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
"""K27: page-major 4-bit MSA prefill attention over a resident page cache.

The tile kernel (`msa_attention_lse._kernel`, K16 / K19 / K23) computes every
token of a 4-token tile against the tile's page union: 23-50 pages a tile
while each token selected 16, so 1.6x (shallow / short context) to 3.4x
(deep layers at 186K-336K) of the score, softmax and p @ v work is masked.

Here a call (one KV head, up to 2,048 tokens) first copies each distinct
page of the call once into a VMEM page cache (as K16), then walks windows of
`W` tokens; per window, the (page, token) pairs of its tokens sorted by page
form items of up to `I` tokens of one page (``I * Hg`` query rows against
one 128-slot page): no masked rows apart from the items' padding (~1.0-1.5x
of the selected work at W = 256, I = 4). Each item's p @ v and row-sum
partials add into per-token f32 accumulators of the window (max-free
softmax: no running max, partials are additive); the window's end divides
and writes token-major rows.

Per-score ops are the tile kernel's (fp8 q, int4 K / V, K scale on the
scores, V scale on p, exp2 against 0): outputs differ in f32 association
only. A token's local page (partly visible) runs in separate masked items;
every other selected page is fully visible.

The plan (XLA, sorts only, no scatter / gather): one packed sort by page key
gives the cache slots and the distinct keys; one batched sort orders the
pairs by (window, local, slot, token); a third compacts the item starts.

msa_prefill_k27 ("+"-separated, default off; "1" =
`_DEFAULT`): w<W> window tokens, i<I> item tokens (2 or 4), u<U> items
per unrolled loop body, b<B> accumulator buffers (1 or 2: alternate items
of a body update separate scratch, so their loads and stores need no
ordering), n2: QK dots of two items at once (256-wide weights), p1: two-stage
software pipeline (a loop body runs the p @ v half of the previous U items
beside the QK / softmax half of the next U, through a VMEM stage), z1:
probe (no items), g1: a page's 4-token items run two at a time as one
8-token item (128 rows: half the weight pushes per row; padding as I4),
s2: the compact scale cache of s1 read by a one-row dynamic load (s1 loads
8 rows and rotates; ~+11% on real c64 selections, s2 ~+3%), f<F>: cache-fill
waits in batches of F pages, k<N>: override cache slots (0 keeps caller's
page_cache_slots). w512+s2 (s2 frees the VMEM a 512-token window needs beside
a large resident cache) halves the single (<= 4-token) items of long contexts."""

import functools
import math
import re

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels import tight_vmem
from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan
from vllm_torchtpu.models.minimax_m3.experimental.kernels import (
    page_table as page_table_lib,
)

SLOT = "msa_prefill_k27"
_DEFAULT = "w256+i4+u32+b1+g1+q3+h1+r1+t1+c2"
_LOG2_E = math.log2(math.e)
_INT_MAX = 2**31 - 1


def levers(spec: str | None = None) -> dict | None:
    """``{"w": W, "i": I, "u": U, "b": B, "n": N, "z": probe, "p": P}`` of msa_prefill_k27 (or
    `spec`), None when off; read when a program is traced."""
    if spec is None:
        spec = model_plan.value(SLOT)
    spec = spec.strip()
    if spec in ("", "0"):
        return None
    if spec == "1":
        spec = _DEFAULT
    out = {"w": 128, "i": 4, "u": 4, "b": 2, "n": 1, "z": 0, "p": 0, "g": 0, "c": 1, "q": 1, "h": 0, "r": 0, "t": 0, "s": 0, "f": 0, "k": 0}
    for x in spec.split("+"):
        m = re.fullmatch(r"([wiubnzpgcqhrtsfk])(\d+)", x.strip())
        if not m:
            raise ValueError(f"{SLOT}={spec!r}: unknown lever {x!r}")
        out[m.group(1)] = int(m.group(2))
    if out["w"] % 8 or out["w"] > 1024 or out["i"] < 1 or out["u"] < 1 or out["b"] not in (1, 2) or out["n"] not in (1, 2, 3, 4) or out["s"] not in (0, 1, 2):
        raise ValueError(f"{SLOT}={spec!r}: bad values {out}")
    return out


def supported(num_tokens_step: int, topk: int, q_per_head: int, cache_size: int,
              key_bound: int, lv: dict) -> bool:
    """Static check of the plan's bit budget and the kernel's tiling."""
    n = num_tokens_step * topk
    pos_bits = max(1, (n - 1).bit_length())
    tok_bits = max(1, (num_tokens_step - 1).bit_length())
    slot_bits = max(1, (cache_size - 1).bit_length())
    win_bits = max(1, (num_tokens_step // lv["w"] - 1).bit_length())
    return (
        num_tokens_step % lv["w"] == 0
        and lv["w"] <= 512  # 10-bit tokens (W = the trash row)
        and lv["i"] in (2, 4)
        and q_per_head == 16
        and (key_bound + 1) < (1 << (30 - tok_bits))
        and win_bits + 1 + slot_bits + _tok_bits(lv["w"])[0] <= 30
        and sum(_tok_bits(lv["w"])) + slot_bits <= 31
        and win_bits + 2 + pos_bits <= 31
    )


_TOK_BITS = 9


def _tok_bits(W: int) -> tuple[int, int]:
    """(Token field bits, field offset) of the item records: window tokens
    0..W (W = trash) take 9 bits up to W = 256, stored at bit offset 4 (the
    kernel's row offset t * 16 is a mask); 10 bits at offset 0 past it."""
    return (9, 4) if W <= 256 else (10, 0)


def _plan(sel, local_page, *, W, I, cache_size, key_bound, G=0):
    """One call's plan. ``sel [T, K]`` page keys (-1 pad), ``local_page [T]``.

    Returns ``(item_a [T * K], item_b [T * K], starts [2 * T / W + 1],
    distinct [cache_size], num_distinct, fits)``. Item ``k`` (one page, up
    to `I` tokens of one window): ``item_a = t2 << 22 | t1 << 13 | t0 << 4``,
    ``item_b = slot << 13 | t3 << 4`` (window tokens; `W` = none, a trash
    row).
    Item class ``2 * window + local`` holds items ``starts[c] ..
    starts[c + 1] - 1``. `fits`: every distinct page has a cache slot and no
    selection repeats a page."""
    T, K = sel.shape
    n = T * K
    nw = T // W
    tok_bits = max(1, (T - 1).bit_length())
    slot_bits = max(1, (cache_size - 1).bit_length())
    tb, o4 = _tok_bits(W)
    key = sel.reshape(-1).astype(jnp.int32)
    valid = key >= 0
    local = valid & (sel == local_page[:, None]).reshape(-1)
    tok_in = jnp.arange(n, dtype=jnp.int32) // K
    packed = (
        (jnp.where(valid, key, key_bound) << (tok_bits + 1))
        | (local.astype(jnp.int32) << tok_bits)
        | tok_in
    )
    packed = jax.lax.sort(packed, is_stable=False)
    key_s = packed >> (tok_bits + 1)
    local_s = (packed >> tok_bits) & 1
    tok = packed & ((1 << tok_bits) - 1)
    valid_s = key_s < key_bound
    new = valid_s & jnp.concatenate([jnp.ones((1,), bool), key_s[1:] != key_s[:-1]])
    slot = jnp.cumsum(new.astype(jnp.int32)) - 1
    num_distinct = jnp.sum(new.astype(jnp.int32))
    word = (
        ((tok // W) << (1 + slot_bits + tb))
        | (local_s << (slot_bits + tb))
        | (slot << tb)
        | (tok % W)
    )
    word = jnp.where(valid_s & (slot < cache_size), word, _INT_MAX)
    both = jax.lax.sort(
        jnp.stack([jnp.where(new, key_s, key_bound), word]), dimension=1,
        is_stable=False,
    )
    distinct = both[0, :cache_size]
    distinct = jnp.pad(distinct, (0, max(0, cache_size - distinct.shape[0])),
                       constant_values=key_bound)
    distinct = jnp.where(distinct >= key_bound, 0, distinct)
    e = both[1]
    real = e != _INT_MAX
    dup = real & jnp.concatenate([jnp.zeros((1,), bool), e[1:] == e[:-1]])
    run = e >> tb
    new_run = jnp.concatenate([jnp.ones((1,), bool), run[1:] != run[:-1]])
    idx = jnp.arange(n, dtype=jnp.int32)
    run_start = jax.lax.cummax(jnp.where(new_run, idx, 0))
    is_item = real & ((idx - run_start) % I == 0)
    # Each entry as an item start: its run's next I - 1 entries (static
    # shifts, no gather).
    ep = jnp.pad(e, (0, I), constant_values=_INT_MAX)
    toks = []
    for j in range(4):
        if j < I:
            ej = ep[j : j + n]
            toks.append(jnp.where((ej >> tb) == run, ej & ((1 << tb) - 1), W))
        else:
            toks.append(jnp.full((n,), W, jnp.int32))
    # Row offsets t * 16 sit at bit 4 of their fields: the kernel takes
    # them with an and (and a shift), with no multiply.
    rec_a = (toks[0] << o4) | (toks[1] << (o4 + tb)) | (toks[2] << (o4 + 2 * tb))
    rec_b = (toks[3] << o4) | ((run & ((1 << slot_bits) - 1)) << (o4 + tb))
    cls = e >> (slot_bits + tb)  # 2 * window + local
    ncls = 2 * nw
    if G:
        # g1: item pairs (ranks 8j, 8j + 4 of a run) first in each class,
        # then the runs' unpaired last items: class 2 * (2 * window + local)
        # + single.
        rank = idx - run_start
        has_next = (ep[4 : 4 + n] >> tb) == run
        single = (rank % 8 == 0) & jnp.logical_not(has_next)
        cls = 2 * cls + single.astype(jnp.int32)
        ncls = 4 * nw
    pos_bits_i = max(1, (n - 1).bit_length())
    items = jax.lax.sort(
        jnp.where(is_item, (cls << pos_bits_i) | idx, _INT_MAX), is_stable=False
    )
    at = jnp.minimum(items & ((1 << pos_bits_i) - 1), n - 1)
    item_a = jnp.take(rec_a, at)
    item_b = jnp.take(rec_b, at)
    counts = jnp.sum(
        (is_item[None, :] & (cls[None, :] == jnp.arange(ncls, dtype=jnp.int32)[:, None]))
        .astype(jnp.int32),
        axis=1,
    )
    starts = jnp.concatenate([jnp.zeros((1,), jnp.int32), jnp.cumsum(counts)])
    fits = (num_distinct <= cache_size) & jnp.logical_not(jnp.any(dup))
    return item_a, item_b, starts.astype(jnp.int32), distinct, num_distinct, fits


def _plan2(sel, local_page, *, W, I, cache_size, key_bound, G=0):
    """`_plan` with two sorts instead of three: the pairs sorted by (key,
    local, token) already hold each (page, local, window) run contiguous
    (windows rise with tokens), so items form in that order and one batched
    two-row sort compacts the item starts (by window class) beside the
    distinct keys. Same outputs (items in another order within a class)."""
    T, K = sel.shape
    n = T * K
    nw = T // W
    pos_bits = max(1, (n - 1).bit_length())
    tok_bits = max(1, (T - 1).bit_length())
    slot_bits = max(1, (cache_size - 1).bit_length())
    tb, o4 = _tok_bits(W)
    key = sel.reshape(-1).astype(jnp.int32)
    valid = key >= 0
    local = valid & (sel == local_page[:, None]).reshape(-1)
    tok_in = jnp.arange(n, dtype=jnp.int32) // K
    packed = (
        (jnp.where(valid, key, key_bound) << (tok_bits + 1))
        | (local.astype(jnp.int32) << tok_bits)
        | tok_in
    )
    packed = jax.lax.sort(packed, is_stable=False)
    key_s = packed >> (tok_bits + 1)
    local_s = (packed >> tok_bits) & 1
    tok = packed & ((1 << tok_bits) - 1)
    valid_s = key_s < key_bound
    first = jnp.ones((1,), bool)
    new_key = valid_s & jnp.concatenate([first, key_s[1:] != key_s[:-1]])
    slot = jnp.cumsum(new_key.astype(jnp.int32)) - 1
    num_distinct = jnp.sum(new_key.astype(jnp.int32))
    win = tok // W
    tw = tok % W
    grp = packed >> tok_bits  # key | local
    new_run = jnp.concatenate(
        [first, (grp[1:] != grp[:-1]) | (win[1:] != win[:-1])]
    )
    dup = valid_s & jnp.concatenate([jnp.zeros((1,), bool), (grp[1:] == grp[:-1]) & (tok[1:] == tok[:-1])])
    idx = jnp.arange(n, dtype=jnp.int32)
    run_start = jax.lax.cummax(jnp.where(new_run, idx, 0))
    ok = valid_s & (slot < cache_size)
    is_item = ok & ((idx - run_start) % I == 0)
    rs_p = jnp.pad(run_start, (0, 4), constant_values=-1)
    tw_p = jnp.pad(tw, (0, 4))
    ok_p = jnp.pad(ok, (0, 4))
    toks = []
    for j in range(5):
        if j < I or j == 4:
            same = (rs_p[j : j + n] == run_start) & ok_p[j : j + n]
            toks.append(jnp.where(same, tw_p[j : j + n], W) if j < 4 else same)
        else:
            toks.append(jnp.full((n,), W, jnp.int32))
    has_next = toks.pop()
    rec_a = (toks[0] << o4) | (toks[1] << (o4 + tb)) | (toks[2] << (o4 + 2 * tb))
    rec_b = (toks[3] << o4) | (slot << (o4 + tb))
    cls = 2 * win + local_s
    ncls = 2 * nw
    if G:
        single = ((idx - run_start) % 8 == 0) & jnp.logical_not(has_next)
        cls = 2 * cls + single.astype(jnp.int32)
        ncls = 4 * nw
    both = jax.lax.sort(
        jnp.stack([
            jnp.where(is_item, (cls << pos_bits) | idx, _INT_MAX),
            jnp.where(new_key, key_s, key_bound),
        ]),
        dimension=1, is_stable=False,
    )
    at = jnp.minimum(both[0] & ((1 << pos_bits) - 1), n - 1)
    item_a = jnp.take(rec_a, at)
    item_b = jnp.take(rec_b, at)
    distinct = both[1, :cache_size]
    distinct = jnp.pad(distinct, (0, max(0, cache_size - distinct.shape[0])),
                       constant_values=key_bound)
    distinct = jnp.where(distinct >= key_bound, 0, distinct)
    counts = jnp.sum(
        (is_item[None, :] & (cls[None, :] == jnp.arange(ncls, dtype=jnp.int32)[:, None]))
        .astype(jnp.int32),
        axis=1,
    )
    starts = jnp.concatenate([jnp.zeros((1,), jnp.int32), jnp.cumsum(counts)])
    fits = (num_distinct <= cache_size) & jnp.logical_not(jnp.any(dup))
    return item_a, item_b, starts.astype(jnp.int32), distinct, num_distinct, fits


def _bitonic(x, payloads=()):
    """``x [R, 128]`` int32 sorted ascending in row-major order by a bitonic
    network (`msa_attention_lse._bitonic_sort_flat` with any number of
    payloads moving with their keys)."""
    rows, lanes = x.shape
    n = rows * lanes
    lane = jax.lax.broadcasted_iota(jnp.int32, x.shape, 1)
    row = jax.lax.broadcasted_iota(jnp.int32, x.shape, 0)
    payloads = list(payloads)

    def clear(m):
        if m >= n:
            return None
        if m < lanes:
            return (lane & m) == 0
        return (row & (m // lanes)) == 0

    def partner(v, j, lower):
        if j < lanes:
            return jnp.where(lower, pltpu.roll(v, lanes - j, axis=1), pltpu.roll(v, j, axis=1))
        r = j // lanes
        return jnp.where(lower, pltpu.roll(v, rows - r, axis=0), pltpu.roll(v, r, axis=0))

    k = 2
    while k <= n:
        j = k // 2
        asc = clear(k)
        while j >= 1:
            lower = clear(j)
            keep_min = lower if asc is None else lower == asc
            px = partner(x, j, lower)
            if not payloads:
                x = jnp.where(keep_min, jnp.minimum(x, px), jnp.maximum(x, px))
            else:
                take = (keep_min & (px < x)) | (jnp.logical_not(keep_min) & (px > x))
                payloads = [jnp.where(take, partner(pv, j, lower), pv) for pv in payloads]
                x = jnp.where(take, px, x)
            j //= 2
        k *= 2
    return (x, *payloads) if payloads else x


def _flat_shift(x, j, fill):
    """``y[i] = x[i - j]`` in row-major order of ``x [R, 128]`` (``j`` in
    -127..127, nonzero); `fill` where ``i - j`` is outside."""
    rows, lanes = x.shape
    lane = jax.lax.broadcasted_iota(jnp.int32, x.shape, 1)
    row = jax.lax.broadcasted_iota(jnp.int32, x.shape, 0)
    a = pltpu.roll(x, j % lanes, axis=1)  # a[r, l] = x[r, l - j] (mod lanes)
    if j > 0:
        b = pltpu.roll(a, 1, axis=0)  # previous row
        y = jnp.where(lane >= j, a, b)
        return jnp.where((row == 0) & (lane < j), fill, y)
    b = pltpu.roll(a, rows - 1, axis=0)  # next row
    y = jnp.where(lane < lanes + j, a, b)
    return jnp.where((row == rows - 1) & (lane >= lanes + j), fill, y)


def _flat_scan(x, op):
    """Inclusive row-major prefix `op` (add / max) of ``x [R, 128]``."""
    rows, lanes = x.shape
    lane = jax.lax.broadcasted_iota(jnp.int32, x.shape, 1)
    row = jax.lax.broadcasted_iota(jnp.int32, x.shape, 0)
    ident = 0 if op is jnp.add else jnp.iinfo(jnp.int32).min
    d = 1
    while d < lanes:
        x = op(x, jnp.where(lane >= d, pltpu.roll(x, d, axis=1), ident))
        d *= 2
    tot = jnp.broadcast_to(x[:, lanes - 1 : lanes], x.shape)
    s = tot
    d = 1
    while d < rows:
        s = op(s, jnp.where(row >= d, pltpu.roll(s, d, axis=0), ident))
        d *= 2
    prev = jnp.where(row >= 1, pltpu.roll(s, 1, axis=0), ident)  # exclusive row prefix
    return op(x, prev)


def _plan_kernel(sel_ref, lp_ref, a_ref, b_ref, d_ref, m_ref, *s_refs, W, I, G, cache_size, key_bound, K, R=0):
    """`_plan2` of one chunk in VMEM (``[R, 128]`` flat pair arrays): bitonic
    sorts and row-major scans instead of XLA sorts. ``m_ref [1, 128]``:
    lanes 0..ncls = class starts, lane 126 = distinct count, 127 = fits."""
    rows, lanes = sel_ref.shape[1:]
    n = rows * lanes
    pos_bits = max(1, (n - 1).bit_length())
    k_bits = K.bit_length() - 1
    tok_bits = max(1, (n // K - 1).bit_length())
    w_bits = W.bit_length() - 1
    tb, o4 = _tok_bits(W)
    key = sel_ref[0]
    valid = key >= 0
    local = jnp.where(valid & (key == lp_ref[0]), 1, 0)
    idx = (jax.lax.broadcasted_iota(jnp.int32, key.shape, 0) * lanes
           + jax.lax.broadcasted_iota(jnp.int32, key.shape, 1))
    tok_in = idx >> k_bits
    packed = _bitonic((jnp.where(valid, key, key_bound) << (tok_bits + 1)) | (local << tok_bits) | tok_in)
    key_s = packed >> (tok_bits + 1)
    local_s = (packed >> tok_bits) & 1
    tok = packed & ((1 << tok_bits) - 1)
    valid_s = key_s < key_bound
    new_key = valid_s & (key_s != _flat_shift(key_s, 1, -1))
    slot = _flat_scan(jnp.where(new_key, 1, 0), jnp.add) - 1
    num_distinct = jnp.sum(jnp.where(new_key, 1, 0))
    win = tok >> w_bits
    tw = tok & (W - 1)
    grp = packed >> tok_bits
    new_run = (grp != _flat_shift(grp, 1, -1)) | (win != _flat_shift(win, 1, -1))
    dup = valid_s & (grp == _flat_shift(grp, 1, -1)) & (tok == _flat_shift(tok, 1, -1))
    run_start = _flat_scan(jnp.where(new_run, idx, 0), jnp.maximum)
    ok = valid_s & (slot < cache_size)
    rank = idx - run_start
    is_item = ok & ((rank & (I - 1)) == 0)
    toks = []
    has_next = None
    for j in range(1, 5):
        if j >= I and j != 4:
            continue
        same = (_flat_shift(run_start, -j, -1) == run_start) & (_flat_shift(jnp.where(ok, 1, 0), -j, 0) != 0)
        if j < I:
            toks.append(jnp.where(same, _flat_shift(tw, -j, 0), W))
        if j == 4:
            has_next = same
    toks = [jnp.where(ok, tw, W)] + toks
    while len(toks) < 4:
        toks.append(jnp.full(key.shape, W, jnp.int32))
    rec_a = (toks[0] << o4) | (toks[1] << (o4 + tb)) | (toks[2] << (o4 + 2 * tb))
    rec_b = (toks[3] << o4) | (slot << (o4 + tb))
    cls = 2 * win + local_s
    ncls = 2 * (n // K // W)
    if G == 2:
        # g2: kinds quad (4 records of a page, 16 tokens) / pair / single
        def same(k):
            return (_flat_shift(run_start, -k, -1) == run_start) & (
                _flat_shift(jnp.where(ok, 1, 0), -k, 0) != 0)

        s4, s8, s12 = same(4), same(8), same(12)
        r16 = rank & 15
        quad = ((r16 == 0) & s12) | ((r16 == 4) & s8) | ((r16 == 8) & s4) | (r16 == 12)
        pair = (((rank & 7) == 0) & s4) | ((rank & 7) != 0)
        kind = jnp.where(quad, 0, jnp.where(pair, 1, 2))
        cls = 3 * cls + kind
        ncls *= 3
    elif G:
        single = ((rank & 7) == 0) & jnp.logical_not(has_next)
        cls = 2 * cls + jnp.where(single, 1, 0)
        ncls *= 2
    if R:  # r1: records stay in pair order; the sorted keys index them
        skey = _bitonic(jnp.where(is_item, (cls << pos_bits) | idx, _INT_MAX))
        a_ref[0] = rec_a
        b_ref[0] = rec_b
        s_refs[0][0] = skey & ((1 << pos_bits) - 1)
    else:
        skey, ra, rb = _bitonic(jnp.where(is_item, (cls << pos_bits) | idx, _INT_MAX), (rec_a, rec_b))
        a_ref[0] = ra
        b_ref[0] = rb
    d_ref[0] = _bitonic(jnp.where(new_key, key_s, key_bound))
    lane1 = jax.lax.broadcasted_iota(jnp.int32, (1, lanes), 1)
    meta = jnp.zeros((1, lanes), jnp.int32)
    for c in range(ncls + 1):
        cnt = jnp.sum(jnp.where(skey < (c << pos_bits), 1, 0))
        meta = jnp.where(lane1 == c, cnt, meta)
    fits = (num_distinct <= cache_size) & (jnp.max(jnp.where(dup, 1, 0)) == 0)
    meta = jnp.where(lane1 == lanes - 2, num_distinct, meta)
    meta = jnp.where(lane1 == lanes - 1, jnp.where(fits, 1, 0), meta)
    m_ref[0] = meta


def _plan_pallas(sel, local_page, *, W, I, cache_size, key_bound, G=0, R=0, interpret=False):
    """`_plan2` of every chunk (``sel [C, T, K]``, ``local_page [C, T]``) by
    one Pallas kernel (grid over chunks)."""
    C, T, K = sel.shape
    n = T * K
    rows = n // 128
    nw = T // W
    ncls = (2 + 2 * G) * nw if G < 2 else 6 * nw
    sel2 = sel.reshape(C, rows, 128).astype(jnp.int32)
    lp2 = jnp.broadcast_to(local_page[:, :, None], (C, T, K)).reshape(C, rows, 128).astype(jnp.int32)
    spec = pl.BlockSpec((1, rows, 128), lambda c: (c, 0, 0))
    outs = pl.pallas_call(
        functools.partial(_plan_kernel, W=W, I=I, G=G, cache_size=cache_size,
                          key_bound=key_bound, K=K, R=R),
        grid=(C,),
        in_specs=[spec, spec],
        out_specs=[spec, spec, spec, pl.BlockSpec((1, 1, 128), lambda c: (c, 0, 0))]
        + ([spec] if R else []),
        out_shape=[jax.ShapeDtypeStruct((C, rows, 128), jnp.int32)] * 3
        + [jax.ShapeDtypeStruct((C, 1, 128), jnp.int32)]
        + ([jax.ShapeDtypeStruct((C, rows, 128), jnp.int32)] if R else []),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
        interpret=interpret,
        name="minimax_m3_msa_k27_plan",
    )(sel2, lp2)
    a, b, d, m = outs[:4]
    idx = outs[4].reshape(C, n) if R else None
    m = m.reshape(C, 128)
    distinct = d.reshape(C, n)[:, :cache_size]
    if distinct.shape[1] < cache_size:
        distinct = jnp.pad(
            distinct,
            ((0, 0), (0, cache_size - distinct.shape[1])),
            constant_values=key_bound,
        )
    distinct = jnp.where(distinct >= key_bound, 0, distinct)
    res = (a.reshape(C, n), b.reshape(C, n), m[:, : ncls + 1], distinct,
           m[:, 126], m[:, 127] != 0)
    return res + (idx,) if R else res


def _fp4_kv(kv_ref):
    """K (fp8) and V (bf16) ``[S, D]`` of a 4-bit page ``[1, S / 8, 4, 2D]``
    (K16 "rls": strided [S / 4, D] u32 view, K rows even, V rows odd)."""
    words = kv_ref.bitcast(jnp.uint32)
    rows, width = words.shape[1], words.shape[3]
    half = width // 2
    flat = words.reshape(rows * 2, half)
    k_w = flat[pl.ds(0, rows, stride=2), :]
    v_w = flat[pl.ds(1, rows, stride=2), :]
    k = pltpu.bitcast(k_w, jnp.int4).astype(jnp.float8_e4m3fn)
    v = pltpu.bitcast(v_w, jnp.int4).astype(jnp.bfloat16)
    return k, v


def _kernel(
    item_a_ref, item_b_ref, starts_ref, pages_ref, misc_ref, limit_ref, *refs,
    W, I, U, B, N, Z, P, G, Hg, sm_scale, k_row, v_row, aliased, HM=0, R=0, TBL=0, SC=0, F=0,
):
    idx_ref = table_ref = None
    if R:  # r1: item k's records at index idx_ref[k]
        idx_ref, refs = refs[0], refs[1:]
    if TBL:  # t1: pages_ref holds keys; the page table is in SMEM
        table_ref, refs = refs[0], refs[1:]
    q_ref, kv_hbm_ref, scale_hbm_ref = refs[:3]
    refs = refs[3:]

    def records(k):
        if idx_ref is None:
            return item_a_ref[k], item_b_ref[k]
        i = idx_ref[k]
        return item_a_ref[i], item_b_ref[i]

    if aliased:
        refs = refs[2:]
    o_ref, lse_ref, *bufs, kv_buf, scale_buf, sem = refs
    q_in = q_ref
    q_ref = bufs.pop()  # [(W + 1) * Hg, D]: the window's rows + trash rows
    stage_ref = bufs.pop() if P else None
    accs, ls = bufs[:B], bufs[B:]
    w = pl.program_id(0)
    num_cached = misc_ref[0]
    kv_head = misc_ref[1]
    row_width = kv_buf.shape[-1]
    page_size = kv_buf.shape[2] * 8

    def copies(i, page):
        return (
            pltpu.make_async_copy(
                kv_hbm_ref.at[pl.ds(page, 1), :, :, pl.ds(kv_head * row_width, row_width)],
                kv_buf.at[i],
                sem.at[0],
            ),
            pltpu.make_async_copy(
                scale_hbm_ref.at[pl.ds(page, 1), pl.ds(k_row * page_size, 2 * page_size)],
                scale_buf.at[pl.ds(i, 1)],
                sem.at[1],
            )
            if SC
            else pltpu.make_async_copy(
                scale_hbm_ref.at[pl.ds(page, 1)], scale_buf.at[i], sem.at[1]
            ),
        )

    @pl.when(w == 0)
    def _fill():
        def start(i, carry):
            page = pages_ref[i] if table_ref is None else page_table_lib.load(table_ref, pages_ref[i])
            for c in copies(i, page):
                c.start()
            return carry

        def wait(i, carry):
            for c in copies(i, 0):
                c.wait()
            return carry

        jax.lax.fori_loop(0, num_cached, start, 0)
        if not F:
            jax.lax.fori_loop(0, num_cached, wait, 0)
        else:
            # f<F>: the waits in batches of F pages (one wait per semaphore
            # for F pages' bytes, through a same-sized local descriptor), the
            # remainder one by one. Long contexts cache ~2,000+ pages a chunk.
            def wait_f(j, carry):
                at = pl.ds(pl.multiple_of(j * F, F), F)
                pltpu.make_async_copy(kv_buf.at[at], kv_buf.at[at], sem.at[0]).wait()
                pltpu.make_async_copy(scale_buf.at[at], scale_buf.at[at], sem.at[1]).wait()
                return carry

            jax.lax.fori_loop(0, num_cached // F, wait_f, 0)
            jax.lax.fori_loop(num_cached // F * F, num_cached, wait, 0)

    for r in bufs:
        r[...] = jnp.zeros_like(r)
    n_q = q_in.shape[0]

    @pl.when(w == 0)
    def _trash():
        q_ref[pl.ds(n_q, q_ref.shape[0] - n_q)] = jnp.zeros(
            (q_ref.shape[0] - n_q, q_ref.shape[1]), q_ref.dtype
        )

    q_ref[pl.ds(0, n_q)] = q_in[...]
    scale = sm_scale * _LOG2_E
    TB, O4 = _tok_bits(W)
    tmask = (1 << TB) - 1

    def offsets(a, bw):
        """Row offsets (t * 16) of a record's tokens."""
        m = tmask << O4
        fields = [a & m, (a >> TB) & m]
        if I > 2:
            fields += [(a >> (2 * TB)) & m, bw & m]
        return fields if O4 == 4 else [f << 4 for f in fields]
    lanes = jax.lax.broadcasted_iota(jnp.int32, (Hg, page_size), 1)

    def load(k, masked):
        """Item k's row offsets, page operands and (local items) mask."""
        a, bw = records(k)
        offs = offsets(a, bw)
        slot = bw >> (O4 + TB)
        kk, v = _fp4_kv(kv_buf.at[slot])
        if SC:  # s1: [cache, 2S] rows (K scales | V scales)
            # An aligned 8-row load, the slot's row rotated to row 0 (a
            # dynamic unaligned row load does not lower).
            if SC == 2:  # s2: a dynamic one-row load (no 8-row load + roll)
                row = scale_buf[pl.ds(slot, 1), :]
            else:
                tile = scale_buf[pl.ds(pl.multiple_of(slot // 8 * 8, 8), 8), :]
                row = pltpu.roll(tile, (8 - slot % 8) % 8, axis=0)[0:1]
            sk = row[:, :page_size]
            sv = row[:, page_size:]
        else:
            page = scale_buf[slot, 0]  # [R, S]
            sk = page[k_row : k_row + 1]
            sv = page[v_row : v_row + 1]
        sk = jnp.where(jnp.isfinite(sk), sk, 0.0) * scale
        sv = jnp.where(jnp.isfinite(sv), sv, 0.0)
        # q holds W + 1 tokens: the trash row W reads zeros.
        # Clip to e4m3fn max (±448) before casting: e4m3fn has no Inf so |q|>448
        # otherwise converts directly to NaN and poisons attention outputs.
        q = jnp.clip(
            jnp.concatenate(
                [q_ref[pl.ds(pl.multiple_of(r, Hg), Hg), :] for r in offs], axis=0
            ),
            -448.0,
            448.0,
        ).astype(jnp.float8_e4m3fn)
        mask = None
        if masked:
            parts = []
            for r in offs:
                t = r >> 4
                lim = jnp.where(t < W, limit_ref[w * W + jnp.minimum(t, W - 1)], 0)
                parts.append(lanes < lim)
            mask = jnp.concatenate(parts, axis=0)
        return offs, kk, v, sk, sv, q, mask

    def load_offsets(k, masked):
        """Item k's row offsets, q rows and mask (no page operands)."""
        a, bw = records(k)
        offs = offsets(a, bw)
        q = jnp.clip(
            jnp.concatenate(
                [q_ref[pl.ds(pl.multiple_of(r, Hg), Hg), :] for r in offs], axis=0
            ),
            -448.0,
            448.0,
        ).astype(jnp.float8_e4m3fn)
        mask = None
        if masked:
            parts = []
            for r in offs:
                t = r >> 4
                lim = jnp.where(t < W, limit_ref[w * W + jnp.minimum(t, W - 1)], 0)
                parts.append(lanes < lim)
            mask = jnp.concatenate(parts, axis=0)
        return offs, q, mask

    def softmax(sc, sk, sv, mask):
        sc = sc * sk
        if mask is not None:
            sc = jnp.where(mask, sc, -jnp.inf)
        p = jnp.exp2(sc)
        return p, (p * sv).astype(jnp.bfloat16)

    def update(toks, pv, p, buf):
        """Loads-first update of accumulator buffer `buf` (buffers are
        separate scratch refs, so the next item's loads need not wait for
        these stores). The item's tokens are distinct (repeated padding rows
        hit the trash row, whose value is unused)."""
        acc_ref, l_ref = accs[buf], ls[buf]
        ats = [pl.ds(pl.multiple_of(r, Hg), Hg) for r in toks]
        old = [(acc_ref[at], l_ref[at]) for at in ats]
        for j, at in enumerate(ats):
            acc_ref[at] = old[j][0] + pv[j * Hg : (j + 1) * Hg]
            l_ref[at] = old[j][1] + p[j * Hg : (j + 1) * Hg]

    def finish_item(toks, sc, v, sk, sv, mask, buf):
        """Softmax numerators of scores `sc`, p @ v, and the update."""
        p, x = softmax(sc, sk, sv, mask)
        pv = jax.lax.dot_general(
            x, v, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )
        update(toks, pv, p, buf)

    def item(k, masked, buf=0):
        toks, kk, v, sk, sv, q, mask = load(k, masked)
        sc = jax.lax.dot_general(
            q, kk, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
        )
        finish_item(toks, sc, v, sk, sv, mask, buf)

    def item_pair(k, masked, buf0, buf1):
        """Items k, k + 1. n2 / n3: one QK dot over both pages' keys (256
        wide: the two 128-key weight tiles go to both MXUs), each item keeps
        its diagonal block; n3 / n4: one block-diagonal p @ v dot ([p_a | 0;
        0 | p_b] . [v_a; v_b], a 256-deep contraction: the 128-deep one pads
        its weight pushes to the MXU depth)."""
        a = load(k, masked)
        b = load(k + 1, masked)
        rows = a[5].shape[0]
        S = a[1].shape[0]
        if N in (2, 3):
            sc = jax.lax.dot_general(
                jnp.concatenate([a[5], b[5]], axis=0),
                jnp.concatenate([a[1], b[1]], axis=0),
                (((1,), (1,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            sa, sb = sc[:rows, :S], sc[rows:, S:]
        else:
            dims = (((1,), (1,)), ((), ()))
            sa = jax.lax.dot_general(a[5], a[1], dims, preferred_element_type=jnp.float32)
            sb = jax.lax.dot_general(b[5], b[1], dims, preferred_element_type=jnp.float32)
        if N == 2:
            finish_item(a[0], sa, a[2], a[3], a[4], a[6], buf0)
            finish_item(b[0], sb, b[2], b[3], b[4], b[6], buf1)
            return
        pa, xa = softmax(sa, a[3], a[4], a[6])
        pb, xb = softmax(sb, b[3], b[4], b[6])
        z = jnp.zeros_like(xa)
        pv = jax.lax.dot_general(
            jnp.concatenate(
                [jnp.concatenate([xa, z], axis=1), jnp.concatenate([z, xb], axis=1)], axis=0
            ),
            jnp.concatenate([a[2], b[2]], axis=0),
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        update(a[0], pv[:rows], pa, buf0)
        update(b[0], pv[rows:], pb, buf1)

    def stage_a(k, masked, par, u, buf):
        """Pipeline half 1 of item k: scores, p, the row sums (into l) and
        p * v_scale (bf16) into stage slot (par, u)."""
        offs, kk, _, sk, sv, q, mask = load(k, masked)
        sc = jax.lax.dot_general(
            q, kk, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
        )
        sc = sc * sk
        if mask is not None:
            sc = jnp.where(mask, sc, -jnp.inf)
        p = jnp.exp2(sc)
        stage_ref[par, u] = (p * sv).astype(jnp.bfloat16)
        l_ref = ls[buf]
        ats = [pl.ds(pl.multiple_of(r, Hg), Hg) for r in offs]
        old = [l_ref[at] for at in ats]
        for j, at in enumerate(ats):
            l_ref[at] = old[j] + p[j * Hg : (j + 1) * Hg]

    def stage_b(k, par, u, buf):
        """Pipeline half 2 of item k: p @ v from stage slot (par, u) into acc."""
        a, bw = records(k)
        offs = offsets(a, bw)
        slot = bw >> (O4 + TB)
        _, v = _fp4_kv(kv_buf.at[slot])
        pv = jax.lax.dot_general(
            stage_ref[par, u], v, (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        acc_ref = accs[buf]
        ats = [pl.ds(pl.multiple_of(r, Hg), Hg) for r in offs]
        old = [acc_ref[at] for at in ats]
        for j, at in enumerate(ats):
            acc_ref[at] = old[j] + pv[j * Hg : (j + 1) * Hg]

    def run_class_pipelined(c, masked):
        lo = starts_ref[c]
        hi = starts_ref[c + 1]
        groups = (hi - lo) // U

        def a_group(g):
            for u in range(U):
                stage_a(lo + g * U + u, masked, g % 2, u, u % B)

        def b_group(g):
            for u in range(U):
                stage_b(lo + g * U + u, g % 2, u, u % B)

        pl.when(groups > 0)(lambda: a_group(0))

        def body(g, carry):
            b_group(g - 1)
            a_group(g)
            return carry

        jax.lax.fori_loop(1, groups, body, 0)
        pl.when(groups > 0)(lambda: b_group(groups - 1))

        def one(k, carry):
            item(k, masked)
            return carry

        jax.lax.fori_loop(lo + groups * U, hi, one, 0)

    def item8(k, masked, buf=0):
        """g1: items k, k + 1 (one page) as one 8-token item."""
        a = load(k, masked)
        b_rec = load_offsets(k + 1, masked)
        offs = a[0] + b_rec[0]
        q = jnp.concatenate([a[5], b_rec[1]], axis=0)
        mask = None if a[6] is None else jnp.concatenate([a[6], b_rec[2]], axis=0)
        sc = jax.lax.dot_general(
            q, a[1], (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
        )
        finish_item(offs, sc, a[2], a[3], a[4], mask, buf)

    def run_class(c, masked):
        lo = starts_ref[c]
        hi = starts_ref[c + 1]
        n = hi - lo

        def body(g, carry):
            if N > 1:
                for u in range(0, U, 2):
                    item_pair(lo + g * U + u, masked, u % B, (u + 1) % B)
            else:
                for u in range(U):
                    item(lo + g * U + u, masked, u % B)
            return carry

        jax.lax.fori_loop(0, n // U, body, 0)

        def one(k, carry):
            item(k, masked)
            return carry

        jax.lax.fori_loop(lo + n // U * U, hi, one, 0)

    def item16(k, masked, buf=0):
        """g2: items k .. k + 3 (one page) as one 16-token item."""
        a = load(k, masked)
        rest = [load_offsets(k + j, masked) for j in (1, 2, 3)]
        offs = a[0] + sum((r[0] for r in rest), [])
        q = jnp.concatenate([a[5]] + [r[1] for r in rest], axis=0)
        mask = None if a[6] is None else jnp.concatenate([a[6]] + [r[2] for r in rest], axis=0)
        sc = jax.lax.dot_general(
            q, a[1], (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
        )
        finish_item(offs, sc, a[2], a[3], a[4], mask, buf)

    def run_quads(c, masked):
        lo = starts_ref[c]
        hi = starts_ref[c + 1]
        n = (hi - lo) // 4
        uq = max(1, U // 4)

        def body(g, carry):
            for u in range(uq):
                item16(lo + 4 * (g * uq + u), masked, u % B)
            return carry

        jax.lax.fori_loop(0, n // uq, body, 0)

        def one(j, carry):
            item16(lo + 4 * j, masked)
            return carry

        jax.lax.fori_loop(n // uq * uq, n, one, 0)

    def run_pairs(c, masked):
        lo = starts_ref[c]
        hi = starts_ref[c + 1]
        n = (hi - lo) // 2

        def body(g, carry):
            for u in range(U):
                item8(lo + 2 * (g * U + u), masked, u % B)
            return carry

        jax.lax.fori_loop(0, n // U, body, 0)

        def one(j, carry):
            item8(lo + 2 * j, masked)
            return carry

        jax.lax.fori_loop(n // U * U, n, one, 0)

    if not Z:  # probe z1: plan, cache fill and finish only
        run = run_class_pipelined if P else run_class
        if G == 2:
            for local in (0, 1):
                c0 = 6 * w + 3 * local
                run_quads(c0, bool(local))
                run_pairs(c0 + 1, bool(local))
                run(c0 + 2, bool(local))
        elif G:
            run_pairs(4 * w, False)
            run(4 * w + 1, False)
            run_pairs(4 * w + 2, True)
            run(4 * w + 3, True)
        else:
            run(2 * w, False)
            run(2 * w + 1, True)

    # Finish: out = acc / l (max-free: a row that saw nothing has l = 0, a
    # zero output and lse -inf), lse lane-dense (row r at [r // 128, r % 128]).
    tiny = float(jnp.finfo(jnp.float32).tiny)
    n_rows = W * Hg
    if HM:
        # h1: head-major blocks out [Hg, W, D], lse [Hg, W]: a head's rows of
        # 16 (128) tokens are a sublane-strided load of the token-major rows.
        for h in range(Hg):
            for t0 in range(0, W, 16):
                at = pl.ds(t0 * Hg + h, 16, stride=Hg)
                lp = ls[0][at]
                acc = accs[0][at]
                for j in range(1, B):
                    lp = lp + ls[j][at]
                    acc = acc + accs[j][at]
                l_rows = jnp.sum(lp, axis=1, keepdims=True)
                o_ref[h, pl.ds(t0, 16), :] = (
                    acc * (1.0 / jnp.maximum(l_rows, tiny))
                ).astype(o_ref.dtype)
            gs = min(W, 128)
            for g0 in range(0, W, gs):
                at = pl.ds(g0 * Hg + h, gs, stride=Hg)
                lp = ls[0][at]
                for j in range(1, B):
                    lp = lp + ls[j][at]
                lse_ref[pl.ds(h, 1), pl.ds(g0, gs)] = jnp.log(
                    jnp.sum(lp.T, axis=0, keepdims=True)
                )
        return
    for c in range(n_rows // 128):
        at = pl.ds(c * 128, 128)
        lp = ls[0][at]
        acc = accs[0][at]
        for j in range(1, B):
            lp = lp + ls[j][at]
            acc = acc + accs[j][at]
        l_rows = jnp.sum(lp, axis=1, keepdims=True)
        o_ref[at] = (acc * (1.0 / jnp.maximum(l_rows, tiny))).astype(o_ref.dtype)
        l_lanes = jnp.sum(lp.T, axis=0, keepdims=True)  # [1, 128]
        lse_ref[pl.ds(c, 1), :] = jnp.log(l_lanes)


def call(q_tok, kv_cache, scale_cache, sel, local_page, local_limit, page_table,
         *, head, k_row, v_row, sm_scale, cache_size, lv, fallback, interpret=False):
    """K27 attention of one KV head: ``q_tok [T, Hg, D]`` token-major (T a
    multiple of the chunk step), ``sel [T, K]`` page keys, ``local_page`` /
    ``local_limit [T]``. Returns ``(out [T, Hg, D], lse [T, Hg])`` (h1:
    head-major ``[Hg, T, D]``, ``[Hg, T]``), or
    `fallback()` (the same) when some chunk's distinct pages overflow the
    cache (a run-time `lax.cond`); None when the shapes are not supported."""
    from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa_attention

    T, Hg, D = q_tok.shape
    K = sel.shape[1]
    W, I, U, B, N = lv["w"], lv["i"], lv["u"], lv["b"], lv["n"]
    if N > 1 and U % 2:
        U += 1
    G = lv["g"] if I == 4 else 0
    if G == 2 and lv["q"] != 3:
        G = 1  # g2 classes come from the Pallas plan only
    HM = lv["h"]
    R = lv["r"] if lv["q"] == 3 else 0
    item_idx = []
    limit = msa_attention.MAX_TOKENS_PER_CALL
    step = min(T, limit - limit % W)
    if lv["k"]:
        cache_size = lv["k"]
    # A chunk of `step` tokens selecting `K` pages holds at most `step * K`
    # distinct pages; capping prevents over-allocating VMEM on small buckets.
    cache_size = min(cache_size, step * K)
    key_bound = page_table_lib.num_keys(page_table)
    if T % step or not supported(step, K, Hg, cache_size, key_bound, lv):
        return None
    if lv["q"] == 3 and ((step * K) & (step * K - 1) or (step * K) % 128):
        return None  # the Pallas plan's bitonic sorts need 2^k pairs
    num_chunks = T // step
    nw = step // W
    plan_fn = _plan2 if lv["q"] == 2 else _plan
    if lv["z"] == 4:  # probe z4: no plan (zeros)
        item_a = item_b = jnp.zeros((num_chunks, step * K), jnp.int32)
        starts = jnp.zeros((num_chunks, (6 if G == 2 else 4 if G else 2) * nw + 1), jnp.int32)
        distinct = jnp.zeros((num_chunks, cache_size), jnp.int32)
        num_distinct = jnp.zeros((num_chunks,), jnp.int32)
        fits = jnp.ones((num_chunks,), bool)
    elif lv["q"] == 3:  # Pallas plan kernel
        item_a, item_b, starts, distinct, num_distinct, fits, *item_idx = _plan_pallas(
            sel.reshape(num_chunks, step, K), local_page.reshape(num_chunks, step),
            W=W, I=I, cache_size=cache_size, key_bound=key_bound, G=G, R=R, interpret=interpret,
        )
    else:
        plan = jax.vmap(
            functools.partial(plan_fn, W=W, I=I, cache_size=cache_size, key_bound=key_bound, G=G)
        )(sel.reshape(num_chunks, step, K), local_page.reshape(num_chunks, step))
        item_a, item_b, starts, distinct, num_distinct, fits = plan
    TBL = lv["t"]
    if TBL:
        # Guard against overflowing 1 MiB SMEM when pt32 holds a large table
        # (e.g. 640 KiB table + ~410 KiB plan arrays > 1024 KiB).
        smem_bytes = (
            ((2 + R) * step * K + cache_size + step + 6 * nw + 16) * 4
            + page_table.size * page_table.dtype.itemsize
        )
        if smem_bytes > 960 * 1024:
            TBL = 0
    # s1/s2: the two scale rows of a page copy into one [2S] row of a 2D cache
    # (no (8, 128) tile padding of a [R, S] page: 1 KB a slot instead of 4).
    SC = lv["s"] if k_row + 1 == v_row else 0
    scale_in = scale_cache.reshape(scale_cache.shape[0], -1) if SC else scale_cache
    if TBL:
        pages = distinct.astype(jnp.int32)  # keys: the kernel looks pages up
    else:
        table = page_table_lib.unpack(page_table) if page_table_lib.is_packed(page_table) else page_table
        pages = table[distinct].astype(jnp.int32)
    limits = local_limit.reshape(num_chunks, step).astype(jnp.int32)
    q_rows = q_tok.reshape(T * Hg, D)
    rows_per_page, packing, _ = kv_cache.shape[1:]
    row_width = 2 * D

    def one(c, out):
        misc = jnp.stack([jnp.minimum(num_distinct[c], cache_size), jnp.asarray(head, jnp.int32), c * nw]).astype(jnp.int32)
        aliased = out is not None

        def blk(w, *prefetch):
            return (prefetch[4][2] + w, 0)

        def hm_blk(w, *prefetch):
            return (0, prefetch[4][2] + w, 0)

        def hm_blk2(w, *prefetch):
            return (0, prefetch[4][2] + w)

        def q_blk(w, *prefetch):  # element offsets: W + 1 tokens from the window's first
            return ((prefetch[4][2] + w) * (W * Hg), 0)

        grid_spec = pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=6 + R + TBL,
            grid=(nw,),
            in_specs=[
                pl.BlockSpec((W * Hg, D), blk),
                pl.BlockSpec(memory_space=pl.ANY),
                pl.BlockSpec(memory_space=pl.ANY),
                *((pl.BlockSpec(memory_space=pl.ANY),) * 2 if aliased else ()),
            ],
            out_specs=[
                pl.BlockSpec((Hg, W, D), hm_blk) if HM else pl.BlockSpec((W * Hg, D), blk),
                pl.BlockSpec((Hg, W), hm_blk2) if HM else pl.BlockSpec((W * Hg // 128, 128), blk),
            ],
            scratch_shapes=[
                *[pltpu.VMEM(((W + 1) * Hg, D), jnp.float32) for _ in range(B)],
                *[pltpu.VMEM(((W + 1) * Hg, 128), jnp.float32) for _ in range(B)],
                *([pltpu.VMEM((2, U, I * Hg, 128), jnp.bfloat16)] if lv["p"] else []),
                pltpu.VMEM(((W + 1) * Hg, D), q_tok.dtype),
                pltpu.VMEM((cache_size, 1, rows_per_page, packing, row_width), kv_cache.dtype),
                pltpu.VMEM((cache_size, 2 * scale_cache.shape[2]), jnp.float32)
                if SC
                else pltpu.VMEM((cache_size, 1) + scale_cache.shape[1:], jnp.float32),
                pltpu.SemaphoreType.DMA((2,)),
            ],
        )
        page_bytes = rows_per_page * packing * row_width * kv_cache.dtype.itemsize + (
            2 if SC else scale_cache.shape[1]) * scale_cache.shape[2] * 4
        vmem = cache_size * page_bytes + 5 * W * Hg * D * 2 + 2 * B * (W + 1) * Hg * 128 * 4
        vmem = min(63 * 1024 * 1024, vmem + 4 * 1024 * 1024)
        num_inputs = 6 + R + TBL + 3
        return tight_vmem.pallas_call(
            functools.partial(
                _kernel, W=W, I=I, U=U, B=B, N=N, Z=lv["z"], P=lv["p"], G=G, HM=HM, R=R, TBL=TBL, SC=SC,
                # On TPU hardware DMA semaphores count bytes so f<F> batches F
                # single-page waits into one F-page wait; CPU interpret mode
                # tracks descriptor-matched waits individually.
                F=(0 if interpret else lv["f"]),
                Hg=Hg, sm_scale=sm_scale, k_row=k_row,
                v_row=v_row, aliased=aliased,
            ),
            grid_spec=grid_spec,
            out_shape=[
                jax.ShapeDtypeStruct((Hg, T, D) if HM else (T * Hg, D), q_tok.dtype),
                jax.ShapeDtypeStruct((Hg, T) if HM else (T * Hg // 128, 128), jnp.float32),
            ],
            input_output_aliases=({num_inputs: 0, num_inputs + 1: 1} if aliased else {}),
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("arbitrary",),
                vmem_limit_bytes=vmem,
                disable_bounds_checks=True,
                disable_semaphore_checks=True,
            ),
            interpret=interpret,
            name="minimax_m3_msa_k27_page_major",
        )(
            item_a[c], item_b[c], starts[c], pages[c], misc, limits[c],
            *([item_idx[0][c]] if R else []),
            *([page_table] if TBL else []),
            q_rows, kv_cache, scale_in, *(out if aliased else ()),
        )

    def run():
        if lv["z"] >= 3:  # probes z3 / z4: the plan only / nothing
            tot = sum(jnp.sum(x).astype(jnp.float32) for x in (item_a, item_b, starts, pages))
            shp = ((Hg, T, D), (Hg, T)) if HM else ((T, Hg, D), (T, Hg))
            o = jnp.zeros(shp[0], q_tok.dtype) + (tot == -1.5).astype(q_tok.dtype)
            return o, jnp.zeros(shp[1], jnp.float32)
        out = one(0, None)
        if num_chunks > 1:
            out = jax.lax.fori_loop(1, num_chunks, one, out)
        o, lse = out
        if HM:  # head-major [Hg, T, D], [Hg, T]
            return o, lse
        return o.reshape(T, Hg, D), lse.reshape(T, Hg)

    if not lv["c"]:  # probe c0: no overflow fallback (wrong if a chunk overflows)
        return run()
    if lv["c"] == 2:  # c2: the kernel always runs; the cond only replaces its result
        return jax.lax.cond(jnp.all(fits), lambda r: r, lambda r: fallback(), run())
    return jax.lax.cond(jnp.all(fits), run, fallback)
