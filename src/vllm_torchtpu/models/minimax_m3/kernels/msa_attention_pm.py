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
"""Page-major MSA prefill attention for 4-bit caches (TPU_MINIMAX_M3_MSA_PREFILL_K15).

`msa_attention_lse._kernel` runs a tile of `block_q` tokens over the union of
its tokens' selected pages: every token computes scores against every page of
the union, and masks the ones it did not select. At c48 a tile's union is
~47-65 pages while each token selects 16, so ~70 % of the score, softmax and
p @ v work is masked out.

This kernel turns the loop around (a block-sparse "plan / run" split): the
tokens of a window of `window` tokens are grouped by page, and each page runs
only against the tokens that selected it, `item` tokens (``item * H`` query
rows) per MXU step. Max-free softmax (`msa_attention_lse.MAX_FREE`) needs no
running max, so each (token, page) partial adds straight into the token's
f32 accumulators in VMEM, which the window divides out at its end.

Plan (`_plan`, XLA, once per call): one sort of the window's (page, token)
pairs gives the window's distinct pages (ascending) and, per page, its
tokens in `item`-token groups (the last one padded with a zero-limit copy of
its first token). Run (`_kernel`, one grid step per window): the window's
pages are copied once into one half of a double-buffered page buffer while
the previous window computes; for each page, the int4 rows unpack once and
every item of the page runs QK (fp8, `qk8`), the score scale, mask and
exp2, p @ v and the accumulator updates.

Numerics: every score and probability is computed by the same operations as
`msa_attention_lse._kernel` (fp8 queries, K scale on the score columns, V scale
on p, bf16 p @ v), and each token adds its pages in ascending key order as
the tile union does, so the row sums of single-group tiles add in the same
order. Only the f32 accumulation of p @ v across pages differs (per page vs
the MXU's contraction), at f32 rounding.

A window's distinct pages run in chunks of `cap` pages (one grid step each,
the next chunk's pages copied during the current one), so any number of
distinct pages fits; a window's last chunk writes it out.
"""

import functools
import math
import os

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.minimax_m3.kernels import page_table as page_table_lib

logger = init_logger(__name__)

K15_ENV = "TPU_MINIMAX_M3_MSA_PREFILL_K15"
# TPU_MINIMAX_M3_MSA_PREFILL_K15: "0"/unset = off; "1" = defaults; else
# "+"-separated levers: w<N> window tokens, i<N> tokens per item, c<N> page
# buffer slots per window, u<N> item loop unroll, k1 (each page's unpacked K / V
# staged in VMEM once, the items load them), p1 (software-pipelined item loop:
# the next group's slot decode and query gather ahead of this group's stores).
_DEFAULTS = dict(w=512, i=8, c=512, u=1, k=0, p=0)
_LOG2_E = math.log2(math.e)
_NO_KEY = jnp.iinfo(jnp.int32).max
_TOK_BITS = 16
# Item slot encoding: query row | accumulator row << 11 | limit << 22.
_ROW_BITS = 11
_MAX_UNROLL = 8
_RMW_TOKENS = 4


def k15_config(spec: str | None = None) -> dict | None:
    """Parsed TPU_MINIMAX_M3_MSA_PREFILL_K15 (or `spec`): None when off."""
    if spec is None:
        spec = os.environ.get(K15_ENV, "0")
    spec = spec.strip()
    if spec in ("", "0"):
        return None
    cfg = dict(_DEFAULTS)
    if spec != "1":
        for x in spec.split("+"):
            x = x.strip()
            if not x:
                continue
            if x[0] not in cfg or not x[1:].isdigit():
                raise ValueError(f"{K15_ENV}={spec!r}: unknown lever {x!r}")
            cfg[x[0]] = int(x[1:])
    if (
        cfg["w"] % 8
        or cfg["w"] + _MAX_UNROLL * cfg["i"] > 1 << _ROW_BITS
        or cfg["i"] < 1
        or not 1 <= cfg["u"] <= _MAX_UNROLL
        or cfg["c"] not in (128, 256, 512)
    ):
        raise ValueError(f"{K15_ENV}={spec!r}: bad window / item size")
    return cfg


def _trash_rows(n, window, item, unroll):
    """Accumulator row of each item slot that adds nothing: past the window,
    distinct within any `unroll` consecutive items (one loop iteration)."""
    j = jnp.arange(n, dtype=jnp.int32)
    return window + (j // item) % unroll * item + j % item


def _chunks(window, topk, cap, num_pool_pages):
    """Static page chunks a window may need: its distinct pages are at most
    its pairs and the pool's pages."""
    return max(1, -(-min(window * topk, num_pool_pages) // cap))


def _plan(
    selected, local_page, local_limit, *, window, item, cap, page_size, unroll=1,
    num_chunks=None,
):
    """Per window of `window` tokens (``selected [T, K]`` page keys, -1
    padded; T a multiple of `window`), its distinct pages ascending in
    `num_chunks` chunks of `cap` pages; per chunk row ``r = w * C + c``:

    ``keys [R, cap]``: the chunk's page keys (-1 past them); ``starts [R,
    1024]``: item offsets of its pages (``starts[j] .. starts[j + 1] - 1`` are
    page ``j``'s items, chunk-local); ``npages [R]``; ``items [R, NI *
    item]``: per item slot ``q row | accumulator row << 11 | limit << 22``
    (rows within the window; limit = visible slots of the page for that
    token; zero-limit slots add into trash rows past the window)."""
    num_tokens, topk = selected.shape
    nw = num_tokens // window
    n = window * topk
    nc = num_chunks or _chunks(window, topk, cap, n)
    # A chunk holds at most n pairs over at most `cap` pages; items per page
    # round up to `unroll`, and an unrolled group reads `unroll` - 1 past.
    ni = n // item + cap * unroll + _MAX_UNROLL
    # An SMEM block of a 1-D array: a multiple of 1024 entries.
    ni = -(-ni * item // 1024) * 1024 // item if 1024 % item == 0 else ni
    sel = selected.reshape(nw, n)
    tok = jnp.broadcast_to(
        jnp.arange(window, dtype=jnp.int32)[:, None], (window, topk)
    ).reshape(1, n)
    tok = jnp.broadcast_to(tok, (nw, n))
    key = jnp.where(sel >= 0, sel, _NO_KEY)
    key, tok = jax.lax.sort((key, tok), dimension=1, num_keys=2)
    valid = key != _NO_KEY
    idx = jnp.broadcast_to(jnp.arange(n, dtype=jnp.int32), (nw, n))
    prev_key = jnp.concatenate([jnp.full((nw, 1), -1, jnp.int32), key[:, :-1]], 1)
    prev_tok = jnp.concatenate([jnp.full((nw, 1), -1, jnp.int32), tok[:, :-1]], 1)
    newp = valid & (key != prev_key)
    dup = valid & (key == prev_key) & (tok == prev_tok)
    page_idx = jnp.cumsum(newp, axis=1, dtype=jnp.int32) - 1
    npages = jnp.sum(newp, axis=1, dtype=jnp.int32)
    nvalid = jnp.sum(valid, axis=1, dtype=jnp.int32)
    run_start = jax.lax.cummax(jnp.where(newp, idx, 0), axis=1)
    pos = idx - run_start
    starts_at = jnp.where(newp, idx, n)
    nxt = jax.lax.cummin(starts_at[:, ::-1], axis=1)[:, ::-1]
    nxt_excl = jnp.concatenate([nxt[:, 1:], jnp.full((nw, 1), n, jnp.int32)], 1)
    cnt = jnp.minimum(nxt_excl, nvalid[:, None]) - run_start
    # Items per page, a multiple of `unroll` (the loop runs whole groups).
    items_p = (cnt + item * unroll - 1) // (item * unroll) * unroll
    incl = jnp.cumsum(jnp.where(newp, items_p, 0), axis=1, dtype=jnp.int32)
    before = incl - items_p  # window items ahead of the entry's page
    chunk = jnp.minimum(page_idx // cap, nc - 1)
    j = page_idx % cap
    wrow = jnp.broadcast_to(jnp.arange(nw, dtype=jnp.int32)[:, None], (nw, n))
    crow = wrow * nc + chunk  # chunk row of the entry
    # Window items ahead of each chunk's first page.
    first = jnp.zeros((nw * nc,), jnp.int32).at[
        jnp.where(newp & (j == 0), crow, nw * nc)
    ].set(before, mode="drop")
    base = before - first[crow]
    slot = (base + pos // item) * item + pos % item
    gtok = jnp.minimum(wrow * window + tok, num_tokens - 1)
    lp = local_page[gtok]
    ll = local_limit[gtok]
    limit = jnp.where(key == lp, ll, page_size)
    limit = jnp.where(dup, 0, limit)
    trash = _trash_rows(ni * item, window, item, unroll)
    acc_row = jnp.where(limit > 0, tok, trash[jnp.clip(slot, 0, ni * item - 1)])
    val = tok | (acc_row << _ROW_BITS) | (limit << (2 * _ROW_BITS))
    items = jnp.broadcast_to(trash << _ROW_BITS, (nw * nc, ni * item))
    items = items.at[crow, jnp.where(valid, slot, ni * item)].set(val, mode="drop")
    keys = jnp.full((nw * nc, cap), -1, jnp.int32)
    keys = keys.at[crow, jnp.where(newp, j, cap)].set(key, mode="drop")
    starts = jnp.zeros((nw * nc, 1024), jnp.int32)
    starts = starts.at[crow, jnp.where(newp, j + 1, 1024)].set(
        incl - first[crow], mode="drop"
    )
    c_ids = jnp.arange(nc, dtype=jnp.int32)
    npc = jnp.clip(npages[:, None] - c_ids[None, :] * cap, 0, cap).reshape(-1)
    overflow = jnp.any(npages > nc * cap)
    return keys, starts, npc, items, overflow


def _kernel(
    pt_ref,  # SMEM page key -> physical page
    npc_ref,  # SMEM [steps] pages of each step's chunk
    keys_ref,  # SMEM block [cap]: this step's page keys
    next_keys_ref,  # SMEM block [cap]: the next step's
    starts_ref,  # SMEM block [1024]: this step's page item offsets
    items_ref,  # SMEM block [NI * item]: this step's items
    q_ref,  # [window, H, D] bf16
    kv_hbm_ref,  # [pages, S / 8, 4, G * 2D] u8
    sc_hbm_ref,  # [pages, R, S] f32
    o_ref,  # [window, H, D]
    lse_ref,  # [window, H]
    buf_ref,  # [2, cap, 1, S / 8, 4, 2D] u8
    sbuf_ref,  # [2, cap, 1, R, S] f32
    sem_ref,  # DMA [2, 2]
    acc_ref,  # [window + trash, H, D + S] f32: p @ v | lane-partial row sums
    *stage,  # with `stage_page`: the running page's K fp8 [S, D], V bf16 [S, D]
    sm_scale: float,
    head: int,
    k_row: int,
    v_row: int,
    cap: int,
    item: int,
    unroll: int,
    pipeline: bool,
    num_chunks: int,
):
    """Grid step ``s`` = chunk ``s % num_chunks`` of window ``s //
    num_chunks``: its pages (copied during the previous step) run their
    items into the window's accumulators; the window's last step writes the
    window out and clears them."""
    s_id = pl.program_id(0)
    nsteps = pl.num_programs(0)
    chunk = s_id % num_chunks
    half = s_id % 2
    window, num_heads, head_dim = q_ref.shape
    row_width = buf_ref.shape[-1]
    page_size = buf_ref.shape[3] * 8
    acc_width = acc_ref.shape[-1]
    fin_rows = 8

    def copies(hf, j, page):
        return (
            pltpu.make_async_copy(
                kv_hbm_ref.at[pl.ds(page, 1), :, :, pl.ds(head * row_width, row_width)],
                buf_ref.at[hf, j],
                sem_ref.at[hf, 0],
            ),
            pltpu.make_async_copy(
                sc_hbm_ref.at[pl.ds(page, 1)], sbuf_ref.at[hf, j], sem_ref.at[hf, 1]
            ),
        )

    def start_step(table_ref, n, hf):
        def body(j, carry):
            page = page_table_lib.load(pt_ref, table_ref[j])
            for c in copies(hf, j, page):
                c.start()
            return carry

        jax.lax.fori_loop(0, n, body, 0)

    @pl.when(s_id == 0)
    def _first():
        start_step(keys_ref, npc_ref[0], 0)
        zeros = jnp.zeros((fin_rows, num_heads, acc_width), jnp.float32)

        def zero(b, carry):
            acc_ref[pl.ds(pl.multiple_of(b * fin_rows, fin_rows), fin_rows)] = zeros
            return carry

        jax.lax.fori_loop(0, acc_ref.shape[0] // fin_rows, zero, 0)

    @pl.when(s_id + 1 < nsteps)
    def _next():
        start_step(next_keys_ref, npc_ref[jnp.minimum(s_id + 1, nsteps - 1)], 1 - half)

    def wait(j, carry):
        for c in copies(half, j, 0):
            c.wait()
        return carry

    num_pages = npc_ref[s_id]
    jax.lax.fori_loop(0, num_pages, wait, 0)

    scale = sm_scale * _LOG2_E
    slots = jax.lax.broadcasted_iota(jnp.int32, (1, page_size), 1)
    tok_mask = (1 << _TOK_BITS) - 1

    def page_body(j, carry):
        kv = buf_ref.at[half, j]
        words = kv.bitcast(jnp.uint32)[0, :, 0, :]
        rows = pltpu.bitcast(words, jnp.int4)  # [S, 2D] in slot order
        k8 = rows[:, :head_dim].astype(jnp.float8_e4m3fn)
        v16 = rows[:, head_dim:].astype(jnp.bfloat16)
        if stage:
            stage[0][...] = k8
            stage[1][...] = v16
        sc = sbuf_ref[half, j, 0]  # [R, S]
        sk = sc[k_row : k_row + 1]
        sv = sc[v_row : v_row + 1]
        ks = jnp.where(jnp.isfinite(sk), sk, 0.0) * scale
        vs = jnp.where(jnp.isfinite(sv), sv, 0.0)
        i0 = starts_ref[j]
        i1 = starts_ref[j + 1]

        row_mask = (1 << _ROW_BITS) - 1

        def load_group(g):
            """Decoded slots and gathered query rows of the `unroll` items of
            group `g` (a group may be past the page: its loads stay in
            bounds and the loop does not run it)."""
            out = []
            for u in range(unroll):
                base = (i0 + g * unroll + u) * item
                qrows, arows, lims = [], [], []
                for i in range(item):
                    e = items_ref[base + i]
                    qrows.append(e & row_mask)
                    arows.append((e >> _ROW_BITS) & row_mask)
                    lims.append(e >> (2 * _ROW_BITS))
                q = jnp.concatenate([q_ref[t] for t in qrows], axis=0)  # [item * H, D]
                out.append((tuple(arows), tuple(lims), q))
            return tuple(out)

        def run_item(arows, lims, q):
            k = stage[0][...] if stage else k8
            v = stage[1][...] if stage else v16
            s = jax.lax.dot_general(
                q.astype(jnp.float8_e4m3fn),
                k,
                (((1,), (1,)), ((), ())),
                preferred_element_type=jnp.float32,
            )  # [item * H, S]
            s = s * ks
            ps = []
            for i in range(item):
                s_i = s[i * num_heads : (i + 1) * num_heads]
                ps.append(jnp.exp2(jnp.where(slots < lims[i], s_i, -jnp.inf)))
            p = jnp.concatenate(ps, axis=0)
            pv = jax.lax.dot_general(
                (p * vs).astype(jnp.bfloat16),
                v,
                (((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )  # [item * H, D]
            # Distinct rows within a group (`_trash_rows`): loads, then stores,
            # `_RMW_TOKENS` tokens (16 vregs) at a time.
            for c0 in range(0, item, _RMW_TOKENS):
                ids = range(c0, min(item, c0 + _RMW_TOKENS))
                old = [acc_ref[arows[i]] for i in ids]
                new = [
                    o + jnp.concatenate([pv[i * num_heads : (i + 1) * num_heads], ps[i]], 1)
                    for i, o in zip(ids, old)
                ]
                for i, x in zip(ids, new):
                    acc_ref[arows[i]] = x

        def group_body(g, cur):
            # Software pipeline: the next group's slot decode and query
            # gather go ahead of this group's accumulator stores.
            nxt = load_group(g + 1)
            for x in cur:
                run_item(*x)
            return nxt

        def group_body_flat(g, carry):
            for x in load_group(g):
                run_item(*x)
            return carry

        if pipeline:
            jax.lax.fori_loop(0, (i1 - i0) // unroll, group_body, load_group(0))
        else:
            jax.lax.fori_loop(0, (i1 - i0) // unroll, group_body_flat, 0)
        return carry

    jax.lax.fori_loop(0, num_pages, page_body, 0)

    tiny = float(jnp.finfo(jnp.float32).tiny)
    zeros = jnp.zeros((fin_rows, num_heads, acc_width), jnp.float32)

    def fin(b, carry):
        rows = pl.ds(pl.multiple_of(b * fin_rows, fin_rows), fin_rows)
        x = acc_ref[rows]
        denom = jnp.sum(x[..., head_dim:], axis=2, keepdims=True)  # [8, H, 1]
        o_ref[rows] = (x[..., :head_dim] * (1.0 / jnp.maximum(denom, tiny))).astype(
            o_ref.dtype
        )
        lse_ref[rows] = jnp.log(denom)[..., 0]
        acc_ref[rows] = zeros
        return carry

    @pl.when(chunk == num_chunks - 1)
    def _finish():
        jax.lax.fori_loop(0, window // fin_rows, fin, 0)


def pm_attention(
    q,
    kv_cache,
    selected,
    local_page,
    local_limit,
    page_table,
    scale_cache,
    *,
    sm_scale: float,
    head: int,
    k_scale_row: int,
    v_scale_row: int,
    cfg: dict,
    interpret: bool = False,
    fallback=None,
):
    """``(out [T, H, D], lse [T, H], overflow)`` of max-free 4-bit `qk8`
    attention, token-major. ``q [T, H, D]`` (one KV head's query heads),
    ``selected [T, K]``, ``local_page`` / ``local_limit [T]``. With
    `fallback` (a no-argument callable giving token-major ``(out, lse)``),
    a call whose plan overflows the page buffer runs it instead (a
    `lax.cond`); without, the results of an overflowing call are wrong."""
    num_tokens, num_heads, head_dim = q.shape
    window, item, cap = cfg["w"], cfg["i"], cfg["c"]
    window = min(window, max(8, -(-num_tokens // 8) * 8))
    pad = -num_tokens % window
    if pad:
        q = jnp.pad(q, ((0, pad), (0, 0), (0, 0)))
        selected = jnp.pad(selected, ((0, pad), (0, 0)), constant_values=-1)
        local_page = jnp.pad(local_page, (0, pad), constant_values=-1)
        local_limit = jnp.pad(local_limit, (0, pad))
    page_size = kv_cache.shape[1] * 8
    nc = _chunks(window, selected.shape[1], cap, kv_cache.shape[0])
    keys, starts, npc, items, _ = _plan(
        selected, local_page, local_limit,
        window=window, item=item, cap=cap, page_size=page_size, unroll=cfg["u"],
        num_chunks=nc,
    )
    out, lse = _run(
        q, kv_cache, scale_cache, page_table, keys, starts, npc, items,
        sm_scale=sm_scale, head=head, k_scale_row=k_scale_row,
        v_scale_row=v_scale_row, cfg=cfg, window=window, num_chunks=nc,
        interpret=interpret,
    )
    return out[:num_tokens], lse[:num_tokens], jnp.zeros((), bool)


def _run(
    q, kv_cache, scale_cache, page_table, keys, starts, npc, items, *,
    sm_scale, head, k_scale_row, v_scale_row, cfg, window, num_chunks, interpret,
):
    total, num_heads, head_dim = q.shape
    nsteps = total // window * num_chunks
    item, cap = cfg["i"], cfg["c"]
    _, rows_per_page, packing, _ = kv_cache.shape
    page_size = rows_per_page * 8
    ni_slots = items.shape[1]
    row_width = 2 * head_dim
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=2,
        grid=(nsteps,),
        in_specs=[
            pl.BlockSpec((cap,), lambda s, *_: (s,), memory_space=pltpu.SMEM),
            pl.BlockSpec(
                (cap,), lambda s, *_: (jnp.minimum(s + 1, nsteps - 1),),
                memory_space=pltpu.SMEM,
            ),
            pl.BlockSpec((1024,), lambda s, *_: (s,), memory_space=pltpu.SMEM),
            pl.BlockSpec((ni_slots,), lambda s, *_: (s,), memory_space=pltpu.SMEM),
            pl.BlockSpec(
                (window, num_heads, head_dim), lambda s, *_: (s // num_chunks, 0, 0)
            ),
            pl.BlockSpec(memory_space=pl.ANY),
            pl.BlockSpec(memory_space=pl.ANY),
        ],
        out_specs=[
            pl.BlockSpec(
                (window, num_heads, head_dim), lambda s, *_: (s // num_chunks, 0, 0)
            ),
            pl.BlockSpec((window, num_heads), lambda s, *_: (s // num_chunks, 0)),
        ],
        scratch_shapes=[
            pltpu.VMEM((2, cap, 1, rows_per_page, packing, row_width), kv_cache.dtype),
            pltpu.VMEM((2, cap, 1) + scale_cache.shape[1:], jnp.float32),
            pltpu.SemaphoreType.DMA((2, 2)),
            # Accumulators [p @ v | row sums] of the window's tokens and
            # `_MAX_UNROLL` items' trash rows.
            pltpu.VMEM(
                (window + -(-_MAX_UNROLL * item // 8) * 8, num_heads, head_dim + page_size),
                jnp.float32,
            ),
            *(
                [
                    pltpu.VMEM((page_size, head_dim), jnp.float8_e4m3fn),
                    pltpu.VMEM((page_size, head_dim), jnp.bfloat16),
                ]
                if cfg["k"]
                else []
            ),
        ],
    )
    out, lse = pl.pallas_call(
        functools.partial(
            _kernel,
            sm_scale=sm_scale,
            head=head,
            k_row=k_scale_row,
            v_row=v_scale_row,
            cap=cap,
            item=item,
            unroll=cfg["u"],
            pipeline=bool(cfg["p"]),
            num_chunks=num_chunks,
        ),
        grid_spec=grid_spec,
        out_shape=[
            jax.ShapeDtypeStruct((total, num_heads, head_dim), q.dtype),
            jax.ShapeDtypeStruct((total, num_heads), jnp.float32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=60 * 1024 * 1024,
            disable_bounds_checks=True,
            disable_semaphore_checks=True,
        ),
        interpret=interpret,
        name="minimax_m3_msa_pm_attention",
    )(
        page_table,
        npc,
        keys.reshape(-1),
        keys.reshape(-1),
        starts.reshape(-1),
        items.reshape(-1),
        q,
        kv_cache,
        scale_cache,
    )
    return out, lse
