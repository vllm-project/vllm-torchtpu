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
"""Page-major MSA sparse attention with log-sum-exp, for prefill-size calls.

`msa_attention_lse` runs each tile of 32 tokens over the union of its
tokens' pages. A prefill chunk's tokens share a small set of pages, but each
tile takes a scattered subset of it, so a tile's union is several times a
token's pages and most of each visit is masked work. With
`msa_attention_lse.MAX_FREE` every (token, page) term of a softmax adds with
no running max, in any order: here the call's (token, page) pairs are sorted
by page and each page attends exactly the tokens that selected it, `ITEM_TOKENS`
at a time (an item), so the call's visits are about its pairs / `ITEM_TOKENS`
plus its pages.

An item gathers its tokens' queries (token-major, ``[R * H, D]``), computes
``s = q k^T`` with the page's keys as the MXU weights, ``p = exp2(s)`` and
``p v``, and adds the rows and p itself (the softmax sums, per page slot) into
its tokens' f32 accumulators, which hold the whole call in VMEM; the finish
sums the slots over the lanes. Scores keep
the keys along the lanes, so a 4-bit page's per-token K scales are a lane
vector on the score columns; its V scales scale the value rows, as in
`msa_attention_lse` (a slot past a page's newest token may hold any scale
bits: it meets p = 0, so only a finite product is safe, never a reciprocal).
"""

import functools
import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.models.minimax_m3.kernels import msa_attention, msa_fp4

# Tokens per item: an item's matmuls stream ITEM_TOKENS * H query rows.
ITEM_TOKENS = 32
# Items whose page copies are in flight ahead of the running ones.
AHEAD = 32
# Items a loop step runs side by side (their matmuls overlap each other's
# accumulations; kernel bench, captured served selections, 4-bit, per
# 2,048-token call: 8 / 16 / 32 items with as many copies ahead -, -3.7 %,
# -7 %; 32 items 16 ahead +7..+11 %). AHEAD + UNROLL, the page ring, is a
# power of two: a ring slot is then a mask (24 slots: +3.5 %).
UNROLL = 32
# Tokens whose accumulator rows an item loads before it stores them.
_RMW_TOKENS = 8
# Tokens a call attends: their accumulators (2 x (T + 1) * H * D f32) and
# token-major queries stay in VMEM, their work list in SMEM.
BLOCK_TOKENS = 2048
# A token's softmax sums accumulate per page slot, one lane each, beside its
# rows and are summed over the lanes once at the end (the PV matmul's ones
# columns cost as much MXU time as the values: kernel bench, -10 % without).
_SUM_COLS = 128
# The output leaves in up to this many copies per head (of whole groups),
# each started once its rows are done.
_OUT_CHUNKS = 8
# Tokens a finish step normalizes and turns head-major: a bf16 sublane tile.
_OUT_GROUP_TOKENS = 16
# Groups a finish loop step runs side by side (their matmuls overlap).
_FINISH_UNROLL = 16
_TOKEN_BITS = 11  # tokens of a block, the low bits of a sorted pair
# An item word: the item's page key above its length in pairs (1 ..
# ITEM_TOKENS) in the low bits.
_LENGTH_BITS = 6
# A pair's work word: its token in the low bits, the slots of the page it
# sees above them.
_SEEN_SHIFT = 16
_LOG2_E = math.log2(math.e)
_INT_MAX = jnp.iinfo(jnp.int32).max
_LANES = 128
# Entries past a block's pairs: the copies run `AHEAD` items ahead of a loop
# step, which reads up to `UNROLL` + 1 items past its first one, all without
# bounds checks (an item there starts every `ITEM_TOKENS` pairs).
_PAIR_PAD = (AHEAD + 2 * UNROLL + 1) * ITEM_TOKENS
# Above `msa_attention._VMEM_LIMIT_BYTES` (48 MiB): a 2,048-token block of 16
# heads holds ~50 MiB of queries (both layouts) and f32 accumulators
# (`fits`); 1,024-token blocks fit 48 MiB but cost 13-28 % more kernel time
# (kernel bench).
_VMEM_LIMIT_BYTES = 56 * 1024 * 1024


def _bits(n: int) -> int:
    return max(int(n - 1).bit_length(), 1)


def page_bytes(kv_cache, head_dim: int, scale_cache=None) -> int:
    """Bytes of one KV head's page (and its scale page) in the page ring."""
    _, rows_per_page, packing, _ = kv_cache.shape
    size = rows_per_page * packing * 2 * head_dim * kv_cache.dtype.itemsize
    if scale_cache is not None:
        size += math.prod(scale_cache.shape[1:]) * scale_cache.dtype.itemsize
    return size


def fits(
    num_tokens: int,
    num_keys: int,
    num_heads: int,
    head_dim: int,
    page_size: int,
    ring_page_bytes: int,
) -> bool:
    """Whether a call fits the kernel: its pairs pack into one int32 sort key
    (`plan`), its rows and its sums per page slot are one lane tile wide, an
    output group's rows (`_OUT_GROUP_TOKENS` tokens) whole 128-row blocks, and
    its queries, accumulators and page ring (`page_bytes` a page) within the
    VMEM limit."""
    bt = block_tokens(num_tokens)
    # q token- and head-major, acc, sums
    vmem = (bt + 1) * num_heads * head_dim * (2 + 2 + 2 * 4)
    vmem += (AHEAD + UNROLL) * ring_page_bytes
    return (
        _bits(num_keys) + _TOKEN_BITS + 1 <= 31
        and _bits(num_keys) + _LENGTH_BITS <= 31
        and head_dim == page_size == _SUM_COLS
        and _OUT_GROUP_TOKENS * num_heads % _LANES == 0
        and vmem <= _VMEM_LIMIT_BYTES - 2 * 1024 * 1024
    )


def plan(keys, local_key, local_limit, page_size, num_keys):
    """A block's (token, page) pairs sorted by (whole page seen, page key,
    token): ``(words, items [N + _PAIR_PAD], starts [3])``. They sort as
    ``whole << (key bits + _TOKEN_BITS) | key << _TOKEN_BITS | token``, so the
    pairs that see only part of their page (a token on its local page) come
    first and no item mixes the two. A pair's word holds the token and,
    for a partly seen page, above `_SEEN_SHIFT` the slots the token sees (its
    `local_limit`). A repeated pair (a key twice in a token's row adds
    nothing) and the words past the valid pairs name the padding token
    (`num_tokens`). ``items[i]`` is the page key of pair ``i`` above
    (`_LENGTH_BITS`) the length of an item that starts there: to its run's
    end, at most `ITEM_TOKENS`. Invalid pairs and the entries past the pairs
    name page key 0 (past them, items are `ITEM_TOKENS` long). The partly seen pairs are
    ``starts[0] .. starts[1] - 1``, the wholly seen ones ``starts[1] ..
    starts[2] - 1`` (the invalid ones sort last)."""
    num_tokens, topk = keys.shape
    key_bits = _bits(num_keys)
    if num_tokens > 1 << _TOKEN_BITS or key_bits + _TOKEN_BITS + 1 > 31:
        raise ValueError(f"{num_tokens} tokens over {num_keys} page keys do not pack")
    n = num_tokens * topk
    tok = jax.lax.broadcasted_iota(jnp.int32, keys.shape, 0)

    def flat(x):
        """Column by column: the order is free (the sort sets it) and the
        selections come laid out that way (row by row cost two relayout
        copies, kernel bench)."""
        return x.T.reshape(-1)

    seen = jnp.where(keys == local_key[:, None], local_limit[:, None], page_size)
    whole = seen >= page_size
    valid = keys >= 0
    # Unstable: equal pairs (a repeated key) carry equal `seen`, and a stable
    # sort adds an index operand (kernel bench: 17.6 -> 7.9 us per block).
    pairs, seen = jax.lax.sort(
        (
            flat(
                jnp.where(
                    valid,
                    (whole.astype(jnp.int32) << (key_bits + _TOKEN_BITS))
                    | (keys << _TOKEN_BITS)
                    | tok,
                    _INT_MAX,
                )
            ),
            flat(seen),
        ),
        num_keys=1,
        is_stable=False,
    )
    used = pairs != jnp.roll(pairs, 1).at[0].set(-1)
    token = jnp.where(used, pairs & ((1 << _TOKEN_BITS) - 1), num_tokens)
    words = jnp.where(seen < page_size, token | (seen << _SEEN_SHIFT), token)
    words = jnp.pad(words, (0, _PAIR_PAD), constant_values=num_tokens)
    run = pairs >> _TOKEN_BITS
    # A min over the next ITEM_TOKENS - 1 pairs' keys (XLA's reverse cummin
    # over the whole block, then capped, took ~3x the time: kernel bench).
    padded = jnp.pad(run, (0, ITEM_TOKENS), constant_values=-1)
    length = jnp.full((n,), ITEM_TOKENS, jnp.int32)
    for k in range(ITEM_TOKENS - 1, 0, -1):
        length = jnp.where(padded[k : k + n] != run, k, length)
    # Invalid pairs (sorted last) name page key 0: the copies run past the
    # valid pairs, and their page-table lookup must stay inside the table.
    key = jnp.where(
        pairs != _INT_MAX, (pairs >> _TOKEN_BITS) & ((1 << key_bits) - 1), 0
    )
    items = jnp.pad(
        (key << _LENGTH_BITS) | length, (0, _PAIR_PAD), constant_values=ITEM_TOKENS
    )
    count = jnp.sum(valid.astype(jnp.int32))
    partial = jnp.sum((valid & ~whole).astype(jnp.int32))
    return words, items, jnp.stack([jnp.int32(0), partial, count])


def _permutation(n: int, m: int) -> jax.Array:
    """The bf16 matrix ``P`` with ``(P @ x)[i * m + j] = x[j * n + i]``: on
    the MXU, the rows of ``x [m * n, D]`` (``m`` blocks of ``n``) regrouped
    as ``n`` blocks of ``m``, exactly (one bf16 term per output)."""
    row = jax.lax.broadcasted_iota(jnp.int32, (m * n, m * n), 0)
    col = jax.lax.broadcasted_iota(jnp.int32, (m * n, m * n), 1)
    return (col == (row % m) * n + row // m).astype(jnp.bfloat16)


def _token_major(qh_ref, q_ref, scale: float):
    """Head-major queries ``qh_ref [H, T, D]`` -> token-major ``q_ref [T + 1,
    H, D]`` times `scale` (in f32, then bf16), `_OUT_GROUP_TOKENS` tokens at a
    time; the last row (padding tokens') a copy of the first."""
    num_heads, num_tokens, head_dim = qh_ref.shape
    g = _OUT_GROUP_TOKENS
    to_tokens = _permutation(g, num_heads)  # row t * H + h <- row h * g + t
    q_rows = q_ref.reshape(q_ref.shape[0] * num_heads, head_dim)

    def group(i, carry):
        x = jnp.concatenate(
            [qh_ref[h, pl.ds(pl.multiple_of(i * g, g), g)] for h in range(num_heads)]
        )
        y = jnp.dot(to_tokens, x, preferred_element_type=jnp.float32) * scale
        rows = pl.ds(pl.multiple_of(i * g * num_heads, g * num_heads), g * num_heads)
        q_rows[rows] = y.astype(q_ref.dtype)
        return carry

    jax.lax.fori_loop(0, num_tokens // g, group, 0, unroll=_FINISH_UNROLL)
    q_ref[num_tokens] = q_ref[0]


def _kernel(
    block_ref,  # [1] the call's block of tokens
    starts_ref,  # [3] (`plan`)
    words_hbm_ref,  # [N + _PAIR_PAD] the block's work list (`plan`)
    items_hbm_ref,  # [N + _PAIR_PAD]
    page_table_hbm_ref,  # page key -> physical page
    *refs,  # queries ([Hg, T, D] head-major, the heads in order), kv pages
    # [pages, S / p, p, G * 2D], [scale pages], [earlier blocks' out
    # (aliased)], out (HBM), lse, q, acc ([values | sums]), page ring,
    # semaphores, work list and page table (SMEM), head-major queries, [scale
    # ring, semaphores]
    head: int,
    fp4_rows: tuple[int, int] | None,
    aliased: bool,
    num_q: int,
    q_scale: float,
):
    q_hbm_refs, (kv_hbm_ref, *refs) = refs[:num_q], refs[num_q:]
    fp4 = fp4_rows is not None
    if fp4:
        scale_hbm_ref, *refs = refs
    if aliased:
        refs = refs[1:]
    out_hbm_ref, lse_ref, q_ref, acc_ref, buf_ref, sem_ref = refs[:6]
    words_ref, items_ref, page_table_ref, qh_ref = refs[6:10]
    scale_buf_ref, scale_sem_ref = refs[10:12] if fp4 else (None, None)
    rows_tok, num_heads, head_dim = q_ref.shape
    block_tokens = rows_tok - 1  # the last row: padding rows' (any) query
    rows_per_page, packing = buf_ref.shape[2:4]
    page_size = rows_per_page * (msa_fp4.TOKENS_PER_WORD if fp4 else packing)
    width = 2 * head_dim
    ring = buf_ref.shape[0]
    b = block_ref[0]
    token_mask = (1 << _SEEN_SHIFT) - 1

    def advance(o):
        """The first pair of the item after the one at pair `o` (in-flight
        copies stay distinct past the pairs too)."""
        return o + (items_ref[o] & ((1 << _LENGTH_BITS) - 1))

    def copies(slot, o):
        page = page_table_ref[items_ref[o] >> _LENGTH_BITS]
        cps = [
            pltpu.make_async_copy(
                kv_hbm_ref.at[pl.ds(page, 1), :, :, pl.ds(head * width, width)],
                buf_ref.at[slot],
                sem_ref.at[slot],
            )
        ]
        if fp4:
            cps.append(
                pltpu.make_async_copy(
                    scale_hbm_ref.at[pl.ds(page, 1)],
                    scale_buf_ref.at[slot],
                    scale_sem_ref.at[slot],
                )
            )
        return cps

    rows = pl.ds(pl.multiple_of(b * block_tokens, block_tokens), block_tokens)
    q_copies, h = [], 0
    for x_ref in q_hbm_refs:
        q_copies.append(
            pltpu.make_async_copy(
                x_ref.at[:, rows], qh_ref.at[pl.ds(h, x_ref.shape[0])], sem_ref.at[ring]
            )
        )
        h += x_ref.shape[0]
    # The work list's copies into SMEM run beside the queries' and the
    # zeroing (as scalar prefetch they came before the kernel's start).
    list_copies = [
        pltpu.make_async_copy(src, dst, sem_ref.at[ring + 1])
        for src, dst in (
            (words_hbm_ref, words_ref),
            (items_hbm_ref, items_ref),
            (page_table_hbm_ref, page_table_ref),
        )
    ]
    for cp in q_copies + list_copies:
        cp.start()
    acc_ref[...] = jnp.zeros_like(acc_ref)
    for cp in q_copies:
        cp.wait()
    _token_major(qh_ref, q_ref, q_scale)
    if fp4:
        slot_lanes = jax.lax.broadcasted_iota(jnp.int32, (1, page_size), 1)
    else:  # the slot of each key a bitcast 8-bit page puts on each lane
        slot_lanes = msa_attention._bitcast_slots(rows_per_page, packing).T

    def attend(slot, o, end, partial):
        """The item at pair `o` (its page in ring slot `slot`) of a segment
        ending at `end`: its tokens and their rows ``[R * H, D + S]``, the
        values then each slot's softmax term. Only a `partial` segment's
        tokens see part of their page (and carry their slot counts)."""
        count = jnp.minimum(advance(o), end) - o
        words = [words_ref[o + r] for r in range(ITEM_TOKENS)]
        # Slots past the item's pairs (another page's pairs) take the padding
        # token, so the item's other tokens are distinct (`accumulate`).
        toks = [
            jnp.where(r < count, (w & token_mask) if partial else w, block_tokens)
            for r, w in enumerate(words)
        ]
        seen = [w >> _SEEN_SHIFT for w in words] if partial else None
        q = jnp.concatenate([q_ref[t] for t in toks], axis=0)  # [R * H, D]
        if fp4:
            k_row, v_row = fp4_rows
            page_rows, sk, sv = msa_attention._fp4_page(
                buf_ref.at[slot], scale_buf_ref.at[slot], k_row, v_row
            )  # int4 rows as bf16 (exact); scales [1, S]
        else:
            page_words = buf_ref.at[slot].bitcast(jnp.uint32)[0, :, 0, :]
            page_rows = pltpu.bitcast(page_words, buf_ref.dtype)  # [S, 2D] as stored
        k, v = page_rows[:, :head_dim], page_rows[:, head_dim:]
        s = jax.lax.dot_general(
            q, k, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
        )  # [R * H, S]
        if fp4:
            s = s * sk
        if partial:
            s = jnp.concatenate(
                [
                    jnp.where(
                        slot_lanes < n, s[r * num_heads : (r + 1) * num_heads], -jnp.inf
                    )
                    for r, n in enumerate(seen)
                ],
                axis=0,
            )
        p = jnp.exp2(s).astype(jnp.bfloat16)
        if fp4:
            v = v * sv.reshape(page_size, 1)
        o_rows = jax.lax.dot_general(
            p,
            v.astype(jnp.bfloat16),
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        # The values, then the sums of the terms they were weighted by (as
        # rounded for the matmul).
        accumulate(toks, jnp.concatenate([o_rows, p.astype(jnp.float32)], axis=1))

    def accumulate(toks, rows):
        """Adds ``rows [R * H, D + S]`` into the tokens' accumulators. An
        item's tokens are distinct but the padding token: a group's loads all
        come before its stores, so they do not wait on each other's stores,
        and a group holds few enough rows to stay in registers."""
        for g in range(0, len(toks), _RMW_TOKENS):
            group = list(enumerate(toks))[g : g + _RMW_TOKENS]
            old = [acc_ref[t] for _, t in group]
            for (r, t), x in zip(group, old):
                acc_ref[t] = x + rows[r * num_heads : (r + 1) * num_heads]

    def ring_slot(i):  # i >= 0
        return i & (ring - 1) if ring & (ring - 1) == 0 else i % ring

    def segment(start, end, partial):
        """The items of pairs ``start .. end - 1``, `UNROLL` side by side per
        loop step, their pages copied `AHEAD` items ahead."""

        def step(state):
            n, o, pf = state
            os = [o]
            for _ in range(UNROLL - 1):
                os.append(advance(os[-1]))
            for u in range(UNROLL):
                for cp in copies(ring_slot(n + u + AHEAD), pf):
                    cp.start()
                pf = advance(pf)
            for u, o_u in enumerate(os):
                for cp in copies(ring_slot(n + u), o_u):
                    cp.wait()
            for u, o_u in enumerate(os):
                attend(ring_slot(n + u), o_u, end, partial)
            return n + UNROLL, advance(os[-1]), pf

        pf = start
        for d in range(AHEAD):
            for cp in copies(d, pf):
                cp.start()
            pf = advance(pf)
        n, _, _ = jax.lax.while_loop(lambda s: s[1] < end, step, (0, start, pf))
        # Items n .. n + AHEAD - 1 were started past the pairs: drain them.
        for d in range(AHEAD):
            for cp in copies(ring_slot(n + d), end):
                cp.wait()

    for cp in list_copies:
        cp.wait()
    segment(starts_ref[0], starts_ref[1], partial=True)
    segment(starts_ref[1], starts_ref[2], partial=False)

    # Results normalized `_OUT_GROUP_TOKENS` tokens at a time, turned
    # head-major (rows h * T + t) on the MXU by a permutation matrix (exact:
    # one bf16 term per output) into the query buffer (no longer read), and
    # copied out a chunk at a time as they are done; the logs of the sums go
    # out lane-dense, token-major, one 128-row block per lse row.
    floor = jnp.finfo(jnp.float32).tiny
    out_rows = q_ref.reshape(rows_tok * num_heads, head_dim)
    acc_rows = acc_ref.reshape(rows_tok * num_heads, head_dim + _SUM_COLS)
    group_rows = _OUT_GROUP_TOKENS * num_heads
    # Output row h * G + t of a group takes its input row t * H + h.
    head_major = _permutation(num_heads, _OUT_GROUP_TOKENS)
    # The sums are equal along the lanes: row j's is on lane j of the diagonal
    # (no transpose of the block).
    diagonal = jax.lax.broadcasted_iota(
        jnp.int32, (_LANES, _LANES), 0
    ) == jax.lax.broadcasted_iota(jnp.int32, (_LANES, _LANES), 1)
    block_rows = block_tokens * num_heads
    chunks = next(
        c for c in (_OUT_CHUNKS, 4, 2, 1) if block_tokens % (c * _OUT_GROUP_TOKENS) == 0
    )
    chunk_rows = block_rows // chunks
    chunk_tokens = chunk_rows // num_heads

    def out_copies(c):
        return [
            pltpu.make_async_copy(
                out_rows.at[pl.ds(h * block_tokens + c * chunk_tokens, chunk_tokens)],
                out_hbm_ref.at[
                    h, pl.ds(b * block_tokens + c * chunk_tokens, chunk_tokens)
                ],
                sem_ref.at[ring],
            )
            for h in range(num_heads)
        ]

    def finish(i, carry):
        at = pl.ds(pl.multiple_of(i * group_rows, group_rows), group_rows)
        denom = lane_sums(acc_rows[at, head_dim:])  # equal along the lanes
        x = acc_rows[at, :head_dim] * (1.0 / jnp.maximum(denom, floor))
        y = jnp.dot(
            head_major, x.astype(out_rows.dtype), preferred_element_type=jnp.float32
        ).astype(out_rows.dtype)
        for h in range(num_heads):
            t = pl.multiple_of(h * block_tokens + i * _OUT_GROUP_TOKENS, 16)
            out_rows[pl.ds(t, _OUT_GROUP_TOKENS), :] = y[
                h * _OUT_GROUP_TOKENS : (h + 1) * _OUT_GROUP_TOKENS
            ]
        for j in range(group_rows // _LANES):
            sums = jnp.sum(
                jnp.where(diagonal, denom[j * _LANES : (j + 1) * _LANES], 0.0),
                axis=0,
                keepdims=True,
            )
            lse_ref[pl.ds(i * (group_rows // _LANES) + j, 1), :] = jnp.log(sums)
        return carry

    ones = jnp.ones((_SUM_COLS, _LANES), jnp.bfloat16)

    def lane_sums(x):
        """Each row's sum over its lanes, on every lane, on the MXU from two
        bf16 parts of the f32 partials (to ~2^-17 relative; a lane reduction
        lowers through transposes, ~4x the cost)."""
        hi = x.astype(jnp.bfloat16)
        lo = (x - hi.astype(jnp.float32)).astype(jnp.bfloat16)
        return jnp.dot(hi, ones, preferred_element_type=jnp.float32) + jnp.dot(
            lo, ones, preferred_element_type=jnp.float32
        )

    def finish_chunk(c, carry):
        unroll = math.gcd(_FINISH_UNROLL, chunk_rows // group_rows)
        steps = chunk_rows // group_rows // unroll

        def finish_step(i, carry):
            for u in range(unroll):
                finish(i * unroll + u, carry)
            return carry

        jax.lax.fori_loop(c * steps, (c + 1) * steps, finish_step, 0)
        for cp in out_copies(c):
            cp.start()
        return carry

    jax.lax.fori_loop(0, chunks, finish_chunk, 0)
    for c in range(chunks):
        for cp in out_copies(c):
            cp.wait()


def block_tokens(num_tokens: int) -> int:
    """Tokens per grid step: equal blocks of at most `BLOCK_TOKENS`, whole
    multiples of `_OUT_GROUP_TOKENS` (``T * H`` whole 128-row blocks)."""
    blocks = -(-num_tokens // BLOCK_TOKENS)
    return -(-num_tokens // blocks // _OUT_GROUP_TOKENS) * _OUT_GROUP_TOKENS


def msa_page_attention_lse(
    q,
    kv_cache,
    keys,
    local_key,
    local_limit,
    page_table,
    *,
    sm_scale: float,
    head: int = 0,
    scale_cache=None,
    k_scale_row: int = 0,
    v_scale_row: int = 1,
    q_head_major: bool = True,
    interpret: bool = False,
):
    """`msa_attention_lse.msa_sparse_attention_lse` (`MAX_FREE`) with
    head-major results: ``q [H, T, D]`` (or a pair of such arrays holding the
    heads in order; ``[T, H, D]`` without `q_head_major`), ``keys [T, K]``
    page keys (-1: none), a token's keys a set -> ``(out [H, T, D], lse [H,
    T] f32)``. A token with no page gets a zero output and ``lse = -inf``."""
    msa_attention.check_cache(kv_cache, scale_cache)
    if q_head_major:
        qs = q if isinstance(q, tuple) else (q,)
    else:
        qs = (q.transpose(1, 0, 2),)
    num_tokens, head_dim = qs[0].shape[1:]
    num_heads = sum(x.shape[0] for x in qs)
    q_dtype = qs[0].dtype
    num_keys = page_table.shape[0]
    page_size = msa_attention.page_tokens(kv_cache)
    ring_page_bytes = page_bytes(kv_cache, head_dim, scale_cache)
    if not fits(num_tokens, num_keys, num_heads, head_dim, page_size, ring_page_bytes):
        raise ValueError(
            f"{num_heads} x {num_tokens} queries over {num_keys} page keys do not fit"
        )
    bt = block_tokens(num_tokens)
    num_blocks = -(-num_tokens // bt)
    pad = num_blocks * bt - num_tokens
    if pad:
        qs = tuple(jnp.pad(x, ((0, 0), (0, pad), (0, 0))) for x in qs)
    keys = jnp.pad(keys, ((0, pad), (0, 0)), constant_values=-1)
    local_key = jnp.pad(local_key, (0, pad), constant_values=-1)
    local_limit = jnp.pad(local_limit, (0, pad))
    fp4 = scale_cache is not None
    _, rows_per_page, packing, _ = kv_cache.shape
    ring = AHEAD + UNROLL
    block_rows = bt * num_heads
    list_len = bt * keys.shape[1] + _PAIR_PAD
    scratch = [
        pltpu.VMEM((bt + 1, num_heads, head_dim), jnp.bfloat16),
        pltpu.VMEM((bt + 1, num_heads, head_dim + _SUM_COLS), jnp.float32),
        pltpu.VMEM((ring, 1, rows_per_page, packing, 2 * head_dim), kv_cache.dtype),
        pltpu.SemaphoreType.DMA((ring + 2,)),
        pltpu.SMEM((list_len,), jnp.int32),
        pltpu.SMEM((list_len,), jnp.int32),
        pltpu.SMEM((num_keys,), jnp.int32),
        pltpu.VMEM((num_heads, bt, head_dim), q_dtype),
    ]
    args = [*qs, kv_cache]
    if fp4:
        args.append(scale_cache)
        scratch += [
            pltpu.VMEM((ring, 1) + scale_cache.shape[1:], scale_cache.dtype),
            pltpu.SemaphoreType.DMA((ring,)),
        ]
    # One call per block: a call's work list lives in SMEM.
    out, lses = None, []
    for b in range(num_blocks):
        rows = slice(b * bt, (b + 1) * bt)
        words, items, starts = plan(
            keys[rows], local_key[rows], local_limit[rows], page_size, num_keys
        )
        operands = (jnp.full((1,), b, jnp.int32), starts)
        call_args = [words, items, page_table] + args + ([] if out is None else [out])
        grid_spec = pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=len(operands),
            grid=(1,),
            in_specs=[pl.BlockSpec(memory_space=pl.ANY)] * len(call_args),
            out_specs=[
                pl.BlockSpec(memory_space=pl.ANY),
                pl.BlockSpec((block_rows // _LANES, _LANES), lambda i, *_: (0, 0)),
            ],
            scratch_shapes=scratch,
        )
        out, lse = pl.pallas_call(
            functools.partial(
                _kernel,
                head=head,
                fp4_rows=(k_scale_row, v_scale_row) if fp4 else None,
                aliased=out is not None,
                num_q=len(qs),
                q_scale=sm_scale * _LOG2_E,
            ),
            grid_spec=grid_spec,
            out_shape=[
                jax.ShapeDtypeStruct(
                    (num_heads, num_blocks * bt, head_dim), jnp.bfloat16
                ),
                jax.ShapeDtypeStruct((block_rows // _LANES, _LANES), jnp.float32),
            ],
            input_output_aliases={}
            if out is None
            else {len(operands) + len(call_args) - 1: 0},
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("arbitrary",),
                vmem_limit_bytes=_VMEM_LIMIT_BYTES,
                disable_bounds_checks=True,
            ),
            interpret=interpret,
            name="minimax_m3_msa_page_attention_lse",
        )(*operands, *call_args)
        lses.append(lse)
    lse = jnp.concatenate(lses, axis=0) if num_blocks > 1 else lses[0]
    lse = lse.reshape(num_blocks * bt, num_heads)[:num_tokens]
    return out[:, :num_tokens], lse.T
