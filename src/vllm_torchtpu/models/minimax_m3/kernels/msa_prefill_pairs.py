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
"""Page-major MSA prefill attention over a 4-bit cache, with log-sum-exps.

`msa_attention_lse` runs each query tile over the union of its tokens'
selected pages, so every row of the tile pays for every page of the union:
on served c48 DCP 2 selections a 2,048-token call computes 2.7-7.3x as many
(token, page) score blocks as there are selected pairs. Here a chunk's
(page, token) pairs are sorted by page and cut into blocks of `PAIR_BLOCK`
tokens of one page; a block's query rows are scored against its page,
exponentiated and multiplied by the page's values, and its ``p @ v`` and
softmax sums are added into per-token accumulators. The blocks run as a
three-stage software pipeline (scores, products, adds) so one block's
matmuls overlap another's vector work.

The sums over pages need no rescale only with the max-free softmax
(``p = exp2(s)`` against 0), so this path requires it; its queries stay
bf16, so it takes `msa_attention_lse.MAX_FREE_BF16_QUERIES`. Outputs match
`msa_attention_lse.msa_sparse_attention_lse` (head-major ``out [H, T, D]``,
``lse [H, T]``; a token that sees no slot gets a zero output and
``lse = -inf``) to tolerance: the sums run in another
order, and the softmax sum adds the bf16-rounded p the values multiply.
"""

import functools
import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.models.minimax_m3.kernels import (
    msa_attention,
    msa_attention_lse,
    msa_fp4,
)
from vllm_torchtpu.models.minimax_m3.kernels import page_table as page_table_lib

# Tokens of a page scored together: 16 tokens x 16 query heads fill the
# MXU's 256 rows.
PAIR_BLOCK = 16
# Tokens per grid step: the step's queries (bf16), accumulators (f32) and
# outputs stay in VMEM, ~24 MiB at 16 query heads.
CHUNK_TOKENS = 1024
# Pipeline stages (`_kernel.turn`): the ring of their blocks' scores,
# products and pairs.
_DEPTH = 3
# Pipeline steps per turn. Each block copies its own page; a turn waits for
# its blocks' copies and starts the next turn's ("deep": the turn after
# next's) at its start, so no copy or wait splits its steps (a wait between
# steps serializes them).
_TURN = 12
# Page slots: this turn's, the next turn's and the stage-2 blocks still
# reading theirs; "deep" adds a turn. The kernel reads the turns of copies
# ahead from the ring as ring // _TURN - 2: keep it a multiple of _TURN.
_RING = 3 * _TURN
_BASE_BITS = 15  # a block: page << _BASE_BITS | first pair
# Words per copy of the pair lists into SMEM.
_COPY_WORDS = 1024
_NONE = jnp.iinfo(jnp.int32).max
_LOG2_E = math.log2(math.e)
_VMEM_LIMIT_BYTES = 48 * 1024 * 1024
# A pair's local flag, high enough to sort every page's local pairs after all
# the chunk's other pairs ("lmask" of `levers`).
_LOCAL_BIT = 30
PAIRS_OPT_ENV = "TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_OPT"
_LEVERS = ("lmask", "tsum", "fuse", "lean", "pb32", "deep")
# "pb32": blocks of 32 pairs cost this many 16-pair blocks (kernel bench, one
# TensorCore, 16 heads, 128-token pages: 0.29 vs 0.17 us per block with
# lmask+tsum+fuse+lean; other lever sets or shapes may differ).
_PB32_COST = 1.7
# "tsum": a token's softmax sums sit in one (8, 128) tile of the sum
# accumulator, lane h for head h.
_SUM_ROWS = 8


def levers(spec: str | None = None) -> frozenset:
    """TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_OPT ("+"-joined, read when the calling
    program is traced): "lmask" masks the scores of local pairs only (the
    others see their whole page and padding pairs add into the dummy row), in
    blocks of their own after the other pairs' blocks. Same outputs. "tsum"
    computes each block's softmax sums as one lane row (``1 @ p^T``) instead
    of 128 lanes per row next to ``p @ v`` (half the p @ v product), and adds
    a token's head sums as one vector: the same bf16 p summed in f32, in
    another order. "fuse" adds a block's products into the accumulators in
    the step that computes them (no VMEM round trip of the products; same
    outputs). "pb32" runs a call in blocks of 32 pairs when its pages' pair
    counts make that cheaper by `_PB32_COST` (same outputs). "lean" trims a
    pair's scalar work: a padding pair reads the pair list past its page
    (slack words) and scores a spare query row of the dummy token instead of
    clamping its index and its token apart (same outputs). "deep" starts each
    turn's page copies two turns ahead instead of one (a longer DMA lead for
    the shorter turns; same outputs)."""
    if spec is None:
        from vllm_torchtpu import envs

        spec = envs.TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_OPT
    out = frozenset(filter(None, spec.split("+")))
    if out - set(_LEVERS):
        raise ValueError(f"{PAIRS_OPT_ENV}={spec!r}: levers are {_LEVERS}")
    return out


def threshold() -> float:
    """TPU_MINIMAX_M3_MSA_PREFILL_PAIRS when the page-major kernel can run,
    else 0 (read when the calling program is traced): it needs the max-free
    softmax at bf16 queries, which a model whose score bound is too large
    refuses (`msa_attention_lse.configure_max_free`); the tiles then run, and
    say so."""
    from vllm_torchtpu import envs

    value = envs.TPU_MINIMAX_M3_MSA_PREFILL_PAIRS
    if value and not msa_attention_lse.MAX_FREE_BF16_QUERIES:
        msa_attention_lse._proof(
            "TPU_MINIMAX_M3_MSA_PREFILL_PAIRS",
            "page-major MSA prefill attention off: the max-free softmax is off",
        )
        return 0.0
    return value


def _tok_bits(chunk: int) -> int:
    return max(1, (chunk - 1).bit_length())


def _tsum_fits(num_heads: int, head_dim: int) -> bool:
    return (
        head_dim == 128
        and num_heads >= _SUM_ROWS
        and 128 % num_heads == 0
        and PAIR_BLOCK * num_heads % 128 == 0
    )


def _wide_blocks_pay(starts: jax.Array, meta: jax.Array) -> jax.Array:
    """Whether 32-pair blocks cost less than 16-pair ones over the chunks'
    pages (`_plan`'s ``starts`` / ``meta``), a bool scalar."""
    count = starts[:, 1:] - starts[:, :-1]
    page = jnp.arange(count.shape[1], dtype=jnp.int32)[None]
    count = jnp.where(page < meta[:, 1:2], count, 0)
    narrow = jnp.sum((count + PAIR_BLOCK - 1) // PAIR_BLOCK)
    wide = jnp.sum((count + 2 * PAIR_BLOCK - 1) // (2 * PAIR_BLOCK))
    return _PB32_COST * wide.astype(jnp.float32) < narrow.astype(jnp.float32)


def _local_last_fits(key_bound: int, chunk: int) -> bool:
    """A local-flagged pair of the largest key and token stays below `_NONE`."""
    bits = _tok_bits(chunk)
    return (key_bound - 1) << (bits + 1) | ((1 << (bits + 1)) - 1) < (
        1 << _LOCAL_BIT
    ) - 1


def _plan(
    keys: jax.Array, local_page: jax.Array, key_bound: int, local_last: bool = False
):
    """Each chunk's pairs sorted by page: ``keys [N, C, K]`` (page keys, ``-1``
    none), ``local_page [N, C]`` -> ``pairs [N, C * K]`` (``key << (b + 1) |
    local << b | token``, b = `_tok_bits(C)`, `_NONE` past the chunk's pairs;
    a page's local pairs, the ones some token sees only in part, after its
    others), ``starts [N, C * K + _COPY_WORDS]`` (each page's first pair; the
    chunk's pair count from its page count on) and ``meta [N, 3]`` (pairs,
    pages, pages before the local ones).

    `local_last`: the local pairs (``1 << _LOCAL_BIT`` set) sort after every
    other pair, as pages of their own."""
    n, c, k = keys.shape
    bits = _tok_bits(c)
    if (key_bound - 1) << (bits + 1) | ((1 << (bits + 1)) - 1) >= _NONE:
        raise ValueError(f"{key_bound} page keys x {c} tokens do not fit a 31-bit pair")
    tok = jnp.arange(c, dtype=jnp.int32)[None, :, None]
    local = (keys == local_page[..., None]).astype(jnp.int32)
    packed = (keys << (bits + 1)) | (local << bits) | tok
    if local_last:
        packed |= local << _LOCAL_BIT
    packed = jnp.where(keys >= 0, packed, _NONE)
    pairs = jax.lax.sort(packed.reshape(n, c * k), dimension=1, is_stable=False)
    valid = pairs != _NONE
    key = pairs >> (bits + 1)
    new = valid & jnp.concatenate(
        [jnp.ones((n, 1), bool), key[:, 1:] != key[:, :-1]], axis=1
    )
    index = jnp.arange(c * k, dtype=jnp.int32)[None]
    starts = jax.lax.sort(jnp.where(new, index, _NONE), dimension=1, is_stable=False)
    num_pairs = jnp.sum(valid, axis=1, dtype=jnp.int32)
    num_pages = jnp.sum(new, axis=1, dtype=jnp.int32)
    first_local = num_pages
    if local_last:
        first_local = jnp.sum(
            new & (key < 1 << (_LOCAL_BIT - bits - 1)), axis=1, dtype=jnp.int32
        )
    starts = jnp.where(index < num_pages[:, None], starts, num_pairs[:, None])
    starts = jnp.concatenate(
        [starts, jnp.broadcast_to(num_pairs[:, None], (n, _COPY_WORDS))], axis=1
    )
    return pairs, starts, jnp.stack([num_pairs, num_pages, first_local], axis=1)


def _dot(a, b, b_contract: int, interpret: bool, precision=None):
    """``a [M, K]`` times ``b`` (``[K, N]``, or ``[N, K]`` with `b_contract` 1)
    in f32. The CPU interpreter has no bf16 x bf16 -> f32 dot: it multiplies
    the same values in f32."""
    if interpret:
        a, b = a.astype(jnp.float32), b.astype(jnp.float32)
    return jax.lax.dot_general(
        a,
        b,
        (((1,), (b_contract,)), ((), ())),
        precision=precision,
        preferred_element_type=jnp.float32,
    )


def _kernel(
    # Scalar prefetch
    table_ref,  # page key -> physical page
    meta_ref,  # [N * 3] pairs, pages, non-local pages of each chunk
    limit_ref,  # [N * C] visible slots of each token's local page
    # In (HBM)
    q_hbm,  # [H, N * C, D] head-major queries ([N * C, H, D] token-major)
    pairs_hbm,  # [N, C * K]
    starts_hbm,  # [N, C * K + _COPY_WORDS]
    kv_hbm,  # [pages, S / 8, 4, G * 2D] 4-bit cache
    scale_hbm,  # [pages, R, S] scales
    # Out
    out_hbm,  # [H, N * C, D] (HBM)
    lse_ref,  # [H, C] block
    # Scratch
    q_vmem,  # [C, H, D] the chunk's queries, token-major
    q_heads,  # [H, C, D] the chunk's queries, head-major (with `q_head_major`)
    acc_ref,  # [(C + 1) * H, D]: row t * H + h: p @ v of token t, head h
    sum_ref,  # [(C + 1) * H, D]: its softmax sum, in every lane (tsum: rows
    # t * 8 .. t * 8 + 7, lane h: token t's sums)
    out_vmem,  # [H, C, D]
    kv_ring,
    scale_ring,
    s_ring,  # [_DEPTH, PAIR_BLOCK * H, S] raw scores
    o_ring,  # [_DEPTH, PAIR_BLOCK * H, 2D] p @ [v | 1] (tsum: p @ v, and the
    # sums' lane rows in 8-row tiles of the lanes past D)
    pairs_smem,
    starts_smem,
    blocks_smem,
    tok_smem,  # [_DEPTH * PAIR_BLOCK] the blocks' tokens (dummy: padding)
    lim_smem,  # [_DEPTH * PAIR_BLOCK] their visible slots of the page
    ring_sems,
    copy_sems,
    *,
    sm_scale: float,
    head: int,
    k_row: int,
    v_row: int,
    q_head_major: bool,
    interpret: bool,
    local_last: bool,
    tsum: bool,
    fuse: bool,
    lean: bool,
):
    chunk_id = pl.program_id(0)
    num_heads, chunk, head_dim = out_vmem.shape
    pair_block = tok_smem.shape[0] // _DEPTH  # PAIR_BLOCK, or "pb32"'s 32
    ring = kv_ring.shape[0]  # page slots: (turns of copies ahead + 2) x _TURN
    ahead = ring // _TURN - 2
    page_size = msa_fp4.data_rows(kv_ring.shape[2]) * msa_fp4.TOKENS_PER_WORD
    bits = _tok_bits(chunk)
    tok_mask = (1 << bits) - 1
    num_pairs = meta_ref[3 * chunk_id]
    num_pages = meta_ref[3 * chunk_id + 1]
    first_local = meta_ref[3 * chunk_id + 2]

    tokens_at = pl.ds(chunk_id * chunk, chunk)
    if q_head_major:  # head by head; `transpose_queries` makes them token-major
        q_copies = [
            pltpu.make_async_copy(q_hbm.at[:, tokens_at], q_heads, copy_sems.at[0])
        ]
    else:
        q_copies = [
            pltpu.make_async_copy(
                q_hbm.at[tokens_at], q_vmem.at[pl.ds(0, chunk)], copy_sems.at[0]
            )
        ]
    for copy in q_copies:
        copy.start()

    def list_copy(src, dst, i):
        return pltpu.make_async_copy(
            src.at[chunk_id, pl.ds(i * _COPY_WORDS, _COPY_WORDS)],
            dst.at[pl.ds(i * _COPY_WORDS, _COPY_WORDS)],
            copy_sems.at[1],
        )

    copies = []
    for src, dst, words in (
        (pairs_hbm, pairs_smem, num_pairs),
        (starts_hbm, starts_smem, num_pages + 1),
    ):
        count = (words + _COPY_WORDS - 1) // _COPY_WORDS

        def start(i, carry, src=src, dst=dst):
            list_copy(src, dst, i).start()
            return carry

        jax.lax.fori_loop(0, count, start, 0)
        copies.append(count)

    acc_ref[...] = jnp.zeros_like(acc_ref)
    if lean:  # the dummy token's query row: finite scores
        q_vmem[chunk] = jnp.zeros(q_vmem.shape[1:], q_vmem.dtype)
    sum_ref[...] = jnp.zeros_like(sum_ref)

    def wait_list(i, carry):
        list_copy(pairs_hbm, pairs_smem, 0).wait()  # the source only sizes it
        return carry

    jax.lax.fori_loop(0, copies[0] + copies[1], wait_list, 0)

    row_width = kv_ring.shape[-1]

    def page_copies(slot, phys):
        return (
            pltpu.make_async_copy(
                kv_hbm.at[pl.ds(phys, 1), :, :, pl.ds(head * row_width, row_width)],
                kv_ring.at[slot],
                ring_sems.at[0, slot],
            ),
            pltpu.make_async_copy(
                scale_hbm.at[pl.ds(phys, 1)], scale_ring.at[slot], ring_sems.at[1, slot]
            ),
        )

    # The blocks: up to pair_block pairs of one page each.
    def list_page(page, count):
        first, end = starts_smem[page], starts_smem[page + 1]

        def one(j, count):
            blocks_smem[count] = page << _BASE_BITS | (first + j * pair_block)
            return count + 1

        return jax.lax.fori_loop(
            0, (end - first + pair_block - 1) // pair_block, one, count
        )

    last = jnp.maximum(num_pages - 1, 0)

    def pad(j, carry):
        blocks_smem[j] = last << _BASE_BITS | num_pairs
        return carry

    num_blocks = jax.lax.fori_loop(0, first_local, list_page, 0)
    # Turns before `masked_from` exponentiate unmasked: they stage blocks 1 ..
    # masked_from * _TURN, the other pages' blocks (padded up to there).
    masked_from = (jnp.maximum(num_blocks, 1) - 1 + _TURN - 1) // _TURN
    if local_last:
        local_at = masked_from * _TURN + 1
        jax.lax.fori_loop(num_blocks, local_at, pad, 0)
        num_blocks = jax.lax.fori_loop(first_local, num_pages, list_page, local_at)
    else:
        masked_from = 0
    # Padding blocks (no pairs) to a whole number of turns, the two that
    # drain the pipeline and those whose pages the last turn copies.
    turns = (num_blocks + _TURN - 1) // _TURN

    jax.lax.fori_loop(num_blocks, turns * _TURN + (ahead + 1) * _TURN + 2, pad, 0)

    def start_copy(j, slot):
        """Block j's page into ring slot `slot` (padding blocks: page 0)."""
        base = blocks_smem[j] & ((1 << _BASE_BITS) - 1)
        key = pairs_smem[jnp.minimum(base, jnp.maximum(num_pairs - 1, 0))]
        if local_last:
            key &= (1 << _LOCAL_BIT) - 1
        key >>= bits + 1
        key = jnp.where(base < num_pairs, key, 0)
        for copy in page_copies(slot, page_table_lib.load(table_ref, key)):
            copy.start()

    for j in range(ahead * _TURN + 2):
        start_copy(j, j)

    for copy in q_copies:
        copy.wait()
    if q_head_major:

        def transpose_queries(i, carry):
            tile = pl.ds(pl.multiple_of(i * 16, 16), 16)
            q_vmem[tile] = pltpu.einshape("htd->thd", q_heads[:, tile])
            return carry

        jax.lax.fori_loop(0, chunk // 16, transpose_queries, 0)
    slot_lane = jax.lax.broadcasted_iota(jnp.int32, (num_heads, page_size), 1)
    zeros = jnp.zeros((page_size, head_dim), jnp.bfloat16)
    ones_block = jnp.concatenate(
        [zeros, jnp.ones((page_size, head_dim), jnp.bfloat16)], axis=1
    )
    scale = sm_scale * _LOG2_E
    ones_rows = jnp.ones((_SUM_ROWS, page_size), jnp.bfloat16)
    dummy = chunk  # the accumulator rows that absorb padding pairs

    def block(j):
        entry = blocks_smem[j]
        return entry >> _BASE_BITS, entry & ((1 << _BASE_BITS) - 1)

    def half(slot, lanes):
        """K (lanes 0) or V (lanes 1) of the page in ring slot `slot`, bf16."""
        words = kv_ring.at[slot].bitcast(jnp.uint32)[0, :, 0, :]
        return pltpu.bitcast(
            words[:, lanes * head_dim : (lanes + 1) * head_dim], jnp.int4
        ).astype(jnp.bfloat16)

    def scales(slot):
        sk = scale_ring[slot, 0, k_row : k_row + 1, :]
        sv = scale_ring[slot, 0, v_row : v_row + 1, :]
        return jnp.where(jnp.isfinite(sk), sk, 0.0), jnp.where(
            jnp.isfinite(sv), sv, 0.0
        )

    def wait_copy(slot):
        for copy in page_copies(slot, 0):  # the source only sizes the wait
            copy.wait()

    def scores(j, ring, slot, limits=True):
        """Stage 1 of block j: its pairs, query rows and raw scores (and the
        pairs' visible slots, which only a masked block reads)."""
        page, base = block(j)
        end = starts_smem[page + 1]
        tokens = []
        for b in range(pair_block):
            index = base + b
            live = index < end
            entry = pairs_smem[index if lean else jnp.minimum(index, end - 1)]
            token = entry & tok_mask
            if lean:  # the dummy token's spare query row
                token = jnp.where(live, token, dummy)
                tokens.append(token)
                tok_smem[ring * pair_block + b] = token
            else:
                tokens.append(jnp.where(live, token, 0))
                tok_smem[ring * pair_block + b] = jnp.where(live, token, dummy)
            if limits:
                local = ((entry >> bits) & 1) == 1
                visible = limit_ref[chunk_id * chunk + jnp.minimum(token, chunk - 1)]
                # Past the page's pairs: no slot (p = 0).
                lim_smem[ring * pair_block + b] = jnp.where(
                    live, jnp.where(local, visible, page_size), 0
                )
        q = jnp.concatenate([q_vmem[t] for t in tokens], axis=0)
        s_ring[ring] = _dot(
            q, half(slot, 0), 1, interpret
        )  # row b * H + h: token b, head h

    def values(ring, slot, masked=True):
        """Stage 2 of the block in `ring`: softmax numerators and p @ [v | 1].
        Unmasked: a block of pairs that see their whole page (or padding)."""
        sk, sv = scales(slot)
        s = s_ring[ring] * (sk * scale)  # K scales per slot: a lane
        if masked:
            s = jnp.concatenate(
                [
                    jnp.where(
                        slot_lane < lim_smem[ring * pair_block + b],
                        s[b * num_heads : (b + 1) * num_heads],
                        -jnp.inf,
                    )
                    for b in range(pair_block)
                ],
                axis=0,
            )
        p = jnp.exp2(s)
        if tsum:
            pv = _dot((p * sv).astype(jnp.bfloat16), half(slot, 1), 0, interpret)
            # Row i of 1 @ p^T, lane l: the sum of block row l (token l // H,
            # head l % H), in every one of the tile's 8 rows.
            sums = _dot(ones_rows, p.astype(jnp.bfloat16), 1, interpret)
            if fuse:
                add(ring, pv, sums)
                return
            o_ring[ring, :, :head_dim] = pv
            for i in range(sums.shape[1] // 128):
                o_ring[ring, pl.ds(i * _SUM_ROWS, _SUM_ROWS), head_dim:] = sums[
                    :, i * 128 : (i + 1) * 128
                ]
            return
        # [p * sv | p] @ [[v, 0], [0, 1]]: lanes 0 .. D - 1 the V-scaled p @ v,
        # the rest the softmax sum, in one full-depth matmul.
        lhs = jnp.concatenate([p * sv, p], axis=1).astype(jnp.bfloat16)
        rhs = jnp.concatenate(
            [jnp.concatenate([half(slot, 1), zeros], axis=1), ones_block], axis=0
        )
        out = _dot(lhs, rhs, 0, interpret)
        if fuse:
            add(ring, out)
            return
        o_ring[ring] = out

    def add(ring, out=None, sums=None):
        """Stage 3 of the block in `ring`: its rows into the token accumulators
        (`out` / `sums`: the products, else from `o_ring`)."""
        toks = [tok_smem[ring * pair_block + b] for b in range(pair_block)]
        rows_at = [
            pl.ds(pl.multiple_of(t * num_heads, num_heads), num_heads) for t in toks
        ]
        # Every load before any store: a page's tokens are distinct; padding
        # pairs only write the dummy token's rows, which nothing reads.
        if out is None:
            out = o_ring[ring]
        if tsum:
            sum_at = [
                pl.ds(pl.multiple_of(t * _SUM_ROWS, _SUM_ROWS), _SUM_ROWS) for t in toks
            ]
            old = [(acc_ref[r, :], sum_ref[t, :]) for r, t in zip(rows_at, sum_at)]
            for b, (r, t, (o_acc, o_sum)) in enumerate(zip(rows_at, sum_at, old)):
                acc_ref[r, :] = (
                    o_acc + out[b * num_heads : (b + 1) * num_heads, :head_dim]
                )
                lane = b * num_heads
                if sums is None:
                    tile = out[
                        lane // 128 * _SUM_ROWS : (lane // 128 + 1) * _SUM_ROWS,
                        head_dim:,
                    ]
                else:
                    tile = sums[:, lane // 128 * 128 : (lane // 128 + 1) * 128]
                if lane % 128:  # the token's heads to lanes 0 .. H - 1
                    tile = pltpu.roll(tile, 128 - lane % 128, 1)
                sum_ref[t, :] = o_sum + tile
            return
        old = [(acc_ref[r, :], sum_ref[r, :]) for r in rows_at]
        for b, (r, (o_acc, o_sum)) in enumerate(zip(rows_at, old)):
            rows_b = out[b * num_heads : (b + 1) * num_heads]
            acc_ref[r, :] = o_acc + rows_b[:, :head_dim]
            sum_ref[r, :] = o_sum + rows_b[:, head_dim:]

    # Software pipeline: step j scores block j + 2, exponentiates and
    # multiplies block j + 1 and adds block j, so one block's matmuls overlap
    # another's vector work. A turn is _TURN steps, a multiple of _DEPTH, so
    # the stages' ring index is static (a dynamic one would order each stage
    # after the last); only page slots, which no step writes, are dynamic.
    # No step branches or waits.
    wait_copy(0)
    wait_copy(1)
    scores(0, 0, 0)
    scores(1, 1, 1)
    values(0, 0)

    def turn(k, carry, masked=True):
        # The pages of the blocks this turn scores, and the next turn's copies:
        # no copy or wait between the steps, so they schedule as one region.
        first = k * _TURN + 2
        for r in range(_TURN):
            wait_copy((first + r) % ring)
        for r in range(_TURN):
            j = first + ahead * _TURN + r
            start_copy(j, j % ring)
        for r in range(_TURN):
            j = k * _TURN + r
            # Block j + 2 is staged at step r + 1: past the turn, maybe masked.
            limits = masked or r == _TURN - 1
            scores(j + 2, (r + 2) % _DEPTH, (j + 2) % ring, limits)
            values((r + 1) % _DEPTH, (j + 1) % ring, masked)
            if not fuse:
                add(r % _DEPTH)
        return carry

    masked_from = jnp.minimum(masked_from, turns)
    jax.lax.fori_loop(0, masked_from, functools.partial(turn, masked=False), 0)
    jax.lax.fori_loop(masked_from, turns, turn, 0)
    for r in range(ahead * _TURN):  # the copies started for turns after the last
        wait_copy((turns * _TURN + 2 + r) % ring)

    tiny = float(jnp.finfo(jnp.float32).tiny)
    eye = jax.lax.broadcasted_iota(
        jnp.int32, (128, head_dim), 0
    ) == jax.lax.broadcasted_iota(jnp.int32, (128, head_dim), 1)

    def finish(tile, carry):
        tokens = pl.ds(pl.multiple_of(tile * 128, 128), 128)
        if tsum:
            # Row i: token tile * 128 + i, lane h its head h sum.
            sums = sum_ref[
                pl.ds(
                    pl.multiple_of(tile * 128 * _SUM_ROWS, 128 * _SUM_ROWS),
                    128,
                    stride=_SUM_ROWS,
                ),
                :,
            ]
            for h in range(num_heads):
                rows = pl.ds(
                    pl.multiple_of(tile * 128 * num_heads, 128 * num_heads) + h,
                    128,
                    stride=num_heads,
                )
                total = jnp.broadcast_to(sums[:, h : h + 1], (128, head_dim))
                out_vmem[h, tokens, :] = (
                    acc_ref[rows, :] * (1.0 / jnp.maximum(total, tiny))
                ).astype(out_vmem.dtype)
            lse_ref[:, tokens] = jnp.log(sums.T[:num_heads])
            return carry
        for h in range(num_heads):
            first = pl.multiple_of(tile * 128 * num_heads, 128 * num_heads) + h
            rows = pl.ds(first, 128, stride=num_heads)  # head h, 128 tokens
            total = sum_ref[rows, :]  # every lane: the token's softmax sum
            out_vmem[h, tokens, :] = (
                acc_ref[rows, :] * (1.0 / jnp.maximum(total, tiny))
            ).astype(out_vmem.dtype)
            # Token i's sum is lane i of row i: the diagonal, as a lane row.
            lse_ref[h : h + 1, tokens] = jnp.log(
                jnp.sum(jnp.where(eye, total, 0.0), axis=0, keepdims=True)
            )
        return carry

    out_copy = pltpu.make_async_copy(
        out_vmem, out_hbm.at[:, pl.ds(chunk_id * chunk, chunk), :], copy_sems.at[2]
    )
    # The previous chunk's output copy ran under this chunk's blocks.
    pl.when(chunk_id > 0)(out_copy.wait)
    jax.lax.fori_loop(0, chunk // 128, finish, 0)
    out_copy.start()
    pl.when(chunk_id == pl.num_programs(0) - 1)(out_copy.wait)


@functools.partial(
    jax.jit,
    static_argnames=(
        "sm_scale",
        "head",
        "k_scale_row",
        "v_scale_row",
        "q_head_major",
        "interpret",
        "opt",
    ),
)
def msa_sparse_attention_lse_pairs(
    q: jax.Array,
    kv_cache: jax.Array,
    selected: jax.Array,
    local_page: jax.Array,
    local_limit: jax.Array,
    page_table: jax.Array,
    *,
    sm_scale: float,
    scale_cache: jax.Array,
    head: int = 0,
    k_scale_row: int = 0,
    v_scale_row: int = 1,
    q_head_major: bool = False,
    interpret: bool = False,
    opt: str | None = None,
) -> tuple[jax.Array, jax.Array]:
    """`msa_attention_lse.msa_sparse_attention_lse` of a 4-bit cache with
    head-major results, page-major: ``q [T, H, D]`` (``[H, T, D]`` with
    `q_head_major`) attending cache-row KV head `head`, ``selected [T, K]``
    page keys (``-1`` padded), ``local_page`` / ``local_limit [T]`` ->
    ``(out [H, T, D], lse [H, T] f32)``. Needs the max-free softmax
    (`msa_attention_lse.MAX_FREE_BF16_QUERIES`). `opt`: `levers` spec
    (None: TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_OPT)."""
    if not msa_attention_lse.MAX_FREE_BF16_QUERIES:
        raise ValueError(
            "page-major MSA prefill attention needs the max-free softmax "
            f"({msa_attention_lse.MAX_FREE_ENV}=1 and a score bound it accepts)"
        )
    scale_cache, row0 = msa_fp4.split_scales(scale_cache)
    msa_attention.check_cache(kv_cache, scale_cache)
    num_heads, num_tokens, head_dim = (
        q.shape if q_head_major else q.shape[1::-1] + q.shape[2:]
    )
    topk = selected.shape[1]
    # CHUNK_TOKENS at 16 query heads; fewer tokens per step with more heads.
    chunk = max(128, CHUNK_TOKENS * 16 // num_heads // 128 * 128)
    chunk = min(chunk, pl.cdiv(num_tokens, 128) * 128)
    num_chunks = pl.cdiv(num_tokens, chunk)
    pad = num_chunks * chunk - num_tokens
    q = jnp.pad(
        q, ((0, 0), (0, pad), (0, 0)) if q_head_major else ((0, pad), (0, 0), (0, 0))
    )
    selected = jnp.pad(selected, ((0, pad), (0, 0)), constant_values=-1)
    local_page = jnp.pad(local_page, (0, pad), constant_values=-1)
    local_limit = jnp.pad(local_limit, (0, pad))
    key_bound = page_table_lib.num_keys(page_table)
    lever_set = levers(opt)
    local_last = "lmask" in lever_set and _local_last_fits(key_bound, chunk)
    tsum = "tsum" in lever_set and _tsum_fits(num_heads, head_dim)
    fuse = "fuse" in lever_set
    lean = "lean" in lever_set
    ring = _RING + (_TURN if "deep" in lever_set else 0)
    if lever_set:
        msa_attention_lse._proof(
            PAIRS_OPT_ENV,
            f"page-major MSA prefill kernel levers {sorted(lever_set)} (lmask "
            f"{local_last}, tsum {tsum}, fuse {fuse}, lean {lean})",
        )
    pairs, starts, meta = _plan(
        selected.reshape(num_chunks, chunk, topk),
        local_page.reshape(num_chunks, chunk),
        key_bound,
        local_last,
    )
    _, rows_per_page, packing, _ = kv_cache.shape
    row_width = 2 * head_dim
    page_size = msa_fp4.page_tokens(kv_cache)
    if chunk * topk >= 1 << _BASE_BITS or chunk * topk % _COPY_WORDS:
        raise ValueError(
            f"{chunk} tokens x top-{topk} pairs: want fewer than 2^{_BASE_BITS}, "
            f"in whole {_COPY_WORDS}-word copies"
        )
    any_spec = pl.BlockSpec(memory_space=pl.ANY)

    def call(pair_block):
        grid_spec = pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            grid=(num_chunks,),
            in_specs=[any_spec] * 5,
            out_specs=[
                any_spec,
                pl.BlockSpec((num_heads, chunk), lambda c, *_: (0, c)),
            ],
            scratch_shapes=[
                pltpu.VMEM((chunk + 1, num_heads, head_dim), q.dtype),
                pltpu.VMEM(
                    (num_heads if q_head_major else 1, chunk, head_dim), q.dtype
                ),
                pltpu.VMEM(((chunk + 1) * num_heads, head_dim), jnp.float32),
                pltpu.VMEM(((chunk + 1) * num_heads, head_dim), jnp.float32),
                pltpu.VMEM((num_heads, chunk, head_dim), q.dtype),
                pltpu.VMEM(
                    (ring, 1, rows_per_page, packing, row_width), kv_cache.dtype
                ),
                pltpu.VMEM((ring, 1) + scale_cache.shape[1:], jnp.float32),
                pltpu.VMEM((_DEPTH, pair_block * num_heads, page_size), jnp.float32),
                pltpu.VMEM((_DEPTH, pair_block * num_heads, 2 * head_dim), jnp.float32),
                pltpu.SMEM((chunk * topk + pair_block,), jnp.int32),
                pltpu.SMEM((chunk * topk + _COPY_WORDS,), jnp.int32),
                # Blocks: at most one per pair_block pairs plus one per page.
                pltpu.SMEM(
                    (chunk * topk + chunk * topk // pair_block + ring + 2 * _TURN,),
                    jnp.int32,
                ),
                pltpu.SMEM((_DEPTH * pair_block,), jnp.int32),
                pltpu.SMEM((_DEPTH * pair_block,), jnp.int32),
                pltpu.SemaphoreType.DMA((2, ring)),
                pltpu.SemaphoreType.DMA((3,)),
            ],
        )
        return pl.pallas_call(
            functools.partial(
                _kernel,
                sm_scale=sm_scale,
                head=head,
                k_row=k_scale_row + row0,
                v_row=v_scale_row + row0,
                q_head_major=q_head_major,
                interpret=interpret,
                local_last=local_last,
                tsum=tsum,
                fuse=fuse,
                lean=lean,
            ),
            grid_spec=grid_spec,
            out_shape=[
                jax.ShapeDtypeStruct(
                    (num_heads, num_chunks * chunk, head_dim), q.dtype
                ),
                jax.ShapeDtypeStruct((num_heads, num_chunks * chunk), jnp.float32),
            ],
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("arbitrary",),
                vmem_limit_bytes=_VMEM_LIMIT_BYTES,
                disable_bounds_checks=True,
            ),
            interpret=interpret,
            name="minimax_m3_msa_prefill_pairs",
        )(
            page_table,
            meta.reshape(-1),
            local_limit.astype(jnp.int32),
            q,
            pairs,
            starts,
            kv_cache,
            scale_cache,
        )

    if "pb32" in lever_set:
        out, lse = jax.lax.cond(
            _wide_blocks_pay(starts, meta),
            lambda: call(2 * PAIR_BLOCK),
            lambda: call(PAIR_BLOCK),
        )
    else:
        out, lse = call(PAIR_BLOCK)
    return out[:, :num_tokens], lse[:, :num_tokens]
