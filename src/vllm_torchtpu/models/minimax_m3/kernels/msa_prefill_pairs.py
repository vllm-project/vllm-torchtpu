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
matmuls overlap another's vector work. The pipeline is bound by scalar issue,
so the plan (XLA) decodes each pair into its token's row and visible slots
and the kernel loads one word per pair.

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
# its blocks' copies and starts the next turn's at its start, so no copy or
# wait splits its steps (a wait between steps serializes them).
_TURN = 12
# Page slots: this turn's, the next turn's and the stage-2 blocks still
# reading theirs. Block j takes slot (j - 2) % _RING, so a turn's slots are
# its base slot plus static offsets.
_TURNS = 3
_RING = _TURNS * _TURN
# Words per copy of the pair lists into SMEM.
_COPY_WORDS = 1024
# A pair's index in its chunk's list (a block word: first pair | page << it).
_PAIR_BITS = 15
# A pair's info word: its token's row | visible slots << _ROW_BITS.
_ROW_BITS = 16
# Query heads per kernel call are padded to a multiple of this: a token's
# rows (t * H + h) must start on an f32 sublane tile.
_HEAD_ALIGN = 8
_NONE = jnp.iinfo(jnp.int32).max
_LOG2_E = math.log2(math.e)
_VMEM_LIMIT_BYTES = 48 * 1024 * 1024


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


def _plan(
    keys: jax.Array,
    local_page: jax.Array,
    local_limit: jax.Array,
    key_bound: int,
    page_size: int,
    heads: int,
):
    """Each chunk's (page, token) pairs sorted by page: ``keys [N, C, K]`` (page
    keys, ``-1`` none), ``local_page`` / ``local_limit [N, C]`` -> ``info [N,
    C * K + _COPY_WORDS]`` (each sorted pair's ``token * heads | visible slots
    << _ROW_BITS``; a page's local pairs, the ones some token sees only in part,
    after its others; past the pairs, the dummy token ``C`` with no visible
    slot), ``starts [N, C * K + _COPY_WORDS]`` (each page's first pair; the
    chunk's pair count from its page count on), ``page_keys`` (each page's key)
    and ``meta [N, 2]`` (pairs, pages). Sort payloads carry the visible slots
    and the keys: nothing is gathered (an XLA gather of the limits by token
    cost ~0.8 ms a call)."""
    n, c, k = keys.shape
    bits = _tok_bits(c)
    if (key_bound - 1) << (bits + 1) | ((1 << (bits + 1)) - 1) >= _NONE:
        raise ValueError(f"{key_bound} page keys x {c} tokens do not fit a 31-bit pair")
    width = c * k
    tok = jnp.arange(c, dtype=jnp.int32)[None, :, None]
    local = keys == local_page[..., None]
    packed = jnp.where(
        keys >= 0, (keys << (bits + 1)) | (local.astype(jnp.int32) << bits) | tok, _NONE
    )
    visible = jnp.where(local, local_limit[..., None], page_size)
    pairs, visible = jax.lax.sort(
        (packed.reshape(n, width), visible.reshape(n, width)),
        dimension=1,
        is_stable=False,
        num_keys=1,
    )
    valid = pairs != _NONE
    key = pairs >> (bits + 1)
    if (c + 1) * heads > 1 << _ROW_BITS or page_size >= 1 << (31 - _ROW_BITS):
        raise ValueError(f"{c} tokens x {heads} heads, {page_size} slots: no info word")
    info = jnp.where(valid, (pairs & ((1 << bits) - 1)) * heads, c * heads)
    info = info | jnp.where(valid, visible, 0) << _ROW_BITS
    new = valid & jnp.concatenate(
        [jnp.ones((n, 1), bool), key[:, 1:] != key[:, :-1]], axis=1
    )
    index = jnp.arange(width, dtype=jnp.int32)[None]
    starts, page_keys = _page_starts(new, index, key, key_bound)
    num_pairs = jnp.sum(valid, axis=1, dtype=jnp.int32)
    num_pages = jnp.sum(new, axis=1, dtype=jnp.int32)
    starts = jnp.where(index < num_pages[:, None], starts, num_pairs[:, None])
    tail = ((0, 0), (0, _COPY_WORDS))
    return (
        jnp.pad(info, tail, constant_values=c * heads),
        jnp.concatenate(
            [starts, jnp.broadcast_to(num_pairs[:, None], (n, _COPY_WORDS))], axis=1
        ),
        jnp.pad(page_keys, tail),
        jnp.stack([num_pairs, num_pages], axis=1),
    )


def _page_starts(new, index, key, key_bound: int):
    """Each page's first pair (``index`` where ``new``) and its key, in pair
    order at the front of the row (past the pages: unspecified). A one-operand
    sort takes about half the time of a two-operand one, so when both fit 31
    bits they sort as one unsigned word ``index << key bits | key`` (never the
    all-ones word that marks no page)."""
    from vllm_torchtpu import envs

    key_bits = max(1, (key_bound - 1).bit_length())
    if (
        _tok_bits(index.shape[-1]) + key_bits > 31
        # The c4 point's two-operand sort (same starts and keys).
        or envs.TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_LEGACY == "sort2"
    ):
        return jax.lax.sort(
            (jnp.where(new, index, _NONE), key),
            dimension=1,
            is_stable=False,
            num_keys=1,
        )
    none = jnp.uint32(jnp.iinfo(jnp.uint32).max)
    word = (index.astype(jnp.uint32) << key_bits) | key.astype(jnp.uint32)
    word = jax.lax.sort(jnp.where(new, word, none), dimension=1, is_stable=False)
    page_keys = word & ((1 << key_bits) - 1)
    return (word >> key_bits).astype(jnp.int32), page_keys.astype(jnp.int32)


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
    meta_ref,  # [N * 2] pairs, pages of each chunk
    # In (HBM)
    q_hbm,  # [H, N * C, D] head-major queries ([N * C, H, D] token-major)
    info_hbm,  # [N, C * K + _COPY_WORDS] (`_plan`)
    starts_hbm,  # [N, C * K + _COPY_WORDS]
    page_keys_hbm,  # [N, C * K + _COPY_WORDS]
    kv_hbm,  # [pages, S / 8, 4, G * 2D] 4-bit cache
    scale_hbm,  # [pages, R, S] scales
    # Out
    out_hbm,  # [H, N * C, D] (HBM)
    lse_ref,  # [H, C] block
    # Scratch
    q_vmem,  # [(C + 1) * H, D] the chunk's queries, row t * H + h (token C: zeros)
    q_heads,  # [H, C, D] the chunk's queries as copied ([C, H, D] token-major)
    acc_ref,  # [2, (C + 1) * H, D]: row t * H + h: p @ v of token t, head h,
    # and its softmax sum in every lane (one address for both)
    out_vmem,  # [H, C, D]
    kv_ring,
    scale_ring,
    s_ring,  # [_DEPTH, PAIR_BLOCK * H, S] raw scores
    o_ring,  # [_DEPTH, PAIR_BLOCK * H, 2D] p @ [v | 1]
    info_smem,
    starts_smem,
    page_keys_smem,
    blocks_smem,  # a block's first pair | its physical page << _PAIR_BITS
    slot_smem,  # [_DEPTH * PAIR_BLOCK] the blocks' info words (padding: dummy)
    ring_sems,
    copy_sems,
    *,
    sm_scale: float,
    head: int,
    k_row: int,
    v_row: int,
    q_head_major: bool,
    interpret: bool,
):
    chunk_id = pl.program_id(0)
    num_heads, chunk, head_dim = out_vmem.shape
    page_size = msa_fp4.data_rows(kv_ring.shape[2]) * msa_fp4.TOKENS_PER_WORD
    num_pairs = meta_ref[2 * chunk_id]
    num_pages = meta_ref[2 * chunk_id + 1]

    tokens_at = pl.ds(chunk_id * chunk, chunk)
    if q_head_major:  # head by head; `transpose_queries` makes them token-major
        q_copies = [
            pltpu.make_async_copy(q_hbm.at[:, tokens_at], q_heads, copy_sems.at[0])
        ]
    else:
        q_copies = [
            pltpu.make_async_copy(q_hbm.at[tokens_at], q_heads, copy_sems.at[0])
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
        (info_hbm, info_smem, num_pairs + PAIR_BLOCK),  # a block reads 16 words
        (starts_hbm, starts_smem, num_pages + 1),
        (page_keys_hbm, page_keys_smem, num_pages),
    ):
        count = (words + _COPY_WORDS - 1) // _COPY_WORDS

        def start(i, carry, src=src, dst=dst):
            list_copy(src, dst, i).start()
            return carry

        jax.lax.fori_loop(0, count, start, 0)
        copies.append(count)

    acc_ref[...] = jnp.zeros_like(acc_ref)

    def wait_list(i, carry):
        list_copy(info_hbm, info_smem, 0).wait()  # the source only sizes it
        return carry

    jax.lax.fori_loop(0, sum(copies), wait_list, 0)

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

    # The blocks: up to PAIR_BLOCK pairs of one page each.
    def list_page(page, count):
        first, end = starts_smem[page], starts_smem[page + 1]
        phys = page_table_lib.load(table_ref, page_keys_smem[page])

        def one(j, count):
            blocks_smem[count] = (first + j * PAIR_BLOCK) | phys << _PAIR_BITS
            return count + 1

        return jax.lax.fori_loop(
            0, (end - first + PAIR_BLOCK - 1) // PAIR_BLOCK, one, count
        )

    num_blocks = jax.lax.fori_loop(0, num_pages, list_page, 0)
    # Padding blocks (no pairs: the page past the last, page key 0) to a whole
    # number of turns, the two that drain the pipeline and those whose pages the
    # last turn copies.
    turns = (num_blocks + _TURN - 1) // _TURN

    pad_phys = page_table_lib.load(table_ref, 0)

    def pad(j, carry):
        blocks_smem[j] = num_pairs | pad_phys << _PAIR_BITS
        return carry

    jax.lax.fori_loop(num_blocks, turns * _TURN + 2 * _TURN + 2, pad, 0)

    def start_copy(j, slot):
        """Block j's page into ring slot `slot` (padding blocks: page 0)."""
        for copy in page_copies(slot, blocks_smem[j] >> _PAIR_BITS):
            copy.start()

    for j in range(_TURN + 2):
        start_copy(j, (j - 2) % _RING)

    for copy in q_copies:
        copy.wait()

    def transpose_queries(i, carry):
        tile = pl.ds(pl.multiple_of(i * 16, 16), 16)
        rows = pl.ds(pl.multiple_of(i * 16 * num_heads, 16 * num_heads), 16 * num_heads)
        if q_head_major:
            q = pltpu.einshape("htd->thd", q_heads[:, tile])
        else:
            q = q_heads[tile]
        q_vmem[rows] = q.reshape(16 * num_heads, head_dim)
        return carry

    jax.lax.fori_loop(0, chunk // 16, transpose_queries, 0)
    dummy_rows = pl.ds(chunk * num_heads, num_heads)
    q_vmem[dummy_rows] = jnp.zeros((num_heads, head_dim), q_vmem.dtype)
    slot_lane = jax.lax.broadcasted_iota(jnp.int32, (num_heads, page_size), 1)
    zeros = jnp.zeros((page_size, head_dim), jnp.bfloat16)
    ones_block = jnp.concatenate(
        [zeros, jnp.ones((page_size, head_dim), jnp.bfloat16)], axis=1
    )
    scale = sm_scale * _LOG2_E

    def block(j):
        """Block j's first pair and pair count: blocks cut the pairs in order."""
        mask = (1 << _PAIR_BITS) - 1
        base = blocks_smem[j] & mask
        return base, (blocks_smem[j + 1] & mask) - base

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

    def scores(j, ring, slot):
        """Stage 1 of block j: its pairs, query rows and raw scores."""
        base, size = block(j)
        tokens = []
        for b in range(PAIR_BLOCK):
            # Past the block's pairs: the dummy token, no slot (p = 0).
            entry = jnp.where(b < size, info_smem[base + b], chunk * num_heads)
            slot_smem[ring * PAIR_BLOCK + b] = entry
            tokens.append(pl.multiple_of(entry & ((1 << _ROW_BITS) - 1), num_heads))
        q = jnp.concatenate(
            [q_vmem[pl.ds(t, num_heads)] for t in tokens],
            axis=0,
        )
        s_ring[ring] = _dot(
            q, half(slot, 0), 1, interpret
        )  # row b * H + h: token b, head h

    def values(ring, slot):
        """Stage 2 of the block in `ring`: softmax numerators and p @ [v | 1]."""
        sk, sv = scales(slot)
        s = s_ring[ring] * (sk * scale)  # K scales per slot: a lane
        p = jnp.exp2(
            jnp.concatenate(
                [
                    jnp.where(
                        slot_lane < (slot_smem[ring * PAIR_BLOCK + b] >> _ROW_BITS),
                        s[b * num_heads : (b + 1) * num_heads],
                        -jnp.inf,
                    )
                    for b in range(PAIR_BLOCK)
                ],
                axis=0,
            )
        )
        # [p * sv | p] @ [[v, 0], [0, 1]]: lanes 0 .. D - 1 the V-scaled p @ v,
        # the rest the softmax sum, in one full-depth matmul.
        lhs = jnp.concatenate([p * sv, p], axis=1).astype(jnp.bfloat16)
        rhs = jnp.concatenate(
            [jnp.concatenate([half(slot, 1), zeros], axis=1), ones_block], axis=0
        )
        o_ring[ring] = _dot(lhs, rhs, 0, interpret)

    def add(ring):
        """Stage 3 of the block in `ring`: its rows into the token accumulators."""
        rows_at = [
            pl.ds(
                pl.multiple_of(
                    slot_smem[ring * PAIR_BLOCK + b] & ((1 << _ROW_BITS) - 1), num_heads
                ),
                num_heads,
            )
            for b in range(PAIR_BLOCK)
        ]
        # Every load before any store: a page's tokens are distinct and padding
        # pairs add zeros to their own rows.
        old = [(acc_ref.at[0][r, :], acc_ref.at[1][r, :]) for r in rows_at]
        out = o_ring[ring]
        for b, (r, (o_acc, o_sum)) in enumerate(zip(rows_at, old)):
            rows_b = out[b * num_heads : (b + 1) * num_heads]
            acc_ref.at[0][r, :] = o_acc + rows_b[:, :head_dim]
            acc_ref.at[1][r, :] = o_sum + rows_b[:, head_dim:]

    # Software pipeline: step j scores block j + 2, exponentiates and
    # multiplies block j + 1 and adds block j, so one block's matmuls overlap
    # another's vector work. A turn is _TURN steps, a multiple of _DEPTH, so
    # the stages' ring index is static (a dynamic one would order each stage
    # after the last); only page slots, which no step writes, are dynamic.
    # No step branches or waits.
    wait_copy(_RING - 2)
    wait_copy(_RING - 1)
    scores(0, 0, _RING - 2)
    scores(1, 1, _RING - 1)
    values(0, _RING - 2)

    def turn(k, carry):
        # The pages of the blocks this turn scores, and the next turn's copies:
        # no copy or wait between the steps, so they schedule as one region.
        first = k * _TURN + 2
        base = k % _TURNS * _TURN  # slot of block first
        after = (k + 1) % _TURNS * _TURN  # slot of block first + _TURN
        for r in range(_TURN):
            wait_copy(base + r)
        for r in range(_TURN):
            start_copy(first + _TURN + r, after + r)
        before = jnp.where(base == 0, _RING - 1, base - 1)  # slot of block first - 1
        for r in range(_TURN):
            j = k * _TURN + r
            scores(j + 2, (r + 2) % _DEPTH, base + r)
            values((r + 1) % _DEPTH, before if r == 0 else base + r - 1)
            add(r % _DEPTH)
        return carry

    jax.lax.fori_loop(0, turns, turn, 0)
    for r in range(_TURN):  # the copies started for the turn after the last
        wait_copy(turns % _TURNS * _TURN + r)

    tiny = float(jnp.finfo(jnp.float32).tiny)
    group_row = jax.lax.broadcasted_iota(jnp.int32, (16, head_dim), 0)
    lane = jax.lax.broadcasted_iota(jnp.int32, (16, head_dim), 1)

    def finish(tile, carry):
        """128 tokens, 16 at a time: a group's rows are contiguous (t * H + h)."""
        lse = jnp.zeros((num_heads, head_dim), jnp.float32)
        for g in range(8):
            t0 = pl.multiple_of(tile * 128 + g * 16, 16)
            rows = pl.ds(pl.multiple_of(t0 * num_heads, 16 * num_heads), 16 * num_heads)
            total = acc_ref.at[1][rows, :]  # every lane: the row's softmax sum
            out = acc_ref.at[0][rows, :] * (1.0 / jnp.maximum(total, tiny))
            out_vmem[:, pl.ds(t0, 16), :] = pltpu.einshape(
                "thd->htd", out.astype(out_vmem.dtype).reshape(16, num_heads, head_dim)
            )
            sums = pltpu.einshape("thd->htd", total.reshape(16, num_heads, head_dim))
            # Token g * 16 + t's sum goes to lane g * 16 + t of its head's row.
            diag = group_row + g * 16 == lane
            lse = lse + jnp.concatenate(
                [
                    jnp.sum(jnp.where(diag, sums[h], 0.0), axis=0, keepdims=True)
                    for h in range(num_heads)
                ],
                axis=0,
            )
        lse_ref[:, pl.ds(pl.multiple_of(tile * 128, 128), 128)] = jnp.log(lse)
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
) -> tuple[jax.Array, jax.Array]:
    """`msa_attention_lse.msa_sparse_attention_lse` of a 4-bit cache with
    head-major results, page-major: ``q [T, H, D]`` (``[H, T, D]`` with
    `q_head_major`) attending cache-row KV head `head`, ``selected [T, K]``
    page keys (``-1`` padded), ``local_page`` / ``local_limit [T]`` ->
    ``(out [H, T, D], lse [H, T] f32)``. Needs the max-free softmax
    (`msa_attention_lse.MAX_FREE_BF16_QUERIES`)."""
    from vllm_torchtpu import envs

    legacy = envs.TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_LEGACY
    if legacy not in ("", "sort2", "base"):
        raise ValueError(
            f"TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_LEGACY={legacy!r}: want '', sort2 or base"
        )
    if envs.TPU_MINIMAX_M3_MSA_PREFILL_PAIRS_ONE_STEP and legacy != "base":
        from vllm_torchtpu.models.minimax_m3.kernels import msa_prefill_pairs_onestep

        return msa_prefill_pairs_onestep.msa_sparse_attention_lse_pairs(
            q,
            kv_cache,
            selected,
            local_page,
            local_limit,
            page_table,
            sm_scale=sm_scale,
            scale_cache=scale_cache,
            head=head,
            k_scale_row=k_scale_row,
            v_scale_row=v_scale_row,
            q_head_major=q_head_major,
            interpret=interpret,
        )
    if legacy == "base":
        from vllm_torchtpu.models.minimax_m3.kernels import msa_prefill_pairs_legacy

        return msa_prefill_pairs_legacy.msa_sparse_attention_lse_pairs(
            q,
            kv_cache,
            selected,
            local_page,
            local_limit,
            page_table,
            sm_scale=sm_scale,
            scale_cache=scale_cache,
            head=head,
            k_scale_row=k_scale_row,
            v_scale_row=v_scale_row,
            q_head_major=q_head_major,
            interpret=interpret,
        )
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
    if num_heads % _HEAD_ALIGN:  # zero query heads, dropped from the outputs
        extra = -num_heads % _HEAD_ALIGN
        out, lse = msa_sparse_attention_lse_pairs(
            jnp.pad(
                q,
                ((0, extra), (0, 0), (0, 0))
                if q_head_major
                else ((0, 0), (0, extra), (0, 0)),
            ),
            kv_cache,
            selected,
            local_page,
            local_limit,
            page_table,
            sm_scale=sm_scale,
            scale_cache=msa_fp4.with_row0(scale_cache, row0),
            head=head,
            k_scale_row=k_scale_row,
            v_scale_row=v_scale_row,
            q_head_major=q_head_major,
            interpret=interpret,
        )
        return out[:num_heads], lse[:num_heads]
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
    info, starts, page_keys, meta = _plan(
        selected.reshape(num_chunks, chunk, topk),
        local_page.reshape(num_chunks, chunk),
        local_limit.astype(jnp.int32).reshape(num_chunks, chunk),
        page_table_lib.num_keys(page_table),
        msa_fp4.page_tokens(kv_cache),
        num_heads,
    )
    _, rows_per_page, packing, _ = kv_cache.shape
    row_width = 2 * head_dim
    page_size = msa_fp4.page_tokens(kv_cache)
    if kv_cache.shape[0] > page_table_lib.MAX_PAGES:
        raise ValueError(f"{kv_cache.shape[0]} cache pages: want at most 2^16")
    if chunk * topk >= 1 << _PAIR_BITS or chunk * topk % _COPY_WORDS:
        raise ValueError(
            f"{chunk} tokens x top-{topk} pairs: want fewer than 2^{_PAIR_BITS}, "
            f"in whole {_COPY_WORDS}-word copies"
        )
    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=2,
        grid=(num_chunks,),
        in_specs=[any_spec] * 6,
        out_specs=[
            any_spec,
            pl.BlockSpec((num_heads, chunk), lambda c, *_: (0, c)),
        ],
        scratch_shapes=[
            pltpu.VMEM(((chunk + 1) * num_heads, head_dim), q.dtype),
            pltpu.VMEM(
                (num_heads, chunk, head_dim)
                if q_head_major
                else (chunk, num_heads, head_dim),
                q.dtype,
            ),
            pltpu.VMEM((2, (chunk + 1) * num_heads, head_dim), jnp.float32),
            pltpu.VMEM((num_heads, chunk, head_dim), q.dtype),
            pltpu.VMEM((_RING, 1, rows_per_page, packing, row_width), kv_cache.dtype),
            pltpu.VMEM((_RING, 1) + scale_cache.shape[1:], jnp.float32),
            pltpu.VMEM((_DEPTH, PAIR_BLOCK * num_heads, page_size), jnp.float32),
            pltpu.VMEM((_DEPTH, PAIR_BLOCK * num_heads, 2 * head_dim), jnp.float32),
            pltpu.SMEM((chunk * topk + _COPY_WORDS,), jnp.int32),
            pltpu.SMEM((chunk * topk + _COPY_WORDS,), jnp.int32),
            pltpu.SMEM((chunk * topk + _COPY_WORDS,), jnp.int32),
            # Blocks: at most one per PAIR_BLOCK pairs plus one per page.
            pltpu.SMEM(
                (chunk * topk + chunk * topk // PAIR_BLOCK + 3 * _TURN,), jnp.int32
            ),
            pltpu.SMEM((_DEPTH * PAIR_BLOCK,), jnp.int32),
            pltpu.SemaphoreType.DMA((2, _RING)),
            pltpu.SemaphoreType.DMA((3,)),
        ],
    )
    out, lse = pl.pallas_call(
        functools.partial(
            _kernel,
            sm_scale=sm_scale,
            head=head,
            k_row=k_scale_row + row0,
            v_row=v_scale_row + row0,
            q_head_major=q_head_major,
            interpret=interpret,
        ),
        grid_spec=grid_spec,
        out_shape=[
            jax.ShapeDtypeStruct((num_heads, num_chunks * chunk, head_dim), q.dtype),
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
        q,
        info,
        starts,
        page_keys,
        kv_cache,
        scale_cache,
    )
    return out[:, :num_tokens], lse[:, :num_tokens]
