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

With msa_prefill_pairs_v3 the calls run another page-major kernel (the
"msa_prefill_pairs_v3" section at the end of this file: a plan kernel, 48-block
turns, every KV head in one call; `plan_pairs` plans ahead of a conditional).
"""

import functools
import math
import sys

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan
from vllm_torchtpu.models.minimax_m3.experimental.kernels import (
    msa_attention,
    msa_attention_lse,
    msa_fp4,
)
from vllm_torchtpu.models.minimax_m3.experimental.kernels import (
    page_table as page_table_lib,
)

# Tokens of a page scored together: 16 tokens x 16 query heads fill the
# MXU's 256 rows.
PAIR_BLOCK = 16
# Tokens per grid step: the step's queries (bf16), accumulators (f32) and
# outputs stay in VMEM, ~24 MiB at 16 query heads.
CHUNK_TOKENS = 1024
# Most query rows of one kernel call. A larger call runs as calls of this many
# rows (plus a padded tail): the served P engine hung (all ranks stuck in the
# step, no XLA sync-flag wait pending) in 16384-row head-parallel calls of
# this kernel at --max-num-batched-tokens=16384, never in calls of up to 8192
# rows. Grid steps are independent, so the split gives the same bits.
MAX_CALL_TOKENS = 8192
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
    """msa_prefill_pairs when the page-major kernel can run,
    else 0 (read when the calling program is traced): it needs the max-free
    softmax at bf16 queries, which a model whose score bound is too large
    refuses (`msa_attention_lse.configure_max_free`); the tiles then run, and
    say so."""

    value = model_plan.value("msa_prefill_pairs")
    if value and not msa_attention_lse.MAX_FREE_BF16_QUERIES:
        msa_attention_lse._proof(
            "msa_prefill_pairs",
            "page-major MSA prefill attention off: the max-free softmax is off",
        )
        return 0.0
    return value


def always(threshold: float | None = None) -> bool:
    """msa_prefill_pairs_always: the page-major kernel on every prefill step
    (with `threshold` nonzero), no `union_inflation` test. Given `threshold`
    (on) below 1, also true: a 16-token tile holds at least the pages any one
    of its tokens selects, so `msa_attention_lse.union_inflation` is never
    under 1, and a dispatch on it under such a threshold is decided before it
    runs (a call whose sampled tiles select nothing, which the kernel takes as
    well, is the only one it would keep on the tiles)."""
    if not model_plan.value("msa_prefill_pairs_always"):
        return threshold is not None and 0 < threshold < 1
    msa_attention_lse._proof(
        "msa_prefill_pairs_always",
        "MSA prefill attention page-major on every prefill step (no ratio test)",
    )
    return True


def kernel_module():
    """The module whose `msa_sparse_attention_lse_pairs` runs:
    `msa_prefill_pairs_v2` (the r5 kernel) with msa_prefill_pairs_v2, else
    this one."""
    if model_plan.value("msa_prefill_pairs_v2"):
        from vllm_torchtpu.models.minimax_m3.experimental.kernels import (
            msa_prefill_pairs_v2,
        )

        return msa_prefill_pairs_v2
    return sys.modules[__name__]


def v3() -> bool:
    """msa_prefill_pairs_v3: `msa_sparse_attention_lse_pairs` runs the v3
    kernel (end of this file); callers plan it ahead with `plan_pairs`."""
    return bool(model_plan.value("msa_prefill_pairs_v3"))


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
    key_bits = max(1, (key_bound - 1).bit_length())
    if _tok_bits(index.shape[-1]) + key_bits > 31:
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
def _v1_msa_sparse_attention_lse_pairs(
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
    if not msa_attention_lse.MAX_FREE_BF16_QUERIES:
        raise ValueError(
            "page-major MSA prefill attention needs the max-free softmax "
            f"({msa_attention_lse.MAX_FREE_SLOT}=1 and a score bound it accepts)"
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
    if num_tokens > MAX_CALL_TOKENS and MAX_CALL_TOKENS % chunk == 0:
        return _split_call(
            q,
            kv_cache,
            selected,
            local_page,
            local_limit,
            page_table,
            chunk=chunk,
            sm_scale=sm_scale,
            scale_cache=msa_fp4.with_row0(scale_cache, row0),
            head=head,
            k_scale_row=k_scale_row,
            v_scale_row=v_scale_row,
            q_head_major=q_head_major,
            interpret=interpret,
        )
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
    if (
        page_table_lib.is_packed(page_table)
        and kv_cache.shape[0] > page_table_lib.MAX_PAGES
    ):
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


def _split_call(
    q, kv_cache, selected, local_page, local_limit, page_table, *, chunk, **kw
):
    """`msa_sparse_attention_lse_pairs` of more than MAX_CALL_TOKENS rows as
    calls of MAX_CALL_TOKENS rows. The tail call is padded to whole `chunk`
    rows (no pages selected, as the kernel pads), so every call keeps the
    single call's grid steps and the outputs are the same bits."""
    tok_axis = 1 if kw["q_head_major"] else 0
    num_tokens = q.shape[tok_axis]
    outs, lses = [], []
    for start in range(0, num_tokens, MAX_CALL_TOKENS):
        n = min(MAX_CALL_TOKENS, num_tokens - start)
        pad = -n % chunk

        def rows(x, axis=0, fill=0, n=n, pad=pad, start=start):
            x = jax.lax.slice_in_dim(x, start, start + n, axis=axis)
            if pad:
                widths = [(0, 0)] * x.ndim
                widths[axis] = (0, pad)
                x = jnp.pad(x, widths, constant_values=fill)
            return x

        out, lse = msa_sparse_attention_lse_pairs(
            rows(q, tok_axis),
            kv_cache,
            rows(selected, fill=-1),
            rows(local_page, fill=-1),
            rows(local_limit),
            page_table,
            **kw,
        )
        outs.append(out[:, :n])
        lses.append(lse[:, :n])
    return jnp.concatenate(outs, axis=1), jnp.concatenate(lses, axis=1)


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
    plan: tuple[jax.Array, ...] | None = None,
) -> tuple[jax.Array, jax.Array]:
    """`_v1_msa_sparse_attention_lse_pairs`, or with msa_prefill_pairs_v3
    `_v3_msa_sparse_attention_lse_pairs` (``selected [T, G, K]``, ``plan``
    from `plan_pairs`)."""
    kw = dict(
        sm_scale=sm_scale,
        scale_cache=scale_cache,
        head=head,
        k_scale_row=k_scale_row,
        v_scale_row=v_scale_row,
        q_head_major=q_head_major,
        interpret=interpret,
    )
    args = (q, kv_cache, selected, local_page, local_limit, page_table)
    if v3():
        return _v3_msa_sparse_attention_lse_pairs(*args, plan=plan, **kw)
    if plan is not None:
        raise ValueError("a `plan_pairs` plan needs msa_prefill_pairs_v3")
    return _v1_msa_sparse_attention_lse_pairs(*args, **kw)


# ---------------------------------------------------------------------------
# msa_prefill_pairs_v3: the page-major kernel of the decode-tree lineage.
# Source: src/vllm_torchtpu/models/minimax_m3/kernels/msa_prefill_pairs.py @ dac69be3a0,
# with this tree's imports and knobs; its module-level names carry a v3 prefix
# (PAIR_BLOCK is shared). Runs with msa_prefill_pairs_v3 (`v3`).
#
# Page-major MSA prefill attention over a 4-bit cache, with log-sum-exps.
#
# `msa_attention_lse` runs each query tile over the union of its tokens'
# selected pages, so every row of the tile pays for every page of the union:
# on served c48 DCP 2 selections a 2,048-token call computes 2.7-7.3x as many
# (token, page) score blocks as there are selected pairs. Here a chunk's
# (page, token) pairs are sorted by page and cut into blocks of `PAIR_BLOCK`
# tokens of one page; a block's query rows are scored against its page,
# exponentiated and multiplied by the page's values, and its ``p @ v`` and
# ``p`` (the softmax sum's per-slot parts, summed over slots once at the end)
# are added into per-token accumulators. Blocks run in turns of straight-line
# steps, so one block's matmuls overlap another's vector work, with their pages
# copied two turns ahead. The plan decodes each pair into its token's row and
# lays the words out block-major (a block's rows past its pairs name a dummy
# token), so the kernel loads one word per row and stores every row unmasked;
# it sorts the local pairs (a token's own page, seen in part) after all others:
# only their blocks mask slots.
#
# The sums over pages need no rescale only with the max-free softmax
# (``p = exp2(s)`` against 0), so this path requires it; its queries stay
# bf16, so it takes `msa_attention_lse.MAX_FREE_BF16_QUERIES`. A page's slots
# must number the head dim (p's per-slot sums share the D-lane accumulator rows,
# and K^T is a [D, D] tile). Outputs match
# `msa_attention_lse.msa_sparse_attention_lse` (head-major ``out [H, T, D]``,
# ``lse [H, T]``; a token that sees no slot gets a zero output and
# ``lse = -inf``) to tolerance: the sums run in another order, and the
# values multiply a bf16-rounded ``p * v scale`` while the softmax sum adds
# the f32 p.
# ---------------------------------------------------------------------------

# Tokens per grid step at 16 query heads: the step's queries, accumulators (f32)
# and outputs stay in VMEM. A chunk sorts and blocks its own pairs, so a page
# its tokens share costs a segment (and a part-filled block) in every chunk
# that sees it. Token-major queries whose heads fill whole bf16 sublane tiles
# are copied as they are and their rows then take the outputs (`_v3_kernel`
# `direct`), ~47 MiB at 2048 tokens; other queries go through a staging copy
# and strided rows, in half as many tokens.
V3_CHUNK_TOKENS = 2048
# (Padded) blocks per page segment from which a chunk copies each page once (a
# loop step per page) rather than each block's page (a turn's straight-line
# copies): served selections ran page by page 2-5% faster at 3.2-4 blocks a
# segment, block by block 1.5-4% faster at 1.3-1.8.
_V3_PAGE_COPY_MIN_BLOCKS = 2
# Blocks per turn (`_v3_kernel.turn`). Copied by block, each block copies its own
# page; a turn waits for its blocks' copies and starts those _V3_AHEAD turns on
# at its start, so no copy or wait splits its steps (a wait between steps
# serializes them).
# A turn fills and drains its MXU pipeline once: at 16 query heads, 24 blocks
# a turn ran 5-8% under 12 and 32 another 3% under 24; with the leaner
# per-row work below, 48 ran 0.3-2.6% under 32 (64: no better than 48).
_V3_TURN = 48
# Turns ahead that a block's page copy starts: one turn left the copies'
# latency exposed (two turns ahead: -12% a call; three: no better).
_V3_AHEAD = 2
# Page slots. Copied by page, segment g of a chunk goes to slot g % _V3_RING, once
# for all its blocks (a turn's pages, and the _V3_AHEAD turns' in flight, are at
# most one per block); copied by block, block j takes slot j % ((_V3_AHEAD + 1) *
# _V3_TURN).
_V3_RING = 1 << ((_V3_AHEAD + 1) * _V3_TURN).bit_length()
# Words per copy of the pair lists into SMEM.
_V3_COPY_WORDS = 1024
# A pair's index in its chunk's list (a block word: first pair | page segment
# << it). A chunk holds at most 2^(_V3_PAIR_BITS - 1) pairs, so its segments are
# fewer and the int32 word stays non-negative.
_V3_PAIR_BITS = 16
# Query heads per kernel call are padded to a multiple of this: a token's
# rows (t * H + h) must start on an f32 sublane tile.
_V3_HEAD_ALIGN = 8
# A token's first row >> this indexes its visible slots (`_v3_limit_rows`).
_V3_ROW_SHIFT = _V3_HEAD_ALIGN.bit_length() - 1
_V3_NONE = jnp.iinfo(jnp.int32).max
_V3_LOG2_E = math.log2(math.e)
_V3_VMEM_LIMIT_BYTES = 48 * 1024 * 1024


def _v3_tok_bits(chunk: int) -> int:
    return max(1, (chunk - 1).bit_length())


# Pairs a plan tile holds: a chunk's pairs sort as [128, 128] tiles (`_v3_plan_sort`).
_V3_TILE = 128
_V3_TILE_PAIRS = _V3_TILE * _V3_TILE
_V3_SIGN = jnp.iinfo(jnp.int32).min
# Marks a segment start's distance to its rank (`_v3_plan_move`): above any distance.
_V3_MOVES = 1 << 16
# Words of `_v3_plan`'s meta a chunk: pairs, page segments, local segments, full
# blocks and the end of the local blocks (padded to a whole turn).
_V3_META = 5
# Words of the block-major token list a turn reads (`_v3_kernel`'s list windows).
_V3_TURN_WORDS = _V3_TURN * PAIR_BLOCK
# Block-major list words the plan writes a step (`_v3_plan_expand`): one tile.
_V3_PAD_TILE = _V3_TILE_PAIRS
# A token word fits these bits of an expanding list word (`_v3_plan_expand`).
_V3_WORD_BITS = 15


def _v3_padded_words(chunk: int, topk: int, key_bound: int) -> int:
    """Words of a chunk's block-major token list (`_v3_plan`): its most turns
    (a block per PAIR_BLOCK pairs and per segment, segments at most the
    pairs and the local and other keys, a turn of padding between the full
    and the local blocks) and the _V3_AHEAD turns' windows past them, in whole
    `_V3_PAD_TILE` tiles."""
    pairs = chunk * topk
    blocks = pairs // PAIR_BLOCK + min(pairs, 2 * key_bound)
    turns = pl.cdiv(blocks, _V3_TURN) + 1
    return pl.cdiv((turns + _V3_AHEAD) * _V3_TURN_WORDS, _V3_PAD_TILE) * _V3_PAD_TILE


# Bound per-call lists in `_v3_plan` so multi-KV-head (e.g. PP8 G=4, T=8192/16384
# -> 16-32 lists) stays well under 64 MiB VMEM (~14 MiB for 4 lists).
_V3_PLAN_MAX_LISTS = 4


def _v3_plan(
    keys: jax.Array,
    local_page: jax.Array,
    key_bound: int,
    heads: int,
    interpret: bool = False,
):
    """Each chunk's (page, token) pairs sorted by page, the local pairs (the
    ones some token sees only in part) after all others: ``keys [N, C, K]``
    (page keys, ``-1`` none), ``local_page [N, C]`` -> ``tokens [N *
    _v3_padded_words]`` (the sorted pairs' ``token * heads``, block-major:
    block j of the block list at words ``[PAIR_BLOCK j, PAIR_BLOCK (j +
    1))``, the words past its pairs the dummy token ``C``; written up to the
    chunk's last turn), ``page_keys [N * (C * K + _V3_COPY_WORDS)]`` (each page
    segment's page key, a page's local pairs a segment of their own),
    ``blocks`` (the kernel's block list, `_v3_plan_blocks`) of the same shape,
    chunk after chunk, and ``meta [N * _V3_META]``. One kernel (`_v3_plan_kernel`)."""
    n, c, k = keys.shape
    if n > _V3_PLAN_MAX_LISTS:
        parts = [
            _v3_plan(
                keys[i : i + _V3_PLAN_MAX_LISTS],
                local_page[i : i + _V3_PLAN_MAX_LISTS],
                key_bound,
                heads,
                interpret=interpret,
            )
            for i in range(0, n, _V3_PLAN_MAX_LISTS)
        ]
        return tuple(jnp.concatenate(xs, axis=0) for xs in zip(*parts))
    bits = _v3_tok_bits(c)
    key_bits = max(1, (key_bound - 1).bit_length())
    if key_bits + bits + 1 > 31:
        raise ValueError(f"{key_bound} page keys x {c} tokens do not fit a 31-bit pair")
    width = c * k
    if width % _V3_COPY_WORDS:
        raise ValueError(
            f"{c} tokens x top-{k}: want whole {_V3_COPY_WORDS}-word copies"
        )
    # Whole (8, 128) tiles of keys; padded tokens and slots select nothing.
    c_pad, k_pad = -c % _V3_TILE, -k % 8
    keys = jnp.pad(keys, ((0, 0), (0, c_pad), (0, k_pad)), constant_values=-1)
    local_page = jnp.pad(local_page, ((0, 0), (0, c_pad)), constant_values=-1)
    tiles = 1 << max(
        0, (pl.cdiv(keys.shape[1] * keys.shape[2], _V3_TILE_PAIRS) - 1).bit_length()
    )
    if c * heads >= 1 << _V3_WORD_BITS:
        raise ValueError(
            f"{c} tokens x {heads} rows: token words past {_V3_WORD_BITS} bits"
        )
    out_rows = (width + _V3_COPY_WORDS) // _V3_TILE
    out = jax.ShapeDtypeStruct((n, out_rows, _V3_TILE), jnp.int32)
    padded_words = _v3_padded_words(c, k, key_bound)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    flat_rows = tiles * _V3_TILE + _V3_WINDOW_ROWS
    tokens, page_keys, blocks, meta = pl.pallas_call(
        functools.partial(
            _v3_plan_kernel,
            chunk=c,
            width=width,
            key_bits=key_bits,
            heads=heads,
            tiles=tiles,
            padded_words=padded_words,
        ),
        in_specs=[vmem, vmem],
        out_specs=[vmem, vmem, vmem, pl.BlockSpec(memory_space=pltpu.SMEM)],
        out_shape=[
            jax.ShapeDtypeStruct((n * padded_words // _V3_TILE, _V3_TILE), jnp.int32),
            out,
            out,
            jax.ShapeDtypeStruct((_V3_META * n,), jnp.int32),
        ],
        scratch_shapes=[
            pltpu.VMEM((n, tiles, _V3_TILE, _V3_TILE), jnp.int32),
            pltpu.VMEM((3, n, tiles, _V3_TILE, _V3_TILE), jnp.int32),
            pltpu.VMEM((_v3_long_rows(tiles), _V3_TILE), jnp.int32),
            pltpu.VMEM((_v3_long_rows(tiles), _V3_TILE), jnp.int32),
            pltpu.VMEM((flat_rows, _V3_TILE), jnp.int32),
            pltpu.VMEM((flat_rows, _V3_TILE), jnp.int32),
        ],
        interpret=interpret,
        name="minimax_m3_msa_prefill_plan",
    )(keys, local_page[:, None])
    # [N, rows, 128] in (8, 128) tiles is the flat order: the reshapes are free.
    return tokens.reshape(-1), page_keys.reshape(-1), blocks.reshape(-1), meta


def _v3_plan_kernel(
    keys_ref,  # [N, C, K] page keys (-1 none), K a multiple of 8, C of 128
    local_ref,  # [N, 1, C] each token's own page
    tokens_ref,  # [N * padded_words / 128, 128] (`_v3_plan`)
    page_keys_ref,  # [N, C * K / 128 + 8, 128]
    blocks_ref,
    meta_ref,  # [N * _V3_META]
    scratch,  # [N, G, 128, 128]
    chunk_ref,  # [3, N, G, 128, 128]
    long_key_ref,  # [_v3_long_rows(G), 128] (`_v3_plan_moves_long`)
    long_dist_ref,
    *expand_scratch,  # `_v3_plan_expand`'s
    chunk: int,
    width: int,
    key_bits: int,
    heads: int,
    tiles: int,
    padded_words: int,
):
    """The plan of every chunk at once. The pairs are words ``(local << key
    bits | key) << token bits | token`` in [128, 128] tiles; flat index ``i``
    of a tile's word is ``lane * 128 + row`` (layout A) or, transposed, ``row
    * 128 + lane`` (layout B, the outputs' order), so that every compare and
    every move is between sublanes or between vregs, never across lanes."""
    n, c, k = keys_ref.shape
    bits = _v3_tok_bits(chunk)
    lanes = jax.lax.broadcasted_iota(jnp.int32, (8, _V3_TILE), 1)
    # Each 128 tokens' keys transposed here (slots on sublanes, tokens on
    # lanes): an XLA transpose of the token-major keys took 6 us a call.
    keys_t = [
        jnp.stack(
            [keys_ref[i, _V3_TILE * t : _V3_TILE * (t + 1), :].T for i in range(n)]
        )
        for t in range(c // _V3_TILE)
    ]
    words = []
    for g in range(k // 8):
        for t in range(c // _V3_TILE):
            key = keys_t[t][:, 8 * g : 8 * g + 8]
            local = key == local_ref[:, :, _V3_TILE * t : _V3_TILE * (t + 1)]
            word = (local.astype(jnp.int32) << key_bits | key) << bits | (
                _V3_TILE * t + lanes
            )
            # word ^ sign sorts signed as word does unsigned; none sorts last.
            words.append(jnp.where(key >= 0, word ^ _V3_SIGN, _V3_NONE))
    fill = tiles * _V3_TILE // 8 - len(words)
    words += [jnp.full((n, 8, _V3_TILE), _V3_NONE, jnp.int32)] * fill
    x = _v3_plan_sort(
        jnp.concatenate(words, axis=1).reshape(n, tiles, _V3_TILE, _V3_TILE), scratch
    )

    shape = (1, 1, _V3_TILE, _V3_TILE)
    rows = jax.lax.broadcasted_iota(jnp.int32, shape, 2)
    cols = jax.lax.broadcasted_iota(jnp.int32, shape, 3)
    tile = jax.lax.broadcasted_iota(jnp.int32, (1, tiles, 1, 1), 1)
    valid = x != _V3_NONE
    pair = x ^ _V3_SIGN
    segment = jax.lax.shift_right_logical(pair, bits)
    # The previous pair in A: row r - 1; row 0: the last row of the lane
    # before; a tile's first pair: the last of the tile before.
    up = pltpu.roll(segment, 1, 2)
    prev = jnp.where(rows == 0, pltpu.roll(up, 1, 3), up)
    if tiles > 1:
        prev = jnp.where(
            (rows == 0) & (cols == 0),
            jnp.concatenate([prev[:, -1:], prev[:, :-1]], 1),
            prev,
        )
    first = (tile == 0) & (rows == 0) & (cols == 0)
    new = valid & (first | (segment != prev))
    local_new = new & (jax.lax.shift_right_logical(segment, key_bits) == 1)
    shift = _v3_plan_rank_shifts(new)
    page_key = segment & ((1 << key_bits) - 1)
    # Each segment start moves toward its rank, its distance bit by bit from
    # the lowest (no two collide), along A's rows, then B's, then tiles.
    # Values a roll brings round past the chunk's end come from its first
    # d words, which never move d.
    for b in range(min(7, (width - 1).bit_length())):
        up_by = functools.partial(_v3_plan_flat_up, d=1 << b)
        shift, page_key = _v3_plan_move(shift, page_key, 1 << b, up_by)
    shift, page_key, pair, valid, starts = (
        _v3_plan_transpose(v)
        for v in (shift, page_key, pair, valid.astype(jnp.int32), new.astype(jnp.int32))
    )
    for b in range(7, (width - 1).bit_length()):
        if b < 14:
            up_by = functools.partial(_v3_plan_rows_up, m=1 << (b - 7))
        else:
            up_by = functools.partial(_v3_plan_tiles_up, m=1 << (b - 14))
        shift, page_key = _v3_plan_move(shift, page_key, 1 << b, up_by)

    flat_rows = tiles * _V3_TILE
    index = (tile * _V3_TILE + rows) * _V3_TILE + cols  # layout B
    info = jnp.where(valid != 0, (pair & ((1 << bits) - 1)) * heads, chunk * heads)
    out_rows = width // _V3_TILE
    tail = (page_keys_ref.shape[1] - out_rows, _V3_TILE)
    for i in range(n):  # counts first: the loop below reads them from SMEM
        meta_ref[_V3_META * i] = jnp.sum(valid[i])
        meta_ref[_V3_META * i + 1] = jnp.sum(new[i].astype(jnp.int32))
        meta_ref[_V3_META * i + 2] = jnp.sum(local_new[i].astype(jnp.int32))
    # Each chunk's lists in a loop over the chunks, its inputs from VMEM: one
    # copy of their code whatever the chunk count. A token word (< 2^_V3_WORD_BITS)
    # carries its segment start and local bits above it.
    chunk_ref[0] = shift & (_V3_MOVES - 1)
    chunk_ref[1] = page_key
    local = jax.lax.shift_right_logical(pair, bits + key_bits) & valid
    chunk_ref[2] = (
        info | (starts & valid) << _V3_WORD_BITS | local << (_V3_WORD_BITS + 1)
    )

    def one(i, carry):
        num_pairs = meta_ref[_V3_META * i]
        num_pages = meta_ref[_V3_META * i + 1]
        num_local = meta_ref[_V3_META * i + 2]
        page = index[0] < num_pages
        seg_first = jnp.where(page, index[0] + chunk_ref[0, i], num_pairs)
        block_list = functools.partial(
            _v3_plan_block_list,
            blocks_ref.at[i],
            meta_ref,
            _V3_META * i + 3,
            num_pairs=num_pairs,
            num_pages=num_pages,
            full_pages=num_pages - num_local,
        )
        # A list that fits _V3_LIST_ROWS rows (its blocks, at most one a segment
        # more than the pairs fill, and its padding) is built on those rows
        # alone: the kernel reads no word past it. Served lists hold 1.7K-3.4K
        # words a chunk, against room for the 2 x 16K pairs on 3 tiles.
        bound = num_pairs // PAIR_BLOCK + num_pages + (_V3_AHEAD + 2) * _V3_TURN + 1
        small = bound <= _V3_LIST_ROWS * _V3_TILE
        pl.when(small)(functools.partial(block_list, seg_first[:1, :_V3_LIST_ROWS]))
        pl.when(jnp.logical_not(small))(
            functools.partial(
                block_list, seg_first, long_refs=(long_key_ref, long_dist_ref)
            )
        )
        keys_out = jnp.where(page, chunk_ref[1, i], (1 << key_bits) - 1)
        page_keys_ref[i, :out_rows] = keys_out.reshape(flat_rows, _V3_TILE)[:out_rows]
        page_keys_ref[i, out_rows:] = jnp.zeros(tail, jnp.int32)
        word = chunk_ref[2, i]
        _v3_plan_expand(
            tokens_ref,
            meta_ref,
            blocks_ref.at[i],
            *expand_scratch,
            chunk_index=i,
            tokens=word & ((1 << _V3_WORD_BITS) - 1),
            starts=jax.lax.shift_right_logical(word, _V3_WORD_BITS) & 1,
            local=jax.lax.shift_right_logical(word, _V3_WORD_BITS + 1),
            index=index[0],
            dummy=chunk * heads,
            padded_words=padded_words,
        )
        return carry

    jax.lax.fori_loop(0, n, one, 0)


# Rows past a chunk's pairs in `_v3_plan_expand`'s flat lists: a window of a tile
# from any pair reads a row past it.
_V3_WINDOW_ROWS = _V3_TILE + 8


def _v3_plan_expand(
    tokens_ref,  # [N * padded_words / 128, 128] (VMEM: stores, no DMA)
    meta_ref,
    blocks_ref,  # [rows, 128] the chunk's block list (`_v3_plan_blocks`)
    at_ref,  # [G * 128 + _V3_WINDOW_ROWS, 128] flat
    word_ref,  # the same
    *,
    chunk_index,
    tokens,  # [G, 128, 128] layout B: each sorted pair's token word, then dummies
    starts,  # 1 at each page segment's first pair
    local,  # 1 at the local segments' pairs
    index,  # flat indices
    dummy,
    padded_words,
):
    """The chunk's block-major token list (`_v3_plan`) into ``tokens_ref``, up
    to its last turn. Pair i goes to word ``PAIR_BLOCK * block + i % ...``
    of its block (the block list's order: a segment's pairs from its first
    block, the local blocks from the padded end of the full ones). Its
    distance up never falls along the pairs, so tile by tile (from the first
    pair the tile takes) each pair moves its distance bit by bit from the
    highest, no two colliding (the reverse of a compaction), and the words
    no pair reaches keep the dummy token. Tiles are independent: two run a
    loop step, so that their serial move chains interleave."""
    flat_rows = tokens.size // _V3_TILE
    valid = tokens != dummy
    first = jnp.where(starts != 0, index, -1)
    for b in range((tokens.size - 1).bit_length()):  # each pair's segment start
        first = jnp.maximum(first, _v3_plan_b_down(first, 1 << b, -1))
    offset = (index - first) & (PAIR_BLOCK - 1)
    opens = (valid & (offset == 0)).astype(jnp.int32)
    block = _v3_plan_b_exclusive_sums(opens) + opens - 1
    full_blocks = meta_ref[_V3_META * chunk_index + 3]
    end = meta_ref[_V3_META * chunk_index + 4]
    local_gap = (full_blocks + _V3_TURN - 1) // _V3_TURN * _V3_TURN - full_blocks
    none = jnp.iinfo(jnp.int32).max
    at = jnp.where(valid, PAIR_BLOCK * (block + local * local_gap) + offset, none)
    at_ref[:flat_rows] = at.reshape(flat_rows, _V3_TILE)
    at_ref[flat_rows:] = jnp.full((_V3_WINDOW_ROWS, _V3_TILE), none, jnp.int32)
    word_ref[:flat_rows] = tokens.reshape(flat_rows, _V3_TILE)
    word_ref[flat_rows:] = jnp.full((_V3_WINDOW_ROWS, _V3_TILE), dummy, jnp.int32)

    shape = (_V3_TILE, _V3_TILE)
    lanes = jax.lax.broadcasted_iota(jnp.int32, shape, 1)
    flat = jax.lax.broadcasted_iota(jnp.int32, shape, 0) * _V3_TILE + lanes
    row0 = chunk_index * padded_words // _V3_TILE

    def words(t):
        """Tile t's words: each pair moved to its place, its token word."""
        base = t * _V3_PAD_TILE
        # The tile's first pair: its first block's (a padding block names the
        # pair after the blocks before it), so every pair before it lands
        # below the tile.
        first_row = pl.multiple_of(t * (_V3_PAD_TILE // PAIR_BLOCK // _V3_TILE), 8)
        lo = blocks_ref[pl.ds(first_row, 8), :][0, 0] & ((1 << _V3_PAIR_BITS) - 1)
        row, lane = lo // _V3_TILE, lo % _V3_TILE

        def window(ref):  # flat words [lo, lo + _V3_PAD_TILE) of ref
            shift = (_V3_TILE - lane) % _V3_TILE
            here = pltpu.roll(ref[pl.ds(row, _V3_TILE), :], shift, 1)
            nxt = pltpu.roll(ref[pl.ds(row + 1, _V3_TILE), :], shift, 1)
            return jnp.where(lanes < _V3_TILE - lane, here, nxt)

        to = window(at_ref)
        # No word: the sign bit alone, which no distance bit tests.
        empty = jnp.iinfo(jnp.int32).min
        word = jnp.where(
            to < base + _V3_PAD_TILE,
            (to - base - flat) << _V3_WORD_BITS | window(word_ref),
            empty,
        )
        for b in reversed(range((_V3_PAD_TILE - 1).bit_length())):
            bit = 1 << (_V3_WORD_BITS + b)
            down = _v3_plan_b_down(word[None], 1 << b, empty)[0]
            word = jnp.where(
                down & bit != 0, down, jnp.where(word & bit == 0, word, empty)
            )
        return jnp.where(word >= 0, word & ((1 << _V3_WORD_BITS) - 1), dummy)

    def two(u, carry):
        tiles = (2 * u, 2 * u + 1)
        # Past the last tile (odd steps) the second recomputes the last, so
        # that every read stays in its lists; its result is not stored.
        out = [words(jnp.minimum(t, steps - 1)) for t in tiles]
        for k, (t, w) in enumerate(zip(tiles, out)):

            def store(t=t, w=w):
                row = pl.multiple_of(row0 + t * (_V3_PAD_TILE // _V3_TILE), _V3_TILE)
                tokens_ref[pl.ds(row, _V3_TILE)] = w

            if k == 0:
                store()
            else:  # past the last tile: no store (the chunk's list may end there)
                pl.when(t < steps)(store)
        return carry

    steps = pl.cdiv((end + _V3_TURN - 1) // _V3_TURN * _V3_TURN_WORDS, _V3_PAD_TILE)
    jax.lax.fori_loop(0, (steps + 1) // 2, two, 0)


# Rows of a block list built on its own rows when they hold it (`_v3_plan_kernel`).
_V3_LIST_ROWS = 64


def _v3_plan_block_list(
    blocks_ref, meta_ref, at, first, *, num_pairs, num_pages, full_pages, long_refs=None
):
    """`_v3_plan_blocks` of ``first`` (a chunk's tiles with `long_refs`, else the
    rows that hold its list) into ``blocks_ref [rows, 128]``, its full blocks
    and end to ``meta_ref[at]`` and ``meta_ref[at + 1]``."""
    words, full_blocks, end = _v3_plan_blocks(
        first, num_pairs, num_pages, full_pages, long_refs
    )
    meta_ref[at] = full_blocks
    meta_ref[at + 1] = end
    rows = min(words.shape[0] * words.shape[1], blocks_ref.shape[0])
    blocks_ref[:rows] = words.reshape(-1, _V3_TILE)[:rows]


def _v3_plan_blocks(first, num_pairs, num_pages, full_pages, long_refs=None):
    """The kernel's block list from each page segment's first pair ``first
    [G, 128, 128]`` (layout B, ``num_pairs`` past the segments): a block
    word (its first pair | its segment << _V3_PAIR_BITS) for each PAIR_BLOCK
    pairs of a segment, the full segments' blocks, padding to a whole number
    of turns, the local ones', padding to _V3_AHEAD turns past the last and its
    next word. Padding words name the segment before them (pair: the next
    list's first, or ``num_pairs``). -> (words [G (+ 1), 128, 128], full
    blocks, padded end of the local blocks). Each segment's first block word
    moves to its place (the blocks before it), then fills the places up to
    the next one's (a running maximum). With `long_refs` (`_v3_plan_moves_long`'s
    buffers) ``first`` is a chunk's tiles, given a tile of room for the
    padding past every pair."""
    if long_refs is not None:
        first = jnp.concatenate(
            [first, jnp.full((1,) + first.shape[1:], num_pairs, jnp.int32)], axis=0
        )
    shape = first.shape
    tiles, list_rows = shape[:2]
    index = (
        jax.lax.broadcasted_iota(jnp.int32, shape, 0) * list_rows
        + jax.lax.broadcasted_iota(jnp.int32, shape, 1)
    ) * _V3_TILE + jax.lax.broadcasted_iota(jnp.int32, shape, 2)
    real = index < num_pages
    blocks = jnp.where(
        real,
        jax.lax.shift_right_logical(
            _v3_plan_b_up1(first, num_pairs) - first + PAIR_BLOCK - 1, 4
        ),
        0,
    )
    before = _v3_plan_b_exclusive_sums(blocks)
    full = index < full_pages
    full_blocks = jnp.sum(jnp.where(full, blocks, 0))
    local_start = (full_blocks + _V3_TURN - 1) // _V3_TURN * _V3_TURN
    end = local_start + jnp.sum(jnp.where(full, 0, blocks))
    place = before + jnp.where(full, 0, local_start - full_blocks)
    # A segment's first word less PAIR_BLOCK per place: grows with the segment
    # (a segment spans fewer than 2^_V3_PAIR_BITS / PAIR_BLOCK places), so the
    # running maximum is the last segment's at or before each place.
    none = jnp.iinfo(jnp.int32).min
    key = jnp.where(real, (first | index << _V3_PAIR_BITS) - PAIR_BLOCK * place, none)
    dist = jnp.where(real, place - index, 0)
    if long_refs is not None:
        key = _v3_plan_moves_long(key, dist, *long_refs)
    else:
        size = tiles * list_rows * _V3_TILE
        for b in reversed(range((size - 1).bit_length())):
            d = 1 << b
            k_in = _v3_plan_b_down(key, d, none)
            d_in = _v3_plan_b_down(dist, d, 0)
            come = (d_in & d) != 0
            stay = (dist & d) == 0
            key = jnp.where(come, k_in, jnp.where(stay, key, none))
            dist = jnp.where(come, d_in, jnp.where(stay, dist, 0))
        for b in range((size - 1).bit_length()):
            key = jnp.maximum(key, _v3_plan_b_down(key, 1 << b, none))
    words = key + PAIR_BLOCK * index
    pad_full = (
        jnp.sum(jnp.where(index == full_pages, first, 0))
        | (full_pages - 1) << _V3_PAIR_BITS
    )
    pad_local = num_pairs | (num_pages - 1) << _V3_PAIR_BITS
    in_local = (index >= local_start) & (index < end)
    words = jnp.where(
        index < full_blocks,
        words,
        jnp.where(index < local_start, pad_full, jnp.where(in_local, words, pad_local)),
    )
    return words, full_blocks, end


def _v3_long_rows(tiles: int) -> int:
    """Rows of `_v3_plan_moves_long`'s buffers for a chunk of `tiles` tiles: its
    list (the tiles and the room tile) after fill rows for the farthest move
    (half the list, rounded up to a power of two) and the row before it."""
    rows = (tiles + 1) * _V3_TILE
    farthest = 1 << ((rows * _V3_TILE - 1).bit_length() - 1)
    return farthest // _V3_TILE + 8 + rows


def _v3_plan_moves_long(key, dist, key_ref, dist_ref):
    """`_v3_plan_blocks`' moves and running maximum of ``key [G, 128, 128]``
    (G: a chunk's tiles and the room tile) as loops over the distance bits,
    through ``key_ref`` / ``dist_ref`` (`_v3_long_rows`: fill rows, then the
    words). Lists this long are rare: their code stays small rather than
    fast."""
    rows = key.shape[0] * key.shape[1]
    bits = (rows * _V3_TILE - 1).bit_length()
    pad = key_ref.shape[0] - rows
    none = jnp.iinfo(jnp.int32).min
    words = slice(pad, pad + rows)
    key_ref[:pad] = jnp.full((pad, _V3_TILE), none, jnp.int32)
    dist_ref[:pad] = jnp.zeros((pad, _V3_TILE), jnp.int32)
    key_ref[words] = key.reshape(rows, _V3_TILE)
    dist_ref[words] = dist.reshape(rows, _V3_TILE)
    lanes = jax.lax.broadcasted_iota(jnp.int32, (rows, _V3_TILE), 1)

    def down(ref, d):  # the words at flat index i - d
        m, lane = jax.lax.shift_right_logical(d, 7), d & (_V3_TILE - 1)
        here = pltpu.roll(ref[pl.ds(pad - m, rows)], lane, 1)
        before = pltpu.roll(ref[pl.ds(pad - 1 - m, rows)], lane, 1)
        return jnp.where(lanes < lane, before, here)

    def move(i, carry):
        d = jax.lax.shift_left(1, bits - 1 - i)
        k_in, d_in = down(key_ref, d), down(dist_ref, d)
        key, dist = key_ref[words], dist_ref[words]
        come = (d_in & d) != 0
        stay = (dist & d) == 0
        key_ref[words] = jnp.where(come, k_in, jnp.where(stay, key, none))
        dist_ref[words] = jnp.where(come, d_in, jnp.where(stay, dist, 0))
        return carry

    def scan(i, carry):
        d = jax.lax.shift_left(1, i)
        key_ref[words] = jnp.maximum(key_ref[words], down(key_ref, d))
        return carry

    jax.lax.fori_loop(0, bits, move, 0)
    jax.lax.fori_loop(0, bits, scan, 0)
    return key_ref[words].reshape(key.shape)


def _v3_plan_b_rows_down(x, m, fill):
    """x [G, 128, 128] at layout B's flat index i - 128 m (m < 128): row r -
    m, before row 0 the previous tile's (`fill` before the first)."""
    y = pltpu.roll(x, m, 1)
    prev = _v3_plan_b_tiles_down(y, fill)
    rows = jax.lax.broadcasted_iota(jnp.int32, (1,) + x.shape[1:], 1)
    return jnp.where(rows < m, prev, y)


def _v3_plan_b_tiles_down(x, fill):
    """The previous tile's x (`fill` before the first)."""
    head = jnp.full((1,) + x.shape[1:], fill, x.dtype)
    return jnp.concatenate([head, x[:-1]], 0) if x.shape[0] > 1 else head


def _v3_plan_b_down(x, d, fill):
    """x [G, 128, 128] at layout B's flat index i - d (`fill` before 0)."""
    tile_words = x.shape[1] * _V3_TILE
    if d >= tile_words:
        m = d // tile_words
        return jnp.concatenate([jnp.full((m,) + x.shape[1:], fill, x.dtype), x[:-m]], 0)
    if d >= _V3_TILE:
        return _v3_plan_b_rows_down(x, d // _V3_TILE, fill)
    y = pltpu.roll(x, d, 2)
    lanes = jax.lax.broadcasted_iota(jnp.int32, (1,) + x.shape[1:], 2)
    return jnp.where(lanes < d, _v3_plan_b_rows_down(y, 1, fill), y)


def _v3_plan_b_up1(x, fill):
    """x [G, 128, 128] at layout B's flat index i + 1 (`fill` past the end)."""
    y = pltpu.roll(x, _V3_TILE - 1, 2)
    up = pltpu.roll(y, x.shape[1] - 1, 1)
    nxt = jnp.full(x.shape, fill, x.dtype)
    if x.shape[0] > 1:
        nxt = jnp.concatenate([up[1:], nxt[:1]], 0)
    rows = jax.lax.broadcasted_iota(jnp.int32, (1,) + x.shape[1:], 1)
    up = jnp.where(rows == x.shape[1] - 1, nxt, up)
    lanes = jax.lax.broadcasted_iota(jnp.int32, (1,) + x.shape[1:], 2)
    return jnp.where(lanes == _V3_TILE - 1, up, y)


def _v3_plan_b_exclusive_sums(x):
    """Sums of ``x [G, 128, 128]`` (layout B, segment block counts: at most
    256, a 4096-token chunk's page) over the flat indices before each, on the
    MXU: values to 256 are exact in bf16, so a row's sums (to 2^15) go over
    the rows in two bytes."""
    r = jax.lax.broadcasted_iota(jnp.int32, (_V3_TILE, _V3_TILE), 0)
    c = jax.lax.broadcasted_iota(jnp.int32, (_V3_TILE, _V3_TILE), 1)
    upto = (r <= c).astype(jnp.bfloat16)  # lanes l' <= l
    n_rows = x.shape[1]
    r = jax.lax.broadcasted_iota(jnp.int32, (n_rows, n_rows), 0)
    c = jax.lax.broadcasted_iota(jnp.int32, (n_rows, n_rows), 1)
    rows_before = (c < r).astype(jnp.bfloat16)  # rows r' < r
    out = []
    before = jnp.zeros((), jnp.int32)
    for g in range(x.shape[0]):
        in_row = jax.lax.dot(
            x[g].astype(jnp.bfloat16), upto, preferred_element_type=jnp.float32
        ).astype(jnp.int32)
        total = jnp.broadcast_to(in_row[:, _V3_TILE - 1 :], (n_rows, _V3_TILE))
        rows = [
            jax.lax.dot(
                rows_before,
                part.astype(jnp.bfloat16),
                preferred_element_type=jnp.float32,
            ).astype(jnp.int32)
            for part in (jax.lax.shift_right_logical(total, 8), total & 255)
        ]
        out.append(in_row - x[g] + (rows[0] << 8) + rows[1] + before)
        before = before + jnp.sum(x[g])
    return jnp.stack(out)


def _v3_plan_move(shift, value, d, up_by):
    """One bit `d` of the moves: a start (`shift` holds its distance |
    _V3_MOVES; 0: no start) whose distance has it moves from flat index i + d
    (``up_by``) to i."""
    s_in, v_in = up_by(shift), up_by(value)
    come = (s_in & d) != 0
    shift = jnp.where(come, s_in, jnp.where((shift & d) != 0, 0, shift))
    return shift, jnp.where(come, v_in, value)


def _v3_plan_next_tile(x):
    """The next tile's ``x [N, G, ...]`` (the first's after the last)."""
    return jnp.concatenate([x[:, 1:], x[:, :1]], 1) if x.shape[1] > 1 else x


def _v3_plan_flat_up(x, d):
    """x at A's flat index i + d (d < 128): row r + d; past the last row the
    next lane's, past the last lane the next tile's (only the last rows'
    vregs move across lanes)."""
    y = pltpu.roll(x, _V3_TILE - d, 2)
    rows = max(d, 8)
    tail = y[:, :, _V3_TILE - rows :]
    shape = (1, 1, rows, _V3_TILE)
    cols = jax.lax.broadcasted_iota(jnp.int32, shape, 3)
    across = pltpu.roll(tail, _V3_TILE - 1, 3)
    across = jnp.where(cols == _V3_TILE - 1, _v3_plan_next_tile(across), across)
    wraps = jax.lax.broadcasted_iota(jnp.int32, shape, 2) >= rows - d
    return jnp.concatenate(
        [y[:, :, : _V3_TILE - rows], jnp.where(wraps, across, tail)], axis=2
    )


def _v3_plan_tiles_up(x, m):
    """x at flat index i + 128^2 m: tile g + m."""
    return jnp.concatenate([x[:, m:], x[:, :m]], 1)


def _v3_plan_rows_up(x, m):
    """x at B's flat index i + 128 m (m < 128): row r + m, past the last row
    the next tile's."""
    y = pltpu.roll(x, _V3_TILE - m, 2)
    if x.shape[1] == 1:
        return y
    rows = jax.lax.broadcasted_iota(jnp.int32, (1, 1, _V3_TILE, _V3_TILE), 2)
    return jnp.where(rows >= _V3_TILE - m, _v3_plan_next_tile(y), y)


def _v3_plan_rank_shifts(new):
    """``new [N, G, 128, 128]`` (layout A) -> each segment start's flat index
    minus its rank, | _V3_MOVES (0 elsewhere): inclusive counts down each lane and over
    the lanes and tiles before, on the MXU (0/1 and counts to 128 are exact
    in bf16, the sums in f32)."""
    n, tiles = new.shape[:2]
    r = jax.lax.broadcasted_iota(jnp.int32, (_V3_TILE, _V3_TILE), 0)
    c = jax.lax.broadcasted_iota(jnp.int32, (_V3_TILE, _V3_TILE), 1)
    down = (c <= r).astype(jnp.bfloat16)
    lanes_before = (r < c).astype(jnp.bfloat16)
    index = c * _V3_TILE + r
    out = []
    for i in range(n):
        before = jnp.zeros((), jnp.int32)
        for g in range(tiles):
            in_lane = jax.lax.dot(
                down, new[i, g].astype(jnp.bfloat16), preferred_element_type=jnp.float32
            )
            totals = jnp.broadcast_to(in_lane[_V3_TILE - 1 :], (8, _V3_TILE))
            lane_offset = jax.lax.dot(
                totals.astype(jnp.bfloat16),
                lanes_before,
                preferred_element_type=jnp.float32,
            )[:1]
            count = (in_lane + lane_offset).astype(jnp.int32) + before
            out.append(
                jnp.where(
                    new[i, g], (index + g * _V3_TILE_PAIRS - count + 1) | _V3_MOVES, 0
                )
            )
            before = before + jnp.sum(new[i, g].astype(jnp.int32))
    return jnp.stack(out).reshape(new.shape)


def _v3_plan_transpose(x):
    """Each [128, 128] tile of ``x [N, G, 128, 128]`` transposed."""
    n, tiles = x.shape[:2]
    return jnp.stack([x[i, g].T for i in range(n) for g in range(tiles)]).reshape(
        x.shape
    )


def _v3_plan_exchange(x, m):
    """Compare-exchange of rows r and r ^ m of every tile of ``x [N, G, 128,
    128]``, the smaller value to the lower row."""
    n, tiles = x.shape[:2]
    if m >= 8:  # rows of other vregs
        split = x.reshape(n, tiles, _V3_TILE // (2 * m), 2, m, _V3_TILE)
        lo, hi = split[:, :, :, 0], split[:, :, :, 1]
        keep = lo < hi
        out = jnp.stack([jnp.where(keep, lo, hi), jnp.where(keep, hi, lo)], axis=3)
        return out.reshape(x.shape)
    v = x.reshape(n, tiles, _V3_TILE // 8, 8, _V3_TILE)
    upper = (jax.lax.broadcasted_iota(jnp.int32, (8, _V3_TILE), 0) & m) != 0
    partner = jnp.where(upper, pltpu.roll(v, m, 3), pltpu.roll(v, 8 - m, 3))
    return jnp.where((v < partner) ^ upper, v, partner).reshape(x.shape)


def _v3_plan_index(rows, cols, tile):
    """The flat sort index of each element of layout A' (`_v3_plan_sort`)."""
    return (
        jax.lax.shift_right_logical(rows, 3)
        | (rows & 7) << 4
        | jax.lax.shift_right_logical(cols, 3) << 7
        | (cols & 7) << 11
        | tile * _V3_TILE_PAIRS
    )


def _v3_plan_sort(x, scratch):
    """Bitonic sort of every chunk of ``x [N, G, 128, 128]`` (int32), in
    layout A. It sorts in A', whose flat index (`_v3_plan_index`) keeps the
    bits a bitonic sort compares most often on vregs, not sublanes: bits 0-3
    on A's rows' vreg, 4-6 on their sublane, 7-10 on B's rows' vreg, 11-13
    on their sublane, then the tile. A run that sorts descending is held
    complemented (``~v``), so that every exchange is ascending."""
    n, tiles = x.shape[:2]
    size = tiles * _V3_TILE_PAIRS
    rows = jax.lax.broadcasted_iota(jnp.int32, (1, 1, _V3_TILE, _V3_TILE), 2)
    cols = jax.lax.broadcasted_iota(jnp.int32, (1, 1, _V3_TILE, _V3_TILE), 3)
    tile = jax.lax.broadcasted_iota(jnp.int32, (1, tiles, 1, 1), 1)
    index = _v3_plan_index(rows, cols, tile)

    def descending(k):
        """Where merge k's runs descend (no run before the first merge)."""
        if k == 1 or k >= size:
            return jnp.zeros(index.shape, bool)
        return (index & k) != 0

    def row_distance(bit):
        """A stage's row distance in its layout: vreg rows, then sublanes."""
        return 8 << bit if bit < 4 else 1 << (bit - 4)

    k = 2
    while k <= size:
        x = jnp.where(descending(k // 2) != descending(k), ~x, x)
        bit = (k // 2).bit_length() - 1
        while bit >= 14:  # between tiles
            m = 1 << (bit - 14)
            split = x.reshape(n, tiles // (2 * m), 2, m, _V3_TILE, _V3_TILE)
            lo, hi = split[:, :, 0], split[:, :, 1]
            keep = lo < hi
            x = jnp.stack([jnp.where(keep, lo, hi), jnp.where(keep, hi, lo)], 2)
            x = x.reshape(n, tiles, _V3_TILE, _V3_TILE)
            bit -= 1
        if bit >= 7:  # A's lanes: B's rows
            x = _v3_plan_transpose(x)
            while bit >= 7:
                x = _v3_plan_exchange(x, row_distance(bit - 7))
                bit -= 1
            x = _v3_plan_transpose(x)
        while bit >= 0:
            x = _v3_plan_exchange(x, row_distance(bit))
            bit -= 1
        k *= 2
    # A' -> A: rows, then (in B) A's lanes, each from (vreg, sublane) order.
    x = _v3_plan_transpose(_v3_plan_rows_in_order(x, scratch))
    return _v3_plan_transpose(_v3_plan_rows_in_order(x, scratch))


def _v3_plan_rows_in_order(x, scratch):
    """Row ``v + 16 s`` of each tile from row ``8 v + s`` (through VMEM:
    sublane-strided loads)."""
    scratch[...] = x
    return jnp.concatenate(
        [scratch[:, :, pl.ds(s, _V3_TILE // 8, stride=8), :] for s in range(8)], axis=2
    )


def _v3_limit_rows(local_limit, heads: int):
    """``local_limit [T]`` -> each token's visible slots at word ``row >>
    _V3_ROW_SHIFT`` of its first row (``t * heads``, heads a multiple of
    _V3_HEAD_ALIGN), ``[T * heads / _V3_HEAD_ALIGN]``: the tokens' own values at 8
    heads (a token's limit word is copied as is)."""
    return jnp.repeat(local_limit, heads // _V3_HEAD_ALIGN)


def _v3_dot(a, b, b_contract: int, interpret: bool, precision=None):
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


def _v3_kernel(
    # Scalar prefetch
    table_ref,  # page key -> physical page
    meta_ref,  # [N * _V3_META] (`_v3_plan`)
    # In (HBM)
    q_hbm,  # [H, N * C, D] head-major queries ([N * C, H, D] token-major)
    tokens_hbm,  # [N * _v3_padded_words] block-major token words (`_v3_plan`)
    page_keys_hbm,  # [N * (C * K + _V3_COPY_WORDS)]
    blocks_hbm,  # [N * (C * K + _V3_COPY_WORDS)] block words (`_v3_plan_blocks`)
    limit_hbm,  # [N * C * H / 8] visible slots of its own page by row
    # (`_v3_limit_rows`)
    kv_hbm,  # [pages, S / 8, 4, G * 2D] 4-bit cache
    scale_hbm,  # [pages, R, S] scales
    # Out
    out_hbm,  # [H, N * C, D] (HBM)
    lse_ref,  # [H, C] block
    # Scratch (`_v3_msa_sparse_attention_lse_pairs`'s scratch_shapes)
    *scratch,
    sm_scale: float,
    head: int,
    k_row: int,
    v_row: int,
    q_head_major: bool,
    direct: bool,
    kv_heads: int,
    num_chunks: int,
    interpret: bool,
):
    """A pair word (`_v3_plan`) is its token t times the rows a token's queries
    take in q_vmem (f32 bits of q, H / 2 rows), which also address its
    accumulator rows: with `direct` (token-major q, ``[N * C * H, D]`` here),
    the queries are copied as they are, word w = t * H / 2, and each
    accumulator keeps heads [0, H / 2) at rows w + [0, H / 2) and the others
    at rows w + (C + 1) * H / 2 + [0, H / 2); else they go through a staging
    copy into f32 rows at w = t * H (half of those rows unused), and the
    accumulators keep row w + h for head h."""
    if direct:
        # q_vmem [(C + 16) * H / 2, D] f32: token t's queries' bits at rows w
        # + [0, H / 2) (token C: zeros), until `finish` writes the outputs [H,
        # C, D] over them.
        q_vmem, out_ref, sum_ref, *rest = scratch
        q_heads = None
        out_vmem = q_vmem.bitcast(q_hbm.dtype).reshape(
            lse_ref.shape[0], -1, q_vmem.shape[1]
        )
    else:
        # q_heads [H, C, D]: the queries as copied ([C, H, D] token-major).
        q_vmem, q_heads, out_ref, sum_ref, out_vmem, *rest = scratch
    # out_ref [(C + 1) * H, D]: p @ v of each token and head; sum_ref the same
    # rows of its p summed by slot. blocks_smem: a block's first pair | its
    # page segment << _V3_PAIR_BITS. tokens_smem: the token words of _V3_AHEAD + 1
    # turns, turn k's at window k % (_V3_AHEAD + 1). kt_vmem [_V3_TURN, D, S]: a
    # turn's K^T (S == D: page slots number the head dim).
    (
        kv_ring,
        scale_ring,
        tokens_smem,
        page_keys_smem,
        limit_smem,
        blocks_smem,
        kt_vmem,
        ring_sems,
        copy_sems,
        out_sems,
        window_sems,
    ) = rest
    # Grid step chunk_id runs list chunk_id: KV head g's token chunk c (lists
    # head after head; `kv_heads` 1: the chunk itself).
    chunk_id = pl.program_id(0)

    def split(p):
        return (p // num_chunks, p % num_chunks) if kv_heads > 1 else (0, p)

    kv_head, token_chunk = split(chunk_id)
    num_heads, chunk = lse_ref.shape
    head_dim = out_vmem.shape[2]
    q_dtype = out_vmem.dtype
    half_heads = num_heads // 2
    # A token's word multiplier (its rows per accumulator part), and where
    # its second part starts.
    word_heads, second = (
        (half_heads, (chunk + 1) * half_heads) if direct else (num_heads, None)
    )
    data_rows = msa_fp4.data_rows(kv_ring.shape[2])
    page_size = data_rows * msa_fp4.TOKENS_PER_WORD
    num_pages = meta_ref[_V3_META * chunk_id + 1]
    full_turns = (meta_ref[_V3_META * chunk_id + 3] + _V3_TURN - 1) // _V3_TURN
    turns = (meta_ref[_V3_META * chunk_id + 4] + _V3_TURN - 1) // _V3_TURN

    has_next = chunk_id + 1 < pl.num_programs(0)
    # With `direct`, finish tile i's outputs [H, 128, D] take its tokens' query
    # rows (1024-row piece i: out_tiles[i * H + h] is head h), so the next
    # chunk's query piece i can be copied in once tile i's outputs are out.
    if direct:
        out_tiles = q_vmem.bitcast(q_hbm.dtype).reshape(-1, 128, q_vmem.shape[1])

    def out_copy(t0):
        """The chunk's output tokens [t0, t0 + 128) (`finish`) to HBM."""
        if direct:
            tile = t0 // 128
            return pltpu.make_async_copy(
                out_tiles.at[pl.ds(tile * num_heads, num_heads)],
                out_hbm.at[out_heads, pl.ds(token_chunk * chunk + t0, 128)],
                out_sems.at[tile],
            )
        return pltpu.make_async_copy(
            out_vmem.at[:, pl.ds(t0, 128)],
            out_hbm.at[:, pl.ds(chunk_id * chunk + t0, 128)],
            copy_sems.at[2],
        )

    out_heads = pl.ds(kv_head * num_heads, num_heads) if kv_heads > 1 else slice(None)

    def q_copy(p, t0, n):
        """List p's queries of tokens [t0, t0 + n) of its chunk (direct)."""
        g, c = split(p)
        q_rows = q_hbm.bitcast(jnp.float32)
        dst = q_vmem.at[pl.ds(t0 * half_heads, n * half_heads)]
        if kv_heads == 1:
            src = q_rows.at[pl.ds((c * chunk + t0) * half_heads, n * half_heads)]
        else:  # KV head g's query heads of each token: a strided copy
            src = q_rows.reshape(-1, kv_heads, half_heads, head_dim).at[
                pl.ds(c * chunk + t0, n), g
            ]
            dst = dst.reshape(n, half_heads, head_dim)
        return pltpu.make_async_copy(src, dst, copy_sems.at[0])

    def q_piece(c, i):
        """Query piece i (tokens [128 i, 128 i + 128)) of list c."""
        return q_copy(c, 128 * i, 128)

    def wait_outputs():
        """The previous (or this) chunk's output copies."""

        def one(i, carry):
            out_copy(0).wait()  # the source only sizes it
            return carry

        jax.lax.fori_loop(0, chunk // 128, one, 0)

    tokens_at = pl.ds(chunk_id * chunk, chunk)
    if direct:  # later chunks' pieces start in the previous chunk's `finish`
        q_copies = [q_copy(chunk_id, 0, chunk)]
    elif q_head_major:  # head by head; `transpose_queries` makes them token-major
        q_copies = [
            pltpu.make_async_copy(q_hbm.at[:, tokens_at], q_heads, copy_sems.at[0])
        ]
    else:
        q_copies = [
            pltpu.make_async_copy(q_hbm.at[tokens_at], q_heads, copy_sems.at[0])
        ]

    def start_q():
        for copy in q_copies:
            copy.start()

    if direct:
        pl.when(chunk_id == 0)(start_q)
    else:
        start_q()

    def list_copy(src, dst, i, c=chunk_id):
        if len(src.shape) == 1:  # the plan's lists, chunk after chunk
            at = pl.ds(c * dst.shape[0] + i * _V3_COPY_WORDS, _V3_COPY_WORDS)
        else:
            at = (c, pl.ds(i * _V3_COPY_WORDS, _V3_COPY_WORDS))
        return pltpu.make_async_copy(
            src.at[at],
            dst.at[pl.ds(i * _V3_COPY_WORDS, _V3_COPY_WORDS)],
            copy_sems.at[1],
        )

    def list_counts(c):
        """Chunk c's lists and their copy counts."""
        pages = meta_ref[_V3_META * c + 1]
        c_turns = (meta_ref[_V3_META * c + 4] + _V3_TURN - 1) // _V3_TURN
        out = []
        for src, dst, words in (
            (page_keys_hbm, page_keys_smem, pages),
            # the last turn's page copies _V3_AHEAD turns on (and a word past them)
            (blocks_hbm, blocks_smem, (c_turns + _V3_AHEAD) * _V3_TURN + 1),
        ):
            out.append((src, dst, (words + _V3_COPY_WORDS - 1) // _V3_COPY_WORDS))
        return out

    limit_words = chunk * word_heads // _V3_HEAD_ALIGN

    def limit_copy(c):
        """Chunk c's visible slots by row; the dummy token's word past them
        stays 0."""
        return pltpu.make_async_copy(
            limit_hbm.at[pl.ds(split(c)[1] * limit_words, limit_words)],
            limit_smem.at[pl.ds(0, limit_words)],
            copy_sems.at[3],
        )

    windows = _V3_AHEAD + 1
    padded_words = tokens_hbm.shape[0] // pl.num_programs(0)

    def window_copy(k, c=chunk_id):
        """Turn k's token words of chunk c into window k % windows."""
        slot = k % windows
        return pltpu.make_async_copy(
            tokens_hbm.at[pl.ds(c * padded_words + k * _V3_TURN_WORDS, _V3_TURN_WORDS)],
            tokens_smem.at[pl.ds(slot * _V3_TURN_WORDS, _V3_TURN_WORDS)],
            window_sems.at[slot],
        )

    def start_lists(c):
        limit_copy(c).start()
        for k in range(_V3_AHEAD):
            window_copy(k, c).start()
        for src, dst, count in list_counts(c):

            def start(i, carry, src=src, dst=dst):
                list_copy(src, dst, i, c).start()
                return carry

            jax.lax.fori_loop(0, count, start, 0)

    def zero_accumulators():
        out_ref[...] = jnp.zeros_like(out_ref)
        sum_ref[...] = jnp.zeros_like(sum_ref)

    if direct:  # later chunks': in the previous chunk's `finish`
        pl.when(chunk_id == 0)(lambda: start_lists(chunk_id))
        pl.when(chunk_id == 0)(zero_accumulators)
    else:
        start_lists(chunk_id)
        zero_accumulators()

    def wait_list(i, carry):
        list_copy(page_keys_hbm, page_keys_smem, 0).wait()  # the source only sizes it
        return carry

    jax.lax.fori_loop(0, sum(n for *_, n in list_counts(chunk_id)), wait_list, 0)
    limit_copy(chunk_id).wait()
    limit_smem[limit_words] = 0

    row_width = kv_ring.shape[-1]

    ring_mask = kv_ring.shape[0] - 1

    def page_copies(slot, phys, sem=None, pages=1):
        """`pages` pages from `phys` into ring slots from `slot`, on semaphore
        `sem` (default: the slot's)."""
        sem = slot if sem is None else sem
        return (
            pltpu.make_async_copy(
                kv_hbm.at[
                    pl.ds(phys, pages),
                    :,
                    :,
                    pl.ds((head + kv_head) * row_width, row_width),
                ],
                kv_ring.at[pl.ds(slot, pages), 0],
                ring_sems.at[0, sem],
            ),
            pltpu.make_async_copy(
                scale_hbm.at[pl.ds(phys, pages)],
                scale_ring.at[pl.ds(slot, pages), 0],
                ring_sems.at[1, sem],
            ),
        )

    # The blocks (`_v3_plan_blocks`): up to PAIR_BLOCK pairs of one page each; a
    # block word is its first pair | its page segment << _V3_PAIR_BITS.
    def last_page(k):
        """Turn k's last page segment (-1 before the first turn)."""
        j = jnp.maximum(k * _V3_TURN + _V3_TURN - 1, 0)
        return jnp.where(
            k < 0, -1, jax.lax.shift_right_arithmetic(blocks_smem[j], _V3_PAIR_BITS)
        )

    def phys_of(g):
        """Page segment g's physical page (clamped to the chunk's segments)."""
        key = page_keys_smem[jnp.clip(g, 0, jnp.maximum(num_pages - 1, 0))]
        return page_table_lib.load(table_ref, jnp.where(num_pages > 0, key, 0))

    def start_copy(j, slot, sem):
        """Block j's page into ring slot `slot` (per-block copies): a turn's
        copies count their bytes on the semaphore of the turn's first slot,
        so one wait (`wait_turn`) takes them all."""
        g = jax.lax.shift_right_arithmetic(blocks_smem[j], _V3_PAIR_BITS)
        for c in page_copies(slot, phys_of(g), sem):
            c.start()

    def wait_turn(base):
        """The _V3_TURN per-block copies into slots [base, base + _V3_TURN)."""
        for c in page_copies(base, 0, base, _V3_TURN):  # the source only sizes it
            c.wait()

    def start_pages(lo, hi):
        """Page segments (lo, hi] into their ring slots; each step looks the
        next page up while it copies its own."""

        def copy(g):
            for c in page_copies(g & ring_mask, phys_of(g)):
                c.start()

        def two(i, carry):  # two pages a step: their lookups overlap
            g = lo + 1 + 2 * i
            copy(g)
            copy(g + 1)
            return carry

        jax.lax.fori_loop(0, (hi - lo) // 2, two, 0)
        pl.when((hi - lo) % 2 == 1)(lambda: copy(hi))

    def wait_pages(lo, hi):
        def two(i, carry):
            g = lo + 1 + 2 * i
            wait_copy(g & ring_mask)
            wait_copy((g + 1) & ring_mask)
            return carry

        jax.lax.fori_loop(0, (hi - lo) // 2, two, 0)
        pl.when((hi - lo) % 2 == 1)(lambda: wait_copy(hi & ring_mask))

    for copy in q_copies:
        copy.wait()

    def transpose_queries(i, carry):
        tile = pl.ds(pl.multiple_of(i * 16, 16), 16)
        if q_head_major:
            q = pltpu.einshape("htd->thd", q_heads[:, tile])
        else:
            q = q_heads[tile]
        # f32 rows: a token's (bf16 [H, D]) is H / 2 rows at its pair word's
        # row, which addresses the accumulators too (no shift).
        q = pltpu.bitcast(q.reshape(16 * num_heads, head_dim), jnp.float32)
        first = pl.multiple_of(i * 16 * num_heads, 16 * num_heads)
        for u in range(16):
            q_vmem[pl.ds(first + u * num_heads, half_heads)] = q[
                u * half_heads : (u + 1) * half_heads
            ]
        return carry

    if not direct:
        jax.lax.fori_loop(0, chunk // 16, transpose_queries, 0)
    q_vmem[pl.ds(chunk * word_heads, half_heads)] = jnp.zeros(
        (half_heads, head_dim), jnp.float32
    )
    slot_lane = jax.lax.broadcasted_iota(jnp.int32, (num_heads, page_size), 1)
    scale = sm_scale * _V3_LOG2_E

    def half(slot, lanes):
        """K (lanes 0) or V (lanes 1) of the page in ring slot `slot`, bf16."""
        # A page row's K and V words are adjacent (1, 128) word tiles: row
        # 2r + lanes of this view is word row r's K (0) or V (1) half, so a
        # stride-2 load takes one half without sublane shuffles.
        rows = kv_ring.at[slot].bitcast(jnp.uint32).reshape(2 * data_rows, head_dim)
        words = rows[pl.ds(lanes, data_rows, stride=2), :]
        return pltpu.bitcast(words, jnp.int4).astype(jnp.bfloat16)

    def scales(slot):
        sk = scale_ring[slot, 0, pl.ds(k_row + 2 * kv_head, 1), :]
        sv = scale_ring[slot, 0, pl.ds(v_row + 2 * kv_head, 1), :]
        return jnp.where(jnp.isfinite(sk), sk, 0.0), jnp.where(
            jnp.isfinite(sv), sv, 0.0
        )

    def wait_copy(slot):
        for copy in page_copies(slot, 0):  # the source only sizes the wait
            copy.wait()

    def scores(j, r, window, slot=None):
        """Block j (turn block r, its words from `window`)'s tokens' first
        rows, raw scores and page slot (by default its page segment's)."""
        if slot is None:
            slot = (
                jax.lax.shift_right_logical(blocks_smem[j], _V3_PAIR_BITS) & ring_mask
            )
        # Rows past the block's pairs are the dummy token's (zero queries, no
        # visible slot, its own accumulator rows): no per-row mask anywhere.
        at = window + r * PAIR_BLOCK
        tokens = [
            pl.multiple_of(tokens_smem[at + b], word_heads) for b in range(PAIR_BLOCK)
        ]
        q = jnp.concatenate(
            [pltpu.bitcast(q_vmem[pl.ds(t, half_heads)], q_dtype) for t in tokens],
            axis=0,
        )
        # Row b * H + h: token b, head h. K^T goes through VMEM, transposed on
        # the XLU: the dot reading K as transposed MXU weights ran 2-5% slower.
        kt_vmem[r] = jnp.transpose(half(slot, 0))
        return _v3_dot(q, kt_vmem[r], 0, interpret), tokens, slot

    def values(raw, tokens, slot, masked):
        """A block's softmax numerators p (local blocks: masked to the slots
        each token sees) and p @ v."""
        sk, sv = scales(slot)
        s = raw * (sk * scale)  # K scales per slot: a lane
        if masked:
            s = jnp.concatenate(
                [
                    jnp.where(
                        slot_lane
                        < limit_smem[
                            jax.lax.shift_right_logical(tokens[b], _V3_ROW_SHIFT)
                        ],
                        s[b * num_heads : (b + 1) * num_heads],
                        -jnp.inf,
                    )
                    for b in range(PAIR_BLOCK)
                ],
                axis=0,
            )
        p = jnp.exp2(s)
        # p's per-slot parts of the softmax sum (summed over slots once, in
        # `finish`) go to their own accumulator before p @ v is popped, so the
        # block keeps fewer rows live (2-3% a call).
        add(sum_ref, p, tokens)
        return _v3_dot((p * sv).astype(jnp.bfloat16), half(slot, 1), 0, interpret)

    def add(ref, out, tokens):
        """A block's rows into their tokens' accumulator rows of `ref`. Every
        load before any store: a page's tokens are distinct, and the rows past
        them are the dummy token's (whose rows nothing reads)."""
        parts = [(0, 0)] if second is None else [(0, 0), (second, half_heads)]
        rows_at = [
            (pl.ds(t + at, word_heads), b * num_heads + h)
            for b, t in enumerate(tokens)
            for at, h in parts
        ]
        old = [ref[r, :] for r, _ in rows_at]
        for (r, row), acc in zip(rows_at, old):
            ref[r, :] = acc + out[row : row + word_heads]

    # A turn: _V3_TURN blocks, each scored, exponentiated, multiplied and added
    # in one step (the steps schedule as one region, so one block's matmuls
    # overlap another's vector work). A page is copied once, _V3_AHEAD turns
    # before its first block's; a turn waits for its new pages and starts the
    # copies _V3_AHEAD turns on in loops ahead of its steps, so no copy or wait
    # splits them.
    def next_window(k):
        """Wait turn k's token words, start turn k + _V3_AHEAD's; -> its window."""
        window_copy(k).wait()
        window_copy(k + _V3_AHEAD).start()
        return k % windows * _V3_TURN_WORDS

    def turn(k, carry, masked):
        first = k * _V3_TURN
        window = next_window(k)
        wait_pages(last_page(k - 1), last_page(k))
        start_pages(last_page(k + _V3_AHEAD - 1), last_page(k + _V3_AHEAD))
        for r in range(_V3_TURN):
            raw, tokens, slot = scores(first + r, r, window)
            add(out_ref, values(raw, tokens, slot, masked), tokens)
        return carry

    # Per-block copies, for chunks whose pages have few blocks each (a page's
    # copy loop step costs more than a block's share of a turn's copies): block
    # j's page goes to slot j % (_V3_AHEAD + 1) * _V3_TURN, copied _V3_AHEAD
    # turns before.
    def block_turn(k, carry, masked):
        first = k * _V3_TURN
        base = k % (_V3_AHEAD + 1) * _V3_TURN
        ahead = (k + _V3_AHEAD) % (_V3_AHEAD + 1) * _V3_TURN
        window = next_window(k)
        wait_turn(base)
        for r in range(_V3_TURN):
            start_copy(first + _V3_AHEAD * _V3_TURN + r, ahead + r, ahead)
        for r in range(_V3_TURN):
            raw, tokens, slot = scores(first + r, r, window, base + r)
            add(out_ref, values(raw, tokens, slot, masked), tokens)
        return carry

    def by_pages():
        start_pages(-1, last_page(_V3_AHEAD - 1))
        jax.lax.fori_loop(0, full_turns, functools.partial(turn, masked=False), 0)
        jax.lax.fori_loop(full_turns, turns, functools.partial(turn, masked=True), 0)

    def by_blocks():
        for j in range(_V3_AHEAD * _V3_TURN):
            start_copy(j, j, j // _V3_TURN * _V3_TURN)
        whole = functools.partial(block_turn, masked=False)
        jax.lax.fori_loop(0, full_turns, whole, 0)
        local = functools.partial(block_turn, masked=True)
        jax.lax.fori_loop(full_turns, turns, local, 0)
        for t in range(_V3_AHEAD):  # the copies started for the turns after the last
            wait_turn((turns + t) % (_V3_AHEAD + 1) * _V3_TURN)

    by_page = turns * _V3_TURN >= _V3_PAGE_COPY_MIN_BLOCKS * num_pages
    pl.when(by_page)(by_pages)
    pl.when(jnp.logical_not(by_page))(by_blocks)
    for k in range(_V3_AHEAD):  # the windows started for the turns after the last
        window_copy(turns + k).wait()

    tiny = float(jnp.finfo(jnp.float32).tiny)
    token_of_row = jax.lax.broadcasted_iota(jnp.int32, (16, num_heads, head_dim), 0)
    lane = jax.lax.broadcasted_iota(jnp.int32, (16, num_heads, head_dim), 2)

    def group(ref, t0):
        """Tokens [t0, t0 + 16)'s accumulator rows, row t * H + h."""
        at = pl.multiple_of(t0 * word_heads, 16 * word_heads)
        if second is None:
            return ref[pl.ds(at, 16 * num_heads), :]
        lo, hi = (ref[pl.ds(at + a, 16 * half_heads), :] for a in (0, second))
        shape = (16, half_heads, head_dim)
        both = jnp.concatenate([lo.reshape(shape), hi.reshape(shape)], axis=1)
        return both.reshape(16 * num_heads, head_dim)

    o = jax.lax.broadcasted_iota(jnp.int32, (128, 128), 0)
    r = jax.lax.broadcasted_iota(jnp.int32, (128, 128), 1)
    to_heads = (r == (2 * (o % 8) + (o // 8) % 2) * 8 + o // 16).astype(out_vmem.dtype)
    # out_words[h, j]: the bf16 output rows 2j (low half) and 2j + 1 of head h.
    if direct:  # [tiles * H, 64, D]: tile i's head h at row i * H + h
        out_words = q_vmem.reshape(-1, 64, head_dim)
    else:
        out_words = out_vmem.bitcast(jnp.float32)

    def zero_group(t0):
        """Tokens [t0, t0 + 16)'s accumulator rows, for the next chunk."""
        at = pl.multiple_of(t0 * word_heads, 16 * word_heads)
        zeros = jnp.zeros((16 * half_heads, head_dim), jnp.float32)
        for ref in (out_ref, sum_ref):
            for a in (0, second):
                ref[pl.ds(at + a, 16 * half_heads), :] = zeros

    # Tiles a finished tile's output copy is waited after (direct).
    lag = 2

    def next_piece(i, next_chunk):
        """Wait tile i's output copy; then the next chunk's query piece i."""
        out_copy(pl.multiple_of(i * 128, 128)).wait()
        if next_chunk:
            q_piece(chunk_id + 1, i).start()

    def finish(tile, carry, next_chunk=False):
        """128 tokens, 16 at a time."""
        lse = jnp.zeros((num_heads, head_dim), jnp.float32)
        for g in range(8):
            t0 = pl.multiple_of(tile * 128 + g * 16, 16)
            total = jnp.broadcast_to(
                jnp.sum(group(sum_ref, t0), axis=1, keepdims=True),
                (16 * num_heads, head_dim),
            )
            out = group(out_ref, t0) * (1.0 / jnp.maximum(total, tiny))
            if next_chunk:
                zero_group(t0)
            out = out.astype(out_vmem.dtype).reshape(16, num_heads // 8, 8, head_dim)
            for part in range(num_heads // 8):
                # Rows t * 8 + h -> h * 16 + (t % 2) * 8 + t // 2 of 8 heads on
                # the MXU: a one-hot product of bf16 values is exact, so each
                # f32 result holds its bf16 output in its high half; a head's
                # even tokens (low halves) and odd tokens pack into its output
                # rows' words. (A non-finite output would spread over its
                # group's lanes; the max-free bound keeps them finite.)
                moved = _v3_dot(
                    to_heads, out[:, part].reshape(128, head_dim), 0, interpret
                )
                bits = pltpu.bitcast(moved, jnp.uint32).reshape(8, 2, 8, head_dim)
                words = (bits[:, 1] & jnp.uint32(0xFFFF0000)) | (
                    jax.lax.shift_right_logical(bits[:, 0], jnp.uint32(16))
                )
                if direct:
                    out_words[
                        pl.ds(tile * num_heads + part * 8, 8), pl.ds(g * 8, 8), :
                    ] = pltpu.bitcast(words, jnp.float32)
                else:
                    out_words[
                        pl.ds(part * 8, 8), pl.ds(pl.multiple_of(t0 // 2, 8), 8), :
                    ] = pltpu.bitcast(words, jnp.float32)
            # Token g * 16 + t's sum goes to lane g * 16 + t of its head's row:
            # a sum over the tokens' row tiles, no relayout.
            lse = lse + jnp.sum(
                jnp.where(
                    token_of_row + g * 16 == lane,
                    total.reshape(16, num_heads, head_dim),
                    0.0,
                ),
                axis=0,
            )
        lse_ref[:, pl.ds(pl.multiple_of(tile * 128, 128), 128)] = jnp.log(lse)
        out_copy(pl.multiple_of(tile * 128, 128)).start()
        if direct:
            pl.when(tile >= lag)(lambda: next_piece(tile - lag, next_chunk))
        return carry

    if direct:
        tiles = chunk // 128

        def finish_all(next_chunk):
            if next_chunk:  # the turns are done with the lists
                start_lists(chunk_id + 1)
            jax.lax.fori_loop(
                0, tiles, functools.partial(finish, next_chunk=next_chunk), 0
            )
            for i in range(max(0, tiles - lag), tiles):
                next_piece(i, next_chunk)

        pl.when(has_next)(lambda: finish_all(True))
        pl.when(jnp.logical_not(has_next))(lambda: finish_all(False))
    else:  # the previous chunk's output copies ran under its blocks
        pl.when(chunk_id > 0)(wait_outputs)
        jax.lax.fori_loop(0, chunk // 128, finish, 0)
        pl.when(chunk_id == pl.num_programs(0) - 1)(wait_outputs)


def _v3_layout(q_shape, topk: int, num_keys: int, q_head_major: bool):
    """``(num_heads, num_tokens, direct, word_heads, num_chunks, chunk)`` of
    queries ``q_shape``, their heads padded to _V3_HEAD_ALIGN (`_v3_kernel`)."""
    num_heads, num_tokens = q_shape[:2] if q_head_major else q_shape[1::-1]
    num_heads += -num_heads % _V3_HEAD_ALIGN
    # A token's rows (t * H + h) of bf16 queries fill whole sublane tiles.
    direct = not q_head_major and num_heads % 16 == 0
    # A pair's word is its token times this (`_v3_kernel`).
    word_heads = num_heads // 2 if direct else num_heads
    # V3_CHUNK_TOKENS at 16 query heads; fewer tokens per step with more heads,
    # more pairs a token (the block word) or more page keys (the plan's pair
    # word, `_v3_plan`).
    most = V3_CHUNK_TOKENS * 16 // num_heads // (1 if direct else 2)
    key_bits = max(1, (num_keys - 1).bit_length())
    most = min(most, (1 << (_V3_PAIR_BITS - 1)) // topk, 1 << (30 - key_bits))
    # Chunks of a multiple of 128 tokens and of whole pair-list copies (a
    # chunk's token words, chunk * word_heads, must fit `_V3_WORD_BITS`: `_v3_plan`).
    step = 128 * _V3_COPY_WORDS // math.gcd(128 * topk, _V3_COPY_WORDS)
    num_chunks = pl.cdiv(num_tokens, max(step, most // step * step))
    chunk = pl.cdiv(pl.cdiv(num_tokens, num_chunks), step) * step
    return num_heads, num_tokens, direct, word_heads, num_chunks, chunk


def _v3_kv_heads(selected) -> int:
    """KV heads of ``selected`` (``[T, K]``: 1; ``[T, G, K]``: G)."""
    return selected.shape[1] if selected.ndim == 3 else 1


def _v3_head_shape(q_shape, kv_heads: int):
    """Token-major ``q_shape`` of one of `kv_heads` KV heads' query heads."""
    return (q_shape[0], q_shape[1] // kv_heads) + tuple(q_shape[2:])


@functools.partial(jax.jit, static_argnames=("q_head_major", "interpret"))
def plan_pairs(
    q: jax.Array,
    selected: jax.Array,
    local_page: jax.Array,
    local_limit: jax.Array,
    page_table: jax.Array,
    *,
    q_head_major: bool = False,
    interpret: bool = False,
) -> tuple[jax.Array, ...]:
    """The plan `_v3_msa_sparse_attention_lse_pairs` of these arguments runs
    (`_v3_plan` and `_v3_limit_rows`), for its ``plan``: a caller that picks the
    kernel in a conditional plans before it, so only the kernel waits for
    the branch."""
    kv_heads, topk = _v3_kv_heads(selected), selected.shape[-1]
    _, num_tokens, _, word_heads, num_chunks, chunk = _v3_layout(
        _v3_head_shape(q.shape, kv_heads), topk, page_table_lib.num_keys(page_table),
        q_head_major,
    )  # fmt: skip
    pad = num_chunks * chunk - num_tokens
    # [G, T, K]: KV head g's lists are lists [g * chunks, (g + 1) * chunks).
    selected = selected.reshape(num_tokens, kv_heads, topk).transpose(1, 0, 2)
    selected = jnp.pad(selected, ((0, 0), (0, pad), (0, 0)), constant_values=-1)
    local_page = jnp.pad(local_page, (0, pad), constant_values=-1)
    local_limit = jnp.pad(local_limit, (0, pad))
    tokens, page_keys, blocks, meta = _v3_plan(
        selected.reshape(kv_heads * num_chunks, chunk, topk),
        jnp.tile(local_page, kv_heads).reshape(kv_heads * num_chunks, chunk),
        page_table_lib.num_keys(page_table),
        word_heads,
        interpret=interpret,
    )
    limits = _v3_limit_rows(local_limit.astype(jnp.int32), word_heads)
    return tokens, page_keys, blocks, meta, limits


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
def _v3_msa_sparse_attention_lse_pairs(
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
    plan: tuple[jax.Array, ...] | None = None,
) -> tuple[jax.Array, jax.Array]:
    """`msa_attention_lse.msa_sparse_attention_lse` of a 4-bit cache with
    head-major results, page-major: ``q [T, H, D]`` (``[H, T, D]`` with
    `q_head_major`) attending cache-row KV head `head`, ``selected [T, K]``
    page keys (``-1`` padded), ``local_page`` / ``local_limit [T]`` ->
    ``(out [H, T, D], lse [H, T] f32)``. ``selected [T, G, K]`` attends G KV
    heads in one call (token-major ``q [T, G * Hg, D]``, Hg a multiple of 16):
    KV head g reads cache head ``head + g`` and scale rows ``k_scale_row + 2 g``
    / ``v_scale_row + 2 g``, its queries heads ``[g Hg, (g + 1) Hg)``, its
    outputs those rows of ``out [G * Hg, T, D]``, as G calls concatenated
    would. ``plan``: `plan_pairs` of the same arguments (default: planned
    here). Needs the max-free softmax
    (`msa_attention_lse.MAX_FREE_BF16_QUERIES`)."""
    if not msa_attention_lse.MAX_FREE_BF16_QUERIES:
        raise ValueError(
            "page-major MSA prefill attention needs the max-free softmax "
            f"({msa_attention_lse.MAX_FREE_SLOT}=1 and a score bound it accepts)"
        )
    # A token's queries are H / 2 f32 rows of bits, and `_v3_kernel.finish` packs
    # bf16 outputs from f32 bits.
    if q.dtype != jnp.bfloat16:
        raise ValueError(f"page-major MSA prefill attention: {q.dtype} queries")
    scale_cache, row0 = msa_fp4.split_scales(scale_cache)
    msa_attention.check_cache(kv_cache, scale_cache)
    kv_heads = _v3_kv_heads(selected)
    if kv_heads > 1 and (
        q_head_major or q.shape[1] % (16 * kv_heads) or k_scale_row + 1 != v_scale_row
    ):
        raise ValueError(
            f"{kv_heads} KV heads in one call: want token-major queries, 16 query "
            f"heads a KV head (not {q.shape[1]} / {kv_heads}) and scale rows (K, V) "
            "of a KV head adjacent"
        )
    if kv_heads > 1 and (head + kv_heads) * 2 * q.shape[-1] > kv_cache.shape[-1]:
        raise ValueError(
            f"KV heads [{head}, {head + kv_heads}) of a cache {kv_cache.shape[-1]} "
            f"bytes wide ({2 * q.shape[-1]} a head)"
        )
    num_heads, num_tokens, head_dim = (
        q.shape
        if q_head_major
        else _v3_head_shape(q.shape, kv_heads)[1::-1] + q.shape[2:]
    )
    if plan is None and num_tokens > MAX_CALL_TOKENS:
        parts = []
        for t0 in range(0, num_tokens, MAX_CALL_TOKENS):
            t1 = min(t0 + MAX_CALL_TOKENS, num_tokens)
            q_sl = q[:, t0:t1] if q_head_major else q[t0:t1]
            parts.append(
                _v3_msa_sparse_attention_lse_pairs(
                    q_sl,
                    kv_cache,
                    selected[t0:t1],
                    local_page[t0:t1],
                    local_limit[t0:t1],
                    page_table,
                    sm_scale=sm_scale,
                    scale_cache=msa_fp4.with_row0(scale_cache, row0),
                    head=head,
                    k_scale_row=k_scale_row,
                    v_scale_row=v_scale_row,
                    q_head_major=q_head_major,
                    interpret=interpret,
                    plan=None,
                )
            )
        return (
            jnp.concatenate([p[0] for p in parts], axis=1),
            jnp.concatenate([p[1] for p in parts], axis=1),
        )
    if num_heads % _V3_HEAD_ALIGN:  # zero query heads, dropped from the outputs
        extra = -num_heads % _V3_HEAD_ALIGN
        out, lse = _v3_msa_sparse_attention_lse_pairs(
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
            plan=plan,
        )
        return out[:num_heads], lse[:num_heads]
    topk = selected.shape[-1]
    tile_rows = 32 // q.dtype.itemsize
    _, _, direct, word_heads, num_chunks, chunk = _v3_layout(
        _v3_head_shape(q.shape, kv_heads) if not q_head_major else q.shape, topk,
        page_table_lib.num_keys(page_table), q_head_major,
    )  # fmt: skip
    lists = kv_heads * num_chunks
    if plan is None:
        plan = plan_pairs(
            q,
            selected,
            local_page,
            local_limit,
            page_table,
            q_head_major=q_head_major,
            interpret=interpret,
        )
    tokens, page_keys, blocks, meta, limits = plan
    padded_words = _v3_padded_words(chunk, topk, page_table_lib.num_keys(page_table))
    if tokens.shape != (lists * padded_words,) or meta.shape != (lists * _V3_META,):
        raise ValueError(
            f"a plan of {tokens.shape} words, {meta.shape} meta: not {lists} "
            f"lists of {chunk} tokens x top-{topk}"
        )
    pad = num_chunks * chunk - num_tokens
    q = jnp.pad(
        q, ((0, 0), (0, pad), (0, 0)) if q_head_major else ((0, pad), (0, 0), (0, 0))
    )
    _, rows_per_page, packing, _ = kv_cache.shape
    row_width = 2 * head_dim
    if msa_fp4.page_tokens(kv_cache) != head_dim:
        # p (a lane per slot) sums into D-lane rows; K^T is a [D, D] tile.
        raise ValueError(
            f"{msa_fp4.page_tokens(kv_cache)} page slots: want one per lane of "
            f"head dim {head_dim}"
        )
    if (
        page_table_lib.is_packed(page_table)
        and kv_cache.shape[0] > page_table_lib.MAX_PAGES
    ):
        raise ValueError(f"{kv_cache.shape[0]} cache pages: want at most 2^16")
    if chunk * topk > 1 << (_V3_PAIR_BITS - 1) or chunk * topk % _V3_COPY_WORDS:
        raise ValueError(
            f"{chunk} tokens x top-{topk} pairs: want at most 2^{_V3_PAIR_BITS - 1}, "
            f"in whole {_V3_COPY_WORDS}-word copies"
        )
    accumulator = pltpu.VMEM(((chunk + 1) * num_heads, head_dim), jnp.float32)
    if direct:
        q_scratch = [
            pltpu.VMEM(((chunk + tile_rows) * word_heads, head_dim), jnp.float32),
            accumulator,
            accumulator,
        ]
    else:
        q_scratch = [
            pltpu.VMEM(((chunk + 1) * num_heads, head_dim), jnp.float32),
            pltpu.VMEM(
                (num_heads, chunk, head_dim)
                if q_head_major
                else (chunk, num_heads, head_dim),
                q.dtype,
            ),
            accumulator,
            accumulator,
            pltpu.VMEM((num_heads, chunk, head_dim), q.dtype),
        ]
    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=2,
        grid=(lists,),
        in_specs=[any_spec] * 7,
        out_specs=[
            any_spec,
            pl.BlockSpec(
                (num_heads, chunk),
                lambda p, *_: (p // num_chunks, p % num_chunks),
            ),
        ],
        scratch_shapes=q_scratch
        + [
            pltpu.VMEM(
                (_V3_RING, 1, rows_per_page, packing, row_width), kv_cache.dtype
            ),
            pltpu.VMEM((_V3_RING, 1) + scale_cache.shape[1:], jnp.float32),
            pltpu.SMEM(((_V3_AHEAD + 1) * _V3_TURN_WORDS,), jnp.int32),
            pltpu.SMEM((chunk * topk + _V3_COPY_WORDS,), jnp.int32),
            pltpu.SMEM(((chunk + 1) * word_heads // _V3_HEAD_ALIGN,), jnp.int32),
            # Blocks (`_v3_plan_blocks`): a chunk's list as the plan lays it out
            # (`list_copy` steps chunks by this size).
            pltpu.SMEM((chunk * topk + _V3_COPY_WORDS,), jnp.int32),
            pltpu.VMEM((_V3_TURN, head_dim, head_dim), jnp.bfloat16),
            pltpu.SemaphoreType.DMA((2, _V3_RING)),
            pltpu.SemaphoreType.DMA((4,)),
            pltpu.SemaphoreType.DMA((chunk // 128,)),
            pltpu.SemaphoreType.DMA((_V3_AHEAD + 1,)),
        ],
    )
    out, lse = pl.pallas_call(
        functools.partial(
            _v3_kernel,
            sm_scale=sm_scale,
            head=head,
            k_row=k_scale_row + row0,
            v_row=v_scale_row + row0,
            q_head_major=q_head_major,
            direct=direct,
            kv_heads=kv_heads,
            num_chunks=num_chunks,
            interpret=interpret,
        ),
        grid_spec=grid_spec,
        out_shape=[
            jax.ShapeDtypeStruct(
                (kv_heads * num_heads, num_chunks * chunk, head_dim), q.dtype
            ),
            jax.ShapeDtypeStruct(
                (kv_heads * num_heads, num_chunks * chunk), jnp.float32
            ),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=_V3_VMEM_LIMIT_BYTES,
            disable_bounds_checks=True,
            # The turn loop is bound by its scalar slots; spreading the critical
            # nodes over the schedule ran the call 0.6-1.4% faster (same outputs).
            flags={"XLA_TPU_EVENLY_DISTRIBUTE_CRITICAL_NODES": True},
        ),
        interpret=interpret,
        name="minimax_m3_msa_prefill_pairs",
    )(
        page_table,
        meta,
        q.reshape(-1, head_dim) if direct else q,
        tokens,
        page_keys,
        blocks,
        limits,
        kv_cache,
        scale_cache,
    )
    return out[:, :num_tokens], lse[:, :num_tokens]
