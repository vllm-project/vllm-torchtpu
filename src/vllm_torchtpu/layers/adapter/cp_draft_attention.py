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
"""Sliding-window draft attention over a DCP-sharded KV cache, in XLA.

A drafter's KV cache (e.g. the DSpark draft of MiniMax-M3) is sharded over
the decode-context-parallel group with the target's block tables: vLLM's
logical block ``j`` covers the ``dcp`` global blocks of 128 tokens
``j * dcp .. j * dcp + dcp - 1`` and has page ``block_tables[seq, j]`` on
every rank. Each rank stores only its own KV head. The ``head_ranks`` ranks
of the group holding one KV head (its tensor-parallel replicas, at most
``dcp``) split its tokens: global block ``b`` lives on the head's rank
``b % head_ranks``, as the ``(b % dcp) // head_ranks``-th of the
``dcp // head_ranks`` blocks its page holds (`_page_slot`). So a K/V write
moves nothing between ranks, and attention exchanges queries and partial
outputs only within the ranks of one head; with one rank per head
(``head_ranks == 1``) nothing crosses at all.

The draft attends a short query block (its draft tokens) over a window of
cached context, so this runs without the RPA kernels (the batched RPA DCP
kernels reject sliding windows):

1. `write_kv`: each rank writes its KV head's K/V of the tokens whose block
   it holds, the other tokens are dropped.
2. `attend_cached`: each rank attends its head's query heads (gathered from
   the head's ranks) over the window's blocks it holds and returns the
   partial output and its log-sum-exp; the caller merges the head's ranks'
   partials (`dcp_comm.cp_lse_ag_out_rs`) back to its own query heads.
3. `attend_block`: the query block over its own new K/V (causal or not, as
   the layer; the block is shorter than the window), on every rank with its
   own heads; merged with step 2 by LSE.

Together they equal the RPA kernel's sliding-window attention over the full
context (``q - k < window``, plus ``q >= k`` if causal; DSpark's query block
is non-causal), with the block written to the cache.

Pages keep the RPA shape ``[pages, S, words, p, D]`` (``p`` entries per
32-bit word) and the byte size of ``dcp // head_ranks`` KV heads. Read as
``S * words`` rows of one word each, a page holds its blocks' token-heads
(a token's K and V, adjacent entries) in position order, `_halves` of them
per word.
"""

import dataclasses
import functools
import inspect
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import torch
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu import envs
from vllm_torchtpu.kernels import tight_vmem
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


_NEG_INF = float("-inf")
_MESH = pl.DeviceIdType.MESH


def _token_layout(seq_lens: jax.Array, cu_q_lens: jax.Array, num_tokens: int):
    """Per token: (sequence, global position, is-real); padding tokens get
    sequence 0 and position 0.

    Sums over a ``[sequences, tokens]`` membership mask (sequences on
    sublanes): a search plus gathers of per-sequence values by token cost
    ~50 us per 512 tokens and ~160 us per 8K on tpu7x."""
    tok = jnp.arange(num_tokens, dtype=jnp.int32)
    starts, ends = cu_q_lens[:-1, None], cu_q_lens[1:, None]
    inside = (starts <= tok[None, :]) & (tok[None, :] < ends)
    index = jnp.arange(seq_lens.shape[0], dtype=jnp.int32)[:, None]
    seq = jnp.sum(jnp.where(inside, index, 0), axis=0)
    # A token's position: its index past its sequence's end, from the length.
    shift = (seq_lens - cu_q_lens[1:])[:, None]
    pos = tok + jnp.sum(jnp.where(inside, shift, 0), axis=0)
    valid = tok < cu_q_lens[-1]
    return seq, jnp.where(valid, pos, 0), valid


def _page_slot(pos, *, page_size: int, dcp: int, head_ranks: int):
    """Global position -> (rank of its KV head's ``head_ranks`` holding it,
    token-head index in the page of its logical block)."""
    block = pos // page_size
    slot = (block % dcp) // head_ranks * page_size + pos % page_size
    return block % head_ranks, slot


def _halves(page_shape, page_blocks: int) -> int:
    """Token-heads per 32-bit word of a page (``[S, words, p, D]``) holding
    ``page_blocks`` blocks of one KV head."""
    _, words, packing, _ = page_shape
    if packing < 2:
        raise NotImplementedError("a token's K and V must share a 32-bit word")
    halves = min(packing // 2, page_blocks)
    # Every slot of a page must be one of its blocks' (the readers treat them so).
    if words * halves != page_blocks:
        raise NotImplementedError(f"{page_blocks} blocks do not fill page {page_shape}")
    return halves


def token_head_rows(key: jax.Array, value: jax.Array, halves: int, page_shape):
    """``[T, 1, D]`` K and V of one KV head -> ``[T, p / halves, D']`` half-word
    rows of pages ``[S, words, p, D']`` (K, V, zero padding)."""
    *_, packing, width = page_shape
    entries = packing // halves
    num_tokens, _, head_dim = key.shape
    # Equal values, laid out differently by XLA: stacked pairs feed
    # `write_pairs`' word views without a relayout (~300 us per 8K-token write
    # at TP8/DCP8), the concatenation keeps the one-head pages' write as fast.
    if halves == 2:
        kv = jnp.stack([key[:, 0], value[:, 0]], axis=1)
    else:
        kv = jnp.concatenate([key, value], axis=-1).reshape(num_tokens, 2, head_dim)
    return jnp.pad(kv, ((0, 0), (0, entries - 2), (0, width - head_dim)))


def _token_pages(tables: jax.Array, seq: jax.Array, col: jax.Array) -> jax.Array:
    """``tables[seq, col]`` per token. TPU_DRAFT_KV_WRITE_PAGE_IN_BOUNDS: one
    flat gather with in-bounds indices (the clamped 2-D gather lowered to 14
    fusions, 18 us at 8-40 tokens). ``seq`` is always a table row; ``col`` is
    clamped to the row, which changes no token this rank writes (a real
    token's block is inside its table row)."""
    if not envs.TPU_DRAFT_KV_WRITE_PAGE_IN_BOUNDS:
        return tables[seq, col]
    num_cols = tables.shape[1]
    flat = seq * num_cols + jnp.clip(col, 0, num_cols - 1)
    return tables.reshape(-1).at[flat].get(mode="promise_in_bounds")


def _quantize(x: jax.Array, dtype, scale: float | None) -> jax.Array:
    if scale is not None:
        x = x.astype(jnp.float32) / scale
    if jnp.issubdtype(dtype, jnp.floating) and jnp.finfo(dtype).bits == 8:
        limit = float(jnp.finfo(dtype).max)
        x = jnp.clip(x, -limit, limit)
    return x.astype(dtype)


def write_kv(
    kv_cache: jax.Array,
    key: jax.Array,
    value: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    cu_q_lens: jax.Array,
    *,
    dcp: int,
    head_ranks: int,
    rank: jax.Array,
    k_scale: float | None = None,
    v_scale: float | None = None,
    interpret: bool = False,
) -> jax.Array:
    """Write this step's K/V of this rank's KV head (``[T, 1, D]``) at the
    tokens' positions, keeping only the tokens of blocks this rank holds."""
    return _write_kv_layers(
        (kv_cache,),
        key[None],
        value[None],
        seq_lens,
        block_tables,
        cu_q_lens,
        dcp=dcp,
        head_ranks=head_ranks,
        rank=rank,
        k_scale=k_scale,
        v_scale=v_scale,
        interpret=interpret,
    )[0]


def _write_kv_layers(
    kv_caches,
    keys: jax.Array,
    values: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    cu_q_lens: jax.Array,
    *,
    dcp: int,
    head_ranks: int,
    rank: jax.Array,
    k_scale: float | None,
    v_scale: float | None,
    interpret: bool,
) -> tuple[jax.Array, ...]:
    """`write_kv` of caches of one shape (``keys [L, T, 1, D]``): the token
    layout once, and with two token-heads a word one `write_pairs` call for
    every layer."""
    from vllm_torchtpu.kernels.paged_write_runs import max_write_runs

    kv_cache = kv_caches[0]
    num_tokens = keys.shape[1]
    num_pages, page_size, words, packing, width = kv_cache.shape
    max_seqs = seq_lens.shape[0]
    tables = block_tables.reshape(max_seqs, -1)
    seq, pos, valid = _token_layout(seq_lens, cu_q_lens, num_tokens)
    holder, slot = _page_slot(pos, page_size=page_size, dcp=dcp, head_ranks=head_ranks)
    mine = valid & (holder == rank % head_ranks)
    col = pos // page_size // dcp
    page = jnp.where(mine, _token_pages(tables, seq, col), num_pages)
    halves = _halves(kv_cache.shape[1:], dcp // head_ranks)
    layer_rows = [
        token_head_rows(
            _quantize(keys[i], kv_cache.dtype, k_scale),
            _quantize(values[i], kv_cache.dtype, v_scale),
            halves,
            kv_cache.shape[1:],
        )
        for i in range(len(kv_caches))
    ]
    # A request's tokens on this rank break at each of its blocks, so into at
    # most q // page_size + 2 runs, the bound `max_write_runs` takes.
    max_runs = max_write_runs(num_tokens, max_seqs, page_size)
    if halves == 2:
        written = write_pairs(
            tuple(
                c.reshape(num_pages, page_size * words, packing, width)
                for c in kv_caches
            ),
            tuple(layer_rows),
            page,
            slot,
            max_runs=max_runs,
            interpret=interpret,
        )
        return tuple(w.reshape(kv_cache.shape) for w in written)
    return tuple(
        _write_word_rows(
            c, rows, page, slot, max_runs=max_runs, interpret=interpret
        )
        for c, rows in zip(kv_caches, layer_rows, strict=True)
    )


def _write_word_rows(kv_cache, rows, page, slot, *, max_runs, interpret):
    """One layer's rows at one token-head per word row (`write_runs`)."""
    num_tokens = rows.shape[0]
    num_pages, page_size, words, packing, width = kv_cache.shape
    # [.., 1, p, D], the page's own shape when it holds one block.
    word_rows = kv_cache.reshape(num_pages, page_size * words, 1, packing, width)
    write = write_runs if num_tokens >= _RUN_WRITE_MIN_TOKENS else write_runs_batched
    rows = rows.reshape(num_tokens, 1, packing, width)
    written = write(word_rows, rows, page, slot, max_runs=max_runs, interpret=interpret)
    return written.reshape(kv_cache.shape)


# Prefill-sized writes take one grid step per run (`write_runs`); a decode
# batch's many short runs are all issued from one step (`write_runs_batched`),
# where an XLA scatter cost ~0.12 us per token (65 us per draft layer at 512
# tokens, c64 twin j-ded092da).
_RUN_WRITE_MIN_TOKENS = 1024


def write_runs_batched(
    kv_cache: jax.Array,
    rows: jax.Array,
    pages: jax.Array,
    slots: jax.Array,
    *,
    max_runs: int,
    interpret: bool = False,
) -> jax.Array:
    """`write_runs` from a single grid step: every run's power-of-two DMA
    pieces are started back to back, then all are waited for."""
    from vllm_torchtpu.kernels.paged_write_runs import token_runs

    num_pages, page_size = kv_cache.shape[:2]
    # A run fits a page and the rows.
    longest = min(page_size, rows.shape[0])
    pieces = [1 << b for b in reversed(range(longest.bit_length()))]
    num_runs, run_page, run_lo, run_hi, run_tok0 = token_runs(
        pages.astype(jnp.int32), slots.astype(jnp.int32), num_pages, max_runs
    )

    def kernel(
        n_ref, page_ref, lo_ref, hi_ref, tok0_ref, rows_hbm, cache_in, cache_out, sem
    ):
        del cache_in

        def run_copies(r):
            count = hi_ref[r] - lo_ref[r]
            copies = []
            for size in pieces:
                off = count & ~(2 * size - 1)  # after the larger pieces
                copy = pltpu.make_async_copy(
                    rows_hbm.at[pl.ds(tok0_ref[r] + off, size)],
                    cache_out.at[page_ref[r], pl.ds(lo_ref[r] + off, size)],
                    sem.at[0],
                )
                copies.append(((count & size) != 0, copy))
            return copies

        def start(r, carry):
            for todo, copy in run_copies(r):
                pl.when(todo)(copy.start)
            return carry

        def wait(r, carry):
            for todo, copy in run_copies(r):
                pl.when(todo)(copy.wait)
            return carry

        jax.lax.fori_loop(0, n_ref[0], start, 0)
        jax.lax.fori_loop(0, n_ref[0], wait, 0)

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=5,
            grid=(1,),
            in_specs=[hbm, hbm],
            out_specs=hbm,
            scratch_shapes=[pltpu.SemaphoreType.DMA((1,))],
        ),
        out_shape=jax.ShapeDtypeStruct(kv_cache.shape, kv_cache.dtype),
        # Operand 6 = the cache (after 5 scalar-prefetch operands and the rows).
        input_output_aliases={6: 0},
        interpret=interpret,
        name="dcp_draft_write_runs_batched",
    )(num_runs[None], run_page, run_lo, run_hi, run_tok0, rows, kv_cache)


def write_runs(
    kv_cache: jax.Array,
    rows: jax.Array,
    pages: jax.Array,
    slots: jax.Array,
    *,
    max_runs: int,
    interpret: bool = False,
) -> jax.Array:
    """``kv_cache.at[pages, slots].set(rows, mode="drop")`` by DMA: one grid
    step per token run (consecutive tokens taking consecutive slots of one
    page), copying the run's rows from HBM in power-of-two pieces."""
    from vllm_torchtpu.kernels.paged_write_runs import token_runs

    num_pages, page_size = kv_cache.shape[:2]
    # A run fits a page and the rows.
    longest = min(page_size, rows.shape[0])
    pieces = [1 << b for b in reversed(range(longest.bit_length()))]
    num_runs, run_page, run_lo, run_hi, run_tok0 = token_runs(
        pages.astype(jnp.int32), slots.astype(jnp.int32), num_pages, max_runs
    )

    def kernel(
        n_ref, page_ref, lo_ref, hi_ref, tok0_ref, rows_hbm, cache_in, cache_out, sem
    ):
        del cache_in
        r = pl.program_id(0)
        count = hi_ref[r] - lo_ref[r]
        copies = []
        for i, size in enumerate(pieces):
            off = count & ~(2 * size - 1)  # after the larger pieces
            copy = pltpu.make_async_copy(
                rows_hbm.at[pl.ds(tok0_ref[r] + off, size)],
                cache_out.at[page_ref[r], pl.ds(lo_ref[r] + off, size)],
                sem.at[i],
            )
            todo = (r < n_ref[0]) & ((count & size) != 0)
            pl.when(todo)(copy.start)
            copies.append((todo, copy))
        for todo, copy in copies:
            pl.when(todo)(copy.wait)

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=5,
            grid=(max_runs,),
            in_specs=[hbm, hbm],
            out_specs=hbm,
            scratch_shapes=[pltpu.SemaphoreType.DMA((len(pieces),))],
        ),
        out_shape=jax.ShapeDtypeStruct(kv_cache.shape, kv_cache.dtype),
        # Operand 6 = the cache (after 5 scalar-prefetch operands and the rows).
        input_output_aliases={6: 0},
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
        interpret=interpret,
        name="dcp_draft_write_runs",
    )(num_runs[None], run_page, run_lo, run_hi, run_tok0, rows, kv_cache)


def write_pairs(
    caches: tuple[jax.Array, ...],
    layer_rows: tuple[jax.Array, ...],
    pages: jax.Array,
    slots: jax.Array,
    *,
    max_runs: int,
    interpret: bool = False,
) -> tuple[jax.Array, ...]:
    """Write token ``t``'s half-word ``rows[t]`` (``[p / 2, D]``) at half
    ``slots[t]`` of page ``pages[t]`` (dropped out of range; a slot must lie
    within its page, unchecked) of a cache of two-half words (``[pages, W, p,
    D]`` of 8-bit entries), by DMA from one grid step, run by run (consecutive
    tokens taking consecutive halves of one page) in whole words. Every
    layer's ``layer_rows[i]`` goes to its ``caches[i]`` (same shapes, pages
    and slots) from the one call: each phase is one loop over the runs issuing
    every layer's copies, and its waits pass on the copies' total bytes.

    A run starting at an odd half keeps its first word's first half from the
    cache (read and merged in VMEM); a run ending at an odd half fills its
    last word's second half with the next row. That half is the position after
    the run, past what its request has written: cache positions are written in
    order, so no earlier write holds data there.
    """
    from vllm_torchtpu.kernels.paged_write_runs import token_runs

    layers = len(caches)
    cache, rows = caches[0], layer_rows[0]
    num_pages, page_words, packing, width = cache.shape
    num_tokens = rows.shape[0]
    assert jax.dtypes.itemsize_bits(cache.dtype) == 8 and rows.shape[1] * 2 == packing
    assert len(layer_rows) == layers
    num_runs, run_page, run_lo, run_hi, run_tok0 = token_runs(
        pages.astype(jnp.int32), slots.astype(jnp.int32), num_pages, max_runs
    )
    # Two word views of the rows: view 0 pairs rows (2w, 2w + 1), view 1 rows
    # (2w - 1, 2w). A run's words start at row tok0 - (lo odd) in one of them.
    view_words = num_tokens // 2 + 1
    views = [
        jnp.concatenate(
            [
                jnp.pad(rows, ((0, 2 * view_words - num_tokens), (0, 0), (0, 0))),
                jnp.pad(rows, ((1, 2 * view_words - num_tokens - 1), (0, 0), (0, 0))),
            ]
        ).reshape(2 * view_words, packing, width)
        for rows in layer_rows
    ]
    first_row = run_tok0 - run_lo % 2
    # A run's words fit a page and a view.
    longest = min(page_words, view_words)
    pieces = [1 << b for b in reversed(range(longest.bit_length()))]
    run_src = (first_row % 2) * view_words + (first_row + 1) // 2

    # The writes are waited by their total: page-sized pieces, then its bits.
    chunk = 1 << (page_words.bit_length() - 1)
    rest = [1 << b for b in reversed(range(chunk.bit_length() - 1))]

    def kernel(n_ref, page_ref, lo_ref, hi_ref, src_ref, *refs):
        views_hbm = refs[:layers]
        cache_out = refs[2 * layers : 3 * layers]
        edge, sem = refs[3 * layers :]
        # One semaphore counts every copy's bytes (every layer's), so a wait
        # of N bytes passes once N bytes of the waited copies have landed. A
        # word counts the same from VMEM or HBM (both are 16 32-byte granules
        # in the compiled copies and waits).
        sem = sem.at[0]

        def run(r):
            lo = lo_ref[r]
            odd, word = lo % 2, lo // 2
            count = (hi_ref[r] + 1) // 2 - word - odd
            return page_ref[r], word, odd, src_ref[r], count

        # A run starting at an odd half: its first word, old (edge[r, i]) and
        # new (edge[r, layers + i]) for each layer i.
        def read_edges(r, num_odd):
            page, word, odd, src, _ = run(r)

            @pl.when(odd == 1)
            def _():
                for i in range(layers):
                    pltpu.make_async_copy(
                        cache_out[i].at[page, pl.ds(word, 1)],
                        edge.at[r, pl.ds(i, 1)],
                        sem,
                    ).start()
                    pltpu.make_async_copy(
                        views_hbm[i].at[pl.ds(src, 1)],
                        edge.at[r, pl.ds(layers + i, 1)],
                        sem,
                    ).start()

            return num_odd + odd

        def wait_edges(_, carry):
            pltpu.make_async_copy(
                cache_out[0].at[0, pl.ds(0, 2 * layers)], edge.at[0], sem
            ).wait()
            return carry

        num_odd = jax.lax.fori_loop(0, n_ref[0], read_edges, 0)
        jax.lax.fori_loop(0, num_odd, wait_edges, 0)
        words = edge.bitcast(jnp.uint32)
        low = jnp.uint32(0xFFFF)

        def copy_words(page, src, dst, size):
            for i in range(layers):
                pltpu.make_async_copy(
                    views_hbm[i].at[pl.ds(src, size)],
                    cache_out[i].at[page, pl.ds(dst, size)],
                    sem,
                ).start()

        def write(r, written):
            page, word, odd, src, count = run(r)

            @pl.when(odd == 1)
            def _():
                # Entries fill a word from its lowest bits: half 0 is bits 0-15.
                both = words[r]
                words[r, layers:] = (both[:layers] & low) | (both[layers:] & ~low)
                for i in range(layers):
                    pltpu.make_async_copy(
                        edge.at[r, pl.ds(layers + i, 1)],
                        cache_out[i].at[page, pl.ds(word, 1)],
                        sem,
                    ).start()

            for size in pieces:
                off = count & ~(2 * size - 1)  # after the larger pieces
                pl.when((count & size) != 0)(
                    functools.partial(
                        copy_words, page, src + odd + off, word + odd + off, size
                    )
                )
            return written + odd + count

        written = layers * jax.lax.fori_loop(0, n_ref[0], write, 0)

        def wait_words(size):
            ref = cache_out[0].at[0, pl.ds(0, size)]
            pltpu.make_async_copy(ref, ref, sem).wait()

        def wait_chunk(_, carry):
            wait_words(chunk)
            return carry

        jax.lax.fori_loop(0, written // chunk, wait_chunk, 0)
        for size in rest:
            pl.when((written & size) != 0)(functools.partial(wait_words, size))

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    shape = jax.ShapeDtypeStruct(cache.shape, cache.dtype)
    out = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=5,
            grid=(1,),
            in_specs=[hbm] * (2 * layers),
            out_specs=[hbm] * layers,
            scratch_shapes=[
                pltpu.VMEM((max_runs, 2 * layers, packing, width), cache.dtype),
                pltpu.SemaphoreType.DMA((1,)),
            ],
        ),
        out_shape=[shape] * layers,
        # Operand 5 + layers + i = cache i (after 5 scalar-prefetch operands
        # and the layers' row views).
        input_output_aliases={5 + layers + i: i for i in range(layers)},
        # Every copy is in bounds by construction (`token_runs`' pages and
        # slots); the checks cost ~13 bundles per copy, most of the call.
        compiler_params=pltpu.CompilerParams(disable_bounds_checks=True),
        interpret=interpret,
        name="dcp_draft_write_pairs",
    )(num_runs[None], run_page, run_lo, run_hi, run_src, *views, *caches)
    return tuple(out)


def _window_pages(
    seq_lens,
    block_tables,
    cu_q_lens,
    *,
    max_query_len,
    sliding_window,
    page_size,
    dcp,
    head_ranks,
    rank,
):
    """Per request: the cached length, and the pages of the window's logical
    blocks with the global block each page's first slot holds on this rank
    (``[R, L]`` each; slot ``k`` holds that block ``+ k * head_ranks``)."""
    max_seqs = seq_lens.shape[0]
    tables = block_tables.reshape(max_seqs, -1)
    q_lens = cu_q_lens[1:] - cu_q_lens[:-1]
    cache_lens = seq_lens - q_lens
    # Blocks a request's tokens can see: the window of its first query token
    # through its last cached block; this rank's are every head_ranks-th.
    window_blocks = -(-(sliding_window + max_query_len) // page_size) + 1
    num_pages = -(-window_blocks // dcp) + 1
    first = jnp.maximum(cache_lens - sliding_window + 1, 0) // page_size
    holder = rank % head_ranks
    first_page = (first + (holder - first) % head_ranks) // dcp
    logical = first_page[:, None] + jnp.arange(num_pages)[None, :]
    # tables[r, min(logical, last)] as a masked row sum: XLA's gather of these
    # few ids is a separate ~1.8 us op per call, the sum one small fusion.
    col = jnp.minimum(logical, tables.shape[1] - 1)[:, :, None]
    hit = col == jnp.arange(tables.shape[1])[None, None, :]
    pages = jnp.sum(jnp.where(hit, tables[:, None, :], 0), axis=-1, dtype=tables.dtype)
    return q_lens, cache_lens, logical * dcp + holder, pages


def attend_cached(
    q: jax.Array,
    kv_cache: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    cu_q_lens: jax.Array,
    *,
    head_ranks: int,
    max_query_len: int,
    sliding_window: int,
    sm_scale: float,
    dcp: int,
    rank: jax.Array,
    k_scale: float | None = None,
    v_scale: float | None = None,
    interpret: bool = False,
    uniform_blocks: bool = False,
    raw: bool = False,
    opt: frozenset = frozenset(),
) -> tuple[jax.Array, jax.Array]:
    """Partial attention of ``q [T, H, D]`` (every query head of this rank's
    KV head) over the cached tokens of the window held by this rank. Returns
    ``(out [T, H, D], lse [T, H] f32)``;
    ``lse`` is -inf where the rank holds none of a token's window.

    A request's query tokens are at most `max_query_len` (the draft block);
    with ``uniform_blocks`` every request has exactly that many, request
    ``r`` at rows ``r * max_query_len`` on (`_uniform_rows`).
    """
    num_tokens = q.shape[0]
    q_lens, cache_lens, blocks, pages = _window_pages(
        seq_lens,
        block_tables,
        cu_q_lens,
        max_query_len=max_query_len,
        sliding_window=sliding_window,
        page_size=kv_cache.shape[1],
        dcp=dcp,
        head_ranks=head_ranks,
        rank=rank,
    )
    out, lse = attend_pages(
        q,
        kv_cache,
        pages,
        blocks,
        cache_lens,
        q_lens,
        cu_q_lens[:-1],
        max_query_len=max_query_len,
        dcp=dcp,
        head_ranks=head_ranks,
        sliding_window=sliding_window,
        sm_scale=sm_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        interpret=interpret,
        native_lse=raw,
        opt=opt,
    )
    if raw:
        # The kernel's own layout (`attend_pages` ``native_lse``), for
        # consumers that take it as it is (`pair_lse_merge.exchange_block`).
        return out, lse
    # Back to token order.
    if uniform_blocks:
        valid = _uniform_rows(seq_lens.shape[0], max_query_len, num_tokens)
        lse_t = _pad_rows(lse.reshape(-1, lse.shape[-1]), num_tokens, _NEG_INF)
    else:
        seq, _, valid = _token_layout(seq_lens, cu_q_lens, num_tokens)
        col = jnp.clip(jnp.arange(num_tokens) - cu_q_lens[seq], 0, max_query_len - 1)
        lse_t = jnp.where(valid[:, None], lse[seq, col], _NEG_INF)
    out_t = jnp.where(valid[:, None, None], out, 0.0)
    return out_t.astype(q.dtype), lse_t


def _uniform_rows(num_reqs: int, block: int, num_tokens: int) -> jax.Array:
    """Which of ``num_tokens`` rows belong to a request when ``num_reqs``
    requests of exactly ``block`` tokens lead them (the rest is padding)."""
    assert num_reqs * block <= num_tokens, (num_reqs, block, num_tokens)
    return jnp.arange(num_tokens) < num_reqs * block


def _pad_rows(x: jax.Array, num_rows: int, value: float) -> jax.Array:
    """``x`` with rows of ``value`` appended up to ``num_rows``."""
    pad = [(0, num_rows - x.shape[0])] + [(0, 0)] * (x.ndim - 1)
    return jnp.pad(x, pad, constant_values=value)


def _valid_rows(block, cache_len, half, *, page_size, num_blocks, halves, head_ranks):
    """Word rows of ``num_blocks`` blocks of a rank (global blocks ``block +
    k * head_ranks``, ``halves`` slots a row) whose half ``half`` holds a
    cached key (position < ``cache_len``): a page's blocks, or a window's
    (`_window_pages`: a page's blocks continue its predecessor's). Positions
    grow with the slot, so the cached slots are a prefix: the full blocks,
    then at most one partial; scalar math."""
    past = cache_len - block * page_size
    step = head_ranks * page_size
    full = jnp.clip((past - page_size) // step + 1, 0, num_blocks)
    part = jnp.where(full < num_blocks, jnp.clip(past - full * step, 0, page_size), 0)
    return (full * page_size + part - half + halves - 1) // halves


# Requests per grid step of `attend_pages`: 2 measured -9% at 14 live
# requests (T=128) and -5% at 4, bit-identical; 3 regressed 4 requests.
_ATTEND_GROUP = 2
# With `pagemask`, `_ATTEND_WIDE_GROUP` per step from this many requests
# on. 3 measured -2% to -5% more than 2 at 13 to 73 (draft rows 96 to 512),
# +8% at 4, +2% at 9; 4 a further -1.4% to -4.9% at 50 to 56 with 0 to 5
# padding requests and -0.4% to -6% at 13 to 27 (+0.6% at 22 with 3).
_ATTEND_WIDE_GROUP = 4
_ATTEND_WIDE_GROUP_MIN_REQS = 12


@dataclasses.dataclass(frozen=True)
class AttendGeom:
    """`attend_pages`' static geometry and options (`attend_geom`)."""

    num_heads: int
    head_dim: int
    num_reqs: int
    num_cols: int
    q_block: int
    page_size: int
    words: int
    packing: int
    width: int
    halves: int
    cache_dtype: Any
    q_dtype: Any
    nbuf: int
    group: int
    num_steps: int
    scratch_bytes: int
    vmem_limit: int
    k_mult: float
    v_mult: float
    head_ranks: int
    sliding_window: int
    opt: frozenset

    @property
    def rows(self) -> int:
        """Query rows of a request: its block's tokens x heads."""
        return self.q_block * self.num_heads


def attend_geom(
    q_shape,
    q_dtype,
    cache_shape,
    cache_dtype,
    num_reqs: int,
    num_cols: int,
    *,
    max_query_len: int,
    dcp: int,
    head_ranks: int,
    sliding_window: int,
    sm_scale: float,
    k_scale: float | None = None,
    v_scale: float | None = None,
    opt: frozenset = frozenset(),
) -> AttendGeom:
    """`attend_pages`' geometry for queries ``q_shape [T, H, D]`` over a cache
    of ``cache_shape`` and ``num_reqs`` requests of ``num_cols`` window pages."""
    _, num_heads, head_dim = q_shape
    q_block = max_query_len
    page_size, words, packing, width = cache_shape[1:]
    halves = _halves(cache_shape[1:], dcp // head_ranks)
    page_rows = page_size * words
    rows = q_block * num_heads
    # Word rows of the window; each holds `halves` keys.
    keys = num_cols * page_rows
    nbuf = 4 if "pf4" in opt else 3 if "pf3" in opt else 2
    group = _ATTEND_GROUP
    if "pagemask" in opt and num_reqs >= _ATTEND_WIDE_GROUP_MIN_REQS:
        group = max(group, _ATTEND_WIDE_GROUP)
    group = max(min(group, num_reqs), 1)
    num_steps = -(-num_reqs // group)
    # The call reserves its VMEM limit: size it to the buffers plus each
    # request's live arrays in a step (f32 scores and probabilities, the
    # unpacked words, K and V per half), about twice what the compiler takes,
    # instead of a fixed 48 MiB; within [16, 48] MiB (the compiler's own
    # scratch at small geometries, today's limit at large ones). AOT-checked
    # at the served draft geometry (fp8 pages [128, 2, 4, 128], 6 pages, 16
    # heads x 7 tokens): a geometry needing more fails to compile, loudly.
    page_bytes = page_size * words * packing * width * jnp.dtype(cache_dtype).itemsize
    q_bytes = q_block * num_heads * head_dim * jnp.dtype(q_dtype).itemsize
    scratch = nbuf * group * (num_cols * page_bytes + q_bytes) + 2 * group * q_bytes
    live = keys * (2 * halves * rows * 4 + width * 4 + halves * head_dim * (2 + 4))
    vmem_limit = min(max(-(-(scratch + group * live) // (1 << 20)), 16), 48) * (1 << 20)
    return AttendGeom(
        num_heads=num_heads,
        head_dim=head_dim,
        num_reqs=num_reqs,
        num_cols=num_cols,
        q_block=q_block,
        page_size=page_size,
        words=words,
        packing=packing,
        width=width,
        halves=halves,
        cache_dtype=jnp.dtype(cache_dtype),
        q_dtype=jnp.dtype(q_dtype),
        nbuf=nbuf,
        group=group,
        num_steps=num_steps,
        scratch_bytes=scratch,
        vmem_limit=vmem_limit,
        k_mult=sm_scale * (1.0 if k_scale is None else k_scale),
        v_mult=1.0 if v_scale is None else v_scale,
        head_ranks=head_ranks,
        sliding_window=sliding_window,
        opt=opt,
    )


def attend_scratch(geo: AttendGeom) -> list:
    """`_attend_step`'s scratch: page and query buffers, output rows, their
    DMA semaphores."""
    slots = geo.nbuf * geo.group
    block = (geo.q_block, geo.num_heads, geo.head_dim)
    return [
        pltpu.VMEM(
            (slots, geo.num_cols, geo.page_size, geo.words, geo.packing, geo.width),
            geo.cache_dtype,
        ),
        pltpu.VMEM((slots, *block), geo.q_dtype),
        pltpu.VMEM((2 * geo.group, *block), geo.q_dtype),
        pltpu.SemaphoreType.DMA((slots,)),
        pltpu.SemaphoreType.DMA((slots,)),
        pltpu.SemaphoreType.DMA((2 * geo.group,)),
    ]


def _attend_step(
    geo: AttendGeom,
    g,
    lse_base,
    pages_ref,
    blocks_ref,
    cache_ref,
    qlen_ref,
    qstart_ref,
    q_hbm,
    kv_hbm,
    o_hbm,
    lse_ref,
    buf,
    q_buf,
    o_buf,
    sem,
    q_sem,
    o_sem,
    *,
    in_vmem: bool = False,
    phase: str = "step",
):
    """Grid step ``g`` of `attend_pages`' kernel: requests ``g * group`` on,
    their LSE rows at ``lse_ref[lse_base:]``. The served kernel runs it as its
    grid (``g = program_id``, its LSE block); `attend_in_parent` in a loop of
    another kernel. ``in_vmem``: ``q_hbm`` / ``o_hbm`` are VMEM and every
    request has ``q_block`` rows, so the step reads its query rows and writes
    its output rows in place (no row copies, ``q_buf`` / ``o_buf`` unused).
    ``phase``: "step"; "prologue" only starts step 0's fetches; "steps"
    leaves them out (a "prologue" ran)."""
    num_heads, head_dim, num_reqs, num_cols = (
        geo.num_heads,
        geo.head_dim,
        geo.num_reqs,
        geo.num_cols,
    )
    q_block, page_size, words, packing, width = (
        geo.q_block,
        geo.page_size,
        geo.words,
        geo.packing,
        geo.width,
    )
    halves, nbuf, group, num_steps = geo.halves, geo.nbuf, geo.group, geo.num_steps
    head_ranks, sliding_window, opt = geo.head_ranks, geo.sliding_window, geo.opt
    k_mult, v_mult = geo.k_mult, geo.v_mult
    page_rows = page_size * words
    rows = q_block * num_heads
    keys = num_cols * page_rows
    bits = jax.dtypes.itemsize_bits(geo.cache_dtype)
    mxu_dtype = jnp.bfloat16

    def unpack(raw, slot):
        # The narrowing conversion keeps the low bits: no mask needed.
        part = raw >> (bits * slot) if slot else raw
        return pltpu.bitcast(part.astype(jnp.dtype(f"uint{bits}")), geo.cache_dtype)

    def unpack_slots(raw):
        """Every packing slot of the words ``raw``, as the cache dtype."""
        if bits != 8 or packing != 4:
            return [unpack(raw, slot) for slot in range(packing)]
        # One 32 -> 16-bit narrowing serves two slots: the low byte of each
        # 16-bit half is one, and the same 16-bit rows seen as 32-bit words
        # shifted by 8 put the other in every half's low byte.
        slots = []
        for pair in (raw.astype(jnp.uint16), (raw >> 16).astype(jnp.uint16)):
            high = pltpu.bitcast(pltpu.bitcast(pair, jnp.uint32) >> 8, jnp.uint16)
            for b in (pair, high):
                slots.append(pltpu.bitcast(b.astype(jnp.uint8), geo.cache_dtype))
        return slots

    # pagemask: the rows holding the window's uncached keys, a suffix
    # (`cached_rows`), are masked in registers when they are within the
    # last `tail` (with a window of context: at most 2 pages and 1 row
    # at the served geometry), else first in the page buffer
    # (`mask_values`). The rows before it are a multiple of 32: 8-bit
    # tiles.
    tail = keys - max(keys - 2 * page_rows - 1, 0) // 32 * 32
    # A request whose last page holds no cached key and whose rows
    # [page_rows, bare_end) are visible to all of its q_block tokens
    # (`trim_ok`; every live request at the served geometry) attends the
    # first num_cols - 1 pages and selects only the scores outside those
    # rows: the dropped keys' probabilities are exactly 0, so the sums
    # and the PV accumulate the same terms in the same order.
    kept = keys - page_rows
    bare_end = (keys - tail) // 128 * 128
    trim = (
        "pagemask" in opt
        and num_cols > 2
        and page_rows % 128 == 0
        and page_rows < bare_end <= kept
        and q_block <= sliding_window - 1
        and "x_nobias" not in opt
    )

    def cached_rows(r):
        """Per half, the window's first rows holding cached keys."""
        return [
            _valid_rows(
                blocks_ref[r * num_cols],
                cache_ref[r],
                half,
                page_size=page_size,
                num_blocks=num_cols * words * halves,
                halves=halves,
                head_ranks=head_ranks,
            )
            for half in range(halves)
        ]

    def lane_span(lo, hi):
        # Over both halves, the least and greatest of `lane_pos` (a row's
        # position past its page's first block start) of rows [lo, hi) of
        # a page, or of the window past its first block (`_valid_rows`);
        # static.
        row = np.arange(lo, hi)[:, None] * halves + np.arange(halves)[None, :]
        off = row // page_size * head_ranks * page_size + row % page_size
        return int(off.min()), int(off.max())

    def row_cached(r, row, half_bound):
        """Whether window row ``row`` holds a cached key in every half
        (``half_bound`` 1) or in none (0): `cached_rows` are a prefix, so
        this is its last (first) half's position against the cached
        length; a few scalar ops instead of `_valid_rows`."""
        pos = blocks_ref[r * num_cols] * page_size + lane_span(row, row + 1)[half_bound]
        return pos < cache_ref[r] if half_bound else pos >= cache_ref[r]

    def tail_only(r):
        """Every row before the last `tail` holds cached keys."""
        return row_cached(r, keys - tail - 1, 1) if keys > tail else True

    def trim_ok(r):
        """With `tail_only(r)` (rows before keys - tail >= bare_end cached):
        the last page holds no cached key and the first row past the first
        page is seen by every token of a full query block."""
        cache_len = cache_ref[r]
        first_seen = cache_len - (sliding_window - 1)
        second = blocks_ref[r * num_cols + 1] * page_size + lane_span(0, 1)[0]
        ok = qlen_ref[r] == q_block
        ok &= row_cached(r, kept, 0)
        return ok & (second >= first_seen + q_block - 1)

    def trimmed(r):
        """Request ``r`` attends its first num_cols - 1 pages only."""
        return trim_ok(r) & tail_only(r) if trim else False

    # Step g attends requests g * group + j. Output rows double-buffer per
    # step (`oslot`); pages and query rows prefetch nbuf - 1 steps ahead
    # (`islot`).
    step_reqs = [g * group + j for j in range(group)]

    def islot(req):
        return req % (nbuf * group)

    def oslot(req):
        return req % (2 * group)

    def is_live(req):
        # A request with no cached tokens (a draft's padding rows, or past
        # the last request in the last step) has nothing to fetch or attend.
        return (req < num_reqs) & (cache_ref[jnp.minimum(req, num_reqs - 1)] > 0)

    def copies(req, dst):
        """The copies fetching a request's pages and query rows, as a
        tree of (condition or None, copy or subtree) pairs (`run`): one
        branch per request in the common case."""
        live = is_live(req)
        req = jnp.minimum(req, num_reqs - 1)
        pages = [
            (
                # A trimmed request's last page is never read.
                jnp.logical_not(trimmed(req)) if c == num_cols - 1 and trim else None,
                pltpu.make_async_copy(
                    kv_hbm.at[pages_ref[req * num_cols + c]],
                    buf.at[dst, c],
                    sem.at[dst],
                ),
            )
            for c in range(num_cols)
        ]
        if in_vmem:
            return [(live, pages)]
        # A full block is one copy; a shorter request copies its rows one
        # by one (rows past its tokens stay stale and are masked).
        full = qlen_ref[req] == q_block
        rows_in = row_copies(
            qlen_ref[req],
            lambda j: pltpu.make_async_copy(
                q_hbm.at[pl.ds(qstart_ref[req] + j, 1)],
                q_buf.at[dst, pl.ds(j, 1)],
                q_sem.at[dst],
            ),
        )
        block_in = pltpu.make_async_copy(
            q_hbm.at[pl.ds(qstart_ref[req], q_block)], q_buf.at[dst], q_sem.at[dst]
        )
        return [(live, pages + [(full, block_in), (jnp.logical_not(full), rows_in)])]

    def row_copies(num_rows, copy):
        """A short request's row copies ``copy(j)``, j < ``num_rows``, as a
        `run` node: a loop, so that the compiler branches around them
        rather than predicating every row's copy into the step."""

        def node(method):
            def row(j, carry):
                getattr(copy(j), method)()
                return carry

            jax.lax.fori_loop(0, num_rows, row, 0)

        return node

    def run(tree, method):
        for todo, item in tree:
            if isinstance(item, list):
                op = functools.partial(run, item, method)
            elif callable(item):
                op = functools.partial(item, method)
            else:
                op = getattr(item, method)
            if todo is None:
                op()
            else:
                pl.when(todo)(op)

    def fetch(req):
        run(copies(req, islot(req)), "start")

    def prologue():
        for req in range(min(nbuf - 1, num_steps) * group):
            fetch(req)

    assert phase in ("step", "prologue", "steps"), phase
    if phase == "prologue":
        prologue()
        return
    if phase == "step":
        pl.when(g == 0)(prologue)

    @pl.when(g + nbuf - 1 < num_steps)
    def _():
        for j in range(group):
            fetch((g + nbuf - 1) * group + j)

    def wait(req):
        run(copies(req, islot(req)), "wait")

    def wait_full(req):
        # A live, trimmed request (`copies`): one wait per semaphore, for
        # the bytes of all its copies.
        slot = islot(req)
        fetched = pl.ds(0, num_cols - 1)
        pltpu.make_async_copy(
            kv_hbm.at[fetched], buf.at[slot, fetched], sem.at[slot]
        ).wait()
        if not in_vmem:
            pltpu.make_async_copy(
                q_hbm.at[pl.ds(0, q_block)], q_buf.at[slot], q_sem.at[slot]
            ).wait()

    def rows_out(req, src):
        if in_vmem:
            return []
        valid = req < num_reqs
        req = jnp.minimum(req, num_reqs - 1)
        full = qlen_ref[req] == q_block
        block_out = pltpu.make_async_copy(
            o_buf.at[src], o_hbm.at[pl.ds(qstart_ref[req], q_block)], o_sem.at[src]
        )
        rows = row_copies(
            qlen_ref[req],
            lambda j: pltpu.make_async_copy(
                o_buf.at[src, pl.ds(j, 1)],
                o_hbm.at[pl.ds(qstart_ref[req] + j, 1)],
                o_sem.at[src],
            ),
        )
        return [(valid, [(full, block_out), (jnp.logical_not(full), rows)])]

    @pl.when(g > 1)
    def _():
        for req in step_reqs:
            run(rows_out(req - 2 * group, oslot(req)), "wait")

    def put_rows(req, out):
        """Request ``req``'s output rows: into its slot of ``o_buf`` (copied
        out by `rows_out`), or in place."""
        if not in_vmem:
            o_buf[oslot(req)] = out.astype(o_buf.dtype)
            return

        # A step past the last request has no rows.
        @pl.when(req < num_reqs)
        def _():
            start = qstart_ref[jnp.minimum(req, num_reqs - 1)]
            o_hbm[pl.ds(start, q_block)] = out.astype(o_hbm.dtype)

    # Per half, a page row's position past its page's first block start
    # (`page_key_positions`): the same for every page.
    page_lane = jax.lax.broadcasted_iota(jnp.int32, (1, page_rows), 1)

    def mask_values(j):
        """Zeroes the value entries of the uncached keys of request ``j``
        in its page buffer, unless they are all in the last rows."""
        r = step_reqs[j]
        cached = cached_rows(r)

        def page(c, carry):
            words_ref = buf.at[islot(r), c].bitcast(jnp.uint32)
            words_ref = words_ref.reshape(page_rows, width)
            row = jax.lax.broadcasted_iota(jnp.int32, (page_rows, 1), 0)
            row = row + c * page_rows
            for half, count in enumerate(cached):
                value_bits = ((1 << bits) - 1) << (bits * (2 * half + 1))
                keep = jnp.where(
                    row < count,
                    jnp.uint32(0xFFFFFFFF),
                    jnp.uint32(0xFFFFFFFF ^ value_bits),
                )
                words_ref[...] = words_ref[...] & keep
            return carry

        # A loop, so that the compiler branches around it rather than
        # predicating it into the attention.
        @pl.when(jnp.logical_not(tail_only(r)))
        def _():
            jax.lax.fori_loop(0, num_cols, page, 0)

    lane_pos = [
        (page_lane * halves + half) // page_size * head_ranks * page_size
        + (page_lane * halves + half) % page_size
        for half in range(halves)
    ]

    def attend(j, trimmed=False):
        for _ in attend_phases(j, trimmed):
            pass

    def attend_phases(j, trimmed=False):
        """`attend` as a generator: the scores, then (after its one yield)
        the softmax and the PV, so that a step attending its requests in
        one block issues every QK^T before the first PV."""
        r = step_reqs[j]
        cache_len = cache_ref[r]
        n_keys = kept if trimmed else keys
        n_cols = num_cols - 1 if trimmed else num_cols
        col = jax.lax.broadcasted_iota(jnp.int32, (1, keys), 1)
        row_k = jax.lax.broadcasted_iota(jnp.int32, (keys, 1), 0)
        q_tok = jax.lax.broadcasted_iota(jnp.int32, (rows, 1), 0) // num_heads
        # [L * S * words, width] u32: one word row each, `packing` entries
        # (token-head h's K and V at 2h, 2h + 1), lowest bits first.
        kv_u32 = buf.at[islot(r)].bitcast(jnp.uint32).reshape(keys, width)[:n_keys]
        # [Q, H, D] -> [Q * H, D]: row q * H + h is token q, head h.
        qv = q_hbm[pl.ds(qstart_ref[r], q_block)] if in_vmem else q_buf[islot(r)]
        qv = qv.reshape(rows, head_dim).astype(mxu_dtype)

        def key_positions(index, half):
            """Global position of half `half` of each word row ``index``."""
            pos = jnp.zeros(index.shape, jnp.int32)
            for c in range(num_cols):
                token_head = (index - c * page_rows) * halves + half
                block = (
                    blocks_ref[r * num_cols + c] + token_head // page_size * head_ranks
                )
                pos = jnp.where(
                    index // page_rows == c,
                    block * page_size + token_head % page_size,
                    pos,
                )
            return pos

        def page_key_positions(half, base):
            """`key_positions` of ``col`` minus ``base``, built one page
            (``page_rows`` lanes) at a time from `lane_pos`."""
            parts = [
                lane_pos[half] + (blocks_ref[r * num_cols + c] * page_size - base)
                for c in range(n_cols)
            ]
            return jnp.concatenate(parts, axis=1) if n_cols > 1 else parts[0]

        # Token t sees positions p with cache_len + t - (window - 1) <= p
        # < cache_len (none past q_len): with d = p - first_seen,
        # t <= d < window - 1. The column bound folds into d (-1 past it)
        # and the rows that see nothing into t (window - 1), so the
        # [rows, keys] mask is one compare.
        first_seen = cache_len - (sliding_window - 1)
        sees = (q_tok < qlen_ref[r]) & (q_tok < sliding_window - 1)
        tok_bound = jnp.where(sees, q_tok, sliding_window - 1)

        def visible_keys(d):
            d = jnp.where(d < sliding_window - 1, d, -1)
            return d >= tok_bound

        scores, values = [], []
        slots = unpack_slots(kv_u32)
        for half in range(halves):
            if "pagemask" in opt:
                d = page_key_positions(half, first_seen)
            else:
                d = key_positions(col, half) - first_seen
            visible = visible_keys(d)
            if "x_nobias" in opt:
                visible = True
            k = slots[2 * half][:, :head_dim].astype(mxu_dtype)
            v = slots[2 * half + 1][:, :head_dim]
            if "x_novmask" in opt:
                values.append(v.astype(jnp.float32))
            elif "pagemask" in opt:
                # The rows before the tail as bf16 then f32, so the
                # compiler takes them to the MXU as they are; the tail's
                # select folds into its masked weight push.
                row = jax.lax.broadcasted_iota(jnp.int32, (n_keys - keys + tail, 1), 0)
                row = row + (keys - tail)
                last = v[keys - tail :].astype(jnp.float32)
                last = jnp.where(row < cached_rows(r)[half], last, 0.0)
                if tail < keys:
                    head = v[: keys - tail].astype(mxu_dtype).astype(jnp.float32)
                    last = jnp.concatenate([head, last])
                values.append(last)
            else:
                v = v.astype(jnp.float32)
                values.append(jnp.where(key_positions(row_k, half) < cache_len, v, 0.0))
            s = jax.lax.dot_general(
                qv, k, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
            )
            # A select, so a masked key's score (garbage, NaN included)
            # never reaches the softmax.
            if trimmed:
                s = s * k_mult
                a, b = page_rows, bare_end
                scores.append(
                    jnp.concatenate(
                        [
                            jnp.where(visible[:, :a], s[:, :a], _NEG_INF),
                            s[:, a:b],
                            jnp.where(visible[:, b:], s[:, b:], _NEG_INF),
                        ],
                        axis=1,
                    )
                )
            else:
                scores.append(jnp.where(visible, s * k_mult, _NEG_INF))
        yield
        m = functools.reduce(
            jnp.maximum, [jnp.max(s, axis=-1, keepdims=True) for s in scores]
        )
        m_safe = jnp.where(m > _NEG_INF, m, 0.0)
        probs = [jnp.exp(s - m_safe) for s in scores]
        denom = functools.reduce(
            jnp.add, [jnp.sum(p, axis=-1, keepdims=True) for p in probs]
        )
        safe = jnp.where(denom > 0, denom, 1.0)
        out = functools.reduce(
            jnp.add,
            [
                jnp.dot(
                    p.astype(jnp.bfloat16),
                    v.astype(jnp.bfloat16),
                    preferred_element_type=jnp.float32,
                )
                if "x_bf16pv" in opt
                else jnp.dot(p, v, preferred_element_type=jnp.float32)
                for p, v in zip(probs, values)
            ],
        )
        out = out * (v_mult / safe)
        out = out.reshape(q_block, num_heads, head_dim)
        put_rows(r, out)
        lse = jnp.where(denom > 0, m_safe + jnp.log(safe), _NEG_INF)
        # Moves the [rows, 1] column to a [1, rows] row (sublanes to lanes).
        diag = jax.lax.broadcasted_iota(
            jnp.int32, (rows, rows), 0
        ) == jax.lax.broadcasted_iota(jnp.int32, (rows, rows), 1)
        if "x_nodiag" in opt:
            lse_ref[lse_base + j] = jnp.zeros(lse_ref.shape[1:], lse_ref.dtype)
        else:
            lse_ref[lse_base + j] = jnp.sum(
                jnp.where(diag, lse, 0.0), axis=0, keepdims=True
            )

    def no_attend(j):
        put_rows(step_reqs[j], jnp.zeros(o_buf.shape[1:], o_buf.dtype))

    work = no_attend if "x_noattend" in opt else attend

    live = [is_live(req) for req in step_reqs]
    # With every request of the step live, their attentions share one
    # block, so one request's vector work fills the other's MXU waits;
    # the first step too (its wait for all of its pages measured cheaper
    # than attending them one by one).
    every = functools.reduce(jnp.logical_and, live)
    if "pagemask" in opt:
        # ... and their uncached keys within the last rows.
        for req in step_reqs:
            every = every & tail_only(jnp.minimum(req, num_reqs - 1))
            if trim:
                every = every & trim_ok(jnp.minimum(req, num_reqs - 1))

    def idle(j):
        put_rows(step_reqs[j], jnp.zeros(o_buf.shape[1:], o_buf.dtype))
        lse_ref[lse_base + j] = jnp.full(lse_ref.shape[1:], _NEG_INF, lse_ref.dtype)

    def attend_live(j):
        if "pagemask" in opt:
            mask_values(j)
        if work is attend and trim:
            ok = trimmed(step_reqs[j])
            pl.when(ok)(functools.partial(attend, j, trimmed=True))
            pl.when(jnp.logical_not(ok))(functools.partial(attend, j))
        else:
            work(j)

    @pl.when(every)
    def _():
        for req in step_reqs:
            # trim_ok: every request is live with a full query block.
            (wait_full if trim else wait)(req)
        if work is attend and trim:
            # Each request's PV waits for its scores' max; the other
            # requests' QK^T fill the MXUs meanwhile.
            phases = [attend_phases(j, trimmed=True) for j in range(group)]
            for p in phases:
                next(p)
            for p in phases:
                next(p, None)
        else:
            for j in range(group):
                work(j)

    @pl.when(jnp.logical_not(every))
    def _():
        for j, req in enumerate(step_reqs):
            wait(req)
            if group > 1 or "pagemask" in opt:
                pl.when(live[j])(functools.partial(attend_live, j))
            pl.when(jnp.logical_not(live[j]))(functools.partial(idle, j))

    # The rows go out while the next steps compute; a slot's copies are
    # waited for before it is refilled, the last two steps' at the end.
    for req in step_reqs:
        run(rows_out(req, oslot(req)), "start")

    @pl.when(g + 1 == num_steps)
    def _():
        @pl.when(g > 0)
        def _():
            for req in step_reqs:
                run(rows_out(req - group, oslot(req - group)), "wait")

        for req in step_reqs:
            run(rows_out(req, oslot(req)), "wait")


def attend_in_parent(
    geo: AttendGeom,
    scalars,
    q_ref,
    kv_hbm,
    o_ref,
    lse_ref,
    scratch,
    *,
    in_vmem: bool = False,
    phase: str = "step",
):
    """`attend_pages` inside another kernel: its grid steps as a loop. The
    five ``scalars`` refs as `attend_pages` takes them (SMEM); ``q_ref`` /
    ``o_ref [T, H, D]`` and ``lse_ref`` f32 ``[num_steps * group, 1, Q * H]``
    (request r's LSEs at row r, `attend_pages` ``native_lse``) may be VMEM;
    ``scratch`` = `attend_scratch`. The same arithmetic per request.
    ``in_vmem`` / ``phase`` as `_attend_step`: "prologue" starts the first
    fetches (so they fly while the caller does other work), "steps" the
    loop after it."""
    args = (*scalars, q_ref, kv_hbm, o_ref, lse_ref, *scratch)
    if phase == "prologue":
        _attend_step(geo, 0, 0, *args, in_vmem=in_vmem, phase=phase)
        return

    def step(g, carry):
        _attend_step(geo, g, g * geo.group, *args, in_vmem=in_vmem, phase=phase)
        return carry

    jax.lax.fori_loop(0, geo.num_steps, step, 0)


def attend_pages(
    q: jax.Array,
    kv_cache: jax.Array,
    pages: jax.Array,
    blocks: jax.Array,
    cache_lens: jax.Array,
    q_lens: jax.Array,
    q_starts: jax.Array,
    *,
    max_query_len: int,
    dcp: int,
    head_ranks: int,
    sliding_window: int,
    sm_scale: float,
    k_scale: float | None = None,
    v_scale: float | None = None,
    interpret: bool = False,
    native_lse: bool = False,
    opt: frozenset = frozenset(),
) -> tuple[jax.Array, jax.Array]:
    """Each request's query tokens (``q [T, H, D]`` rows ``q_starts[r]`` on,
    ``q_lens[r]`` of at most ``max_query_len``) over its window pages
    ``pages [R, L]`` (first slots' global blocks ``blocks [R, L]``,
    `_window_pages`), read straight from the paged cache: one grid step per
    `_ATTEND_GROUP` requests DMAs their L pages and query rows into VMEM (the
    next steps' while this one computes), attends every query head to the
    pages' token-heads and DMAs the output rows back. A step whose requests
    are all live attends them in one block, so the compiler interleaves one
    request's vector work with the other's MXU and EUP latency; each
    request's arithmetic is the same as alone. Returns
    ``(out [T, H, D] in q's dtype, lse [R, Q, H] f32)``; rows of ``out`` no request
    owns are undefined.

    Replaces a page gather to HBM plus XLA attention over the gathered,
    re-laid-out and f32-converted window (~0.35 us per page of grid overhead
    and several full-window copies per request and layer).

    ``opt`` (TPU_DRAFT_ATTEND_OPT, `attend_opt`), bit-identical outputs:
    ``pagemask`` builds the key positions page by page and masks the values
    of the uncached keys in the window's last rows only: its positions grow
    with its rows, so its cached keys are a prefix of its rows of a scalar
    length (`_valid_rows`), which past a window of context ends in those
    rows (a request whose uncached keys start earlier has its values zeroed
    in the page buffer first); from `_ATTEND_WIDE_GROUP_MIN_REQS` requests
    on, `_ATTEND_WIDE_GROUP` per step; a request whose last page is uncached
    skips it and masks the scores of its first page and last rows only
    (`trim_ok`). ``pf3`` / ``pf4``
    fetch the pages and query rows two / three grid steps ahead (three / four
    buffers per request of a step) instead of one. Options starting
    with ``x_`` drop work for microbench attribution only (wrong results).
    """
    num_tokens, num_heads, head_dim = q.shape
    num_reqs, num_cols = pages.shape
    geo = attend_geom(
        q.shape,
        q.dtype,
        kv_cache.shape,
        kv_cache.dtype,
        num_reqs,
        num_cols,
        max_query_len=max_query_len,
        dcp=dcp,
        head_ranks=head_ranks,
        sliding_window=sliding_window,
        sm_scale=sm_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        opt=opt,
    )
    group, rows = geo.group, geo.rows

    # The served operand names (they name the call's HLO operands).
    def kernel(
        pages_ref,
        blocks_ref,
        cache_ref,
        qlen_ref,
        qstart_ref,
        q_hbm,
        kv_hbm,
        o_hbm,
        lse_ref,
        buf,
        q_buf,
        o_buf,
        sem,
        q_sem,
        o_sem,
    ):
        _attend_step(
            geo,
            pl.program_id(0),
            0,
            pages_ref,
            blocks_ref,
            cache_ref,
            qlen_ref,
            qstart_ref,
            q_hbm,
            kv_hbm,
            o_hbm,
            lse_ref,
            buf,
            q_buf,
            o_buf,
            sem,
            q_sem,
            o_sem,
        )

    out, lse = tight_vmem.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=5,
            grid=(geo.num_steps,),
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=[
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec((group, 1, rows), lambda g, *_: (g, 0, 0)),
            ],
            scratch_shapes=attend_scratch(geo),
        ),
        out_shape=[
            jax.ShapeDtypeStruct((num_tokens, num_heads, head_dim), q.dtype),
            jax.ShapeDtypeStruct((num_reqs, 1, rows), jnp.float32),
        ],
        # The next steps' pages are fetched in the current step.
        # No DMA bounds or semaphore checks (~30% of the kernel's bundles):
        # the page ids must come from the block tables and the query/output
        # row ranges from a well-formed cu_q_lens, which the kernel trusts.
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=geo.vmem_limit,
            disable_bounds_checks=True,
            disable_semaphore_checks=True,
        ),
        interpret=interpret,
        name="dcp_draft_attend_pages",
    )(
        pages.reshape(-1).astype(jnp.int32),
        blocks.reshape(-1).astype(jnp.int32),
        cache_lens.astype(jnp.int32),
        q_lens.astype(jnp.int32),
        q_starts.astype(jnp.int32),
        q,
        kv_cache,
    )
    if native_lse:
        # [R, 1, Q * H] as the kernel writes it (request r's rows lane-major):
        # the reshape below is a relayout XLA runs as its own op.
        return out, lse
    return out, lse.reshape(num_reqs, geo.q_block, num_heads)


def _attend_merge_vmem(geo: AttendGeom, num_tokens: int) -> int:
    """`attend_merge_block`'s VMEM limit: kept small, because XLA prefetches
    the draft o_proj weight (12 MiB a rank) across the call only while VMEM
    is left for it (served at 40 MiB, the o_proj read it from HBM at most
    buckets: +4.6 us a layer). The attention's page and query buffers, 84 KiB
    a row for the merge (its f32 [T, 2H, D] temporaries and the [T, 2H, 1]
    LSE columns, at 16 heads of 128) and 2 MiB, fitted to the smallest
    compiling limits at the served geometry (deviceless tpu7x, 16 to 320
    rows: 8 to 33 MiB), then 2 MiB over."""
    per_row = 84 * geo.num_heads * geo.head_dim * 4 // (16 * 128 * 4) << 10
    return geo.scratch_bytes + num_tokens * per_row + (4 << 20)


def attend_merge_block(
    q: jax.Array,
    kv_cache: jax.Array,
    pages: jax.Array,
    blocks: jax.Array,
    cache_lens: jax.Array,
    q_lens: jax.Array,
    q_starts: jax.Array,
    meta: jax.Array,
    key: jax.Array,
    value: jax.Array,
    *,
    max_query_len: int,
    dcp: int,
    head_ranks: int,
    sliding_window: int,
    sm_scale: float,
    causal: bool,
    k_scale: float | None = None,
    v_scale: float | None = None,
    cache_dtype=None,
    q_all: jax.Array | None = None,
    vmem_limit_bytes: int | None = None,
    interpret: Any = False,
    opt: frozenset = frozenset(),
) -> jax.Array:
    """The head pair's query all-gather, `attend_pages` (``native_lse``) and
    `pair_lse_merge.exchange_block` as one kernel (TPU_DRAFT_ATTEND_MERGE):
    the gathered queries, the partials and their LSEs stay in VMEM between
    them, and one call boundary and the XLA all-gather go. Call under
    shard_map.

    ``q [T, H, D]`` this rank's heads, gathered with the peer's into ``[T, 2H,
    D]`` by head-group rank (``meta = (peer, rank)``), as `forward_with_dcp`'s
    all-gather; given ``q_all`` (the gathered queries) there is no gather.
    The window (``pages`` ... ``q_starts``) as `attend_pages` takes it, the
    block's ``key`` / ``value [T, 1, D]`` as `exchange_block`. Returns this
    rank's heads ``[T, H, D]``, bit-identical to the separate ops."""
    from vllm_torchtpu.kernels.collectives import pair_lse_merge

    num_tokens, heads, head_dim = q.shape
    all_shape = (num_tokens, 2 * heads, head_dim)
    num_reqs, num_cols = pages.shape
    geo = attend_geom(
        all_shape,
        q.dtype,
        kv_cache.shape,
        kv_cache.dtype,
        num_reqs,
        num_cols,
        max_query_len=max_query_len,
        dcp=dcp,
        head_ranks=head_ranks,
        sliding_window=sliding_window,
        sm_scale=sm_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        opt=opt,
    )
    # The call's entry barrier below meets the peer: the merge needs no round
    # of its own.
    merge = pair_lse_merge.block_parts(
        all_shape,
        q.dtype,
        num_reqs,
        max_query_len,
        sm_scale,
        causal,
        k_scale,
        v_scale,
        cache_dtype,
        barrier=False,
        send_rows=True,
    )
    att_scratch = attend_scratch(geo)
    gather = q_all is None

    def kernel(*refs):
        scalars, meta_ref = refs[:5], refs[5]
        q_ref, kv_hbm, k_ref, v_ref = refs[6:10]
        rest = refs[10:]
        if not gather:
            qall_in, rest = rest[0], rest[1:]
        o_ref, out_v, lse_v, qall_v, sem = rest[:5]
        scratch = rest[5:]
        peer, rank = meta_ref[0], meta_ref[1]
        # The first pages fly while the queries cross (in_vmem copies no
        # query rows).
        attend_in_parent(
            geo,
            scalars,
            qall_v if gather else qall_in,
            kv_hbm,
            out_v,
            lse_v,
            scratch[: len(att_scratch)],
            in_vmem=True,
            phase="prologue",
        )
        # The peer is in this call: its scratch is live for the remote copies.
        barrier = pltpu.get_barrier_semaphore()
        pl.semaphore_signal(barrier, inc=1, device_id=(peer,), device_id_type=_MESH)
        pl.semaphore_wait(barrier, 1)
        if gather:
            # This rank's heads at its head-group rank's place, here and in
            # the peer's buffer.
            mine = qall_v.at[:, pl.ds(rank * heads, heads), :]
            remote = pltpu.make_async_remote_copy(
                q_ref,
                mine,
                sem.at[0],
                sem.at[1],
                device_id=(peer,),
                device_id_type=_MESH,
            )
            remote.start()
            local = pltpu.make_async_copy(q_ref, mine, sem.at[2])
            local.start()
            local.wait()
            remote.wait_recv()
            qall_in = qall_v
        attend_in_parent(
            geo,
            scalars,
            qall_in,
            kv_hbm,
            out_v,
            lse_v,
            scratch[: len(att_scratch)],
            in_vmem=True,
            phase="steps",
        )
        if gather:
            remote.wait_send()
        merge.kern(
            meta_ref,
            out_v,
            lse_v,
            q_ref,
            k_ref,
            v_ref,
            o_ref,
            *scratch[len(att_scratch) :],
        )

    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    operands = [
        q,
        kv_cache,
        key.reshape(num_tokens, head_dim),
        value.reshape(num_tokens, head_dim),
    ]
    if not gather:
        operands.append(q_all)
    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=6,
            in_specs=[vmem, hbm, vmem, vmem] + ([] if gather else [vmem]),
            out_specs=vmem,
            scratch_shapes=[
                pltpu.VMEM(all_shape, q.dtype),
                pltpu.VMEM((geo.num_steps * geo.group, 1, geo.rows), jnp.float32),
                pltpu.VMEM(all_shape if gather else (8, 128), q.dtype),
                pltpu.SemaphoreType.DMA((3,)),
                *att_scratch,
                *merge.scratch,
            ],
        ),
        out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
        # As `attend_pages`: page ids and row ranges are trusted.
        compiler_params=pltpu.CompilerParams(
            collective_id=pair_lse_merge.COLLECTIVE_ID,
            vmem_limit_bytes=(
                _attend_merge_vmem(geo, num_tokens)
                if vmem_limit_bytes is None
                else vmem_limit_bytes
            ),
            disable_bounds_checks=True,
            disable_semaphore_checks=True,
        ),
        interpret=interpret,
        name=f"dcp_draft_attend_merge-t_{num_tokens}-h_{2 * heads}-d_{head_dim}",
    )(
        pages.reshape(-1).astype(jnp.int32),
        blocks.reshape(-1).astype(jnp.int32),
        cache_lens.astype(jnp.int32),
        q_lens.astype(jnp.int32),
        q_starts.astype(jnp.int32),
        meta.reshape(2).astype(jnp.int32),
        *operands,
    )


def attend_merge(
    q: jax.Array,
    kv_cache: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    cu_q_lens: jax.Array,
    meta: jax.Array,
    key: jax.Array,
    value: jax.Array,
    *,
    head_ranks: int,
    max_query_len: int,
    sliding_window: int,
    sm_scale: float,
    dcp: int,
    rank: jax.Array,
    causal: bool,
    k_scale: float | None = None,
    v_scale: float | None = None,
    cache_dtype=None,
    q_all: jax.Array | None = None,
    opt: frozenset = frozenset(),
    **kwargs,
) -> jax.Array:
    """`attend_merge_block` over the window `attend_cached` attends (its
    window scalars, the same XLA ops); ``kwargs`` go to the kernel."""
    q_lens, cache_lens, blocks, pages = _window_pages(
        seq_lens,
        block_tables,
        cu_q_lens,
        max_query_len=max_query_len,
        sliding_window=sliding_window,
        page_size=kv_cache.shape[1],
        dcp=dcp,
        head_ranks=head_ranks,
        rank=rank,
    )
    return attend_merge_block(
        q,
        kv_cache,
        pages,
        blocks,
        cache_lens,
        q_lens,
        cu_q_lens[:-1],
        meta,
        key,
        value,
        max_query_len=max_query_len,
        dcp=dcp,
        head_ranks=head_ranks,
        sliding_window=sliding_window,
        sm_scale=sm_scale,
        causal=causal,
        k_scale=k_scale,
        v_scale=v_scale,
        cache_dtype=cache_dtype,
        q_all=q_all,
        opt=opt,
        **kwargs,
    )


def attend_cached_reference(
    q: jax.Array,
    kv_cache: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    cu_q_lens: jax.Array,
    *,
    head_ranks: int,
    max_query_len: int,
    sliding_window: int,
    sm_scale: float,
    dcp: int,
    rank: jax.Array,
    k_scale: float | None = None,
    v_scale: float | None = None,
) -> tuple[jax.Array, jax.Array]:
    """`attend_cached` in XLA over gathered pages (the kernel's reference)."""
    num_tokens, num_heads, head_dim = q.shape
    page_size, words, packing, width = kv_cache.shape[1:]
    max_seqs = seq_lens.shape[0]
    q_lens, cache_lens, blocks, pages = _window_pages(
        seq_lens,
        block_tables,
        cu_q_lens,
        max_query_len=max_query_len,
        sliding_window=sliding_window,
        page_size=page_size,
        dcp=dcp,
        head_ranks=head_ranks,
        rank=rank,
    )
    halves = _halves(kv_cache.shape[1:], dcp // head_ranks)
    # [R, L, token-head, entries, D]: a page's token-heads in slot order.
    kv = kv_cache[pages].reshape(
        max_seqs, pages.shape[1], page_size * words * halves, packing // halves, width
    )
    k = kv[..., 0, :head_dim].reshape(max_seqs, -1, head_dim).astype(jnp.float32)
    v = kv[..., 1, :head_dim].reshape(max_seqs, -1, head_dim).astype(jnp.float32)
    if k_scale is not None:
        k = k * k_scale
    if v_scale is not None:
        v = v * v_scale
    token_head = jnp.arange(page_size * words * halves)
    block = blocks[:, :, None] + token_head // page_size * head_ranks
    k_pos = (block * page_size + token_head % page_size).reshape(max_seqs, -1)

    # Query tokens padded per request: [R, Q].
    slot = jnp.arange(max_query_len)
    tok = cu_q_lens[:-1, None] + slot[None, :]
    tok_valid = slot[None, :] < q_lens[:, None]
    q_pos = cache_lens[:, None] + slot[None, :]
    qr = q[jnp.minimum(tok, num_tokens - 1)].astype(jnp.float32)  # [R, Q, H, D]
    s = jnp.einsum("rqhd,rkd->rqhk", qr, k) * sm_scale
    visible = (
        (k_pos[:, None, :] < cache_lens[:, None, None])
        & (q_pos[:, :, None] - k_pos[:, None, :] < sliding_window)
        & tok_valid[:, :, None]
    )  # [R, Q, K]
    s = jnp.where(visible[:, :, None, :], s, _NEG_INF)
    m = jnp.max(s, axis=-1, keepdims=True)
    m_safe = jnp.where(jnp.isfinite(m), m, 0.0)
    p = jnp.exp(s - m_safe)
    l = jnp.sum(p, axis=-1, keepdims=True)
    out = jnp.einsum("rqhk,rkd->rqhd", p, v) / jnp.where(l > 0, l, 1.0)
    lse = jnp.where(l > 0, m_safe + jnp.log(jnp.where(l > 0, l, 1.0)), _NEG_INF)[..., 0]
    # Back to token order.
    seq, _, valid = _token_layout(seq_lens, cu_q_lens, num_tokens)
    col = jnp.arange(num_tokens) - cu_q_lens[seq]
    col = jnp.clip(col, 0, max_query_len - 1)
    out_t = jnp.where(valid[:, None, None], out[seq, col], 0.0)
    lse_t = jnp.where(valid[:, None], lse[seq, col], _NEG_INF)
    return out_t.astype(q.dtype), lse_t


def attend_block(
    q: jax.Array,
    key: jax.Array,
    value: jax.Array,
    seq_lens: jax.Array,
    cu_q_lens: jax.Array,
    *,
    max_query_len: int,
    sm_scale: float,
    causal: bool = True,
    uniform_blocks: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Attention of each request's query tokens (``q [T, H, D]``) over its
    own new K/V (``[T, G, D]``), causal or over the whole block. The block is
    shorter than the window. Returns ``(out, lse)``. ``uniform_blocks`` as in
    `attend_cached`: the requests' blocks are reshapes of the leading rows."""
    num_tokens, num_heads, head_dim = q.shape
    kv_heads = key.shape[1]
    max_seqs = seq_lens.shape[0]
    slot = jnp.arange(max_query_len)
    group = num_heads // kv_heads
    if uniform_blocks:
        valid = _uniform_rows(max_seqs, max_query_len, num_tokens)
        lead = max_seqs * max_query_len
        blocks = (max_seqs, max_query_len)
        q_blocks = q[:lead].reshape(*blocks, num_heads, head_dim)
        k_blocks = key[:lead].reshape(*blocks, kv_heads, head_dim)
        v_blocks = value[:lead].reshape(*blocks, kv_heads, head_dim)
        tok_valid = jnp.ones(blocks, dtype=bool)
    else:
        q_lens = cu_q_lens[1:] - cu_q_lens[:-1]
        tok = jnp.minimum(cu_q_lens[:-1, None] + slot[None, :], num_tokens - 1)
        tok_valid = slot[None, :] < q_lens[:, None]
        q_blocks, k_blocks, v_blocks = q[tok], key[tok], value[tok]
    qr = q_blocks.astype(jnp.float32).reshape(
        max_seqs, max_query_len, kv_heads, group, head_dim
    )
    k = k_blocks.astype(jnp.float32)  # [R, Q, G, D]
    v = v_blocks.astype(jnp.float32)
    s = jnp.einsum("rqgxd,rkgd->rqgxk", qr, k) * sm_scale
    visible = tok_valid[:, None, :] & tok_valid[:, :, None]
    if causal:
        visible = visible & (slot[None, :, None] >= slot[None, None, :])
    s = jnp.where(visible[:, :, None, None, :], s, _NEG_INF)
    m = jnp.max(s, axis=-1, keepdims=True)
    m_safe = jnp.where(jnp.isfinite(m), m, 0.0)
    p = jnp.exp(s - m_safe)
    l = jnp.sum(p, axis=-1, keepdims=True)
    out = jnp.einsum("rqgxk,rkgd->rqgxd", p, v) / jnp.where(l > 0, l, 1.0)
    lse = jnp.where(l > 0, m_safe + jnp.log(jnp.where(l > 0, l, 1.0)), _NEG_INF)
    out = out.reshape(max_seqs, max_query_len, num_heads, head_dim)
    lse = lse.reshape(max_seqs, max_query_len, num_heads)
    if uniform_blocks:
        out_t = _pad_rows(out.reshape(-1, num_heads, head_dim), num_tokens, 0.0)
        lse_t = _pad_rows(lse.reshape(-1, num_heads), num_tokens, _NEG_INF)
        out_t = jnp.where(valid[:, None, None], out_t, 0.0)
        return out_t.astype(q.dtype), lse_t
    seq, _, valid = _token_layout(seq_lens, cu_q_lens, num_tokens)
    col = jnp.clip(jnp.arange(num_tokens) - cu_q_lens[seq], 0, max_query_len - 1)
    out_t = jnp.where(valid[:, None, None], out[seq, col], 0.0)
    lse_t = jnp.where(valid[:, None], lse[seq, col], _NEG_INF)
    return out_t.astype(q.dtype), lse_t


def merge(out_a, lse_a, out_b, lse_b):
    """LSE-weighted merge of two partial attentions (f32 LSE)."""
    m = jnp.maximum(lse_a, lse_b)
    m_safe = jnp.where(jnp.isfinite(m), m, 0.0)
    wa = jnp.exp(lse_a - m_safe)
    wb = jnp.exp(lse_b - m_safe)
    norm = wa + wb
    norm_safe = jnp.where(norm > 0, norm, 1.0)
    out = (
        wa[..., None] * out_a.astype(jnp.float32) + wb[..., None] * out_b.astype(jnp.float32)
    ) / norm_safe[..., None]
    lse = jnp.where(norm > 0, m_safe + jnp.log(norm_safe), _NEG_INF)
    return out.astype(out_a.dtype), lse


# ---------------------------------------------------------------------------
# Torch entry points (one jax_op per static configuration)
#
# Build them eagerly with `build_ops` (from module setup): `pallas.jax_op`
# inspects the function signature, which Dynamo cannot trace inside a
# compiled forward.
# ---------------------------------------------------------------------------


ATTEND_OPTS = ("pagemask", "pf3", "pf4")


def attend_opt() -> frozenset:
    """TPU_DRAFT_ATTEND_OPT as a set of `attend_pages` options (``+`` or
    ``,`` separated; unknown names are ignored with a warning)."""
    names = {o for o in envs.TPU_DRAFT_ATTEND_OPT.replace(",", "+").split("+") if o}
    unknown = names.difference(ATTEND_OPTS)
    if unknown:
        logger.warning("TPU_DRAFT_ATTEND_OPT: ignoring unknown %s", sorted(unknown))
    return frozenset(names.intersection(ATTEND_OPTS))


def build_ops(
    *,
    dcp: int,
    head_ranks: int,
    max_query_len: int,
    sliding_window: int,
    sm_scale: float,
    causal: bool,
    k_scale: float | None,
    v_scale: float | None,
    uniform_blocks: bool = False,
) -> dict[str, Any]:
    """The write, cached-attention and block ops of one draft layer.
    ``uniform_blocks``: every forward's query rows are ``max_query_len``
    tokens per request (`attend_cached`)."""
    extra: dict[str, Any] = {}
    opt = attend_opt()
    if envs.TPU_DRAFT_DCP_PAIR_MERGE and envs.TPU_DRAFT_DCP_PAIR_MERGE_BLOCK:
        # The attention with the kernel's own LSE layout, for the pair merge
        # op that folds the block op in (`arm_pair_merge`).
        extra["attend_raw"] = _attend_op(
            head_ranks,
            max_query_len,
            sliding_window,
            sm_scale,
            dcp,
            k_scale,
            v_scale,
            uniform_blocks,
            raw=True,
            opt=opt,
        )
    return dict(
        write=_write_op(dcp, head_ranks, k_scale, v_scale),
        attend=_attend_op(
            head_ranks,
            max_query_len,
            sliding_window,
            sm_scale,
            dcp,
            k_scale,
            v_scale,
            uniform_blocks,
            opt=opt,
        ),
        block=_block_op(max_query_len, sm_scale, causal, uniform_blocks),
        # The attention op's static arguments (`_attend_merge_key`).
        attend_args=dict(
            head_ranks=head_ranks,
            sliding_window=sliding_window,
            dcp=dcp,
            opt=opt,
        ),
        # The block op's static arguments (`_block_key`).
        block_args=dict(
            max_query_len=max_query_len,
            sm_scale=sm_scale,
            causal=causal,
            uniform_blocks=uniform_blocks,
            k_scale=k_scale,
            v_scale=v_scale,
        ),
        **extra,
    )


@functools.cache
def _write_op(dcp: int, head_ranks: int, k_scale: float | None, v_scale: float | None):
    from torch_tpu._internal import pallas

    def _write(
        kv_cache: jax.Array,
        key: jax.Array,
        value: jax.Array,
        seq_lens: jax.Array,
        block_tables: jax.Array,
        query_start_loc: jax.Array,
        dcp_rank: jax.Array,
    ) -> jax.Array:
        return write_kv(
            kv_cache,
            key,
            value,
            seq_lens,
            block_tables,
            query_start_loc,
            dcp=dcp,
            head_ranks=head_ranks,
            rank=dcp_rank[0],
            k_scale=k_scale,
            v_scale=v_scale,
        )

    name = f"pallas::dcp_draft_write_d{dcp}_h{head_ranks}_k{k_scale}_v{v_scale}"
    name = name.replace(".", "p")
    op = pallas.jax_op(name, _write, donate_argnums=(0,))
    op.register_fake(lambda kv_cache, *args: torch.empty_like(kv_cache))
    return op


@functools.cache
def _attend_op(
    head_ranks: int,
    max_query_len: int,
    sliding_window: int,
    sm_scale: float,
    dcp: int,
    k_scale: float | None,
    v_scale: float | None,
    uniform_blocks: bool,
    raw: bool = False,
    opt: frozenset = frozenset(),
):
    from torch_tpu._internal import pallas

    def _attend(
        q_all: jax.Array,
        kv_cache: jax.Array,
        seq_lens: jax.Array,
        block_tables: jax.Array,
        query_start_loc: jax.Array,
        dcp_rank: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        return attend_cached(
            q_all,
            kv_cache,
            seq_lens,
            block_tables,
            query_start_loc,
            head_ranks=head_ranks,
            max_query_len=max_query_len,
            sliding_window=sliding_window,
            sm_scale=sm_scale,
            dcp=dcp,
            rank=dcp_rank[0],
            k_scale=k_scale,
            v_scale=v_scale,
            uniform_blocks=uniform_blocks,
            raw=raw,
            opt=opt,
        )

    name = (
        f"pallas::dcp_draft_attend_h{head_ranks}_q{max_query_len}_w{sliding_window}"
        f"_s{sm_scale:.8f}_d{dcp}_k{k_scale}_v{v_scale}_u{int(uniform_blocks)}"
        f"{'_raw' if raw else ''}"
        f"{''.join('_' + o for o in sorted(opt))}"
    ).replace(".", "p")
    op = pallas.jax_op(name, _attend)
    if raw:
        op.register_fake(
            lambda q, kv_cache, seq_lens, *args: (
                torch.empty_like(q),
                torch.empty(
                    (seq_lens.shape[0], 1, max_query_len * q.shape[1]),
                    dtype=torch.float32,
                    device=q.device,
                ),
            )
        )
        return op
    op.register_fake(
        lambda q, *args: (
            torch.empty_like(q),
            torch.empty(q.shape[:2], dtype=torch.float32, device=q.device),
        )
    )
    return op


@functools.cache
def _block_op(
    max_query_len: int, sm_scale: float, causal: bool, uniform_blocks: bool
):
    from torch_tpu._internal import pallas

    def _block(
        q: jax.Array,
        key: jax.Array,
        value: jax.Array,
        seq_lens: jax.Array,
        query_start_loc: jax.Array,
        ctx_out: jax.Array,
        ctx_lse: jax.Array,
    ) -> jax.Array:
        out, lse = attend_block(
            q, key, value, seq_lens, query_start_loc,
            max_query_len=max_query_len, sm_scale=sm_scale, causal=causal,
            uniform_blocks=uniform_blocks,
        )
        return merge(ctx_out.astype(out.dtype), ctx_lse, out, lse)[0]

    name = (
        f"pallas::dcp_draft_block_q{max_query_len}_s{sm_scale:.8f}_c{int(causal)}"
        f"_u{int(uniform_blocks)}"
    ).replace(".", "p")
    op = pallas.jax_op(name, _block)
    op.register_fake(lambda q, *args: torch.empty_like(q))
    return op


def write_layers(
    caches,
    keys: jax.Array,
    values: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    *,
    dcp: int,
    head_ranks: int,
    rank: jax.Array,
    k_scale: float | None,
    v_scale: float | None,
    interpret: bool = False,
) -> tuple[jax.Array, ...]:
    """`write_kv` of every layer (``keys [L, T, 1, D]``) in one trace: the
    shared token layout, slots and runs once, and one write call for all
    layers (`_write_kv_layers`)."""
    return _write_kv_layers(
        tuple(caches),
        keys,
        values,
        seq_lens,
        block_tables,
        query_start_loc,
        dcp=dcp,
        head_ranks=head_ranks,
        rank=rank,
        k_scale=k_scale,
        v_scale=v_scale,
        interpret=interpret,
    )


@functools.cache
def write_layers_op(
    dcp: int,
    head_ranks: int,
    k_scale: float | None,
    v_scale: float | None,
    num_layers: int,
):
    """`write_kv` of ``num_layers`` draft layers in one op:
    ``(kv_cache_0, .., kv_cache_{L-1}, keys [L, T, 1, D], values, seq_lens,
    block_tables, query_start_loc, dcp_rank) -> new caches``. Build it outside
    a compiled forward (see `build_ops`)."""
    from torch_tpu._internal import pallas

    def _write_layers(*args: jax.Array) -> tuple[jax.Array, ...] | jax.Array:
        caches = args[:num_layers]
        keys, values, seq_lens, block_tables, query_start_loc, dcp_rank = args[
            num_layers:
        ]
        new_caches = write_layers(
            caches,
            keys,
            values,
            seq_lens,
            block_tables,
            query_start_loc,
            dcp=dcp,
            head_ranks=head_ranks,
            rank=dcp_rank[0],
            k_scale=k_scale,
            v_scale=v_scale,
        )
        return new_caches[0] if num_layers == 1 else new_caches

    names = [f"kv_cache_{i}" for i in range(num_layers)] + [
        "keys",
        "values",
        "seq_lens",
        "block_tables",
        "query_start_loc",
        "dcp_rank",
    ]
    # jax_op reads the arguments (all arrays) from the signature and the
    # schema's outputs from the return annotation: a one-tuple reads as one
    # Tensor (not a tuple of one), so one layer returns its bare cache.
    _write_layers.__signature__ = inspect.Signature(
        [
            inspect.Parameter(
                n, inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=jax.Array
            )
            for n in names
        ],
        return_annotation=(
            jax.Array if num_layers == 1 else tuple[(jax.Array,) * num_layers]
        ),
    )
    name = (
        f"pallas::dcp_draft_write_l{num_layers}_d{dcp}_h{head_ranks}"
        f"_k{k_scale}_v{v_scale}"
    )
    op = pallas.jax_op(
        name.replace(".", "p"), _write_layers, donate_argnums=tuple(range(num_layers))
    )

    def _fake(*args):
        caches = tuple(torch.empty_like(c) for c in args[:num_layers])
        return caches[0] if num_layers == 1 else caches

    op.register_fake(_fake)
    return op


def write_layers_with_dcp(
    *,
    keys: torch.Tensor,
    values: torch.Tensor,
    kv_caches: list[torch.Tensor],
    attn_metadata: Any,
    dcp_rank: torch.Tensor,
    op: Any,
    block_tables: torch.Tensor | None = None,
) -> None:
    """`write_with_dcp` of every draft layer (``keys`` ``[L, T, 1, D]``) at
    once, for layers sharing one attention metadata (`write_layers_op`).
    ``block_tables``: the cache rows of the metadata's block ids
    (`PallasAttentionBackendImpl.kernel_block_tables`), default as-is."""
    assert keys.shape[2] == 1, keys.shape
    if block_tables is None:
        block_tables = attn_metadata.block_tables
    new_caches = op(
        *kv_caches,
        keys,
        values,
        attn_metadata.seq_lens,
        block_tables,
        attn_metadata.query_start_loc,
        dcp_rank,
    )
    if isinstance(new_caches, torch.Tensor):  # one layer: a bare cache
        new_caches = (new_caches,)
    for cache, new_cache in zip(kv_caches, new_caches, strict=True):
        cache.copy_(new_cache)


def write_with_dcp(
    *,
    key: torch.Tensor,
    value: torch.Tensor,
    kv_cache: torch.Tensor,
    attn_metadata: Any,
    dcp_rank: torch.Tensor,
    ops: dict[str, Any],
    block_tables: torch.Tensor | None = None,
) -> None:
    """Write the drafter's context K/V (``[T, 1, D]``, own KV head) into the
    DCP-sharded cache: each rank keeps the tokens of the blocks it holds.
    ``block_tables``: as `write_layers_with_dcp`."""
    assert key.shape[1] == 1, key.shape
    if block_tables is None:
        block_tables = attn_metadata.block_tables
    new_cache = ops["write"](
        kv_cache,
        key,
        value,
        attn_metadata.seq_lens,
        block_tables,
        attn_metadata.query_start_loc,
        dcp_rank,
    )
    kv_cache.copy_(new_cache)


def _attend_merge_fits(query: torch.Tensor) -> bool:
    """Whether the folded pair merge runs its kernel (`_pair_merge_block_op`)
    for ``query [T, H, D]``, the part `attend_merge_block` fuses."""
    from vllm_torchtpu.kernels.collectives import pair_lse_merge

    t, heads, d = query.shape
    return pair_lse_merge.supported_block(
        (t, 2 * heads, d), getattr(jnp, str(query.dtype).removeprefix("torch."))
    )


def forward_with_dcp(
    *,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    kv_cache: torch.Tensor,
    attn_metadata: Any,
    dcp_rank: torch.Tensor,
    dcp: int,
    kv_head_replicas: int,
    head_group: Any | None,
    k_scale: float | None,
    v_scale: float | None,
    ops: dict[str, Any],
    pair_meta: torch.Tensor | None = None,
    block_tables: torch.Tensor | None = None,
) -> torch.Tensor:
    """The drafter's attention of its query block (``query [T, H, D]``, own
    heads; ``key``/``value [T, 1, D]``, own KV head) over the window of a
    DCP-sharded cache plus the block itself. The block is not written.
    ``pair_meta``: set by `arm_pair_merge`, the partials merge through
    ``ops["pair_merge"]`` (one exchange with the head's other rank), or with
    ``ops["pair_merge_block"]`` the exchange, the block's own attention and
    the final merge run in one op; with ``ops["attend_merge"]``
    (`arm_attend_merge`) the query all-gather and the attention too, up to
    the folded merge kernel's cap. ``block_tables``: as
    `write_layers_with_dcp`."""
    from vllm_torchtpu.distributed.dcp_comm import cp_lse_ag_out_rs

    if block_tables is None:
        block_tables = attn_metadata.block_tables

    del dcp, kv_head_replicas  # shared layer args (the cache spec uses them)
    if pair_meta is not None and "attend_merge" in ops and _attend_merge_fits(query):
        return ops["attend_merge"](
            query.contiguous(),
            kv_cache,
            attn_metadata.seq_lens,
            block_tables,
            attn_metadata.query_start_loc,
            dcp_rank,
            pair_meta,
            key.to(query.dtype),
            value.to(query.dtype),
        )
    # The window's K/V of this rank's KV head are split over `head_group`
    # (the head's ranks), so only their query heads and partials cross.
    q_all = query
    if head_group is not None:
        q_all = head_group.all_gather(query.contiguous(), dim=1)
    folded = pair_meta is not None and "pair_merge_block" in ops
    ctx_out, ctx_lse = ops["attend_raw" if folded else "attend"](
        q_all,
        kv_cache,
        attn_metadata.seq_lens,
        block_tables,
        attn_metadata.query_start_loc,
        dcp_rank,
    )
    if folded:
        # The kernel's own LSE layout and the block's K/V as they are: the op
        # quantizes them like the cache.
        return ops["pair_merge_block"](
            ctx_out,
            ctx_lse,
            pair_meta,
            query,
            key.to(query.dtype),
            value.to(query.dtype),
            attn_metadata.seq_lens,
        )
    if pair_meta is not None:
        ctx_out, ctx_lse = ops["pair_merge"](ctx_out, ctx_lse, pair_meta)
    else:
        ctx_out, ctx_lse = cp_lse_ag_out_rs(
            ctx_out, ctx_lse, head_group, return_lse=True
        )
    # The block's K/V as the cache would hold them (quantized), own KV head.
    if kv_cache.dtype != key.dtype and k_scale is not None:
        key = (key.float() / k_scale).to(kv_cache.dtype).float() * k_scale
        value = (value.float() / v_scale).to(kv_cache.dtype).float() * v_scale
    return ops["block"](
        query,
        key.to(query.dtype),
        value.to(query.dtype),
        attn_metadata.seq_lens,
        attn_metadata.query_start_loc,
        ctx_out,
        ctx_lse,
    )


# ---------------------------------------------------------------------------
# Pair merge (TPU_DRAFT_DCP_PAIR_MERGE): the partials of a two-rank head group
# merge in one exchange (kernels/collectives/pair_lse_merge.py) instead of
# cp_lse_ag_out_rs's all-gather + reduce-scatter. Armed once after load, over
# the mesh of the armed Pallas all-reduce.
# ---------------------------------------------------------------------------
SELFTEST_TIMEOUT_S = 300


@functools.cache
def _pair_merge_op(mesh: Any, perm: tuple[tuple[int, int], ...]):
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P
    from torch_tpu._internal import pallas

    from vllm_torchtpu.kernels.collectives import pair_lse_merge

    axis = mesh.axis_names[0]

    def body(out, lse, meta):
        if pair_lse_merge.supported(out.shape, out.dtype):
            return pair_lse_merge.exchange(out, lse, meta)
        block = meta.reshape(-1)[1]
        return pair_lse_merge.exchange_xla(out, lse, block, axis, list(perm))

    specs = (P(axis),) * 3
    out_specs = (P(axis), P(axis))
    sharded = jax.shard_map(
        body, mesh=mesh, in_specs=specs, out_specs=out_specs, check_vma=False
    )

    # torch_tpu reads the operand types from these annotations.
    def fn(
        out: jax.Array, lse: jax.Array, meta: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        args = (out, lse, meta)
        return sharded(
            *(jax.device_put(a, NamedSharding(mesh, s)) for a, s in zip(args, specs))
        )

    # pyrefly: ignore[no-matching-overload]
    op = pallas.jax_op(
        "pallas::dcp_draft_pair_merge",
        fn,
        mesh=mesh,
        input_partition_specs=specs,
        output_partition_specs=out_specs,
    )
    op.register_fake(
        lambda out, lse, meta: (
            out.new_empty((out.shape[0], out.shape[1] // 2, out.shape[2])),
            lse.new_empty((lse.shape[0], lse.shape[1] // 2), dtype=torch.float32),
        )
    )
    return op


def _pair_selftest(
    op, meta: torch.Tensor, head_group: Any, shape, shape_rows, device
) -> bool:
    """Whether the pair merge gives this rank cp_lse_ag_out_rs's result to a
    bf16 rounding, at each of ``shape_rows`` rows of ``[2H, D]``. Collective;
    a wrong peer hangs, so a timeout dumps every stack and exits."""
    import faulthandler

    from vllm_torchtpu.distributed.dcp_comm import cp_lse_ag_out_rs

    gen = torch.Generator().manual_seed(7 + int(head_group.rank_in_group))
    ok = True
    faulthandler.dump_traceback_later(SELFTEST_TIMEOUT_S, exit=True)
    try:
        for rows in shape_rows:
            dims = (rows, *shape)
            out = torch.randn(dims, generator=gen).to(torch.bfloat16).to(device)
            lse = (torch.randn(dims[:2], generator=gen) * 3).to(device)
            want, want_lse = cp_lse_ag_out_rs(out, lse, head_group, return_lse=True)
            got, got_lse = op(out, lse, meta)
            ok &= bool(
                torch.allclose(
                    got.float().cpu(), want.float().cpu(), rtol=2**-7, atol=1e-3
                )
                and torch.allclose(got_lse.cpu(), want_lse.float().cpu(), atol=1e-5)
            )
    finally:
        faulthandler.cancel_dump_traceback_later()
    return ok


def _round_trip(x: jax.Array, scale: float, quantized) -> jax.Array:
    """x as the draft cache holds it (`forward_with_dcp`'s block K/V)."""
    stored = (x.astype(jnp.float32) / scale).astype(quantized).astype(jnp.float32)
    return (stored * scale).astype(x.dtype)


@functools.cache
def _pair_merge_block_op(
    mesh: Any,
    perm: tuple[tuple[int, int], ...],
    max_query_len: int,
    sm_scale: float,
    causal: bool,
    k_scale: float | None,
    v_scale: float | None,
    cache_dtype: str | None,
):
    """`_pair_merge_op` with the draft block's own attention and the final
    merge (`_block_op`, uniform blocks) folded into the exchange kernel
    (`pair_lse_merge.exchange_block`); the unfused ops past its cap. Takes
    the attention's `attend_raw` outputs and the block's K/V before the
    cache quantization (``k_scale``, ``v_scale`` into ``cache_dtype``)."""
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P
    from torch_tpu._internal import pallas

    from vllm_torchtpu.kernels.collectives import pair_lse_merge

    axis = mesh.axis_names[0]

    quantized = jnp.dtype(cache_dtype) if k_scale is not None else None

    def body(out, lse, meta, q, key, value, seq_lens):
        if pair_lse_merge.supported_block(out.shape, out.dtype):
            return pair_lse_merge.exchange_block(
                out,
                lse,
                meta,
                q,
                key,
                value,
                q_block=max_query_len,
                sm_scale=sm_scale,
                causal=causal,
                k_scale=k_scale,
                v_scale=v_scale,
                cache_dtype=quantized,
            )
        # The unfused ops on the attention's token-order outputs
        # (`attend_cached`'s uniform-block layout).
        num_tokens, two_h, _ = out.shape
        valid = jnp.arange(num_tokens) < seq_lens.shape[0] * max_query_len
        out = jnp.where(valid[:, None, None], out, 0).astype(out.dtype)
        lse = _pad_rows(lse.reshape(-1, two_h), num_tokens, _NEG_INF)
        if quantized is not None:
            key = _round_trip(key, k_scale, quantized)
            value = _round_trip(value, v_scale, quantized)
        block = meta.reshape(-1)[1]
        ctx, ctx_lse = pair_lse_merge.exchange_xla(out, lse, block, axis, list(perm))
        out_b, lse_b = attend_block(
            q,
            key,
            value,
            seq_lens,
            None,
            max_query_len=max_query_len,
            sm_scale=sm_scale,
            causal=causal,
            uniform_blocks=True,
        )
        return merge(ctx.astype(out_b.dtype), ctx_lse, out_b, lse_b)[0]

    specs = (P(axis),) * 7
    sharded = jax.shard_map(
        body, mesh=mesh, in_specs=specs, out_specs=P(axis), check_vma=False
    )

    # torch_tpu reads the operand types from these annotations.
    def fn(
        out: jax.Array,
        lse: jax.Array,
        meta: jax.Array,
        q: jax.Array,
        key: jax.Array,
        value: jax.Array,
        seq_lens: jax.Array,
    ) -> jax.Array:
        args = (out, lse, meta, q, key, value, seq_lens)
        return sharded(
            *(jax.device_put(a, NamedSharding(mesh, s)) for a, s in zip(args, specs))
        )

    name = (
        f"pallas::dcp_draft_pair_merge_block_q{max_query_len}_s{sm_scale:.8f}"
        f"_c{int(causal)}_k{k_scale}_v{v_scale}_{cache_dtype}"
    ).replace(".", "p")
    # pyrefly: ignore[no-matching-overload]
    op = pallas.jax_op(
        name, fn, mesh=mesh, input_partition_specs=specs, output_partition_specs=P(axis)
    )
    op.register_fake(lambda out, lse, meta, q, *args: torch.empty_like(q))
    return op


def _block_key(layer: Any) -> tuple | None:
    """`_pair_merge_block_op`'s static arguments for a layer whose block op
    the pair merge can fold in (uniform blocks), else None."""
    ops = layer.impl.sharded_draft_dcp["ops"]
    block_args = ops.get("block_args")
    if block_args is None or "attend_raw" not in ops:
        return None
    if not block_args["uniform_blocks"]:
        return None
    quantized = layer.impl.kv_cache_quantized_dtype
    return (
        block_args["max_query_len"],
        block_args["sm_scale"],
        block_args["causal"],
        block_args["k_scale"],
        block_args["v_scale"],
        None if quantized is None else str(quantized).removeprefix("torch."),
    )


def _arm_pair_merge_block(layers, mesh, perm, pair_op, meta, shape, tp) -> dict:
    """`TPU_DRAFT_DCP_PAIR_MERGE_BLOCK`: the folded block op per distinct
    block configuration of ``layers``, each self-tested against the unfused
    pair merge + block op on a decode block; {} when off or a test fails on
    any rank. Collective over the TP group."""
    if not envs.TPU_DRAFT_DCP_PAIR_MERGE_BLOCK:
        return {}
    keys = {_block_key(m) for m in layers}
    keys.discard(None)
    import faulthandler

    device = meta.device
    gen = torch.Generator().manual_seed(11 + int(tp.rank_in_group))
    built, ok = {}, True
    # A wrong peer or semaphore hangs the exchange instead of failing.
    faulthandler.dump_traceback_later(SELFTEST_TIMEOUT_S, exit=True)
    # The smallest decode block and the kernel's largest (`BLOCK_MAX_BYTES`).
    from vllm_torchtpu.kernels.collectives import pair_lse_merge

    max_rows = pair_lse_merge.BLOCK_MAX_BYTES // (shape[0] * shape[1] * 2)
    try:
        for key in sorted(keys, key=repr):
            try:
                passed = True
                for rows in (2 * key[0] + 2, max_rows):
                    built[key], ok_rows = _selftest_block_op(
                        key, mesh, perm, pair_op, meta, shape, gen, device, rows
                    )
                    if not ok_rows:
                        logger.warning(
                            "DCP draft pair merge + block self-test failed at %d "
                            "rows (%s).", rows, key,
                        )
                    passed &= ok_rows
            except Exception as e:  # noqa: BLE001 - any failure keeps it off
                logger.warning("DCP draft pair merge + block self-test raised: %r", e)
                passed = False
            ok &= passed
    finally:
        faulthandler.cancel_dump_traceback_later()
    seen = [None] * tp.world_size
    torch.distributed.all_gather_object(seen, ok, group=tp.cpu_group)
    if not all(seen):
        logger.warning("DCP draft pair merge + block not armed: self-test %s", seen)
        return {}
    logger.info("DCP draft pair merge folds the block op (%s).", sorted(built))
    return built


def _selftest_block_op(key, mesh, perm, pair_op, meta, shape, gen, device, rows):
    """The folded op of block configuration ``key`` and whether it matches the
    unfused path (`forward_with_dcp`: the attention's token-order outputs,
    the pair merge, the cache round trip of the block's K/V, the block op) on
    a decode block of ``rows`` rows: whole requests and two or more padding
    rows."""
    max_query_len, sm_scale, causal, k_scale, v_scale, cache_dtype = key
    block_op = _pair_merge_block_op(mesh, perm, *key)
    two_h, d = shape
    num_reqs = (rows - 2) // max_query_len
    heads, valid = two_h // 2, num_reqs * max_query_len

    def t(*dims, dtype=torch.bfloat16, scale=1.0):
        return (torch.randn(dims, generator=gen) * scale).to(dtype).to(device)

    out = t(rows, two_h, d)
    lse = t(num_reqs, 1, max_query_len * two_h, dtype=torch.float32, scale=3)
    q, key_, value = t(rows, heads, d), t(rows, 1, d), t(rows, 1, d)
    seq_lens = torch.zeros(num_reqs, dtype=torch.int32, device=device)
    starts = torch.arange(num_reqs + 1, dtype=torch.int32, device=device)
    starts = starts * max_query_len
    got = block_op(out, lse, meta, q, key_, value, seq_lens)
    out_t = out.clone()
    out_t[valid:] = 0
    lse_t = torch.full((rows, two_h), float("-inf"), device=device)
    lse_t[:valid] = lse.reshape(valid, two_h)
    ctx, ctx_lse = pair_op(out_t, lse_t, meta)
    if k_scale is not None:
        quantized = getattr(torch, cache_dtype)
        key_ = ((key_.float() / k_scale).to(quantized).float() * k_scale).to(q.dtype)
        value = ((value.float() / v_scale).to(quantized).float() * v_scale).to(
            q.dtype
        )
    want = _block_op(max_query_len, sm_scale, causal, True)(
        q, key_, value, seq_lens, starts, ctx, ctx_lse
    )
    passed = torch.allclose(
        got.float().cpu(), want.float().cpu(), rtol=2**-6, atol=1e-2
    )
    return block_op, bool(passed)


def _pair_perm(pairs, tp_ranks) -> tuple[tuple[int, int], ...]:
    """The collective-permute pairs (mesh indices, both directions) of the
    two-rank head groups ``pairs`` (global ranks) over the TP group whose
    global ranks are ``tp_ranks`` (mesh index = TP rank)."""
    index = {int(g): i for i, g in enumerate(tp_ranks)}
    return tuple(
        (index[pair[k]], index[pair[1 - k]])
        for pair in sorted(set(pairs))
        for k in range(2)
    )


def arm_pair_merge(model: torch.nn.Module) -> int:
    """Route every DCP-sharded draft attention layer of `model` whose head
    group has two ranks through the pair merge; returns how many. Collective
    over the TP group (every rank must call it)."""
    from vllm.distributed import get_tp_group

    from vllm_torchtpu.distributed import pallas_all_reduce
    from vllm_torchtpu.kernels.collectives import pair_lse_merge

    layers = [
        m
        for m in model.modules()
        if getattr(getattr(m, "impl", None), "sharded_draft_dcp", None) is not None
    ]
    tp = get_tp_group()
    groups = {id(m.impl.sharded_draft_dcp["head_group"]) for m in layers}
    head_group = layers[0].impl.sharded_draft_dcp["head_group"] if layers else None
    armed = pallas_all_reduce.armed_for(tp.ranks)
    refusal = None
    if not layers:
        refusal = "no DCP-sharded draft layer"
    elif armed is None or armed.mesh is None or not armed.rank_ordered:
        refusal = "the Pallas all-reduce is not armed in rank order"
    elif len(groups) != 1 or head_group is None or head_group.world_size != 2:
        refusal = "the draft head group does not have two ranks"
    seen = [None] * tp.world_size
    mine = None if refusal else tuple(int(r) for r in head_group.ranks)
    torch.distributed.all_gather_object(seen, (refusal, mine), group=tp.cpu_group)
    refusals = {r for r, _ in seen if r}
    if refusals:
        logger.info("DCP draft pair merge not armed: %s", sorted(refusals))
        return 0
    perm = _pair_perm([g for _, g in seen], tp.ranks)
    index = {int(g): i for i, g in enumerate(tp.ranks)}
    me = int(tp.rank_in_group)
    peer = index[mine[1 - int(head_group.rank_in_group)]]
    device = layers[0].draft_dcp_rank.device
    meta = torch.tensor([[peer, int(head_group.rank_in_group)]], dtype=torch.int32)
    meta = meta.to(device)
    op = _pair_merge_op(armed.mesh, perm)
    impl = layers[0].impl
    shape = (impl.num_heads * 2, impl.head_size)
    # A decode block on the kernel, and one past its cap on the permute.
    over = pair_lse_merge.MAX_BYTES // (shape[0] * shape[1] * 2) + 8
    selftest = _pair_selftest(op, meta, head_group, shape, (24, over), device)
    ok = [None] * tp.world_size
    torch.distributed.all_gather_object(ok, selftest, group=tp.cpu_group)
    if not all(ok):
        logger.warning("DCP draft pair merge not armed: self-test failed %s", ok)
        return 0
    block_ops = _arm_pair_merge_block(layers, armed.mesh, perm, op, meta, shape, tp)
    for layer in layers:
        ops = dict(layer.impl.sharded_draft_dcp["ops"], pair_merge=op)
        key = _block_key(layer)
        if key in block_ops:
            ops["pair_merge_block"] = block_ops[key]
        layer.impl.sharded_draft_dcp["ops"] = ops
        layer.register_buffer("draft_pair_meta", meta, persistent=False)
    logger.info(
        "DCP draft pair merge armed on %d layers (rank %d, peer %d).",
        len(layers),
        me,
        peer,
    )
    return len(layers)


# ---------------------------------------------------------------------------
# Attention + pair merge (TPU_DRAFT_ATTEND_MERGE): the head pair's query
# all-gather, the attention and the folded pair merge of a draft layer in one
# kernel (`attend_merge_block`). Armed once the KV cache is bound, over the
# pair merge's mesh.
# ---------------------------------------------------------------------------


@functools.cache
def _attend_merge_op(mesh: Any, block_key: tuple, attend_key: tuple):
    """`attend_merge` as an op, for the block configuration ``block_key``
    (`_block_key`) and the attention configuration ``attend_key``
    (`_attend_merge_key`)."""
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P
    from torch_tpu._internal import pallas

    max_query_len, sm_scale, causal, k_scale, v_scale, cache_dtype = block_key
    head_ranks, sliding_window, dcp, opt = attend_key
    axis = mesh.axis_names[0]
    quantized = jnp.dtype(cache_dtype) if k_scale is not None else None

    def body(
        q, kv_cache, seq_lens, block_tables, query_start_loc, dcp_rank, meta, key, value
    ):
        return attend_merge(
            q,
            kv_cache,
            seq_lens,
            block_tables,
            query_start_loc,
            meta,
            key,
            value,
            head_ranks=head_ranks,
            max_query_len=max_query_len,
            sliding_window=sliding_window,
            sm_scale=sm_scale,
            dcp=dcp,
            rank=dcp_rank[0],
            causal=causal,
            k_scale=k_scale,
            v_scale=v_scale,
            cache_dtype=quantized,
            opt=opt,
        )

    specs = (P(axis),) * 9
    sharded = jax.shard_map(
        body, mesh=mesh, in_specs=specs, out_specs=P(axis), check_vma=False
    )

    # torch_tpu reads the operand types from these annotations.
    def fn(
        q: jax.Array,
        kv_cache: jax.Array,
        seq_lens: jax.Array,
        block_tables: jax.Array,
        query_start_loc: jax.Array,
        dcp_rank: jax.Array,
        meta: jax.Array,
        key: jax.Array,
        value: jax.Array,
    ) -> jax.Array:
        args = (
            q,
            kv_cache,
            seq_lens,
            block_tables,
            query_start_loc,
            dcp_rank,
            meta,
            key,
            value,
        )
        return sharded(
            *(jax.device_put(a, NamedSharding(mesh, s)) for a, s in zip(args, specs))
        )

    name = (
        f"pallas::dcp_draft_attend_merge_q{max_query_len}_s{sm_scale:.8f}"
        f"_c{int(causal)}_k{k_scale}_v{v_scale}_{cache_dtype}_h{head_ranks}"
        f"_w{sliding_window}_d{dcp}{''.join('_' + o for o in sorted(opt))}"
    ).replace(".", "p")
    # pyrefly: ignore[no-matching-overload]
    op = pallas.jax_op(
        name, fn, mesh=mesh, input_partition_specs=specs, output_partition_specs=P(axis)
    )
    op.register_fake(lambda q, *args: torch.empty_like(q))
    return op


def _attend_merge_key(layer: Any) -> tuple:
    args = layer.impl.sharded_draft_dcp["ops"]["attend_args"]
    return (args["head_ranks"], args["sliding_window"], args["dcp"], args["opt"])


def _selftest_attend_merge(op, layer, meta, head_group, gen, num_reqs) -> bool:
    """Whether ``op`` gives `forward_with_dcp`'s folded path (the head
    group's all-gather, ``attend_raw``, ``pair_merge_block``) bit for bit on
    a decode block of ``num_reqs`` requests (some without context, two
    padding rows) over a random cache of the layer's bound page shape.
    Collective over the head group."""
    impl = layer.impl
    ops = impl.sharded_draft_dcp["ops"]
    device = meta.device
    heads, d = impl.num_heads, impl.head_size
    q_block = ops["block_args"]["max_query_len"]
    rows = num_reqs * q_block + 2
    dcp = impl.sharded_draft_dcp["dcp"]
    page_shape = tuple(layer.kv_cache.shape[1:])
    page_size = page_shape[0]
    ctx = [(1500, 4100, 700, 0, 5000, 127, 4096, 9000)[i % 8] for i in range(num_reqs)]
    seq_lens = torch.tensor(ctx, dtype=torch.int32) + q_block
    logical = -(-int(seq_lens.max()) // (page_size * dcp)) + 2
    num_pages = min(num_reqs * logical + 3, 512)
    tables = torch.randint(0, num_pages, (num_reqs, logical), generator=gen)
    cache_dtype = layer.kv_cache.dtype
    if layer.kv_cache.element_size() == 1:
        code = torch.randint(
            0, 256, (num_pages, *page_shape), dtype=torch.uint8, generator=gen
        )
        # No NaN codes in an 8-bit float cache.
        code = torch.where((code & 0x7F) == 0x7F, torch.full_like(code, 0x3C), code)
        cache = code.view(cache_dtype).to(device)
    else:
        cache = torch.randn((num_pages, *page_shape), generator=gen)
        cache = cache.to(cache_dtype).to(device)
    qsl = torch.arange(num_reqs + 1, dtype=torch.int32) * q_block
    seq_lens, tables, qsl = (
        seq_lens.to(device),
        tables.to(torch.int32).to(device),
        qsl.to(device),
    )

    def t(*dims, scale=1.0):
        x = torch.randn(dims, generator=gen) * scale
        return x.to(torch.bfloat16).to(device)

    query, key, value = t(rows, heads, d, scale=0.5), t(rows, 1, d), t(rows, 1, d)
    rank = layer.draft_dcp_rank
    q_all = head_group.all_gather(query.contiguous(), dim=1)
    out, lse = ops["attend_raw"](q_all, cache, seq_lens, tables, qsl, rank)
    want = ops["pair_merge_block"](out, lse, meta, query, key, value, seq_lens)
    got = op(query, cache, seq_lens, tables, qsl, rank, meta, key, value)
    return bool(torch.equal(got.cpu(), want.cpu()))


def arm_attend_merge(model: torch.nn.Module) -> int:
    """TPU_DRAFT_ATTEND_MERGE: route the draft layers whose pair merge folds
    the block op (`arm_pair_merge`) through `_attend_merge_op`, one op per
    (block, attention) configuration, each tested bit for bit against the ops
    it replaces on the bound cache's page shape, at the smallest decode block
    and the folded merge kernel's largest. Call after the KV cache is bound;
    returns how many layers. Collective over the TP group. The flag asks for
    a bit-identical replacement, so a test that differs on any rank raises."""
    import faulthandler

    from vllm.distributed import get_tp_group

    from vllm_torchtpu.distributed import pallas_all_reduce
    from vllm_torchtpu.kernels.collectives import pair_lse_merge

    layers = [
        m
        for m in model.modules()
        if getattr(getattr(m, "impl", None), "sharded_draft_dcp", None) is not None
        and "pair_merge_block" in m.impl.sharded_draft_dcp["ops"]
        and getattr(m, "draft_pair_meta", None) is not None
    ]
    tp = get_tp_group()
    armed = pallas_all_reduce.armed_for(tp.ranks)
    seen = [None] * tp.world_size
    torch.distributed.all_gather_object(seen, len(layers), group=tp.cpu_group)
    if not all(seen) or armed is None or armed.mesh is None:
        logger.warning(
            "TPU_DRAFT_ATTEND_MERGE not armed: the pair merge folds the block op "
            "on %s layers per rank",
            seen,
        )
        return 0
    head_group = layers[0].impl.sharded_draft_dcp["head_group"]
    meta = layers[0].draft_pair_meta
    impl = layers[0].impl
    q_block = impl.sharded_draft_dcp["ops"]["block_args"]["max_query_len"]
    row_bytes = 2 * impl.num_heads * impl.head_size * 2  # bf16 partials [2H, D]
    max_rows = pair_lse_merge.BLOCK_MAX_BYTES // row_bytes
    gen = torch.Generator().manual_seed(13 + int(tp.rank_in_group))
    configs: dict[tuple, Any] = {}
    for layer in layers:
        configs.setdefault((_block_key(layer), _attend_merge_key(layer)), layer)
    built, results = {}, []
    # A wrong peer or semaphore hangs the exchange instead of failing.
    faulthandler.dump_traceback_later(SELFTEST_TIMEOUT_S, exit=True)
    try:
        for (key, akey), layer in sorted(configs.items(), key=lambda kv: repr(kv[0])):
            op = _attend_merge_op(armed.mesh, key, akey)
            # Every test on every rank: each one exchanges with the peer.
            for reqs in (2, (max_rows - 2) // q_block):
                try:
                    passed = _selftest_attend_merge(
                        op, layer, meta, head_group, gen, reqs
                    )
                except Exception as e:  # noqa: BLE001 - every rank raises below
                    passed = repr(e)
                results.append(passed)
            built[(key, akey)] = op
    finally:
        faulthandler.cancel_dump_traceback_later()
    seen = [None] * tp.world_size
    torch.distributed.all_gather_object(seen, results, group=tp.cpu_group)
    if not all(r is True for rank in seen for r in rank):
        raise RuntimeError(
            "TPU_DRAFT_ATTEND_MERGE: the fused draft attention failed or differs "
            f"from the ops it replaces (self-test per configuration and rank: {seen})"
        )
    for layer in layers:
        op = built[(_block_key(layer), _attend_merge_key(layer))]
        ops = layer.impl.sharded_draft_dcp["ops"]
        layer.impl.sharded_draft_dcp["ops"] = dict(ops, attend_merge=op)
    logger.info(
        "DCP draft attention + pair merge in one call on %d layers (%s).",
        len(layers),
        sorted(built, key=repr),
    )
    return len(layers)
