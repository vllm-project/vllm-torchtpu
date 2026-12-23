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
"""Sparse MLA for a chunk whose rows select every causal key of one sequence.

While a sequence is shorter than the indexer's top-k, its prefill rows select
all of their causal keys: row `t` attends exactly positions `[0, kv_len[t])`.
The gather + attention path then copies the same few pages once per row and
unpacks every copy again. This kernel reads the sequence's first `L` cache rows
straight from the native SparseCore caches through its page table, unpacks them
once into VMEM, and attends every such row of the step against them,
`KV_BLOCK` keys at a time, skipping blocks past a batch's longest `kv_len`.

Keys sit in a block-local permuted order (`_block_tokens`) so that both the
NOPE rows (strided loads + the byte transpose) and the packed ROPE words
(one transpose + aligned lane slices) unpack without lane shuffles. The scores
see the same keys, values and mask as the gather path; only summation order
differs.
"""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.mla.sparse import native_sc_gather

KV_BLOCK = 512
# ROPE words per token the kernel unpacks: 64 fp8 dims, eight tokens a row.
ROPE_WORDS = 16
ROPE_TOKENS_PER_ROW = 128 // ROPE_WORDS
NOPE_DIM = 512
ROPE_DIM = 4 * ROPE_WORDS
HEAD_DIM = 640  # NOPE + ROPE, padded to the lane width


def supported(*, num_heads, nope_dim, rope_dim, page_size, rope_words, topk):
    """Whether the static geometry is one this kernel unpacks."""
    return (
        nope_dim == NOPE_DIM
        and rope_dim == ROPE_DIM
        and rope_words == ROPE_WORDS
        and num_heads % 16 == 0
        and topk % KV_BLOCK == 0
        and KV_BLOCK % page_size == 0
        and page_size % ROPE_TOKENS_PER_ROW == 0
    )


def _block_tokens(shape, axis):
    """Position `i` of a key block holds block token `8 (i % R) + i // R`."""
    i = lax.broadcasted_iota(jnp.int32, shape, axis)
    rows = KV_BLOCK // ROPE_TOKENS_PER_ROW
    return ROPE_TOKENS_PER_ROW * (i % rows) + i // rows


def _unpack_block(raw_nope, raw_rope, v_ref, kt_ref, blk, prefix_len):
    """Key block `blk` of the raw cache rows into `v_ref` / `kt_ref`.

    raw_nope: u32[topk, 128], token t at row t (word w byte j = dim 128 j + w).
    raw_rope: u32[topk / 8, 128], tokens 8 r + k in row r, words 16 k + w
    (byte b = dim 16 b + w). v_ref rows and kt_ref columns of the block follow
    `_block_tokens`; tokens at or past `prefix_len` are zeroed in `v_ref` (they
    may hold stale bytes that decode to NaN, and P.V would see 0 * NaN).
    kt_ref rows [512, 576) hold the ROPE dims in byte order (row 4 w + b is dim
    16 b + w); the caller permutes q_pe to match.
    """
    rows = KV_BLOCK // ROPE_TOKENS_PER_ROW
    base = blk * KV_BLOCK
    quad = []
    for b in range(4):
        parts = [
            raw_nope[pl.ds(base + 8 * b + k, rows // 4, stride=32), :]
            for k in range(ROPE_TOKENS_PER_ROW)
        ]
        quad.append(jnp.concatenate(parts, 0))
    bands = [
        pltpu.bitcast(band, jnp.uint8) for band in native_sc_gather.transpose_quad(quad)
    ]
    live = base + _block_tokens((KV_BLOCK, 1), 0) < prefix_len
    bands = [jnp.where(live, band, jnp.uint8(0)) for band in bands]
    cols = pl.ds(pl.multiple_of(base, KV_BLOCK), KV_BLOCK)
    v_ref[cols, :] = pltpu.bitcast(jnp.concatenate(bands, -1), jnp.float8_e4m3fn)
    kt_ref[pl.ds(0, NOPE_DIM), cols] = jnp.concatenate(
        [pltpu.bitcast(band.T, jnp.float8_e4m3fn) for band in bands], 0
    )
    rope_t = raw_rope[pl.ds(pl.multiple_of(blk * rows, rows), rows), :].T
    rope_words = jnp.concatenate(
        [rope_t[ROPE_WORDS * k : ROPE_WORDS * (k + 1), :] for k in range(8)], 1
    )
    kt_ref[pl.ds(NOPE_DIM, ROPE_DIM), cols] = pltpu.bitcast(
        pltpu.bitcast(rope_words, jnp.uint8), jnp.float8_e4m3fn
    )


def _kernel(
    # Prefetch
    kv_lens_ref,  # i32[max_num_tokens]
    page_indices_ref,  # i32[max_num_seqs * pages_per_seq]
    chunks_ref,  # i32[2 * num_chunks]: per chunk (dense, sequence)
    meta_ref,  # i32[3]: (first row, row count, live rows)
    # Input
    q_hbm_ref,  # [max_num_tokens, num_heads, 512] (aliased with the output)
    q_pe_hbm_ref,  # [max_num_tokens, num_heads, 64]
    cache_nope_hbm_ref,  # u32[pages, page_size, 128]
    cache_rope_hbm_ref,  # u32[pages, page_size / 8, 128]
    # Output
    o_hbm_ref,
    # Scratch
    raw_nope,  # u32[topk, 128]
    raw_rope,  # u32[topk / 8, 128]
    v_ref,  # fp8[topk, 512]
    kt_ref,  # fp8[640, topk]
    bq,  # [2, bsz, num_heads, 512]
    bq_pe,  # [2, bsz, num_heads, 64]
    bo,  # [2, bsz, num_heads, 512]
    q_ref,  # bf16[bsz * num_heads, 640]
    s_ref,  # f32[bsz * num_heads, topk]
    acc_ref,  # f32[bsz * num_heads, 512]
    m_ref,  # f32[bsz * num_heads, 128] lane partials, then the row max
    l_ref,  # f32[bsz * num_heads, 128] lane partials of the row sum
    sems,  # DMA[2, 2]: q fetch, o send
    page_sems,  # DMA[topk / KV_BLOCK, 2]: a key block's NOPE and ROPE pages
    built_ref,  # SMEM i32[2]: the sequence v_ref / kt_ref hold, its prefix L
    *,
    pages_per_seq: int,
    sm_scale: float,
    k_scale: float,
    batch_size: int,
    chunk_size: int,
):
    bsz = batch_size
    _, num_heads, _ = q_hbm_ref.shape
    page_size = cache_nope_hbm_ref.shape[1]
    rope_rows_per_page = cache_rope_hbm_ref.shape[1]
    topk = raw_nope.shape[0]
    pages_per_block = KV_BLOCK // page_size
    start = meta_ref[0]
    step = pl.program_id(0)
    num_steps = pl.num_programs(0)
    slot = lax.rem(step, 2)
    rows = bsz * num_heads
    f32_min = jnp.finfo(jnp.float32).min

    def q_copies(s, sl):
        tokens = pl.ds(start + s * bsz, bsz)
        return (
            pltpu.make_async_copy(q_hbm_ref.at[tokens], bq.at[sl], sems.at[0, sl]),
            pltpu.make_async_copy(
                q_pe_hbm_ref.at[tokens], bq_pe.at[sl], sems.at[0, sl]
            ),
        )

    def o_copy(s, sl):
        tokens = pl.ds(start + s * bsz, bsz)
        return pltpu.make_async_copy(bo.at[sl], o_hbm_ref.at[tokens], sems.at[1, sl])

    def page_copies(seq, j):
        page = page_indices_ref[seq * pages_per_seq + j]
        return (
            pltpu.make_async_copy(
                cache_nope_hbm_ref.at[page],
                raw_nope.at[pl.ds(j * page_size, page_size)],
                page_sems.at[j // pages_per_block, 0],
            ),
            pltpu.make_async_copy(
                cache_rope_hbm_ref.at[page],
                raw_rope.at[pl.ds(j * rope_rows_per_page, rope_rows_per_page)],
                page_sems.at[j // pages_per_block, 1],
            ),
        )

    def start_page(seq, j):
        for cp in page_copies(seq, j):
            cp.start()

    def wait_page(seq, j):
        for cp in page_copies(seq, j):
            cp.wait()

    def build(seq, prefix_len):
        """Unpacks the first `prefix_len` keys of sequence `seq`."""
        num_pages = (prefix_len + page_size - 1) // page_size
        for j in range(topk // page_size):
            pl.when(j < num_pages)(functools.partial(start_page, seq, j))
        for blk in range(topk // KV_BLOCK):

            @pl.when(blk * pages_per_block < num_pages)
            def _unpack(blk=blk):
                for j in range(blk * pages_per_block, (blk + 1) * pages_per_block):
                    pl.when(j < num_pages)(functools.partial(wait_page, seq, j))
                _unpack_block(raw_nope, raw_rope, v_ref, kt_ref, blk, prefix_len)

        built_ref[0] = seq
        built_ref[1] = prefix_len

    def sequence_prefix(chunk, seq):
        """Longest kv_len of the live rows of `seq`'s dense chunks from `chunk`."""
        num_chunks = chunks_ref.shape[0] // 2

        def last_chunk(c, last):
            same = (chunks_ref[2 * c] != 0) & (chunks_ref[2 * c + 1] == seq)
            return jnp.where((c >= chunk) & same, c, last)

        last = lax.fori_loop(0, num_chunks, last_chunk, chunk)
        end = jnp.minimum((last + 1) * chunk_size, meta_ref[2])

        def longest(row, value):
            return jnp.maximum(value, kv_lens_ref[row])

        return lax.fori_loop(chunk * chunk_size, end, longest, jnp.int32(0))

    @pl.when(step == 0)
    def _prologue():
        for cp in q_copies(0, 0):
            cp.start()
        built_ref[0] = -1
        kt_ref[pl.ds(NOPE_DIM + ROPE_DIM, HEAD_DIM - NOPE_DIM - ROPE_DIM), :] = (
            jnp.zeros((HEAD_DIM - NOPE_DIM - ROPE_DIM, topk), kt_ref.dtype)
        )

    @pl.when(step + 1 < num_steps)
    def _prefetch():
        for cp in q_copies(step + 1, 1 - slot):
            cp.start()

    for cp in q_copies(step, slot):
        cp.wait()

    @pl.when(step >= 2)
    def _wait_send():
        o_copy(step, slot).wait()

    first = start + step * bsz
    chunk = first // chunk_size
    dense = chunks_ref[2 * chunk] != 0
    seq = chunks_ref[2 * chunk + 1]

    @pl.when(dense & (built_ref[0] != seq))
    def _build():
        build(seq, sequence_prefix(chunk, seq))

    @pl.when(jnp.logical_not(dense))
    def _pass_through():
        # A sparse chunk inside the row range: its rows already hold their
        # outputs.
        bo[slot] = bq[slot]

    @pl.when(dense)
    def _attend():
        # q_pe columns in kt_ref's ROPE byte order (column 4 w + b = dim 16 b + w),
        # by an exact permutation matmul.
        dim = lax.broadcasted_iota(jnp.int32, (ROPE_DIM, ROPE_DIM), 0)
        col = lax.broadcasted_iota(jnp.int32, (ROPE_DIM, ROPE_DIM), 1)
        perm = (dim == ROPE_WORDS * (col % 4) + col // 4).astype(q_ref.dtype)
        q_pe = jnp.dot(
            bq_pe[slot].reshape(rows, ROPE_DIM),
            perm,
            preferred_element_type=jnp.float32,
        )
        q_ref[:, pl.ds(0, NOPE_DIM)] = bq[slot].reshape(rows, NOPE_DIM)
        q_ref[:, pl.ds(NOPE_DIM, ROPE_DIM)] = q_pe.astype(q_ref.dtype)
        q_ref[:, pl.ds(NOPE_DIM + ROPE_DIM, HEAD_DIM - NOPE_DIM - ROPE_DIM)] = (
            jnp.zeros((rows, HEAD_DIM - NOPE_DIM - ROPE_DIM), q_ref.dtype)
        )

        longest = jnp.int32(0)
        row_query = lax.broadcasted_iota(jnp.int32, (rows, 1), 0) // num_heads
        row_len = jnp.zeros((rows, 1), jnp.int32)
        for i in range(bsz):
            # Padding rows may carry any kv_len; keys past L were never unpacked.
            kv_len = jnp.minimum(kv_lens_ref[first + i], built_ref[1])
            longest = jnp.maximum(longest, kv_len)
            row_len = jnp.where(row_query == i, kv_len, row_len)
        # At least one block, so a batch of padding rows (kv_len 0) still sums a
        # finite softmax, as the gather path does for them.
        num_blocks = jnp.maximum((longest + KV_BLOCK - 1) // KV_BLOCK, 1)

        def lane_fold(x, op):
            out = x[:, :128]
            for t in range(1, KV_BLOCK // 128):
                out = op(out, x[:, t * 128 : (t + 1) * 128])
            return out

        m_ref[...] = jnp.full((rows, 128), f32_min, jnp.float32)

        def score(blk, carry):
            cols = pl.ds(pl.multiple_of(blk * KV_BLOCK, KV_BLOCK), KV_BLOCK)
            s = jnp.dot(q_ref[...], kt_ref[:, cols], preferred_element_type=jnp.float32)
            s *= sm_scale
            if k_scale != 1.0:
                s *= k_scale
            # Mask scores past each row's kv_len, as the gather path does.
            token = blk * KV_BLOCK + _block_tokens((1, KV_BLOCK), 1)
            s = jnp.where(token < row_len, s, f32_min)
            s_ref[:, cols] = s
            m_ref[...] = jnp.maximum(m_ref[...], lane_fold(s, jnp.maximum))
            return carry

        lax.fori_loop(0, num_blocks, score, 0)
        m_ref[...] = jnp.broadcast_to(
            jnp.max(m_ref[...], axis=1, keepdims=True), (rows, 128)
        )
        l_ref[...] = jnp.zeros((rows, 128), jnp.float32)
        acc_ref[...] = jnp.zeros((rows, NOPE_DIM), jnp.float32)

        def attend(blk, carry):
            cols = pl.ds(pl.multiple_of(blk * KV_BLOCK, KV_BLOCK), KV_BLOCK)
            m = jnp.concatenate([m_ref[...]] * (KV_BLOCK // 128), 1)
            p = jnp.exp(s_ref[:, cols] - m)
            l_ref[...] += lane_fold(p, jnp.add)
            acc_ref[...] += jnp.dot(
                p, v_ref[cols, :], preferred_element_type=jnp.float32
            )
            return carry

        lax.fori_loop(0, num_blocks, attend, 0)
        pv = acc_ref[...]
        if k_scale != 1.0:
            pv *= k_scale
        l_sum = jnp.sum(l_ref[...], axis=1, keepdims=True)
        # As the gather path's attention_step2_pv.
        if bo.dtype == jnp.float32:
            out = lax.div(pv, l_sum)
        else:
            out = (pv * pl.reciprocal(l_sum, approx=True)).astype(bo.dtype)
        bo[slot] = out.reshape(bsz, num_heads, NOPE_DIM)

    o_copy(step, slot).start()

    @pl.when(step == num_steps - 1)
    def _epilogue():
        o_copy(step, slot).wait()

        @pl.when(num_steps >= 2)
        def _():
            o_copy(step, 1 - slot).wait()


def dense_prefix_attention(
    q: jax.Array,  # [max_num_tokens, num_heads, 512], aliased with the output
    q_pe: jax.Array,  # [max_num_tokens, num_heads, 64]
    cache_nope: jax.Array,  # u32[pages, page_size, 128]
    cache_rope: jax.Array,  # u32[pages, page_size / 8, 128]
    kv_lens: jax.Array,  # i32[max_num_tokens]
    page_indices: jax.Array,  # i32[max_num_seqs * pages_per_seq]
    chunks: jax.Array,  # i32[2 * max_num_tokens / chunk_size]
    meta: jax.Array,  # i32[3]
    *,
    topk: int,
    pages_per_seq: int,
    sm_scale: float,
    k_scale: float,
    batch_size: int,
    chunk_size: int,
    vmem_limit_bytes: int,
) -> jax.Array:
    """Attends the dense chunks among rows `[meta[0], meta[0] + meta[1])` of `q`.

    Chunk `c` (`chunk_size` rows) is dense when `chunks[2 c]` is nonzero: each
    of its rows `t` then attends the first `kv_lens[t]` positions of sequence
    `chunks[2 c + 1]` (page-table row at `chunks[2 c + 1] * pages_per_seq`).
    Rows from `meta[2]` on are padding: they bound nothing, and their kv_lens
    are clamped. The keys are unpacked again whenever the sequence changes.
    Other chunks of the range and rows outside it keep their values.
    `meta[1]` must be a multiple of `batch_size`; zero leaves `q` as it is.
    """
    num_heads = q.shape[1]
    page_size = cache_nope.shape[1]
    grid = (meta[1] // batch_size,)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    rows = batch_size * num_heads
    scratch_shapes = [
        pltpu.VMEM((topk, 128), cache_nope.dtype),
        pltpu.VMEM((topk // ROPE_TOKENS_PER_ROW, 128), cache_rope.dtype),
        pltpu.VMEM((topk, NOPE_DIM), jnp.float8_e4m3fn),
        pltpu.VMEM((HEAD_DIM, topk), jnp.float8_e4m3fn),
        pltpu.VMEM((2, batch_size, num_heads, NOPE_DIM), q.dtype),
        pltpu.VMEM((2, batch_size, num_heads, ROPE_DIM), q_pe.dtype),
        pltpu.VMEM((2, batch_size, num_heads, NOPE_DIM), q.dtype),
        pltpu.VMEM((rows, HEAD_DIM), q.dtype),
        pltpu.VMEM((rows, topk), jnp.float32),
        pltpu.VMEM((rows, NOPE_DIM), jnp.float32),
        pltpu.VMEM((rows, 128), jnp.float32),
        pltpu.VMEM((rows, 128), jnp.float32),
        pltpu.SemaphoreType.DMA((2, 2)),
        pltpu.SemaphoreType.DMA((topk // KV_BLOCK, 2)),
        pltpu.SMEM((2,), jnp.int32),
    ]
    name = f"MLA-dense-prefix-p_{page_size}-bz_{batch_size}"
    kernel = pl.pallas_call(
        functools.partial(
            _kernel,
            pages_per_seq=pages_per_seq,
            sm_scale=sm_scale,
            k_scale=k_scale,
            batch_size=batch_size,
            chunk_size=chunk_size,
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=4,
            in_specs=[hbm] * 4,
            out_specs=hbm,
            grid=grid,
            scratch_shapes=scratch_shapes,
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=vmem_limit_bytes,
            disable_bounds_checks=True,
        ),
        out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
        input_output_aliases={4: 0},
        name=name,
    )
    return jax.named_scope(name)(kernel)(
        kv_lens, page_indices, chunks, meta, q, q_pe, cache_nope, cache_rope
    )
