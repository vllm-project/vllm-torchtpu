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
"""Dense causal attention for NoPE sparse-MLA rows that selected every key.

A top-k row at a position below the indexer's width selects every causal key:
its `kv_len` valid entries are exactly positions `[0, kv_len)`. Gathering
those keys row by row (the sparse kernel) moves `topk` cache rows per query;
here a tile of consecutive query rows streams the sequence's cache pages once
and masks causally, as dense paged attention does. Same keys and softmax; the
softmax is accumulated online across pages.

Reads the SparseCore NoPE cache layout (`u32[pages, page_size, 128]`, one
512-byte fp8 latent per token) and writes rows in place of the query buffer.
"""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.mla import kv_cache_utils

DEFAULT_QUERY_TILE = 128
_MASK_VALUE = jnp.finfo(jnp.float32).min


def _causal_dense_kernel(
    # Scalar prefetch.
    first_row_ref,  # i32[max_num_seqs]: first dense row of each sequence
    num_rows_ref,  # i32[max_num_seqs]: dense rows of each sequence (0: none)
    first_kv_len_ref,  # i32[max_num_seqs]: kv_len of the first dense row
    page_indices_ref,  # i32[max_num_seqs * pages_per_seq]
    # Inputs.
    q_hbm_ref,  # [num_tokens, num_heads, head_dim], aliased with the output
    cache_hbm_ref,  # u32[total_pages * page_size, 128]
    # Output.
    o_hbm_ref,  # [num_tokens, num_heads, head_dim]
    # Scratch.
    q_vmem,  # [tq, num_heads, head_dim]
    o_vmem,  # [tq, num_heads, head_dim]
    kv_vmem,  # u32[2, page_size, 128]
    sems,  # DMA[3, 2]: q, kv (double buffered), o
    m_ref,  # f32[tq * num_heads, 128]
    l_ref,  # f32[tq * num_heads, 128]
    acc_ref,  # f32[tq * num_heads, head_dim]
    *,
    sm_scale: float,
    k_scale: float,
    tq: int,
    page_size: int,
    pages_per_seq: int,
):
    del q_hbm_ref  # aliased: read through o_hbm_ref, which holds the queries
    _, num_heads, head_dim = o_hbm_ref.shape
    nope_dim = kv_cache_utils.WORD_BYTES * kv_cache_utils.TILE_LANE_BYTES
    assert head_dim == nope_dim
    seq = pl.program_id(0)
    first = first_row_ref[seq]
    num_rows = num_rows_ref[seq]
    base_kv_len = first_kv_len_ref[seq]
    rows_per_tile = tq * num_heads
    packing = 4 // jnp.dtype(o_hbm_ref.dtype).itemsize
    assert num_heads % packing == 0

    def kv_copy(page, slot):
        physical = page_indices_ref[seq * pages_per_seq + page]
        return pltpu.make_async_copy(
            cache_hbm_ref.at[pl.ds(physical * page_size, page_size)],
            kv_vmem.at[slot],
            sems.at[1, slot],
        )

    def tile(t, carry):
        row0 = first + t * tq
        rows = jnp.minimum(tq, num_rows - t * tq)
        # kv_len of this tile's last row bounds the pages it reads.
        last_kv_len = base_kv_len + t * tq + rows - 1
        num_pages = (last_kv_len + page_size - 1) // page_size
        q_copy = pltpu.make_async_copy(
            o_hbm_ref.at[pl.ds(row0, rows)], q_vmem.at[pl.ds(0, rows)], sems.at[0, 0]
        )
        q_copy.start()
        kv_copy(0, 0).start()
        m_ref[...] = jnp.full_like(m_ref, _MASK_VALUE)
        l_ref[...] = jnp.zeros_like(l_ref)
        acc_ref[...] = jnp.zeros_like(acc_ref)
        q_copy.wait()
        # Head pairs packed in u32 words keep (rows, heads) one dense axis.
        q = pltpu.bitcast(
            q_vmem.bitcast(jnp.uint32).reshape(rows_per_tile // packing, head_dim)[...],
            q_vmem.dtype,
        )
        # kv_len of each (row, head) score row: rows advance one position each.
        row_kv_len = (
            base_kv_len
            + t * tq
            + lax.broadcasted_iota(jnp.int32, (tq, num_heads, page_size), 0)
        ).reshape(rows_per_tile, page_size)

        def page_step(p, carry):
            slot = p % 2

            @pl.when(p + 1 < num_pages)
            def _():
                kv_copy(p + 1, 1 - slot).start()

            kv_copy(p, slot).wait()
            # Same unpack as the sparse kernel's SparseCore layout.
            kv = pltpu.bitcast(kv_vmem[slot], jnp.uint8).reshape(page_size, nope_dim)
            kv = pltpu.bitcast(kv, jnp.float8_e4m3fn)
            key = p * page_size + lax.broadcasted_iota(jnp.int32, kv.shape, 0)
            # Bytes past the sequence may decode to NaN, and 0 * NaN poisons PV.
            kv = jnp.where(key < last_kv_len, kv, 0)

            s = jnp.einsum("nd,md->nm", q, kv, preferred_element_type=jnp.float32)
            s *= sm_scale
            if k_scale != 1.0:
                s *= k_scale
            key_pos = p * page_size + lax.broadcasted_iota(jnp.int32, s.shape, 1)
            s = jnp.where(key_pos < row_kv_len, s, _MASK_VALUE)

            m_prev = m_ref[...]
            m_curr = jnp.maximum(m_prev, jnp.max(s, axis=1, keepdims=True))
            m_ref[...] = m_curr
            probs = jnp.exp(s - m_curr[:, :1])
            pv = jnp.einsum("nm,md->nd", probs, kv, preferred_element_type=jnp.float32)
            if k_scale != 1.0:
                pv *= k_scale
            alpha = jnp.exp(m_prev - m_curr)
            l_ref[...] = alpha * l_ref[...] + jnp.sum(probs, axis=1, keepdims=True)
            acc_ref[...] = alpha[:, :1] * acc_ref[...] + pv
            return carry

        lax.fori_loop(0, num_pages, page_step, 0)
        out = acc_ref[...] * pl.reciprocal(l_ref[...][:, :1], approx=True)
        o_vmem.bitcast(jnp.uint32).reshape(rows_per_tile // packing, head_dim)[...] = (
            pltpu.bitcast(out.astype(o_vmem.dtype), jnp.uint32)
        )
        o_copy = pltpu.make_async_copy(
            o_vmem.at[pl.ds(0, rows)], o_hbm_ref.at[pl.ds(row0, rows)], sems.at[2, 0]
        )
        o_copy.start()
        o_copy.wait()
        return carry

    lax.fori_loop(0, (num_rows + tq - 1) // tq, tile, 0)


@functools.partial(
    jax.jit, static_argnames=("sm_scale", "k_scale", "tq", "vmem_limit_bytes")
)
def causal_dense_nope_attention(
    out: jax.Array,  # [num_tokens, num_heads, 512]: queries of the dense rows
    cache_kv_nope: jax.Array,  # u32[total_pages, page_size, 128]
    first_row: jax.Array,  # i32[max_num_seqs]
    num_rows: jax.Array,  # i32[max_num_seqs]
    first_kv_len: jax.Array,  # i32[max_num_seqs]
    page_indices: jax.Array,  # i32[max_num_seqs * pages_per_seq]
    *,
    sm_scale: float,
    k_scale: float = 1.0,
    tq: int = DEFAULT_QUERY_TILE,
    vmem_limit_bytes: int = 100 * 1024 * 1024,
) -> jax.Array:
    """Attends rows `[first_row[s], first_row[s] + num_rows[s])` of each
    sequence `s` to keys `[0, kv_len)` of its pages, in place.

    Row `first_row[s] + i` has `kv_len = first_kv_len[s] + i`. Rows outside
    those ranges keep their values in `out`, so the caller may fill them by
    other means before or after.
    """
    num_tokens, num_heads, head_dim = out.shape
    total_pages, page_size, lanes = cache_kv_nope.shape
    if cache_kv_nope.dtype != jnp.uint32 or lanes != 128:
        raise ValueError("the NoPE cache must be u32[pages, page_size, 128]")
    max_num_seqs = first_row.shape[0]
    if page_indices.shape[0] % max_num_seqs:
        raise ValueError("page_indices must hold whole per-sequence rows")
    pages_per_seq = page_indices.shape[0] // max_num_seqs
    kernel = functools.partial(
        _causal_dense_kernel,
        sm_scale=sm_scale,
        k_scale=k_scale,
        tq=tq,
        page_size=page_size,
        pages_per_seq=pages_per_seq,
    )
    scores_rows = tq * num_heads
    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=4,
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            grid=(max_num_seqs,),
            scratch_shapes=[
                pltpu.VMEM((tq, num_heads, head_dim), out.dtype),
                pltpu.VMEM((tq, num_heads, head_dim), out.dtype),
                pltpu.VMEM((2, page_size, 128), jnp.uint32),
                pltpu.SemaphoreType.DMA((3, 2)),
                pltpu.VMEM((scores_rows, 128), jnp.float32),
                pltpu.VMEM((scores_rows, 128), jnp.float32),
                pltpu.VMEM((scores_rows, head_dim), jnp.float32),
            ],
        ),
        out_shape=jax.ShapeDtypeStruct(out.shape, out.dtype),
        input_output_aliases={4: 0},
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=vmem_limit_bytes,
        ),
        name="MLA-causal-dense-nope",
    )(
        first_row,
        num_rows,
        first_kv_len,
        page_indices,
        out,
        cache_kv_nope.reshape(total_pages * page_size, 128),
    )


def plan_causal_dense_rows(
    topk_indices: jax.Array,  # i32[num_tokens, topk], -1 padded
    kv_lens: jax.Array,  # i32[num_tokens]: valid entries per row
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    token_end: jax.Array,  # i32[]: rows at or past it are padding
    *,
    chunk_size: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Which `chunk_size`-row chunks to attend densely instead of sparsely.

    A row selected every causal key when its `kv_len` valid entries end at
    position `kv_len - 1` (a top-k holds distinct positions). A chunk whose
    real rows all did is dense. Returns `(chunk_dense, first_row, num_rows,
    first_kv_len)`: the per-chunk flags and, per sequence, the contiguous run
    of its rows in dense chunks with the `kv_len` of the first, as
    `causal_dense_nope_attention` takes them. When a sequence's dense rows are
    not one run of consecutive positions, nothing is dense.
    """
    num_tokens = topk_indices.shape[0]
    max_num_seqs = cu_q_lens.shape[0] - 1
    num_chunks = (num_tokens + chunk_size - 1) // chunk_size
    rows = jnp.arange(num_tokens, dtype=jnp.int32)
    real = rows < token_end
    all_keys = (kv_lens > 0) & (jnp.max(topk_indices, axis=1) == kv_lens - 1)
    chunk_of_row = rows // chunk_size
    chunk_dense = (
        jax.ops.segment_min(
            (all_keys | ~real).astype(jnp.int32), chunk_of_row, num_chunks
        )
        > 0
    )
    dense = chunk_dense[chunk_of_row] & real
    seq_of_row = jnp.repeat(
        jnp.arange(max_num_seqs, dtype=jnp.int32),
        cu_q_lens[1:] - cu_q_lens[:-1],
        total_repeat_length=num_tokens,
    )

    def per_seq(op, values, fill):
        return op(jnp.where(dense, values, fill), seq_of_row, max_num_seqs)

    big = jnp.iinfo(jnp.int32).max
    num_rows = jax.ops.segment_sum(dense.astype(jnp.int32), seq_of_row, max_num_seqs)
    first_row = per_seq(jax.ops.segment_min, rows, big)
    last_row = per_seq(jax.ops.segment_max, rows, -1)
    # Consecutive rows of a sequence advance one position each.
    offset = kv_lens - rows
    consistent = jnp.all(
        (num_rows == 0)
        | (
            (last_row - first_row + 1 == num_rows)
            & (
                per_seq(jax.ops.segment_min, offset, big)
                == per_seq(jax.ops.segment_max, offset, -big)
            )
        )
    )
    chunk_dense &= consistent
    num_rows = jnp.where(consistent, num_rows, 0)
    first_row = jnp.where(num_rows > 0, first_row, 0)
    first_kv_len = kv_lens[first_row]
    return chunk_dense, first_row, num_rows, first_kv_len
