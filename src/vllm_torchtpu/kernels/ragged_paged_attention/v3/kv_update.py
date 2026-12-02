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
"""Standalone in-place Pallas DMA kernel for RPAv3 KV-cache writes.

Used by single-layer MTP KV-only fill so non-tip tokens can populate the 5D
HEAD_ALONG_SUBLANE KV cache without running Q projections, attention, o_proj,
MLP, or TP AllReduces. Operates directly on the raw 5D kv_cache via
input_output_aliases so XLA performs zero full-pool copies.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.ragged_paged_attention.v3.kernel import merge_kv
from vllm_torchtpu.kernels.ragged_paged_attention.v3.util import (
    align_to,
    get_dtype_packing,
    get_tpu_version,
)


def _kv_cache_update_pallas_kernel(
    kv_lens_ref,
    page_indices_ref,
    cu_q_lens_ref,
    distribution_ref,
    kv_cache_hbm_ref,
    merged_kv_hbm_ref,
    out_kv_cache_hbm_ref,
    vmem_x2_ref,
    sems_ref,
    *,
    page_size: int,
    pages_per_seq: int,
    chunk_tokens: int,
):
    del kv_cache_hbm_ref  # Aliased in-place to out_kv_cache_hbm_ref.
    cache_shape = out_kv_cache_hbm_ref.shape
    flat_cache_ref = out_kv_cache_hbm_ref.reshape(
        cache_shape[0] * cache_shape[1], *cache_shape[2:]
    )
    num_seqs = distribution_ref[2]

    def _cdiv(a, b):
        return (a + b - 1) // b

    def _start_read(sem_idx, src_tok, sz):
        pltpu.make_async_copy(
            merged_kv_hbm_ref.at[pl.ds(src_tok, sz)],
            vmem_x2_ref.at[sem_idx, pl.ds(0, sz)],
            sems_ref.at[0, sem_idx],
        ).start()

    def _wait_read(sem_idx, sz):
        dst = vmem_x2_ref.at[sem_idx, pl.ds(0, sz)]
        pltpu.make_async_copy(dst, dst, sems_ref.at[0, sem_idx]).wait()

    def _start_write(sem_idx, v_off, dst_slot, sz):
        pltpu.make_async_copy(
            vmem_x2_ref.at[sem_idx, pl.ds(v_off, sz)],
            flat_cache_ref.at[pl.ds(dst_slot, sz)],
            sems_ref.at[1, sem_idx],
        ).start()

    def _wait_write(sem_idx, sz):
        dst = flat_cache_ref.at[pl.ds(0, sz)]
        pltpu.make_async_copy(dst, dst, sems_ref.at[1, sem_idx]).wait()

    def _seq_body(s, state):
        buf_idx, pend0, pend1 = state
        q_start = cu_q_lens_ref[s]
        q_end = cu_q_lens_ref[s + 1]
        q_len = q_end - q_start
        kv_len = kv_lens_ref[s]
        kv_start = kv_len - q_len
        num_chunks = _cdiv(q_len, chunk_tokens)

        def _chunk_body(c, c_state):
            c_buf_idx, c_pend0, c_pend1 = c_state
            tok_off = c * chunk_tokens
            cur_sz = jnp.minimum(chunk_tokens, q_len - tok_off)
            prev_pend = jnp.where(c_buf_idx == 0, c_pend0, c_pend1)

            @pl.when(prev_pend > 0)
            def _wait_prev():
                _wait_write(c_buf_idx, prev_pend)

            c_pend0 = jnp.where(c_buf_idx == 0, 0, c_pend0)
            c_pend1 = jnp.where(c_buf_idx == 1, 0, c_pend1)

            @pl.when(cur_sz > 0)
            def _transfer_chunk():
                _start_read(c_buf_idx, q_start + tok_off, cur_sz)
                _wait_read(c_buf_idx, cur_sz)
                abs_kv_start = kv_start + tok_off
                p_start = abs_kv_start // page_size
                p_end = _cdiv(abs_kv_start + cur_sz, page_size)
                init_ignore = abs_kv_start % page_size
                seq_page_base = s * pages_per_seq + p_start

                def _page_body(pi, p_state):
                    rem, v_off, ignore = p_state
                    sz = jnp.minimum(page_size - ignore, rem)
                    page_id = page_indices_ref[seq_page_base + pi]
                    _start_write(
                        c_buf_idx,
                        v_off,
                        page_id * page_size + ignore,
                        sz,
                    )
                    return rem - sz, v_off + sz, 0

                jax.lax.fori_loop(
                    0,
                    p_end - p_start,
                    _page_body,
                    (cur_sz, 0, init_ignore),
                    unroll=False,
                )

            c_pend0 = jnp.where(c_buf_idx == 0, cur_sz, c_pend0)
            c_pend1 = jnp.where(c_buf_idx == 1, cur_sz, c_pend1)
            return 1 - c_buf_idx, c_pend0, c_pend1

        return jax.lax.fori_loop(
            0, num_chunks, _chunk_body, (buf_idx, pend0, pend1), unroll=False
        )

    _, pend0, pend1 = jax.lax.fori_loop(
        0,
        num_seqs,
        _seq_body,
        (jnp.int32(0), jnp.int32(0), jnp.int32(0)),
        unroll=False,
    )

    @pl.when(pend0 > 0)
    def _flush0():
        _wait_write(0, pend0)

    @pl.when(pend1 > 0)
    def _flush1():
        _wait_write(1, pend1)


def pallas_kv_cache_update(
    kv_cache: jax.Array,  # [num_pages, page_size, heads_x2_div_pack, pack, head_dim]
    k: jax.Array,  # [max_num_tokens, actual_num_kv_heads, actual_head_dim]
    v: jax.Array,  # [max_num_tokens, actual_num_kv_heads, actual_head_dim]
    kv_lens: jax.Array,  # i32[max_num_seqs]
    page_indices: jax.Array,  # i32[max_num_seqs * pages_per_seq]
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    distribution: jax.Array,  # i32[3]
    *,
    chunk_tokens: int = 256,
) -> jax.Array:
    """Write ragged `(k, v)` tokens into a 5D RPAv3 KV cache in-place."""
    if kv_cache.ndim != 5:
        raise ValueError(
            f"Expected 5D HEAD_ALONG_SUBLANE kv_cache, got {kv_cache.shape=}"
        )
    if k.shape != v.shape or k.ndim != 3:
        raise ValueError(f"Expected matching 3D k/v shapes, got {k.shape=}, {v.shape=}")
    if k.dtype != v.dtype or k.dtype != kv_cache.dtype:
        raise ValueError(f"Dtype mismatch: {k.dtype=}, {v.dtype=}, {kv_cache.dtype=}")
    if cu_q_lens.shape != (kv_lens.shape[0] + 1,):
        raise ValueError(
            f"Expected cu_q_lens shape ({kv_lens.shape[0] + 1},), "
            f"got {cu_q_lens.shape=}"
        )
    if distribution.shape != (3,):
        raise ValueError(f"Expected distribution shape (3,), got {distribution.shape=}")

    merged_kv = merge_kv(k, v)
    if merged_kv.shape[-3:] != kv_cache.shape[-3:]:
        raise ValueError(
            f"Incompatible merged_kv shape {merged_kv.shape} "
            f"for kv_cache {kv_cache.shape}"
        )

    _, page_size, heads_div_pack, kv_packing, head_dim = kv_cache.shape
    actual_kv_packing = get_dtype_packing(kv_cache.dtype)
    if kv_packing != actual_kv_packing:
        raise ValueError(
            f"Expected {kv_packing=} to match {actual_kv_packing=} "
            f"for {kv_cache.dtype=}"
        )
    if align_to(k.shape[1] * 2, kv_packing) != heads_div_pack * kv_packing:
        raise ValueError(
            f"Incompatible kv heads {k.shape[1]} for kv_cache shape {kv_cache.shape}"
        )

    max_num_seqs = kv_lens.shape[0]
    if page_indices.ndim != 1 or page_indices.shape[0] % max_num_seqs != 0:
        raise ValueError(
            f"Expected 1D page_indices divisible by {max_num_seqs=}, "
            f"got {page_indices.shape=}"
        )
    pages_per_seq = page_indices.shape[0] // max_num_seqs
    chunk_tokens = max(1, min(chunk_tokens, max(1, k.shape[0])))

    vmem_buf = pltpu.VMEM(
        (2, chunk_tokens, heads_div_pack, kv_packing, head_dim),
        kv_cache.dtype,
    )
    tpu_version = get_tpu_version()
    out_shape = (
        pltpu.HBM(shape=kv_cache.shape, dtype=kv_cache.dtype)
        if tpu_version >= 7
        else jax.ShapeDtypeStruct(shape=kv_cache.shape, dtype=kv_cache.dtype)
    )
    kernel = pl.pallas_call(
        functools.partial(
            _kv_cache_update_pallas_kernel,
            page_size=page_size,
            pages_per_seq=pages_per_seq,
            chunk_tokens=chunk_tokens,
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=4,
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
                pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM),
            grid=(1,),
            scratch_shapes=[
                vmem_buf,
                pltpu.SemaphoreType.DMA((2, 2)),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            disable_bounds_checks=True,
            disable_semaphore_checks=True,
        ),
        out_shape=out_shape,
        input_output_aliases={4: 0},
        name="pallas_kv_cache_update",
    )
    if tpu_version >= 7:
        return kernel(
            kv_lens,
            page_indices,
            cu_q_lens,
            distribution,
            pltpu.with_memory_space_constraint(kv_cache, pltpu.HBM),
            pltpu.with_memory_space_constraint(merged_kv, pltpu.HBM),
        )
    return kernel(kv_lens, page_indices, cu_q_lens, distribution, kv_cache, merged_kv)
