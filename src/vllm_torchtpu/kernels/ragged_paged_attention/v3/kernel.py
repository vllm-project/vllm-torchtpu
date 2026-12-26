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
"""TPU-Friendly Ragged Paged Attention kernel.

This kernel offers a highly optimized implementation of ragged paged attention,
specifically designed for TPU and compatible with a wide range of model
specifications. It supports mixed prefill and decoding, enhancing throughput
during inference.
"""

import functools
import math
from enum import Enum
from typing import Any, cast

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.ragged_paged_attention.v3.util import (
    align_to,
    cdiv,
    get_dtype_packing,
    get_tpu_version,
    next_power_of_2,
)


class RpaCase(Enum):
    """Represents the different cases for Ragged Paged Attention.

    - DECODE: Sequences are in decode-only mode (q_len = 1).
    - PREFILL: Sequences are in prefill-only mode (q_len > 1, static).
    - MIXED: Sequences can be a mix of prefill and decode (q_len > 1, dynamic).
    """

    DECODE = 0
    PREFILL = 1
    MIXED = 2

    @property
    def symbol(self):
        return {
            RpaCase.DECODE: "d",
            RpaCase.PREFILL: "p",
            RpaCase.MIXED: "m",
        }[self]

    def get_range(self, distribution):
        assert distribution.shape == (3,)
        if self == RpaCase.DECODE:
            return 0, distribution[0]
        elif self == RpaCase.PREFILL:
            return distribution[0], distribution[1]
        elif self == RpaCase.MIXED:
            return distribution[1], distribution[2]
        else:
            raise ValueError(f"Unsupported RPA case: {self}")


def ref_ragged_paged_attention(
    queries: jax.Array,  # [max_num_tokens, actual_num_q_heads, actual_head_dim]
    keys: jax.Array,  # [max_num_tokens, actual_num_kv_heads, actual_head_dim]
    values: jax.Array,  # [max_num_tokens, actual_num_kv_heads, actual_head_dim]
    # [total_num_pages, page_size, num_kv_heads_x2 // kv_packing, kv_packing, head_dim]
    kv_cache: jax.Array,
    kv_lens: jax.Array,  # i32[max_num_seqs]
    page_indices: jax.Array,  # i32[max_num_seqs * pages_per_seq]
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    distribution: jax.Array,  # i32[3]
    *,
    use_causal_mask: bool = True,
    skip_kv_mask: bool = False,
    skip_kv_update: bool = False,
    sm_scale: float = 1.0,
    sliding_window: int | None = None,
    soft_cap: float | None = None,
    out_dtype: Any = None,
    mask_value: float | None = None,
    q_scale: float | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
):
    if out_dtype is None:
        out_dtype = jnp.float32 if queries.dtype == jnp.float32 else jnp.bfloat16

    if mask_value is None:
        # We do not set to -inf directly because (-inf) - (-inf) is nan.
        mask_value = cast(float, jnp.finfo(out_dtype).min)
    dynamic_validate_inputs(
        queries,
        keys,
        values,
        kv_cache,
        kv_lens,
        page_indices,
        cu_q_lens,
        distribution,
        use_causal_mask=use_causal_mask,
        skip_kv_mask=skip_kv_mask,
        sm_scale=sm_scale,
        sliding_window=sliding_window,
        soft_cap=soft_cap,
        out_dtype=out_dtype,
        mask_value=mask_value,
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
    )
    actual_head_dim = queries.shape[2]
    actual_num_q_heads = queries.shape[1]
    actual_num_kv_heads = keys.shape[1]
    merged_kv = merge_kv(keys, values)
    assert merged_kv.shape[-3:] == kv_cache.shape[-3:]

    _, page_size, num_kv_heads_x2_per_kv_packing, kv_packing, head_dim = kv_cache.shape
    num_kv_heads_x2 = num_kv_heads_x2_per_kv_packing * kv_packing
    assert num_kv_heads_x2 % 2 == 0
    assert actual_num_q_heads % actual_num_kv_heads == 0
    assert head_dim % 128 == 0
    assert get_dtype_packing(kv_cache.dtype) == kv_packing
    assert num_kv_heads_x2 == align_to(actual_num_kv_heads * 2, kv_packing)
    actual_num_q_heads_per_kv_head = actual_num_q_heads // actual_num_kv_heads
    max_num_seqs = kv_lens.shape[0]
    num_page_indices = page_indices.shape[0]
    assert num_page_indices % max_num_seqs == 0
    pages_per_seq = num_page_indices // max_num_seqs
    outputs = []

    for i in range(distribution[-1]):
        q_start = cu_q_lens[i]
        q_end = cu_q_lens[i + 1]
        q_len = q_end - q_start

        kv_len = kv_lens[i]
        indices_start = i * pages_per_seq
        indices_end = indices_start + cdiv(kv_len, page_size)
        indices = page_indices[indices_start:indices_end]
        q = queries[q_start:q_end, :, :actual_head_dim]

        # Update the kv cache.
        assert kv_len - q_len >= 0
        gathered_kv = kv_cache[indices]
        gathered_shape = gathered_kv.shape
        gathered_kv = gathered_kv.reshape(-1, *gathered_shape[-3:])
        if not skip_kv_update:
            # KV-sharing (cross-layer) layers reuse the target layer's K/V that
            # is already present in the (shared) cache, so they must neither
            # insert their own K/V nor write the cache back.
            gathered_kv = gathered_kv.at[kv_len - q_len : kv_len].set(
                merged_kv[q_start:q_end]
            )
            kv_cache = kv_cache.at[indices].set(gathered_kv.reshape(gathered_shape))

        kv = gathered_kv.reshape(-1, num_kv_heads_x2, head_dim)[
            :, : actual_num_kv_heads * 2, :
        ].reshape(-1, actual_num_kv_heads, head_dim * 2)
        k = kv[:kv_len, :, :head_dim][:, :, :actual_head_dim]
        v = kv[:kv_len, :, head_dim:][:, :, :actual_head_dim]
        k = jnp.repeat(k, actual_num_q_heads_per_kv_head, axis=1)
        v = jnp.repeat(v, actual_num_q_heads_per_kv_head, axis=1)

        if q_scale is not None:
            q = q / q_scale
            if jnp.issubdtype(k.dtype, jnp.floating):
                dtype_info = jnp.finfo(k.dtype)
                minval = float(dtype_info.min)
                maxval = float(dtype_info.max)
                q = jnp.clip(q, min=minval, max=maxval)
            q = q.astype(k.dtype)

        attn = jnp.einsum(
            "qhd,khd->hqk", q, k, preferred_element_type=jnp.float32
        ).astype(out_dtype)
        attn *= sm_scale
        if k_scale is not None:
            attn *= k_scale
        if q_scale is not None:
            attn *= q_scale
        if soft_cap is not None:
            attn = soft_cap * jnp.tanh(attn / soft_cap)

        if use_causal_mask:
            q_span = (kv_len - q_len) + jax.lax.broadcasted_iota(
                jnp.int32, attn.shape, 1
            )
            kv_span = jax.lax.broadcasted_iota(jnp.int32, attn.shape, 2)
            mask = q_span >= kv_span
            if sliding_window is not None:
                mask = jnp.logical_and(mask, q_span < kv_span + sliding_window)
            attn = jnp.where(mask, attn, mask_value)
        attn = jax.nn.softmax(attn, axis=-1).astype(v.dtype)

        out = jnp.einsum("hqk,khd->qhd", attn, v).astype(out_dtype)
        if v_scale is not None:
            out *= v_scale

        outputs.append(out)

    result = jnp.concatenate(outputs, axis=0)
    return result, kv_cache


def get_smem_estimate_bytes(max_num_seqs, pages_per_seq):
    total_bits = (
        # kv_lens_ref: i32[max_num_seqs]
        align_to(max_num_seqs, 128) * 32
        +
        # page_indices_ref: i32[max_num_seqs * pages_per_seq]
        align_to(max_num_seqs * pages_per_seq, 128) * 32
        +
        # cu_q_lens_ref: i32[max_num_seqs + 1]
        align_to(max_num_seqs + 1, 128) * 32
        +
        # distribution_ref: i32[3]
        128 * 32
        +
        # sem_ids_ref: i32[3]
        128 * 32
        +
        # bo_ids_ref: i32[4]
        128 * 32
        +
        # bkv_update_ids_ref: i32[6]
        128 * 32
    )
    return cdiv(total_bits, 8)


def get_vmem_estimate_bytes(
    actual_num_kv_heads,
    actual_num_q_heads_per_kv_head,
    actual_head_dim,
    bq_sz,
    bkv_sz,
    q_dtype,
    kv_dtype,
):
    q_packing = get_dtype_packing(q_dtype)
    kv_packing = get_dtype_packing(kv_dtype)
    num_q_heads_per_kv_head = align_to(actual_num_q_heads_per_kv_head, q_packing)
    bkv_stride = cdiv(actual_num_kv_heads * 2, kv_packing)
    if has_bank_conflicts(bkv_stride):
        bkv_stride += 1
    head_dim = align_to(actual_head_dim, 128)

    total_bits = (
        # bkv_x2_ref
        (2 * bkv_sz * bkv_stride * kv_packing * head_dim) * (32 // kv_packing)
        +
        # bq_x2_ref + bo_x2_ref
        2
        * (2 * actual_num_kv_heads * bq_sz * num_q_heads_per_kv_head * head_dim)
        * (32 // q_packing)
        +
        # l_ref + m_ref
        2 * (actual_num_kv_heads * bq_sz * num_q_heads_per_kv_head * 128) * 32
        +
        # acc_ref
        (actual_num_kv_heads * bq_sz * num_q_heads_per_kv_head * head_dim) * 32
    )
    return cdiv(total_bits, 8)


def get_kv_cache_shape(
    total_num_pages,
    page_size,
    actual_num_kv_heads,
    actual_head_dim,
    kv_dtype,
):
    kv_packing = get_dtype_packing(kv_dtype)
    return (
        total_num_pages,
        page_size,
        align_to(actual_num_kv_heads * 2, kv_packing) // kv_packing,
        kv_packing,
        align_to(actual_head_dim, 128),
    )


def _ragged_paged_attention_kernel(*args, decode_page_table_dma=False, **kwargs):
    if decode_page_table_dma:
        # The page table comes in HBM after the scalar prefetches, and its SMEM copy
        # (see start_page_table_copy) and DMA semaphores after the other scratch.
        kv_lens, cu_q_lens, distribution, page_indices_hbm, *refs = args
        *refs, page_indices_smem, page_table_sems = refs
        args = (kv_lens, page_indices_smem, cu_q_lens, distribution, *refs)
        kwargs["page_table_dma"] = (page_indices_hbm, page_table_sems)
    if kwargs.get("decode_qkv"):
        # The new K|V rows have no input: a VMEM buffer the prologue fills from the
        # projection (see unpack_decode_qkv), the last of the other scratch, takes
        # their slot after the queries.
        *args, new_kv = args
        args = (*args[:5], new_kv, *args[5:])
    distribution_ref = args[3]
    start_seq_idx, end_seq_idx = kwargs["case"].get_range(distribution_ref)

    @pl.loop(start_seq_idx, end_seq_idx)
    def _(seq_idx):
        return _ragged_paged_attention_kernel_loop(
            seq_idx,
            *args,
            **kwargs,
        )

    if kwargs.get("decode_token_major_out"):
        # The epilogue writes the output; with no rows it never runs.
        o_ref = args[7]

        @pl.when(end_seq_idx == start_seq_idx)
        def _():
            o_ref[...] = jnp.zeros(o_ref.shape, o_ref.dtype)


def _ragged_paged_attention_kernel_loop(
    seq_idx,
    # Prefetch
    kv_lens_ref,  # [max_num_seqs]
    page_indices_ref,  # [max_num_seqs * pages_per_seq]
    cu_q_lens_ref,  # [max_num_seqs + 1]
    # TODO: merge these into one so we can save SMEM.
    distribution_ref,  # [3] (decode_end, prefill_end, mixed_end)
    # Input
    # [actual_num_kv_heads, max_num_tokens, num_q_heads_per_kv_head // q_packing,
    #     q_packing, head_dim]
    q_hbm_ref,
    # [max_num_tokens, num_kv_heads_x2 // kv_packing, kv_packing, head_dim]; in VMEM
    # with decode_qkv
    kv_hbm_ref,
    # [total_num_pages, page_size, num_kv_heads_x2 // kv_packing, kv_packing, head_dim]
    kv_cache_hbm_ref,
    # Output
    # [actual_num_kv_heads, max_num_tokens, num_q_heads_per_kv_head // q_packing,
    #     q_packing, head_dim]
    o_hbm_ref,
    # [total_num_pages, page_size, num_kv_heads_x2 // kv_packing, kv_packing, head_dim]
    updated_kv_cache_hbm_ref,
    # Scratch
    ## Add one extra to handle bank conflicts for strided load if needed.
    # [num_bkv_bufs, bkv_sz, num_kv_heads_x2 // kv_packing (+ 1), kv_packing, head_dim]
    bkv_x2_ref,
    # [num_bq_bufs, actual_num_kv_heads, bq_sz (max_num_seqs in batched decode),
    #     num_q_heads_per_kv_head // q_packing, q_packing, head_dim]
    bq_x2_ref,
    # [num_bq_bufs, actual_num_kv_heads, bq_sz (max_num_seqs in batched decode),
    #     num_q_heads_per_kv_head // q_packing, q_packing, head_dim]
    bo_x2_ref,
    sems,  # [4, max(num_bkv_bufs, num_bq_bufs)]
    l_ref,  # [actual_num_kv_heads, bq_sz * num_q_heads_per_kv_head, 128],
    m_ref,  # [actual_num_kv_heads, bq_sz * num_q_heads_per_kv_head, 128],
    acc_ref,  # [actual_num_kv_heads, bq_sz * num_q_heads_per_kv_head, head_dim],
    # SMEM, set in the prologue:
    sem_ids_ref,  # [3] (bq_sem_idx, bkv_sem_idx, bo_sem_idx)
    # [2 * num_bq_bufs] (seq_idx of each bo buffer, then bo_idx of each)
    bo_ids_ref,
    # [5 * num_bkv_bufs + 2] (seq_idx, offset, size and first page of the block of
    #     each bkv buffer's pending KV cache update, then the tokens its last decode
    #     block holds, one field after the other; then the seq_idx and block of the
    #     next decode block to fetch)
    bkv_update_ids_ref,
    # With decode_row_pairs: [head_dim, bkv_csz], a block's K transposed.
    *kt_scratch,
    use_causal_mask: bool = True,
    skip_kv_mask: bool = False,
    skip_kv_update: bool = False,
    sm_scale: float,
    sliding_window: int | None = None,
    soft_cap: float | None = None,
    mask_value: float | None = None,
    q_scale: float | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
    static_q_len: int | None = None,
    bq_sz,  # bq fetch size
    bkv_sz,  # bkv prefetch size
    bq_csz,  # bq compute size
    bkv_csz,  # bkv compute size
    case: RpaCase = RpaCase.MIXED,
    decode_row_pairs: bool = False,
    decode_token_major_out: bool = False,
    decode_qkv: bool = False,
    page_table_dma=None,
    debug_mode: bool = False,
):
    # decode_token_major_out: o_hbm_ref is [max_num_tokens, num q heads * head_dim]
    # in VMEM (see ragged_paged_attention).
    assert decode_token_major_out or q_hbm_ref.shape == o_hbm_ref.shape
    assert len(kt_scratch) == int(decode_row_pairs)
    kt_ref = kt_scratch[0] if decode_row_pairs else None

    if case == RpaCase.DECODE:
        use_causal_mask = False

    out_dtype = acc_ref.dtype
    if decode_qkv:
        # q_hbm_ref holds the step's qkv projection [max_num_tokens, (num q heads + 2)
        # * head_dim] in VMEM (see ragged_paged_attention's decode_qkv); the prologue
        # unpacks its queries into bq_x2_ref and merges its K|V rows into kv_hbm_ref.
        assert case == RpaCase.DECODE and decode_token_major_out
        max_num_tokens, qkv_width = q_hbm_ref.shape
        head_dim = kv_cache_hbm_ref.shape[-1]
        actual_num_kv_heads = 1
        q_packing = get_dtype_packing(q_hbm_ref.dtype)
        num_q_heads_per_kv_head_per_packing = bq_x2_ref.shape[3]
        assert qkv_width == (num_q_heads_per_kv_head_per_packing * q_packing + 2) * (
            head_dim
        )
    else:
        assert q_hbm_ref.shape[-1] == kv_cache_hbm_ref.shape[-1]
        (
            actual_num_kv_heads,
            max_num_tokens,
            num_q_heads_per_kv_head_per_packing,
            q_packing,
            head_dim,
        ) = q_hbm_ref.shape
    (
        total_num_pages,
        page_size,
        num_kv_heads_x2_per_kv_packing,
        kv_packing,
        _,
    ) = kv_cache_hbm_ref.shape
    bkv_stride = bkv_x2_ref.shape[2]
    assert bkv_stride in (
        num_kv_heads_x2_per_kv_packing,
        num_kv_heads_x2_per_kv_packing + 1,
    )
    max_num_seqs = kv_lens_ref.shape[0]
    num_page_indices = page_indices_ref.shape[0]
    assert num_page_indices % max_num_seqs == 0
    pages_per_seq = num_page_indices // max_num_seqs
    # num_kv_heads_x2 = num_kv_heads_x2_per_kv_packing * kv_packing
    num_q_heads_per_kv_head = num_q_heads_per_kv_head_per_packing * q_packing
    q_dtype = q_hbm_ref.dtype
    kv_dtype = kv_cache_hbm_ref.dtype
    assert o_hbm_ref.dtype == q_dtype
    assert get_dtype_packing(q_dtype) == q_packing
    assert get_dtype_packing(kv_dtype) == kv_packing
    assert head_dim % 128 == 0
    assert bkv_sz % page_size == 0
    bkv_p = bkv_sz // page_size
    num_bkv_bufs = bkv_x2_ref.shape[0]
    num_bq_bufs = bq_x2_ref.shape[0]
    start_seq_idx, end_seq_idx = case.get_range(distribution_ref)
    num_seqs = end_seq_idx - start_seq_idx

    q_start = cu_q_lens_ref[seq_idx]
    q_end = cu_q_lens_ref[seq_idx + 1]
    q_len = q_end - q_start
    kv_len = kv_lens_ref[seq_idx]
    kv_q_gap = kv_len - q_len
    cur_seq_start_bkv_idx = 0
    next_seq_start_bkv_idx = 0

    if sliding_window is not None:
        # TODO: can skip by page_size instead of bkv_sz.
        cur_seq_start_bkv_idx = jnp.maximum(kv_q_gap - sliding_window, 0) // bkv_sz
        next_seq_idx = jnp.minimum(seq_idx + 1, end_seq_idx - 1)
        next_q_start = cu_q_lens_ref[next_seq_idx]
        next_q_end = cu_q_lens_ref[next_seq_idx + 1]
        next_q_len = next_q_end - next_q_start
        next_kv_len = kv_lens_ref[next_seq_idx]
        next_kv_q_gap = next_kv_len - next_q_len
        next_seq_start_bkv_idx = (
            jnp.maximum(next_kv_q_gap - sliding_window, 0) // bkv_sz
        )

    def debug_print(msg, *args):
        if debug_mode:
            pl.debug_print(msg, *args)

    debug_print("[RPA debug] ======= In loop seq_idx={}", seq_idx)
    debug_print("[RPA debug] start_seq_idx={}", start_seq_idx)
    debug_print("[RPA debug] end_seq_idx={}", end_seq_idx)
    debug_print("[RPA debug] num_seqs={}", num_seqs)
    debug_print("[RPA debug] bkv_p={}", bkv_p)
    debug_print("[RPA debug] page_size={}", page_size)
    debug_print("[RPA debug] pages_per_seq={}", pages_per_seq)
    debug_print("[RPA debug] bkv_sz={}", bkv_sz)
    debug_print("[RPA debug] bq_sz={}", bq_sz)
    debug_print(f"[RPA debug] static_q_len={static_q_len}")
    debug_print("[RPA debug] q_start={}", q_start)
    debug_print("[RPA debug] q_end={}", q_end)
    debug_print("[RPA debug] q_len={}", q_len)
    debug_print("[RPA debug] kv_len={}", kv_len)
    debug_print("[RPA debug] kv_q_gap={}", kv_q_gap)
    debug_print(f"[RPA debug] sliding_window={sliding_window}")
    debug_print("[RPA debug] cur_seq_start_bkv_idx={}", cur_seq_start_bkv_idx)
    debug_print("[RPA debug] next_seq_start_bkv_idx={}", next_seq_start_bkv_idx)

    def flash_attention_step1_qk_softmax(
        q,  # [actual_bq_csz * num_q_heads_per_kv_head, head_dim]
        k,  # [bkv_csz, head_dim]
        v,  # [bkv_csz, head_dim]
        l_ref,  # [actual_bq_csz * num_q_heads_per_kv_head, 128]
        m_ref,  # [actual_bq_csz * num_q_heads_per_kv_head, 128]
        **kwargs,
    ):
        p, v, exp_m_diff, m_curr, l_curr = qk_softmax(
            q, k, v, m_ref[...], l_ref[...], **kwargs
        )
        m_ref[...] = m_curr
        l_ref[...] = l_curr
        return p, v, exp_m_diff

    def transposed_k(k):
        # K^T from the XLU, for the second row of a decode pair so it overlaps the
        # first row's MXU transposed load; the round trip through VMEM keeps Mosaic
        # from folding this transpose back into the dot.
        kt_ref[...] = pltpu.einshape("mn->nm", k)
        return kt_ref[...]

    def qk_softmax(
        q,  # [actual_bq_csz * num_q_heads_per_kv_head, head_dim]
        k,  # [bkv_csz, head_dim]
        v,  # [bkv_csz, head_dim]
        m_prev,  # [actual_bq_csz * num_q_heads_per_kv_head, 128]
        l_prev,  # [actual_bq_csz * num_q_heads_per_kv_head, 128]
        *,
        processed_q_len,
        processed_kv_len,
        effective_kv_len,
        mask_v=True,
        transpose_k=False,
        scores=None,
        apply_mask=True,
    ):
        """One flash attention step on values: (p, v, exp_m_diff, m, l).

        `apply_mask=False`: the caller knows every key of `k` is visible to every
        query row of `q` (no causal or length mask would drop any), so none is
        built; where they would all be true this is the same arithmetic. Not with a
        sliding window.

        `scores`: q.K^T (float32) computed by the caller, used in place of q and k's
        dot (q and k still give the shapes); not with q_scale, which scales q first."""
        assert len(q.shape) == 2
        assert q.shape[0] % num_q_heads_per_kv_head == 0
        assert q.shape[1] == head_dim
        actual_bq_csz = q.shape[0] // num_q_heads_per_kv_head
        assert k.shape == (bkv_csz, head_dim)
        assert v.shape == (bkv_csz, head_dim)
        assert l_prev.shape == (actual_bq_csz * num_q_heads_per_kv_head, 128)
        assert m_prev.shape == (actual_bq_csz * num_q_heads_per_kv_head, 128)
        assert k.dtype == v.dtype
        assert apply_mask or sliding_window is None

        # Follow FlashAttention-2 forward pass.
        if q_scale is not None:
            q = q / q_scale
            if jnp.issubdtype(k.dtype, jnp.floating):
                dtype_info = jnp.finfo(k.dtype)
                minval = float(dtype_info.min)
                maxval = float(dtype_info.max)
                q = jnp.clip(q, min=minval, max=maxval)
            q = q.astype(k.dtype)

        if scores is not None:
            assert q_scale is None
            s = scores
        elif transpose_k:
            s = jnp.matmul(q, transposed_k(k), preferred_element_type=jnp.float32)
        else:
            s = jnp.matmul(q, k.T, preferred_element_type=jnp.float32)
        s = s.astype(out_dtype)
        s *= sm_scale
        if k_scale is not None:
            s *= k_scale
        if q_scale is not None:
            s *= q_scale
        if soft_cap is not None:
            s = soft_cap * jnp.tanh(s / soft_cap)

        max_kv_len = pages_per_seq * page_size
        int_ty = jnp.int32
        packed_int16 = get_dtype_packing(q_dtype) != 1 and get_tpu_version() >= 6
        lim = 1 << 14
        if (
            packed_int16
            and case != RpaCase.DECODE
            and sliding_window is None
            and max(bq_csz, bkv_csz) < lim
        ):
            # Positions relative to the chunk's first key, clipped where the masks
            # stay the same, fit int16 at any kv length.
            int_ty = jnp.int16
            processed_q_len_int = jnp.clip(
                processed_q_len - processed_kv_len, -lim, lim
            ).astype(int_ty)
            processed_kv_len_int = jnp.int16(0)
            effective_kv_len_int = jnp.clip(
                effective_kv_len - processed_kv_len, -lim, lim
            ).astype(int_ty)
        else:
            if packed_int16 and max_kv_len <= jnp.iinfo(jnp.int16).max:
                int_ty = jnp.int16
            processed_q_len_int = processed_q_len.astype(int_ty)
            processed_kv_len_int = processed_kv_len.astype(int_ty)
            effective_kv_len_int = effective_kv_len.astype(int_ty)
        q_span = processed_q_len_int + (
            lax.broadcasted_iota(jnp.int32, s.shape, 0) // num_q_heads_per_kv_head
        ).astype(int_ty)
        k_span = processed_kv_len_int + lax.broadcasted_iota(int_ty, s.shape, 1)
        v_span = processed_kv_len_int + lax.broadcasted_iota(int_ty, v.shape, 0)

        mask = None
        if use_causal_mask:
            assert not skip_kv_mask
            mask = mask_and(mask, q_span >= k_span)

        if not skip_kv_mask:
            mask = mask_and(mask, k_span < effective_kv_len_int)
            if mask_v and apply_mask:
                v = jnp.where(v_span < effective_kv_len_int, v, 0.0)

        if sliding_window is not None:
            mask = mask_and(mask, q_span < k_span + sliding_window)

        if mask is not None and apply_mask:
            s = jnp.where(mask, s, cast(float, mask_value))

        s_rowmax = jnp.max(s, axis=1, keepdims=True)
        m_curr = jnp.maximum(m_prev, s_rowmax)
        p = jnp.exp(s - broadcast_minor(m_curr, s.shape))

        p_rowsum = jnp.sum(p, axis=1, keepdims=True, dtype=out_dtype)
        exp_m_diff = jnp.exp(m_prev - m_curr)
        l_curr = exp_m_diff * l_prev + p_rowsum

        return p, v, exp_m_diff, m_curr, l_curr

    def flash_attention_step2_pv(
        p,  # [actual_bq_csz * num_q_heads_per_kv_head, bkv_csz]
        v,  # [bkv_csz, head_dim]
        exp_m_diff,  # [actual_bq_csz * num_q_heads_per_kv_head, 128]
        o_ref,  # [actual_bq_csz * num_q_heads_per_kv_head, head_dim]
    ):
        assert len(p.shape) == 2
        assert p.shape[0] % num_q_heads_per_kv_head == 0
        assert p.shape[1] == bkv_csz
        actual_bq_csz = p.shape[0] // num_q_heads_per_kv_head
        assert v.shape == (bkv_csz, head_dim)
        assert exp_m_diff.shape == (actual_bq_csz * num_q_heads_per_kv_head, 128)
        assert o_ref.shape == (actual_bq_csz * num_q_heads_per_kv_head, head_dim)
        o_ref[...] = pv_update(p, v, exp_m_diff, o_ref[...])

    def pv_update(p, v, exp_m_diff, o_prev):
        pv = jnp.matmul(p, v, preferred_element_type=jnp.float32).astype(out_dtype)
        if v_scale is not None:
            pv *= v_scale
        return broadcast_minor(exp_m_diff, o_prev.shape) * o_prev + pv

    def _async_copy(src, dst, sem, wait):
        if debug_mode:
            # Skip DMA if debug mode is enabled.
            return
        cp = pltpu.make_async_copy(src, dst, sem)
        if wait:
            cp.wait()
        else:
            cp.start()

    def _fetch_bkv(seq_idx, bkv_idx, bkv_sem_idx, *, wait=False, kv_p_start=None):
        sem = sems.at[0, bkv_sem_idx]
        vmem_ref = bkv_x2_ref.at[bkv_sem_idx, :, :num_kv_heads_x2_per_kv_packing]

        cache_hbm_shape = kv_cache_hbm_ref.shape
        cache_hbm_ref = kv_cache_hbm_ref.reshape(
            cache_hbm_shape[0] * cache_hbm_shape[1], *cache_hbm_shape[2:]
        )
        kv_len = kv_lens_ref[seq_idx]
        if kv_p_start is None:
            kv_p_start = bkv_idx * bkv_p
        kv_len_start = kv_p_start * page_size
        q_start = cu_q_lens_ref[seq_idx]
        q_end = cu_q_lens_ref[seq_idx + 1]
        q_len = q_end - q_start

        kv_left = kv_len - kv_len_start
        if skip_kv_update:
            # KV-sharing layer: the target layer already wrote all kv (including
            # the current step's tokens) into the shared cache, so fetch every
            # token from the cache and write nothing back (bkv_sz_frm_new == 0,
            # so update_sz == 0 and start_update_kv_cache is never triggered).
            kv_left_frm_cache = kv_left
        else:
            kv_left_frm_cache = jnp.maximum(kv_left - q_len, 0)
        kv_left_frm_new = kv_left - kv_left_frm_cache

        bkv_sz_frm_cache = jnp.minimum(kv_left_frm_cache, bkv_sz)
        bkv_sz_frm_new = jnp.minimum(bkv_sz - bkv_sz_frm_cache, kv_left_frm_new)
        page_indices_offset = seq_idx * pages_per_seq + kv_p_start

        debug_print(
            f"[RPA debug] -----------{'wait' if wait else 'start'}_fetch_bkv-----------"
        )
        debug_print("[RPA debug] seq_idx={}", seq_idx)
        debug_print("[RPA debug] bkv_idx={}", bkv_idx)
        debug_print("[RPA debug] bkv_sem_idx={}", bkv_sem_idx)
        debug_print("[RPA debug] kv_len_start={}", kv_len_start)
        debug_print("[RPA debug] kv_p_start={}", kv_p_start)
        debug_print("[RPA debug] kv_left={}", kv_left)
        debug_print("[RPA debug] kv_left_frm_cache={}", kv_left_frm_cache)
        debug_print("[RPA debug] kv_left_frm_new={}", kv_left_frm_new)
        debug_print("[RPA debug] bkv_sz_frm_cache={}", bkv_sz_frm_cache)
        debug_print("[RPA debug] bkv_sz_frm_new={}", bkv_sz_frm_new)
        debug_print("[RPA debug] page_indices_offset={}", page_indices_offset)

        if not wait:
            # Make sure the current bkv buffer is safe to overwrite.
            wait_update_kv_cache(bkv_sem_idx)

            if case == RpaCase.DECODE:
                # Only the block's pages that hold keys, unrolled 8 at a time: full
                # pages need no per-page size or index clamp; then the partial page
                # (possibly empty).
                n_full = bkv_sz_frm_cache // page_size

                def fetch_page(i, sz):
                    _async_copy(
                        cache_hbm_ref.at[
                            pl.ds(
                                page_indices_ref[page_indices_offset + i] * page_size,
                                sz,
                            )
                        ],
                        vmem_ref.at[pl.ds(i * page_size, sz)],
                        sem,
                        wait=False,
                    )

                def full_page(i, carry):
                    fetch_page(i, page_size)
                    return carry

                def full_pages(g, carry):
                    for j in range(_DECODE_FETCH_UNROLL):
                        fetch_page(g * _DECODE_FETCH_UNROLL + j, page_size)
                    return carry

                n_grp = n_full // _DECODE_FETCH_UNROLL
                lax.fori_loop(0, n_grp, full_pages, 0)
                lax.fori_loop(n_grp * _DECODE_FETCH_UNROLL, n_full, full_page, 0)
                # At most the row's last entry, the end of its copy in a decode call.
                fetch_page(
                    jnp.minimum(n_full, pages_per_seq - 1 - kv_p_start),
                    bkv_sz_frm_cache - n_full * page_size,
                )
            for i in range(0 if case == RpaCase.DECODE else bkv_p):
                # Ensure only effective kvs are copied.
                sz = jnp.clip(kv_left_frm_cache - i * page_size, 0, page_size)
                # If the page index is out of bound, we set page_idx to the last page.
                # And there will be no copy since sz will be 0.
                page_idx = jnp.minimum(page_indices_offset + i, num_page_indices - 1)
                _async_copy(
                    cache_hbm_ref.at[pl.ds(page_indices_ref[page_idx] * page_size, sz)],
                    vmem_ref.at[pl.ds(i * page_size, sz)],
                    sem,
                    wait=False,
                )
                debug_print("[RPA debug] loop_body i={}, sz={}", i, sz)

            new_kv_len_start = q_end - kv_left_frm_new
            debug_print("[RPA debug] new_kv_len_start={}", new_kv_len_start)
            if decode_qkv:
                # A vector row store from the prologue's merge (a DMA from VMEM
                # compiled to a far longer kernel), before the block is waited on.
                @pl.when(bkv_sz_frm_new > 0)
                def _():
                    store_decode_token(new_kv_len_start, bkv_sem_idx, bkv_sz_frm_cache)

            else:
                _async_copy(
                    kv_hbm_ref.at[pl.ds(new_kv_len_start, bkv_sz_frm_new)],
                    vmem_ref.at[pl.ds(bkv_sz_frm_cache, bkv_sz_frm_new)],
                    sem,
                    wait,
                )
        else:
            fetched = bkv_sz_frm_cache + (0 if decode_qkv else bkv_sz_frm_new)
            dst = vmem_ref.at[pl.ds(0, fetched)]
            _async_copy(
                src=dst,
                dst=dst,
                sem=sem,
                wait=True,
            )
        return kv_len_start + bkv_sz_frm_cache, bkv_sz_frm_new

    def _update_kv_cache(
        seq_idx, bkv_sem_idx, offset, update_sz, block_p_start, *, wait=False
    ):
        sem = sems.at[3, bkv_sem_idx]
        vmem_ref = bkv_x2_ref.at[bkv_sem_idx, :, :num_kv_heads_x2_per_kv_packing]
        kv_p_start = offset // page_size
        kv_p_end = cdiv(offset + update_sz, page_size)
        ignore = offset % page_size
        p_ignore = kv_p_start - block_p_start
        page_indices_offset = seq_idx * pages_per_seq + kv_p_start

        cache_hbm_shape = updated_kv_cache_hbm_ref.shape
        cache_hbm_ref = updated_kv_cache_hbm_ref.reshape(
            cache_hbm_shape[0] * cache_hbm_shape[1], *cache_hbm_shape[2:]
        )

        debug_print(
            "[RPA debug]"
            f" -----------{'wait' if wait else 'start'}_update_kv_cache-----------"
        )
        debug_print("[RPA debug] seq_idx={}", seq_idx)
        debug_print("[RPA debug] bkv_sem_idx={}", bkv_sem_idx)
        debug_print("[RPA debug] offset={}", offset)
        debug_print("[RPA debug] update_sz={}", update_sz)
        debug_print("[RPA debug] kv_p_start={}", kv_p_start)
        debug_print("[RPA debug] kv_p_end={}", kv_p_end)
        debug_print("[RPA debug] ignore={}", ignore)
        debug_print("[RPA debug] p_ignore={}", p_ignore)
        debug_print("[RPA debug] page_indices_offset={}", page_indices_offset)

        def loop_body(i, states):
            update_sz, ignore = states
            sz = jnp.minimum(page_size - ignore, update_sz)

            _async_copy(
                vmem_ref.at[pl.ds((p_ignore + i) * page_size + ignore, sz)],
                cache_hbm_ref.at[
                    pl.ds(
                        page_indices_ref[page_indices_offset + i] * page_size + ignore,
                        sz,
                    )
                ],
                sem,
                wait,
            )
            debug_print("[RPA debug] loop_body i={}, sz={}", i, sz)
            return update_sz - sz, 0

        if not wait:
            lax.fori_loop(
                0,
                kv_p_end - kv_p_start,
                loop_body,
                (update_sz, ignore),  # total transfer size
                unroll=False,
            )
        else:
            dst = cache_hbm_ref.at[pl.ds(0, update_sz)]
            _async_copy(
                src=dst,
                dst=dst,
                sem=sem,
                wait=True,
            )

    def _fetch_bq(seq_idx, bq_idx, bq_sem_idx, *, wait=False):
        sem = sems.at[1, bq_sem_idx]
        vmem_ref = bq_x2_ref.at[bq_sem_idx]
        q_len_start = cu_q_lens_ref[seq_idx] + bq_idx * bq_sz
        q_end = cu_q_lens_ref[seq_idx + 1]
        sz = jnp.minimum(bq_sz, q_end - q_len_start)

        debug_print(
            f"[RPA debug] -----------{'wait' if wait else 'start'}_fetch_bq-----------"
        )
        debug_print("[RPA debug] seq_idx={}", seq_idx)
        debug_print("[RPA debug] bq_idx={}", bq_idx)
        debug_print("[RPA debug] bq_sem_idx={}", bq_sem_idx)
        debug_print("[RPA debug] q_len_start={}", q_len_start)
        debug_print("[RPA debug] q_end={}", q_end)
        debug_print("[RPA debug] sz={}", sz)

        _async_copy(
            q_hbm_ref.at[:, pl.ds(q_len_start, sz)],
            vmem_ref.at[:, pl.ds(0, sz)],
            sem,
            wait,
        )

    def _send_bo(seq_idx, bo_idx, bo_sem_idx, *, wait=False):
        sem = sems.at[2, bo_sem_idx]
        vmem_ref = bo_x2_ref.at[bo_sem_idx]
        q_len_start = cu_q_lens_ref[seq_idx] + bo_idx * bq_sz
        q_end = cu_q_lens_ref[seq_idx + 1]
        sz = jnp.minimum(bq_sz, q_end - q_len_start)

        debug_print(
            f"[RPA debug] -----------{'wait' if wait else 'start'}_send_bo-----------"
        )
        debug_print("[RPA debug] seq_idx={}", seq_idx)
        debug_print("[RPA debug] bo_idx={}", bo_idx)
        debug_print("[RPA debug] bo_sem_idx={}", bo_sem_idx)
        debug_print("[RPA debug] q_len_start={}", q_len_start)
        debug_print("[RPA debug] q_end={}", q_end)
        debug_print("[RPA debug] sz={}", sz)

        _async_copy(
            vmem_ref.at[:, pl.ds(0, sz)],
            o_hbm_ref.at[:, pl.ds(q_len_start, sz)],
            sem,
            wait,
        )

    def start_fetch_bkv(seq_idx, bkv_idx, bkv_sem_idx):
        return _fetch_bkv(seq_idx, bkv_idx, bkv_sem_idx)

    def wait_fetch_bkv(seq_idx, bkv_idx, bkv_sem_idx):
        return _fetch_bkv(seq_idx, bkv_idx, bkv_sem_idx, wait=True)

    def start_fetch_bq(seq_idx, bq_idx, bq_sem_idx):
        return _fetch_bq(seq_idx, bq_idx, bq_sem_idx)

    def wait_fetch_bq(seq_idx, bq_idx, bq_sem_idx):
        return _fetch_bq(seq_idx, bq_idx, bq_sem_idx, wait=True)

    def start_send_bo(seq_idx, bo_idx, bo_sem_idx):
        bo_ids_ref[bo_sem_idx] = seq_idx
        bo_ids_ref[bo_sem_idx + num_bq_bufs] = bo_idx
        _send_bo(seq_idx, bo_idx, bo_sem_idx)

    def wait_send_bo(bo_sem_idx):
        old_seq_idx = bo_ids_ref[bo_sem_idx]
        old_bo_idx = bo_ids_ref[bo_sem_idx + num_bq_bufs]

        @pl.when(jnp.logical_and(start_seq_idx <= old_seq_idx, old_seq_idx <= seq_idx))
        def _():
            _send_bo(old_seq_idx, old_bo_idx, bo_sem_idx, wait=True)

    def start_update_kv_cache(seq_idx, bkv_sem_idx, offset, update_sz, block_p_start):
        n = num_bkv_bufs
        bkv_update_ids_ref[bkv_sem_idx] = seq_idx
        bkv_update_ids_ref[bkv_sem_idx + n] = offset
        bkv_update_ids_ref[bkv_sem_idx + 2 * n] = update_sz
        bkv_update_ids_ref[bkv_sem_idx + 3 * n] = block_p_start
        _update_kv_cache(seq_idx, bkv_sem_idx, offset, update_sz, block_p_start)

    def start_update_decode_token(seq_idx, bkv_sem_idx, offset, block_p_start):
        # start_update_kv_cache for a decode row's one new token: a single row of one
        # page, so one DMA and no page loop (_update_kv_cache's one-page case, whose
        # wait it shares).
        n = num_bkv_bufs
        bkv_update_ids_ref[bkv_sem_idx] = seq_idx
        bkv_update_ids_ref[bkv_sem_idx + n] = offset
        bkv_update_ids_ref[bkv_sem_idx + 2 * n] = 1
        bkv_update_ids_ref[bkv_sem_idx + 3 * n] = block_p_start
        cache_hbm_shape = updated_kv_cache_hbm_ref.shape
        cache_hbm_ref = updated_kv_cache_hbm_ref.reshape(
            cache_hbm_shape[0] * cache_hbm_shape[1], *cache_hbm_shape[2:]
        )
        page = page_indices_ref[seq_idx * pages_per_seq + offset // page_size]
        if decode_qkv:
            # Straight from the prologue's merge: a DMA of the block row
            # store_decode_token wrote would wait for that store.
            src = kv_hbm_ref.at[pl.ds(cu_q_lens_ref[seq_idx], 1)]
        else:
            src = bkv_x2_ref.at[bkv_sem_idx, :, :num_kv_heads_x2_per_kv_packing].at[
                pl.ds(offset - block_p_start * page_size, 1)
            ]
        _async_copy(
            src,
            cache_hbm_ref.at[pl.ds(page * page_size + offset % page_size, 1)],
            sems.at[3, bkv_sem_idx],
            wait=False,
        )

    def store_decode_token(token, bkv_sem_idx, row):
        # decode_qkv: the new K|V of `token`, merged in kv_hbm_ref (VMEM) by the
        # prologue, into block row `row` of a bkv buffer.
        buf = (
            bkv_x2_ref.bitcast(jnp.uint32)
            .at[bkv_sem_idx]
            .reshape(bkv_sz * bkv_stride, head_dim)
        )
        new_kv = kv_hbm_ref.bitcast(jnp.uint32).reshape(max_num_tokens, head_dim)
        buf[pl.ds(row * bkv_stride, 1)] = new_kv[pl.ds(token, 1)]

    def wait_update_kv_cache(bkv_sem_idx):
        n = num_bkv_bufs
        update_sz = bkv_update_ids_ref[bkv_sem_idx + 2 * n]

        @pl.when(update_sz > 0)
        def _():
            seq_idx = bkv_update_ids_ref[bkv_sem_idx]
            offset = bkv_update_ids_ref[bkv_sem_idx + n]
            block_p_start = bkv_update_ids_ref[bkv_sem_idx + 3 * n]
            bkv_update_ids_ref[bkv_sem_idx + 2 * n] = 0
            _update_kv_cache(
                seq_idx, bkv_sem_idx, offset, update_sz, block_p_start, wait=True
            )

    def strided_load(ref, start, sz, step, *, dtype=None):
        assert get_dtype_packing(ref.dtype) == 1
        assert len(ref.shape) == 2
        r, l = ref.shape  # noqa
        assert l % 128 == 0
        folds = l // 128
        ref = ref.reshape(r * folds, 128)
        start *= folds
        sz *= folds
        step *= folds
        assert sz % step == 0
        vec = jnp.concat(
            [ref[pl.ds(start + i, sz // step, step)] for i in range(folds)], axis=1
        )
        if dtype is not None:
            vec = pltpu.bitcast(vec, dtype)
        return vec

    def strided_store(ref, start, sz, step, val):
        assert get_dtype_packing(ref.dtype) == 1
        assert ref.dtype == val.dtype
        assert ref.shape == val.shape
        assert len(ref.shape) == 2
        r, l = ref.shape  # noqa
        assert l % 128 == 0
        folds = l // 128
        ref = ref.reshape(r * folds, 128)
        start *= folds
        sz *= folds
        step *= folds
        assert sz % step == 0
        for i in range(folds):
            ref[pl.ds(start + i, sz // step, step)] = val[:, i * 128 : (i + 1) * 128]

    def load_bq(bq_sem_idx, kv_head_idx, start, sz):
        q_ref = (
            bq_x2_ref.bitcast(jnp.uint32)
            .at[bq_sem_idx, kv_head_idx]
            .reshape(bq_x2_ref.shape[2] * num_q_heads_per_kv_head_per_packing, head_dim)
        )
        start *= num_q_heads_per_kv_head_per_packing
        sz *= num_q_heads_per_kv_head_per_packing
        return strided_load(q_ref, start, sz, 1, dtype=q_dtype)

    def load_bkv(bkv_sem_idx, kv_head_idx, start, sz):
        start *= bkv_stride
        sz *= bkv_stride
        step = bkv_stride
        kv_ref = (
            bkv_x2_ref.bitcast(jnp.uint32)
            .at[bkv_sem_idx]
            .reshape(bkv_sz * step, head_dim)
        )

        if kv_packing == 1:
            start += kv_head_idx * 2
            k = strided_load(kv_ref, start, sz, step, dtype=kv_dtype)
            v = strided_load(kv_ref, start + 1, sz, step, dtype=kv_dtype)
            k = pltpu.bitcast(k, kv_dtype)
            v = pltpu.bitcast(v, kv_dtype)
            return k, v

        num_kv_per_load = kv_packing // 2
        offset = kv_head_idx // num_kv_per_load
        kv_idx_in_load = kv_head_idx % num_kv_per_load
        kv = strided_load(kv_ref, start + offset, sz, step)
        bitwidth = 32 // kv_packing
        repack_ty = jnp.dtype(f"uint{bitwidth}")
        k = kv >> (kv_idx_in_load * 2 * bitwidth)
        v = k >> bitwidth
        k = pltpu.bitcast(k.astype(repack_ty), kv_dtype)
        v = pltpu.bitcast(v.astype(repack_ty), kv_dtype)
        return k, v

    def broadcast_minor(src, shape):
        if src.shape == shape:
            return src
        assert src.shape[:-1] == shape[:-1]
        assert src.shape[-1] % 128 == 0
        target_minor = align_to(shape[-1], src.shape[-1])
        # no-op concatenation.
        return jnp.concatenate(
            [src for _ in range(target_minor // src.shape[-1])], axis=-1
        )[..., : shape[-1]]

    def mask_and(mask, new_mask):
        if mask is None:
            return new_mask
        return jnp.logical_and(mask, new_mask)

    def attend_chunk(
        bq_sem_idx,
        bkv_sem_idx,
        bkv_start,
        *,
        actual_bq_sz,
        actual_bq_csz,
        processed_q_len,
        processed_kv_len,
        effective_kv_len,
        mask_v=True,
        bq_row=0,
        apply_mask=True,
    ):
        """Flash attention of the current bq (from row bq_row of its buffer) over keys
        [bkv_start, +bkv_csz). `apply_mask`: see qk_softmax."""
        prev_lm_slice = None
        prev_p = None
        prev_v = None
        prev_exp_m_diff = None

        for bq_start in range(0, actual_bq_sz, actual_bq_csz):
            for kv_head_idx in range(actual_num_kv_heads):
                bk_c, bv_c = load_bkv(
                    bkv_sem_idx,
                    kv_head_idx,
                    bkv_start,
                    bkv_csz,
                )
                bq_c = load_bq(
                    bq_sem_idx, kv_head_idx, bq_row + bq_start, actual_bq_csz
                )

                lm_slice_start = bq_start * num_q_heads_per_kv_head
                lm_slice_size = actual_bq_csz * num_q_heads_per_kv_head
                lm_slice = (
                    kv_head_idx,
                    pl.ds(lm_slice_start, lm_slice_size),
                )

                # FlashAttn is divided into `flash_attention_step1_qk_softmax` and
                # `flash_attention_step2_pv` to pipeline the computation. `step2_pv`
                # for the previous KV head, which depends on the softmax output, is
                # overlapped with `step1_qk_softmax` for the current KV head,
                # reducing overall wait times.
                cur_p, cur_v, cur_exp_m_diff = flash_attention_step1_qk_softmax(
                    bq_c,
                    bk_c,
                    bv_c,
                    l_ref.at[*lm_slice],
                    m_ref.at[*lm_slice],
                    processed_q_len=processed_q_len + bq_start,
                    processed_kv_len=processed_kv_len + bkv_start,
                    effective_kv_len=effective_kv_len,
                    mask_v=mask_v,
                    apply_mask=apply_mask,
                )
                if prev_lm_slice is not None:
                    flash_attention_step2_pv(
                        prev_p,
                        prev_v,
                        prev_exp_m_diff,
                        acc_ref.at[*prev_lm_slice],
                    )
                prev_lm_slice = lm_slice
                prev_p = cur_p
                prev_v = cur_v
                prev_exp_m_diff = cur_exp_m_diff

        # Execute pv of last iteration.
        assert prev_lm_slice is not None
        flash_attention_step2_pv(
            prev_p,
            prev_v,
            prev_exp_m_diff,
            acc_ref.at[*prev_lm_slice],
        )

    def normalize(acc, l):  # noqa: E741
        l = broadcast_minor(l, acc.shape)  # noqa
        return (
            acc * pl.reciprocal(l, approx=True)
            if (l.dtype == jnp.float32 and out_dtype != jnp.float32)
            else lax.div(acc, l)
        ).astype(out_dtype)

    def store_decode_row(seq_idx, out):
        # Every row's output stays in the one bo buffer; the epilogue sends all.
        rows = bo_x2_ref.shape[2]
        out_ref = (
            bo_x2_ref.at[0]
            .bitcast(jnp.int32)
            .reshape(
                actual_num_kv_heads * rows * num_q_heads_per_kv_head_per_packing,
                head_dim,
            )
        )
        out = pltpu.bitcast(out, jnp.int32)
        row = seq_idx - start_seq_idx
        for h in range(actual_num_kv_heads):
            start = (h * rows + row) * num_q_heads_per_kv_head_per_packing
            out_ref[pl.ds(start, num_q_heads_per_kv_head_per_packing)] = out[h]

    def store_and_send_bo(bq_idx, seq_idx=seq_idx):
        # Load acc and calculate final output.
        out = normalize(acc_ref[...], l_ref[...])

        if decode_batched_qo:
            store_decode_row(seq_idx, out)
            return

        # Wait for the bo buffer's previous send before storing the new bo.
        bo_sem_idx = sem_ids_ref[2]
        sem_ids_ref[2] = (bo_sem_idx + 1) % num_bq_bufs
        wait_send_bo(bo_sem_idx)

        # Store output from acc to bo.
        out_ref = (
            bo_x2_ref.at[bo_sem_idx]
            .bitcast(jnp.int32)
            .reshape(
                actual_num_kv_heads * bq_sz * num_q_heads_per_kv_head_per_packing,
                head_dim,
            )
        )
        out = pltpu.bitcast(out, out_ref.dtype).reshape(out_ref.shape)
        strided_store(out_ref, 0, out_ref.shape[0], 1, out)

        # Send cur bo
        start_send_bo(seq_idx, bq_idx, bo_sem_idx)

    def process(static_q_len=None):
        # Double buffering: the next bq/bkv always goes to the other buffer.
        assert num_bkv_bufs == 2 and num_bq_bufs == 2
        if static_q_len is None:
            actual_bq_sz = bq_sz
            num_bq = cdiv(q_len, actual_bq_sz)
        else:
            actual_bq_sz = min(bq_sz, static_q_len)
            num_bq = cdiv(static_q_len, actual_bq_sz)

        actual_bq_csz = min(bq_csz, actual_bq_sz)
        # Only the causal mask without a window is known to be all true below the
        # diagonal (see the chunk loops).
        unmasked_chunks = (
            use_causal_mask and sliding_window is None and not skip_kv_mask
        )

        def get_next_bq_ids(seq_idx, bq_idx, bq_sem_idx):
            next_bq_idx = bq_idx + 1
            is_last_bq = next_bq_idx == num_bq
            next_bq_idx = lax.select(is_last_bq, 0, next_bq_idx)
            next_seq_idx = lax.select(is_last_bq, seq_idx + 1, seq_idx)
            next_bq_sem_idx = lax.select(bq_sem_idx == 0, 1, 0)
            return next_seq_idx, next_bq_idx, next_bq_sem_idx

        def get_next_bkv_ids(seq_idx, bq_idx, bkv_idx, bkv_sem_idx, *, num_bkv):
            next_bkv_idx = bkv_idx + 1
            is_last_bkv = next_bkv_idx == num_bkv
            next_bq_idx = lax.select(is_last_bkv, bq_idx + 1, bq_idx)
            is_last_bq = next_bq_idx == num_bq
            next_bq_idx = lax.select(is_last_bq, 0, next_bq_idx)
            next_seq_idx = lax.select(is_last_bq, seq_idx + 1, seq_idx)
            next_bkv_sem_idx = lax.select(bkv_sem_idx == 0, 1, 0)

            next_bq_start_bkv_idx = 0
            if sliding_window is not None:
                next_bq_start_bkv_idx = (
                    jnp.maximum(
                        kv_q_gap + (bq_idx + 1) * actual_bq_sz - sliding_window, 0
                    )
                    // bkv_sz
                )
            next_bkv_idx = lax.select(is_last_bkv, next_bq_start_bkv_idx, next_bkv_idx)
            next_bkv_idx = lax.select(is_last_bq, next_seq_start_bkv_idx, next_bkv_idx)
            return next_seq_idx, next_bq_idx, next_bkv_idx, next_bkv_sem_idx

        @pl.loop(0, num_bq, unroll=False)
        def compute_with_bq(bq_idx):
            # Re-initialize l, m, acc to 0 before bkv loop.
            l_ref[...] = jnp.full_like(l_ref, 0.0)
            m_ref[...] = jnp.full_like(m_ref, -jnp.inf)
            acc_ref[...] = jnp.full_like(acc_ref, 0.0)

            bq_sem_idx = sem_ids_ref[0]
            next_seq_idx, next_bq_idx, next_bq_sem_idx = get_next_bq_ids(
                seq_idx, bq_idx, bq_sem_idx
            )

            processed_q_len = kv_q_gap + bq_idx * actual_bq_sz
            start_bkv_idx = 0
            if sliding_window is not None:
                # Recalculate the start_bkv_idx based on the processed_q_len.
                start_bkv_idx = (
                    jnp.maximum(processed_q_len - sliding_window, 0) // bkv_sz
                )
            if use_causal_mask:
                effective_kv_len = jnp.minimum(kv_len, processed_q_len + actual_bq_sz)
            else:
                effective_kv_len = kv_len
            end_bkv_idx = cdiv(effective_kv_len, bkv_sz)

            # Prefetch next bq
            @pl.when(next_seq_idx < end_seq_idx)
            def prefetch_next_bq():
                sem_ids_ref[0] = next_bq_sem_idx
                start_fetch_bq(next_seq_idx, next_bq_idx, next_bq_sem_idx)

            @pl.loop(start_bkv_idx, end_bkv_idx, unroll=False)
            def compute_with_bkv(bkv_idx):
                assert bkv_sz % kv_packing == 0

                # Get next bkv ids.
                bkv_sem_idx = sem_ids_ref[1]
                next_seq_idx, _, next_bkv_idx, next_bkv_sem_idx = get_next_bkv_ids(
                    seq_idx, bq_idx, bkv_idx, bkv_sem_idx, num_bkv=end_bkv_idx
                )
                processed_kv_len = bkv_idx * bkv_sz

                # Prefetch next bkv
                @pl.when(next_seq_idx < end_seq_idx)
                def prefetch_next_bkv():
                    sem_ids_ref[1] = next_bkv_sem_idx
                    start_fetch_bkv(next_seq_idx, next_bkv_idx, next_bkv_sem_idx)

                # Wait for cur bq if not ready yet
                @pl.when(bkv_idx == start_bkv_idx)
                def wait_cur_bq():
                    wait_fetch_bq(seq_idx, bq_idx, bq_sem_idx)

                # Wait for cur bkv
                offset, update_sz = wait_fetch_bkv(seq_idx, bkv_idx, bkv_sem_idx)

                # Start updating bkv to kv cache if applicable.
                # Only needed in last bq loop.
                @pl.when(jnp.logical_and(update_sz > 0, bq_idx == num_bq - 1))
                def update_cur_bkv_to_cache():
                    start_update_kv_cache(
                        seq_idx, bkv_sem_idx, offset, update_sz, bkv_idx * bkv_p
                    )

                debug_print("[RPA debug] -----------flash attention-----------")
                debug_print("[RPA debug] seq_idx={}", seq_idx)
                debug_print("[RPA debug] bq_idx={}", bq_idx)
                debug_print("[RPA debug] bkv_idx={}", bkv_idx)
                if debug_mode:
                    # Skip flash attention if debug mode is enabled.
                    return

                # Flash attention with cur bkv and bq
                effective_bkv_sz = jnp.minimum(
                    effective_kv_len - bkv_idx * bkv_sz, bkv_sz
                )
                effective_bkv_sz = jnp.maximum(effective_bkv_sz, 0)

                num_loops = cdiv(effective_bkv_sz, bkv_csz)
                # Chunks whose keys the bq's first query row already sees, all of
                # them inside effective_kv_len, are visible to every row of the bq:
                # they run first and build no mask. The rest (the causal diagonal,
                # the kv tail) are masked as before.
                num_unmasked = 0
                if unmasked_chunks:
                    visible_kv_len = jnp.minimum(processed_q_len + 1, effective_kv_len)
                    num_unmasked = jnp.clip(
                        (visible_kv_len - processed_kv_len) // bkv_csz, 0, num_loops
                    )

                    @pl.loop(0, num_unmasked, unroll=False)
                    def unmasked_attention_loop(idx):
                        attend_chunk(
                            bq_sem_idx,
                            bkv_sem_idx,
                            idx * bkv_csz,
                            actual_bq_sz=actual_bq_sz,
                            actual_bq_csz=actual_bq_csz,
                            processed_q_len=processed_q_len,
                            processed_kv_len=processed_kv_len,
                            effective_kv_len=effective_kv_len,
                            apply_mask=False,
                        )

                @pl.loop(num_unmasked, num_loops, unroll=False)
                def attention_loop(idx):
                    attend_chunk(
                        bq_sem_idx,
                        bkv_sem_idx,
                        idx * bkv_csz,
                        actual_bq_sz=actual_bq_sz,
                        actual_bq_csz=actual_bq_csz,
                        processed_q_len=processed_q_len,
                        processed_kv_len=processed_kv_len,
                        effective_kv_len=effective_kv_len,
                    )

            store_and_send_bo(bq_idx)

    # Decode (one query token per sequence) walks the blocks of all sequences as
    # one stream and prefetches `kv_lookahead` blocks ahead in a ring of
    # num_bkv_bufs buffers, and the queries `q_lookahead` sequences ahead (or all
    # at once, see decode_batched_qo). Where
    # VMEM allows (see _DECODE_NUM_BKV_BUFS) the ring is 2 blocks deep, since a
    # decode block's compute is short next to its fetch, and its two spare KV
    # buffers keep each block's KV cache write-back in flight until the buffer is
    # refilled; otherwise it is plain double buffering. Rows computed in pairs
    # prefetch two pairs ahead where VMEM allows (see _DECODE_PAIR_NUM_BKV_BUFS).
    # A sliding-window row
    # starts at the page holding its first key in the window, so a block of
    # window + one page covers it in one block.
    kv_lookahead = max(1, num_bkv_bufs - 2)
    q_lookahead = num_bq_bufs - 1
    # One bq/bo buffer holding every decode row: queries come in and outputs go
    # out as one DMA each per call.
    decode_batched_qo = case == RpaCase.DECODE and num_bq_bufs == 1

    def decode_qo_copy(*, out, wait):
        # Decode rows hold one query token each, so rows and tokens line up.
        rows = end_seq_idx - start_seq_idx
        hbm = (o_hbm_ref if out else q_hbm_ref).at[
            :, pl.ds(cu_q_lens_ref[start_seq_idx], rows)
        ]
        vmem = (bo_x2_ref if out else bq_x2_ref).at[0, :, pl.ds(0, rows)]
        src, dst = (vmem, hbm) if out else (hbm, vmem)
        _async_copy(src, dst, sems.at[2 if out else 1, 0], wait)

    def unpack_decode_qkv():
        # bq_x2_ref's per-row queries from the token-major qkv projection: each
        # 32-bit word packs two bf16 heads, the even one in its low half. Buffer
        # row r takes token r: the decode range starts at sequence 0 and token 0
        # (decode_qo_copy reads from cu_q_lens[start_seq_idx] for the same rows).
        # kv_hbm_ref's rows likewise pack K (low half) and V, as merge_kv lays
        # them out.
        def bits(head):
            x = q_hbm_ref[:, pl.ds(head * head_dim, head_dim)].astype(jnp.float32)
            return pltpu.bitcast(x, jnp.uint32) >> 16

        nqp = num_q_heads_per_kv_head_per_packing
        q_ref = (
            bq_x2_ref.bitcast(jnp.uint32)
            .at[0, 0]
            .reshape(bq_x2_ref.shape[2] * nqp, head_dim)
        )
        for i in range(nqp):
            q_ref[pl.ds(i, max_num_tokens, nqp)] = bits(2 * i) | (bits(2 * i + 1) << 16)
        k_head = nqp * q_packing
        kv_hbm_ref.bitcast(jnp.uint32).reshape(max_num_tokens, head_dim)[...] = bits(
            k_head
        ) | (bits(k_head + 1) << 16)

    def pack_decode_output():
        # bo_x2_ref's per-row outputs to the token-major o_hbm_ref; rows past the
        # step's decode rows (padding) are zero. Each 32-bit word of bo_x2_ref packs
        # two bf16 heads, the even one in its low half.
        nqp = num_q_heads_per_kv_head_per_packing
        o_ref = (
            bo_x2_ref.bitcast(jnp.uint32)
            .at[0, 0]
            .reshape(bo_x2_ref.shape[2] * nqp, head_dim)
        )
        num_heads = o_hbm_ref.shape[1] // head_dim  # the last packed one may be padding
        row = lax.broadcasted_iota(jnp.int32, (max_num_tokens, head_dim), 0)
        live = row < end_seq_idx - start_seq_idx
        for i in range(nqp):
            word = o_ref[pl.ds(i, max_num_tokens, nqp)]
            for j, high in enumerate((word << 16, word & jnp.uint32(0xFFFF0000))):
                if 2 * i + j >= num_heads:
                    continue
                head = pltpu.bitcast(high, jnp.float32).astype(o_hbm_ref.dtype)
                o_hbm_ref[:, pl.ds((2 * i + j) * head_dim, head_dim)] = jnp.where(
                    live, head, 0
                )

    def decode_first_page(s):
        if sliding_window is None:
            return 0
        first_page = jnp.maximum(kv_lens_ref[s] - sliding_window, 0) // page_size
        if skip_kv_mask:
            # Unmasked compute chunks must end at kv_len: start on a chunk boundary.
            chunk_pages = bkv_csz // page_size
            first_page = first_page // chunk_pages * chunk_pages
        return first_page

    # A row's keys from its window's first page up to kv_len fit one block.
    decode_one_block = (
        sliding_window is not None
        and not skip_kv_mask
        and bkv_sz >= sliding_window + page_size - 1
    )

    def decode_kv_left(s):
        return kv_lens_ref[s] - decode_first_page(s) * page_size

    def decode_num_blocks(s):
        return cdiv(decode_kv_left(s), bkv_sz)

    # The block tests below compare instead of computing decode_num_blocks: bkv_sz
    # need not be a power of two, and a scalar divide costs more than a compare.
    def decode_fits_one_block(s):
        kv_left = decode_kv_left(s)
        return jnp.logical_and(kv_left > 0, kv_left <= bkv_sz)

    def decode_next_block(s, b):
        if decode_one_block:
            return s + 1, 0
        # Rows past the last are never fetched; clamp so the reads stay in bounds.
        # b + 1 >= cdiv(kv_left, bkv_sz)
        is_last = (b + 1) * bkv_sz >= decode_kv_left(jnp.minimum(s, end_seq_idx - 1))
        return jnp.where(is_last, s + 1, s), jnp.where(is_last, 0, b + 1)

    def start_fetch_decode_bkv(s, b, bkv_sem_idx):
        _fetch_bkv(s, b, bkv_sem_idx, kv_p_start=decode_first_page(s) + b * bkv_p)

    # bkv_update_ids_ref field: the tokens a bkv buffer's last decode block holds.
    bkv_live_ids = 4 * num_bkv_bufs
    # bkv_update_ids_ref entries: the (seq_idx, block) of the next decode block to
    # fetch, kv_lookahead blocks ahead of the one being computed.
    decode_cursor_ids = 5 * num_bkv_bufs

    def prefetch_next_decode_block(bkv_sem_idx):
        # Decode blocks are computed in order and each fetches the block
        # kv_lookahead ahead of it: the cursor walks that sequence one step per
        # block instead of each block walking kv_lookahead steps.
        s = bkv_update_ids_ref[decode_cursor_ids]
        b = bkv_update_ids_ref[decode_cursor_ids + 1]
        next_s, next_b = decode_next_block(s, b)
        bkv_update_ids_ref[decode_cursor_ids] = next_s
        bkv_update_ids_ref[decode_cursor_ids + 1] = next_b

        @pl.when(s < end_seq_idx)
        def _():
            start_fetch_decode_bkv(s, b, (bkv_sem_idx + kv_lookahead) % num_bkv_bufs)

    def clear_stale_kv(bkv_sem_idx, live):
        # Keys past kv_len in a block are masked to probability exactly 0, so V
        # needs no mask there if those rows are zero: a NaN would survive 0 * NaN.
        # The fetch writes the block's first `live` tokens; zero what an earlier
        # use of the buffer left past them, tracked per buffer as its live count.
        stale_end = bkv_update_ids_ref[bkv_live_ids + bkv_sem_idx]
        bkv_update_ids_ref[bkv_live_ids + bkv_sem_idx] = live
        page_rows = page_size * bkv_stride
        buf = (
            bkv_x2_ref.bitcast(jnp.uint32)
            .at[bkv_sem_idx]
            .reshape(bkv_sz * bkv_stride, head_dim)
        )
        live_pages = cdiv(live, page_size)
        tail = live % page_size

        @pl.when(jnp.logical_and(tail > 0, stale_end > live))
        def _():
            start = pl.multiple_of((live_pages - 1) * page_rows, page_rows)
            tile = buf[pl.ds(start, page_rows)]
            token = lax.broadcasted_iota(jnp.int32, tile.shape, 0) // bkv_stride
            buf[pl.ds(start, page_rows)] = jnp.where(token < tail, tile, 0)

        @pl.loop(live_pages, cdiv(stale_end, page_size))
        def _(p):
            start = pl.multiple_of(p * page_rows, page_rows)
            buf[pl.ds(start, page_rows)] = jnp.zeros((page_rows, head_dim), jnp.uint32)

    def start_page_table_copy(lo, hi, sem_idx):
        # Rows [lo, hi)'s page-table entries up to kv_len, HBM to SMEM: a row's
        # live pages, not the whole pages_per_seq-wide row a scalar prefetch copies.
        # One entry more than its pages: a zero-sized partial-page fetch at a page
        # boundary reads the next (see _fetch_bkv). Returns the copy's wait.
        page_indices_hbm_ref, page_table_sems = page_table_dma
        sem = page_table_sems.at[sem_idx]
        u = _PAGE_TABLE_DMA_UNIT

        def row(s, total):
            # Whole tiles of the row, from its start.
            n = cdiv(kv_lens_ref[s], page_size) + 1
            n = pl.multiple_of(jnp.minimum((n + u - 1) // u * u, pages_per_seq), u)
            off = pl.multiple_of(s * pages_per_seq, u)
            _async_copy(
                page_indices_hbm_ref.at[pl.ds(off, n)],
                page_indices_ref.at[pl.ds(off, n)],
                sem,
                wait=False,
            )
            return total + n

        total = pl.multiple_of(lax.fori_loop(lo, hi, row, jnp.int32(0)), u)

        def wait():
            @pl.when(total > 0)
            def _():
                _async_copy(
                    page_indices_hbm_ref.at[pl.ds(0, total)],
                    page_indices_ref.at[pl.ds(0, total)],
                    sem,
                    wait=True,
                )

        return wait

    def decode_prologue():
        # Every buffer may hold anything at first (see clear_stale_kv).
        for i in range(num_bkv_bufs):
            bkv_update_ids_ref[bkv_live_ids + i] = bkv_sz

        if page_table_dma is not None:
            # The first kv_lookahead blocks are from the first kv_lookahead rows at
            # most.
            head_end = jnp.minimum(start_seq_idx + kv_lookahead, end_seq_idx)
            wait_head = start_page_table_copy(start_seq_idx, head_end, 0)
            wait_rest = start_page_table_copy(head_end, end_seq_idx, 1)
        if decode_qkv:
            # Vector work: done while the page-table copies are in flight.
            unpack_decode_qkv()
        if page_table_dma is not None:
            wait_head()

        if decode_batched_qo and not decode_qkv:
            decode_qo_copy(out=False, wait=False)
        for i in range(q_lookahead):

            @pl.when(start_seq_idx + i < end_seq_idx)
            def _(*, i=i):
                start_fetch_bq(start_seq_idx + i, 0, i)

        s, b = start_seq_idx, 0
        for i in range(kv_lookahead):

            @pl.when(s < end_seq_idx)
            def _(*, s=s, b=b, i=i):
                start_fetch_decode_bkv(s, b, i)

            s, b = decode_next_block(s, b)
        bkv_update_ids_ref[decode_cursor_ids] = s
        bkv_update_ids_ref[decode_cursor_ids + 1] = b

        if decode_batched_qo and not decode_qkv:
            decode_qo_copy(out=False, wait=True)
        if page_table_dma is not None:
            wait_rest()

    def process_decode(seq_idx=seq_idx):
        kv_len = kv_lens_ref[seq_idx]
        kv_q_gap = kv_len - 1
        first_p = decode_first_page(seq_idx)
        l_ref[...] = jnp.full_like(l_ref, 0.0)
        m_ref[...] = jnp.full_like(m_ref, -jnp.inf)
        acc_ref[...] = jnp.full_like(acc_ref, 0.0)

        if decode_batched_qo:
            bq_sem_idx, bq_row = 0, seq_idx - start_seq_idx
        else:
            bq_sem_idx, bq_row = sem_ids_ref[0], 0
            sem_ids_ref[0] = (bq_sem_idx + 1) % num_bq_bufs

            @pl.when(seq_idx + q_lookahead < end_seq_idx)
            def prefetch_bq():
                start_fetch_bq(
                    seq_idx + q_lookahead, 0, (bq_sem_idx + q_lookahead) % num_bq_bufs
                )

            wait_fetch_bq(seq_idx, 0, bq_sem_idx)

        def compute_with_bkv(bkv_idx):
            bkv_sem_idx = sem_ids_ref[1]
            sem_ids_ref[1] = (bkv_sem_idx + 1) % num_bkv_bufs

            prefetch_next_decode_block(bkv_sem_idx)

            block_p_start = first_p + bkv_idx * bkv_p
            offset, update_sz = _fetch_bkv(
                seq_idx, bkv_idx, bkv_sem_idx, wait=True, kv_p_start=block_p_start
            )
            clear_stale_kv(
                bkv_sem_idx, jnp.minimum(kv_len - block_p_start * page_size, bkv_sz)
            )

            @pl.when(update_sz > 0)
            def update_cur_bkv_to_cache():
                start_update_kv_cache(
                    seq_idx, bkv_sem_idx, offset, update_sz, block_p_start
                )

            if debug_mode:
                return

            processed_kv_len = block_p_start * page_size

            def attention_loop(idx):
                attend_chunk(
                    bq_sem_idx,
                    bkv_sem_idx,
                    idx * bkv_csz,
                    actual_bq_sz=1,
                    actual_bq_csz=1,
                    processed_q_len=kv_q_gap,
                    processed_kv_len=processed_kv_len,
                    effective_kv_len=kv_len,
                    mask_v=False,
                    bq_row=bq_row,
                )

            if bkv_csz == bkv_sz:
                # A block holds at least one live key, so it is one compute chunk.
                attention_loop(0)
            else:
                effective_bkv_sz = jnp.minimum(kv_len - processed_kv_len, bkv_sz)
                pl.loop(0, cdiv(effective_bkv_sz, bkv_csz), unroll=False)(
                    attention_loop
                )

        if decode_one_block:
            compute_with_bkv(0)
        else:
            pl.loop(0, decode_num_blocks(seq_idx), unroll=False)(compute_with_bkv)

        store_and_send_bo(0, seq_idx)

    # With decode_row_pairs, two consecutive rows that each fit one block are
    # computed in one straight-line region, so their MXU and XLU work interleave;
    # other rows go one at a time through process_decode.
    # A pair's two blocks are in flight while the next pair's two are fetched.
    assert not decode_row_pairs or (
        decode_batched_qo and bkv_csz == bkv_sz and kv_lookahead % 2 == 0
    )

    def attend_one_block(s, bkv_sem_idx, *, xlu_transpose):
        # process_decode's arithmetic, bit for bit, for a row of one block: l, m and
        # acc start at their initial values and stay in registers. K^T comes from
        # the XLU (through kt_ref) or from the MXU's transposed weight load.
        kv_len = kv_lens_ref[s]
        n = num_q_heads_per_kv_head
        outs = []
        for kv_head_idx in range(actual_num_kv_heads):
            k, v = load_bkv(bkv_sem_idx, kv_head_idx, 0, bkv_csz)
            q = load_bq(0, kv_head_idx, s - start_seq_idx, 1)
            p, v, exp_m_diff, _, row_sum = qk_softmax(
                q,
                k,
                v,
                jnp.full((n, 128), -jnp.inf, out_dtype),
                jnp.zeros((n, 128), out_dtype),
                processed_q_len=kv_len - 1,
                processed_kv_len=jnp.int32(decode_first_page(s) * page_size),
                effective_kv_len=kv_len,
                mask_v=False,
                transpose_k=xlu_transpose,
            )
            acc = pv_update(p, v, exp_m_diff, jnp.zeros((n, head_dim), out_dtype))
            outs.append(normalize(acc, row_sum))
        return jnp.stack(outs)

    def attend_stacked_pair(rows, bufs):
        # attend_one_block for both rows of a pair, bit for bit, on their queries
        # stacked in one [2 * n, head_dim] tile: each row's QK^T and PV dots run on
        # all 2n query rows and keep its own n, so the softmax runs once on full
        # tiles instead of twice on half-empty ones.
        n = num_q_heads_per_kv_head
        q = load_bq(0, 0, rows[0] - start_seq_idx, len(rows))
        (k0, v0), (k1, v1) = (load_bkv(buf, 0, 0, bkv_csz) for buf in bufs)
        first = lax.broadcasted_iota(jnp.int32, (2 * n, bkv_csz), 0) < n
        scores = jnp.where(
            first,
            jnp.matmul(q, k0.T, preferred_element_type=jnp.float32),
            jnp.matmul(q, transposed_k(k1), preferred_element_type=jnp.float32),
        )
        kv_len = jnp.where(first, kv_lens_ref[rows[0]], kv_lens_ref[rows[1]])
        p, _, exp_m_diff, _, row_sum = qk_softmax(
            q,
            k0,
            v0,
            jnp.full((2 * n, 128), -jnp.inf, out_dtype),
            jnp.zeros((2 * n, 128), out_dtype),
            # qk_softmax adds each query row's index // n: the second row's start.
            processed_q_len=kv_len - jnp.where(first, 1, 2),
            processed_kv_len=jnp.int32(0),
            effective_kv_len=kv_len,
            mask_v=False,
            scores=scores,
        )
        o_prev = jnp.zeros((2 * n, head_dim), out_dtype)
        acc = jnp.where(
            lax.broadcasted_iota(jnp.int32, o_prev.shape, 0) < n,
            pv_update(p, v0, exp_m_diff, o_prev),
            pv_update(p, v1, exp_m_diff, o_prev),
        )
        out = normalize(acc, row_sum)
        return [out[None, :n], out[None, n:]]

    def process_decode_pair_one_block(rows):
        bkv_sem_idx = sem_ids_ref[1]
        bufs = [(bkv_sem_idx + i) % num_bkv_bufs for i in range(len(rows))]
        sem_ids_ref[1] = (bkv_sem_idx + len(rows)) % num_bkv_bufs
        # compute_with_bkv's prefetch, wait, stale-KV clear and KV cache update per
        # row, then the rows' attention together.
        for buf in bufs:
            prefetch_next_decode_block(buf)

        for s, buf in zip(rows, bufs):
            first_p = decode_first_page(s)
            offset, update_sz = _fetch_bkv(s, 0, buf, wait=True, kv_p_start=first_p)
            clear_stale_kv(
                buf, jnp.minimum(kv_lens_ref[s] - first_p * page_size, bkv_sz)
            )

            if not skip_kv_update:
                # A decode row has one query token (see decode_qo_copy) and a row of
                # one block holds it, so update_sz is 1.
                start_update_decode_token(s, buf, offset, first_p)

        # The first row's K is transposed by the MXU, the second's by the XLU, so the
        # two units' transposes run side by side.
        if sliding_window is None and q_scale is None:
            outs = attend_stacked_pair(rows, bufs)
        else:
            outs = [
                attend_one_block(s, buf, xlu_transpose=i > 0)
                for i, (s, buf) in enumerate(zip(rows, bufs))
            ]
        for s, out in zip(rows, outs):
            store_decode_row(s, out)

    def process_decode_pair():
        nxt = seq_idx + 1
        has_nxt = nxt < end_seq_idx
        pair = jnp.logical_and(
            has_nxt,
            jnp.logical_and(
                decode_fits_one_block(seq_idx),
                decode_fits_one_block(jnp.minimum(nxt, end_seq_idx - 1)),
            ),
        )

        @pl.when(pair)
        def _():
            process_decode_pair_one_block((seq_idx, nxt))

        @pl.when(jnp.logical_not(pair))
        def _():
            process_decode(seq_idx)

            @pl.when(has_nxt)
            def _():
                process_decode(nxt)

    ### ------- Kernel start ------- ###

    @pl.when(seq_idx == start_seq_idx)
    def prologue():
        for i in range(sem_ids_ref.shape[0]):
            sem_ids_ref[i] = 0
        for i in range(bo_ids_ref.shape[0]):
            bo_ids_ref[i] = -1
        for i in range(bkv_update_ids_ref.shape[0]):
            bkv_update_ids_ref[i] = -1
        if case == RpaCase.DECODE:
            decode_prologue()
            return
        start_fetch_bq(seq_idx=start_seq_idx, bq_idx=0, bq_sem_idx=0)
        start_fetch_bkv(
            seq_idx=start_seq_idx, bkv_idx=cur_seq_start_bkv_idx, bkv_sem_idx=0
        )

    @pl.when(jnp.logical_and(start_seq_idx <= seq_idx, seq_idx < end_seq_idx))
    def pipeline():
        if case == RpaCase.DECODE:
            assert static_q_len == 1
            if decode_row_pairs:
                # Odd rows were processed with the row before them.
                pl.when((seq_idx - start_seq_idx) % 2 == 0)(process_decode_pair)
            else:
                process_decode()
        else:
            process(static_q_len=static_q_len)

    @pl.when(seq_idx == end_seq_idx - 1)
    def epilogue():
        if decode_token_major_out:
            pack_decode_output()
        elif decode_batched_qo:
            decode_qo_copy(out=True, wait=False)
            decode_qo_copy(out=True, wait=True)
        else:
            for i in range(num_bq_bufs):
                wait_send_bo(bo_sem_idx=i)
        for i in range(num_bkv_bufs):
            wait_update_kv_cache(bkv_sem_idx=i)

    ### ------- Kernel end ------- ###


def _split_decode_qkv(qkv, head_dim):
    """q, k and v of a qkv projection [tokens, (num q heads + 2) * head_dim] with one
    KV head, its K then V after the queries."""
    num_tokens = qkv.shape[0]
    q, k, v = jnp.split(qkv, [qkv.shape[1] - 2 * head_dim, qkv.shape[1] - head_dim], 1)
    return (
        q.reshape(num_tokens, -1, head_dim),
        k.reshape(num_tokens, 1, head_dim),
        v.reshape(num_tokens, 1, head_dim),
    )


def has_bank_conflicts(stride, distance=24, num_banks=32):
    banks = set()
    for i in range(distance):
        bank = (i * stride) % num_banks
        if bank in banks:
            return True
        banks.add(bank)
    return False


def merge_kv(
    k: jax.Array,  # [max_num_tokens, actual_num_kv_heads, actual_head_dim],
    v: jax.Array,  # [max_num_tokens, actual_num_kv_heads, actual_head_dim],
):
    assert k.shape == v.shape
    assert k.dtype == v.dtype
    max_num_tokens, actual_num_kv_heads, actual_head_dim = k.shape
    kv_packing = get_dtype_packing(k.dtype)
    actual_num_kv_heads_x2 = actual_num_kv_heads * 2
    num_kv_heads_x2 = align_to(actual_num_kv_heads_x2, kv_packing)

    head_dim = align_to(actual_head_dim, 128)
    kv = jnp.pad(
        jnp.concat([k, v], axis=-1).reshape(
            max_num_tokens, actual_num_kv_heads_x2, actual_head_dim
        ),
        (
            (0, 0),
            (0, num_kv_heads_x2 - actual_num_kv_heads_x2),
            (0, head_dim - actual_head_dim),
        ),
        constant_values=0,
    ).reshape(
        max_num_tokens,
        num_kv_heads_x2 // kv_packing,
        kv_packing,
        head_dim,
    )
    return kv


def prepare_inputs(
    q: jax.Array,  # [max_num_tokens, actual_num_q_heads, actual_head_dim],
    k: jax.Array,  # [max_num_tokens, actual_num_kv_heads, actual_head_dim],
    v: jax.Array,  # [max_num_tokens, actual_num_kv_heads, actual_head_dim],
    *,
    fuse_non_tiling_axis_swap: bool | None = None,
):
    if fuse_non_tiling_axis_swap is None:
        fuse_non_tiling_axis_swap = envs.USE_RPA_PIPELINED_DMA_STAGING
    max_num_tokens, actual_num_q_heads, actual_head_dim = q.shape
    actual_num_kv_heads = k.shape[1]
    assert actual_num_q_heads % actual_num_kv_heads == 0
    actual_num_q_heads_per_kv_head = actual_num_q_heads // actual_num_kv_heads
    q_packing = get_dtype_packing(q.dtype)
    num_q_heads_per_kv_head = align_to(actual_num_q_heads_per_kv_head, q_packing)
    head_dim = align_to(actual_head_dim, 128)
    q_reshaped = jnp.pad(
        q.reshape(
            max_num_tokens,
            actual_num_kv_heads,
            actual_num_q_heads_per_kv_head,
            actual_head_dim,
        ),
        (
            (0, 0),
            (0, 0),
            (0, num_q_heads_per_kv_head - actual_num_q_heads_per_kv_head),
            (0, head_dim - actual_head_dim),
        ),
        constant_values=0,
    ).reshape(
        max_num_tokens,
        actual_num_kv_heads,
        num_q_heads_per_kv_head // q_packing,
        q_packing,
        head_dim,
    )
    if not fuse_non_tiling_axis_swap:  # noqa: SIM108 (one comment per path)
        # Legacy path: Separate query axis swap emitting
        # xlu.transpose (Transpose::Execute).
        q = q_reshaped.swapaxes(0, 1)
    else:
        # Fused DMA layout path: Leave query in token-major layout
        # [max_num_tokens, actual_num_kv_heads, ...] and carry axis permutation
        # directly in Pallas strided DMA descriptors.
        q = q_reshaped
    # TODO: Add kv quantization here.
    kv = merge_kv(k, v)
    return q, kv


def prepare_outputs(
    # [actual_num_kv_heads, max_num_tokens, num_q_heads_per_kv_head // q_packing,
    #     q_packing, head_dim]
    out,
    actual_num_q_heads_per_kv_head: int,
    actual_head_dim: int,
    *,
    fuse_non_tiling_axis_swap: bool | None = None,
):
    if fuse_non_tiling_axis_swap is None:
        fuse_non_tiling_axis_swap = envs.USE_RPA_PIPELINED_DMA_STAGING
    if not fuse_non_tiling_axis_swap:
        (
            actual_num_kv_heads,
            max_num_tokens,
            num_q_heads_per_kv_head_per_q_packing,
            q_packing,
            head_dim,
        ) = out.shape
        actual_num_q_heads = actual_num_q_heads_per_kv_head * actual_num_kv_heads
        return (
            out.swapaxes(0, 1)
            .reshape(
                max_num_tokens,
                actual_num_kv_heads,
                num_q_heads_per_kv_head_per_q_packing * q_packing,
                head_dim,
            )[:, :, :actual_num_q_heads_per_kv_head, :actual_head_dim]
            .reshape(max_num_tokens, actual_num_q_heads, actual_head_dim)
        )
    else:
        # Direct reshape without redundant inverse axis swap
        (
            max_num_tokens,
            actual_num_kv_heads,
            num_q_heads_per_kv_head_per_q_packing,
            q_packing,
            head_dim,
        ) = out.shape
        actual_num_q_heads = actual_num_q_heads_per_kv_head * actual_num_kv_heads
        return out.reshape(
            max_num_tokens,
            actual_num_kv_heads,
            num_q_heads_per_kv_head_per_q_packing * q_packing,
            head_dim,
        )[:, :, :actual_num_q_heads_per_kv_head, :actual_head_dim].reshape(
            max_num_tokens, actual_num_q_heads, actual_head_dim
        )


# Expect to run this validation during runtime.
def dynamic_validate_inputs(
    queries: jax.Array,  # [max_num_tokens, actual_num_q_heads, actual_head_dim]
    keys: jax.Array,  # [max_num_tokens, actual_num_kv_heads, actual_head_dim]
    values: jax.Array,  # [max_num_tokens, actual_num_kv_heads, actual_head_dim]
    # [total_num_pages, page_size, num_kv_heads_x2 // kv_packing, kv_packing, head_dim]
    kv_cache: jax.Array,
    kv_lens: jax.Array,  # i32[max_num_seqs]
    page_indices: jax.Array,  # i32[max_num_seqs * pages_per_seq]
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    distribution: jax.Array,  # i32[3]
    *,
    use_causal_mask: bool = True,
    skip_kv_mask: bool = False,
    sm_scale: float = 1.0,
    sliding_window: int | None = None,
    soft_cap: float | None = None,
    out_dtype: Any = None,
    mask_value: float | None = None,
    q_scale: float | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
    # Kernel optimization params.
    chunk_prefill_size: int | None = None,
    # Kernel tuning params.
    d_block_sizes: tuple[int, int, int, int] | None = None,
    p_block_sizes: tuple[int, int, int, int] | None = None,
    m_block_sizes: tuple[int, int, int, int] | None = None,
    vmem_limit_bytes: int | None = None,
):
    q, k, v = queries, keys, values
    static_validate_inputs(
        q,
        k,
        v,
        kv_cache,
        kv_lens,
        page_indices,
        cu_q_lens,
        distribution,
        use_causal_mask=use_causal_mask,
        skip_kv_mask=skip_kv_mask,
        sm_scale=sm_scale,
        sliding_window=sliding_window,
        soft_cap=soft_cap,
        out_dtype=out_dtype,
        mask_value=mask_value,
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        chunk_prefill_size=chunk_prefill_size,
        d_block_sizes=d_block_sizes,
        p_block_sizes=p_block_sizes,
        m_block_sizes=m_block_sizes,
        vmem_limit_bytes=vmem_limit_bytes,
    )
    max_num_tokens = q.shape[0]
    total_num_pages = kv_cache.shape[0]
    page_size = kv_cache.shape[1]
    max_num_seqs = kv_lens.shape[0]
    num_page_indices = page_indices.shape[0]
    assert num_page_indices % max_num_seqs == 0
    pages_per_seq = num_page_indices // max_num_seqs

    i, j, k = distribution
    if not (i <= j <= k):
        raise ValueError(f"Invalid distribution: {distribution=}")

    if k > max_num_seqs:
        raise ValueError(f"num_seqs={k} must be <= {max_num_seqs=}")

    if cu_q_lens[k] > max_num_tokens:
        raise ValueError(f"Total q tokens {cu_q_lens[k]} must be <= {max_num_tokens=}.")
    for i in range(k):
        q_len = cu_q_lens[i + 1] - cu_q_lens[i]
        kv_len = kv_lens[i]
        if not (0 < q_len <= kv_len):
            raise ValueError(f"Require 0 < {q_len=} <= {kv_len=} at sequence {i}.")
        page_cnt = cdiv(kv_len, page_size)
        if page_cnt > pages_per_seq:
            raise ValueError(
                f"Require {page_cnt=} <= {pages_per_seq=} at sequence {i} where"
                f" {kv_len=} and {page_size=}."
            )
        for p in range(page_cnt):
            page_idx = page_indices[i * pages_per_seq + p]
            if not (0 <= page_idx < total_num_pages):
                raise ValueError(
                    f"Require 0 <= {page_idx=} < {total_num_pages=} at sequence"
                    f" {i} where {kv_len=} and {page_size=}."
                )


# Expect to run this validation during compile time.
def static_validate_inputs(
    queries: jax.Array,  # [max_num_tokens, actual_num_q_heads, actual_head_dim]
    keys: jax.Array,  # [max_num_tokens, actual_num_kv_heads, actual_head_dim]
    values: jax.Array,  # [max_num_tokens, actual_num_kv_heads, actual_head_dim]
    # [total_num_pages, page_size, num_kv_heads_x2 // kv_packing, kv_packing, head_dim]
    kv_cache: jax.Array,
    kv_lens: jax.Array,  # i32[max_num_seqs]
    page_indices: jax.Array,  # i32[max_num_seqs * pages_per_seq]
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    distribution: jax.Array,  # i32[3]
    *,
    use_causal_mask: bool = True,
    skip_kv_mask: bool = False,
    sm_scale: float = 1.0,
    sliding_window: int | None = None,
    soft_cap: float | None = None,
    out_dtype: Any = None,
    mask_value: float | None = None,
    q_scale: float | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
    # Kernel optimization params.
    chunk_prefill_size: int | None = None,
    # Kernel tuning params.
    d_block_sizes: tuple[int, int, int, int] | None = None,
    p_block_sizes: tuple[int, int, int, int] | None = None,
    m_block_sizes: tuple[int, int, int, int] | None = None,
    vmem_limit_bytes: int | None = None,
):
    """Validate inputs to the RPA kernel statically."""
    if use_causal_mask and skip_kv_mask:
        raise ValueError("Can not skip kv mask when using causal mask.")

    q, k, v = queries, keys, values
    if not (len(q.shape) == len(k.shape) == len(v.shape) == 3):
        raise ValueError(f"Expected 3D array for {q.shape=}, {k.shape=}, {v.shape=}")
    if k.shape != v.shape:
        raise ValueError(f"Expected {k.shape=} to be equal to {v.shape=}")
    if not (q.shape[0] == k.shape[0] == v.shape[0]):
        raise ValueError(
            f"Expected {q.shape[0]=} to be equal to {k.shape[0]=} and {v.shape[0]=}"
        )
    if not (q.shape[2] == k.shape[2] == v.shape[2]):
        raise ValueError(
            f"Expected {q.shape[2]=} to be equal to {k.shape[2]=} and {v.shape[2]=}"
        )

    actual_head_dim = q.shape[2]
    actual_num_q_heads = q.shape[1]
    actual_num_kv_heads = k.shape[1]

    if actual_num_q_heads % actual_num_kv_heads != 0:
        raise ValueError(
            f"Expected {actual_num_q_heads=} to be divisible by {actual_num_kv_heads=}."
        )

    expected_kv_cache_shape = get_kv_cache_shape(
        kv_cache.shape[0],
        kv_cache.shape[1],
        actual_num_kv_heads,
        actual_head_dim,
        kv_cache.dtype,
    )

    if kv_cache.shape != expected_kv_cache_shape:
        raise ValueError(
            f"Expected {kv_cache.shape=} to be equal to {expected_kv_cache_shape=}"
        )

    (
        _,
        page_size,
        num_kv_heads_x2_per_kv_packing,
        kv_packing,
        head_dim,
    ) = kv_cache.shape

    if head_dim != align_to(actual_head_dim, 128):
        raise ValueError(
            f"Expected {head_dim=} is equal to {align_to(actual_head_dim, 128)=}"
        )
    # Note: we expect the kv quantization happens outside of the RPA kernel.
    if not (kv_cache.dtype == k.dtype == v.dtype):
        raise ValueError(
            f"Expected {kv_cache.dtype=} to be equal to {k.dtype=} and {v.dtype=}."
        )
    # Integer kv quantization is currently not supported.
    if not jnp.issubdtype(kv_cache.dtype, jnp.floating):
        raise ValueError(f"Expected {kv_cache.dtype=} to be a floating point.")
    if kv_packing != get_dtype_packing(kv_cache.dtype):
        raise ValueError(f"{kv_packing=} does not match with {kv_cache.dtype=}")

    num_kv_heads_x2 = num_kv_heads_x2_per_kv_packing * kv_packing
    if num_kv_heads_x2 % 2 != 0:
        raise ValueError(
            f"Combined KV heads must be divisible by 2, but got {num_kv_heads_x2}"
        )
    if num_kv_heads_x2 % kv_packing != 0 or num_kv_heads_x2 // 2 < actual_num_kv_heads:
        raise ValueError(
            f"Invalid {num_kv_heads_x2=}, {actual_num_kv_heads=}, {kv_packing=}"
        )

    if not (
        jnp.int32
        == kv_lens.dtype
        == page_indices.dtype
        == cu_q_lens.dtype
        == distribution.dtype
    ):
        raise ValueError(
            f"Expected int32 dtype for {kv_lens.dtype=}, {page_indices.dtype=},"
            f" {cu_q_lens.dtype=}, {distribution.dtype=}"
        )

    if not (len(kv_lens.shape) == len(page_indices.shape) == len(cu_q_lens.shape) == 1):
        raise ValueError(
            f"Expected 1D array for {kv_lens.shape=}, {page_indices.shape=},"
            f" {cu_q_lens.shape=}"
        )

    max_num_seqs = kv_lens.shape[0]
    num_page_indices = page_indices.shape[0]
    if num_page_indices % max_num_seqs != 0:
        raise ValueError(
            f"Expected {num_page_indices=} to be divisible by {max_num_seqs=}."
        )
    if cu_q_lens.shape != (max_num_seqs + 1,):
        raise ValueError(f"Expected {cu_q_lens.shape=} to be ({max_num_seqs + 1},).")
    if distribution.shape != (3,):
        raise ValueError(f"Expected {distribution.shape=} to be (3,).")

    if page_size % kv_packing != 0:
        raise ValueError(f"{page_size=} must be divisible by {kv_packing=}.")
    if sliding_window is not None and sliding_window <= 0:
        raise ValueError(f"{sliding_window=} must be positive.")
    if soft_cap is not None and soft_cap == 0.0:
        raise ValueError(f"{soft_cap=} must not be 0.0.")
    if chunk_prefill_size is not None and chunk_prefill_size <= 0:
        raise ValueError(f"{chunk_prefill_size=} must be positive.")

    def _validate_block_sizes(block_sizes, prefix):
        if block_sizes is None:
            return
        bq_sz, bkv_sz, bq_csz, bkv_csz = block_sizes
        if not (bq_csz > 0 and bq_sz % bq_csz == 0):
            raise ValueError(
                f"{prefix} {bq_csz=} and {bq_sz=} must satisfy (0 < bq_csz and bq_sz"
                " % bq_csz == 0)."
            )
        if not (bkv_csz > 0 and bkv_sz % bkv_csz == 0):
            raise ValueError(
                f"{prefix} {bkv_csz=} and {bkv_sz=} must satisfy (0 < bkv_csz and"
                " bkv_sz % bkv_csz == 0)."
            )
        if bkv_sz % page_size != 0:
            raise ValueError(f"{prefix} {bkv_sz=} must be divisible by {page_size=}.")
        if bkv_csz % page_size != 0:
            raise ValueError(f"{prefix} {bkv_csz=} must be divisible by {page_size=}.")

    _validate_block_sizes(d_block_sizes, "decode")
    _validate_block_sizes(p_block_sizes, "prefill")
    _validate_block_sizes(m_block_sizes, "mixed")

    if vmem_limit_bytes is not None and vmem_limit_bytes <= 0:
        raise ValueError(f"{vmem_limit_bytes=} must be positive.")

    # No constraints for the following inputs.
    del sm_scale
    del mask_value
    del out_dtype
    del q_scale
    del k_scale
    del v_scale


# TPU v7 decode block cap (tokens). A decode row costs about
# n_blocks * (c0 + bkv_csz * k): a fixed cost c0 per compute block plus a cost k
# per key computed, padding past kv_len included. A block-size sweep of the
# decode kernel (4 q heads, 1 fp8 KV head, head_dim 128, page 128, 32 rows,
# kv_len 1k-64k) put c0 at ~2900 keys' worth of work, so blocks of several
# thousand keys win; 8192 was best from 5k to 64k. Tuned on that one shape:
# other shapes may want other sizes. Sliding-window layers need no cap: a decode
# row's window starts at a page boundary (process_decode), so one block of the
# window plus a page holds it.
_V7_DECODE_MAX_BKV = 8192

# TPU v7 decode stage buffers (see process_decode), used when the KV ring takes
# at most a quarter of VMEM: KV prefetch runs _DECODE_NUM_BKV_BUFS - 2 blocks
# ahead, queries _DECODE_NUM_BQ_BUFS - 1 rows ahead. On a decode kernel bench
# (4 q heads, 1 fp8 KV head, 32 rows) the ring cut a 5-page sliding-window
# block's time by ~6% and an 8192-token block's by 4-7%. Measured on v7 only.
_DECODE_NUM_BKV_BUFS = 4
_DECODE_NUM_BQ_BUFS = 3
# With the ring, decode queries and outputs up to this size per call move as one
# DMA each instead of one per row.
_DECODE_MAX_BATCHED_QO_BYTES = 1024 * 1024
# Decode page DMAs issued per trip of their fetch loop.
_DECODE_FETCH_UNROLL = 8
# Compute consecutive one-block decode rows two at a time (where the decode stage
# allows it, see decode_row_pairs). The arithmetic is the same either way.
_DECODE_ROW_PAIRS = True
# With pairs, a KV ring of this many buffers, used when it takes at most half of
# VMEM: each pair's two blocks are fetched while the two pairs before it compute,
# so a pair whose compute ran short of its fetch does not stall the next one. On
# a decode kernel bench (4 q heads, 1 bf16 KV head, 32 rows of 5.2k-5.6k tokens,
# one 6144-token block each) the kernel ran 38.7 -> 36.9 us at 32 rows and
# 21.2 -> 20.4 us at 16 rows; 8 buffers were no faster. Measured on v7 only.
_DECODE_PAIR_NUM_BKV_BUFS = 6
# Decode calls copy each row's page-table entries up to its kv_len to SMEM (DMAs
# in the prologue) instead of scalar-prefetching every row's pages_per_seq entries
# (128 KiB at 32 rows x 1024). Mosaic moves the 1-D int32 table in tiles of 512
# bytes, the unit of a row's copy.
_DECODE_PAGE_TABLE_DMA = True
_PAGE_TABLE_DMA_UNIT = 128
# A call whose queries and new KV rows take at most this many bytes (every decode
# bucket) reserves only its scratch plus _SMALL_CALL_VMEM_HEADROOM_BYTES (Mosaic's
# temporaries and spills) instead of all of VMEM: XLA keeps a call's VMEM limit
# reserved across it, so at the default nothing stays resident across an
# attention layer. Larger calls keep the default.
_SMALL_CALL_MAX_BYTES = 1024 * 1024
_SMALL_CALL_VMEM_HEADROOM_BYTES = 16 * 1024 * 1024
# The headroom of a decode call that computes rows in pairs (one 16-bit KV head)
# with at most 4 q heads, head_dim 128 and blocks of at most
# _DECODE_PAIRS_HEADROOM_MAX_BLOCK tokens, the shapes measured to compile and run
# with none at 1-32 rows. VMEM it does not reserve stays with XLA's prefetches
# across the attention layer.
_DECODE_PAIRS_VMEM_HEADROOM_BYTES = 2 * 1024 * 1024
_DECODE_PAIRS_HEADROOM_MAX_BLOCK = 6144


def get_default_block_sizes(
    q_dtype,
    kv_dtype,
    actual_num_q_heads,
    actual_num_kv_heads,
    head_dim,
    page_size,
    max_num_tokens,
    max_num_seqs,
    pages_per_seq,
    *,
    case: RpaCase = RpaCase.MIXED,
    sliding_window: int | None = None,
):
    """Get (bq, bkv_sz, bq_csz, bkv_csz) by some heuristic formulas.

    Note the default block sizes are not necessarily optimal.
    """
    tpu_version = get_tpu_version()

    kv_packing = get_dtype_packing(kv_dtype)
    num_kv_heads_x2 = next_power_of_2(align_to(actual_num_kv_heads * 2, kv_packing))
    head_dim = align_to(head_dim, 128)
    num_q_heads_per_kv_head = next_power_of_2(actual_num_q_heads // actual_num_kv_heads)

    max_q = next_power_of_2(max_num_tokens)
    max_kv = pages_per_seq * page_size

    min_bkv_sz_to_peak = (
        16 * 1024 * 1024 * kv_packing // 4 // head_dim // num_kv_heads_x2
    )

    match tpu_version:
        case 5 | 6:
            if case == RpaCase.DECODE:
                bq_sz = 1
                bkv_sz = min(min_bkv_sz_to_peak, max_kv)
                bq_csz = 1
                bkv_csz = min(min_bkv_sz_to_peak, max_kv)
            else:
                bq_sz = min(1024 // num_q_heads_per_kv_head, max_q // 2)
                bkv_sz = min(1024, max_kv)
                bq_csz = min(512 // num_q_heads_per_kv_head, max_q)
                bkv_csz = min(512, align_to(max_kv // 2, page_size))
        case 7:
            if case == RpaCase.DECODE:
                bq_sz = 1
                bq_csz = 1
                # A decode row computes cdiv(kv_len, bkv_csz) whole compute blocks,
                # so a block of min_bkv_sz_to_peak (32768 tokens for one fp8 KV
                # head) costs the same at any context. Cap the blocks; on
                # sliding-window layers, size them to the window's pages.
                bkv_sz = min(min_bkv_sz_to_peak, max_kv, _V7_DECODE_MAX_BKV)
                if sliding_window is not None:
                    bkv_sz = min(
                        bkv_sz, align_to(sliding_window, page_size) + page_size
                    )
                bkv_csz = bkv_sz
            else:
                bq_sz = min(2048 // num_q_heads_per_kv_head, max_q // 2)
                bkv_sz = min(2048, max_kv)
                bq_csz = min(1024 // num_q_heads_per_kv_head, max_q // 2)
                bkv_csz = min(512, align_to(max_kv // 2, page_size))
        case _:
            raise NotImplementedError(f"Unsupported {tpu_version=}.")

    # The query compute block should never exceed the query fetch block.
    bq_csz = min(bq_csz, bq_sz)

    return {
        "bq_sz": max(1, bq_sz),
        "bkv_sz": align_to(bkv_sz, page_size),
        "bq_csz": max(1, bq_csz),
        "bkv_csz": align_to(bkv_csz, page_size),
    }


@jax.jit(
    static_argnames=(
        "use_causal_mask",
        "skip_kv_mask",
        "skip_kv_update",
        "sm_scale",
        "sliding_window",
        "soft_cap",
        "out_dtype",
        "mask_value",
        "q_scale",
        "k_scale",
        "v_scale",
        "chunk_prefill_size",
        "d_block_sizes",
        "p_block_sizes",
        "m_block_sizes",
        "vmem_limit_bytes",
        "debug_mode",
        "disable_bounds_checks",
        "disable_semaphore_checks",
        "decode_token_major_out",
        "decode_qkv",
    ),
    donate_argnames=("queries", "keys", "values", "kv_cache"),
)
def ragged_paged_attention(
    queries: jax.Array,  # [max_num_tokens, actual_num_q_heads, actual_head_dim]
    keys: jax.Array,  # [max_num_tokens, actual_num_kv_heads, actual_head_dim]
    values: jax.Array,  # [max_num_tokens, actual_num_kv_heads, actual_head_dim]
    # [total_num_pages, page_size, num_kv_heads_x2 // kv_packing, kv_packing, head_dim]
    kv_cache: jax.Array,
    kv_lens: jax.Array,  # i32[max_num_seqs]
    page_indices: jax.Array,  # i32[max_num_seqs * pages_per_seq]
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    distribution: jax.Array,  # i32[3]
    *,
    use_causal_mask: bool = True,
    skip_kv_mask: bool = False,
    skip_kv_update: bool = False,
    sm_scale: float = 1.0,
    sliding_window: int | None = None,
    soft_cap: float | None = None,
    out_dtype: Any = None,
    mask_value: float | None = None,
    q_scale: float | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
    # Kernel optimization params.
    chunk_prefill_size: int | None = None,
    # Kernel tuning params for decode, prefill, and mixed cases.
    # Each case takes a tuple of (bq_sz, bkv_sz, bq_csz, bkv_csz).
    # - bq_sz: the block size for the query fetching.
    # - bkv_sz: the block size for the kv fetching.
    # - bq_csz: the compute size of the block query.
    # - bkv_csz: the compute size of the block kv.
    d_block_sizes: tuple[int, int, int, int] | None = None,
    p_block_sizes: tuple[int, int, int, int] | None = None,
    m_block_sizes: tuple[int, int, int, int] | None = None,
    vmem_limit_bytes: int | None = None,
    # Debug params.
    debug_mode: bool = False,
    disable_bounds_checks: bool = True,
    disable_semaphore_checks: bool = True,
    decode_token_major_out: bool = False,
    decode_qkv: bool = False,
):
    """Ragged paged attention that supports mixed prefill and decode.

    Args:
      queries: concatenated all sequences' queries.
      keys: concatenated all sequences' keys (quantized).
      values: concatenated all sequences' values (quantized).
      kv_cache: paged KV cache with TPU-friendly shape.
      kv_lens: padded kv lengths. Only the first num_seqs values are valid.
      page_indices: flattened page indices look-up table by (seq_id, page_id).
      cu_q_lens: the cumulative sum of the effective query lengths. Similar to
        kv_lens, only the first num_seqs+1 values are valid.
      distribution: (i, j, k) represents that sequences[0:i] are decode-only,
        sequences[i:j] are chunked-prefill-only, and sequences[j:k] are mixed. The
        k is also the total number of sequences.
      use_causal_mask: if true, use causal mask.
      skip_kv_mask: only set to true if use_causal_mask=False and each dynamic
        kv_len % bkv_csz == 0. Set to true can improve performance.
      sm_scale: the softmax scale which will be applied to the Q@K^T.
      sliding_window: the sliding window size for the attention.
      soft_cap: the logit soft cap for the attention.
      out_dtype: the dtype of the output and the accumulator for matmul. Set
        lower for better performance, set higher for better accuracy. If None, it
        uses q.dtype.
      mask_value: mask value for causal mask.
      q_scale: the scale for the query.
      k_scale: the scale for the key.
      v_scale: the scale for the value.
      chunk_prefill_size: the chunk prefill size for the attention.
      d_block_sizes: the block sizes for the decode case.
      p_block_sizes: the block sizes for the prefill case.
      m_block_sizes: the block sizes for the mixed case.
      vmem_limit_bytes: the vmem limit for the pallas kernel.
      debug_mode: if true, RPA does not issue any DMAs or run flash attention but
        print debug info. Need to compile with `--xla_tpu_enable_log_recorder`.
      disable_bounds_checks: if true, disable bounds checks.
      disable_semaphore_checks: if true, disable semaphore checks.
      decode_token_major_out: the caller runs only decode rows (one query token
        each); the output is token-major in VMEM, [max_num_tokens, num q heads *
        head_dim], so no XLA relayout of it runs after the kernel. Padding rows are
        zero. Needs v7 and the decode stage's batched queries.
      decode_qkv: with decode_token_major_out, queries is the step's qkv
        projection [max_num_tokens, (num q heads + 2) * head_dim] (one KV head, its
        K then V after the queries) and keys and values are None. The kernel reads
        the queries and the new K|V rows from it in VMEM, so no XLA split,
        relayout or K|V merge of them runs before it. The call must hold decode rows
        only: its unused mixed stage would write zero K|V rows to the cache.

    Returns:
      The output of the attention.
    """
    q, k, v = queries, keys, values
    qkv = None
    if decode_qkv:
        if keys is not None or values is not None or not decode_token_major_out:
            raise ValueError(
                "decode_qkv takes the qkv projection alone, with decode_token_major_out"
            )
        qkv = queries
        q, k, v = jax.eval_shape(
            functools.partial(_split_decode_qkv, head_dim=kv_cache.shape[-1]), qkv
        )
        if q.shape[1] % 2:
            raise ValueError("decode_qkv takes an even number of query heads")
    tpu_version = get_tpu_version()

    if out_dtype is None:
        out_dtype = jnp.float32 if q.dtype == jnp.float32 else jnp.bfloat16

    if mask_value is None:
        # We do not set to -inf directly because (-inf) - (-inf) is nan.
        mask_value = cast(float, jnp.finfo(out_dtype).min)

    if vmem_limit_bytes is None:
        # TODO: change this to use
        # `get_vmem_estimate_bytes` when VREG spilling is fixed.
        vmem_limit_bytes = pltpu.get_tpu_info().vmem_capacity_bytes

    static_validate_inputs(
        q,
        k,
        v,
        kv_cache,
        kv_lens,
        page_indices,
        cu_q_lens,
        distribution,
        use_causal_mask=use_causal_mask,
        skip_kv_mask=skip_kv_mask,
        sm_scale=sm_scale,
        sliding_window=sliding_window,
        soft_cap=soft_cap,
        out_dtype=out_dtype,
        mask_value=mask_value,
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        chunk_prefill_size=chunk_prefill_size,
        d_block_sizes=d_block_sizes,
        p_block_sizes=p_block_sizes,
        m_block_sizes=m_block_sizes,
        vmem_limit_bytes=vmem_limit_bytes,
    )

    actual_num_q_heads = q.shape[1]
    actual_head_dim = q.shape[2]
    actual_num_kv_heads = k.shape[1]

    actual_num_q_heads_per_kv_head = actual_num_q_heads // actual_num_kv_heads
    if decode_qkv:
        # The kernel takes the queries and the new K|V rows from the projection;
        # only their layouts are needed, to size the decode buffers.
        q, kv = jax.eval_shape(
            functools.partial(prepare_inputs, fuse_non_tiling_axis_swap=False), q, k, v
        )
    else:
        q, kv = prepare_inputs(q, k, v, fuse_non_tiling_axis_swap=False)
    # Measured on v7 only (decode compute blocks of up to 8192 tokens there).
    small_call = (
        tpu_version >= 7
        and math.prod(q.shape) * q.dtype.itemsize
        + math.prod(kv.shape) * kv.dtype.itemsize
        <= _SMALL_CALL_MAX_BYTES
    )
    (
        _,
        max_num_tokens,
        num_q_heads_per_kv_head_per_q_packing,
        q_packing,
        head_dim,
    ) = q.shape
    page_size = kv_cache.shape[1]
    num_kv_heads_x2_per_kv_packing = kv_cache.shape[2]
    max_num_seqs = kv_lens.shape[0]
    num_page_indices = page_indices.shape[0]
    assert num_page_indices % max_num_seqs == 0
    pages_per_seq = num_page_indices // max_num_seqs
    num_q_heads_per_kv_head = num_q_heads_per_kv_head_per_q_packing * q_packing
    q_layout = q

    def run_rpa_kernel(
        q,
        kv,
        kv_cache,
        *,
        bq_sz,
        bkv_sz,
        bq_csz,
        bkv_csz,
        static_q_len=None,
        case: RpaCase = RpaCase.MIXED,
    ):
        token_major_out = decode_token_major_out and case == RpaCase.DECODE
        # decode_qkv: the projection, in the q slot, in VMEM.
        qkv_in = decode_qkv and case == RpaCase.DECODE
        q_space = pltpu.VMEM if qkv_in else pltpu.HBM
        # decode_qkv: no input for the new K|V rows (merged from the projection).
        in_specs = [
            pl.BlockSpec(memory_space=q_space),
            *([] if qkv_in else [pl.BlockSpec(memory_space=pltpu.HBM)]),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ]

        out_specs = [
            pl.BlockSpec(memory_space=pltpu.VMEM if token_major_out else pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ]

        bkv_stride = num_kv_heads_x2_per_kv_packing
        if has_bank_conflicts(bkv_stride):
            bkv_stride += 1

        num_bkv_bufs = num_bq_bufs = 2
        bq_rows = bq_sz
        bkv_buf_bytes = (
            bkv_sz
            * bkv_stride
            * math.prod(kv_cache.shape[3:])
            * jnp.dtype(kv_cache.dtype).itemsize
        )
        if (
            case == RpaCase.DECODE
            and tpu_version >= 7
            and _DECODE_NUM_BKV_BUFS * bkv_buf_bytes <= vmem_limit_bytes // 4
        ):
            num_bkv_bufs = _DECODE_NUM_BKV_BUFS
            num_bq_bufs = _DECODE_NUM_BQ_BUFS
            q_bytes = (
                max_num_seqs
                * actual_num_kv_heads
                * math.prod(q_layout.shape[2:])
                * jnp.dtype(q_layout.dtype).itemsize
            )
            if bq_sz == 1 and q_bytes <= _DECODE_MAX_BATCHED_QO_BYTES:
                # Every decode row's queries and outputs in one buffer each.
                num_bq_bufs, bq_rows = 1, max_num_seqs
        # Measured on one bf16 KV head per device (the K transpose is 16-bit).
        decode_row_pairs = (
            _DECODE_ROW_PAIRS
            and num_bq_bufs == 1
            and bkv_csz == bkv_sz
            and actual_num_kv_heads == 1
            and jnp.dtype(kv_cache.dtype).itemsize == 2
            and not debug_mode
        )
        if (
            decode_row_pairs
            and _DECODE_PAIR_NUM_BKV_BUFS * bkv_buf_bytes <= vmem_limit_bytes // 2
        ):
            num_bkv_bufs = _DECODE_PAIR_NUM_BKV_BUFS

        bkv_double_buf = pltpu.VMEM(
            (num_bkv_bufs, bkv_sz, bkv_stride, *kv_cache.shape[3:]),
            kv_cache.dtype,
        )

        bq_double_buf = pltpu.VMEM(
            (num_bq_bufs, actual_num_kv_heads, bq_rows, *q_layout.shape[2:]),
            q_layout.dtype,
        )

        bo_double_buf = bq_double_buf

        l_scratch = pltpu.VMEM(
            (actual_num_kv_heads, bq_sz * num_q_heads_per_kv_head, 128),
            out_dtype,
        )
        m_scratch = l_scratch

        acc_scratch = pltpu.VMEM(
            (actual_num_kv_heads, bq_sz * num_q_heads_per_kv_head, head_dim),
            out_dtype,
        )

        scratch_shapes = [
            bkv_double_buf,  # (bkv_x2_ref) Double buffering for kv block.
            bq_double_buf,  # (bq_x2_ref) Double buffering for q block.
            bo_double_buf,  # (bo_x2_ref) Double buffering for output block.
            # Semaphores for the buffers of bkv, bq, bo and bkv_update.
            pltpu.SemaphoreType.DMA((4, max(num_bkv_bufs, num_bq_bufs))),
            # Intermediate buffers per kv head for flash attention.
            l_scratch,
            m_scratch,
            acc_scratch,
            # (sem_ids_ref) The bq, bkv and bo buffer each stream uses next.
            pltpu.SMEM((3,), jnp.int32),
            # (bo_ids_ref) The seq and bo index each bo buffer was last sent for.
            pltpu.SMEM((2 * num_bq_bufs,), jnp.int32),
            # (bkv_update_ids_ref) The seq, offset, size and block start page of each
            # bkv buffer's pending KV cache update, and the tokens its last decode
            # block holds; then the decode prefetch cursor.
            pltpu.SMEM((5 * num_bkv_bufs + 2,), jnp.int32),
        ]
        if token_major_out and num_bq_bufs != 1:
            raise ValueError(
                "decode_token_major_out needs the decode stage's batched queries (the "
                f"v7 KV ring and at most {_DECODE_MAX_BATCHED_QO_BYTES} bytes of them)"
            )
        if decode_row_pairs:
            # (kt_scratch) A decode block's K transposed.
            scratch_shapes.append(pltpu.VMEM((head_dim, bkv_csz), kv_cache.dtype))
        if qkv_in and not token_major_out:
            raise ValueError("decode_qkv runs with decode_token_major_out")
        if qkv_in:
            # The new K|V rows, merged from the projection (last before the page
            # table's, see _ragged_paged_attention_kernel).
            scratch_shapes.append(pltpu.VMEM(kv.shape, kv.dtype))
        call_vmem_limit_bytes = vmem_limit_bytes
        if small_call:
            scratch_vmem_bytes = sum(
                math.prod(buf.shape) * jnp.dtype(buf.dtype).itemsize
                for buf in scratch_shapes
                if getattr(buf, "memory_space", None) == pltpu.VMEM
            )
            headroom = (
                _DECODE_PAIRS_VMEM_HEADROOM_BYTES
                if decode_row_pairs
                and num_q_heads_per_kv_head <= 4
                and head_dim == 128
                and bkv_csz <= _DECODE_PAIRS_HEADROOM_MAX_BLOCK
                else _SMALL_CALL_VMEM_HEADROOM_BYTES
            )
            call_vmem_limit_bytes = min(vmem_limit_bytes, scratch_vmem_bytes + headroom)

        # Measured on v7 only.
        decode_page_table_dma = (
            _DECODE_PAGE_TABLE_DMA
            and case == RpaCase.DECODE
            and tpu_version >= 7
            and pages_per_seq % _PAGE_TABLE_DMA_UNIT == 0
            and not debug_mode
        )
        if decode_page_table_dma:
            scalar_prefetches = (kv_lens, cu_q_lens, distribution)
            in_specs = [pl.BlockSpec(memory_space=pltpu.HBM), *in_specs]
            scratch_shapes += [
                pltpu.SMEM(page_indices.shape, page_indices.dtype),
                pltpu.SemaphoreType.DMA((2,)),
            ]
        else:
            scalar_prefetches = (
                kv_lens,
                # TODO: can we use ragged page_indices to save some smem?
                page_indices,
                cu_q_lens,
                distribution,
            )

        scope_name = (
            f"RPA{case.symbol}-p_{page_size}-bq_{bq_sz}_{bq_csz}-bkv_{bkv_sz}_{bkv_csz}"
        )
        if sliding_window is not None:
            scope_name += f"-sw_{sliding_window}"
        kernel = pl.pallas_call(
            functools.partial(
                _ragged_paged_attention_kernel,
                use_causal_mask=use_causal_mask,
                skip_kv_mask=skip_kv_mask,
                skip_kv_update=skip_kv_update,
                sm_scale=sm_scale,
                sliding_window=sliding_window,
                soft_cap=soft_cap,
                mask_value=mask_value,
                q_scale=q_scale,
                k_scale=k_scale,
                v_scale=v_scale,
                static_q_len=static_q_len,
                bq_sz=bq_sz,
                bkv_sz=bkv_sz,
                bq_csz=bq_csz,
                bkv_csz=bkv_csz,
                case=case,
                decode_row_pairs=decode_row_pairs,
                decode_token_major_out=token_major_out,
                decode_qkv=qkv_in,
                decode_page_table_dma=decode_page_table_dma,
                debug_mode=debug_mode,
            ),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=len(scalar_prefetches),
                in_specs=in_specs,
                out_specs=out_specs,
                grid=(1,),
                scratch_shapes=scratch_shapes,
            ),
            compiler_params=pltpu.CompilerParams(
                # TODO: since each sequence depends on the previous
                # one, we need some extra work to support Megacore mode.
                dimension_semantics=("arbitrary",),
                vmem_limit_bytes=call_vmem_limit_bytes,
                # Paged attention invokes multiple small DMAs for each pages
                # instead of a single large DMA. Therefore, the overhead of bounds
                # checking becomes too significant so we disable it.
                disable_bounds_checks=disable_bounds_checks,
                # Only set to true if you gurantee there is no race condition.
                disable_semaphore_checks=disable_semaphore_checks,
            ),
            out_shape=[
                jax.ShapeDtypeStruct(
                    (max_num_tokens, actual_num_q_heads * actual_head_dim), q.dtype
                )
                if token_major_out
                else pltpu.HBM(shape=q.shape, dtype=q.dtype),
                pltpu.HBM(shape=kv_cache.shape, dtype=kv_cache.dtype),
            ]
            if tpu_version >= 7
            else [
                jax.ShapeDtypeStruct(shape=q.shape, dtype=q.dtype),
                jax.ShapeDtypeStruct(shape=kv_cache.shape, dtype=kv_cache.dtype),
            ],
            input_output_aliases={5 if qkv_in else 6: 1}
            if token_major_out
            else {4: 0, 6: 1},
            name=scope_name,
        )

        # decode_qkv: no new K|V input (see in_specs).
        inputs = (q, kv, kv_cache) if not qkv_in else (q, kv_cache)
        if tpu_version >= 7:
            spaces = [spec.memory_space for spec in in_specs]

            # jit to color the memory since the q, kv are just preprocessed.
            @jax.jit
            def run(scalar_prefetches, *inputs):
                return kernel(
                    *scalar_prefetches,
                    *(
                        [pltpu.with_memory_space_constraint(page_indices, pltpu.HBM)]
                        if decode_page_table_dma
                        else []
                    ),
                    *(
                        pltpu.with_memory_space_constraint(x, space)
                        for x, space in zip(inputs, spaces[-len(inputs) :])
                    ),
                )
        else:
            # TODO: v6 has issues with pinning aliased memory.
            def run(scalar_prefetches, *inputs):
                extra = [page_indices] if decode_page_table_dma else []
                return kernel(*scalar_prefetches, *extra, *inputs)

        return run(scalar_prefetches, *inputs)

    def _prepare_block_sizes(block_sizes, case):
        if block_sizes is None:
            return get_default_block_sizes(
                q.dtype,
                kv_cache.dtype,
                actual_num_q_heads,
                actual_num_kv_heads,
                head_dim,
                page_size,
                max_num_tokens,
                max_num_seqs,
                pages_per_seq,
                case=case,
                sliding_window=sliding_window,
            )
        return {
            "bq_sz": block_sizes[0],
            "bkv_sz": block_sizes[1],
            "bq_csz": block_sizes[2],
            "bkv_csz": block_sizes[3],
        }

    if decode_token_major_out:
        if tpu_version < 7 or chunk_prefill_size is not None:
            raise ValueError("decode_token_major_out runs v7's decode stage alone")
        if (
            actual_num_kv_heads != 1
            or head_dim != 128
            or q.dtype != jnp.bfloat16
            or max_num_tokens > max_num_seqs  # one bo buffer row per token
        ):
            raise ValueError(
                "decode_token_major_out takes bf16 queries, one KV head of head_dim "
                "128 and at most one token per sequence slot"
            )

        def decode_stage(kv_cache):
            return run_rpa_kernel(
                qkv if decode_qkv else q,
                kv,
                kv_cache,
                **_prepare_block_sizes(d_block_sizes, RpaCase.DECODE),
                static_q_len=1,
                case=RpaCase.DECODE,
            )

        # The mixed stage has no rows here and never runs, but it stays in the
        # program with the KV cache flowing through it: without it XLA assigns the
        # decode program's memory differently (a hybrid model's Mamba caches were
        # left in HBM, a slower step). Its attention output is never read.
        mixed = functools.partial(
            run_rpa_kernel,
            **_prepare_block_sizes(m_block_sizes, RpaCase.MIXED),
            static_q_len=None,
            case=RpaCase.MIXED,
        )

        def unused_mixed_stage(run_mixed, operands):
            return lax.cond(
                distribution[2] > distribution[1],
                run_mixed,
                lambda operands: operands,
                operands,
            )[-1]

        if decode_qkv:
            # Zero queries and K|V rows, so the projection is not an operand (nor
            # an XLA merge of its K|V): decode-only buckets (decode_only_tokens)
            # never have mixed rows, and taken, this branch would write zero K|V
            # to the cache. Before the decode stage: after it, XLA
            # started the prefetches of the ops after attention (the output
            # projection's weight) only once the cond was past, so they waited
            # exposed after the kernel.
            def run_mixed_zero_qkv(operands):
                (kv_cache,) = operands
                q_zero = jnp.zeros(q_layout.shape, q_layout.dtype)
                kv_zero = jnp.zeros(kv.shape, kv.dtype)
                return (mixed(q_zero, kv_zero, kv_cache)[1],)

            kv_cache = unused_mixed_stage(run_mixed_zero_qkv, (kv_cache,))
            return decode_stage(kv_cache)

        out, kv_cache = decode_stage(kv_cache)
        kv_cache = unused_mixed_stage(
            lambda operands: mixed(operands[0], kv, operands[1]), (q, kv_cache)
        )
        return out, kv_cache

    # Decode-only
    q, kv_cache = run_rpa_kernel(
        q,
        kv,
        kv_cache,
        **_prepare_block_sizes(d_block_sizes, RpaCase.DECODE),
        static_q_len=1,
        case=RpaCase.DECODE,
    )
    if chunk_prefill_size is not None:
        # Prefill-only
        q, kv_cache = run_rpa_kernel(
            q,
            kv,
            kv_cache,
            **_prepare_block_sizes(p_block_sizes, RpaCase.PREFILL),
            static_q_len=chunk_prefill_size,
            case=RpaCase.PREFILL,
        )

    # Mixed: sequences [distribution[1], distribution[2]). On an all-decode step
    # that range is empty and the launch does nothing; skip it at run time, so
    # one compiled program still serves decode and mixed steps.
    def run_mixed(operands):
        q, kv_cache = operands
        return run_rpa_kernel(
            q,
            kv,
            kv_cache,
            **_prepare_block_sizes(m_block_sizes, RpaCase.MIXED),
            static_q_len=None,
            case=RpaCase.MIXED,
        )

    q, kv_cache = lax.cond(
        distribution[2] > distribution[1],
        run_mixed,
        lambda operands: operands,
        (q, kv_cache),
    )

    return (
        prepare_outputs(
            q,
            actual_num_q_heads_per_kv_head,
            actual_head_dim,
            fuse_non_tiling_axis_swap=False,
        ),
        kv_cache,
    )


@jax.jit(
    static_argnames=(
        "use_causal_mask",
        "skip_kv_mask",
        "skip_kv_update",
        "sm_scale",
        "sliding_window",
        "soft_cap",
        "out_dtype",
        "mask_value",
        "q_scale",
        "k_scale",
        "v_scale",
        "chunk_prefill_size",
        "d_block_sizes",
        "p_block_sizes",
        "m_block_sizes",
        "vmem_limit_bytes",
        "debug_mode",
        "disable_bounds_checks",
        "disable_semaphore_checks",
    ),
    donate_argnames=("queries", "keys", "values", "kv_cache_bundle"),
)
def ragged_paged_attention_bundled(
    queries: jax.Array,
    keys: jax.Array,
    values: jax.Array,
    kv_cache_bundle: jax.Array,  # [num_pages, num_layers, page_size, K2/p, p, H]
    layer_idx: jax.Array,  # i32 scalar, dynamic
    kv_lens: jax.Array,
    page_indices: jax.Array,
    cu_q_lens: jax.Array,
    distribution: jax.Array,
    **kwargs,
):
    """Executes ragged paged attention directly against a bundled block-major
    KV cache in place.

    Flattens the multi-layer bundle (shape `[num_pages, num_layers, page_size, ...]`)
    into a flat page view (`[num_pages * num_layers, page_size, ...]`) via zero-copy
    metadata reshape. Logical page indices are remapped to target the specific
    layer's contiguous slots:

      flat_page = page * num_layers + layer_idx

    Because the bundle is laid out block-major (blocks outermost, layers second),
    element `bundle[page, layer]` maps directly to flat row `page * num_layers + layer`.
    The inner Pallas kernel writes exclusively into the target layer's slots.

    JAX buffer donation (`donate_argnames`) aliases the output directly to the input
    buffer, ensuring in-place updates without emitting `dynamic_update_slice` or
    incurring intermediate HBM memory traffic.
    """
    num_blocks = kv_cache_bundle.shape[0]
    num_layers = kv_cache_bundle.shape[1]
    flat_bundle = kv_cache_bundle.reshape(
        num_blocks * num_layers, *kv_cache_bundle.shape[2:]
    )
    flat_page_indices = page_indices * num_layers + layer_idx
    out, new_flat_bundle = ragged_paged_attention(
        queries,
        keys,
        values,
        flat_bundle,
        kv_lens,
        flat_page_indices,
        cu_q_lens,
        distribution,
        **kwargs,
    )
    new_bundle = new_flat_bundle.reshape(
        num_blocks, num_layers, *new_flat_bundle.shape[1:]
    )
    return out, new_bundle
