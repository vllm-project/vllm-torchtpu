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
import itertools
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
    out_dtype=jnp.float32,
    *,
    skip_bkv_stride_pad: bool = False,
    num_bkv_bufs: int = 2,
):
    q_packing = get_dtype_packing(q_dtype)
    kv_packing = get_dtype_packing(kv_dtype)
    out_packing = get_dtype_packing(out_dtype)
    num_q_heads_per_kv_head = align_to(actual_num_q_heads_per_kv_head, q_packing)
    bkv_stride = cdiv(actual_num_kv_heads * 2, kv_packing)
    if not skip_bkv_stride_pad and has_bank_conflicts(bkv_stride):
        bkv_stride += 1
    head_dim = align_to(actual_head_dim, 128)

    total_bits = (
        # bkv_x2_ref (or multi-slot ring)
        (num_bkv_bufs * bkv_sz * bkv_stride * kv_packing * head_dim)
        * (32 // kv_packing)
        +
        # bq_x2_ref + bo_x2_ref
        2
        * (2 * actual_num_kv_heads * bq_sz * num_q_heads_per_kv_head * head_dim)
        * (32 // q_packing)
        +
        # l_ref + m_ref
        2
        * (actual_num_kv_heads * bq_sz * num_q_heads_per_kv_head * 128)
        * (32 // out_packing)
        +
        # acc_ref
        (actual_num_kv_heads * bq_sz * num_q_heads_per_kv_head * head_dim)
        * (32 // out_packing)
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


def _ragged_paged_attention_kernel(*args, **kwargs):
    distribution_ref = args[3]
    start_seq_idx, end_seq_idx = kwargs["case"].get_range(distribution_ref)

    @pl.loop(start_seq_idx, end_seq_idx)
    def _(seq_idx):
        return _ragged_paged_attention_kernel_loop(
            seq_idx,
            *args,
            **kwargs,
        )


def _ragged_paged_attention_kernel_loop(
    seq_idx,
    # Prefetch
    kv_lens_ref,  # [max_num_seqs]
    page_indices_ref,  # [max_num_seqs * pages_per_seq]
    cu_q_lens_ref,  # [max_num_seqs + 1]
    # TODO(jevinjiang): merge these into one so we can save SMEM.
    distribution_ref,  # [3] (decode_end, prefill_end, mixed_end)
    sem_ids_ref,  # [3] (bq_sem_idx, bkv_sem_idx, bo_sem_idx)
    # [4] (bo_sem_0_seq_idx, bo_sem_1_seq_idx, bo_sem_0_bo_idx, bo_sem_1_bo_idx)
    bo_ids_ref,
    # [6] (bkv_sem_0_seq_idx, bkv_sem_1_seq_idx, bkv_sem_0_offset, bkv_sem_1_offset,
    #     bkv_sem_0_sz, bkv_sem_1_sz)
    bkv_update_ids_ref,
    # Input
    # [actual_num_kv_heads, max_num_tokens, num_q_heads_per_kv_head // q_packing,
    #     q_packing, head_dim]
    q_hbm_ref,
    kv_hbm_ref,  # [max_num_tokens, num_kv_heads_x2 // kv_packing, kv_packing, head_dim]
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
    # [2, bkv_sz, num_kv_heads_x2 // kv_packing (+ 1), kv_packing, head_dim]
    bkv_x2_ref,
    # [2, actual_num_kv_heads, bq_sz, num_q_heads_per_kv_head // q_packing, q_packing,
    #     head_dim]
    bq_x2_ref,
    # [2, actual_num_kv_heads, bq_sz, num_q_heads_per_kv_head // q_packing, q_packing,
    #     head_dim]
    bo_x2_ref,
    sems,  # [4, 2]
    l_ref,  # [actual_num_kv_heads, bq_sz * num_q_heads_per_kv_head, 128],
    m_ref,  # [actual_num_kv_heads, bq_sz * num_q_heads_per_kv_head, 128],
    acc_ref,  # [actual_num_kv_heads, bq_sz * num_q_heads_per_kv_head, head_dim],
    bq_all_ref=None,
    l_all_ref=None,
    m_all_ref=None,
    acc_all_ref=None,
    *,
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
    debug_mode: bool = False,
):
    assert q_hbm_ref.shape == o_hbm_ref.shape
    assert q_hbm_ref.shape[-1] == kv_cache_hbm_ref.shape[-1]

    if case == RpaCase.DECODE:
        use_causal_mask = False

    out_dtype = acc_ref.dtype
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
    num_bkv_bufs = bkv_x2_ref.shape[0]
    use_bkv_ring = num_bkv_bufs > 2
    num_lanes = pltpu.get_tpu_info().num_lanes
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
    start_seq_idx, end_seq_idx = case.get_range(distribution_ref)
    num_seqs = end_seq_idx - start_seq_idx

    share_bq_bo = bo_x2_ref.shape != bq_x2_ref.shape
    if share_bq_bo:
        bo_x2_ref = bq_x2_ref

    if bq_all_ref is not None:
        min_shared_pages = max(1, bkv_csz // page_size)
        shared_sq = static_q_len if static_q_len is not None else 1

        @pl.when(seq_idx == start_seq_idx)
        def _detect_shared_prefix_pages():
            last_seq = jnp.maximum(end_seq_idx - 1, start_seq_idx)
            first_p_base = start_seq_idx * pages_per_seq
            can_share = (
                (num_seqs >= 2)
                & (cu_q_lens_ref[end_seq_idx] <= max_num_tokens)
                & (
                    (cu_q_lens_ref[start_seq_idx] * num_q_heads_per_kv_head)
                    % pltpu.get_tpu_info().num_sublanes
                    == 0
                )
                & (
                    kv_lens_ref[start_seq_idx]
                    >= min_shared_pages * page_size + shared_sq
                )
                & (kv_lens_ref[last_seq] >= min_shared_pages * page_size + shared_sq)
                & (
                    page_indices_ref[first_p_base + min_shared_pages - 1]
                    == page_indices_ref[last_seq * pages_per_seq + min_shared_pages - 1]
                )
            )

            @pl.when(can_share)
            def _scan_shared_pages():
                sem_ids_ref[3] = (kv_lens_ref[start_seq_idx] - shared_sq) // page_size

                @pl.loop(start_seq_idx + 1, end_seq_idx)
                def _min_kv_loop(s):
                    sem_ids_ref[3] = jnp.minimum(
                        sem_ids_ref[3], (kv_lens_ref[s] - shared_sq) // page_size
                    )

                @pl.loop(0, sem_ids_ref[3])
                def _check_p_loop(p):
                    p0 = page_indices_ref[first_p_base + p]

                    @pl.loop(start_seq_idx + 1, end_seq_idx)
                    def _check_s_loop(s):
                        sem_ids_ref[3] = jnp.where(
                            page_indices_ref[s * pages_per_seq + p] == p0,
                            sem_ids_ref[3],
                            jnp.minimum(sem_ids_ref[3], p),
                        )

                shared_p = (
                    sem_ids_ref[3]
                    if (page_size % 128 == 0 and bkv_csz >= page_size)
                    else (sem_ids_ref[3] // min_shared_pages) * min_shared_pages
                )
                sem_ids_ref[3] = jnp.where(shared_p >= min_shared_pages, shared_p, 0)

        shared_pages = sem_ids_ref[3]
    else:
        shared_pages = 0
    shared_kv_len = shared_pages * page_size

    q_start = cu_q_lens_ref[seq_idx]
    q_end = cu_q_lens_ref[seq_idx + 1]
    q_len = q_end - q_start
    kv_len = kv_lens_ref[seq_idx]
    kv_q_gap = kv_len - q_len
    cur_seq_start_bkv_idx = 0
    next_seq_start_bkv_idx = 0

    if sliding_window is not None:
        # TODO(jevinjiang): can skip by page_size instead of bkv_sz.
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
        k,  # [step_bkv_csz, head_dim]
        v,  # [step_bkv_csz, head_dim]
        l_ref,  # [actual_bq_csz * num_q_heads_per_kv_head, 128]
        m_ref,  # [actual_bq_csz * num_q_heads_per_kv_head, 128]
        *,
        processed_q_len,
        processed_kv_len,
        effective_kv_len,
        use_causal_mask: bool = use_causal_mask,
        skip_kv_mask: bool = skip_kv_mask,
    ):
        assert len(q.shape) == 2
        assert q.shape[0] % num_q_heads_per_kv_head == 0
        assert q.shape[1] == head_dim
        actual_bq_csz = q.shape[0] // num_q_heads_per_kv_head
        assert k.shape == v.shape
        assert k.shape[1] == head_dim and k.shape[0] % 8 == 0
        assert l_ref.shape == (actual_bq_csz * num_q_heads_per_kv_head, 128)
        assert m_ref.shape == (actual_bq_csz * num_q_heads_per_kv_head, 128)
        assert k.dtype == v.dtype

        # Follow FlashAttention-2 forward pass.
        if q_scale is not None:
            q = q / q_scale
            if jnp.issubdtype(k.dtype, jnp.floating):
                dtype_info = jnp.finfo(k.dtype)
                minval = float(dtype_info.min)
                maxval = float(dtype_info.max)
                q = jnp.clip(q, min=minval, max=maxval)
            q = q.astype(k.dtype)

        s = jnp.matmul(q, k.T, preferred_element_type=jnp.float32).astype(out_dtype)
        s *= sm_scale
        if k_scale is not None:
            s *= k_scale
        if q_scale is not None:
            s *= q_scale
        if soft_cap is not None:
            s = soft_cap * jnp.tanh(s / soft_cap)

        if use_causal_mask or not skip_kv_mask or sliding_window is not None:
            max_kv_len = pages_per_seq * page_size
            int_ty = jnp.int32
            if (
                get_dtype_packing(q_dtype) != 1
                and get_tpu_version() >= 6
                and max_kv_len <= jnp.iinfo(jnp.int16).max
            ):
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
                v = jnp.where(v_span < effective_kv_len_int, v, 0.0)

            if sliding_window is not None:
                mask = mask_and(mask, q_span < k_span + sliding_window)

            if mask is not None:
                s = jnp.where(mask, s, cast(float, mask_value))

        s_rowmax = jnp.max(s, axis=1, keepdims=True)
        m_prev = m_ref[...].astype(out_dtype)
        m_curr = jnp.maximum(m_prev, s_rowmax)
        m_ref[...] = m_curr.astype(m_ref.dtype)
        p = jnp.exp(s - broadcast_minor(m_curr, s.shape))
        exp_m_diff = jnp.exp(m_prev - m_curr)

        p_rowsum = jnp.sum(p, axis=1, keepdims=True, dtype=out_dtype)
        l_prev = l_ref[...].astype(out_dtype)
        l_ref[...] = (exp_m_diff * l_prev + p_rowsum).astype(l_ref.dtype)

        return p, v, exp_m_diff

    def flash_attention_step2_pv(
        p,  # [actual_bq_csz * num_q_heads_per_kv_head, step_bkv_csz]
        v,  # [step_bkv_csz, head_dim]
        exp_m_diff,  # [actual_bq_csz * num_q_heads_per_kv_head, 128]
        o_ref,  # [actual_bq_csz * num_q_heads_per_kv_head, head_dim]
    ):
        assert len(p.shape) == 2
        assert p.shape[0] % num_q_heads_per_kv_head == 0
        assert p.shape[1] == v.shape[0]
        actual_bq_csz = p.shape[0] // num_q_heads_per_kv_head
        assert v.shape[1] == head_dim
        assert exp_m_diff.shape == (actual_bq_csz * num_q_heads_per_kv_head, 128)
        assert o_ref.shape == (actual_bq_csz * num_q_heads_per_kv_head, head_dim)
        pv = jnp.matmul(p, v, preferred_element_type=jnp.float32).astype(out_dtype)
        if v_scale is not None:
            pv *= v_scale
        o_prev = o_ref[...].astype(out_dtype)
        o_ref[...] = (broadcast_minor(exp_m_diff, o_prev.shape) * o_prev + pv).astype(
            o_ref.dtype
        )

    def _async_copy(src, dst, sem, wait):
        if debug_mode:
            # Skip DMA if debug mode is enabled.
            return
        cp = pltpu.make_async_copy(src, dst, sem)
        if wait:
            cp.wait()
        else:
            cp.start()

    def _fetch_bkv(seq_idx, bkv_idx, bkv_sem_idx, *, wait=False):
        sem = sems.at[0, bkv_sem_idx]
        vmem_ref = bkv_x2_ref.at[bkv_sem_idx, :, :num_kv_heads_x2_per_kv_packing]

        cache_hbm_shape = kv_cache_hbm_ref.shape
        cache_hbm_ref = kv_cache_hbm_ref.reshape(
            cache_hbm_shape[0] * cache_hbm_shape[1], *cache_hbm_shape[2:]
        )
        kv_len = kv_lens_ref[seq_idx]
        kv_len_start = shared_kv_len + bkv_idx * bkv_sz
        kv_p_start = shared_pages + bkv_idx * bkv_p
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

            # Fetch effective kv from kv cache. To pipeline multiple DMA calls, we
            # utilize static for loop instead of dynamic for loop.
            for i in range(bkv_p):
                # Ensure only effective kvs are copied.
                sz = jnp.clip(kv_left_frm_cache - i * page_size, 0, page_size)
                # If the page index is out of bound, we set page_idx to the last page.
                # And there will be no copy since sz will be 0.
                page_idx = jnp.minimum(page_indices_offset + i, num_page_indices - 1)

                @pl.when(sz > 0)
                def _copy_page():
                    _async_copy(
                        cache_hbm_ref.at[
                            pl.ds(page_indices_ref[page_idx] * page_size, sz)
                        ],
                        vmem_ref.at[pl.ds(i * page_size, sz)],
                        sem,
                        wait=False,
                    )

                debug_print("[RPA debug] loop_body i={}, sz={}", i, sz)

            new_kv_len_start = q_end - kv_left_frm_new
            debug_print("[RPA debug] new_kv_len_start={}", new_kv_len_start)

            @pl.when(bkv_sz_frm_new > 0)
            def _copy_new():
                _async_copy(
                    kv_hbm_ref.at[pl.ds(new_kv_len_start, bkv_sz_frm_new)],
                    vmem_ref.at[pl.ds(bkv_sz_frm_cache, bkv_sz_frm_new)],
                    sem,
                    wait,
                )
        else:
            dst = vmem_ref.at[pl.ds(0, bkv_sz_frm_cache + bkv_sz_frm_new)]
            _async_copy(
                src=dst,
                dst=dst,
                sem=sem,
                wait=True,
            )
        return kv_len_start + bkv_sz_frm_cache, bkv_sz_frm_new

    def _update_kv_cache(seq_idx, bkv_sem_idx, offset, update_sz, *, wait=False):
        sem = sems.at[3, bkv_sem_idx]
        vmem_ref = bkv_x2_ref.at[bkv_sem_idx, :, :num_kv_heads_x2_per_kv_packing]
        bkv_id = (offset - shared_kv_len) // bkv_sz
        kv_p_start = offset // page_size
        kv_p_end = cdiv(offset + update_sz, page_size)
        ignore = offset % page_size
        p_ignore = (kv_p_start - shared_pages) - bkv_id * bkv_p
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
        debug_print("[RPA debug] bkv_id={}", bkv_id)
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
        bo_ids_ref[bo_sem_idx + 2] = bo_idx
        _send_bo(seq_idx, bo_idx, bo_sem_idx)

    def wait_send_bo(bo_sem_idx):
        old_seq_idx = bo_ids_ref[bo_sem_idx]
        old_bo_idx = bo_ids_ref[bo_sem_idx + 2]

        @pl.when(jnp.logical_and(start_seq_idx <= old_seq_idx, old_seq_idx <= seq_idx))
        def _():
            bo_ids_ref[bo_sem_idx] = -1
            _send_bo(old_seq_idx, old_bo_idx, bo_sem_idx, wait=True)

    def start_update_kv_cache(seq_idx, bkv_sem_idx, offset, update_sz):
        bkv_update_ids_ref[bkv_sem_idx] = seq_idx
        bkv_update_ids_ref[bkv_sem_idx + num_bkv_bufs] = offset
        bkv_update_ids_ref[bkv_sem_idx + 2 * num_bkv_bufs] = update_sz
        _update_kv_cache(seq_idx, bkv_sem_idx, offset, update_sz)

    def wait_update_kv_cache(bkv_sem_idx):
        update_sz = bkv_update_ids_ref[bkv_sem_idx + 2 * num_bkv_bufs]

        @pl.when(update_sz > 0)
        def _():
            seq_idx = bkv_update_ids_ref[bkv_sem_idx]
            offset = bkv_update_ids_ref[bkv_sem_idx + num_bkv_bufs]
            bkv_update_ids_ref[bkv_sem_idx + 2 * num_bkv_bufs] = 0
            _update_kv_cache(seq_idx, bkv_sem_idx, offset, update_sz, wait=True)

    def _advance_bkv_ring_pf():
        pf_seq = sem_ids_ref[4]
        pf_bkv = sem_ids_ref[5]
        pf_sem = sem_ids_ref[6]

        @pl.when(pf_seq < end_seq_idx)
        def _issue_ring_pf():
            start_fetch_bkv(pf_seq, pf_bkv, pf_sem)
            pf_end_bkv = cdiv(kv_lens_ref[pf_seq] - shared_kv_len, bkv_sz)
            nxt_bkv = pf_bkv + 1
            done_seq = nxt_bkv >= pf_end_bkv
            sem_ids_ref[4] = lax.select(done_seq, pf_seq + 1, pf_seq)
            sem_ids_ref[5] = lax.select(done_seq, 0, nxt_bkv)
            sem_ids_ref[6] = lax.select(pf_sem + 1 == num_bkv_bufs, 0, pf_sem + 1)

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
        assert len(ref.shape) == 2
        r, l = ref.shape  # noqa
        assert (sz // step, l) == val.shape
        assert l % 128 == 0
        folds = l // 128
        ref = ref.reshape(r * folds, 128)
        start *= folds
        sz *= folds
        step *= folds
        assert sz % step == 0
        for i in range(folds):
            ref[pl.ds(start + i, sz // step, step)] = val[:, i * 128 : (i + 1) * 128]

    def load_bq(
        bq_sem_idx,
        kv_head_idx,
        start,
        sz,
        *,
        q_vmem_ref=bq_x2_ref,
        q_buf_sz=bq_sz,
    ):
        q_ref = (
            q_vmem_ref.bitcast(jnp.uint32)
            .at[bq_sem_idx, kv_head_idx]
            .reshape(q_buf_sz * num_q_heads_per_kv_head_per_packing, head_dim)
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

    def load_bkv_fp8_pair(bkv_sem_idx, start, sz):
        step = bkv_stride
        kv_ref = (
            bkv_x2_ref.bitcast(jnp.uint32)
            .at[bkv_sem_idx]
            .reshape(bkv_sz * step, head_dim)
        )
        kv = strided_load(kv_ref, start * step, sz * step, step)
        k0 = pltpu.bitcast(kv.astype(jnp.uint8), kv_dtype)
        v0 = pltpu.bitcast((kv >> 8).astype(jnp.uint8), kv_dtype)
        k1 = pltpu.bitcast((kv >> 16).astype(jnp.uint8), kv_dtype)
        v1 = pltpu.bitcast((kv >> 24).astype(jnp.uint8), kv_dtype)
        return k0, v0, k1, v1

    is_small_verify_case = (
        case == RpaCase.PREFILL
        and static_q_len is not None
        and 2 <= static_q_len <= 8
    )
    is_bf16_fast_out = out_dtype == jnp.bfloat16 or (
        case == RpaCase.DECODE and use_bkv_ring
    )
    reuse_shared_q = (
        bq_all_ref is not None
        and (case == RpaCase.DECODE or is_small_verify_case)
        and bq_sz == bq_csz
        and is_bf16_fast_out
        and sliding_window is None
        and soft_cap is None
        and q_scale is None
    )

    def _make_flat_spans(tok_len: int, step: int) -> tuple[tuple[int, int], ...]:
        rem_align = num_lanes // 2
        spans = []
        pos = 0
        while pos + step <= tok_len:
            spans.append((pos, step))
            pos += step
        if pos < tok_len:
            if (tok_len - pos) % rem_align != 0:
                return ()
            spans.append((pos, tok_len - pos))
        return tuple(spans)

    def _run_shared_flat_block(
        bkv_sem_idx,
        chunk_spans: tuple[tuple[int, int], ...],
        tile_sizes: tuple[int, ...],
        is_first_sb,
        *,
        dual_fp8: bool = False,
    ):
        # Accumulate full-row-group shared-prefix KV blocks in local bf16 using
        # pre-scaled Q and software-pipelined QK/PV, then write directly on the
        # first block or merge once per block in fp32.
        total_rows = max_num_tokens * num_q_heads_per_kv_head
        s_scale = sm_scale if k_scale is None else sm_scale * k_scale
        tile_offsets = []
        off = 0
        for tr in tile_sizes:
            tile_offsets.append(off)
            off += tr
        max_group = 3

        def _write_or_merge(kh, row_off, tr, m_v, l_v, a_v):
            sl = (kh, pl.ds(row_off, tr))
            m_s = m_v.astype(jnp.float32)
            l_s = l_v.astype(jnp.float32)
            a_s = a_v.astype(jnp.float32)

            @pl.when(is_first_sb)
            def _write_first():
                m_all_ref.at[*sl][...] = jnp.broadcast_to(m_s, (tr, num_lanes))
                l_all_ref.at[*sl][...] = jnp.broadcast_to(l_s, (tr, num_lanes))
                acc_all_ref.at[*sl][...] = a_s

            @pl.when(jnp.logical_not(is_first_sb))
            def _merge_next():
                m_g = m_all_ref.at[*sl][...].astype(jnp.float32)
                l_g = l_all_ref.at[*sl][...].astype(jnp.float32)
                a_g = acc_all_ref.at[*sl][...].astype(jnp.float32)
                m_sb = jnp.broadcast_to(m_s, m_g.shape)
                l_sb = jnp.broadcast_to(l_s, l_g.shape)
                m_n = jnp.maximum(m_g, m_sb)
                e_g = jnp.exp(m_g - m_n)
                e_s = jnp.exp(m_sb - m_n)
                m_all_ref.at[*sl][...] = m_n
                l_all_ref.at[*sl][...] = e_g * l_g + e_s * l_sb
                acc_all_ref.at[*sl][...] = (
                    broadcast_minor(e_g, a_g.shape) * a_g
                    + broadcast_minor(e_s, a_s.shape) * a_s
                )

        def _load_q_group(kh, g_start, g_end):
            q_flat = (
                bq_all_ref.bitcast(jnp.uint32)
                .at[0, kh]
                .reshape(total_rows // q_packing, head_dim)
            )
            return [
                (
                    strided_load(
                        q_flat,
                        tile_offsets[t] // q_packing,
                        tile_sizes[t] // q_packing,
                        1,
                        dtype=q_dtype,
                    ).astype(jnp.float32)
                    * s_scale
                ).astype(q_dtype)
                for t in range(g_start, g_end)
            ]

        def _drain_pv(prev_p, prev_v, prev_c, prev_e, acc_sub):
            pv = jnp.matmul(
                prev_p, prev_v, preferred_element_type=jnp.float32
            ).astype(q_dtype)
            if v_scale is not None:
                pv *= v_scale
            if prev_e is None:
                acc_sub[prev_c] = pv
            else:
                acc_sub[prev_c] = (
                    jnp.broadcast_to(prev_e, acc_sub[prev_c].shape) * acc_sub[prev_c]
                    + pv
                )

        def _step_tile(g_pos, bq_t, bk_c, bv_c, c_idx, m_sub, l_sub):
            s = jnp.matmul(
                bq_t, bk_c.T, preferred_element_type=jnp.float32
            ).astype(q_dtype)
            s_rm = jnp.max(s, axis=1, keepdims=True)
            if g_pos == 0:
                m_sub[c_idx] = s_rm
                cur_p = jnp.exp(s - jnp.broadcast_to(s_rm, s.shape))
                cur_e = None
                l_sub[c_idx] = jnp.sum(cur_p, axis=1, keepdims=True, dtype=q_dtype)
            else:
                m_prev = m_sub[c_idx]
                m_new = jnp.maximum(m_prev, s_rm)
                m_sub[c_idx] = m_new
                cur_p = jnp.exp(s - jnp.broadcast_to(m_new, s.shape))
                cur_e = jnp.exp(m_prev - m_new)
                l_sub[c_idx] = cur_e * l_sub[c_idx] + jnp.sum(
                    cur_p, axis=1, keepdims=True, dtype=q_dtype
                )
            return cur_p, bv_c, cur_e

        head_groups = (
            ((0, 1),) if dual_fp8 else tuple((kh,) for kh in range(actual_num_kv_heads))
        )
        for kh_tuple in head_groups:
            n_h = len(kh_tuple)
            for g_start in range(0, len(tile_sizes), max_group):
                g_end = min(len(tile_sizes), g_start + max_group)
                g_cnt = g_end - g_start
                bq_g = []
                for kh in kh_tuple:
                    bq_g.extend(_load_q_group(kh, g_start, g_end))
                n_slots = n_h * g_cnt
                m_sub = [None] * n_slots
                l_sub = [None] * n_slots
                acc_sub = [None] * n_slots
                prev_p = prev_v = prev_e = None
                prev_c = -1
                for g_pos, (c_start, c_sz) in enumerate(chunk_spans):
                    if dual_fp8:
                        k0, v0, k1, v1 = load_bkv_fp8_pair(bkv_sem_idx, c_start, c_sz)
                        kv_pairs = ((k0, v0), (k1, v1))
                    else:
                        kv_pairs = (load_bkv(bkv_sem_idx, kh_tuple[0], c_start, c_sz),)
                    for h_i, (bk_c, bv_c) in enumerate(kv_pairs):
                        base_c = h_i * g_cnt
                        for l_i in range(g_cnt):
                            c_idx = base_c + l_i
                            cur_p, cur_v, cur_e = _step_tile(
                                g_pos, bq_g[c_idx], bk_c, bv_c, c_idx, m_sub, l_sub
                            )
                            if prev_p is not None:
                                _drain_pv(prev_p, prev_v, prev_c, prev_e, acc_sub)
                            prev_p, prev_v, prev_c, prev_e = cur_p, cur_v, c_idx, cur_e
                assert prev_p is not None
                _drain_pv(prev_p, prev_v, prev_c, prev_e, acc_sub)
                for h_i, kh in enumerate(kh_tuple):
                    for l_i in range(g_cnt):
                        t = g_start + l_i
                        c_idx = h_i * g_cnt + l_i
                        _write_or_merge(
                            kh,
                            tile_offsets[t],
                            tile_sizes[t],
                            m_sub[c_idx],
                            l_sub[c_idx],
                            acc_sub[c_idx],
                        )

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

    tpu_info = pltpu.get_tpu_info()
    num_sublanes = tpu_info.num_sublanes
    mxu_col_size = tpu_info.mxu_column_size

    def _run_attention_loop(
        indices,
        bkv_sem_idx,
        processed_q_len,
        processed_kv_len,
        effective_kv_len,
        *,
        bq_sem_idx=0,
        q_vmem_ref=bq_x2_ref,
        q_buf_sz=bq_sz,
        cur_bq_sz=bq_sz,
        cur_bq_csz=bq_csz,
        l_vmem_ref=l_ref,
        m_vmem_ref=m_ref,
        acc_vmem_ref=acc_ref,
        use_causal_mask=use_causal_mask,
        skip_kv_mask=skip_kv_mask,
        step_bkv_csz=bkv_csz,
        active_bq_chunks=None,
        mask_last_chunk=False,
        causal_last_chunk=False,
        q_row_offset=0,
        bkv_base_offset=0,
    ):
        num_bq_chunks = cur_bq_sz // cur_bq_csz
        if (
            not use_causal_mask
            and (skip_kv_mask or mask_last_chunk)
            and sliding_window is None
            and soft_cap is None
            and q_scale is None
            and (len(indices) > 1 or case == RpaCase.DECODE or mask_last_chunk)
        ):
            s_scale = sm_scale
            if k_scale is not None:
                s_scale *= k_scale
            use_blocked_bf16 = (
                case != RpaCase.DECODE
                and not mask_last_chunk
                and step_bkv_csz == 512
                and len(indices) > 8
                and q_dtype == jnp.bfloat16
            )

            def _run_blocked_bf16_vreg(kv_head_idx, bq_cs, lm_slices):
                # Accumulate long unmasked bkv blocks (>8 sub-chunks) in local
                # bf16, then merge once per block in fp32 to prevent bf16
                # denominator swamping without fp32 inner-loop VREG spills.
                chunk_cnt = len(bq_cs)
                m_sub = [None] * chunk_cnt
                l_sub = [None] * chunk_cnt
                acc_sub = [None] * chunk_cnt
                prev_p = None
                prev_v = None
                prev_c = -1
                prev_e = None
                for g_pos, idx in enumerate(indices):
                    bk_c, bv_c = load_bkv(
                        bkv_sem_idx,
                        kv_head_idx,
                        idx * step_bkv_csz,
                        step_bkv_csz,
                    )
                    for c_idx in range(chunk_cnt):
                        s = (
                            jnp.matmul(
                                bq_cs[c_idx],
                                bk_c.T,
                                preferred_element_type=jnp.float32,
                            ).astype(q_dtype)
                            * s_scale
                        )
                        s_rm = jnp.max(s, axis=1, keepdims=True)
                        if g_pos == 0:
                            m_sub[c_idx] = s_rm
                            cur_p = jnp.exp(s - jnp.broadcast_to(s_rm, s.shape))
                            cur_e = None
                            l_sub[c_idx] = jnp.sum(
                                cur_p, axis=1, keepdims=True, dtype=q_dtype
                            )
                        else:
                            m_prev = m_sub[c_idx]
                            m_new = jnp.maximum(m_prev, s_rm)
                            m_sub[c_idx] = m_new
                            cur_p = jnp.exp(s - jnp.broadcast_to(m_new, s.shape))
                            cur_e = jnp.exp(m_prev - m_new)
                            l_sub[c_idx] = cur_e * l_sub[c_idx] + jnp.sum(
                                cur_p, axis=1, keepdims=True, dtype=q_dtype
                            )
                        if prev_p is not None:
                            pv = jnp.matmul(
                                prev_p,
                                prev_v,
                                preferred_element_type=jnp.float32,
                            ).astype(q_dtype)
                            if v_scale is not None:
                                pv *= v_scale
                            if prev_e is None:
                                acc_sub[prev_c] = pv
                            else:
                                acc_sub[prev_c] = (
                                    jnp.broadcast_to(prev_e, acc_sub[prev_c].shape)
                                    * acc_sub[prev_c]
                                    + pv
                                )
                        prev_p, prev_v, prev_c, prev_e = cur_p, bv_c, c_idx, cur_e
                assert prev_p is not None
                pv = jnp.matmul(
                    prev_p,
                    prev_v,
                    preferred_element_type=jnp.float32,
                ).astype(q_dtype)
                if v_scale is not None:
                    pv *= v_scale
                if prev_e is None:
                    acc_sub[prev_c] = pv
                else:
                    acc_sub[prev_c] = (
                        jnp.broadcast_to(prev_e, acc_sub[prev_c].shape)
                        * acc_sub[prev_c]
                        + pv
                    )
                for c_idx in range(chunk_cnt):
                    sl = lm_slices[c_idx]
                    m_g = m_vmem_ref.at[*sl][...].astype(jnp.float32)
                    l_g = l_vmem_ref.at[*sl][...].astype(jnp.float32)
                    a_g = acc_vmem_ref.at[*sl][...].astype(jnp.float32)
                    m_s = m_sub[c_idx].astype(jnp.float32)
                    l_s = l_sub[c_idx].astype(jnp.float32)
                    a_s = acc_sub[c_idx].astype(jnp.float32)
                    m_n = jnp.maximum(m_g, m_s)
                    e_g = jnp.exp(m_g - m_n)
                    e_s = jnp.exp(m_s - m_n)
                    m_vmem_ref.at[*sl][...] = m_n.astype(m_vmem_ref.dtype)
                    l_vmem_ref.at[*sl][...] = (e_g * l_g + e_s * l_s).astype(
                        l_vmem_ref.dtype
                    )
                    acc_vmem_ref.at[*sl][...] = (
                        broadcast_minor(e_g, a_g.shape) * a_g
                        + broadcast_minor(e_s, a_s.shape) * a_s
                    ).astype(acc_vmem_ref.dtype)

            def _build_last_kv_masks(bkv_start, nq_rows, kv_tile_sz):
                if causal_last_chunk:
                    base_kv = processed_kv_len + bkv_start
                    use_i16 = (
                        get_dtype_packing(q_dtype) != 1
                        and get_tpu_version() >= 6
                        and kv_tile_sz < jnp.iinfo(jnp.int16).max - cur_bq_csz
                    )
                    int_ty = jnp.int16 if use_i16 else jnp.int32
                    rel_kv_end = jnp.clip(
                        effective_kv_len - base_kv, 0, kv_tile_sz
                    ).astype(int_ty)
                    rel_q = jnp.clip(
                        processed_q_len - base_kv, -cur_bq_csz - 1, kv_tile_sz
                    ).astype(int_ty)
                    r_iota = lax.broadcasted_iota(int_ty, (nq_rows, 1), 0)
                    q_tok_off = jnp.zeros((nq_rows, 1), dtype=int_ty)
                    for _t in range(1, cur_bq_csz):
                        q_tok_off = q_tok_off + (
                            r_iota >= _t * num_q_heads_per_kv_head
                        ).astype(int_ty)
                    q_lim = jnp.broadcast_to(rel_q + q_tok_off, (nq_rows, kv_tile_sz))
                    k_iota = lax.broadcasted_iota(int_ty, (nq_rows, kv_tile_sz), 1)
                    k_mask = jnp.logical_and(k_iota <= q_lim, k_iota < rel_kv_end)
                    v_iota = lax.broadcasted_iota(int_ty, (kv_tile_sz, head_dim), 0)
                    v_mask = v_iota < rel_kv_end
                    return k_mask, v_mask
                max_kv_len = pages_per_seq * page_size
                int_ty = (
                    jnp.int16
                    if (
                        get_dtype_packing(q_dtype) != 1
                        and get_tpu_version() >= 6
                        and max_kv_len <= jnp.iinfo(jnp.int16).max
                    )
                    else jnp.int32
                )
                eff_kv_int = effective_kv_len.astype(int_ty)
                base_int = (processed_kv_len + bkv_start).astype(int_ty)
                k_mask = (
                    base_int + lax.broadcasted_iota(int_ty, (nq_rows, kv_tile_sz), 1)
                ) < eff_kv_int
                v_mask = (
                    base_int + lax.broadcasted_iota(int_ty, (kv_tile_sz, head_dim), 0)
                ) < eff_kv_int
                return k_mask, v_mask

            def _run_vreg_bq_chunk_fp8_pair():
                nq_rows = cur_bq_csz * num_q_heads_per_kv_head
                bq0 = (
                    load_bq(
                        bq_sem_idx,
                        0,
                        q_row_offset,
                        cur_bq_csz,
                        q_vmem_ref=q_vmem_ref,
                        q_buf_sz=q_buf_sz,
                    ).astype(jnp.float32)
                    * s_scale
                ).astype(q_dtype)
                bq1 = (
                    load_bq(
                        bq_sem_idx,
                        1,
                        q_row_offset,
                        cur_bq_csz,
                        q_vmem_ref=q_vmem_ref,
                        q_buf_sz=q_buf_sz,
                    ).astype(jnp.float32)
                    * s_scale
                ).astype(q_dtype)
                sl0 = (0, pl.ds(0, nq_rows))
                sl1 = (1, pl.ds(0, nq_rows))
                m0 = m_vmem_ref.at[*sl0][...].astype(out_dtype)
                l0 = l_vmem_ref.at[*sl0][...].astype(out_dtype)
                a0 = acc_vmem_ref.at[*sl0][...].astype(out_dtype)
                m1 = m_vmem_ref.at[*sl1][...].astype(out_dtype)
                l1 = l_vmem_ref.at[*sl1][...].astype(out_dtype)
                a1 = acc_vmem_ref.at[*sl1][...].astype(out_dtype)
                prev_p1 = prev_v1 = prev_e1 = None
                mv = cast(float, mask_value)
                for idx_pos, idx in enumerate(indices):
                    is_last = mask_last_chunk and idx_pos == len(indices) - 1
                    bkv_start = bkv_base_offset + idx * step_bkv_csz
                    k0, v0, k1, v1 = load_bkv_fp8_pair(
                        bkv_sem_idx, bkv_start, step_bkv_csz
                    )
                    k_mask = None
                    if is_last:
                        k_mask, v_mask = _build_last_kv_masks(
                            bkv_start, nq_rows, step_bkv_csz
                        )
                        v0 = jnp.where(v_mask, v0, 0.0)
                        v1 = jnp.where(v_mask, v1, 0.0)
                    s0 = jnp.matmul(
                        bq0, k0.T, preferred_element_type=jnp.float32
                    ).astype(out_dtype)
                    if k_mask is not None:
                        s0 = jnp.where(k_mask, s0, mv)
                    m0_prev = m0
                    m0 = jnp.maximum(m0_prev, jnp.max(s0, axis=1, keepdims=True))
                    p0 = jnp.exp(s0 - broadcast_minor(m0, s0.shape))
                    e0 = jnp.exp(m0_prev - m0)
                    l0 = e0 * l0 + jnp.sum(p0, axis=1, keepdims=True, dtype=out_dtype)
                    if prev_p1 is not None:
                        pv1 = jnp.matmul(
                            prev_p1, prev_v1, preferred_element_type=jnp.float32
                        ).astype(out_dtype)
                        if v_scale is not None:
                            pv1 *= v_scale
                        a1 = broadcast_minor(prev_e1, a1.shape) * a1 + pv1
                    s1 = jnp.matmul(
                        bq1, k1.T, preferred_element_type=jnp.float32
                    ).astype(out_dtype)
                    if k_mask is not None:
                        s1 = jnp.where(k_mask, s1, mv)
                    m1_prev = m1
                    m1 = jnp.maximum(m1_prev, jnp.max(s1, axis=1, keepdims=True))
                    p1 = jnp.exp(s1 - broadcast_minor(m1, s1.shape))
                    e1 = jnp.exp(m1_prev - m1)
                    l1 = e1 * l1 + jnp.sum(p1, axis=1, keepdims=True, dtype=out_dtype)
                    pv0 = jnp.matmul(
                        p0, v0, preferred_element_type=jnp.float32
                    ).astype(out_dtype)
                    if v_scale is not None:
                        pv0 *= v_scale
                    a0 = broadcast_minor(e0, a0.shape) * a0 + pv0
                    prev_p1, prev_v1, prev_e1 = p1, v1, e1
                assert prev_p1 is not None
                pv1 = jnp.matmul(
                    prev_p1, prev_v1, preferred_element_type=jnp.float32
                ).astype(out_dtype)
                if v_scale is not None:
                    pv1 *= v_scale
                a1 = broadcast_minor(prev_e1, a1.shape) * a1 + pv1
                m_vmem_ref.at[*sl0][...] = m0.astype(m_vmem_ref.dtype)
                l_vmem_ref.at[*sl0][...] = l0.astype(l_vmem_ref.dtype)
                acc_vmem_ref.at[*sl0][...] = a0.astype(acc_vmem_ref.dtype)
                m_vmem_ref.at[*sl1][...] = m1.astype(m_vmem_ref.dtype)
                l_vmem_ref.at[*sl1][...] = l1.astype(l_vmem_ref.dtype)
                acc_vmem_ref.at[*sl1][...] = a1.astype(acc_vmem_ref.dtype)

            def _run_vreg_bq_chunk(bq_start, kv_head_idx):
                bq_c = load_bq(
                    bq_sem_idx,
                    kv_head_idx,
                    bq_start + q_row_offset,
                    cur_bq_csz,
                    q_vmem_ref=q_vmem_ref,
                    q_buf_sz=q_buf_sz,
                )
                lm_slice = (
                    kv_head_idx,
                    pl.ds(
                        bq_start * num_q_heads_per_kv_head,
                        cur_bq_csz * num_q_heads_per_kv_head,
                    ),
                )
                if use_blocked_bf16:
                    _run_blocked_bf16_vreg(kv_head_idx, [bq_c], [lm_slice])
                    return
                m_val = m_vmem_ref.at[*lm_slice][...].astype(out_dtype)
                l_val = l_vmem_ref.at[*lm_slice][...].astype(out_dtype)
                acc_val = acc_vmem_ref.at[*lm_slice][...].astype(out_dtype)
                prev_p = None
                prev_v = None
                prev_exp_m_diff = None
                for idx_pos, idx in enumerate(indices):
                    bkv_start = bkv_base_offset + idx * step_bkv_csz
                    bk_c, bv_c = load_bkv(
                        bkv_sem_idx,
                        kv_head_idx,
                        bkv_start,
                        step_bkv_csz,
                    )
                    s = (
                        jnp.matmul(
                            bq_c,
                            bk_c.T,
                            preferred_element_type=jnp.float32,
                        ).astype(out_dtype)
                        * s_scale
                    )
                    if mask_last_chunk and idx_pos == len(indices) - 1:
                        k_mask, v_mask = _build_last_kv_masks(
                            bkv_start, s.shape[0], bk_c.shape[0]
                        )
                        s = jnp.where(k_mask, s, cast(float, mask_value))
                        bv_c = jnp.where(v_mask, bv_c, 0.0)
                    s_rowmax = jnp.max(s, axis=1, keepdims=True)
                    m_prev = m_val
                    m_val = jnp.maximum(m_prev, s_rowmax)
                    cur_p = jnp.exp(s - broadcast_minor(m_val, s.shape))
                    cur_exp_m_diff = jnp.exp(m_prev - m_val)
                    p_rowsum = jnp.sum(cur_p, axis=1, keepdims=True, dtype=out_dtype)
                    l_val = cur_exp_m_diff * l_val + p_rowsum
                    if prev_p is not None:
                        pv = jnp.matmul(
                            prev_p,
                            prev_v,
                            preferred_element_type=jnp.float32,
                        ).astype(out_dtype)
                        if v_scale is not None:
                            pv *= v_scale
                        acc_val = (
                            broadcast_minor(prev_exp_m_diff, acc_val.shape) * acc_val
                            + pv
                        )
                    prev_p, prev_v, prev_exp_m_diff = (
                        cur_p,
                        bv_c,
                        cur_exp_m_diff,
                    )
                assert prev_p is not None
                pv = jnp.matmul(
                    prev_p,
                    prev_v,
                    preferred_element_type=jnp.float32,
                ).astype(out_dtype)
                if v_scale is not None:
                    pv *= v_scale
                acc_val = broadcast_minor(prev_exp_m_diff, acc_val.shape) * acc_val + pv
                m_vmem_ref.at[*lm_slice][...] = m_val.astype(m_vmem_ref.dtype)
                l_vmem_ref.at[*lm_slice][...] = l_val.astype(l_vmem_ref.dtype)
                acc_vmem_ref.at[*lm_slice][...] = acc_val.astype(acc_vmem_ref.dtype)

            def _run_vreg_bq_chunks_tiled(kv_head_idx, chunk_start, chunk_cnt):
                bq_cs = [
                    load_bq(
                        bq_sem_idx,
                        kv_head_idx,
                        (chunk_start + offset) * cur_bq_csz,
                        cur_bq_csz,
                        q_vmem_ref=q_vmem_ref,
                        q_buf_sz=q_buf_sz,
                    )
                    for offset in range(chunk_cnt)
                ]
                lm_slices = [
                    (
                        kv_head_idx,
                        pl.ds(
                            (chunk_start + offset)
                            * cur_bq_csz
                            * num_q_heads_per_kv_head,
                            cur_bq_csz * num_q_heads_per_kv_head,
                        ),
                    )
                    for offset in range(chunk_cnt)
                ]
                if use_blocked_bf16:
                    _run_blocked_bf16_vreg(kv_head_idx, bq_cs, lm_slices)
                    return
                m_vals = [m_vmem_ref.at[*sl][...].astype(out_dtype) for sl in lm_slices]
                l_vals = [l_vmem_ref.at[*sl][...].astype(out_dtype) for sl in lm_slices]
                acc_vals = [
                    acc_vmem_ref.at[*sl][...].astype(out_dtype) for sl in lm_slices
                ]
                prev_p = None
                prev_v = None
                prev_c = -1
                prev_exp_m_diff = None
                for idx_pos, idx in enumerate(indices):
                    bkv_start = idx * step_bkv_csz
                    bk_c, bv_c = load_bkv(
                        bkv_sem_idx,
                        kv_head_idx,
                        bkv_start,
                        step_bkv_csz,
                    )
                    k_mask = None
                    if mask_last_chunk and idx_pos == len(indices) - 1:
                        max_kv_len = pages_per_seq * page_size
                        int_ty = (
                            jnp.int16
                            if (
                                get_dtype_packing(q_dtype) != 1
                                and get_tpu_version() >= 6
                                and max_kv_len <= jnp.iinfo(jnp.int16).max
                            )
                            else jnp.int32
                        )
                        eff_kv_int = effective_kv_len.astype(int_ty)
                        k_span = (processed_kv_len + bkv_start).astype(
                            int_ty
                        ) + lax.broadcasted_iota(
                            int_ty, (bq_cs[0].shape[0], bk_c.shape[0]), 1
                        )
                        k_mask = k_span < eff_kv_int
                        v_span = (processed_kv_len + bkv_start).astype(
                            int_ty
                        ) + lax.broadcasted_iota(int_ty, bv_c.shape, 0)
                        bv_c = jnp.where(v_span < eff_kv_int, bv_c, 0.0)
                    for c_idx in range(chunk_cnt):
                        s = (
                            jnp.matmul(
                                bq_cs[c_idx],
                                bk_c.T,
                                preferred_element_type=jnp.float32,
                            ).astype(out_dtype)
                            * s_scale
                        )
                        if k_mask is not None:
                            s = jnp.where(k_mask, s, cast(float, mask_value))
                        s_rowmax = jnp.max(s, axis=1, keepdims=True)
                        m_prev = m_vals[c_idx]
                        m_vals[c_idx] = jnp.maximum(m_prev, s_rowmax)
                        cur_p = jnp.exp(s - broadcast_minor(m_vals[c_idx], s.shape))
                        cur_exp_m_diff = jnp.exp(m_prev - m_vals[c_idx])
                        p_rowsum = jnp.sum(
                            cur_p, axis=1, keepdims=True, dtype=out_dtype
                        )
                        l_vals[c_idx] = cur_exp_m_diff * l_vals[c_idx] + p_rowsum
                        if prev_p is not None:
                            pv = jnp.matmul(
                                prev_p,
                                prev_v,
                                preferred_element_type=jnp.float32,
                            ).astype(out_dtype)
                            if v_scale is not None:
                                pv *= v_scale
                            acc_vals[prev_c] = (
                                broadcast_minor(prev_exp_m_diff, acc_vals[prev_c].shape)
                                * acc_vals[prev_c]
                                + pv
                            )
                        prev_p, prev_v, prev_c, prev_exp_m_diff = (
                            cur_p,
                            bv_c,
                            c_idx,
                            cur_exp_m_diff,
                        )
                assert prev_p is not None
                pv = jnp.matmul(
                    prev_p,
                    prev_v,
                    preferred_element_type=jnp.float32,
                ).astype(out_dtype)
                if v_scale is not None:
                    pv *= v_scale
                acc_vals[prev_c] = (
                    broadcast_minor(prev_exp_m_diff, acc_vals[prev_c].shape)
                    * acc_vals[prev_c]
                    + pv
                )
                for c_idx in range(chunk_cnt):
                    m_vmem_ref.at[*lm_slices[c_idx]][...] = m_vals[c_idx].astype(
                        m_vmem_ref.dtype
                    )
                    l_vmem_ref.at[*lm_slices[c_idx]][...] = l_vals[c_idx].astype(
                        l_vmem_ref.dtype
                    )
                    acc_vmem_ref.at[*lm_slices[c_idx]][...] = acc_vals[c_idx].astype(
                        acc_vmem_ref.dtype
                    )

            if (
                kv_packing == 4
                and actual_num_kv_heads == 2
                and num_kv_heads_x2_per_kv_packing == 1
                and num_bq_chunks == 1
                and is_bf16_fast_out
                and not use_blocked_bf16
                and len(indices) >= 1
            ):
                _run_vreg_bq_chunk_fp8_pair()
                return

            for kv_head_idx in range(actual_num_kv_heads):
                if num_bq_chunks == 1:
                    _run_vreg_bq_chunk(0, kv_head_idx)
                elif num_bq_chunks <= 4 and active_bq_chunks is None:
                    _run_vreg_bq_chunks_tiled(kv_head_idx, 0, num_bq_chunks)
                elif num_bq_chunks <= num_sublanes and active_bq_chunks is None:
                    for c_start in range(0, num_bq_chunks, 4):
                        cnt = min(4, num_bq_chunks - c_start)
                        if cnt == 1:
                            _run_vreg_bq_chunk(c_start * cur_bq_csz, kv_head_idx)
                        else:
                            _run_vreg_bq_chunks_tiled(kv_head_idx, c_start, cnt)
                else:
                    n_c = (
                        active_bq_chunks
                        if active_bq_chunks is not None
                        else num_bq_chunks
                    )
                    pl.loop(0, n_c, unroll=False)(
                        lambda c_idx: _run_vreg_bq_chunk(
                            c_idx * cur_bq_csz, kv_head_idx
                        )
                    )
            return

        if num_bq_chunks > num_sublanes:
            max_group_chunks = max(1, (3 * mxu_col_size) // cur_bq_csz)
            group_chunks = 1
            for cand in range(max_group_chunks, 0, -1):
                if num_bq_chunks % cand == 0:
                    group_chunks = cand
                    break
            num_groups = num_bq_chunks // group_chunks
            active_groups = (
                cdiv(active_bq_chunks, group_chunks)
                if active_bq_chunks is not None
                else num_groups
            )
            for idx, kv_head_idx in itertools.product(
                indices, range(actual_num_kv_heads)
            ):
                bkv_start = idx * step_bkv_csz
                bk_c, bv_c = load_bkv(
                    bkv_sem_idx,
                    kv_head_idx,
                    bkv_start,
                    step_bkv_csz,
                )
                first_g = (
                    jnp.clip(
                        (processed_kv_len + bkv_start - processed_q_len)
                        // (group_chunks * cur_bq_csz),
                        0,
                        active_groups,
                    )
                    if use_causal_mask
                    else 0
                )

                @pl.loop(first_g, active_groups, unroll=False)
                def _bq_group_loop(g_idx):
                    g_prev_lm_slice = None
                    g_prev_p = None
                    g_prev_v = None
                    g_prev_exp_m_diff = None
                    for step_in_g in range(group_chunks):
                        bq_start = (g_idx * group_chunks + step_in_g) * cur_bq_csz
                        bq_c = load_bq(
                            bq_sem_idx,
                            kv_head_idx,
                            bq_start,
                            cur_bq_csz,
                            q_vmem_ref=q_vmem_ref,
                            q_buf_sz=q_buf_sz,
                        )
                        lm_slice = (
                            kv_head_idx,
                            pl.ds(
                                bq_start * num_q_heads_per_kv_head,
                                cur_bq_csz * num_q_heads_per_kv_head,
                            ),
                        )
                        cur_p, cur_v, cur_exp_m_diff = flash_attention_step1_qk_softmax(
                            bq_c,
                            bk_c,
                            bv_c,
                            l_vmem_ref.at[*lm_slice],
                            m_vmem_ref.at[*lm_slice],
                            processed_q_len=processed_q_len + bq_start,
                            processed_kv_len=processed_kv_len + bkv_start,
                            effective_kv_len=effective_kv_len,
                            use_causal_mask=use_causal_mask,
                            skip_kv_mask=skip_kv_mask,
                        )
                        if g_prev_lm_slice is not None:
                            flash_attention_step2_pv(
                                g_prev_p,
                                g_prev_v,
                                g_prev_exp_m_diff,
                                acc_vmem_ref.at[*g_prev_lm_slice],
                            )
                        g_prev_lm_slice = lm_slice
                        g_prev_p = cur_p
                        g_prev_v = cur_v
                        g_prev_exp_m_diff = cur_exp_m_diff
                    assert g_prev_lm_slice is not None
                    flash_attention_step2_pv(
                        g_prev_p,
                        g_prev_v,
                        g_prev_exp_m_diff,
                        acc_vmem_ref.at[*g_prev_lm_slice],
                    )

            return

        prev_lm_slice = None
        prev_p = None
        prev_v = None
        prev_exp_m_diff = None

        for idx, kv_head_idx in itertools.product(indices, range(actual_num_kv_heads)):
            bkv_start = bkv_base_offset + idx * step_bkv_csz
            bk_c, bv_c = load_bkv(
                bkv_sem_idx,
                kv_head_idx,
                bkv_start,
                step_bkv_csz,
            )
            for bq_start in range(0, cur_bq_sz, cur_bq_csz):
                bq_c = load_bq(
                    bq_sem_idx,
                    kv_head_idx,
                    bq_start + q_row_offset,
                    cur_bq_csz,
                    q_vmem_ref=q_vmem_ref,
                    q_buf_sz=q_buf_sz,
                )

                lm_slice_start = bq_start * num_q_heads_per_kv_head
                lm_slice_size = cur_bq_csz * num_q_heads_per_kv_head
                lm_slice = (kv_head_idx, pl.ds(lm_slice_start, lm_slice_size))

                cur_p, cur_v, cur_exp_m_diff = flash_attention_step1_qk_softmax(
                    bq_c,
                    bk_c,
                    bv_c,
                    l_vmem_ref.at[*lm_slice],
                    m_vmem_ref.at[*lm_slice],
                    processed_q_len=processed_q_len + bq_start,
                    processed_kv_len=processed_kv_len + bkv_start,
                    effective_kv_len=effective_kv_len,
                    use_causal_mask=use_causal_mask,
                    skip_kv_mask=skip_kv_mask,
                )
                if prev_lm_slice is not None:
                    flash_attention_step2_pv(
                        prev_p,
                        prev_v,
                        prev_exp_m_diff,
                        acc_vmem_ref.at[*prev_lm_slice],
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
            acc_vmem_ref.at[*prev_lm_slice],
        )

    def process(static_q_len=None):
        if static_q_len is None:
            actual_bq_sz = bq_sz
            num_bq = cdiv(q_len, actual_bq_sz)
        else:
            actual_bq_sz = min(bq_sz, static_q_len)
            num_bq = cdiv(static_q_len, actual_bq_sz)

        actual_bq_csz = min(bq_csz, actual_bq_sz)

        def get_next_bq_ids(seq_idx, bq_idx, bq_sem_idx):
            next_bq_idx = bq_idx + 1
            is_last_bq = next_bq_idx == num_bq
            next_bq_idx = lax.select(is_last_bq, 0, next_bq_idx)
            next_seq_idx = lax.select(is_last_bq, seq_idx + 1, seq_idx)
            next_bq_sem_idx = (
                0 if bq_x2_ref.shape[0] == 1 else lax.select(bq_sem_idx == 0, 1, 0)
            )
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
            num_bq_chunks = actual_bq_sz // actual_bq_csz
            max_unrolled_init_chunks = max(1, num_sublanes // 2)
            active_bq_chunks = (
                jnp.clip(
                    cdiv(q_len - bq_idx * actual_bq_sz, actual_bq_csz),
                    1,
                    num_bq_chunks,
                )
                if num_bq_chunks > max_unrolled_init_chunks
                else None
            )

            # Re-initialize l, m, acc before bkv loop.
            if bq_all_ref is not None:

                @pl.when(shared_pages == 0)
                def _init_zero_decode():
                    l_ref[...] = jnp.full_like(l_ref, 0.0)
                    m_ref[...] = jnp.full_like(m_ref, -jnp.inf)
                    acc_ref[...] = jnp.full_like(acc_ref, 0.0)

                @pl.when(shared_pages > 0)
                def _init_from_shared_decode():
                    tok_start = q_start + bq_idx * actual_bq_sz
                    n_rows = actual_bq_sz * num_q_heads_per_kv_head
                    s_slice = pl.ds(
                        pl.multiple_of(
                            tok_start * num_q_heads_per_kv_head, num_sublanes
                        ),
                        n_rows,
                    )
                    d_slice = pl.ds(0, n_rows)
                    for kh in range(actual_num_kv_heads):
                        l_ref.at[kh, d_slice][...] = l_all_ref.at[kh, s_slice][
                            ...
                        ].astype(l_ref.dtype)
                        m_ref.at[kh, d_slice][...] = m_all_ref.at[kh, s_slice][
                            ...
                        ].astype(m_ref.dtype)
                        acc_ref.at[kh, d_slice][...] = acc_all_ref.at[kh, s_slice][
                            ...
                        ].astype(acc_ref.dtype)

            elif num_bq_chunks <= max_unrolled_init_chunks:
                l_ref[...] = jnp.full_like(l_ref, 0.0)
                m_ref[...] = jnp.full_like(m_ref, -jnp.inf)
                acc_ref[...] = jnp.full_like(acc_ref, 0.0)
            else:

                @pl.loop(0, active_bq_chunks, unroll=False)
                def _init_lm_acc_loop(c_idx):
                    c_sz = actual_bq_csz * num_q_heads_per_kv_head
                    c_start = c_idx * c_sz
                    for kh in range(actual_num_kv_heads):
                        l_ref.at[kh, pl.ds(c_start, c_sz)][...] = jnp.full(
                            (c_sz, 128), 0.0, dtype=l_ref.dtype
                        )
                        m_ref.at[kh, pl.ds(c_start, c_sz)][...] = jnp.full(
                            (c_sz, 128), -jnp.inf, dtype=m_ref.dtype
                        )
                        acc_ref.at[kh, pl.ds(c_start, c_sz)][...] = jnp.full(
                            (c_sz, head_dim), 0.0, dtype=acc_ref.dtype
                        )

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
            end_bkv_idx = cdiv(effective_kv_len - shared_kv_len, bkv_sz)

            if bq_x2_ref.shape[0] > 1:
                # Prefetch next bq (skipped when Phase-2 reads bq_all_ref directly).
                @pl.when(
                    jnp.logical_and(
                        next_seq_idx < end_seq_idx,
                        jnp.logical_not(shared_pages > 0) if reuse_shared_q else True,
                    )
                )
                def prefetch_next_bq():
                    sem_ids_ref[0] = next_bq_sem_idx
                    start_fetch_bq(next_seq_idx, next_bq_idx, next_bq_sem_idx)

            def compute_with_bkv(
                bkv_idx,
                *,
                use_causal_mask=use_causal_mask,
                skip_kv_mask=skip_kv_mask,
            ):
                assert bkv_sz % kv_packing == 0

                # Get next bkv ids and prefetch ahead.
                bkv_sem_idx = sem_ids_ref[1]
                processed_kv_len = shared_kv_len + bkv_idx * bkv_sz
                if use_bkv_ring:
                    _advance_bkv_ring_pf()
                    sem_ids_ref[1] = lax.select(
                        bkv_sem_idx + 1 == num_bkv_bufs, 0, bkv_sem_idx + 1
                    )
                else:
                    next_seq_idx, _, next_bkv_idx, next_bkv_sem_idx = get_next_bkv_ids(
                        seq_idx, bq_idx, bkv_idx, bkv_sem_idx, num_bkv=end_bkv_idx
                    )

                    # Prefetch next bkv
                    @pl.when(next_seq_idx < end_seq_idx)
                    def prefetch_next_bkv():
                        sem_ids_ref[1] = next_bkv_sem_idx
                        start_fetch_bkv(next_seq_idx, next_bkv_idx, next_bkv_sem_idx)

                # Wait for cur bq if not ready yet
                @pl.when(
                    jnp.logical_and(
                        bkv_idx == start_bkv_idx,
                        jnp.logical_not(shared_pages > 0) if reuse_shared_q else True,
                    )
                )
                def wait_cur_bq():
                    wait_fetch_bq(seq_idx, bq_idx, bq_sem_idx)

                # Wait for cur bkv
                offset, update_sz = wait_fetch_bkv(seq_idx, bkv_idx, bkv_sem_idx)

                # Start updating bkv to kv cache if applicable.
                # Only needed in last bq loop.
                @pl.when(jnp.logical_and(update_sz > 0, bq_idx == num_bq - 1))
                def update_cur_bkv_to_cache():
                    start_update_kv_cache(seq_idx, bkv_sem_idx, offset, update_sz)

                debug_print("[RPA debug] -----------flash attention-----------")
                debug_print("[RPA debug] seq_idx={}", seq_idx)
                debug_print("[RPA debug] bq_idx={}", bq_idx)
                debug_print("[RPA debug] bkv_idx={}", bkv_idx)
                if debug_mode:
                    # Skip flash attention if debug mode is enabled.
                    return

                # Flash attention with cur bkv and bq
                effective_bkv_sz = jnp.minimum(
                    effective_kv_len - processed_kv_len, bkv_sz
                )
                effective_bkv_sz = jnp.maximum(effective_bkv_sz, 0)

                num_loops = cdiv(effective_bkv_sz, bkv_csz)

                def attention_loop(
                    indices,
                    use_causal_mask=use_causal_mask,
                    skip_kv_mask=skip_kv_mask,
                    mask_last_chunk=False,
                    causal_last_chunk=False,
                    step_bkv_csz=bkv_csz,
                    bkv_base_offset=0,
                ):
                    def _call(q_ref_arg, q_buf_arg, q_sem_arg, q_off_arg):
                        _run_attention_loop(
                            indices,
                            bkv_sem_idx,
                            processed_q_len,
                            processed_kv_len,
                            effective_kv_len,
                            bq_sem_idx=q_sem_arg,
                            q_vmem_ref=q_ref_arg,
                            q_buf_sz=q_buf_arg,
                            cur_bq_sz=actual_bq_sz,
                            cur_bq_csz=actual_bq_csz,
                            use_causal_mask=use_causal_mask,
                            skip_kv_mask=skip_kv_mask,
                            step_bkv_csz=step_bkv_csz,
                            active_bq_chunks=active_bq_chunks,
                            mask_last_chunk=mask_last_chunk,
                            causal_last_chunk=causal_last_chunk,
                            q_row_offset=q_off_arg,
                            bkv_base_offset=bkv_base_offset,
                        )

                    if reuse_shared_q:
                        @pl.when(shared_pages > 0)
                        def _use_sh_q():
                            _call(bq_all_ref, max_num_tokens, 0, q_start)

                        @pl.when(shared_pages == 0)
                        def _use_bq_q():
                            _call(bq_x2_ref, bq_sz, bq_sem_idx, 0)
                    else:
                        _call(bq_x2_ref, bq_sz, bq_sem_idx, 0)

                def _dispatch_small_q_partial(is_causal: bool):
                    max_n = bkv_sz // bkv_csz
                    min_subtail_csz = 10 * num_lanes
                    if (
                        kv_packing >= 4
                        and is_bf16_fast_out
                        and not skip_kv_mask
                        and bkv_csz >= min_subtail_csz
                    ):
                        for n_u in range(1, max_n):

                            @pl.when(num_loops - 1 == n_u)
                            def _unmasked_prefix(n_u=n_u):
                                attention_loop(
                                    range(n_u),
                                    use_causal_mask=False,
                                    skip_kv_mask=True,
                                )

                        last_base = (num_loops - 1) * bkv_csz
                        rem_kv = effective_bkv_sz - last_base
                        raw_buckets = (
                            3 * num_lanes,
                            6 * num_lanes,
                            10 * num_lanes,
                            bkv_csz,
                        )
                        buckets = tuple(
                            sorted({b for b in raw_buckets if b <= bkv_csz})
                        )
                        prev_b = 0
                        for b_sz in buckets:
                            cond = (
                                rem_kv <= b_sz
                                if prev_b == 0
                                else jnp.logical_and(rem_kv > prev_b, rem_kv <= b_sz)
                            )

                            @pl.when(cond)
                            def _subtail_last(b_sz=b_sz):
                                attention_loop(
                                    (0,),
                                    use_causal_mask=False,
                                    skip_kv_mask=False,
                                    mask_last_chunk=True,
                                    causal_last_chunk=is_causal,
                                    step_bkv_csz=b_sz,
                                    bkv_base_offset=last_base,
                                )

                            prev_b = b_sz
                        return
                    for n_c in range(1, max_n + 1):

                        @pl.when(num_loops == n_c)
                        def _partial_bkv(n_c=n_c):
                            attention_loop(
                                range(n_c),
                                use_causal_mask=False,
                                skip_kv_mask=skip_kv_mask,
                                mask_last_chunk=not skip_kv_mask,
                                causal_last_chunk=is_causal and (not skip_kv_mask),
                            )

                if not use_causal_mask and skip_kv_mask:
                    attention_loop(
                        range(bkv_sz // bkv_csz),
                        use_causal_mask=False,
                        skip_kv_mask=True,
                    )
                elif case == RpaCase.DECODE:
                    _dispatch_small_q_partial(is_causal=False)
                elif (
                    bq_all_ref is None
                    and is_small_verify_case
                    and num_bq_chunks == 1
                    and out_dtype == jnp.bfloat16
                    and sliding_window is None
                    and soft_cap is None
                    and q_scale is None
                    and 1 <= bkv_sz // bkv_csz <= 16
                ):
                    use_last1_fast = (
                        (processed_q_len if use_causal_mask else effective_kv_len)
                        - processed_kv_len
                    ) >= (num_loops - 1) * bkv_csz

                    @pl.when(use_last1_fast)
                    def _verify_last1_fast():
                        _dispatch_small_q_partial(is_causal=use_causal_mask)

                    @pl.when(jnp.logical_not(use_last1_fast))
                    def _verify_straddle_fallback():
                        unmasked_loops = jnp.clip(
                            (
                                (
                                    processed_q_len
                                    if use_causal_mask
                                    else effective_kv_len
                                )
                                - processed_kv_len
                            )
                            // bkv_csz,
                            0,
                            num_loops,
                        )
                        pl.loop(0, unmasked_loops, unroll=False)(
                            lambda idx: attention_loop(
                                (idx,), use_causal_mask=False, skip_kv_mask=True
                            )
                        )
                        pl.loop(unmasked_loops, num_loops, unroll=False)(
                            lambda idx: attention_loop((idx,))
                        )
                elif (
                    case == RpaCase.PREFILL
                    and bq_all_ref is None
                    and static_q_len is not None
                    and 2 <= static_q_len <= 8
                    and sliding_window is None
                    and soft_cap is None
                    and q_scale is None
                    and 2 <= bkv_sz // bkv_csz <= 16
                ):
                    unmasked_loops = jnp.clip(
                        (
                            (processed_q_len if use_causal_mask else effective_kv_len)
                            - processed_kv_len
                        )
                        // bkv_csz,
                        0,
                        num_loops,
                    )
                    for n_u in range(1, bkv_sz // bkv_csz + 1):

                        @pl.when(unmasked_loops == n_u)
                        def _prefill_unmasked_bkv(n_u=n_u):
                            attention_loop(
                                range(n_u),
                                use_causal_mask=False,
                                skip_kv_mask=True,
                            )

                    pl.loop(unmasked_loops, num_loops, unroll=False)(
                        lambda idx: attention_loop((idx,))
                    )
                else:
                    unmasked_loops = jnp.clip(
                        (
                            (processed_q_len if use_causal_mask else effective_kv_len)
                            - processed_kv_len
                        )
                        // bkv_csz,
                        0,
                        num_loops,
                    )
                    pl.loop(0, unmasked_loops, unroll=False)(
                        lambda idx: attention_loop(
                            (idx,), use_causal_mask=False, skip_kv_mask=True
                        )
                    )
                    diag_step = (
                        256
                        if (
                            use_causal_mask
                            and sliding_window is None
                            and (
                                bkv_csz >= 1280
                                or (bkv_csz == 512 and bkv_sz // bkv_csz > 8)
                            )
                            and bkv_csz % 256 == 0
                        )
                        else (
                            128
                            if (
                                use_causal_mask
                                and sliding_window is None
                                and bkv_csz >= 1280
                                and bkv_csz % 128 == 0
                            )
                            else bkv_csz
                        )
                    )
                    if diag_step < bkv_csz:
                        sub_ratio = bkv_csz // diag_step
                        sub_start = unmasked_loops * sub_ratio
                        max_q_tok = processed_q_len + actual_bq_sz
                        causal_kv_end = jnp.minimum(effective_kv_len, max_q_tok)
                        sub_end = jnp.clip(
                            cdiv(
                                jnp.maximum(0, causal_kv_end - processed_kv_len),
                                diag_step,
                            ),
                            sub_start,
                            num_loops * sub_ratio,
                        )
                        pl.loop(sub_start, sub_end, unroll=False)(
                            lambda s_idx: attention_loop(
                                (s_idx,), step_bkv_csz=diag_step
                            )
                        )
                    else:
                        pl.loop(unmasked_loops, num_loops, unroll=False)(
                            lambda idx: attention_loop((idx,))
                        )

            bkv_idx_of_first_mask = (
                (processed_q_len if use_causal_mask else effective_kv_len)
                - shared_kv_len
            ) // bkv_sz
            unmasked_end_bkv_idx = jnp.clip(
                bkv_idx_of_first_mask, start_bkv_idx, end_bkv_idx
            )

            @pl.loop(start_bkv_idx, unmasked_end_bkv_idx, unroll=False)
            def compute_with_bkv_unmasked(bkv_idx):
                compute_with_bkv(bkv_idx, use_causal_mask=False, skip_kv_mask=True)

            @pl.loop(unmasked_end_bkv_idx, end_bkv_idx, unroll=False)
            def compute_with_bkv_masked(bkv_idx):
                compute_with_bkv(
                    bkv_idx,
                    use_causal_mask=use_causal_mask,
                    skip_kv_mask=skip_kv_mask,
                )

            if bq_x2_ref.shape[0] == 1 and not share_bq_bo:

                @pl.when(next_seq_idx < end_seq_idx)
                def prefetch_next_bq_single():
                    sem_ids_ref[0] = next_bq_sem_idx
                    start_fetch_bq(next_seq_idx, next_bq_idx, next_bq_sem_idx)

            # Wait for previous bo to be fully sent before storing new bo.
            bo_sem_idx = sem_ids_ref[2]
            sem_ids_ref[2] = (
                0 if bo_x2_ref.shape[0] == 1 else lax.select(bo_sem_idx == 0, 1, 0)
            )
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
            if num_bq_chunks <= max_unrolled_init_chunks:
                acc = acc_ref[...]
                l = broadcast_minor(l_ref[...], acc.shape)  # noqa
                out = lax.div(acc, l).astype(bo_x2_ref.dtype)
                out = pltpu.bitcast(out, out_ref.dtype).reshape(out_ref.shape)
                strided_store(out_ref, 0, out_ref.shape[0], 1, out)
            else:

                @pl.loop(0, active_bq_chunks, unroll=False)
                def _store_out_loop(c_idx):
                    c_sz = actual_bq_csz * num_q_heads_per_kv_head
                    c_start = c_idx * c_sz
                    row_sz = actual_bq_csz * num_q_heads_per_kv_head_per_packing
                    for kh in range(actual_num_kv_heads):
                        row_start = (
                            kh * bq_sz + c_idx * actual_bq_csz
                        ) * num_q_heads_per_kv_head_per_packing
                        acc_c = acc_ref.at[kh, pl.ds(c_start, c_sz)][...]
                        l_c = broadcast_minor(
                            l_ref.at[kh, pl.ds(c_start, c_sz)][...],
                            acc_c.shape,
                        )
                        out_c = lax.div(acc_c, l_c).astype(bo_x2_ref.dtype)
                        out_c_i32 = pltpu.bitcast(out_c, out_ref.dtype).reshape(
                            row_sz, head_dim
                        )
                        strided_store(out_ref, row_start, row_sz, 1, out_c_i32)

            # Send cur bo
            start_send_bo(seq_idx, bq_idx, bo_sem_idx)

            if bq_x2_ref.shape[0] == 1 and share_bq_bo:
                wait_send_bo(bo_sem_idx)

                @pl.when(next_seq_idx < end_seq_idx)
                def prefetch_next_bq_single_shared():
                    sem_ids_ref[0] = next_bq_sem_idx
                    start_fetch_bq(next_seq_idx, next_bq_idx, next_bq_sem_idx)

    ### ------- Kernel start ------- ###

    @pl.when(seq_idx == start_seq_idx)
    def prologue():
        if bq_all_ref is not None:

            @pl.when(shared_pages == 0)
            def _prologue_no_shared():
                start_fetch_bq(seq_idx=start_seq_idx, bq_idx=0, bq_sem_idx=0)
                if use_bkv_ring:
                    sem_ids_ref[1] = 0
                    sem_ids_ref[4] = start_seq_idx
                    sem_ids_ref[5] = 0
                    sem_ids_ref[6] = 0
                    for _ in range(num_bkv_bufs - 1):
                        _advance_bkv_ring_pf()
                else:
                    start_fetch_bkv(
                        seq_idx=start_seq_idx,
                        bkv_idx=cur_seq_start_bkv_idx,
                        bkv_sem_idx=0,
                    )

            @pl.when(shared_pages > 0)
            def _prologue_shared():
                cache_hbm_shape = kv_cache_hbm_ref.shape
                cache_hbm_ref = kv_cache_hbm_ref.reshape(
                    cache_hbm_shape[0] * cache_hbm_shape[1], *cache_hbm_shape[2:]
                )

                def _fetch_shared_bkv(sb_idx, sem_idx, num_p, *, wait=False):
                    sem = sems.at[0, sem_idx]
                    vmem_ref = bkv_x2_ref.at[
                        sem_idx, :, :num_kv_heads_x2_per_kv_packing
                    ]
                    if not wait:
                        for i in range(bkv_p):

                            @pl.when(i < num_p)
                            def _copy_shared_page():
                                _async_copy(
                                    cache_hbm_ref.at[
                                        pl.ds(
                                            page_indices_ref[
                                                start_seq_idx * pages_per_seq
                                                + sb_idx * bkv_p
                                                + i
                                            ]
                                            * page_size,
                                            page_size,
                                        )
                                    ],
                                    vmem_ref.at[pl.ds(i * page_size, page_size)],
                                    sem,
                                    wait=False,
                                )
                    else:
                        dst = vmem_ref.at[pl.ds(0, num_p * page_size)]
                        _async_copy(src=dst, dst=dst, sem=sem, wait=True)

                total_shared_blks = cdiv(shared_pages, bkv_p)
                if use_bkv_ring:
                    sem_ids_ref[1] = 0
                    sem_ids_ref[4] = start_seq_idx
                    sem_ids_ref[5] = 0
                    sem_ids_ref[6] = 0
                    for r_i in range(num_bkv_bufs - 1):
                        @pl.when(r_i < total_shared_blks)
                        def _pf_sb_init(r_i=r_i):
                            np_i = jnp.minimum(shared_pages - r_i * bkv_p, bkv_p)
                            _fetch_shared_bkv(r_i, r_i, np_i, wait=False)
                            sem_ids_ref[6] = lax.select(
                                r_i + 1 == num_bkv_bufs, 0, r_i + 1
                            )

                        @pl.when(r_i >= total_shared_blks)
                        def _pf_p2_init():
                            _advance_bkv_ring_pf()
                else:
                    first_num_p = jnp.minimum(shared_pages, bkv_p)
                    _fetch_shared_bkv(0, 0, first_num_p, wait=False)

                q_all_sem = sems.at[1, 1]
                _async_copy(
                    q_hbm_ref.at[:, pl.ds(0, max_num_tokens)],
                    bq_all_ref.at[0, :, pl.ds(0, max_num_tokens)],
                    q_all_sem,
                    wait=False,
                )
                sh_step = 4 * num_lanes
                sh_chunk_spans = _make_flat_spans(bkv_sz, sh_step)
                tot_sh_rows = max_num_tokens * num_q_heads_per_kv_head
                sh_tile_r = 3 * num_lanes
                n_full_t = tot_sh_rows // sh_tile_r
                rem_t = tot_sh_rows % sh_tile_r
                row_align = num_sublanes * q_packing
                sh_tile_sizes = (
                    (sh_tile_r,) * n_full_t + ((rem_t,) if rem_t > 0 else ())
                    if rem_t % row_align == 0 and tot_sh_rows > 0
                    else ()
                )
                sh_dual_fp8 = (
                    kv_packing == 4
                    and actual_num_kv_heads == 2
                    and num_kv_heads_x2_per_kv_packing == 1
                )
                use_flat_shared = (
                    q_dtype == jnp.bfloat16
                    and is_bf16_fast_out
                    and len(sh_chunk_spans) > 0
                    and len(sh_tile_sizes) > 0
                    and sliding_window is None
                    and q_scale is None
                    and soft_cap is None
                )
                sh_partial_spans = (
                    tuple(
                        _make_flat_spans(n_p * bkv_csz, sh_step)
                        for n_p in range(1, bkv_sz // bkv_csz)
                    )
                    if (
                        use_flat_shared
                        and tot_sh_rows >= sh_tile_r
                        and 1 < bkv_sz // bkv_csz <= 4
                    )
                    else ()
                )
                use_flat_shared_partial = bool(sh_partial_spans) and all(
                    sh_partial_spans
                )
                if not use_flat_shared:
                    l_all_ref[...] = jnp.full_like(l_all_ref, 0.0)
                    m_all_ref[...] = jnp.full_like(m_all_ref, -jnp.inf)
                    acc_all_ref[...] = jnp.full_like(acc_all_ref, 0.0)
                _async_copy(
                    q_hbm_ref.at[:, pl.ds(0, max_num_tokens)],
                    bq_all_ref.at[0, :, pl.ds(0, max_num_tokens)],
                    q_all_sem,
                    wait=True,
                )

                @pl.loop(0, total_shared_blks, unroll=False)
                def _shared_bkv_loop(sb_idx):
                    bkv_sem_idx = sem_ids_ref[1]
                    next_bkv_sem_idx = lax.select(
                        bkv_sem_idx + 1 == num_bkv_bufs, 0, bkv_sem_idx + 1
                    )
                    sem_ids_ref[1] = next_bkv_sem_idx
                    cur_num_p = jnp.minimum(shared_pages - sb_idx * bkv_p, bkv_p)
                    if use_bkv_ring:
                        pf_sb = sb_idx + (num_bkv_bufs - 1)
                        pf_sem = sem_ids_ref[6]

                        @pl.when(pf_sb < total_shared_blks)
                        def _pf_next_sb_ring():
                            np_n = jnp.minimum(shared_pages - pf_sb * bkv_p, bkv_p)
                            _fetch_shared_bkv(pf_sb, pf_sem, np_n, wait=False)
                            sem_ids_ref[6] = lax.select(
                                pf_sem + 1 == num_bkv_bufs, 0, pf_sem + 1
                            )

                        @pl.when(pf_sb >= total_shared_blks)
                        def _pf_p2_ring():
                            _advance_bkv_ring_pf()
                    else:
                        is_last_sb = sb_idx + 1 == total_shared_blks

                        @pl.when(jnp.logical_not(is_last_sb))
                        def _prefetch_next_sb():
                            next_num_p = jnp.minimum(
                                shared_pages - (sb_idx + 1) * bkv_p, bkv_p
                            )
                            _fetch_shared_bkv(
                                sb_idx + 1, next_bkv_sem_idx, next_num_p, wait=False
                            )

                        @pl.when(is_last_sb)
                        def _prefetch_phase2_first():
                            start_fetch_bkv(
                                seq_idx=start_seq_idx,
                                bkv_idx=0,
                                bkv_sem_idx=next_bkv_sem_idx,
                            )

                    _fetch_shared_bkv(sb_idx, bkv_sem_idx, cur_num_p, wait=True)

                    cur_num_loops = (cur_num_p * page_size) // bkv_csz
                    max_shared_bq_csz = max(1, mxu_col_size // num_q_heads_per_kv_head)
                    valid_shared_bq_csz = [
                        c
                        for c in range(max_shared_bq_csz, 0, -1)
                        if max_num_tokens % c == 0
                        and (c * num_q_heads_per_kv_head) % num_sublanes == 0
                    ]
                    shared_bq_csz = (
                        valid_shared_bq_csz[0]
                        if valid_shared_bq_csz
                        else math.gcd(max_num_tokens, max_shared_bq_csz)
                    )

                    @pl.when(cur_num_loops == bkv_sz // bkv_csz)
                    def _shared_full_bkv():
                        if use_flat_shared:
                            _run_shared_flat_block(
                                bkv_sem_idx,
                                sh_chunk_spans,
                                sh_tile_sizes,
                                sb_idx == 0,
                                dual_fp8=sh_dual_fp8,
                            )
                            return
                        n_full = bkv_sz // bkv_csz
                        shared_loop_kw = dict(
                            q_vmem_ref=bq_all_ref,
                            q_buf_sz=max_num_tokens,
                            cur_bq_sz=max_num_tokens,
                            cur_bq_csz=shared_bq_csz,
                            l_vmem_ref=l_all_ref,
                            m_vmem_ref=m_all_ref,
                            acc_vmem_ref=acc_all_ref,
                            use_causal_mask=False,
                            skip_kv_mask=True,
                        )
                        if max_num_tokens > 64 and n_full >= 4:
                            # Process 2 bkv_csz chunks per pl.loop step at
                            # mnt > 64 to keep VREG spills below 64 MiB VMEM.
                            n_groups = n_full // 2
                            pl.loop(0, n_groups, unroll=False)(
                                lambda g_idx: _run_attention_loop(
                                    (g_idx * 2, g_idx * 2 + 1),
                                    bkv_sem_idx,
                                    0,
                                    sb_idx * bkv_sz,
                                    shared_kv_len,
                                    **shared_loop_kw,
                                )
                            )
                            if n_full % 2 == 1:
                                _run_attention_loop(
                                    (n_full - 1,),
                                    bkv_sem_idx,
                                    0,
                                    sb_idx * bkv_sz,
                                    shared_kv_len,
                                    **shared_loop_kw,
                                )
                        else:
                            _run_attention_loop(
                                range(n_full),
                                bkv_sem_idx,
                                0,
                                sb_idx * bkv_sz,
                                shared_kv_len,
                                **shared_loop_kw,
                            )

                    @pl.when(cur_num_loops < bkv_sz // bkv_csz)
                    def _shared_partial_bkv():
                        if use_flat_shared_partial:
                            for n_p, p_spans in enumerate(sh_partial_spans, start=1):

                                @pl.when(cur_num_loops == n_p)
                                def _shared_partial_flat(p_spans=p_spans):
                                    _run_shared_flat_block(
                                        bkv_sem_idx,
                                        p_spans,
                                        sh_tile_sizes,
                                        sb_idx == 0,
                                        dual_fp8=sh_dual_fp8,
                                    )

                            return
                        if use_flat_shared:
                            @pl.when(sb_idx == 0)
                            def _zero_if_single_partial():
                                l_all_ref[...] = jnp.full_like(l_all_ref, 0.0)
                                m_all_ref[...] = jnp.full_like(m_all_ref, -jnp.inf)
                                acc_all_ref[...] = jnp.full_like(acc_all_ref, 0.0)
                        pl.loop(0, cur_num_loops, unroll=False)(
                            lambda idx: _run_attention_loop(
                                (idx,),
                                bkv_sem_idx,
                                0,
                                sb_idx * bkv_sz,
                                shared_kv_len,
                                q_vmem_ref=bq_all_ref,
                                q_buf_sz=max_num_tokens,
                                cur_bq_sz=max_num_tokens,
                                cur_bq_csz=shared_bq_csz,
                                l_vmem_ref=l_all_ref,
                                m_vmem_ref=m_all_ref,
                                acc_vmem_ref=acc_all_ref,
                                use_causal_mask=False,
                                skip_kv_mask=True,
                            )
                        )
                        if page_size % 8 == 0 and bkv_csz >= page_size:
                            rem_p_start = cur_num_loops * (bkv_csz // page_size)
                            pl.loop(rem_p_start, cur_num_p, unroll=False)(
                                lambda p_idx: _run_attention_loop(
                                    (p_idx,),
                                    bkv_sem_idx,
                                    0,
                                    sb_idx * bkv_sz,
                                    shared_kv_len,
                                    q_vmem_ref=bq_all_ref,
                                    q_buf_sz=max_num_tokens,
                                    cur_bq_sz=max_num_tokens,
                                    cur_bq_csz=shared_bq_csz,
                                    l_vmem_ref=l_all_ref,
                                    m_vmem_ref=m_all_ref,
                                    acc_vmem_ref=acc_all_ref,
                                    use_causal_mask=False,
                                    skip_kv_mask=True,
                                    step_bkv_csz=page_size,
                                )
                            )

                if not reuse_shared_q:
                    start_fetch_bq(seq_idx=start_seq_idx, bq_idx=0, bq_sem_idx=0)
        else:
            start_fetch_bq(seq_idx=start_seq_idx, bq_idx=0, bq_sem_idx=0)
            if use_bkv_ring:
                sem_ids_ref[1] = 0
                sem_ids_ref[4] = start_seq_idx
                sem_ids_ref[5] = 0
                sem_ids_ref[6] = 0
                for _ in range(num_bkv_bufs - 1):
                    _advance_bkv_ring_pf()
            else:
                start_fetch_bkv(
                    seq_idx=start_seq_idx, bkv_idx=cur_seq_start_bkv_idx, bkv_sem_idx=0
                )

    @pl.when(jnp.logical_and(start_seq_idx <= seq_idx, seq_idx < end_seq_idx))
    def pipeline():
        process(static_q_len=static_q_len)

    @pl.when(seq_idx == end_seq_idx - 1)
    def epilogue():
        for i in range(bo_x2_ref.shape[0]):
            wait_send_bo(bo_sem_idx=i)
        for i in range(num_bkv_bufs):
            wait_update_kv_cache(bkv_sem_idx=i)

    ### ------- Kernel end ------- ###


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
    # TODO(kyuyeunk, chengjiyao): Add kv quantization here.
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
        min_bkv_csz_align = min(page_size, 128)
        if bkv_csz % page_size != 0 and bkv_csz % min_bkv_csz_align != 0:
            raise ValueError(
                f"{prefix} {bkv_csz=} must be divisible by {page_size=} or"
                f" {min_bkv_csz_align=}."
            )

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
    share_decode_prefix: bool = False,
    static_q_len: int | None = None,
    allow_blocked_bf16: bool = True,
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
            is_small_static_verify = (
                case == RpaCase.PREFILL
                and static_q_len is not None
                and static_q_len <= 8
            )
            if case == RpaCase.DECODE or is_small_static_verify:
                bq_sz = (
                    1
                    if (case == RpaCase.DECODE or static_q_len is None)
                    else min(static_q_len, max(1, max_q))
                )
                bq_csz = bq_sz
                if share_decode_prefix and 64 < max_num_tokens <= 128:
                    decode_vmem_target_bytes = 8 * 1024 * 1024
                elif share_decode_prefix and kv_packing <= 2:
                    decode_vmem_target_bytes = 13 * 1024 * 1024
                elif kv_packing >= 4:
                    decode_vmem_target_bytes = 14 * 1024 * 1024
                else:
                    decode_vmem_target_bytes = 16 * 1024 * 1024
                peak_bkv = (
                    decode_vmem_target_bytes
                    * kv_packing
                    // 4
                    // head_dim
                    // num_kv_heads_x2
                )
                bkv_sz = min(
                    (peak_bkv // page_size) * page_size
                    if peak_bkv >= page_size
                    else page_size,
                    max_kv,
                )
                ring_bkv_pages = 4
                lane_width = 1 << 7
                if (
                    kv_packing in (2, 4)
                    and num_kv_heads_x2 == 4
                    and head_dim == 2 * lane_width
                    and bkv_sz >= ring_bkv_pages * page_size
                ):
                    bkv_sz = ring_bkv_pages * page_size
                bkv_csz = min(page_size, bkv_sz)
            else:
                target_bkv = min(2048 * max(1, kv_packing // 2), max_kv)
                bkv_sz = min(
                    (target_bkv // page_size) * page_size
                    if target_bkv >= page_size
                    else page_size,
                    max_kv,
                )
                bf16_8p_q: tuple[int, int] | None = None
                if page_size % 128 == 0:
                    target_csz = 512 if kv_packing >= 4 else 1024
                    cand = min(target_csz, bkv_sz)
                    bkv_csz = page_size if bkv_sz >= page_size else bkv_sz
                    while cand >= 512:
                        if bkv_sz % cand == 0:
                            bkv_csz = cand
                            break
                        cand -= 128
                    cand_bkv = 4 * page_size
                    if (
                        allow_blocked_bf16
                        and q_dtype == jnp.bfloat16
                        and bkv_csz == page_size
                        and kv_packing >= 4
                        and page_size > 128
                        and cand_bkv <= max_kv
                        and cand_bkv % 512 == 0
                        and (cand_bkv * num_kv_heads_x2 * head_dim * 4 // kv_packing)
                        <= 7 * 1024 * 1024
                    ):
                        bkv_sz = cand_bkv
                        bkv_csz = 512
                else:
                    bkv_csz = min(page_size, bkv_sz)
                    cand_bkv = 4 * page_size
                    if (
                        kv_packing >= 4
                        and page_size > 128
                        and cand_bkv <= max_kv
                        and (cand_bkv * num_kv_heads_x2 * head_dim * 4 // kv_packing)
                        <= 7 * 1024 * 1024
                    ):
                        for cand_csz in range(1536, 767, -128):
                            if cand_bkv % cand_csz == 0 and cand_bkv // cand_csz <= 8:
                                bkv_sz = cand_bkv
                                bkv_csz = cand_csz
                                break
                    elif (
                        allow_blocked_bf16
                        and kv_packing == 2
                        and q_dtype == jnp.bfloat16
                        and page_size >= 512
                        and actual_num_kv_heads <= 2
                        and actual_num_q_heads <= 12
                        and num_q_heads_per_kv_head <= 8
                        and 8 * page_size <= max_kv
                        and (
                            8 * page_size * num_kv_heads_x2 * head_dim * 4 // kv_packing
                        )
                        <= 13 * 1024 * 1024
                    ):
                        # Promote non-128-aligned BF16 KV pages (e.g. p=800 ->
                        # 6400/1280 and p=832 -> 6656/512 blocked online
                        # softmax) to 8-page 128-lane-aligned tiling paired
                        # with unpadded bkv_stride=2 on TPU v7x.
                        cand_bkv_8p = 8 * page_size
                        if cand_bkv_8p % 512 == 0 and cand_bkv_8p // 512 > 8:
                            bkv_sz = cand_bkv_8p
                            bkv_csz = 512
                            bf16_8p_q = (256, 64)
                        else:
                            for cand_csz in range(1536, 767, -128):
                                if (
                                    cand_bkv_8p % cand_csz == 0
                                    and 2 <= cand_bkv_8p // cand_csz <= 8
                                ):
                                    bkv_sz = cand_bkv_8p
                                    bkv_csz = cand_csz
                                    bf16_8p_q = (192, 64)
                                    break
                if bf16_8p_q is not None:
                    bq_sz = min(bf16_8p_q[0], max_q // 2)
                    bq_csz = min(bf16_8p_q[1], max_q // 2)
                else:
                    q_budget = 2048 if (bkv_csz > 1024 or bkv_csz < 800) else 4096
                    bq_sz = min(q_budget // num_q_heads_per_kv_head, max_q // 2)
                    bq_csz = min(1024 // num_q_heads_per_kv_head, max_q // 2)
        case _:
            raise NotImplementedError(f"Unsupported {tpu_version=}.")

    # The query compute block should never exceed the query fetch block.
    bq_csz = min(max(1, bq_csz), max(1, bq_sz))
    bkv_sz = align_to(bkv_sz, page_size)
    if bkv_csz % min(page_size, 128) != 0 or bkv_sz % bkv_csz != 0:
        bkv_csz = align_to(bkv_csz, page_size)
        bkv_sz = align_to(bkv_sz, bkv_csz)

    return {
        "bq_sz": max(1, bq_sz),
        "bkv_sz": bkv_sz,
        "bq_csz": bq_csz,
        "bkv_csz": bkv_csz,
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
        "share_decode_prefix",
        "d_block_sizes",
        "p_block_sizes",
        "m_block_sizes",
        "vmem_limit_bytes",
        "debug_mode",
        "disable_bounds_checks",
        "disable_semaphore_checks",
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
    share_decode_prefix: bool = False,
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

    Returns:
      The output of the attention.
    """
    q, k, v = queries, keys, values
    tpu_version = get_tpu_version()

    if out_dtype is None:
        out_dtype = jnp.float32 if q.dtype == jnp.float32 else jnp.bfloat16

    if mask_value is None:
        # We do not set to -inf directly because (-inf) - (-inf) is nan.
        mask_value = cast(float, jnp.finfo(out_dtype).min)

    if vmem_limit_bytes is None:
        # TODO(jevinjiang, jacobplatin): change this to use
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
    q, kv = prepare_inputs(q, k, v, fuse_non_tiling_axis_swap=False)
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

    # (bq_sem_idx, bkv_sem_idx, bo_sem_idx)
    init_sem_ids = jnp.zeros((3,), jnp.int32)
    # (bo_sem_0_seq_idx, bo_sem_1_seq_idx, bo_sem_0_bo_idx, bo_sem_1_bo_idx)
    init_bo_ids = jnp.full((4,), -1, jnp.int32)
    # (bkv_sem_0_seq_idx, bkv_sem_1_seq_idx, bkv_sem_0_offset, bkv_sem_1_offset,
    #     bkv_sem_0_sz, bkv_sem_1_sz)
    init_bkv_update_ids = jnp.full((6,), -1, jnp.int32)

    def run_rpa_kernel(
        q,
        kv_cache,
        *,
        bq_sz,
        bkv_sz,
        bq_csz,
        bkv_csz,
        static_q_len=None,
        case: RpaCase = RpaCase.MIXED,
    ):
        in_specs = [
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ]

        out_specs = [
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ]

        is_small_static_verify = (
            case == RpaCase.PREFILL and static_q_len is not None and static_q_len <= 8
        )
        # On TPU v7x BF16 with 2 packed KV-head pairs (bkv_stride=2), padding
        # bkv_stride to 3 inflates bkv_x2_ref VMEM by +50% (+12.5-13.0 MiB at
        # 8-page bkv_sz). Keep bkv_stride=2 for 8-page prefill/mixed blocks so
        # (192,6400,64,1280) and (256,6656,64,512) fit within 64 MiB VMEM with
        # bit-exact outputs (0 ULP vs stride 3).
        skip_bkv_stride_pad = (
            tpu_version >= 7
            and get_dtype_packing(kv_cache.dtype) == 2
            and num_kv_heads_x2_per_kv_packing == 2
            and (
                case == RpaCase.DECODE
                or is_small_static_verify
                or bkv_sz >= 8 * page_size
            )
        )
        bkv_stride = num_kv_heads_x2_per_kv_packing
        if not skip_bkv_stride_pad and has_bank_conflicts(bkv_stride):
            bkv_stride += 1
        kv_ring_slots = 4
        kv_ring_vmem_cap_bytes = 1 << 25
        req_bq = (
            1 if (case == RpaCase.DECODE or static_q_len is None) else static_q_len
        )
        bkv_one_slot_bytes = bkv_sz * bkv_stride * head_dim * 4
        num_bkv_bufs = (
            kv_ring_slots
            if (
                tpu_version >= 7
                and (case == RpaCase.DECODE or is_small_static_verify)
                and bq_sz >= req_bq
                and out_dtype == jnp.bfloat16
                and sliding_window is None
                and soft_cap is None
                and kv_ring_slots * bkv_one_slot_bytes <= kv_ring_vmem_cap_bytes
            )
            else 2
        )

        use_blocked_bf16_acc = (
            case != RpaCase.DECODE
            and bkv_csz == 512
            and bkv_sz >= 4 * page_size
            and bkv_sz // bkv_csz > 8
            and sliding_window is None
            and soft_cap is None
            and q_scale is None
            and q.dtype == jnp.bfloat16
            and out_dtype == jnp.bfloat16
        )
        acc_dtype = (
            jnp.float32
            if (case == RpaCase.DECODE or (bkv_csz < 800 and not use_blocked_bf16_acc))
            else out_dtype
        )

        double_buf_vmem_bytes = get_vmem_estimate_bytes(
            actual_num_kv_heads,
            actual_num_q_heads_per_kv_head,
            actual_head_dim,
            bq_sz,
            bkv_sz,
            q.dtype,
            kv_cache.dtype,
            acc_dtype,
            skip_bkv_stride_pad=skip_bkv_stride_pad,
            num_bkv_bufs=num_bkv_bufs,
        )
        # Reserve ~1/3 of VMEM for XLA HLO register spill slots in prefill/mixed.
        num_q_bufs = (
            1
            if (case != RpaCase.DECODE and 2 * double_buf_vmem_bytes > vmem_limit_bytes)
            else 2
        )
        q_buf_bytes = cdiv(
            (actual_num_kv_heads * bq_sz * num_q_heads_per_kv_head * head_dim)
            * (32 // q_packing),
            8,
        )
        single_buf_vmem_bytes = double_buf_vmem_bytes - 2 * q_buf_bytes
        share_bq_bo = (
            num_q_bufs == 1 and 4 * single_buf_vmem_bytes > 3 * vmem_limit_bytes
        )

        tpu_info = pltpu.get_tpu_info()
        mxu_col_size = tpu_info.mxu_column_size
        num_sublanes = tpu_info.num_sublanes
        is_shared_static_verify = (
            case == RpaCase.PREFILL
            and static_q_len is not None
            and 2 <= static_q_len <= 8
            and 2 * static_q_len <= max_num_tokens <= 128
            and bq_sz >= static_q_len
        )
        can_unpad_shared = (
            is_shared_static_verify
            and (static_q_len * num_q_heads_per_kv_head) % num_sublanes == 0
            and (bq_sz * num_q_heads_per_kv_head) % num_sublanes == 0
            and (bq_csz * num_q_heads_per_kv_head) % num_sublanes == 0
            and (max_num_tokens * num_q_heads_per_kv_head) % num_sublanes == 0
            and any(
                max_num_tokens % c == 0
                and (c * num_q_heads_per_kv_head) % num_sublanes == 0
                for c in range(max(1, mxu_col_size // num_q_heads_per_kv_head), 0, -1)
            )
        )
        aligned_q_per_kv = (
            num_q_heads_per_kv_head
            if can_unpad_shared
            else align_to(num_q_heads_per_kv_head, num_sublanes)
        )
        pad_q_for_shared = aligned_q_per_kv != num_q_heads_per_kv_head
        orig_q_packing_dim = num_q_heads_per_kv_head_per_q_packing
        aligned_q_packing_dim = aligned_q_per_kv // q_packing
        shared_decode_vmem_bytes = cdiv(
            (actual_num_kv_heads * max_num_tokens * aligned_q_per_kv * head_dim)
            * (32 // q_packing)
            + (
                actual_num_kv_heads
                * max_num_tokens
                * aligned_q_per_kv
                * (2 * 128 + head_dim)
            )
            * 32,
            8,
        )
        shared_base_vmem_bytes = (
            get_vmem_estimate_bytes(
                actual_num_kv_heads,
                aligned_q_per_kv,
                actual_head_dim,
                bq_sz,
                bkv_sz,
                q.dtype,
                kv_cache.dtype,
                acc_dtype,
            )
            if pad_q_for_shared
            else double_buf_vmem_bytes
        )
        enable_shared_decode = (
            share_decode_prefix
            and sliding_window is None
            and bkv_csz >= page_size
            and (
                (
                    case == RpaCase.DECODE
                    and max_num_tokens * aligned_q_per_kv <= mxu_col_size
                )
                or is_shared_static_verify
            )
            and 4 * (shared_base_vmem_bytes + shared_decode_vmem_bytes)
            <= 3 * vmem_limit_bytes
        )
        if enable_shared_decode and pad_q_for_shared:
            q_exec = jnp.pad(
                q,
                (
                    (0, 0),
                    (0, 0),
                    (0, aligned_q_packing_dim - orig_q_packing_dim),
                    (0, 0),
                    (0, 0),
                ),
                constant_values=0,
            )
            eff_q_per_kv = aligned_q_per_kv
        else:
            q_exec = q
            eff_q_per_kv = num_q_heads_per_kv_head

        bkv_double_buf = pltpu.VMEM(
            (num_bkv_bufs, bkv_sz, bkv_stride, *kv_cache.shape[3:]),
            kv_cache.dtype,
        )

        bq_double_buf = pltpu.VMEM(
            (num_q_bufs, actual_num_kv_heads, bq_sz, *q_exec.shape[2:]),
            q_exec.dtype,
        )

        bo_double_buf = (
            pltpu.VMEM((1, 1, 1, 1, 1, head_dim), q_exec.dtype)
            if share_bq_bo
            else bq_double_buf
        )

        l_scratch = pltpu.VMEM(
            (actual_num_kv_heads, bq_sz * eff_q_per_kv, 128),
            acc_dtype,
        )
        m_scratch = l_scratch

        acc_scratch = pltpu.VMEM(
            (actual_num_kv_heads, bq_sz * eff_q_per_kv, head_dim),
            acc_dtype,
        )

        scratch_shapes = [
            bkv_double_buf,  # (bkv_x2_ref) Double buffering for kv block.
            bq_double_buf,  # (bq_x2_ref) Double buffering for q block.
            bo_double_buf,  # (bo_x2_ref) Double buffering for output block.
            # Semaphores for double/ring buffering of bkv, bq, bo and bkv_update.
            pltpu.SemaphoreType.DMA((4, max(2, num_bkv_bufs))),
            # Intermediate buffers per kv head for flash attention.
            l_scratch,
            m_scratch,
            acc_scratch,
        ]
        if enable_shared_decode:
            bq_all_scratch = pltpu.VMEM(
                (1, actual_num_kv_heads, max_num_tokens, *q_exec.shape[2:]),
                q_exec.dtype,
            )
            l_all_scratch = pltpu.VMEM(
                (actual_num_kv_heads, max_num_tokens * eff_q_per_kv, 128),
                jnp.float32,
            )
            m_all_scratch = l_all_scratch
            acc_all_scratch = pltpu.VMEM(
                (actual_num_kv_heads, max_num_tokens * eff_q_per_kv, head_dim),
                jnp.float32,
            )
            scratch_shapes.extend(
                [
                    bq_all_scratch,
                    l_all_scratch,
                    m_all_scratch,
                    acc_all_scratch,
                ]
            )
            case_init_sem_ids = jnp.zeros((7 if num_bkv_bufs > 2 else 4,), jnp.int32)
        else:
            case_init_sem_ids = (
                jnp.zeros((7,), jnp.int32) if num_bkv_bufs > 2 else init_sem_ids
            )
        case_init_bkv_update_ids = (
            jnp.full((3 * num_bkv_bufs,), -1, jnp.int32)
            if num_bkv_bufs > 2
            else init_bkv_update_ids
        )

        scalar_prefetches = (
            kv_lens,
            # TODO(jevinjiang): can we use ragged page_indices to save some smem?
            page_indices,
            cu_q_lens,
            distribution,
            case_init_sem_ids,
            init_bo_ids,
            case_init_bkv_update_ids,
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
                # TODO(jevinjiang): since each sequence depends on the previous
                # one, we need some extra work to support Megacore mode.
                dimension_semantics=("arbitrary",),
                vmem_limit_bytes=vmem_limit_bytes,
                # Paged attention invokes multiple small DMAs for each pages
                # instead of a single large DMA. Therefore, the overhead of bounds
                # checking becomes too significant so we disable it.
                disable_bounds_checks=disable_bounds_checks,
                # Only set to true if you gurantee there is no race condition.
                disable_semaphore_checks=disable_semaphore_checks,
            ),
            out_shape=[
                pltpu.HBM(shape=q_exec.shape, dtype=q_exec.dtype),
                pltpu.HBM(shape=kv_cache.shape, dtype=kv_cache.dtype),
            ]
            if tpu_version >= 7
            else [
                jax.ShapeDtypeStruct(shape=q_exec.shape, dtype=q_exec.dtype),
                jax.ShapeDtypeStruct(shape=kv_cache.shape, dtype=kv_cache.dtype),
            ],
            input_output_aliases={7: 0, 9: 1},
            name=scope_name,
        )

        if tpu_version >= 7:
            # jit to color the memory since the q, kv are just preprocessed.
            @jax.jit
            def run(scalar_prefetches, q_in, kv, kv_cache):
                return kernel(
                    *scalar_prefetches,
                    pltpu.with_memory_space_constraint(q_in, pltpu.HBM),
                    pltpu.with_memory_space_constraint(kv, pltpu.HBM),
                    pltpu.with_memory_space_constraint(kv_cache, pltpu.HBM),
                )
        else:
            # TODO: v6 has issues with pinning aliased memory.
            def run(scalar_prefetches, q_in, kv, kv_cache):
                return kernel(*scalar_prefetches, q_in, kv, kv_cache)

        q_out, kv_cache = run(scalar_prefetches, q_exec, kv, kv_cache)
        if enable_shared_decode and pad_q_for_shared:
            q_out = q_out[:, :, :orig_q_packing_dim]
        return q_out, kv_cache

    def _prepare_block_sizes(block_sizes, case, static_q_len=None):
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
                share_decode_prefix=share_decode_prefix,
                static_q_len=static_q_len,
                allow_blocked_bf16=(
                    sliding_window is None
                    and soft_cap is None
                    and q_scale is None
                    and out_dtype == jnp.bfloat16
                ),
            )
        return {
            "bq_sz": block_sizes[0],
            "bkv_sz": block_sizes[1],
            "bq_csz": block_sizes[2],
            "bkv_csz": block_sizes[3],
        }

    # Skip empty case launches via jax.lax.cond on small decode/verify buckets
    # (M < 4096) without altering numerical outputs. At M >= 4096, the
    # conditional acts as an XLA layout barrier that forces synchronous 5-D Q
    # copies instead of overlapped async SparseCore offload (~1.84 ms/16L at
    # M=4096 and ~1.62-2.41 ms/16L at M=16384 on TPU v7x).
    skip_empty_cond = max_num_tokens < 4096

    def _maybe_run(pred, run_fn, operands):
        if skip_empty_cond:
            return jax.lax.cond(pred, run_fn, lambda args: args, operands)
        return run_fn(operands)

    # Decode-only
    q, kv_cache = _maybe_run(
        distribution[0] > 0,
        lambda args: run_rpa_kernel(
            args[0],
            args[1],
            **_prepare_block_sizes(d_block_sizes, RpaCase.DECODE),
            static_q_len=1,
            case=RpaCase.DECODE,
        ),
        (q, kv_cache),
    )
    if chunk_prefill_size is not None:
        # Prefill-only
        q, kv_cache = _maybe_run(
            distribution[1] > distribution[0],
            lambda args: run_rpa_kernel(
                args[0],
                args[1],
                **_prepare_block_sizes(
                    p_block_sizes, RpaCase.PREFILL, static_q_len=chunk_prefill_size
                ),
                static_q_len=chunk_prefill_size,
                case=RpaCase.PREFILL,
            ),
            (q, kv_cache),
        )
    # Mixed
    q, kv_cache = _maybe_run(
        distribution[2] > distribution[1],
        lambda args: run_rpa_kernel(
            args[0],
            args[1],
            **_prepare_block_sizes(m_block_sizes, RpaCase.MIXED),
            static_q_len=None,
            case=RpaCase.MIXED,
        ),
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
        "share_decode_prefix",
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
