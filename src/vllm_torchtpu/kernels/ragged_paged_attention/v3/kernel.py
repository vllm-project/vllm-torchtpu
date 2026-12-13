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

# A block computed as one KV chunk and one q chunk (DECODE's default) runs at the
# smallest of up to this many evenly spaced chunk sizes that covers its valid keys,
# so the compute follows the context instead of the block size. Each size traces
# its own copy of the attention body, so the count is divided among the KV heads to
# bound code size.
KV_COMPUTE_LADDER_STEPS = 4

# Ring positions of the DECODE kernel, whose blocks each hold one sequence: each
# step's fetch is issued this many steps minus one ahead of its compute, so it may
# take that many steps' compute to land. With one sequence per step and 2
# positions, a fetch's DMA latency (~0.4 us) plus transfer about matched one
# sequence's compute at 12 q heads / 1 KV head and ~5k-token contexts on tpu7x; 3
# hid it (-5.5% RPAd time), a 4th bought another ~1%, and ~2.5% in the paired
# ring (-0.4 us of 17.5 at 16 sequences). A ring that does not fit the VMEM cap at
# this many positions takes one fewer (get_kv_slots).
DECODE_KV_SLOTS = 4

# Sequences the DECODE ring computes per step, each from its own KV slot, their
# attention chains in one basic block. One sequence's QK -> softmax -> PV chain is
# latency-bound at 12 q heads / 1 KV head on tpu7x, so a second one fills its
# gaps; a third gained nothing at 16 rows, and a fourth tripled the code size and
# ran 5x slower.
DECODE_SEQS_PER_STEP = 2

# Most rows the DECODE ring's slot zeroing (zero_slot_rows) stores per loop
# iteration.
_DECODE_ZERO_ROWS = 64

# A call whose q and new kv rows take at most this many bytes (a decode bucket's:
# 112 KiB at 32 tokens for 12 q / 1 KV heads of 128) reserves only the VMEM it
# uses: its scratch plus RPA_VMEM_HEADROOM_BYTES for Mosaic's temporaries and
# spills (the paired DECODE call uses ~5.6 MiB of them; 8 MiB was compiled for
# 12 q / 1 KV heads of 128 only). Every MiB reserved here is one XLA cannot keep
# resident across the call: at 16 MiB the paired ring's 4th position pushed the
# new-token KV rows out of VMEM. XLA reserves a call's
# whole VMEM limit across it, so at the default, all of VMEM, no buffer stays
# resident across an attention layer and every layer re-reads small step-wide
# inputs, such as the rotary cos/sin, from HBM. Larger calls keep the default:
# in Mistral-Medium-3.5 TP8's 8192-token program the VMEM it frees slowed the
# prefill matmul fusions by 7%.
RPA_SMALL_CALL_MAX_BYTES = 1024 * 1024
RPA_VMEM_HEADROOM_BYTES = 8 * 1024 * 1024


def get_kv_compute_ladder(
    bkv_csz: int, row_align: int, num_kv_heads: int = 1
) -> tuple[int, ...]:
    """The static chunk sizes a single-chunk block picks from, ascending; each a
    multiple of `row_align` (page and packed-tile aligned) except `bkv_csz`."""
    num_steps = max(KV_COMPUTE_LADDER_STEPS // num_kv_heads, 1)
    step = align_to(max(bkv_csz // num_steps, 1), row_align)
    return tuple(range(step, bkv_csz, step)) + (bkv_csz,)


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
        # bkv_update_ids_ref: i32[3 * DECODE_KV_SLOTS * DECODE_SEQS_PER_STEP]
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
    num_bkv_slots=2,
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
        (num_bkv_slots * bkv_sz * bkv_stride * kv_packing * head_dim)
        * (32 // kv_packing)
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


# Positions in the kernel's refs: 7 scalar prefetches, then q, kv and kv_cache,
# then the outputs (o, updated kv_cache, and with dense_out q passed through),
# then the scratch.
_O_REF_IDX = 10
_Q_PASSTHROUGH_REF_IDX = 12
_SCRATCH_REF_IDX = 12  # once the pass-through is dropped
_BO_X2_REF_IDX, _SEMS_REF_IDX = _SCRATCH_REF_IDX + 2, _SCRATCH_REF_IDX + 3


def _ragged_paged_attention_kernel(*args, **kwargs):
    if kwargs.get("dense_out", False):
        # The third output only passes q through to the other cases (aliased).
        args = args[:_Q_PASSTHROUGH_REF_IDX] + args[_Q_PASSTHROUGH_REF_IDX + 1 :]
    distribution_ref = args[3]
    start_seq_idx, end_seq_idx = kwargs["case"].get_range(distribution_ref)

    @pl.loop(start_seq_idx, end_seq_idx, step=kwargs.get("seqs_per_step", 1))
    def _(seq_idx):
        return _ragged_paged_attention_kernel_loop(
            seq_idx,
            *args,
            **kwargs,
        )

    if kwargs.get("dense_out", False) and not kwargs.get("debug_mode", False):
        o_hbm_ref = args[_O_REF_IDX]
        bo_x2_ref, sems = args[_BO_X2_REF_IDX], args[_SEMS_REF_IDX]

        @pl.when(end_seq_idx == start_seq_idx)
        def _():  # No DECODE rows, so no ring clears the output.
            _clear_dense_out_rows(0, o_hbm_ref, bo_x2_ref.at[0], sems, wait=False)
            _clear_dense_out_rows(0, o_hbm_ref, bo_x2_ref.at[0], sems, wait=True)


def _clear_dense_out_rows(first_pair, o_hbm_ref, zeros, sems, *, wait):
    """Starts (zeroing `zeros`, one step's [2, num_q_heads * head_dim] output
    buffer, first) or waits for the 2-row DMAs that zero a dense DECODE output
    from row pair `first_pair` on: the rows of the other cases and the padding
    tokens, which the ring does not send and which the output, not aliasing q,
    would otherwise leave uninitialized. Their semaphore is a column of bo's row
    that the ring's two bo buffers do not use."""
    if not wait:
        zeros_u32 = zeros.bitcast(jnp.uint32)
        zeros_u32[...] = jnp.zeros(zeros_u32.shape, jnp.uint32)

    @pl.loop(first_pair, o_hbm_ref.shape[0] // 2)
    def _(pair_idx):
        cp = pltpu.make_async_copy(
            zeros, o_hbm_ref.at[pl.ds(pair_idx * 2, 2)], sems.at[2, 2]
        )
        if wait:
            cp.wait()
        else:
            cp.start()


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
    # [>= 3 * num_bkv_slots] (seq_idx of each bkv slot, then offset of each, then
    #     sz of each)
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
    # [num_bkv_slots, bkv_sz, num_kv_heads_x2 // kv_packing (+ 1), kv_packing,
    #     head_dim]
    bkv_x2_ref,
    # [2, actual_num_kv_heads, bq_rows, num_q_heads_per_kv_head // q_packing,
    #     q_packing, head_dim], bq_rows = bq_sz, or seqs_per_step in the DECODE ring
    bq_x2_ref,
    # [2, actual_num_kv_heads, bq_rows, num_q_heads_per_kv_head // q_packing,
    #     q_packing, head_dim]
    bo_x2_ref,
    sems,  # [4, num_bkv_slots]
    l_ref,  # [actual_num_kv_heads, bq_rows * num_q_heads_per_kv_head, 128],
    m_ref,  # [actual_num_kv_heads, bq_rows * num_q_heads_per_kv_head, 128],
    acc_ref,  # [actual_num_kv_heads, bq_rows * num_q_heads_per_kv_head, head_dim],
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
    num_bkv_slots: int = 2,
    seqs_per_step: int = 1,
    dense_out: bool = False,
    debug_mode: bool = False,
):
    # dense_out: o_hbm_ref is the DECODE output alone, token-major,
    # [max_num_tokens, num_q_heads * head_dim], and bo_x2_ref holds one step's two
    # rows of it per buffer, [2, 2, num_q_heads * head_dim].
    if not dense_out:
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
    bq_rows = bq_x2_ref.shape[2]
    # Pages, and v's packed sublane tile for the mask slice of a ladder chunk.
    ladder_align = math.lcm(page_size, 8 * kv_packing)
    # The DECODE ring holds one block per sequence, ring_positions steps of
    # seqs_per_step sequences, each computed as one ladder chunk.
    decode_ring = num_bkv_slots > 2
    ring_positions = num_bkv_slots // seqs_per_step
    assert not decode_ring or (
        static_q_len == 1
        and bkv_sz >= pages_per_seq * page_size
        and bkv_csz == bkv_sz
        and bkv_csz % ladder_align == 0
        and not skip_kv_mask
        and sliding_window is None
        and num_bkv_slots == ring_positions * seqs_per_step
        and ring_positions <= DECODE_KV_SLOTS
        and bq_rows == seqs_per_step
    )
    assert decode_ring or seqs_per_step == 1
    # A step's rows are one packed bf16 sublane: two sequences, two rows a word.
    assert not dense_out or (decode_ring and seqs_per_step == 2 and q_packing == 2)
    # store_dense_bo packs the bf16 output's bits as they are.
    assert not dense_out or (q_hbm_ref.dtype == acc_ref.dtype == jnp.bfloat16)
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
        k,  # [csz, head_dim], csz <= bkv_csz
        v,  # [csz, head_dim]
        l_ref,  # [actual_bq_csz * num_q_heads_per_kv_head, 128]
        m_ref,  # [actual_bq_csz * num_q_heads_per_kv_head, 128]
        *,
        processed_q_len,
        processed_kv_len,
        effective_kv_len,
        valid_kv_prefix=0,
    ):
        """`valid_kv_prefix`: the leading rows of v the caller knows are finite;
        only the rows past it need the invalid-kv mask on v (p is 0 on the
        invalid ones, so a finite v there adds nothing to p @ v)."""
        assert len(q.shape) == 2
        assert q.shape[0] % num_q_heads_per_kv_head == 0
        assert q.shape[1] == head_dim
        actual_bq_csz = q.shape[0] // num_q_heads_per_kv_head
        assert k.shape == v.shape
        assert k.shape[0] <= bkv_csz and k.shape[1] == head_dim
        assert 0 <= valid_kv_prefix <= k.shape[0]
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

        mask = None
        if use_causal_mask:
            assert not skip_kv_mask
            mask = mask_and(mask, q_span >= k_span)

        if not skip_kv_mask:
            mask = mask_and(mask, k_span < effective_kv_len_int)
        if not skip_kv_mask and valid_kv_prefix < k.shape[0]:
            v_tail = v[valid_kv_prefix:]
            v_span = (processed_kv_len + valid_kv_prefix).astype(
                int_ty
            ) + lax.broadcasted_iota(int_ty, v_tail.shape, 0)
            v_tail = jnp.where(v_span < effective_kv_len_int, v_tail, 0.0)
            v = (
                jnp.concatenate([v[:valid_kv_prefix], v_tail], axis=0)
                if valid_kv_prefix
                else v_tail
            )

        if sliding_window is not None:
            mask = mask_and(mask, q_span < k_span + sliding_window)

        if mask is not None:
            s = jnp.where(mask, s, cast(float, mask_value))

        s_rowmax = jnp.max(s, axis=1, keepdims=True)
        m_prev = m_ref[...]
        m_curr = jnp.maximum(m_prev, s_rowmax)
        m_ref[...] = m_curr
        p = jnp.exp(s - broadcast_minor(m_curr, s.shape))

        p_rowsum = jnp.sum(p, axis=1, keepdims=True, dtype=out_dtype)
        exp_m_diff = jnp.exp(m_prev - m_curr)
        l_prev = l_ref[...]
        l_ref[...] = exp_m_diff * l_prev + p_rowsum

        return p, v, exp_m_diff

    def flash_attention_step2_pv(
        p,  # [actual_bq_csz * num_q_heads_per_kv_head, csz]
        v,  # [csz, head_dim]
        exp_m_diff,  # [actual_bq_csz * num_q_heads_per_kv_head, 128]
        o_ref,  # [actual_bq_csz * num_q_heads_per_kv_head, head_dim]
    ):
        assert len(p.shape) == 2
        assert p.shape[0] % num_q_heads_per_kv_head == 0
        assert p.shape[1] <= bkv_csz
        actual_bq_csz = p.shape[0] // num_q_heads_per_kv_head
        assert v.shape == (p.shape[1], head_dim)
        assert exp_m_diff.shape == (actual_bq_csz * num_q_heads_per_kv_head, 128)
        assert o_ref.shape == (actual_bq_csz * num_q_heads_per_kv_head, head_dim)
        pv = jnp.matmul(p, v, preferred_element_type=jnp.float32).astype(out_dtype)
        if v_scale is not None:
            pv *= v_scale
        o_prev = o_ref[...]
        o_ref[...] = broadcast_minor(exp_m_diff, o_prev.shape) * o_prev + pv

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
        kv_len_start = bkv_idx * bkv_sz
        kv_p_start = bkv_idx * bkv_p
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

            # Fetch effective kv from kv cache: the whole pages at a static size,
            # from a loop over the pages in use (unrolled by `page_unroll` so the
            # copies pipeline), then the partial last page.
            num_full_pages = bkv_sz_frm_cache // page_size
            page_unroll = 4

            def copy_page(i):
                page_idx = page_indices_ref[page_indices_offset + i]
                _async_copy(
                    cache_hbm_ref.at[pl.ds(page_idx * page_size, page_size)],
                    vmem_ref.at[pl.ds(i * page_size, page_size)],
                    sem,
                    wait=False,
                )

            def copy_pages(start, num):
                for i in range(num):
                    copy_page(start + i)

            num_unrolled = num_full_pages // page_unroll * page_unroll
            pl.loop(0, num_unrolled, step=page_unroll)(
                functools.partial(copy_pages, num=page_unroll)
            )
            pl.loop(num_unrolled, num_full_pages)(functools.partial(copy_pages, num=1))
            # Zero-sized when the cached kv fills whole pages; the page index is
            # then clamped in bounds.
            tail_sz = bkv_sz_frm_cache - num_full_pages * page_size
            tail_idx = jnp.minimum(
                page_indices_offset + num_full_pages, num_page_indices - 1
            )
            _async_copy(
                cache_hbm_ref.at[
                    pl.ds(page_indices_ref[tail_idx] * page_size, tail_sz)
                ],
                vmem_ref.at[pl.ds(num_full_pages * page_size, tail_sz)],
                sem,
                wait=False,
            )
            debug_print("[RPA debug] num_full_pages={}", num_full_pages)

            new_kv_len_start = q_end - kv_left_frm_new
            debug_print("[RPA debug] new_kv_len_start={}", new_kv_len_start)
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
        bkv_id = offset // bkv_sz
        kv_p_start = offset // page_size
        kv_p_end = cdiv(offset + update_sz, page_size)
        ignore = offset % page_size
        p_ignore = kv_p_start - bkv_id * bkv_p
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
            _send_bo(old_seq_idx, old_bo_idx, bo_sem_idx, wait=True)

    def start_update_kv_cache(seq_idx, bkv_sem_idx, offset, update_sz):
        bkv_update_ids_ref[bkv_sem_idx] = seq_idx
        bkv_update_ids_ref[bkv_sem_idx + num_bkv_slots] = offset
        bkv_update_ids_ref[bkv_sem_idx + 2 * num_bkv_slots] = update_sz
        _update_kv_cache(seq_idx, bkv_sem_idx, offset, update_sz)

    def wait_update_kv_cache(bkv_sem_idx):
        update_sz = bkv_update_ids_ref[bkv_sem_idx + 2 * num_bkv_slots]

        @pl.when(update_sz > 0)
        def _():
            seq_idx = bkv_update_ids_ref[bkv_sem_idx]
            offset = bkv_update_ids_ref[bkv_sem_idx + num_bkv_slots]
            bkv_update_ids_ref[bkv_sem_idx + 2 * num_bkv_slots] = 0
            _update_kv_cache(seq_idx, bkv_sem_idx, offset, update_sz, wait=True)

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
            .reshape(bq_rows * num_q_heads_per_kv_head_per_packing, head_dim)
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

                processed_kv_len = bkv_idx * bkv_sz
                # Get next bkv ids.
                bkv_sem_idx = sem_ids_ref[1]
                next_seq_idx, _, next_bkv_idx, next_bkv_sem_idx = get_next_bkv_ids(
                    seq_idx, bq_idx, bkv_idx, bkv_sem_idx, num_bkv=end_bkv_idx
                )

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
                    effective_kv_len - bkv_idx * bkv_sz, bkv_sz
                )
                effective_bkv_sz = jnp.maximum(effective_bkv_sz, 0)

                # The pl.loop body over chunks of bkv_csz, or one ladder chunk
                # of csz at idx 0.
                def attention_loop(idx, csz=bkv_csz, valid_kv_prefix=0):
                    prev_lm_slice = None
                    prev_p = None
                    prev_v = None
                    prev_exp_m_diff = None
                    bkv_start = idx * csz

                    for bq_start in range(0, actual_bq_sz, actual_bq_csz):
                        for kv_head_idx in range(actual_num_kv_heads):
                            bk_c, bv_c = load_bkv(
                                bkv_sem_idx,
                                kv_head_idx,
                                bkv_start,
                                csz,
                            )
                            bq_c = load_bq(
                                bq_sem_idx, kv_head_idx, bq_start, actual_bq_csz
                            )

                            lm_slice_start = bq_start * num_q_heads_per_kv_head
                            lm_slice_size = actual_bq_csz * num_q_heads_per_kv_head
                            lm_slice = (
                                kv_head_idx,
                                pl.ds(lm_slice_start, lm_slice_size),
                            )

                            # FlashAttn is divided into
                            # `flash_attention_step1_qk_softmax` and
                            # `flash_attention_step2_pv` to pipeline the computation.
                            # `step2_pv` for the previous KV head, which depends on the
                            # softmax output, is overlapped with `step1_qk_softmax` for
                            # the current KV head, reducing overall wait times.
                            cur_p, cur_v, cur_exp_m_diff = (
                                flash_attention_step1_qk_softmax(
                                    bq_c,
                                    bk_c,
                                    bv_c,
                                    l_ref.at[*lm_slice],
                                    m_ref.at[*lm_slice],
                                    processed_q_len=processed_q_len + bq_start,
                                    processed_kv_len=processed_kv_len + bkv_start,
                                    effective_kv_len=effective_kv_len,
                                    valid_kv_prefix=valid_kv_prefix,
                                )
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

                if (
                    bkv_csz == bkv_sz
                    and bkv_csz % ladder_align == 0
                    and actual_bq_csz == actual_bq_sz
                    and not skip_kv_mask
                ):
                    # One chunk covers the block (DECODE's default): compute
                    # only the smallest ladder size that holds its valid keys,
                    # whose rows below the next smaller size are all valid.
                    ladder = get_kv_compute_ladder(
                        bkv_csz, ladder_align, actual_num_kv_heads
                    )
                    for lo, csz in zip((0, *ladder[:-1]), ladder):
                        pl.when(
                            jnp.logical_and(
                                effective_bkv_sz > lo, effective_bkv_sz <= csz
                            )
                        )(functools.partial(attention_loop, 0, csz, lo))
                else:
                    num_loops = cdiv(effective_bkv_sz, bkv_csz)
                    pl.loop(0, num_loops, unroll=False)(attention_loop)

            # Load acc and calculate final output.
            acc = acc_ref[...]
            l = broadcast_minor(l_ref[...], acc.shape)  # noqa
            out = (
                acc * pl.reciprocal(l, approx=True)
                if (l.dtype == jnp.float32 and out_dtype != jnp.float32)
                else lax.div(acc, l)
            ).astype(out_dtype)

            # Wait for previous bo to be fully sent before storing new bo.
            bo_sem_idx = sem_ids_ref[2]
            sem_ids_ref[2] = lax.select(bo_sem_idx == 0, 1, 0)
            wait_send_bo(bo_sem_idx)

            # Store output from acc to bo.
            out_ref = (
                bo_x2_ref.at[bo_sem_idx]
                .bitcast(jnp.int32)
                .reshape(
                    actual_num_kv_heads * bq_rows * num_q_heads_per_kv_head_per_packing,
                    head_dim,
                )
            )
            out = pltpu.bitcast(out, out_ref.dtype).reshape(out_ref.shape)
            strided_store(out_ref, 0, out_ref.shape[0], 1, out)

            # Send cur bo
            start_send_bo(seq_idx, bq_idx, bo_sem_idx)

    def _copy_rows_bq(row_start, num_rows, bq_sem_idx, *, wait=False):
        _async_copy(
            q_hbm_ref.at[:, pl.ds(row_start, num_rows)],
            bq_x2_ref.at[bq_sem_idx, :, pl.ds(0, num_rows)],
            sems.at[1, bq_sem_idx],
            wait,
        )

    def _copy_rows_bo(row_start, num_rows, bo_sem_idx, *, wait=False):
        _async_copy(
            bo_x2_ref.at[bo_sem_idx, :, pl.ds(0, num_rows)],
            o_hbm_ref.at[:, pl.ds(row_start, num_rows)],
            sems.at[2, bo_sem_idx],
            wait,
        )

    def _copy_dense_bo(row_start, bo_sem_idx, *, wait=False):
        # row_start is even (the ring starts at sequence 0, two one-token
        # sequences per step), so the two rows are one packed bf16 sublane.
        _async_copy(
            bo_x2_ref.at[bo_sem_idx],
            o_hbm_ref.at[pl.ds(pl.multiple_of(row_start, 2), 2)],
            sems.at[2, bo_sem_idx],
            wait,
        )

    def wait_send_rows_bo(bo_sem_idx):
        old_row_start = bo_ids_ref[bo_sem_idx]

        @pl.when(old_row_start >= 0)
        def _():
            if dense_out:
                _copy_dense_bo(old_row_start, bo_sem_idx, wait=True)
            else:
                _copy_rows_bo(
                    old_row_start, bo_ids_ref[bo_sem_idx + 2], bo_sem_idx, wait=True
                )

    def store_dense_bo(out, num_rows, bo_sem_idx):
        """Stores a step's rows, `out` [num_kv_heads, 2 * nq, head_dim] bf16 (row
        r * nq + h for sequence r, q head h), as one packed sublane per head:
        sequence 0 in the low and 1 in the high half of each 32-bit word, as bf16
        packs a pair of rows. The second row of a step with one sequence is zero."""
        nq = num_q_heads_per_kv_head
        # A bf16 value's bits are the high half of its (exact) f32 widening.
        bits = pltpu.bitcast(out.astype(jnp.float32), jnp.uint32)
        bo_ref = bo_x2_ref.at[bo_sem_idx].bitcast(jnp.uint32)
        for kv_head_idx in range(actual_num_kv_heads):
            low = bits[kv_head_idx, :nq] >> 16
            high = bits[kv_head_idx, nq:] & jnp.uint32(0xFFFF0000)
            rows_packed = low | jnp.where(num_rows > 1, high, jnp.uint32(0))
            for h in range(nq):
                bo_ref[:, pl.ds((kv_head_idx * nq + h) * head_dim, head_dim)] = (
                    rows_packed[h : h + 1]
                )

    def wait_clear_dense_out():
        if dense_out and not debug_mode:
            _clear_dense_out_rows(
                cdiv(num_seqs, seqs_per_step),
                o_hbm_ref,
                bo_x2_ref.at[1],
                sems,
                wait=True,
            )

    def ladder_end(kv_len):
        """End of the smallest DECODE ladder chunk that holds `kv_len` keys."""
        ladder = get_kv_compute_ladder(bkv_csz, ladder_align, actual_num_kv_heads)
        end = jnp.int32(ladder[-1])
        for csz in reversed(ladder[:-1]):
            end = jnp.where(kv_len <= csz, csz, end)
        return end

    # Ladder chunks end on multiples of ladder_align, itself of the u32 tile.
    zero_chunk = math.gcd(_DECODE_ZERO_ROWS, ladder_align)

    def zero_slot_rows(slot, start, end):
        """Zeroes rows [start, end) of a DECODE KV slot; both multiples of
        zero_chunk. See decode_ring_prologue for why."""
        rows = (
            bkv_x2_ref.bitcast(jnp.uint32)
            .at[slot]
            .reshape(bkv_sz * bkv_stride, head_dim)
        )

        @pl.loop(start, end, step=zero_chunk)
        def _(i):
            at = pl.ds(
                pl.multiple_of(i * bkv_stride, zero_chunk), zero_chunk * bkv_stride
            )
            rows[at] = jnp.zeros((zero_chunk * bkv_stride, head_dim), jnp.uint32)

    def process_decode_ring():
        """One step of the DECODE ring: the next `seqs_per_step` sequences, each one
        q row and one KV block, their attention chains in one basic block. Step s
        computes from slots of ring position s % ring_positions and prefetches the
        KV of step s + ring_positions - 1."""
        num_rows = jnp.minimum(end_seq_idx - seq_idx, seqs_per_step)
        step_idx = (seq_idx - start_seq_idx) // seqs_per_step
        slot_start = step_idx % ring_positions * seqs_per_step
        bq_sem_idx = step_idx % 2
        # A DECODE sequence has one q token, so the step's q rows are contiguous.
        row_start = cu_q_lens_ref[seq_idx]

        next_seq_idx = seq_idx + seqs_per_step

        @pl.when(next_seq_idx < end_seq_idx)
        def prefetch_next_bq():
            _copy_rows_bq(
                cu_q_lens_ref[next_seq_idx],
                jnp.minimum(end_seq_idx - next_seq_idx, seqs_per_step),
                1 - bq_sem_idx,
            )

        ahead_seq_idx = seq_idx + (ring_positions - 1) * seqs_per_step
        ahead_slot_start = (
            (step_idx + ring_positions - 1) % ring_positions * seqs_per_step
        )
        for r in range(seqs_per_step):

            @pl.when(ahead_seq_idx + r < end_seq_idx)
            def prefetch_ahead_bkv(*, r=r):
                start_fetch_bkv(ahead_seq_idx + r, 0, ahead_slot_start + r)

        _copy_rows_bq(row_start, num_rows, bq_sem_idx, wait=True)
        for r in range(seqs_per_step):

            @pl.when(r < num_rows)
            def wait_cur_bkv(*, r=r):
                offset, update_sz = wait_fetch_bkv(seq_idx + r, 0, slot_start + r)

                @pl.when(update_sz > 0)
                def update_cur_bkv_to_cache():
                    start_update_kv_cache(
                        seq_idx + r, slot_start + r, offset, update_sz
                    )

        if debug_mode:
            # Skip flash attention if debug mode is enabled.
            return

        l_ref[...] = jnp.full_like(l_ref, 0.0)
        m_ref[...] = jnp.full_like(m_ref, -jnp.inf)
        acc_ref[...] = jnp.full_like(acc_ref, 0.0)

        def attention(kv_lens, csz, valid_kv_prefix):
            pending_pv = []
            for r, kv_len in enumerate(kv_lens):
                for kv_head_idx in range(actual_num_kv_heads):
                    bk_c, bv_c = load_bkv(slot_start + r, kv_head_idx, 0, csz)
                    bq_c = load_bq(bq_sem_idx, kv_head_idx, r, 1)
                    lm_slice = (
                        kv_head_idx,
                        pl.ds(r * num_q_heads_per_kv_head, num_q_heads_per_kv_head),
                    )
                    p, v, exp_m_diff = flash_attention_step1_qk_softmax(
                        bq_c,
                        bk_c,
                        bv_c,
                        l_ref.at[*lm_slice],
                        m_ref.at[*lm_slice],
                        processed_q_len=kv_len - 1,
                        processed_kv_len=jnp.int32(0),
                        effective_kv_len=kv_len,
                        valid_kv_prefix=valid_kv_prefix,
                    )
                    pending_pv.append((p, v, exp_m_diff, acc_ref.at[*lm_slice]))
            for args in pending_pv:
                flash_attention_step2_pv(*args)

        # The step's sequences share the smallest ladder chunk that holds the
        # longest of them. Every slot row up to that chunk's end is finite (see
        # decode_ring_prologue), so v needs no mask: p is 0 past each sequence.
        ladder = get_kv_compute_ladder(bkv_csz, ladder_align, actual_num_kv_heads)
        for n in range(1, seqs_per_step + 1):

            @pl.when(num_rows == n)
            def compute_rows(*, n=n):
                kv_lens = [kv_lens_ref[seq_idx + r] for r in range(n)]
                max_kv_len = functools.reduce(jnp.maximum, kv_lens)
                for lo, csz in zip((0, *ladder[:-1]), ladder):
                    pl.when(jnp.logical_and(max_kv_len > lo, max_kv_len <= csz))(
                        functools.partial(attention, kv_lens, csz, csz)
                    )

        acc = acc_ref[...]
        l = broadcast_minor(l_ref[...], acc.shape)  # noqa
        out = (
            acc * pl.reciprocal(l, approx=True)
            if (l.dtype == jnp.float32 and out_dtype != jnp.float32)
            else lax.div(acc, l)
        ).astype(out_dtype)

        bo_sem_idx = step_idx % 2
        wait_send_rows_bo(bo_sem_idx)
        if dense_out:
            # The second step's output buffer is the source of the zeros the
            # prologue sent.
            pl.when(step_idx == 1)(wait_clear_dense_out)
            store_dense_bo(out, num_rows, bo_sem_idx)
            bo_ids_ref[bo_sem_idx] = row_start
            _copy_dense_bo(row_start, bo_sem_idx)
            return
        out_ref = (
            bo_x2_ref.at[bo_sem_idx]
            .bitcast(jnp.int32)
            .reshape(
                actual_num_kv_heads * bq_rows * num_q_heads_per_kv_head_per_packing,
                head_dim,
            )
        )
        out = pltpu.bitcast(out, out_ref.dtype).reshape(out_ref.shape)
        strided_store(out_ref, 0, out_ref.shape[0], 1, out)
        bo_ids_ref[bo_sem_idx] = row_start
        bo_ids_ref[bo_sem_idx + 2] = num_rows
        _copy_rows_bo(row_start, num_rows, bo_sem_idx)

    ### ------- Kernel start ------- ###

    if decode_ring:

        @pl.when(seq_idx == start_seq_idx)
        def decode_ring_prologue():
            _copy_rows_bq(
                cu_q_lens_ref[start_seq_idx],
                jnp.minimum(num_seqs, seqs_per_step),
                0,
            )
            # Every step's ladder chunk ends by the call's longest sequence's.
            call_end = ladder_end(
                lax.fori_loop(
                    start_seq_idx,
                    end_seq_idx,
                    lambda i, m: jnp.maximum(m, kv_lens_ref[i]),
                    jnp.int32(0),
                )
            )

            # Each slot's rows from its first sequence's last partial chunk to
            # call_end are zeroed: rows past a sequence then hold zeros or an
            # earlier sequence's KV, never VMEM garbage that could be inf or nan,
            # so the attention leaves them out by its mask on s alone (p = 0)
            # instead of masking v too. The chunk the fetch shares is zeroed
            # before the fetch is issued, the rest under the fetches.
            def first_zero_row(slot):
                return kv_lens_ref[start_seq_idx + slot] // zero_chunk * zero_chunk

            # All ring positions but one in flight before the first step (the
            # last position's fetches are issued in step 0).
            for slot in range(num_bkv_slots):

                @pl.when(start_seq_idx + slot < end_seq_idx)
                def _(*, slot=slot):
                    first = first_zero_row(slot)
                    zero_slot_rows(
                        slot, first, jnp.minimum(first + zero_chunk, call_end)
                    )
                    if slot < num_bkv_slots - seqs_per_step:
                        start_fetch_bkv(
                            seq_idx=start_seq_idx + slot, bkv_idx=0, bkv_sem_idx=slot
                        )

            for slot in range(num_bkv_slots):

                @pl.when(start_seq_idx + slot < end_seq_idx)
                def _(*, slot=slot):
                    zero_slot_rows(slot, first_zero_row(slot) + zero_chunk, call_end)

            if dense_out and not debug_mode:
                # Under the wait for the first step's KV; disjoint from the
                # ring's rows.
                _clear_dense_out_rows(
                    cdiv(num_seqs, seqs_per_step),
                    o_hbm_ref,
                    bo_x2_ref.at[1],
                    sems,
                    wait=False,
                )

        process_decode_ring()

        @pl.when(seq_idx + seqs_per_step >= end_seq_idx)
        def decode_ring_epilogue():
            pl.when(num_seqs <= seqs_per_step)(wait_clear_dense_out)
            for i in range(2):
                wait_send_rows_bo(bo_sem_idx=i)
            for i in range(num_bkv_slots):
                wait_update_kv_cache(bkv_sem_idx=i)

        return

    @pl.when(seq_idx == start_seq_idx)
    def prologue():
        start_fetch_bq(seq_idx=start_seq_idx, bq_idx=0, bq_sem_idx=0)
        start_fetch_bkv(
            seq_idx=start_seq_idx, bkv_idx=cur_seq_start_bkv_idx, bkv_sem_idx=0
        )

    @pl.when(jnp.logical_and(start_seq_idx <= seq_idx, seq_idx < end_seq_idx))
    def pipeline():
        process(static_q_len=static_q_len)

    @pl.when(seq_idx == end_seq_idx - 1)
    def epilogue():
        for i in range(2):
            wait_send_bo(bo_sem_idx=i)
        for i in range(num_bkv_slots):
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
                bkv_sz = min(min_bkv_sz_to_peak, max_kv)
                bq_csz = 1
                bkv_csz = min(min_bkv_sz_to_peak, max_kv)
            else:
                # q rows (tokens x q heads per KV head) per fetched q block. One
                # KV head of 12 (padded to 16) q heads of head_dim 128 per device
                # (Mistral-Medium-3.5 at TP8) ran its MIXED calls of 8192 tokens,
                # and of each 2048-token sequence-parallel chunk, fastest at 4x
                # the rows (bq 128 -> 512); other geometries are unmeasured and
                # keep 2048.
                measured_geometry = (
                    actual_num_kv_heads == 1
                    and num_q_heads_per_kv_head == 16
                    and head_dim == 128
                )
                big_mixed = case == RpaCase.MIXED and max_q >= 2048
                bq_rows = 8192 if measured_geometry and big_mixed else 2048
                bq_sz = min(bq_rows // num_q_heads_per_kv_head, max_q // 2)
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

    small_call = (
        q.size * q.dtype.itemsize + kv.size * kv.dtype.itemsize
        <= RPA_SMALL_CALL_MAX_BYTES
    )
    # A small call's new kv rows (16 KiB at 32 tokens for 1 KV head of 128) stay
    # in VMEM, where XLA builds them, instead of making a round trip through HBM
    # before the kernel copies them into its KV buffer.
    kv_space = pltpu.VMEM if small_call and tpu_version >= 7 else pltpu.HBM

    # (bq_sem_idx, bkv_sem_idx, bo_sem_idx)
    init_sem_ids = jnp.zeros((3,), jnp.int32)
    # (bo_sem_0_seq_idx, bo_sem_1_seq_idx, bo_sem_0_bo_idx, bo_sem_1_bo_idx)
    init_bo_ids = jnp.full((4,), -1, jnp.int32)
    # Per bkv slot: (seq_idx, offset, size) of its kv cache update in flight, as
    # three rows of num_bkv_slots; sized for the most slots any case uses.
    init_bkv_update_ids = jnp.full(
        (3 * DECODE_KV_SLOTS * DECODE_SEQS_PER_STEP,), -1, jnp.int32
    )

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
            )
        return {
            "bq_sz": block_sizes[0],
            "bkv_sz": block_sizes[1],
            "bq_csz": block_sizes[2],
            "bkv_csz": block_sizes[3],
        }

    bkv_stride = num_kv_heads_x2_per_kv_packing
    if has_bank_conflicts(bkv_stride):
        bkv_stride += 1

    def get_kv_slots(case, bq_sz, bkv_sz, bkv_csz):
        """(num_bkv_slots, seqs_per_step, bq_rows) of a call."""
        bkv_slot_shape = (bkv_sz, bkv_stride, *kv_cache.shape[3:])
        bkv_slot_bytes = math.prod(bkv_slot_shape) * kv_cache.dtype.itemsize
        # A DECODE block holds a whole sequence, so its fetch can be issued
        # up to DECODE_KV_SLOTS - 1 steps ahead of its compute, and a step can compute
        # several sequences. The ring takes at most half the VMEM limit, what the
        # double buffer can already take at its largest default block
        # (min_bkv_sz_to_peak: 2 x 16 MiB of 64 MiB), so the rest of the scratch
        # keeps the room it has today.
        if (
            case == RpaCase.DECODE
            and bkv_sz >= pages_per_seq * page_size
            and bkv_csz == bkv_sz
            and bkv_csz % math.lcm(page_size, 8 * get_dtype_packing(kv_cache.dtype))
            == 0
            and not skip_kv_mask
            and sliding_window is None
        ):
            # Two sequences per step take a larger kernel. In a program that
            # shares one code function across layers, its code overlay is
            # reloaded at every layer's call, which costs more than the pair
            # saves on an 88-layer model; so pair only in programs compiled
            # without shared code functions (TPU_NO_CODE_FUNCTIONS_MAX_TOKENS).
            pair = max_num_tokens <= envs.TPU_NO_CODE_FUNCTIONS_MAX_TOKENS
            for n in (DECODE_SEQS_PER_STEP, 1) if pair else (1,):
                for positions in (DECODE_KV_SLOTS, DECODE_KV_SLOTS - 1):
                    if positions * n * bkv_slot_bytes <= vmem_limit_bytes // 2:
                        return positions * n, n, n
        return 2, 1, bq_sz

    # A small call whose DECODE ring computes two sequences per step (as many as
    # bf16 packs rows in a word; DECODE_SEQS_PER_STEP) writes the DECODE output
    # token-major, [max_num_tokens, num_q_heads * head_dim], to an output of its
    # own: the o_proj reads it as it is, with no relayout, and q stays in VMEM,
    # where XLA builds it, with no HBM write. The other cases still alias q;
    # their rows are merged in only when they have any.
    d_block_kwargs = _prepare_block_sizes(d_block_sizes, RpaCase.DECODE)
    dense_out = (
        small_call
        and tpu_version >= 7
        and chunk_prefill_size is None
        and q.dtype == out_dtype == jnp.bfloat16
        and max_num_tokens % 2 == 0
        and num_q_heads_per_kv_head == actual_num_q_heads_per_kv_head
        and head_dim == actual_head_dim
        and get_kv_slots(
            RpaCase.DECODE,
            d_block_kwargs["bq_sz"],
            d_block_kwargs["bkv_sz"],
            d_block_kwargs["bkv_csz"],
        )[1]
        == 2
    )
    dense_out_shape = (max_num_tokens, actual_num_q_heads * head_dim)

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
        call_dense_out = dense_out and case == RpaCase.DECODE
        q_space = pltpu.VMEM if call_dense_out else pltpu.HBM
        in_specs = [
            pl.BlockSpec(memory_space=q_space),
            pl.BlockSpec(memory_space=kv_space),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ]

        out_specs = [
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ]
        if call_dense_out:
            out_specs.append(pl.BlockSpec(memory_space=q_space))

        bkv_slot_shape = (bkv_sz, bkv_stride, *kv_cache.shape[3:])
        num_bkv_slots, seqs_per_step, bq_rows = get_kv_slots(
            case, bq_sz, bkv_sz, bkv_csz
        )
        bkv_double_buf = pltpu.VMEM((num_bkv_slots, *bkv_slot_shape), kv_cache.dtype)

        bq_double_buf = pltpu.VMEM(
            (2, actual_num_kv_heads, bq_rows, *q.shape[2:]),
            q.dtype,
        )

        bo_double_buf = (
            pltpu.VMEM((2, 2, dense_out_shape[1]), q.dtype)
            if call_dense_out
            else bq_double_buf
        )

        l_scratch = pltpu.VMEM(
            (actual_num_kv_heads, bq_rows * num_q_heads_per_kv_head, 128),
            out_dtype,
        )
        m_scratch = l_scratch

        acc_scratch = pltpu.VMEM(
            (actual_num_kv_heads, bq_rows * num_q_heads_per_kv_head, head_dim),
            out_dtype,
        )

        scratch_shapes = [
            bkv_double_buf,  # (bkv_x2_ref) Slots for kv blocks.
            bq_double_buf,  # (bq_x2_ref) Double buffering for q block.
            bo_double_buf,  # (bo_x2_ref) Double buffering for output block.
            # Semaphores for the bkv slots, double buffering of bq and bo, and
            # bkv_update per bkv slot.
            pltpu.SemaphoreType.DMA((4, num_bkv_slots)),
            # Intermediate buffers per kv head for flash attention.
            l_scratch,
            m_scratch,
            acc_scratch,
        ]

        # The limit passed in sizes the DECODE ring above; a small call reserves
        # only what it uses (RPA_SMALL_CALL_MAX_BYTES).
        call_vmem_limit_bytes = vmem_limit_bytes
        if small_call:
            scratch_vmem_bytes = sum(
                math.prod(buf.shape) * jnp.dtype(buf.dtype).itemsize
                for buf in scratch_shapes
                if buf is not scratch_shapes[3]  # the DMA semaphores
            )
            call_vmem_limit_bytes = min(
                vmem_limit_bytes, scratch_vmem_bytes + RPA_VMEM_HEADROOM_BYTES
            )

        scalar_prefetches = (
            kv_lens,
            # TODO(jevinjiang): can we use ragged page_indices to save some smem?
            page_indices,
            cu_q_lens,
            distribution,
            init_sem_ids,
            init_bo_ids,
            init_bkv_update_ids,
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
                num_bkv_slots=num_bkv_slots,
                seqs_per_step=seqs_per_step,
                dense_out=call_dense_out,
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
                vmem_limit_bytes=call_vmem_limit_bytes,
                # Paged attention invokes multiple small DMAs for each pages
                # instead of a single large DMA. Therefore, the overhead of bounds
                # checking becomes too significant so we disable it.
                disable_bounds_checks=disable_bounds_checks,
                # Only set to true if you gurantee there is no race condition.
                disable_semaphore_checks=disable_semaphore_checks,
            ),
            out_shape=[
                pltpu.HBM(
                    shape=dense_out_shape if call_dense_out else q.shape,
                    dtype=q.dtype,
                ),
                pltpu.HBM(shape=kv_cache.shape, dtype=kv_cache.dtype),
            ]
            + ([q_space(shape=q.shape, dtype=q.dtype)] if call_dense_out else [])
            if tpu_version >= 7
            else [
                jax.ShapeDtypeStruct(shape=q.shape, dtype=q.dtype),
                jax.ShapeDtypeStruct(shape=kv_cache.shape, dtype=kv_cache.dtype),
            ],
            input_output_aliases={7: 2, 9: 1} if call_dense_out else {7: 0, 9: 1},
            name=scope_name,
        )

        if tpu_version >= 7:
            # jit to color the memory since the q, kv are just preprocessed.
            @jax.jit
            def run(scalar_prefetches, q, kv, kv_cache):
                return kernel(
                    *scalar_prefetches,
                    pltpu.with_memory_space_constraint(q, q_space),
                    pltpu.with_memory_space_constraint(kv, kv_space),
                    pltpu.with_memory_space_constraint(kv_cache, pltpu.HBM),
                )
        else:
            # TODO: v6 has issues with pinning aliased memory.
            def run(scalar_prefetches, q, kv, kv_cache):
                return kernel(*scalar_prefetches, q, kv, kv_cache)

        return run(scalar_prefetches, q, kv, kv_cache)

    mixed_start, mixed_end = RpaCase.MIXED.get_range(distribution)
    run_mixed = functools.partial(
        run_rpa_kernel,
        **_prepare_block_sizes(m_block_sizes, RpaCase.MIXED),
        static_q_len=None,
        case=RpaCase.MIXED,
    )
    if dense_out:
        o, kv_cache, q = run_rpa_kernel(
            q, kv_cache, **d_block_kwargs, static_q_len=1, case=RpaCase.DECODE
        )

        def merge_mixed(o, q, kv_cache):
            q, kv_cache = run_mixed(q, kv_cache)
            q = q.swapaxes(0, 1).reshape(dense_out_shape)
            # The MIXED rows; the DECODE rows are o's, the padding rows its zeros.
            token = lax.broadcasted_iota(jnp.int32, dense_out_shape, 0)
            is_mixed = jnp.logical_and(
                token >= distribution[0], token < cu_q_lens[distribution[2]]
            )
            return jnp.where(is_mixed, q, o), kv_cache

        o, kv_cache = lax.cond(
            mixed_end > mixed_start,
            merge_mixed,
            lambda o, q, kv_cache: (o, kv_cache),
            o,
            q,
            kv_cache,
        )
        return o.reshape(max_num_tokens, actual_num_q_heads, head_dim), kv_cache

    # Decode-only
    q, kv_cache = run_rpa_kernel(
        q, kv_cache, **d_block_kwargs, static_q_len=1, case=RpaCase.DECODE
    )
    if chunk_prefill_size is not None:
        # Prefill-only
        q, kv_cache = run_rpa_kernel(
            q,
            kv_cache,
            **_prepare_block_sizes(p_block_sizes, RpaCase.PREFILL),
            static_q_len=chunk_prefill_size,
            case=RpaCase.PREFILL,
        )
    # Mixed. A batch without mixed sequences (every decode-only step) skips the
    # call, which would only launch and load its scalar prefetches.
    q, kv_cache = lax.cond(
        mixed_end > mixed_start,
        run_mixed,
        lambda q, kv_cache: (q, kv_cache),
        q,
        kv_cache,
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
