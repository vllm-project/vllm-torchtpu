# Copyright 2025 Google LLC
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
"""Flash Attention TPU kernel."""

from __future__ import annotations

import dataclasses
import functools
import math
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.flash_attention.tuned_params import (
    get_tuned_params,
    make_tuning_key,
)
from vllm_torchtpu.utils import align_to

DEFAULT_MASK_VALUE = -0.7 * float(jnp.finfo(jnp.dtype("float32")).max)
NUM_LANES = 128
NUM_SUBLANES = 8


class SegmentIds(NamedTuple):
    """SegmentIds for Q and KV sequences.

    SegmentIds are used to generate segment mask, which prevents attention between
    different segments in the input sequence. Each array is a list of ids
    (integers).
    Only the token with the same id can attend to each other.

    Attributes:
      q: segment ids along the Q sequence.
      kv: segment ids along the KV sequence.
    """

    q: jax.Array  # [batch_size, q_seq_len]
    kv: jax.Array  # [batch_size, kv_seq_len]


@dataclasses.dataclass(frozen=True)
class BlockSizes:
    """Tile sizes parameterizing FlashAttention kernels.

    Those parameters have negligible effect on numerics, but affect performance
    greatly.
    """

    block_q: int
    block_k_major: int
    block_k: int
    block_b: int

    def __post_init__(self):
        def verify_major_minor(prefix, suffix, major, minor):
            if minor > major:
                raise ValueError(
                    f"{prefix}{suffix}={minor} should be smaller than"
                    f" {prefix}_major{suffix}={major}"
                )
            if major % minor != 0:
                raise ValueError(
                    f"{prefix}{suffix}={minor} should divide"
                    f" {prefix}_major{suffix}={major}"
                )

        verify_major_minor("block_k", "", self.block_k_major, self.block_k)

    @classmethod
    def get_default(cls, batch_size, num_heads, q_seq_len, kv_len, d_model):
        # TODO(apaszke,sharadmv): Select better parameters based on a heuristic.
        del batch_size, num_heads, q_seq_len, kv_len, d_model  # Unused.
        return BlockSizes(
            block_q=128,
            block_k_major=128,
            block_k=128,
            block_b=1,
        )


def calculate_vmem_usage_bytes(
    block_sizes: BlockSizes,
    q_dtype,
    kv_dtype,
    head_dim: int,
    kv_seq_len: int,
    ab=None,
    segment_ids=None,
) -> int:
    """Estimate VMEM needed by the whole-KV single-step kernel."""
    tpu_info = pltpu.get_tpu_info()
    num_lanes = tpu_info.num_lanes
    num_sublanes = tpu_info.num_sublanes
    aligned_head_dim = align_to(head_dim, num_lanes)

    q_elements = block_sizes.block_b * block_sizes.block_q * aligned_head_dim
    kv_elements = block_sizes.block_b * kv_seq_len * aligned_head_dim
    logits_elements = block_sizes.block_q * kv_seq_len

    q_and_output = q_elements * jnp.dtype(q_dtype).itemsize * 2
    k_and_v = kv_elements * jnp.dtype(kv_dtype).itemsize * 2
    logits_and_probs = logits_elements * jnp.dtype(jnp.float32).itemsize * 2

    attention_bias = 0
    if ab is not None:
        attention_bias = (
            block_sizes.block_b
            * block_sizes.block_q
            * kv_seq_len
            * jnp.dtype(ab.dtype).itemsize
        )

    segments = 0
    if segment_ids is not None:
        segment_bytes = jnp.dtype(jnp.int32).itemsize
        segments = (
            block_sizes.block_b * block_sizes.block_q * num_lanes * segment_bytes
            + block_sizes.block_b * num_sublanes * kv_seq_len * segment_bytes
        )

    return q_and_output + k_and_v + logits_and_probs + attention_bias + segments


@functools.partial(
    jax.jit,
    static_argnames=[
        "causal",
        "sm_scale",
        "block_sizes",
        "vmem_limit_bytes",
        "debug",
    ],
)
def flash_attention(
    q,  # [batch_size, num_heads, q_seq_len, d_model]
    k,  # [batch_size, num_heads, kv_seq_len, d_model]
    v,  # [batch_size, num_heads, kv_seq_len, d_model]
    ab=None,  # [batch_size, num_heads, q_seq_len, kv_seq_len]
    segment_ids=None,  # q of [batch_size, q_seq_len] and kv of [batch_size, kv_seq_len]
    *,
    causal: bool = False,
    sm_scale: float = 1.0,
    block_sizes: BlockSizes | None = None,
    vmem_limit_bytes: int | None,
    debug: bool = False,
):
    batch_size, num_heads, q_seq_len, d_model = q.shape
    batch_size_k, num_heads_k, kv_seq_len, d_model_k = k.shape
    batch_size_v, num_heads_v, kv_seq_len_v, d_model_v = v.shape
    if batch_size != batch_size_k or batch_size != batch_size_v:
        raise ValueError(
            f"Batch size mismatch: got {batch_size}, {batch_size_k} and"
            f" {batch_size_v} (for q, k, v respectively)"
        )
    if num_heads != num_heads_k or num_heads != num_heads_v:
        raise ValueError(
            f"Head count mismatch: got {num_heads}, {num_heads_k},"
            f" {num_heads_v} (for q, k, v respectively)"
        )
    if d_model != d_model_k:
        raise ValueError(
            f"Model dimension mismatch: got {d_model} and {d_model_k} (for q and k"
            " respectively)"
        )
    if d_model != d_model_v:
        raise NotImplementedError(
            "V model dimension unequal to KV model dimension unsupported"
        )
    if kv_seq_len != kv_seq_len_v:
        raise ValueError(
            f"KV sequence length mismatch: got {kv_seq_len} and {kv_seq_len_v}"
        )
    if ab is not None:
        if ab.shape != (batch_size, num_heads, q_seq_len, kv_seq_len):
            raise ValueError(
                f"Attention bias shape mismatch: expected ({batch_size=},"
                f" {num_heads=}, {q_seq_len=}, {kv_seq_len=}), got {ab.shape}"
            )
    if segment_ids is not None:
        if segment_ids.q.shape != (batch_size, q_seq_len):
            raise ValueError(
                f"Q segment ids shape mismatch: expected ({batch_size=},"
                f" {q_seq_len=},), got {segment_ids.q.shape}"
            )
        if segment_ids.kv.shape != (batch_size, kv_seq_len):
            raise ValueError(
                f"KV segment ids shape mismatch: expected ({batch_size=},"
                f" {kv_seq_len=},), got {segment_ids.kv.shape}"
            )
    if not _use_cosmos_tuned_vision_walk(
        q, k, v, ab, segment_ids, causal, block_sizes, vmem_limit_bytes
    ):
        if _k02_sparse_path_ok(q, k, ab, segment_ids, causal, block_sizes):
            assert segment_ids is not None
            return sparse_segment_flash_attention(
                q,
                k,
                v,
                segment_ids.q,
                segment_ids.kv,
                vmem_limit_bytes=(
                    vmem_limit_bytes
                    if vmem_limit_bytes is not None
                    else _SPARSE_VMEM_LIMIT_BYTES
                ),
                sm_scale=sm_scale,
            )
        if _can_use_k03_opt_kernel(q, k, ab, block_sizes):
            return _flash_attention_k03_opt_impl(
                q,
                k,
                v,
                segment_ids,
                causal,
                sm_scale,
                vmem_limit_bytes,
                debug,
            )
    if block_sizes is None:
        tuning_key = make_tuning_key(
            q,
            k,
            v,
            causal=causal,
            has_segment_ids=segment_ids is not None,
            has_attention_bias=ab is not None,
            vmem_limit_bytes=vmem_limit_bytes,
        )
        tuned_params = get_tuned_params(tuning_key)
        if tuned_params is None:
            block_sizes = BlockSizes.get_default(
                batch_size, num_heads, q_seq_len, kv_seq_len, d_model
            )
            estimated_vmem = calculate_vmem_usage_bytes(
                block_sizes, q.dtype, k.dtype, d_model, kv_seq_len, ab, segment_ids
            )
            vmem_limit = (
                pltpu.get_tpu_info().vmem_capacity_bytes
                if vmem_limit_bytes is None
                else vmem_limit_bytes
            )
            if estimated_vmem <= vmem_limit * 0.9:
                block_sizes = BlockSizes(
                    block_q=block_sizes.block_q,
                    block_b=block_sizes.block_b,
                    block_k_major=kv_seq_len,
                    block_k=kv_seq_len,
                )
        else:
            block_sizes = BlockSizes(
                block_q=tuned_params.block_q,
                block_k_major=tuned_params.block_k_major,
                block_k=tuned_params.block_k,
                block_b=tuned_params.block_b,
            )
    return _flash_attention(
        q,
        k,
        v,
        ab,
        segment_ids,
        False,
        causal,
        sm_scale,
        block_sizes,
        vmem_limit_bytes,
        debug,
    )


def _flash_attention(
    q,
    k,
    v,
    ab,
    segment_ids,
    save_residuals,
    causal,
    sm_scale,
    block_sizes,
    vmem_limit_bytes,
    debug,
):
    return _flash_attention_impl(
        q,
        k,
        v,
        ab,
        segment_ids,
        save_residuals,
        causal,
        sm_scale,
        block_sizes.block_b,
        block_sizes.block_q,
        block_sizes.block_k_major,
        block_sizes.block_k,
        vmem_limit_bytes,
        debug,
    )


MIN_BLOCK_SIZE = 128
_ROW_GROUP = 1024
# Windows are covered by block_k chunks, then by chunks of this size: at
# block_k 2048 rounding a window up to block_k wastes 1024 columns on average
# (packed 32768 row, block_q 2048: 1.92 -> 1.84 ms; 256 and 1024 are within
# 0.04 ms of it).
_TAIL_BLOCK_K = 512
TRANS_B_DIM_NUMBERS = (((1,), (1,)), ((), ()))


def below_or_on_diag(r, r_blk_size, c, c_blk_size):
    # A block is considered below or on diagonal as long as the bottom left
    # corner of the block is below or on diagonal.
    return ((r + 1) * r_blk_size - 1) > (c * c_blk_size)


def _flash_attention_kernel(*refs, kv_windows: bool, **kwargs):
    # With segment ids, the scalar-prefetched kv windows of every q block's
    # row groups come first.
    kv_windows_ref = None
    if kv_windows:
        kv_windows_ref, *refs = refs
    q_tile_ref, *args = refs
    block_b = q_tile_ref.shape[0]
    # If we're not going to tile the softmax, then we can avoid a bunch of VPU ops.
    if kwargs["block_k"] == kwargs["kv_seq_len"]:
        kernel = _flash_attention_kernel_single_batch_single_step
    else:
        kernel = functools.partial(
            _flash_attention_kernel_single_batch,
            kv_windows_ref=kv_windows_ref,
        )
    for batch_idx in range(block_b):
        kernel((batch_idx, 0), q_tile_ref, *args, **kwargs)


def _flash_attention_kernel_single_batch(
    batch_idx: tuple[int, ...],
    q_tile_ref,
    k_tile_ref,
    v_tile_ref,
    ab_tile_ref,
    q_segment_ids_tile_ref,
    kv_segment_ids_tile_ref,  # Input arrays
    o_tile_ref,  # Output arrays
    l_ref,
    m_ref,
    m_scratch_ref,
    l_scratch_ref,
    acc_scratch_ref,
    *,
    causal,
    sm_scale,
    block_k,
    kv_seq_len,
    mask_value,
    kv_windows_ref=None,
):
    block_k_major = k_tile_ref.shape[2]
    block_q = q_tile_ref.shape[2]
    head_dim = q_tile_ref.shape[-1]

    kv_seq_idx = pl.program_id(3)

    @pl.when(kv_seq_idx == 0)
    def start_new_sequence():
        m_scratch_ref[batch_idx] = jnp.full(
            m_scratch_ref.shape[2:], -jnp.inf, jnp.float32
        )
        l_scratch_ref[batch_idx] = jnp.zeros(l_scratch_ref.shape[2:], jnp.float32)
        acc_scratch_ref[batch_idx] = jnp.zeros(acc_scratch_ref.shape[2:], jnp.float32)

    q_seq_idx = pl.program_id(2)
    if causal:
        should_run = below_or_on_diag(q_seq_idx, block_q, kv_seq_idx, block_k_major)
    else:
        should_run = True

    head_dim_repeats, rem = divmod(head_dim, MIN_BLOCK_SIZE)
    l_broadcast = lambda l: jnp.tile(l, (1, head_dim_repeats))
    if rem:
        if head_dim_repeats == 0:
            l_broadcast = lambda l: l[:, :head_dim]
        else:
            raise NotImplementedError(
                f"{head_dim=} should be a multiple of {MIN_BLOCK_SIZE} if larger"
            )

    @pl.when(should_run)
    def run():
        def _attend_rows(start_k, block_k, row, rows):
            rs = pl.dslice(row, rows)
            m_prev = m_scratch_ref[(*batch_idx, rs)]
            l_prev = l_scratch_ref[(*batch_idx, rs)]
            q = q_tile_ref[(*batch_idx, rs)]  # [rows, head_dim]
            k = k_tile_ref[
                (*batch_idx, pl.dslice(start_k, block_k), slice(None))
            ]  # [block_k, head_dim]

            s = jax.lax.dot_general(
                q, k, TRANS_B_DIM_NUMBERS, preferred_element_type=jnp.float32
            )  # [rows, block_k]

            # Add attention bias if needed.
            # TODO(tanburn) Should the attention bias be added before or after
            # multiplication by sm_scale?
            if ab_tile_ref is not None:
                ab = ab_tile_ref[(*batch_idx, rs, pl.dslice(start_k, block_k))].astype(
                    jnp.float32
                )
                s += ab

            if sm_scale != 1.0:
                s *= sm_scale

            mask = None
            if q_segment_ids_tile_ref is not None:
                repeats, rem = divmod(block_k, NUM_LANES)
                if rem:
                    raise NotImplementedError(
                        f"kv block size must be a multiple of {NUM_LANES}"
                    )
                q_segment_ids = jnp.tile(
                    q_segment_ids_tile_ref[batch_idx[0], rs], (1, repeats)
                )  # [rows, block_k].
                kv_segment_ids = kv_segment_ids_tile_ref[
                    batch_idx[0], :1, pl.dslice(start_k, block_k)
                ]  # [1, block_k].
                mask = jnp.equal(q_segment_ids, kv_segment_ids).astype(jnp.bool_)

            if causal:
                mask_shape = (rows, block_k)
                row_ids = jax.lax.broadcasted_iota(jnp.int32, mask_shape, 0)
                row_ids += q_seq_idx * block_q + row
                col_ids = jax.lax.broadcasted_iota(jnp.int32, mask_shape, 1)
                col_ids += kv_seq_idx * block_k_major + start_k
                causal_mask = col_ids <= row_ids
                mask = (
                    causal_mask if mask is None else jnp.logical_and(mask, causal_mask)
                )

            s = s if mask is None else s + jnp.where(mask, 0.0, mask_value)

            m_curr = jnp.max(s, axis=1)[:, None]  # Row max, shape [rows, 1].
            m_next = jnp.maximum(m_prev, m_curr)  # Shape [rows, 128].

            block_k_repeats, rem = divmod(block_k, MIN_BLOCK_SIZE)
            if rem:
                raise NotImplementedError(
                    f"{block_k=} should be a multiple of {MIN_BLOCK_SIZE}"
                )
            p = jnp.exp(s - jnp.tile(m_next, (1, block_k_repeats)))

            alpha = jnp.exp(m_prev - m_next)  # Shape [rows, 128].

            l_next = jnp.sum(p, axis=1)[:, None] + alpha * l_prev

            l_scratch_ref[(*batch_idx, rs)] = l_next
            m_scratch_ref[(*batch_idx, rs)] = m_next

            # acc stays unnormalized until the store: normalizing every step
            # costs a reciprocal and two more passes over acc per kv block (a
            # full 32768 row of 2 heads of 72 at block_k 512: 5.32 -> 4.36 ms).
            v = v_tile_ref[(*batch_idx, pl.dslice(start_k, block_k), slice(None))]
            o_curr = jax.lax.dot(
                p.astype(v.dtype), v, preferred_element_type=jnp.float32
            )
            acc_scratch_ref[(*batch_idx, rs)] = (
                acc_scratch_ref[(*batch_idx, rs)] * l_broadcast(alpha) + o_curr
            )

        # Row groups of at most _ROW_GROUP rows: the scheduler overlaps one
        # group's softmax with the next group's matmuls, which a single
        # [block_q, block_k] tile serializes (a full 32768 row of 2 heads of 72
        # at block_q 2048: 3.79 -> 3.36 ms).
        groups = [
            (row, min(_ROW_GROUP, block_q - row))
            for row in range(0, block_q, _ROW_GROUP)
        ]

        def _attend(start_k, block_k=block_k, groups=groups):
            for row, rows in groups:
                _attend_rows(start_k, block_k, row, rows)

        if kv_windows_ref is None:
            pl.loop(0, block_k_major, step=block_k, unroll=True)(_attend)
            return

        batch = pl.program_id(0) * q_tile_ref.shape[0] + batch_idx[0]
        kv_start = kv_seq_idx * block_k_major
        tail_k = math.gcd(block_k, block_k_major, _TAIL_BLOCK_K)

        def _window(g, i):
            return kv_windows_ref[batch, (q_seq_idx * len(groups) + g) * 2 + i]

        def _walk(g, groups):
            # Only row group g's kv window [lo, hi) can hold a matching
            # segment. Cover its part in this kv block with block_k chunks and
            # the rest with tail_k ones, placed inside the kv block: columns
            # they add past the window are masked like any other mismatch.
            lo = jnp.maximum(_window(g, 0), kv_start)
            hi = jnp.minimum(_window(g, 1), kv_start + block_k_major)
            width = jnp.maximum(hi - lo, 0)
            if tail_k == block_k:
                num_main, num_tail = pl.cdiv(width, block_k), 0
            else:
                num_main = width // block_k
                num_tail = pl.cdiv(width - num_main * block_k, tail_k)
            # tail_k divides block_k and block_k_major, so the chunks fit.
            first = jnp.minimum(
                lo - kv_start, block_k_major - num_main * block_k - num_tail * tail_k
            )

            @pl.loop(0, num_main)
            def _main(i):
                _attend(pl.multiple_of(first + i * block_k, NUM_LANES), groups=groups)

            if tail_k != block_k:

                @pl.loop(0, num_tail)
                def _tail(i):
                    start = first + num_main * block_k + i * tail_k
                    _attend(pl.multiple_of(start, NUM_LANES), tail_k, groups)

        # Row groups with one window walk it together; a q block that
        # straddles a segment boundary walks each group's own window instead
        # of their union.
        same = functools.reduce(
            jnp.logical_and,
            [
                _window(g, i) == _window(0, i)
                for g in range(1, len(groups))
                for i in range(2)
            ],
            jnp.bool_(True),
        )
        pl.when(same)(lambda: _walk(0, groups))
        if len(groups) > 1:

            @pl.when(jnp.logical_not(same))
            def _apart():
                for g, group in enumerate(groups):
                    _walk(g, [group])

    @pl.when(kv_seq_idx == (kv_seq_len // block_k_major) - 1)
    def store_output():
        l = l_scratch_ref[batch_idx]
        l_inv_safe = jnp.where(l == 0.0, 1.0, 1.0 / l)
        o_tile_ref[batch_idx] = (
            acc_scratch_ref[batch_idx] * l_broadcast(l_inv_safe)
        ).astype(o_tile_ref.dtype)
        if l_ref is not None:
            l_ref[batch_idx] = l_scratch_ref[batch_idx].astype(l_ref.dtype)
        if m_ref is not None:
            m_ref[batch_idx] = m_scratch_ref[batch_idx].astype(m_ref.dtype)


# ruff: noqa #731
# ruff: noqa #741
def _flash_attention_kernel_single_batch_single_step(
    batch_idx: tuple[int, ...],
    q_tile_ref,
    k_tile_ref,
    v_tile_ref,
    ab_tile_ref,
    q_segment_ids_tile_ref,
    kv_segment_ids_tile_ref,  # Input arrays
    o_tile_ref,  # Output arrays
    l_ref: Any | None = None,
    m_ref: Any | None = None,
    *,
    causal,
    sm_scale,
    block_k,
    kv_seq_len,
    mask_value,
):
    block_k_major = k_tile_ref.shape[2]
    block_q = q_tile_ref.shape[2]

    assert kv_seq_len == block_k_major == block_k

    q = q_tile_ref[batch_idx]  # [block_q, head_dim]
    k = k_tile_ref[batch_idx]  # [block_k, head_dim]
    s = jax.lax.dot_general(
        q, k, TRANS_B_DIM_NUMBERS, preferred_element_type=jnp.float32
    )  # [block_q, block_k]

    if ab_tile_ref is not None:
        s += ab_tile_ref[batch_idx].astype(jnp.float32)
    if sm_scale != 1.0:
        s *= sm_scale

    mask = None
    if q_segment_ids_tile_ref is not None:
        repeats, rem = divmod(block_k, NUM_LANES)
        if rem:
            raise NotImplementedError(
                f"kv block size must be a multiple of {NUM_LANES}"
            )
        q_segment_ids = q_segment_ids_tile_ref[batch_idx[0]]  # [block_q, NUM_LANES].
        q_segment_ids = jnp.tile(q_segment_ids, (1, repeats))  # [block_q, block_k].
        kv_segment_ids = kv_segment_ids_tile_ref[batch_idx[0], :1]  # [1, block_k].
        mask = jnp.equal(q_segment_ids, kv_segment_ids).astype(jnp.bool_)

    if causal:
        q_seq_idx = pl.program_id(2)
        mask_shape = (block_q, block_k)
        row_ids = jax.lax.broadcasted_iota(jnp.int32, mask_shape, 0)
        row_ids += q_seq_idx * block_q
        col_ids = jax.lax.broadcasted_iota(jnp.int32, mask_shape, 1)
        causal_mask = col_ids <= row_ids
        mask = causal_mask if mask is None else jnp.logical_and(mask, causal_mask)
    s = s if mask is None else s + jnp.where(mask, 0.0, mask_value)

    m = jnp.max(s, axis=1)[:, None]
    p = jnp.exp(s - m)
    l = jnp.sum(p, axis=1)[:, None]
    p /= l

    if m_ref is not None:
        m_ref[batch_idx] = lax.broadcast_in_dim(m, m_ref.shape[2:], range(2))
    if l_ref is not None:
        l_ref[batch_idx] = lax.broadcast_in_dim(l, l_ref.shape[2:], range(2))

    v = v_tile_ref[batch_idx]
    o_tile_ref[batch_idx] = jax.lax.dot(
        p.astype(v.dtype), v, preferred_element_type=jnp.float32
    ).astype(o_tile_ref.dtype)


def _bytes(x: jax.Array | jax.ShapeDtypeStruct) -> int:
    return math.prod(x.shape) * x.dtype.itemsize


def _fwd_cost_estimate(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    ab: jax.Array | None,
    segment_ids: SegmentIds | None,
    *,
    causal: bool,
    sm_scale: jax.Array | None,
    kernel_inputs_specs,
    kernel_outputs_specs,
) -> pl.CostEstimate | None:
    body_cost = pl.estimate_cost(
        mha_reference, q, k, v, ab, segment_ids, causal=causal, sm_scale=sm_scale
    )
    input_bytes = sum(_bytes(x) for x in jax.tree.leaves(kernel_inputs_specs))
    output_bytes = sum(_bytes(x) for x in jax.tree.leaves(kernel_outputs_specs))
    return pl.CostEstimate(
        flops=body_cost.flops,
        transcendentals=body_cost.transcendentals,
        bytes_accessed=input_bytes + output_bytes,
    )


def _flash_attention_impl(
    q,
    k,
    v,
    ab,
    segment_ids,
    save_residuals,
    causal,
    sm_scale,
    block_b,
    block_q,
    block_k_major,
    block_k,
    vmem_limit_bytes,
    debug,
):
    batch_size, num_heads, q_seq_len, head_dim = q.shape
    _, _, kv_seq_len, _ = k.shape
    _verify_block("block_q", "q_seq_len", block_q, q_seq_len, should_divide=False)
    _verify_block("block_k_major", "kv_seq_len", block_k_major, kv_seq_len)
    _verify_block("block_k", "kv_seq_len", block_k, kv_seq_len)
    _verify_block("block_b", "batch", block_b, batch_size, should_divide=False)

    # TODO(apaszke): Tile over heads as well.
    grid = (
        pl.cdiv(batch_size, block_b),
        num_heads,
        pl.cdiv(q_seq_len, block_q),
        kv_seq_len // block_k_major,
    )

    def q_index_map(batch_index, head_index, q_seq_index, _):
        return (batch_index, head_index, q_seq_index, 0)

    def kv_index_map(batch_index, head_index, q_seq_index, kv_seq_index):
        if causal:
            # If the kv block is skipped, prefetch the next valid kv block, i.e. the
            # 0th one to be used for the next block_q rows.
            next_kv_index = lax.select(
                below_or_on_diag(q_seq_index, block_q, kv_seq_index, block_k_major),
                kv_seq_index,
                0,
            )
        else:
            next_kv_index = kv_seq_index
        return (batch_index, head_index, next_kv_index, 0)

    def ab_index_map(batch_index, head_index, q_seq_index, kv_seq_index):
        if causal:
            should_run = below_or_on_diag(
                q_seq_index, block_q, kv_seq_index, block_k_major
            )
            # If the ab block is skipped, prefetch the next valid ab block, i.e. the
            # 0th kv to be used for the next block_q rows.
            next_q_index = lax.select(
                should_run,
                q_seq_index,
                lax.select(
                    q_seq_index == (q_seq_len // block_q) - 1, 0, q_seq_index + 1
                ),
            )
            next_kv_index = lax.select(should_run, kv_seq_index, 0)
        else:
            next_q_index = q_seq_index
            next_kv_index = kv_seq_index

        return (batch_index, head_index, next_q_index, next_kv_index)

    def o_index_map(batch_index, head_index, q_seq_index, _):
        return (batch_index, head_index, q_seq_index, 0)

    def lm_index_map(batch_index, head_index, q_seq_index, _):
        return (batch_index, head_index, q_seq_index, 0)

    kernel = functools.partial(
        _flash_attention_kernel,
        kv_windows=segment_ids is not None,
        causal=causal,
        mask_value=DEFAULT_MASK_VALUE,
        sm_scale=sm_scale,
        block_k=block_k,
        kv_seq_len=kv_seq_len,
    )
    out_shape = jax.ShapeDtypeStruct(shape=q.shape, dtype=q.dtype)
    out_shape = [out_shape]
    out_specs = [pl.BlockSpec((block_b, 1, block_q, head_dim), o_index_map)]

    if block_k != kv_seq_len:
        m_scratch = pltpu.VMEM((block_b, 1, block_q, MIN_BLOCK_SIZE), jnp.float32)
        l_scratch = pltpu.VMEM((block_b, 1, block_q, MIN_BLOCK_SIZE), jnp.float32)
        acc_scratch = pltpu.VMEM((block_b, 1, block_q, head_dim), jnp.float32)
        scratch_shapes = [m_scratch, l_scratch, acc_scratch]
    else:
        scratch_shapes = []

    if save_residuals:
        out_specs = [
            *out_specs,
            pl.BlockSpec((block_b, 1, block_q, MIN_BLOCK_SIZE), lm_index_map),
            pl.BlockSpec((block_b, 1, block_q, MIN_BLOCK_SIZE), lm_index_map),
        ]
        l = jax.ShapeDtypeStruct(
            (batch_size, num_heads, q_seq_len, MIN_BLOCK_SIZE), dtype=jnp.float32
        )
        m = jax.ShapeDtypeStruct(
            (batch_size, num_heads, q_seq_len, MIN_BLOCK_SIZE), dtype=jnp.float32
        )
        out_shape = (*out_shape, l, m)
    else:
        out_specs = [*out_specs, None, None]
        out_shape = (*out_shape, None, None)

    ab_block_spec = (
        pl.BlockSpec((block_b, 1, block_q, block_k_major), ab_index_map)
        if ab is not None
        else None
    )

    q_segment_ids_spec = kv_segment_ids_spec = None
    q_segment_ids = kv_segment_ids = None
    if segment_ids is not None:

        def q_segment_ids_index_map(batch_index, head_index, q_seq_index, _):
            del head_index
            return (batch_index, q_seq_index, 0)

        def kv_segment_ids_index_map(
            batch_index, head_index, q_seq_index, kv_seq_index
        ):
            del head_index
            if causal:
                next_kv_index = lax.select(
                    below_or_on_diag(q_seq_index, block_q, kv_seq_index, block_k_major),
                    kv_seq_index,
                    0,
                )
            else:
                next_kv_index = kv_seq_index
            return (batch_index, 0, next_kv_index)

        q_segment_ids_spec = pl.BlockSpec(
            (block_b, block_q, NUM_LANES), q_segment_ids_index_map
        )
        kv_segment_ids_spec = pl.BlockSpec(
            (block_b, NUM_SUBLANES, block_k_major), kv_segment_ids_index_map
        )

        q_segment_ids = jax.lax.broadcast_in_dim(
            segment_ids.q,
            (batch_size, q_seq_len, NUM_LANES),
            (
                0,
                1,
            ),
        )
        kv_segment_ids = jax.lax.broadcast_in_dim(
            segment_ids.kv,
            (batch_size, NUM_SUBLANES, kv_seq_len),
            (
                0,
                2,
            ),
        )

    in_specs = [
        pl.BlockSpec((block_b, 1, block_q, head_dim), q_index_map),
        pl.BlockSpec((block_b, 1, block_k_major, head_dim), kv_index_map),
        pl.BlockSpec((block_b, 1, block_k_major, head_dim), kv_index_map),
        ab_block_spec,
        q_segment_ids_spec,
        kv_segment_ids_spec,
    ]

    kv_windows = ()
    if segment_ids is not None:
        # Each row group's kv window, for the kernel to skip the pairs that
        # cannot match (packed vision inputs: most).
        kv_windows = (_kv_windows(segment_ids, block_q),)
        num_prefetch = len(kv_windows)

        def with_prefetch(spec):
            if spec is None:
                return None
            index_map = spec.index_map
            return pl.BlockSpec(
                spec.block_shape, lambda *idx: index_map(*idx[:-num_prefetch])
            )

        in_specs = [with_prefetch(spec) for spec in in_specs]
        out_specs = [with_prefetch(spec) for spec in out_specs]

    o, *aux = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=len(kv_windows),
            grid=grid,
            in_specs=in_specs,
            out_specs=out_specs,
            scratch_shapes=scratch_shapes,
        ),
        out_shape=out_shape,
        debug=debug,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=(
                "parallel",
                "parallel",
                "parallel",
                "arbitrary",
            ),
            vmem_limit_bytes=vmem_limit_bytes,
        ),
        cost_estimate=_fwd_cost_estimate(
            q,
            k,
            v,
            ab,
            segment_ids,
            causal=causal,
            sm_scale=sm_scale,
            kernel_inputs_specs=(q, k, v, ab, q_segment_ids, kv_segment_ids),
            kernel_outputs_specs=out_shape,
        ),
    )(*kv_windows, q, k, v, ab, q_segment_ids, kv_segment_ids)
    if save_residuals:
        l, m = (v[..., 0] for v in aux[-2:])
        return (o, l, m)
    else:
        return o


def _block_ranges(segment_ids: jax.Array, block: int) -> jax.Array:
    """[batch, blocks, 2] int32: each block's lowest and highest segment id. A
    partial last block repeats its last id."""
    batch_size, seq_len = segment_ids.shape
    pad = -seq_len % block
    ids = jnp.pad(segment_ids, ((0, 0), (0, pad)), mode="edge")
    ids = ids.reshape(batch_size, -1, block).astype(jnp.int32)
    return jnp.stack([ids.min(axis=-1), ids.max(axis=-1)], axis=-1)


def _kv_windows(segment_ids: SegmentIds, block_q: int) -> jax.Array:
    """[batch, q blocks * row groups * 2] int32, flat for SMEM: for each row
    group of each q block, the kv columns [lo, hi) from the first to the last
    128-column block whose segment range meets the group's (empty: lo >= hi).
    Columns outside cannot match any of the group's ids; with sorted ids
    (packed inputs) the window holds only the group's segments."""
    batch_size, seq_len = segment_ids.q.shape
    ids = jnp.pad(segment_ids.q, ((0, 0), (0, -seq_len % block_q)), mode="edge")
    ids = ids.reshape(batch_size, -1, block_q).astype(jnp.int32)
    groups = [ids[..., r : r + _ROW_GROUP] for r in range(0, block_q, _ROW_GROUP)]
    q_lo = jnp.stack([g.min(axis=-1) for g in groups], axis=-1)[..., None]
    q_hi = jnp.stack([g.max(axis=-1) for g in groups], axis=-1)[..., None]
    kv = _block_ranges(segment_ids.kv, NUM_LANES)[:, None, None]
    meets = (q_lo <= kv[..., 1]) & (kv[..., 0] <= q_hi)  # [b, q, groups, kv]
    col = jnp.arange(kv.shape[3], dtype=jnp.int32) * NUM_LANES
    lo = jnp.min(jnp.where(meets, col, segment_ids.kv.shape[1]), axis=-1)
    hi = jnp.max(jnp.where(meets, col + NUM_LANES, 0), axis=-1)
    return jnp.stack([lo, hi], axis=-1).reshape(batch_size, -1)


# For autograd testing.
def mha_reference_no_custom_vjp(
    q,
    k,
    v,
    ab: jax.Array | None = None,
    segment_ids: SegmentIds | None = None,
    *,
    causal: bool = False,
    mask_value: float = DEFAULT_MASK_VALUE,
    sm_scale: float = 1.0,
    save_residuals: bool = False,
):
    logits = jnp.einsum("bhqc,bhkc->bhqk", q, k)
    if ab is not None:
        logits += ab
    if sm_scale != 1.0:
        logits *= sm_scale

    mask = None
    if segment_ids is not None:
        mask = segment_ids.q[:, :, None] == segment_ids.kv[:, None, :]
        mask = mask[:, None, :, :]

    if causal:
        _, _, q_seq_len, _ = q.shape
        _, _, kv_seq_len, _ = k.shape
        mask_shape = (q_seq_len, kv_seq_len)
        row_ids = jax.lax.broadcasted_iota(jnp.int32, mask_shape, 0)
        col_ids = jax.lax.broadcasted_iota(jnp.int32, mask_shape, 1)
        causal_mask = (col_ids <= row_ids)[None, None, :, :]
        mask = causal_mask if mask is None else jnp.logical_and(mask, causal_mask)

    logits = logits if mask is None else logits + jnp.where(mask, 0.0, mask_value)

    m = logits.max(axis=-1)
    unnormalized = jnp.exp(logits - m[..., None])
    l = unnormalized.sum(axis=-1)
    weights = unnormalized / l[..., None]
    out = jnp.einsum("bhqk,bhkc->bhqc", weights, v)
    if save_residuals:
        return out, l, m
    return out


@functools.partial(jax.jit, static_argnames=["causal", "mask_value", "sm_scale"])
@jax.default_matmul_precision("bfloat16")
def mha_reference(
    q,
    k,
    v,
    ab,
    segment_ids: SegmentIds | None = None,
    causal: bool = False,
    mask_value: float = DEFAULT_MASK_VALUE,
    sm_scale=1.0,
):
    return _mha_reference(
        q,
        k,
        v,
        ab,
        segment_ids,
        causal=causal,
        mask_value=mask_value,
        sm_scale=sm_scale,
        save_residuals=False,
    )


def _mha_reference(
    q,
    k,
    v,
    ab,
    segment_ids: SegmentIds | None,
    causal: bool,
    mask_value: float,
    sm_scale: float,
    save_residuals: bool,
):
    return mha_reference_no_custom_vjp(
        q,
        k,
        v,
        ab,
        segment_ids,
        causal=causal,
        mask_value=mask_value,
        sm_scale=sm_scale,
        save_residuals=save_residuals,
    )


def _verify_block(block_name, dim_name, block, dim, should_divide=True):
    if block > dim:
        raise ValueError(
            f"{block_name}={block} should be smaller or equal to {dim_name}={dim}"
        )
    if should_divide and dim % block != 0:
        raise ValueError(
            f"{dim_name}={dim} should be divisible by {block_name}={block}"
        )


# ---------------------------------------------------------------------------
# Pure-BF16 Segment-ID Block-Sparse Vision Flash Attention (1024 < S <= 6144)
# ---------------------------------------------------------------------------

_ANY = (
    getattr(pl, "ANY", None) or getattr(pltpu, "ANY", None) or pltpu.TPUMemorySpace.ANY
)
_LOG2E = 1.4426950408889634  # 1 / ln(2) for native TPU POW2 exp2 softmax
_PV_DIM_NUMBERS = (((1,), (0,)), ((), ()))
_SPARSE_BLOCK_Q = 512
_SPARSE_BLOCK_K = 1024
_SPARSE_HEADS_PER_PROG = 4
_SPARSE_SUB_Q_DIV = 1
_SPARSE_ALPHA_BF16 = True
_SPARSE_FUSE_PSUM_IN_V = True
_SPARSE_RESIDENT_KV = True
_SPARSE_VMEM_LIMIT_BYTES = 64 * 1024 * 1024
_K02_MAX_KV_SEQ_LEN = 12288


def _use_cosmos_tuned_vision_walk(
    q,
    k,
    v,
    ab,
    segment_ids: SegmentIds | None,
    causal: bool,
    block_sizes: BlockSizes | None,
    vmem_limit_bytes: int | None,
) -> bool:
    """Keep Cosmos3-Super's tuned _kv_windows walk for its TP=8 encoder buckets."""
    if (
        block_sizes is not None
        or ab is not None
        or segment_ids is None
        or causal
        or isinstance(q, jax.ShapeDtypeStruct)
    ):
        return False
    _, num_heads, _, head_dim = q.shape
    if num_heads != 2 or head_dim != 72:
        return False
    tuning_key = make_tuning_key(
        q,
        k,
        v,
        causal=causal,
        has_segment_ids=True,
        has_attention_bias=False,
        vmem_limit_bytes=vmem_limit_bytes,
    )
    return get_tuned_params(tuning_key) is not None


def _k02_sparse_path_ok(q, k, ab, segment_ids, causal, block_sizes):
    """Route medium-sequence bidirectional segment-ID attention (1024 < S <= 6144)."""
    if block_sizes is not None or ab is not None or isinstance(q, jax.ShapeDtypeStruct):
        return False
    if segment_ids is None or causal:
        return False
    sq, skv, head_dim = q.shape[2], k.shape[2], q.shape[3]
    return (
        sq > 1024
        and 1024 < skv <= _K02_MAX_KV_SEQ_LEN
        and head_dim <= NUM_LANES
        and sq % NUM_LANES == 0
        and skv % NUM_LANES == 0
    )


def _pick_block(target, seq_len):
    """Choose largest divisor of seq_len <= target by halving down to NUM_LANES (128)."""
    b = min(target, seq_len)
    while b > NUM_LANES and seq_len % b:
        b //= 2
    return b


def _pick_block_q(target, seq_len):
    """Choose Q block size (multiple of 128) without shrinking on non-dividing S >= target."""
    if seq_len >= target:
        return target
    return _pick_block(target, seq_len)


def _k02_block_ranges(q_seg_pad, kv_seg, bq, bk):
    """Compute live [start, end), verified contiguous unmasked [p_start, p_end), and min/max metadata.

    Args:
      q_seg_pad: int32[B, nq*bq]  # Shape: (B, nq*bq), Memory: HBM (edge-padded when sq % bq != 0)
      kv_seg:    int32[B, nk*bk]  # Shape: (B, nk*bk), Memory: HBM
      bq:        Q block size
      bk:        KV block size

    Returns:
      9 flat int32 arrays prefetched to SMEM:
        starts:   (B*nq,) first live KV block for Q block
        ends:     (B*nq,) last live KV block + 1
        p_starts: (B*nq,) start of verified contiguous unmasked KV run (== starts if none/non-contig)
        p_ends:   (B*nq,) end of verified contiguous unmasked KV run (== starts if none/non-contig)
        qmin:     (B*nq,) min segment ID in Q block
        qmax:     (B*nq,) max segment ID in Q block
        qany:     (B*nq,) 1 if Q block intersects any KV block, else 0
        kmin:     (B*nk,) min segment ID in KV block
        kmax:     (B*nk,) max segment ID in KV block
    """
    batch, sq_pad = q_seg_pad.shape
    skv = kv_seg.shape[1]
    nq, nk = sq_pad // bq, skv // bk

    qb = q_seg_pad.reshape(batch, nq, bq)  # Shape: (B, nq, bq), Memory: HBM
    kb = kv_seg.reshape(batch, nk, bk)  # Shape: (B, nk, bk), Memory: HBM
    qmin, qmax = qb.min(-1), qb.max(-1)  # Shape: (B, nq), int32
    kmin, kmax = kb.min(-1), kb.max(-1)  # Shape: (B, nk), int32

    live = (kmin[:, None, :] <= qmax[:, :, None]) & (
        kmax[:, None, :] >= qmin[:, :, None]
    )  # Shape: (B, nq, nk), bool
    any_live = live.any(-1)  # Shape: (B, nq), bool
    first = jnp.argmax(live, axis=-1).astype(jnp.int32)
    last1 = (nk - jnp.argmax(live[..., ::-1], axis=-1)).astype(jnp.int32)
    # If a Q block has no live KV match, visit [0, nk) to match base.py's uniform-V average.
    starts = jnp.where(any_live, first, 0).astype(jnp.int32)
    ends = jnp.where(any_live, last1, nk).astype(jnp.int32)

    # Verified contiguous unmasked sub-range: every j in [p_start, p_end) is guaranteed no_mask.
    # When unmasked blocks are absent or non-contiguous, p_start = p_end = starts (100% exact).
    unmasked = (
        (qmin[:, :, None] == qmax[:, :, None])
        & (kmin[:, None, :] == kmax[:, None, :])
        & (qmin[:, :, None] == kmin[:, None, :])
    )  # Shape: (B, nq, nk), bool
    any_unmasked = unmasked.any(-1)  # Shape: (B, nq), bool
    u_first = jnp.argmax(unmasked, axis=-1).astype(jnp.int32)
    u_last1 = (nk - jnp.argmax(unmasked[..., ::-1], axis=-1)).astype(jnp.int32)
    j_idx = jnp.arange(nk, dtype=jnp.int32)[None, None, :]  # Shape: (1, 1, nk), int32
    in_u = (j_idx >= u_first[:, :, None]) & (j_idx < u_last1[:, :, None])
    u_contig = any_unmasked & jnp.all(unmasked | jnp.logical_not(in_u), axis=-1)
    p_starts = jnp.where(u_contig, u_first, starts).astype(jnp.int32)
    p_ends = jnp.where(u_contig, u_last1, starts).astype(jnp.int32)

    return (
        starts.reshape(-1),
        ends.reshape(-1),
        p_starts.reshape(-1),
        p_ends.reshape(-1),
        qmin.reshape(-1).astype(jnp.int32),
        qmax.reshape(-1).astype(jnp.int32),
        any_live.reshape(-1).astype(jnp.int32),
        kmin.reshape(-1).astype(jnp.int32),
        kmax.reshape(-1).astype(jnp.int32),
    )


def _broadcast_alpha_to_dim(alpha, dim):
    """Adapt (sub_q, 128) lane-replicated row scale to (sub_q, dim) in registers."""
    d_reps, d_rem = divmod(dim, NUM_LANES)
    if d_rem == 0:
        return jnp.tile(alpha, (1, d_reps)) if d_reps > 1 else alpha
    if d_reps == 0:
        return alpha[:, :dim]
    return jnp.tile(alpha, (1, d_reps + 1))[:, :dim]


def _load_v_blk(v_raw, head_dim, v_dim, fuse_psum):
    """Pad V chunk (bk, head_dim) -> (bk, v_dim) with 1.0 in free lanes inside registers.

    Eliminates the external HBM jnp.pad(v) pass (7.73 us and +16 MiB HBM on S=8192)
    while preserving zero-cost MXU fp32 p_sum fusion in lanes head_dim..v_dim-1.
    """
    # v_raw: Shape: (bk, head_dim), bf16, Memory: Registers (loaded from VMEM)
    if not fuse_psum:
        return v_raw
    return jnp.pad(
        v_raw,
        ((0, 0), (0, v_dim - head_dim)),
        mode="constant",
        constant_values=jnp.bfloat16(1.0).astype(v_raw.dtype),
    )  # Shape: (bk, v_dim), bf16, Memory: Registers


def _softmax_tile(
    s,  # Shape: (sub_q, bk), f32, Memory: Registers (MXU QK^T output)
    m_sc,  # Shape: (hp, bq, 128), bf16, Memory: VMEM
    hi,  # Static head-in-group index in [0, hp)
    si,  # Static Q sub-tile index in [0, n_sub)
    *,
    sub_q,
    n_sub,
    k_reps,
    mask,  # Shape: (sub_q, bk) bool or None, Memory: Registers
    mask_value,
    masked,
    alpha_bf16,
):
    """Online-softmax update in bf16 with exact bf16 m_sc and compact live ranges."""
    s_b = s.astype(jnp.bfloat16)  # Shape: (sub_q, bk), bf16, Memory: Registers
    if masked:
        s_b = jnp.where(mask, s_b, jnp.bfloat16(mask_value))
    m_cur = jnp.max(
        s_b, axis=1, keepdims=True
    )  # Shape: (sub_q, 1), bf16 (XLU MAX_REDUCE_BF16)
    r0 = r1 = 0
    if n_sub == 1:
        m_prev = m_sc[hi]  # Shape: (bq, 128), bf16, Load: VMEM -> Registers
    else:
        r0, r1 = si * sub_q, (si + 1) * sub_q
        m_prev = m_sc[hi, r0:r1]  # Shape: (sub_q, 128), bf16, Load: VMEM -> Registers
    m_next = jnp.maximum(m_prev, m_cur)  # Shape: (sub_q, 128), bf16 (VALU MAXIMUM_BF16)
    if n_sub == 1:
        m_sc[hi] = m_next  # Store: Registers -> VMEM
    else:
        m_sc[hi, r0:r1] = m_next  # Store: Registers -> VMEM
    if alpha_bf16:
        alpha_raw = jnp.exp2(
            m_prev - m_next
        )  # Shape: (sub_q, 128), bf16 (EUP POW2_BF16)
    else:
        alpha_raw = jnp.exp2(
            m_prev.astype(jnp.float32) - m_next.astype(jnp.float32)
        )  # Shape: (sub_q, 128), f32
    m_tiled = (
        jnp.tile(m_next, (1, k_reps)) if k_reps > 1 else m_next
    )  # Shape: (sub_q, bk), bf16
    p_bf16 = jnp.exp2(
        s_b - m_tiled
    )  # Shape: (sub_q, bk), bf16 (EUP POW2_BF16; s_b dies)
    return p_bf16, alpha_raw


def _accum_tile(
    acc_sc,  # Shape: (hp, bq, v_dim), f32, Memory: VMEM
    l_sc,  # Shape: (hp, bq, 128), f32, Memory: VMEM (None when fuse_psum=True)
    hi,  # Static head-in-group index in [0, hp)
    si,  # Static Q sub-tile index in [0, n_sub)
    pv,  # Shape: (sub_q, v_dim), f32, Memory: Registers (MXU P@V_aug output)
    p_bf16,  # Shape: (sub_q, bk), bf16, Memory: Registers (unused when fuse_psum=True)
    alpha_raw,  # Shape: (sub_q, 128), bf16 or f32, Memory: Registers
    *,
    sub_q,
    n_sub,
    v_dim,
    fuse_psum,
):
    """Rescale and accumulate output (and running denominator l when fused in lane head_dim)."""
    alpha = alpha_raw.astype(jnp.float32)  # Shape: (sub_q, 128), f32, Memory: Registers
    alpha_d = _broadcast_alpha_to_dim(alpha, v_dim)  # Shape: (sub_q, v_dim), f32
    if n_sub == 1:
        if not fuse_psum:
            p_sum = jnp.sum(p_bf16.astype(jnp.float32), axis=1, keepdims=True)
            l_sc[hi] = alpha * l_sc[hi] + p_sum  # Load/Store: VMEM, (bq, 128)
        acc_sc[hi] = acc_sc[hi] * alpha_d + pv  # Load/Store: VMEM, (bq, v_dim)
    else:
        r0, r1 = si * sub_q, (si + 1) * sub_q
        if not fuse_psum:
            p_sum = jnp.sum(p_bf16.astype(jnp.float32), axis=1, keepdims=True)
            l_sc[hi, r0:r1] = alpha * l_sc[hi, r0:r1] + p_sum
        acc_sc[hi, r0:r1] = acc_sc[hi, r0:r1] * alpha_d + pv


def _compute_tiles_step(
    q_sc,  # Shape: (hp, bq, head_dim), bf16, Memory: VMEM (pre-scaled by sm_scale * log2(e))
    load_k_fn,  # Callable(hi) -> (bk, head_dim) bf16, Load: VMEM -> Registers (just-in-time)
    load_v_fn,  # Callable(hi) -> (bk, v_dim) bf16, Load: VMEM -> Registers (+ in-register pad)
    qseg_ref,  # Shape: (1, 1, 8, bq) int32 VMEM ref or None
    kvseg_blk,  # Shape: (1, bk) int32 Registers or None
    m_sc,  # Shape: (hp, bq, 128), bf16, Memory: VMEM
    acc_sc,  # Shape: (hp, bq, v_dim), f32, Memory: VMEM
    l_sc,  # Shape: (hp, bq, 128), f32, Memory: VMEM or None
    *,
    hp,
    bq,
    sub_q,
    bk,
    v_dim,
    mask_value,
    masked,
    alpha_bf16,
    fuse_psum,
):
    """Unified N-tile compute-stage pipeline across hp heads and n_sub Q sub-tiles.

    Loads K and V just-in-time per head (caching across sub-tiles of the same head),
    shares segment masks across all hp heads (expanding compact 8-sublane qseg_8 via
    native 128x128 XLU transpose), overlaps P[t]@V[t] with softmax(s[t+1]) and
    Q[t+2]@K[t+2]^T with accum(t), and leaves only 1/N of accum in the loop tail.
    """
    n_sub = bq // sub_q
    k_reps = bk // NUM_LANES
    tiles = [(hi, si) for hi in range(hp) for si in range(n_sub)]
    n_tiles = len(tiles)

    k_cache = {}
    v_cache = {}
    mask_cache = {}

    def get_q(hi, si):
        if n_sub == 1:
            return q_sc[hi]  # Shape: (bq, head_dim), Load: VMEM -> Registers
        r0, r1 = si * sub_q, (si + 1) * sub_q
        return q_sc[hi, r0:r1]  # Shape: (sub_q, head_dim), Load: VMEM -> Registers

    def get_k(hi):
        if hi not in k_cache:
            k_cache[hi] = load_k_fn(
                hi
            )  # Shape: (bk, head_dim), Load: VMEM -> Registers
        return k_cache[hi]

    def get_v(hi):
        if hi not in v_cache:
            v_cache[hi] = load_v_fn(hi)  # Shape: (bk, v_dim), Load: VMEM -> Registers
        return v_cache[hi]

    def get_mask(si):
        if not masked:
            return None
        if si not in mask_cache:
            # Expand compact (8, sub_q) VMEM ref -> (128, sub_q).T = (sub_q, 128) via XLU transpose.
            if n_sub == 1:
                qseg_s = qseg_ref[
                    0, 0
                ]  # Shape: (8, bq), int32, Load: VMEM -> Registers
            else:
                r0, r1 = si * sub_q, (si + 1) * sub_q
                qseg_s = qseg_ref[
                    0, 0, :, r0:r1
                ]  # Shape: (8, sub_q), int32, Load: VMEM -> Registers
            qseg_128 = jnp.tile(
                qseg_s, (NUM_LANES // NUM_SUBLANES, 1)
            ).T  # Shape: (sub_q, 128), int32
            q_ids = (
                jnp.tile(qseg_128, (1, k_reps)) if k_reps > 1 else qseg_128
            )  # Shape: (sub_q, bk)
            mask_cache[si] = (
                q_ids == kvseg_blk
            )  # Shape: (sub_q, bk), bool (reused across hp heads)
        return mask_cache[si]

    if n_tiles == 1:
        hi0, si0 = tiles[0]
        s0 = lax.dot_general(
            get_q(hi0, si0),
            get_k(hi0),
            TRANS_B_DIM_NUMBERS,
            preferred_element_type=jnp.float32,
        )  # Shape: (sub_q, bk), f32, Memory: Registers
        p0, a0 = _softmax_tile(
            s0,
            m_sc,
            hi0,
            si0,
            sub_q=sub_q,
            n_sub=n_sub,
            k_reps=k_reps,
            mask=get_mask(si0),
            mask_value=mask_value,
            masked=masked,
            alpha_bf16=alpha_bf16,
        )
        pv0 = lax.dot_general(
            p0, get_v(hi0), _PV_DIM_NUMBERS, preferred_element_type=jnp.float32
        )  # Shape: (sub_q, v_dim), f32, Memory: Registers
        _accum_tile(
            acc_sc,
            l_sc,
            hi0,
            si0,
            pv0,
            p0,
            a0,
            sub_q=sub_q,
            n_sub=n_sub,
            v_dim=v_dim,
            fuse_psum=fuse_psum,
        )
        return

    # Unified N-tile pipeline (N >= 2; e.g. N=4 for hp=4, n_sub=1 or hp=2, n_sub=2):
    #   Prologue: Q[0]@K[0]^T -> Q[1]@K[1]^T || softmax(s[0])
    #   Body (t=0..N-3):
    #     P[t]@V[t]       || softmax(s[t+1])
    #     Q[t+2]@K[t+2]^T || accum(t)
    #   Epilogue:
    #     P[N-2]@V[N-2]   || softmax(s[N-1])
    #     P[N-1]@V[N-1]   || accum(N-2)
    #     accum(N-1)  (1/N tail!)
    hi0, si0 = tiles[0]
    hi1, si1 = tiles[1]
    s_prev = lax.dot_general(
        get_q(hi0, si0),
        get_k(hi0),
        TRANS_B_DIM_NUMBERS,
        preferred_element_type=jnp.float32,
    )  # Shape: (sub_q, bk), f32
    s_cur = lax.dot_general(
        get_q(hi1, si1),
        get_k(hi1),
        TRANS_B_DIM_NUMBERS,
        preferred_element_type=jnp.float32,
    )  # Shape: (sub_q, bk), f32
    p_prev, a_prev = _softmax_tile(
        s_prev,
        m_sc,
        hi0,
        si0,
        sub_q=sub_q,
        n_sub=n_sub,
        k_reps=k_reps,
        mask=get_mask(si0),
        mask_value=mask_value,
        masked=masked,
        alpha_bf16=alpha_bf16,
    )

    for t in range(n_tiles - 2):
        hit, sit = tiles[t]
        hit1, sit1 = tiles[t + 1]
        hit2, sit2 = tiles[t + 2]
        pv_prev = lax.dot_general(
            p_prev, get_v(hit), _PV_DIM_NUMBERS, preferred_element_type=jnp.float32
        )  # Shape: (sub_q, v_dim), f32
        p_cur, a_cur = _softmax_tile(
            s_cur,
            m_sc,
            hit1,
            sit1,
            sub_q=sub_q,
            n_sub=n_sub,
            k_reps=k_reps,
            mask=get_mask(sit1),
            mask_value=mask_value,
            masked=masked,
            alpha_bf16=alpha_bf16,
        )
        s_next = lax.dot_general(
            get_q(hit2, sit2),
            get_k(hit2),
            TRANS_B_DIM_NUMBERS,
            preferred_element_type=jnp.float32,
        )  # Shape: (sub_q, bk), f32
        _accum_tile(
            acc_sc,
            l_sc,
            hit,
            sit,
            pv_prev,
            p_prev,
            a_prev,
            sub_q=sub_q,
            n_sub=n_sub,
            v_dim=v_dim,
            fuse_psum=fuse_psum,
        )
        p_prev, a_prev, s_cur = p_cur, a_cur, s_next

    hi_pen, si_pen = tiles[n_tiles - 2]
    hi_last, si_last = tiles[n_tiles - 1]
    pv_pen = lax.dot_general(
        p_prev, get_v(hi_pen), _PV_DIM_NUMBERS, preferred_element_type=jnp.float32
    )  # Shape: (sub_q, v_dim), f32
    p_last, a_last = _softmax_tile(
        s_cur,
        m_sc,
        hi_last,
        si_last,
        sub_q=sub_q,
        n_sub=n_sub,
        k_reps=k_reps,
        mask=get_mask(si_last),
        mask_value=mask_value,
        masked=masked,
        alpha_bf16=alpha_bf16,
    )
    pv_last = lax.dot_general(
        p_last, get_v(hi_last), _PV_DIM_NUMBERS, preferred_element_type=jnp.float32
    )  # Shape: (sub_q, v_dim), f32
    _accum_tile(
        acc_sc,
        l_sc,
        hi_pen,
        si_pen,
        pv_pen,
        p_prev,
        a_prev,
        sub_q=sub_q,
        n_sub=n_sub,
        v_dim=v_dim,
        fuse_psum=fuse_psum,
    )
    _accum_tile(
        acc_sc,
        l_sc,
        hi_last,
        si_last,
        pv_last,
        p_last,
        a_last,
        sub_q=sub_q,
        n_sub=n_sub,
        v_dim=v_dim,
        fuse_psum=fuse_psum,
    )


def _epilogue_store(
    acc_sc,  # Shape: (hp, bq, v_dim), f32, Memory: VMEM
    l_sc,  # Shape: (hp, bq, 128), f32, Memory: VMEM or None
    o_ref,  # Shape: (1, hp, bq, head_dim), bf16, Memory: VMEM -> auto write-back to HBM
    *,
    hp,
    bq,
    head_dim,
    v_dim,
    fuse_psum,
):
    """Normalize accumulated outputs by l (extracted from lane head_dim if fused) and store to o_ref."""
    col_mask = None
    if fuse_psum:
        col_mask = (
            lax.broadcasted_iota(jnp.int32, (bq, v_dim), 1) == head_dim
        )  # Shape: (bq, v_dim)
    for hi in range(hp):
        acc = acc_sc[hi]  # Shape: (bq, v_dim), f32, Load: VMEM -> Registers
        if fuse_psum:
            assert col_mask is not None
            l_row = jnp.sum(
                jnp.where(col_mask, acc, 0.0), axis=1, keepdims=True
            )  # Shape: (bq, 1), f32
            inv_l = 1.0 / l_row  # Shape: (bq, 1), f32
            o_val = (acc * inv_l)[:, :head_dim]  # Shape: (bq, head_dim), f32
        else:
            inv_l = 1.0 / l_sc[hi]  # Shape: (bq, 128), f32
            inv_l_d = _broadcast_alpha_to_dim(inv_l, head_dim)
            o_val = acc * inv_l_d  # Shape: (bq, head_dim), f32
        o_ref[0, hi] = o_val.astype(o_ref.dtype)  # Store: Registers -> VMEM -> HBM


def _k02_sparse_flash_kernel(
    # Scalar prefetch (Memory: SMEM)
    starts_ref,  # Shape: (B*nq,) first live KV block per Q block
    ends_ref,  # Shape: (B*nq,) last live KV block + 1
    p_starts_ref,  # Shape: (B*nq,) start of verified contiguous unmasked KV run
    p_ends_ref,  # Shape: (B*nq,) end of verified contiguous unmasked KV run
    qmin_ref,  # Shape: (B*nq,) min q segment ID per Q block
    qmax_ref,  # Shape: (B*nq,) max q segment ID per Q block
    qany_ref,  # Shape: (B*nq,) 1 if Q block has any live KV block
    kmin_ref,  # Shape: (B*nk,) min kv segment ID per KV block
    kmax_ref,  # Shape: (B*nk,) max kv segment ID per KV block
    # Inputs (Memory: VMEM, auto-pipelined from HBM via BlockSpec; all Q/K/V native 4D!)
    q_ref,  # Shape: (1, hp, bq, head_dim), bf16, Transfer: HBM -> VMEM
    qseg_ref,  # Shape: (1, 1, 8, bq), int32, Transfer: HBM -> VMEM (16x compact!)
    kvseg_ref,  # Shape: (1, nk, 8, bk), int32, Transfer: HBM -> VMEM (resident per batch)
    k_ref,  # Shape: (1, hp, skv, head_dim), bf16, Transfer: HBM -> VMEM (native 4D, zero copy!)
    v_ref,  # Shape: (1, hp, skv, head_dim), bf16, Transfer: HBM -> VMEM (native 4D, zero pad!)
    # Output (Memory: VMEM -> auto write-back to HBM)
    o_ref,  # Shape: (1, hp, bq, head_dim), bf16 (native 4D, hardware-discarded tail if sq % bq != 0)
    # Scratch (Memory: VMEM)
    q_sc,  # Shape: (hp, bq, head_dim), bf16 (pre-scaled by sm_scale * log2(e))
    m_sc,  # Shape: (hp, bq, 128), bf16 running row max (base-2 log space)
    acc_sc,  # Shape: (hp, bq, v_dim), f32 unnormalized output (and l in lane head_dim if fuse_psum)
    *extra_scratch,  # Optional l_sc: Shape: (hp, bq, 128), f32 when fuse_psum=False
    hp,
    bq,
    sub_q,
    bk,
    nq,
    nk,
    head_dim,
    v_dim,
    mask_value,
    q_scale_log2e,
    alpha_bf16,
    fuse_psum,
):
    """VMEM-resident multi-head block-sparse vision flash attention kernel (zero-copy 4D Q/K/V)."""
    b = pl.program_id(0)  # Batch index
    hg = pl.program_id(
        1
    )  # Head-group index (K/V stay resident across all i for fixed b, hg)
    i = pl.program_id(2)  # Q-block index
    del hg
    l_sc = extra_scratch[0] if not fuse_psum else None

    row = b * nq + i
    start = starts_ref[row]
    end = ends_ref[row]
    p_start = p_starts_ref[row]
    p_end = p_ends_ref[row]
    q_min = qmin_ref[row]
    q_max = qmax_ref[row]
    q_any = qany_ref[row]

    # Prologue: initialize accumulators and pre-scale Q once per Q-block by sm_scale * log2(e).
    for hi in range(hp):
        q_raw = q_ref[0, hi]  # Shape: (bq, head_dim), bf16, Load: VMEM -> Registers
        q_sc[hi] = (q_raw.astype(jnp.float32) * q_scale_log2e).astype(
            q_sc.dtype
        )  # Store: VMEM
        m_sc[hi] = jnp.full((bq, NUM_LANES), -jnp.inf, m_sc.dtype)
        acc_sc[hi] = jnp.zeros((bq, v_dim), jnp.float32)
        if not fuse_psum:
            assert l_sc is not None
            l_sc[hi] = jnp.zeros((bq, NUM_LANES), jnp.float32)

    # Hot Loop 1: Verified branch-free unmasked KV range [p_start, p_end) (80-100% of vision work).
    # Zero SMEM kmin/kmax loads, zero @pl.when predicates, zero qseg/kvseg traffic.
    def _plain_body(j, _):
        k_slice = pl.ds(pl.multiple_of(j * bk, bk), bk)
        _compute_tiles_step(
            q_sc,
            lambda hi: k_ref[0, hi, k_slice, :],
            lambda hi: _load_v_blk(
                v_ref[0, hi, k_slice, :], head_dim, v_dim, fuse_psum
            ),
            None,
            None,
            m_sc,
            acc_sc,
            l_sc,
            hp=hp,
            bq=bq,
            sub_q=sub_q,
            bk=bk,
            v_dim=v_dim,
            mask_value=mask_value,
            masked=False,
            alpha_bf16=alpha_bf16,
            fuse_psum=fuse_psum,
        )
        return None

    lax.fori_loop(p_start, p_end, _plain_body, None)

    # Loop 2: Single-copy edge masked loop covering [start, p_start) and [p_end, end).
    def _masked_body(j, _):
        k_row = b * nk + j
        k_min = kmin_ref[k_row]
        k_max = kmax_ref[k_row]
        is_live = ((k_min <= q_max) & (k_max >= q_min)) | (q_any == 0)

        @pl.when(is_live)
        def _run_masked():
            k_slice = pl.ds(pl.multiple_of(j * bk, bk), bk)
            kvseg_blk = kvseg_ref[0, j][
                :1
            ]  # Shape: (1, bk), int32, Load: VMEM -> Registers
            _compute_tiles_step(
                q_sc,
                lambda hi: k_ref[0, hi, k_slice, :],
                lambda hi: _load_v_blk(
                    v_ref[0, hi, k_slice, :], head_dim, v_dim, fuse_psum
                ),
                qseg_ref,
                kvseg_blk,
                m_sc,
                acc_sc,
                l_sc,
                hp=hp,
                bq=bq,
                sub_q=sub_q,
                bk=bk,
                v_dim=v_dim,
                mask_value=mask_value,
                masked=True,
                alpha_bf16=alpha_bf16,
                fuse_psum=fuse_psum,
            )

        return None

    def _edge_range(seg_idx, _):
        lo = jnp.where(seg_idx == 0, start, p_end)
        hi = jnp.where(seg_idx == 0, p_start, end)
        lax.fori_loop(lo, hi, _masked_body, None)
        return None

    lax.fori_loop(0, 2, _edge_range, None)

    # Epilogue: normalize acc_sc by l and write native 4D tile back to HBM via o_ref.
    _epilogue_store(
        acc_sc,
        l_sc,
        o_ref,
        hp=hp,
        bq=bq,
        head_dim=head_dim,
        v_dim=v_dim,
        fuse_psum=fuse_psum,
    )


def _streaming_sparse_flash_kernel(
    # Scalar prefetch (Memory: SMEM)
    starts_ref,  # Shape: (B*nq,)
    ends_ref,  # Shape: (B*nq,)
    p_starts_ref,  # Shape: (B*nq,)
    p_ends_ref,  # Shape: (B*nq,)
    qmin_ref,  # Shape: (B*nq,)
    qmax_ref,  # Shape: (B*nq,)
    qany_ref,  # Shape: (B*nq,)
    kmin_ref,  # Shape: (B*nk,)
    kmax_ref,  # Shape: (B*nk,)
    # Inputs
    q_ref,  # Shape: (1, 1, bq, head_dim), bf16, Memory: VMEM
    qseg_ref,  # Shape: (1, 1, 8, bq), int32, Memory: VMEM
    kvseg_ref,  # Shape: (1, nk, 8, bk), int32, Memory: VMEM
    k_hbm,  # Shape: (B, H, Skv, head_dim), bf16, Memory: HBM (ANY)
    v_hbm,  # Shape: (B, H, Skv, head_dim), bf16, Memory: HBM (ANY)
    # Output
    o_ref,  # Shape: (1, 1, bq, head_dim), bf16, Memory: VMEM
    # Scratch (Memory: VMEM / SEMAPHORE / SMEM)
    kbuf,  # Shape: (2, bk, head_dim), bf16, Memory: VMEM double buffer
    vbuf,  # Shape: (2, bk, head_dim), bf16, Memory: VMEM double buffer
    sem,  # DMA semaphores (2, 2): [k|v, slot]
    q_sc,  # Shape: (1, bq, head_dim), bf16, Memory: VMEM
    m_sc,  # Shape: (1, bq, 128), bf16, Memory: VMEM
    acc_sc,  # Shape: (1, bq, v_dim), f32, Memory: VMEM
    slot_ref,  # Shape: (1,), int32, Memory: SMEM
    *extra_scratch,  # Optional l_sc: Shape: (1, bq, 128), f32 when fuse_psum=False
    bq,
    sub_q,
    bk,
    nq,
    nk,
    num_heads,
    batch,
    head_dim,
    v_dim,
    mask_value,
    q_scale_log2e,
    alpha_bf16,
    fuse_psum,
):
    """Double-buffered HBM-streaming fallback for sequences where resident K+V exceed 75% VMEM."""
    b = pl.program_id(0)
    h = pl.program_id(1)
    i = pl.program_id(2)
    del p_starts_ref, p_ends_ref
    l_sc = extra_scratch[0] if not fuse_psum else None

    row = b * nq + i
    start = starts_ref[row]
    end = ends_ref[row]
    q_min = qmin_ref[row]
    q_max = qmax_ref[row]
    q_any = qany_ref[row]

    def chunk_copies(bb, hh, blk, slot):
        # Transfer: HBM -> VMEM double-buffer slot
        ck = pltpu.make_async_copy(
            k_hbm.at[bb, hh, pl.ds(pl.multiple_of(blk * bk, bk), bk), :],
            kbuf.at[slot],
            sem.at[0, slot],
        )
        cv = pltpu.make_async_copy(
            v_hbm.at[bb, hh, pl.ds(pl.multiple_of(blk * bk, bk), bk), :],
            vbuf.at[slot],
            sem.at[1, slot],
        )
        return ck, cv

    @pl.when((b == 0) & (h == 0) & (i == 0))
    def _first():
        slot_ref[0] = 0
        ck, cv = chunk_copies(b, h, start, 0)
        ck.start()
        cv.start()

    q_raw = q_ref[0, 0]
    q_sc[0] = (q_raw.astype(jnp.float32) * q_scale_log2e).astype(q_sc.dtype)
    m_sc[0] = jnp.full((bq, NUM_LANES), -jnp.inf, m_sc.dtype)
    acc_sc[0] = jnp.zeros((bq, v_dim), jnp.float32)
    if not fuse_psum:
        assert l_sc is not None
        l_sc[0] = jnp.zeros((bq, NUM_LANES), jnp.float32)

    last_i = i == nq - 1
    last_h = h == num_heads - 1
    nxt_i = jnp.where(last_i, 0, i + 1)
    nxt_h = jnp.where(last_i, jnp.where(last_h, 0, h + 1), h)
    nxt_b = jnp.where(last_i & last_h, b + 1, b)
    has_next = nxt_b < batch
    nxt_start = starts_ref[jnp.minimum(nxt_b, batch - 1) * nq + nxt_i]

    def _kv_body(j, _):
        slot = slot_ref[0]
        nslot = 1 - slot

        @pl.when(j + 1 < end)
        def _prefetch_same():
            ck, cv = chunk_copies(b, h, j + 1, nslot)
            ck.start()
            cv.start()

        @pl.when((j + 1 == end) & has_next)
        def _prefetch_next():
            ck, cv = chunk_copies(
                jnp.minimum(nxt_b, batch - 1), nxt_h, nxt_start, nslot
            )
            ck.start()
            cv.start()

        ck, cv = chunk_copies(b, h, j, slot)
        ck.wait()
        cv.wait()

        k_row = b * nk + j
        k_min = kmin_ref[k_row]
        k_max = kmax_ref[k_row]
        is_live = ((k_min <= q_max) & (k_max >= q_min)) | (q_any == 0)
        no_mask = (q_min == q_max) & (k_min == k_max) & (q_min == k_min)

        @pl.when(no_mask)
        def _plain():
            _compute_tiles_step(
                q_sc,
                lambda _: kbuf[slot],
                lambda _: _load_v_blk(vbuf[slot], head_dim, v_dim, fuse_psum),
                None,
                None,
                m_sc,
                acc_sc,
                l_sc,
                hp=1,
                bq=bq,
                sub_q=sub_q,
                bk=bk,
                v_dim=v_dim,
                mask_value=mask_value,
                masked=False,
                alpha_bf16=alpha_bf16,
                fuse_psum=fuse_psum,
            )

        @pl.when(is_live & jnp.logical_not(no_mask))
        def _masked():
            _compute_tiles_step(
                q_sc,
                lambda _: kbuf[slot],
                lambda _: _load_v_blk(vbuf[slot], head_dim, v_dim, fuse_psum),
                qseg_ref,
                kvseg_ref[0, j][:1],
                m_sc,
                acc_sc,
                l_sc,
                hp=1,
                bq=bq,
                sub_q=sub_q,
                bk=bk,
                v_dim=v_dim,
                mask_value=mask_value,
                masked=True,
                alpha_bf16=alpha_bf16,
                fuse_psum=fuse_psum,
            )

        slot_ref[0] = nslot
        return None

    lax.fori_loop(start, end, _kv_body, None)

    _epilogue_store(
        acc_sc,
        l_sc,
        o_ref,
        hp=1,
        bq=bq,
        head_dim=head_dim,
        v_dim=v_dim,
        fuse_psum=fuse_psum,
    )


# Backwards-compatible alias
_sparse_flash_kernel = _k02_sparse_flash_kernel


def sparse_segment_flash_attention(
    q,
    k,
    v,
    q_seg,
    kv_seg,
    *,
    block_q=_SPARSE_BLOCK_Q,
    block_k=_SPARSE_BLOCK_K,
    heads_per_prog=_SPARSE_HEADS_PER_PROG,
    sub_q_div=_SPARSE_SUB_Q_DIV,
    alpha_bf16=_SPARSE_ALPHA_BF16,
    fuse_psum_in_v=_SPARSE_FUSE_PSUM_IN_V,
    resident_kv=_SPARSE_RESIDENT_KV,
    vmem_limit_bytes=_SPARSE_VMEM_LIMIT_BYTES,
    sm_scale=1.0,
):
    """q, k, v: [B, H, S, D]; q_seg: int32[B, Sq]; kv_seg: int32[B, Skv]."""
    batch, num_heads, sq, head_dim = q.shape
    skv = k.shape[2]
    bq = _pick_block_q(block_q, sq)
    bk = _pick_block(block_k, skv)
    assert skv % bk == 0 and bq % NUM_LANES == 0, (sq, bq, skv, bk)

    if (
        sub_q_div > 1
        and (bq // sub_q_div) >= 256
        and (bq % (sub_q_div * NUM_LANES) == 0)
    ):
        sub_q = bq // sub_q_div
    else:
        sub_q = bq

    nq = (sq + bq - 1) // bq
    nk = skv // bk
    pad_q = nq * bq - sq

    q_seg = q_seg.astype(jnp.int32)
    kv_seg = kv_seg.astype(jnp.int32)
    # Edge-pad q_seg ONLY when sq % bq != 0 (preserves tail segment bounds; q/o are NOT copied).
    if pad_q > 0:
        q_seg_pad = jnp.pad(q_seg, ((0, 0), (0, pad_q)), mode="edge")
    else:
        q_seg_pad = q_seg

    q_scale_log2e = float(sm_scale) * _LOG2E
    ranges = _k02_block_ranges(q_seg_pad, kv_seg, bq, bk)

    # Compact 8-sublane qseg broadcast: 16x smaller than (B, nq*bq, 128) (256 KiB vs 4 MiB on S=8192).
    qseg_8 = lax.broadcast_in_dim(
        q_seg_pad.reshape(batch, nq, bq),
        (batch, nq, NUM_SUBLANES, bq),
        (0, 1, 3),
    )  # Shape: (B, nq, 8, bq), int32, Memory: HBM
    kvseg_b = lax.broadcast_in_dim(
        kv_seg.reshape(batch, nk, bk),
        (batch, nk, NUM_SUBLANES, bk),
        (0, 1, 3),
    )  # Shape: (B, nk, 8, bk), int32, Memory: HBM

    # Free-lane MXU p_sum fusion constructed inside kernel registers (zero external HBM pad!).
    aligned_d = align_to(head_dim, NUM_LANES)
    fuse_psum = fuse_psum_in_v and (head_dim % NUM_LANES != 0)
    v_dim = aligned_d if fuse_psum else head_dim

    # Select largest valid hp <= heads_per_prog whose explicit resident VMEM fits <= 75% limit.
    itemsize = jnp.dtype(k.dtype).itemsize

    def _resident_vmem_bytes(hp_cand):
        kv_bytes = 2 * 2 * hp_cand * skv * aligned_d * itemsize
        qo_bytes = 2 * 2 * hp_cand * bq * aligned_d * itemsize
        seg_bytes = (2 * NUM_SUBLANES * bq + 2 * nk * NUM_SUBLANES * bk) * 4
        sc_bytes = (
            hp_cand
            * bq
            * (
                aligned_d * itemsize
                + NUM_LANES * 2
                + v_dim * 4
                + (0 if fuse_psum else NUM_LANES * 4)
            )
        )
        return kv_bytes + qo_bytes + seg_bytes + sc_bytes

    hp = 1
    use_resident_kv = False
    if resident_kv:
        vmem_budget = int(vmem_limit_bytes * 0.75)
        for hp_cand in (heads_per_prog, 4, 2, 1):
            if hp_cand <= heads_per_prog and hp_cand >= 1 and num_heads % hp_cand == 0:
                if _resident_vmem_bytes(hp_cand) <= vmem_budget:
                    hp = hp_cand
                    use_resident_kv = True
                    break

    def q_map(b, hg, i, *_):
        return (b, hg, i, 0)

    def qseg_map(b, hg, i, *_):
        return (b, i, 0, 0)

    def kvseg_map(b, hg, i, *_):
        return (b, 0, 0, 0)

    if use_resident_kv:

        def kv_head_map(b, hg, i, *_):
            return (b, hg, 0, 0)

        kern = functools.partial(
            _k02_sparse_flash_kernel,
            hp=hp,
            bq=bq,
            sub_q=sub_q,
            bk=bk,
            nq=nq,
            nk=nk,
            head_dim=head_dim,
            v_dim=v_dim,
            mask_value=DEFAULT_MASK_VALUE,
            q_scale_log2e=q_scale_log2e,
            alpha_bf16=alpha_bf16,
            fuse_psum=fuse_psum,
        )
        scratch = [
            pltpu.VMEM((hp, bq, head_dim), q.dtype),
            pltpu.VMEM((hp, bq, NUM_LANES), jnp.bfloat16),
            pltpu.VMEM((hp, bq, v_dim), jnp.float32),
        ]
        if not fuse_psum:
            scratch.append(pltpu.VMEM((hp, bq, NUM_LANES), jnp.float32))

        grid_spec = pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=9,
            grid=(batch, num_heads // hp, nq),
            in_specs=[
                pl.BlockSpec((1, hp, bq, head_dim), q_map),
                pl.BlockSpec((1, 1, NUM_SUBLANES, bq), qseg_map),
                pl.BlockSpec((1, nk, NUM_SUBLANES, bk), kvseg_map),
                pl.BlockSpec((1, hp, skv, head_dim), kv_head_map),
                pl.BlockSpec((1, hp, skv, head_dim), kv_head_map),
            ],
            out_specs=pl.BlockSpec((1, hp, bq, head_dim), q_map),
            scratch_shapes=scratch,
        )
        # Native 4D q, k, v, and out_shape: zero HLO bitcast, zero external pad -> zero HBM copy!
        return pl.pallas_call(
            kern,
            name="vision_sparse_flash_attn",
            grid_spec=grid_spec,
            out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel", "parallel", "parallel"),
                vmem_limit_bytes=vmem_limit_bytes,
            ),
        )(*ranges, q, qseg_8, kvseg_b, k, v)

    # Streaming HBM fallback when per-head K+V exceed 75% of vmem_limit_bytes
    kern = functools.partial(
        _streaming_sparse_flash_kernel,
        bq=bq,
        sub_q=sub_q,
        bk=bk,
        nq=nq,
        nk=nk,
        num_heads=num_heads,
        batch=batch,
        head_dim=head_dim,
        v_dim=v_dim,
        mask_value=DEFAULT_MASK_VALUE,
        q_scale_log2e=q_scale_log2e,
        alpha_bf16=alpha_bf16,
        fuse_psum=fuse_psum,
    )
    scratch = [
        pltpu.VMEM((2, bk, head_dim), k.dtype),
        pltpu.VMEM((2, bk, head_dim), v.dtype),
        pltpu.SemaphoreType.DMA((2, 2)),
        pltpu.VMEM((1, bq, head_dim), q.dtype),
        pltpu.VMEM((1, bq, NUM_LANES), jnp.bfloat16),
        pltpu.VMEM((1, bq, v_dim), jnp.float32),
        pltpu.SMEM((1,), jnp.int32),
    ]
    if not fuse_psum:
        scratch.append(pltpu.VMEM((1, bq, NUM_LANES), jnp.float32))

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=9,
        grid=(batch, num_heads, nq),
        in_specs=[
            pl.BlockSpec((1, 1, bq, head_dim), q_map),
            pl.BlockSpec((1, 1, NUM_SUBLANES, bq), qseg_map),
            pl.BlockSpec((1, nk, NUM_SUBLANES, bk), kvseg_map),
            pl.BlockSpec(memory_space=_ANY),
            pl.BlockSpec(memory_space=_ANY),
        ],
        out_specs=pl.BlockSpec((1, 1, bq, head_dim), q_map),
        scratch_shapes=scratch,
    )
    return pl.pallas_call(
        kern,
        name="vision_sparse_flash_attn_stream",
        grid_spec=grid_spec,
        out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary", "arbitrary"),
            vmem_limit_bytes=vmem_limit_bytes,
        ),
    )(*ranges, q, qseg_8, kvseg_b, k, v)


# ---------------------------------------------------------------------------
# Pure-BF16 Standard-v8 + Single-Step Vision Flash Attention (S <= 1024, S > 6144)
# ---------------------------------------------------------------------------

BF16_SUBLANE_ALIGN = 16
(
    OPT_BLOCK_Q,
    OPT_SUB_Q,
    OPT_FINE_BK,
    OPT_MICRO_BK,
    OPT_UNROLL_FULL,
    OPT_COMPACT_Q_SEG,
) = (768, 768, 1024, 2048, 2, 1)
OPT_LOOP_BK = 4096
OPT_P_CHUNK = 512
OPT_STD_BLOCK_Q = 512
OPT_STD_SUB_Q = 256
OPT_STD_FINE_BK = 512
OPT_STD_SUB_BK = 512
OPT_STREAM_BLOCK_Q = 1024
OPT_STREAM_BLOCK_K_MAJOR = 1024
OPT_STREAM_BLOCK_K = 512
_M_INIT_VALUE = -1e30


def _compute_transposed_block_sizes(
    q_seq_len: int,
    kv_seq_len: int,
    req_block_q: int = OPT_BLOCK_Q,
    req_sub_q: int = OPT_SUB_Q,
    req_fine_bk: int = OPT_FINE_BK,
    req_micro_bk: int = OPT_MICRO_BK,
    req_loop_bk: int = OPT_LOOP_BK,
    req_p_chunk: int = OPT_P_CHUNK,
) -> tuple[int, int, int, int, int, int]:
    """Clamp decoupled transposed tile sizes to valid 128-aligned TPU dimensions."""
    eff_bq = min(req_block_q, q_seq_len)
    eff_bq = max(MIN_BLOCK_SIZE, (eff_bq // MIN_BLOCK_SIZE) * MIN_BLOCK_SIZE)

    eff_sq = min(req_sub_q, eff_bq)
    eff_sq = max(MIN_BLOCK_SIZE, (eff_sq // MIN_BLOCK_SIZE) * MIN_BLOCK_SIZE)
    while eff_bq % eff_sq != 0 and eff_sq > MIN_BLOCK_SIZE:
        eff_sq -= MIN_BLOCK_SIZE
    if eff_bq % eff_sq != 0:
        eff_sq = eff_bq

    eff_fine_bk = min(req_fine_bk, kv_seq_len)
    eff_fine_bk = max(MIN_BLOCK_SIZE, (eff_fine_bk // MIN_BLOCK_SIZE) * MIN_BLOCK_SIZE)

    eff_micro_bk = min(req_micro_bk, kv_seq_len)
    eff_micro_bk = max(
        MIN_BLOCK_SIZE, (eff_micro_bk // MIN_BLOCK_SIZE) * MIN_BLOCK_SIZE
    )
    if eff_micro_bk >= eff_fine_bk:
        eff_micro_bk = max(eff_fine_bk, (eff_micro_bk // eff_fine_bk) * eff_fine_bk)
    else:
        while eff_fine_bk % eff_micro_bk != 0 and eff_micro_bk > MIN_BLOCK_SIZE:
            eff_micro_bk -= MIN_BLOCK_SIZE
        if eff_fine_bk % eff_micro_bk != 0:
            eff_micro_bk = eff_fine_bk

    step_lcm = math.lcm(eff_fine_bk, eff_micro_bk)
    eff_loop_bk = min(req_loop_bk, kv_seq_len)
    if eff_loop_bk >= step_lcm:
        eff_loop_bk = (eff_loop_bk // step_lcm) * step_lcm
    else:
        eff_loop_bk = min(kv_seq_len, step_lcm)
        eff_loop_bk = max(eff_micro_bk, (eff_loop_bk // eff_micro_bk) * eff_micro_bk)

    if req_p_chunk > 0 and eff_micro_bk >= req_p_chunk:
        eff_pc = max(MIN_BLOCK_SIZE, (req_p_chunk // MIN_BLOCK_SIZE) * MIN_BLOCK_SIZE)
        while eff_pc >= MIN_BLOCK_SIZE and (eff_micro_bk % eff_pc != 0):
            eff_pc -= MIN_BLOCK_SIZE
        if eff_pc < MIN_BLOCK_SIZE or eff_pc > eff_micro_bk:
            eff_pc = 0
    else:
        eff_pc = 0

    return eff_bq, eff_sq, eff_fine_bk, eff_micro_bk, eff_loop_bk, eff_pc


def _build_vmem_sparse_schedule(
    batch_size: int,
    q_seq_len: int,
    kv_seq_len: int,
    segment_ids: SegmentIds | None,
    causal: bool,
    block_q: int,
    block_k: int,
    sub_q: int | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array | None]:
    """Build lightweight SMEM range + FULL-run schedule at (sub_q, block_k) granularity.

    Classifies each (sub_q_strip, fine_kv_block) pair into:
      0 = EMPTY   (guaranteed 0 valid entries, including 100%-OOB trailing sub-Q strips)
      1 = PARTIAL (requires elementwise segment and/or causal mask)
      2 = FULL    (guaranteed 100% valid; eligible for coalesced mask-free FULL loop)

    Returns:
      q_meta:      Shape (5, B, n_sub_q) s32 -> [k_lo, k_hi, full_lo, full_hi, tail_type]
      block_types: Shape (B, n_sub_q, n_fine_kv) s32 -> exact block classification
      q_seg_pad:   Shape (B, nq * block_q) s32 or None -> edge-padded Q segment IDs
    """
    eff_sub_q = block_q if sub_q is None else sub_q
    nq = pl.cdiv(q_seq_len, block_q)
    num_sub_q = block_q // eff_sub_q
    n_sq = nq * num_sub_q
    q_padded_len = nq * block_q

    n_full_kv = kv_seq_len // block_k
    kv_full_len = n_full_kv * block_k
    rem_kv = kv_seq_len - kv_full_len

    sq_row_start = jnp.arange(n_sq, dtype=jnp.int32) * eff_sub_q  # Shape: (n_sq,)
    sq_is_oob = sq_row_start >= q_seq_len  # Shape: (n_sq,)

    q_seg_pad = None
    q_min = q_max = None
    if segment_ids is not None:
        pad_q = q_padded_len - q_seq_len
        if pad_q > 0:
            q_seg_pad = jnp.pad(segment_ids.q, ((0, 0), (0, pad_q)), mode="edge")
        else:
            q_seg_pad = segment_ids.q
        q_seg_blocks = q_seg_pad.reshape(
            batch_size, n_sq, eff_sub_q
        )  # Shape: (B, n_sq, eff_sub_q)
        q_min = jnp.min(q_seg_blocks, axis=-1)  # Shape: (B, n_sq)
        q_max = jnp.max(q_seg_blocks, axis=-1)  # Shape: (B, n_sq)

        kv_seg_blocks = segment_ids.kv[:, :kv_full_len].reshape(
            batch_size, n_full_kv, block_k
        )  # Shape: (B, n_full_kv, block_k)
        kv_min = jnp.min(kv_seg_blocks, axis=-1)  # Shape: (B, n_full_kv)
        kv_max = jnp.max(kv_seg_blocks, axis=-1)  # Shape: (B, n_full_kv)

        disjoint = (q_max[:, :, None] < kv_min[:, None, :]) | (
            q_min[:, :, None] > kv_max[:, None, :]
        )  # Shape: (B, n_sq, n_full_kv)
        seg_all_equal = (
            (q_min[:, :, None] == q_max[:, :, None])
            & (kv_min[:, None, :] == kv_max[:, None, :])
            & (q_min[:, :, None] == kv_min[:, None, :])
        )  # Shape: (B, n_sq, n_full_kv)
    else:
        disjoint = jnp.zeros((batch_size, n_sq, n_full_kv), dtype=jnp.bool_)
        seg_all_equal = jnp.ones((batch_size, n_sq, n_full_kv), dtype=jnp.bool_)

    # Mark 100%-OOB trailing sub-Q strips completely EMPTY (zero compute).
    disjoint = disjoint | sq_is_oob[None, :, None]

    if causal:
        q_row_end = jnp.minimum(
            sq_row_start + eff_sub_q - 1, q_seq_len - 1
        )  # Shape: (n_sq,)
        kv_col_start = (
            jnp.arange(n_full_kv, dtype=jnp.int32) * block_k
        )  # Shape: (n_full_kv,)
        kv_col_end = (jnp.arange(n_full_kv, dtype=jnp.int32) + 1) * block_k - 1

        causal_empty = q_row_end[None, :, None] < kv_col_start[None, None, :]
        causal_full = sq_row_start[None, :, None] >= kv_col_end[None, None, :]
        disjoint = disjoint | causal_empty
        is_full = seg_all_equal & causal_full
    else:
        is_full = seg_all_equal

    active = ~disjoint  # Shape: (B, n_sq, n_full_kv)
    block_types = jnp.where(active, jnp.where(is_full, 2, 1), 0).astype(jnp.int32)

    kj_idx = jnp.arange(n_full_kv, dtype=jnp.int32)[
        None, None, :
    ]  # Shape: (1, 1, n_full_kv)
    k_lo_raw = jnp.min(
        jnp.where(active, kj_idx, n_full_kv), axis=-1
    )  # Shape: (B, n_sq)
    k_hi = jnp.max(jnp.where(active, kj_idx + 1, 0), axis=-1)  # Shape: (B, n_sq)
    k_lo = jnp.minimum(k_lo_raw, k_hi)  # Shape: (B, n_sq)

    # Maximal first contiguous FULL run [full_lo, full_hi) inside [k_lo, k_hi).
    full_mask = block_types == 2
    full_lo_raw = jnp.min(
        jnp.where(full_mask, kj_idx, n_full_kv), axis=-1
    )  # Shape: (B, n_sq)
    not_full_after_lo = (~full_mask) & (kj_idx >= full_lo_raw[:, :, None])
    full_hi_raw = jnp.min(
        jnp.where(not_full_after_lo, kj_idx, n_full_kv), axis=-1
    )  # Shape: (B, n_sq)
    full_lo = jnp.minimum(full_lo_raw, k_hi)
    full_hi = jnp.maximum(full_lo, jnp.minimum(full_hi_raw, k_hi))

    if rem_kv > 0:
        if segment_ids is not None:
            assert q_min is not None and q_max is not None
            tail_seg = segment_ids.kv[:, kv_full_len:]  # Shape: (B, rem_kv)
            tail_min = jnp.min(tail_seg, axis=-1)  # Shape: (B,)
            tail_max = jnp.max(tail_seg, axis=-1)  # Shape: (B,)
            tail_disjoint = (q_max < tail_min[:, None]) | (q_min > tail_max[:, None])
            tail_seg_full = (
                (q_min == q_max)
                & (tail_min[:, None] == tail_max[:, None])
                & (q_min == tail_min[:, None])
            )
        else:
            tail_disjoint = jnp.zeros((batch_size, n_sq), dtype=jnp.bool_)
            tail_seg_full = jnp.ones((batch_size, n_sq), dtype=jnp.bool_)

        tail_disjoint = tail_disjoint | sq_is_oob[None, :]
        if causal:
            q_row_end = jnp.minimum(sq_row_start + eff_sub_q - 1, q_seq_len - 1)
            tail_causal_empty = q_row_end[None, :] < kv_full_len
            tail_causal_full = sq_row_start[None, :] >= (kv_seq_len - 1)
            tail_disjoint = tail_disjoint | tail_causal_empty
            tail_full = tail_seg_full & tail_causal_full
        else:
            tail_full = tail_seg_full

        tail_block_types = jnp.where(
            ~tail_disjoint, jnp.where(tail_full, 2, 1), 0
        ).astype(jnp.int32)  # Shape: (B, n_sq)
    else:
        tail_block_types = jnp.zeros((batch_size, n_sq), dtype=jnp.int32)

    q_meta = jnp.stack([k_lo, k_hi, full_lo, full_hi, tail_block_types], axis=0).astype(
        jnp.int32
    )  # Shape: (5, B, n_sq), Memory: HBM -> SMEM
    return q_meta, block_types, q_seg_pad


def _transposed_single_step_kernel(
    q_tile_ref,  # Shape: (1, 1, block_q, head_dim), Memory: VMEM
    k_vmem_ref,  # Shape: (1, 1, kv_seq_len, head_dim), Memory: VMEM
    v_t_vmem_ref,  # Shape: (1, 1, head_dim, kv_seq_len), Memory: VMEM
    q_seg_vmem_ref,  # Shape: (1, 8, nq * block_q) or None, Memory: VMEM
    kv_seg_vmem_ref,  # Shape: (1, 8, kv_seq_len) or None, Memory: VMEM
    o_tile_ref,  # Shape: (1, 1, block_q, head_dim), Memory: VMEM
    *,
    causal: bool,
    scale_log2: float,
    block_q: int,
    nq: int,
    kv_seq_len: int,
    has_seg: bool,
    v_dim_bf16_l: int,
    mask_value: float,
):
    """Zero-scratch single-step transposed pure-BF16 kernel with in-register fused_l.

    Uses zero-rescale single-pass S^T + 256-row K-sliced P -> O^T (verified Peak VREG=64
    in XProf, 0.0315 / 0.0321 ms on Cases 4-5).
    """
    del nq
    head_dim = q_tile_ref.shape[-1]
    head_dim_sublanes = head_dim // NUM_SUBLANES
    acc_rows = head_dim + NUM_SUBLANES
    kv_sublanes = kv_seq_len // NUM_SUBLANES
    bq_lane_tiles = block_q // MIN_BLOCK_SIZE
    qi = pl.program_id(2)
    q_row_base = qi * block_q

    q_raw = q_tile_ref[0, 0]  # Shape: (block_q, head_dim)
    q_t = (q_raw.astype(jnp.float32) * scale_log2).T.astype(
        q_raw.dtype
    )  # Shape: (head_dim, block_q)
    k_blk = k_vmem_ref[0, 0]  # Shape: (kv_seq_len, head_dim)
    s_t = jax.lax.dot(
        k_blk, q_t, preferred_element_type=jnp.float32
    )  # Shape: (kv_seq_len, block_q) f32

    mask = None
    if has_seg:
        kv_seg_row = kv_seg_vmem_ref[0, :, :]  # Shape: (8, kv_seq_len)
        kv_seg_col = jnp.tile(
            kv_seg_row, (MIN_BLOCK_SIZE // NUM_SUBLANES, 1)
        ).T  # Shape: (kv_seq_len, 128)
        kv_seg_tile = jnp.tile(
            kv_seg_col, (1, bq_lane_tiles)
        )  # Shape: (kv_seq_len, block_q)
        q_seg_8 = q_seg_vmem_ref[
            0, :, pl.ds(q_row_base, block_q)
        ]  # Shape: (8, block_q)
        q_seg_tile = jnp.tile(q_seg_8, (kv_sublanes, 1))  # Shape: (kv_seq_len, block_q)
        mask = jnp.equal(kv_seg_tile, q_seg_tile)
    if causal:
        mask_shape = (kv_seq_len, block_q)
        col_ids = jax.lax.broadcasted_iota(jnp.int32, mask_shape, 0)
        row_ids = jax.lax.broadcasted_iota(jnp.int32, mask_shape, 1) + q_row_base
        causal_mask = col_ids <= row_ids
        mask = causal_mask if mask is None else jnp.logical_and(mask, causal_mask)
    if mask is not None:
        s_t = jnp.where(mask, s_t, mask_value)

    m_raw = jnp.max(s_t, axis=0)[None, :]  # Shape: (1, block_q)
    m_8 = jnp.maximum(
        jnp.full((NUM_SUBLANES, block_q), _M_INIT_VALUE, jnp.float32), m_raw
    )  # Shape: (8, block_q)

    # In-register fused_l: augment V^T (head_dim, kv_seq_len) with 8 rows of 1.0 -> (v_dim_bf16_l, kv_seq_len).
    v_t_f32 = v_t_vmem_ref[0, 0].astype(jnp.float32)  # Shape: (head_dim, kv_seq_len)
    rem_pad = v_dim_bf16_l - acc_rows
    v_parts = [v_t_f32, jnp.ones((NUM_SUBLANES, kv_seq_len), dtype=jnp.float32)]
    if rem_pad > 0:
        v_parts.append(jnp.zeros((rem_pad, kv_seq_len), dtype=jnp.float32))
    v_t_l = jnp.concatenate(v_parts, axis=0).astype(
        v_t_vmem_ref.dtype
    )  # Shape: (v_dim_bf16_l, kv_seq_len) bf16

    if kv_seq_len >= 512 and (kv_seq_len % 256 == 0):
        # K-sliced P -> O^T at 256 rows keeps Peak VREG = 64!
        o_l = jnp.zeros((acc_rows, block_q), dtype=jnp.float32)
        for k_off in range(0, kv_seq_len, 256):
            s_sl = s_t[k_off : k_off + 256, :]
            p_sl = jnp.exp2(s_sl - jnp.tile(m_8, (256 // NUM_SUBLANES, 1))).astype(
                v_t_l.dtype
            )
            o_sl = jax.lax.dot(
                v_t_l[:, k_off : k_off + 256], p_sl, preferred_element_type=jnp.float32
            )
            if v_dim_bf16_l > acc_rows:
                o_sl = o_sl[:acc_rows, :]
            o_l = o_l + o_sl
    else:
        p_t = jnp.exp2(s_t - jnp.tile(m_8, (kv_sublanes, 1))).astype(v_t_l.dtype)
        o_l = jax.lax.dot(v_t_l, p_t, preferred_element_type=jnp.float32)
        if v_dim_bf16_l > acc_rows:
            o_l = o_l[:acc_rows, :]

    o_t = o_l[:head_dim, :]  # Shape: (head_dim, block_q)
    l_8 = o_l[head_dim : head_dim + NUM_SUBLANES, :]  # Shape: (8, block_q)
    l_inv_safe = jnp.where(l_8 == 0.0, 0.0, 1.0 / l_8)
    o_t_f32 = o_t * jnp.tile(l_inv_safe, (head_dim_sublanes, 1))
    o_tile_ref[0, 0] = o_t_f32.T.astype(o_tile_ref.dtype)


def _flash_attention_transposed_single_step_impl(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    segment_ids: SegmentIds | None,
    causal: bool,
    sm_scale: float,
    vmem_limit_bytes: int | None,
    debug: bool,
) -> jax.Array:
    """Launch zero-overhead spill-lean single-step transposed pure-BF16 kernel (kv <= 1024)."""
    batch_size, num_heads, q_seq_len, head_dim = q.shape
    _, _, kv_seq_len, _ = k.shape
    block_q = min(1024, (q_seq_len // MIN_BLOCK_SIZE) * MIN_BLOCK_SIZE)
    block_q = max(MIN_BLOCK_SIZE, block_q)
    nq = pl.cdiv(q_seq_len, block_q)
    has_seg = segment_ids is not None
    scale_log2 = float(sm_scale) * _LOG2E
    v_dim_bf16_l = align_to(head_dim + NUM_SUBLANES, BF16_SUBLANE_ALIGN)

    v_t = jnp.swapaxes(v, -1, -2)  # Shape: (B, H, head_dim, kv_seq_len)

    q_segment_ids = None
    kv_segment_ids = None
    q_seg_spec = None
    kv_seg_spec = None
    if has_seg:
        q_padded_len = nq * block_q
        pad_q = q_padded_len - q_seq_len
        q_seg_pad = (
            jnp.pad(segment_ids.q, ((0, 0), (0, pad_q)), mode="edge")
            if pad_q > 0
            else segment_ids.q
        )
        q_segment_ids = jax.lax.broadcast_in_dim(
            q_seg_pad, (batch_size, NUM_SUBLANES, q_padded_len), (0, 2)
        )
        kv_segment_ids = jax.lax.broadcast_in_dim(
            segment_ids.kv, (batch_size, NUM_SUBLANES, kv_seq_len), (0, 2)
        )
        q_seg_spec = pl.BlockSpec(
            (1, NUM_SUBLANES, q_padded_len),
            lambda b, h, qi: (b, 0, 0),
        )
        kv_seg_spec = pl.BlockSpec(
            (1, NUM_SUBLANES, kv_seq_len),
            lambda b, h, qi: (b, 0, 0),
        )

    grid = (batch_size, num_heads, nq)
    in_specs = [
        pl.BlockSpec((1, 1, block_q, head_dim), lambda b, h, qi: (b, h, qi, 0)),
        pl.BlockSpec((1, 1, kv_seq_len, head_dim), lambda b, h, qi: (b, h, 0, 0)),
        pl.BlockSpec((1, 1, head_dim, kv_seq_len), lambda b, h, qi: (b, h, 0, 0)),
        q_seg_spec,
        kv_seg_spec,
    ]
    out_specs = pl.BlockSpec((1, 1, block_q, head_dim), lambda b, h, qi: (b, h, qi, 0))

    kernel_fn = functools.partial(
        _transposed_single_step_kernel,
        causal=causal,
        scale_log2=scale_log2,
        block_q=block_q,
        nq=nq,
        kv_seq_len=kv_seq_len,
        has_seg=has_seg,
        v_dim_bf16_l=v_dim_bf16_l,
        mask_value=DEFAULT_MASK_VALUE,
    )
    out_shape = jax.ShapeDtypeStruct(shape=q.shape, dtype=q.dtype)
    kernel_name = (
        f"fa2_ssv8_q{q_seq_len}_k{kv_seq_len}_d{head_dim}"
        f"_bq{block_q}_seg{int(has_seg)}_c{int(causal)}"
    )
    return pl.pallas_call(
        kernel_fn,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=grid,
            in_specs=in_specs,
            out_specs=out_specs,
            scratch_shapes=[],
        ),
        out_shape=out_shape,
        debug=debug,
        name=kernel_name,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "parallel"),
            vmem_limit_bytes=vmem_limit_bytes,
        ),
    )(
        q,
        k,
        v_t,
        q_segment_ids,
        kv_segment_ids,
    )


# =============================================================================
# Standard-v8 Pure-BF16 VMEM Kernel (S = Q @ K^T, O = P @ V_aug)
#   - Faithfully preserves iter2's proven @pl.when + VMEM scratch FULL loop
#     (zero jax.lax.cond 256-VREG phi copies, zero O^T matpush/MRB/PPM wall!)
#   - Decoupled fine_bk (1024/2048) vs sub_bk (2048/4096) + sq_is_oob OOB skip
#   - Single unified boundary @pl.loop (eliminates iter2's 5x IMEM duplication!)
#   - Optional compact batch-resident (1, 8, q_padded) q_seg (-561 MB 8x HBM!)
#   - Optional unroll_full=2 on FULL interior loop (halves fori_loop overhead)
# =============================================================================


def _compute_std_vmem_block_sizes(
    q_seq_len: int,
    kv_seq_len: int,
    req_block_q: int = OPT_STD_BLOCK_Q,
    req_sub_q: int = OPT_STD_SUB_Q,
    req_fine_bk: int = OPT_STD_FINE_BK,
    req_sub_bk: int = OPT_STD_SUB_BK,
) -> tuple[int, int, int, int]:
    eff_bq, eff_sq, eff_fine_bk, eff_sub_bk, _, _ = _compute_transposed_block_sizes(
        q_seq_len,
        kv_seq_len,
        req_block_q,
        req_sub_q,
        req_fine_bk,
        req_sub_bk,
        req_sub_bk,
        0,
    )
    return eff_bq, eff_sq, eff_fine_bk, eff_sub_bk


def _estimate_std_vmem_bytes(
    q_dtype,
    k_dtype,
    head_dim: int,
    q_seq_len: int,
    kv_seq_len: int,
    block_q: int,
    sub_q: int,
    has_seg: bool,
    compact_q_seg: bool = True,
) -> int:
    aligned_d = align_to(head_dim, NUM_LANES)
    v_aligned_d = MIN_BLOCK_SIZE if head_dim < MIN_BLOCK_SIZE else aligned_d
    nq = pl.cdiv(q_seq_len, block_q)
    q_padded_len = nq * block_q
    kv_bytes = 2 * kv_seq_len * (aligned_d + v_aligned_d) * jnp.dtype(k_dtype).itemsize
    qo_bytes = 2 * 2 * block_q * aligned_d * jnp.dtype(q_dtype).itemsize
    if has_seg:
        if compact_q_seg:
            seg_bytes = 2 * NUM_SUBLANES * (q_padded_len + kv_seq_len) * 4
        else:
            seg_bytes = 2 * NUM_SUBLANES * kv_seq_len * 4 + 2 * block_q * NUM_LANES * 4
    else:
        seg_bytes = 0
    num_scratch = 2 if head_dim < MIN_BLOCK_SIZE else 3
    scratch_bytes = num_scratch * sub_q * max(MIN_BLOCK_SIZE, aligned_d) * 4
    return kv_bytes + qo_bytes + seg_bytes + scratch_bytes


def _std_bf16_vmem_kernel(
    *refs,
    causal: bool,
    scale_log2: float,
    block_q: int,
    sub_q: int,
    fine_bk: int,
    sub_bk: int,
    unroll_full: int,
    compact_q_seg: bool,
    fuse_psum: bool,
    kv_seq_len: int,
    kv_full_len: int,
    rem_kv: int,
    tail_bk: int,
    has_seg: bool,
    mask_value: float,
):
    """High-efficiency Standard-v8 (S=Q@K^T, O=P@V_aug) strict pure-BF16 TPU kernel."""
    idx = 0
    q_meta_ref = refs[idx]
    idx += 1  # Shape: (5, B, n_sub_q), Memory: SMEM
    block_types_ref = refs[idx]
    idx += 1  # Shape: (B, n_sub_q, n_fine_kv), Memory: SMEM

    q_tile_ref = refs[idx]
    idx += 1  # Shape: (1, 1, block_q, head_dim), Memory: VMEM
    k_vmem_ref = refs[idx]
    idx += 1  # Shape: (1, 1, kv_seq_len, head_dim), Memory: VMEM
    v_vmem_ref = refs[idx]
    idx += 1  # Shape: (1, 1, kv_seq_len, v_dim), Memory: VMEM
    q_seg_ref = refs[idx]
    idx += 1  # Shape: (1, 8, nq*bq) or (1, bq, 128) or None, Memory: VMEM
    kv_seg_vmem_ref = refs[idx]
    idx += 1  # Shape: (1, 8, kv_seq_len) or None, Memory: VMEM
    o_tile_ref = refs[idx]
    idx += 1  # Shape: (1, 1, block_q, head_dim), Memory: VMEM

    m_scratch_ref = refs[idx]
    idx += 1  # Shape: (sub_q, 128) f32, Memory: VMEM
    acc_scratch_ref = refs[idx]
    idx += 1  # Shape: (sub_q, v_dim) f32, Memory: VMEM
    l_scratch_ref = None if fuse_psum else refs[idx]

    head_dim = q_tile_ref.shape[-1]
    v_dim = v_vmem_ref.shape[-1]
    b = pl.program_id(0)
    qi = pl.program_id(2)

    num_sub_q = block_q // sub_q
    fine_step_bk = min(fine_bk, sub_bk)
    while fine_bk % fine_step_bk != 0 and fine_step_bk > MIN_BLOCK_SIZE:
        fine_step_bk -= MIN_BLOCK_SIZE
    fine_sub_mult = fine_bk // fine_step_bk
    full_step_bk = sub_bk
    sub_per_fine = full_step_bk // fine_bk
    has_fine_rem = full_step_bk > fine_bk
    bk_repeats = full_step_bk // MIN_BLOCK_SIZE
    fine_repeats = fine_bk // MIN_BLOCK_SIZE

    head_dim_repeats, head_dim_rem = divmod(head_dim, MIN_BLOCK_SIZE)
    if head_dim_rem == 0:
        broadcast_head = lambda x: jnp.tile(x, (1, head_dim_repeats))
    else:
        broadcast_head = lambda x: x[:, :head_dim]

    def _masked_step_scratch(
        q_s,
        q_seg_s,
        k_sub,
        v_sub,
        kv_seg_sub,
        q_row_base,
        kv_col_base,
        step_bk: int,
    ):
        """Execute one masked PARTIAL/TAIL FA2 step updating VMEM scratch refs."""
        step_repeats = step_bk // MIN_BLOCK_SIZE
        m_prev = m_scratch_ref[...]
        acc_prev = acc_scratch_ref[...]
        if fuse_psum:
            l_prev = None
        else:
            assert l_scratch_ref is not None
            l_prev = l_scratch_ref[...]

        s = jax.lax.dot_general(
            q_s, k_sub, TRANS_B_DIM_NUMBERS, preferred_element_type=jnp.float32
        )
        mask = None
        if has_seg:
            q_seg_tile = jnp.tile(q_seg_s, (1, step_repeats))
            mask = jnp.equal(q_seg_tile, kv_seg_sub)
        if causal:
            mask_shape = (sub_q, step_bk)
            row_ids = jax.lax.broadcasted_iota(jnp.int32, mask_shape, 0) + q_row_base
            col_ids = jax.lax.broadcasted_iota(jnp.int32, mask_shape, 1) + kv_col_base
            causal_mask = col_ids <= row_ids
            mask = causal_mask if mask is None else jnp.logical_and(mask, causal_mask)
        if mask is not None:
            s = jnp.where(mask, s, mask_value)

        m_curr = jnp.max(s, axis=1)[:, None]
        m_next = jnp.maximum(m_prev, m_curr)
        p = jnp.exp2(s - jnp.tile(m_next, (1, step_repeats)))
        alpha = jnp.exp2(m_prev - m_next)
        o_curr = jax.lax.dot(
            p.astype(v_sub.dtype), v_sub, preferred_element_type=jnp.float32
        )
        if fuse_psum:
            m_scratch_ref[...] = m_next
            acc_scratch_ref[...] = acc_prev * alpha + o_curr
        else:
            assert l_scratch_ref is not None and l_prev is not None
            m_scratch_ref[...] = m_next
            l_scratch_ref[...] = alpha * l_prev + jnp.sum(p, axis=1)[:, None]
            acc_scratch_ref[...] = acc_prev * broadcast_head(alpha) + o_curr

    def _full_step_regs_fused(
        q_s, kv_start, step_bk: int, step_repeats: int, m_prev, acc_prev
    ):
        k_sub = k_vmem_ref[0, 0, pl.ds(kv_start, step_bk), :]
        s = jax.lax.dot_general(
            q_s, k_sub, TRANS_B_DIM_NUMBERS, preferred_element_type=jnp.float32
        )
        m_curr = jnp.max(s, axis=1)[:, None]
        m_next = jnp.maximum(m_prev, m_curr)
        p = jnp.exp2(s - jnp.tile(m_next, (1, step_repeats)))
        alpha = jnp.exp2(m_prev - m_next)
        v_sub = v_vmem_ref[0, 0, pl.ds(kv_start, step_bk), :]
        o_curr = jax.lax.dot(
            p.astype(v_sub.dtype), v_sub, preferred_element_type=jnp.float32
        )
        return m_next, acc_prev * alpha + o_curr

    def _full_step_regs_std(
        q_s, kv_start, step_bk: int, step_repeats: int, m_prev, l_prev, acc_prev
    ):
        k_sub = k_vmem_ref[0, 0, pl.ds(kv_start, step_bk), :]
        s = jax.lax.dot_general(
            q_s, k_sub, TRANS_B_DIM_NUMBERS, preferred_element_type=jnp.float32
        )
        m_curr = jnp.max(s, axis=1)[:, None]
        m_next = jnp.maximum(m_prev, m_curr)
        p = jnp.exp2(s - jnp.tile(m_next, (1, step_repeats)))
        alpha = jnp.exp2(m_prev - m_next)
        l_next = alpha * l_prev + jnp.sum(p, axis=1)[:, None]
        v_sub = v_vmem_ref[0, 0, pl.ds(kv_start, step_bk), :]
        o_curr = jax.lax.dot(
            p.astype(v_sub.dtype), v_sub, preferred_element_type=jnp.float32
        )
        return m_next, l_next, acc_prev * broadcast_head(alpha) + o_curr

    def _process_std_strip(sq_idx):
        q_off = sq_idx * sub_q
        global_sq = qi * num_sub_q + sq_idx
        q_row_base = qi * block_q + q_off

        if num_sub_q == 1:
            q_raw = q_tile_ref[0, 0]
        else:
            q_raw = q_tile_ref[0, 0, pl.ds(q_off, sub_q), :]
        q_s = (q_raw.astype(jnp.float32) * scale_log2).astype(q_raw.dtype)

        k_lo = q_meta_ref[0, b, global_sq]
        k_hi = q_meta_ref[1, b, global_sq]
        full_lo = q_meta_ref[2, b, global_sq]
        full_hi = q_meta_ref[3, b, global_sq]
        tail_type = q_meta_ref[4, b, global_sq]

        n_full_fine = full_hi - full_lo
        has_any_full = n_full_fine > 0
        eff_full_lo = jax.lax.select(has_any_full, full_lo, k_lo)
        coarse_hi = jax.lax.select(has_any_full, full_hi, k_lo)
        n_pre = eff_full_lo - k_lo
        n_post = k_hi - coarse_hi
        n_fine_total = n_pre + n_post

        # Initialize sentinel-safe FA2 accumulators in VMEM scratch (exact iter2 pattern).
        m_scratch_ref[...] = jnp.full(
            (sub_q, MIN_BLOCK_SIZE), _M_INIT_VALUE, jnp.float32
        )
        acc_scratch_ref[...] = jnp.zeros((sub_q, v_dim), jnp.float32)
        if not fuse_psum:
            assert l_scratch_ref is not None
            l_scratch_ref[...] = jnp.zeros((sub_q, MIN_BLOCK_SIZE), jnp.float32)

        # 1. Coalesced mask-free FULL interior run [full_lo, full_hi) via @pl.when (ZERO lax.cond phis!).
        @pl.when(has_any_full)
        def _run_full_interior():
            full_base_kv = full_lo * fine_bk
            if not has_fine_rem:
                n_full_sub = n_full_fine
                n_rem_fine = jnp.int32(0)
            else:
                n_full_sub = jax.lax.div(n_full_fine, sub_per_fine)
                n_rem_fine = n_full_fine - n_full_sub * sub_per_fine

            @pl.when(n_full_sub > 0)
            def _run_full_main():
                m_init = m_scratch_ref[...]
                acc_init = acc_scratch_ref[...]
                if fuse_psum:
                    if unroll_full >= 2:
                        u_fac = int(unroll_full)
                        n_grp = jax.lax.div(n_full_sub, u_fac)
                        n_rem1 = n_full_sub - n_grp * u_fac

                        def _unroll_body(p_idx, carry):
                            m_p, a_p = carry
                            kv0 = full_base_kv + (p_idx * u_fac) * full_step_bk
                            for u_i in range(u_fac):
                                m_p, a_p = _full_step_regs_fused(
                                    q_s,
                                    kv0 + u_i * full_step_bk,
                                    full_step_bk,
                                    bk_repeats,
                                    m_p,
                                    a_p,
                                )
                            return (m_p, a_p)

                        m_e, a_e = jax.lax.fori_loop(
                            0, n_grp, _unroll_body, (m_init, acc_init)
                        )

                        def _unroll_rem(r_idx, carry):
                            m_p, a_p = carry
                            kv_r = full_base_kv + (n_grp * u_fac + r_idx) * full_step_bk
                            return _full_step_regs_fused(
                                q_s, kv_r, full_step_bk, bk_repeats, m_p, a_p
                            )

                        m_e, a_e = jax.lax.fori_loop(0, n_rem1, _unroll_rem, (m_e, a_e))
                    else:

                        def _seq_body_fused(u, carry):
                            m_p, a_p = carry
                            kv_u = full_base_kv + u * full_step_bk
                            return _full_step_regs_fused(
                                q_s, kv_u, full_step_bk, bk_repeats, m_p, a_p
                            )

                        m_e, a_e = jax.lax.fori_loop(
                            0, n_full_sub, _seq_body_fused, (m_init, acc_init)
                        )
                    m_scratch_ref[...] = m_e
                    acc_scratch_ref[...] = a_e
                else:
                    assert l_scratch_ref is not None
                    l_init = l_scratch_ref[...]

                    def _seq_body_std(u, carry):
                        m_p, l_p, a_p = carry
                        kv_u = full_base_kv + u * full_step_bk
                        return _full_step_regs_std(
                            q_s, kv_u, full_step_bk, bk_repeats, m_p, l_p, a_p
                        )

                    m_e, l_e, a_e = jax.lax.fori_loop(
                        0, n_full_sub, _seq_body_std, (m_init, l_init, acc_init)
                    )
                    m_scratch_ref[...] = m_e
                    l_scratch_ref[...] = l_e
                    acc_scratch_ref[...] = a_e

            if has_fine_rem:

                @pl.when(n_rem_fine > 0)
                def _run_full_fine_rem():
                    rem_base_kv = full_base_kv + n_full_sub * full_step_bk
                    m_init = m_scratch_ref[...]
                    acc_init = acc_scratch_ref[...]
                    if fuse_psum:

                        def _frem_fused(f_idx, carry):
                            m_p, a_p = carry
                            kv_u = rem_base_kv + f_idx * fine_bk
                            return _full_step_regs_fused(
                                q_s, kv_u, fine_bk, fine_repeats, m_p, a_p
                            )

                        m_e, a_e = jax.lax.fori_loop(
                            0, n_rem_fine, _frem_fused, (m_init, acc_init)
                        )
                        m_scratch_ref[...] = m_e
                        acc_scratch_ref[...] = a_e
                    else:
                        assert l_scratch_ref is not None
                        l_init = l_scratch_ref[...]

                        def _frem_std(f_idx, carry):
                            m_p, l_p, a_p = carry
                            kv_u = rem_base_kv + f_idx * fine_bk
                            return _full_step_regs_std(
                                q_s, kv_u, fine_bk, fine_repeats, m_p, l_p, a_p
                            )

                        m_e, l_e, a_e = jax.lax.fori_loop(
                            0, n_rem_fine, _frem_std, (m_init, l_init, acc_init)
                        )
                        m_scratch_ref[...] = m_e
                        l_scratch_ref[...] = l_e
                        acc_scratch_ref[...] = a_e

        # 2. Single unified boundary + tail block (1 copy of _masked_step_scratch -> 0 IMEM overlays!).
        need_bt = (
            (n_fine_total > 0) | (tail_type > 0) if rem_kv > 0 else (n_fine_total > 0)
        )

        @pl.when(need_bt)
        def _run_boundary_and_tail():
            if has_seg:
                if compact_q_seg:
                    q_seg_row = q_seg_ref[
                        0, :, pl.ds(q_row_base, sub_q)
                    ]  # Shape: (8, sub_q) s32
                    q_seg_s = jnp.tile(
                        q_seg_row, (MIN_BLOCK_SIZE // NUM_SUBLANES, 1)
                    ).T  # Shape: (sub_q, 128) s32
                else:
                    if num_sub_q == 1:
                        q_seg_s = q_seg_ref[0]  # Shape: (sub_q, 128) s32
                    else:
                        q_seg_s = q_seg_ref[
                            0, pl.ds(q_off, sub_q), :
                        ]  # Shape: (sub_q, 128) s32
            else:
                q_seg_s = None

            @pl.loop(0, n_fine_total)
            def _b_loop(step):
                kj = jax.lax.select(
                    step < n_pre, k_lo + step, coarse_hi + (step - n_pre)
                )
                btype = block_types_ref[b, global_sq, kj]

                @pl.when(btype > 0)
                def _b_active():
                    kv_start = kj * fine_bk
                    for sub_i in range(fine_sub_mult):
                        s_kv = kv_start + sub_i * fine_step_bk
                        k_sub = k_vmem_ref[0, 0, pl.ds(s_kv, fine_step_bk), :]
                        v_sub = v_vmem_ref[0, 0, pl.ds(s_kv, fine_step_bk), :]
                        kv_seg_sub = (
                            kv_seg_vmem_ref[0, :, pl.ds(s_kv, fine_step_bk)][:1, :]
                            if has_seg
                            else None
                        )
                        _masked_step_scratch(
                            q_s,
                            q_seg_s,
                            k_sub,
                            v_sub,
                            kv_seg_sub,
                            q_row_base,
                            s_kv,
                            fine_step_bk,
                        )

            if rem_kv > 0:

                @pl.when(tail_type > 0)
                def _run_tail():
                    for t_off in range(0, rem_kv, tail_bk):
                        t_start = kv_full_len + t_off
                        k_t = k_vmem_ref[0, 0, t_start : t_start + tail_bk, :]
                        v_t = v_vmem_ref[0, 0, t_start : t_start + tail_bk, :]
                        kv_seg_t = (
                            kv_seg_vmem_ref[0, :, t_start : t_start + tail_bk][:1, :]
                            if has_seg
                            else None
                        )
                        _masked_step_scratch(
                            q_s,
                            q_seg_s,
                            k_t,
                            v_t,
                            kv_seg_t,
                            q_row_base,
                            t_start,
                            tail_bk,
                        )

        # 3. Final FA2 normalization (ONCE per strip) & Store Registers -> VMEM.
        acc_final = acc_scratch_ref[...]
        if fuse_psum:
            lane_idx = jax.lax.broadcasted_iota(jnp.int32, (sub_q, MIN_BLOCK_SIZE), 1)
            l_only = jnp.where(lane_idx == head_dim, acc_final, 0.0)
            l_col = jnp.sum(l_only, axis=1, keepdims=True)
            l_inv_safe = jnp.where(l_col == 0.0, 0.0, 1.0 / l_col)
            o_s = (acc_final * l_inv_safe)[:, :head_dim].astype(o_tile_ref.dtype)
        else:
            assert l_scratch_ref is not None
            l_final = l_scratch_ref[...]
            l_inv_safe = jnp.where(l_final == 0.0, 0.0, 1.0 / l_final)
            o_s = (acc_final * broadcast_head(l_inv_safe)).astype(o_tile_ref.dtype)

        if num_sub_q == 1:
            o_tile_ref[0, 0] = o_s
        else:
            o_tile_ref[0, 0, pl.ds(q_off, sub_q), :] = o_s

    if num_sub_q == 1:
        _process_std_strip(0)
    else:

        @pl.loop(0, num_sub_q)
        def _std_strip_loop(sq_idx):
            _process_std_strip(sq_idx)


def _flash_attention_std_vmem_impl(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    segment_ids: SegmentIds | None,
    causal: bool,
    sm_scale: float,
    vmem_limit_bytes: int | None,
    debug: bool,
    block_q: int,
    sub_q: int,
    fine_bk: int,
    sub_bk: int,
    unroll_full: int = 1,
    compact_q_seg: bool = True,
) -> jax.Array:
    """Launch the Standard-v8 pure-BF16 VMEM-resident kernel."""
    batch_size, num_heads, q_seq_len, head_dim = q.shape
    _, _, kv_seq_len, _ = k.shape

    nq = pl.cdiv(q_seq_len, block_q)
    n_fine_kv = kv_seq_len // fine_bk
    kv_full_len = n_fine_kv * fine_bk
    rem_kv = kv_seq_len - kv_full_len
    tail_bk = math.gcd(rem_kv, fine_bk) if rem_kv > 0 else 0
    has_seg = segment_ids is not None
    fuse_psum = head_dim < MIN_BLOCK_SIZE

    q_meta, block_types, q_seg_pad = _build_vmem_sparse_schedule(
        batch_size,
        q_seq_len,
        kv_seq_len,
        segment_ids,
        causal,
        block_q,
        fine_bk,
        sub_q=sub_q,
    )

    if fuse_psum:
        v_in = jnp.pad(
            v,
            ((0, 0), (0, 0), (0, 0), (0, MIN_BLOCK_SIZE - head_dim)),
            constant_values=1.0,
        )
        v_dim = MIN_BLOCK_SIZE
    else:
        v_in = v
        v_dim = head_dim

    q_segment_ids = None
    kv_segment_ids = None
    q_seg_spec = None
    kv_seg_spec = None
    if has_seg:
        q_padded_len = nq * block_q
        if compact_q_seg:
            q_segment_ids = jax.lax.broadcast_in_dim(
                q_seg_pad, (batch_size, NUM_SUBLANES, q_padded_len), (0, 2)
            )
            q_seg_spec = pl.BlockSpec(
                (1, NUM_SUBLANES, q_padded_len),
                lambda b, h, qi, *_: (b, 0, 0),
            )
        else:
            q_segment_ids = jax.lax.broadcast_in_dim(
                q_seg_pad, (batch_size, q_padded_len, NUM_LANES), (0, 1)
            )
            q_seg_spec = pl.BlockSpec(
                (1, block_q, NUM_LANES),
                lambda b, h, qi, *_: (b, qi, 0),
            )
        kv_segment_ids = jax.lax.broadcast_in_dim(
            segment_ids.kv, (batch_size, NUM_SUBLANES, kv_seq_len), (0, 2)
        )
        kv_seg_spec = pl.BlockSpec(
            (1, NUM_SUBLANES, kv_seq_len),
            lambda b, h, qi, *_: (b, 0, 0),
        )

    grid = (batch_size, num_heads, nq)
    in_specs = [
        pl.BlockSpec((1, 1, block_q, head_dim), lambda b, h, qi, *_: (b, h, qi, 0)),
        pl.BlockSpec((1, 1, kv_seq_len, head_dim), lambda b, h, qi, *_: (b, h, 0, 0)),
        pl.BlockSpec((1, 1, kv_seq_len, v_dim), lambda b, h, qi, *_: (b, h, 0, 0)),
        q_seg_spec,
        kv_seg_spec,
    ]
    out_specs = pl.BlockSpec(
        (1, 1, block_q, head_dim), lambda b, h, qi, *_: (b, h, qi, 0)
    )

    scratch_shapes = [
        pltpu.VMEM((sub_q, MIN_BLOCK_SIZE), jnp.float32),
        pltpu.VMEM((sub_q, v_dim), jnp.float32),
    ]
    if not fuse_psum:
        scratch_shapes.append(pltpu.VMEM((sub_q, MIN_BLOCK_SIZE), jnp.float32))

    kernel_fn = functools.partial(
        _std_bf16_vmem_kernel,
        causal=causal,
        scale_log2=float(sm_scale) * _LOG2E,
        block_q=block_q,
        sub_q=sub_q,
        fine_bk=fine_bk,
        sub_bk=sub_bk,
        unroll_full=int(unroll_full),
        compact_q_seg=bool(compact_q_seg),
        fuse_psum=fuse_psum,
        kv_seq_len=kv_seq_len,
        kv_full_len=kv_full_len,
        rem_kv=rem_kv,
        tail_bk=tail_bk,
        has_seg=has_seg,
        mask_value=DEFAULT_MASK_VALUE,
    )

    kernel_name = (
        f"fa2_stdv8_q{q_seq_len}_k{kv_seq_len}_d{head_dim}"
        f"_u{int(unroll_full)}_cq{int(compact_q_seg)}"
        f"_bq{block_q}_sq{sub_q}_fbk{fine_bk}_sbk{sub_bk}"
        f"_seg{int(has_seg)}_c{int(causal)}"
    )
    return pl.pallas_call(
        kernel_fn,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=grid,
            in_specs=in_specs,
            out_specs=out_specs,
            scratch_shapes=scratch_shapes,
        ),
        out_shape=jax.ShapeDtypeStruct(shape=q.shape, dtype=q.dtype),
        debug=debug,
        name=kernel_name,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "parallel"),
            vmem_limit_bytes=vmem_limit_bytes,
        ),
    )(
        q_meta,
        block_types,
        q,
        k,
        v_in,
        q_segment_ids,
        kv_segment_ids,
    )


# =============================================================================
# Double-Buffered HBM-Streaming Sparse Fallback (for very long kv_seq_len)
# =============================================================================


def _compute_stream_block_sizes(
    q_seq_len: int, kv_seq_len: int
) -> tuple[int, int, int]:
    eff_bq = min(OPT_STREAM_BLOCK_Q, q_seq_len)
    eff_bq = max(MIN_BLOCK_SIZE, (eff_bq // MIN_BLOCK_SIZE) * MIN_BLOCK_SIZE)
    eff_bkm = min(OPT_STREAM_BLOCK_K_MAJOR, kv_seq_len)
    eff_bkm = max(MIN_BLOCK_SIZE, (eff_bkm // MIN_BLOCK_SIZE) * MIN_BLOCK_SIZE)
    eff_bk = min(OPT_STREAM_BLOCK_K, eff_bkm)
    eff_bk = max(MIN_BLOCK_SIZE, (eff_bk // MIN_BLOCK_SIZE) * MIN_BLOCK_SIZE)
    while eff_bkm % eff_bk != 0 and eff_bk > MIN_BLOCK_SIZE:
        eff_bk -= MIN_BLOCK_SIZE
    if eff_bkm % eff_bk != 0:
        eff_bk = eff_bkm
    return eff_bq, eff_bkm, eff_bk


def _build_stream_sparse_schedule(
    batch_size: int,
    q_seq_len: int,
    kv_seq_len: int,
    segment_ids: SegmentIds | None,
    causal: bool,
    block_q: int,
    block_k_major: int,
):
    nq = pl.cdiv(q_seq_len, block_q)
    n_full_kv = kv_seq_len // block_k_major
    kv_full_len = n_full_kv * block_k_major
    rem_kv = kv_seq_len - kv_full_len

    q_min = q_max = None
    if segment_ids is not None:
        pad_q = nq * block_q - q_seq_len
        q_seg = (
            jnp.pad(segment_ids.q, ((0, 0), (0, pad_q)), mode="edge")
            if pad_q > 0
            else segment_ids.q
        )
        q_seg_blocks = q_seg.reshape(batch_size, nq, block_q)
        q_min = jnp.min(q_seg_blocks, axis=-1)
        q_max = jnp.max(q_seg_blocks, axis=-1)
        kv_seg_blocks = segment_ids.kv[:, :kv_full_len].reshape(
            batch_size, n_full_kv, block_k_major
        )
        kv_min = jnp.min(kv_seg_blocks, axis=-1)
        kv_max = jnp.max(kv_seg_blocks, axis=-1)
        disjoint = (q_max[:, :, None] < kv_min[:, None, :]) | (
            q_min[:, :, None] > kv_max[:, None, :]
        )
        seg_all_equal = (
            (q_min[:, :, None] == q_max[:, :, None])
            & (kv_min[:, None, :] == kv_max[:, None, :])
            & (q_min[:, :, None] == kv_min[:, None, :])
        )
    else:
        disjoint = jnp.zeros((batch_size, nq, n_full_kv), dtype=jnp.bool_)
        seg_all_equal = jnp.ones((batch_size, nq, n_full_kv), dtype=jnp.bool_)

    if causal:
        q_row_end = jnp.minimum(
            (jnp.arange(nq, dtype=jnp.int32) + 1) * block_q - 1, q_seq_len - 1
        )
        q_row_start = jnp.arange(nq, dtype=jnp.int32) * block_q
        kv_col_start = jnp.arange(n_full_kv, dtype=jnp.int32) * block_k_major
        kv_col_end = (jnp.arange(n_full_kv, dtype=jnp.int32) + 1) * block_k_major - 1
        causal_empty = q_row_end[None, :, None] < kv_col_start[None, None, :]
        causal_full = q_row_start[None, :, None] >= kv_col_end[None, None, :]
        disjoint = disjoint | causal_empty
        is_full = seg_all_equal & causal_full
    else:
        is_full = seg_all_equal

    active = ~disjoint
    block_types = jnp.where(active, jnp.where(is_full, 2, 1), 0).astype(jnp.int32)

    kv_arange = jnp.broadcast_to(
        jnp.arange(n_full_kv, dtype=jnp.int32)[None, None, :],
        (batch_size, nq, n_full_kv),
    )
    sort_keys = jnp.where(active, kv_arange, n_full_kv + kv_arange)
    order = jnp.argsort(sort_keys, axis=-1).astype(jnp.int32)
    active_kv_indices = jnp.take_along_axis(kv_arange, order, axis=-1).astype(jnp.int32)
    active_block_types = jnp.take_along_axis(block_types, order, axis=-1).astype(
        jnp.int32
    )
    active_kv_counts = jnp.sum(active.astype(jnp.int32), axis=-1)

    if rem_kv > 0:
        if segment_ids is not None:
            assert q_min is not None and q_max is not None
            tail_seg = segment_ids.kv[:, kv_full_len:]
            tail_min = jnp.min(tail_seg, axis=-1)
            tail_max = jnp.max(tail_seg, axis=-1)
            tail_disjoint = (q_max < tail_min[:, None]) | (q_min > tail_max[:, None])
            tail_seg_full = (
                (q_min == q_max)
                & (tail_min[:, None] == tail_max[:, None])
                & (q_min == tail_min[:, None])
            )
        else:
            tail_disjoint = jnp.zeros((batch_size, nq), dtype=jnp.bool_)
            tail_seg_full = jnp.ones((batch_size, nq), dtype=jnp.bool_)

        if causal:
            q_row_end = jnp.minimum(
                (jnp.arange(nq, dtype=jnp.int32) + 1) * block_q - 1, q_seq_len - 1
            )
            q_row_start = jnp.arange(nq, dtype=jnp.int32) * block_q
            tail_causal_empty = q_row_end[None, :] < kv_full_len
            tail_causal_full = q_row_start[None, :] >= (kv_seq_len - 1)
            tail_disjoint = tail_disjoint | tail_causal_empty
            tail_full = tail_seg_full & tail_causal_full
        else:
            tail_full = tail_seg_full

        tail_block_types = jnp.where(
            ~tail_disjoint, jnp.where(tail_full, 2, 1), 0
        ).astype(jnp.int32)
    else:
        tail_block_types = jnp.zeros((batch_size, nq), dtype=jnp.int32)

    return active_kv_counts, active_kv_indices, active_block_types, tail_block_types


def _streaming_sparse_kernel(
    active_kv_counts_ref,
    active_kv_indices_ref,
    active_block_types_ref,
    tail_block_types_ref,
    q_tile_ref,
    k_hbm_ref,
    v_hbm_ref,
    q_seg_tile_ref,
    kv_seg_hbm_ref,
    o_tile_ref,
    *scratch_refs,
    causal: bool,
    scale_log2: float,
    block_q: int,
    block_k_major: int,
    block_k: int,
    kv_seq_len: int,
    rem_kv: int,
    tail_bk: int,
    has_seg: bool,
    mask_value: float,
):
    """Double-buffered HBM-streaming pure-BF16 sparse fallback for very long kv_seq_len."""
    head_dim = q_tile_ref.shape[-1]
    b = pl.program_id(0)
    h = pl.program_id(1)
    qi = pl.program_id(2)

    idx = 0
    m_scratch_ref = scratch_refs[idx]
    idx += 1
    l_scratch_ref = scratch_refs[idx]
    idx += 1
    acc_scratch_ref = scratch_refs[idx]
    idx += 1
    k_vmem = scratch_refs[idx]
    idx += 1
    v_vmem = scratch_refs[idx]
    idx += 1
    k_sems = scratch_refs[idx]
    idx += 1
    v_sems = scratch_refs[idx]
    idx += 1
    if has_seg:
        kv_seg_vmem = scratch_refs[idx]
        idx += 1
        kv_seg_sems = scratch_refs[idx]
        idx += 1
    else:
        kv_seg_vmem = None
        kv_seg_sems = None
    if rem_kv > 0:
        k_tail_vmem = scratch_refs[idx]
        idx += 1
        v_tail_vmem = scratch_refs[idx]
        idx += 1
        kv_seg_tail_vmem = scratch_refs[idx] if has_seg else None
    else:
        k_tail_vmem = None
        v_tail_vmem = None
        kv_seg_tail_vmem = None

    head_dim_repeats, head_dim_rem = divmod(head_dim, MIN_BLOCK_SIZE)
    if head_dim_rem == 0:
        broadcast_head = lambda x: jnp.tile(x, (1, head_dim_repeats))
    else:
        broadcast_head = lambda x: x[:, :head_dim]

    q_raw = q_tile_ref[0, 0]
    q_tile = (q_raw.astype(jnp.float32) * scale_log2).astype(q_raw.dtype)

    m_scratch_ref[...] = jnp.full((block_q, MIN_BLOCK_SIZE), _M_INIT_VALUE, jnp.float32)
    l_scratch_ref[...] = jnp.zeros((block_q, MIN_BLOCK_SIZE), jnp.float32)
    acc_scratch_ref[...] = jnp.zeros((block_q, head_dim), jnp.float32)

    n_active = active_kv_counts_ref[b, qi]

    def _start_kv_dma(step_idx, slot_idx):
        kv_blk = active_kv_indices_ref[b, qi, step_idx]
        kv_start = kv_blk * block_k_major
        pltpu.make_async_copy(
            k_hbm_ref.at[b, h, pl.ds(kv_start, block_k_major), :],
            k_vmem.at[slot_idx],
            k_sems.at[slot_idx],
        ).start()
        pltpu.make_async_copy(
            v_hbm_ref.at[b, h, pl.ds(kv_start, block_k_major), :],
            v_vmem.at[slot_idx],
            v_sems.at[slot_idx],
        ).start()
        if has_seg:
            assert kv_seg_vmem is not None and kv_seg_sems is not None
            btype = active_block_types_ref[b, qi, step_idx]

            @pl.when(btype == 1)
            def _dma_seg():
                pltpu.make_async_copy(
                    kv_seg_hbm_ref.at[b, :, pl.ds(kv_start, block_k_major)],
                    kv_seg_vmem.at[slot_idx],
                    kv_seg_sems.at[slot_idx],
                ).start()

    def _wait_kv_dma(step_idx, slot_idx):
        kv_blk = active_kv_indices_ref[b, qi, step_idx]
        kv_start = kv_blk * block_k_major
        pltpu.make_async_copy(
            k_hbm_ref.at[b, h, pl.ds(kv_start, block_k_major), :],
            k_vmem.at[slot_idx],
            k_sems.at[slot_idx],
        ).wait()
        pltpu.make_async_copy(
            v_hbm_ref.at[b, h, pl.ds(kv_start, block_k_major), :],
            v_vmem.at[slot_idx],
            v_sems.at[slot_idx],
        ).wait()
        if has_seg:
            assert kv_seg_vmem is not None and kv_seg_sems is not None
            btype = active_block_types_ref[b, qi, step_idx]

            @pl.when(btype == 1)
            def _wait_seg():
                pltpu.make_async_copy(
                    kv_seg_hbm_ref.at[b, :, pl.ds(kv_start, block_k_major)],
                    kv_seg_vmem.at[slot_idx],
                    kv_seg_sems.at[slot_idx],
                ).wait()

    def _compute_subtiles(
        k_buf,
        v_buf,
        kv_seg_buf,
        kv_base_pos,
        buf_len: int,
        sub_bk: int,
        apply_mask: bool,
    ):
        bk_repeats = sub_bk // MIN_BLOCK_SIZE
        m_prev = m_scratch_ref[...]
        l_prev = l_scratch_ref[...]
        acc = acc_scratch_ref[...]
        q_seg_local = q_seg_tile_ref[0] if (apply_mask and has_seg) else None

        for start_k in range(0, buf_len, sub_bk):
            k_sub = k_buf[start_k : start_k + sub_bk, :]
            s = jax.lax.dot_general(
                q_tile, k_sub, TRANS_B_DIM_NUMBERS, preferred_element_type=jnp.float32
            )
            if apply_mask:
                mask = None
                if has_seg:
                    q_seg_tile = jnp.tile(q_seg_local, (1, bk_repeats))
                    kv_seg_sub = kv_seg_buf[:1, start_k : start_k + sub_bk]
                    mask = jnp.equal(q_seg_tile, kv_seg_sub)
                if causal:
                    mask_shape = (block_q, sub_bk)
                    row_ids = jax.lax.broadcasted_iota(jnp.int32, mask_shape, 0) + (
                        qi * block_q
                    )
                    col_ids = jax.lax.broadcasted_iota(jnp.int32, mask_shape, 1) + (
                        kv_base_pos + start_k
                    )
                    causal_mask = col_ids <= row_ids
                    mask = (
                        causal_mask
                        if mask is None
                        else jnp.logical_and(mask, causal_mask)
                    )
                if mask is not None:
                    s = jnp.where(mask, s, mask_value)

            m_curr = jnp.max(s, axis=1)[:, None]
            m_next = jnp.maximum(m_prev, m_curr)
            p = jnp.exp2(s - jnp.tile(m_next, (1, bk_repeats)))
            alpha = jnp.exp2(m_prev - m_next)
            l_next = alpha * l_prev + jnp.sum(p, axis=1)[:, None]
            v_sub = v_buf[start_k : start_k + sub_bk, :]
            o_curr = jax.lax.dot(
                p.astype(v_sub.dtype), v_sub, preferred_element_type=jnp.float32
            )
            acc = acc * broadcast_head(alpha) + o_curr
            m_prev = m_next
            l_prev = l_next

        m_scratch_ref[...] = m_prev
        l_scratch_ref[...] = l_prev
        acc_scratch_ref[...] = acc

    @pl.when(n_active > 0)
    def _prologue():
        _start_kv_dma(0, 0)

    @pl.loop(0, n_active)
    def _active_kv_loop(step):
        comp_slot = jax.lax.rem(step, 2)
        next_step = step + 1
        next_slot = jax.lax.rem(next_step, 2)

        @pl.when(next_step < n_active)
        def _prefetch_next():
            _start_kv_dma(next_step, next_slot)

        _wait_kv_dma(step, comp_slot)
        kv_blk = active_kv_indices_ref[b, qi, step]
        kv_base_pos = kv_blk * block_k_major
        btype = active_block_types_ref[b, qi, step]

        @pl.when(btype == 2)
        def _run_full():
            _compute_subtiles(
                k_vmem.at[comp_slot],
                v_vmem.at[comp_slot],
                None,
                kv_base_pos,
                block_k_major,
                block_k,
                apply_mask=False,
            )

        @pl.when(btype == 1)
        def _run_partial():
            _compute_subtiles(
                k_vmem.at[comp_slot],
                v_vmem.at[comp_slot],
                kv_seg_vmem.at[comp_slot]
                if (has_seg and kv_seg_vmem is not None)
                else None,
                kv_base_pos,
                block_k_major,
                block_k,
                apply_mask=True,
            )

    if rem_kv > 0:
        tail_type = tail_block_types_ref[b, qi]
        kv_full_len = kv_seq_len - rem_kv

        @pl.when(tail_type > 0)
        def _run_tail():
            pltpu.sync_copy(
                k_hbm_ref.at[b, h, pl.ds(kv_full_len, rem_kv), :],
                k_tail_vmem,
            )
            pltpu.sync_copy(
                v_hbm_ref.at[b, h, pl.ds(kv_full_len, rem_kv), :],
                v_tail_vmem,
            )

            @pl.when(tail_type == 2)
            def _tail_full():
                _compute_subtiles(
                    k_tail_vmem, v_tail_vmem, None, kv_full_len, rem_kv, tail_bk, False
                )

            @pl.when(tail_type == 1)
            def _tail_partial():
                if has_seg:
                    pltpu.sync_copy(
                        kv_seg_hbm_ref.at[b, :, pl.ds(kv_full_len, rem_kv)],
                        kv_seg_tail_vmem,
                    )
                _compute_subtiles(
                    k_tail_vmem,
                    v_tail_vmem,
                    kv_seg_tail_vmem if has_seg else None,
                    kv_full_len,
                    rem_kv,
                    tail_bk,
                    True,
                )

    l_final = l_scratch_ref[...]
    l_inv_safe = jnp.where(l_final == 0.0, 0.0, 1.0 / l_final)
    o_final = acc_scratch_ref[...] * broadcast_head(l_inv_safe)
    o_tile_ref[0, 0] = o_final.astype(o_tile_ref.dtype)


def _flash_attention_streaming_impl(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    segment_ids: SegmentIds | None,
    causal: bool,
    sm_scale: float,
    vmem_limit_bytes: int | None,
    debug: bool,
) -> jax.Array:
    """Launch the double-buffered HBM-streaming fallback pure-BF16 sparse kernel."""
    batch_size, num_heads, q_seq_len, head_dim = q.shape
    _, _, kv_seq_len, _ = k.shape

    block_q, block_k_major, block_k = _compute_stream_block_sizes(q_seq_len, kv_seq_len)
    nq = pl.cdiv(q_seq_len, block_q)
    n_full_kv = kv_seq_len // block_k_major
    rem_kv = kv_seq_len - n_full_kv * block_k_major
    tail_bk = math.gcd(rem_kv, block_k) if rem_kv > 0 else 0
    has_seg = segment_ids is not None

    (
        active_kv_counts,
        active_kv_indices,
        active_block_types,
        tail_block_types,
    ) = _build_stream_sparse_schedule(
        batch_size, q_seq_len, kv_seq_len, segment_ids, causal, block_q, block_k_major
    )

    q_segment_ids = None
    kv_segment_ids = None
    q_seg_spec = None
    kv_seg_spec = None
    if has_seg:
        q_segment_ids = jax.lax.broadcast_in_dim(
            segment_ids.q, (batch_size, q_seq_len, NUM_LANES), (0, 1)
        )
        kv_segment_ids = jax.lax.broadcast_in_dim(
            segment_ids.kv, (batch_size, NUM_SUBLANES, kv_seq_len), (0, 2)
        )
        q_seg_spec = pl.BlockSpec(
            (1, block_q, NUM_LANES), lambda b, h, qi, *_: (b, qi, 0)
        )
        kv_seg_spec = pl.BlockSpec(memory_space=pltpu.HBM)

    grid = (batch_size, num_heads, nq)
    in_specs = [
        pl.BlockSpec((1, 1, block_q, head_dim), lambda b, h, qi, *_: (b, h, qi, 0)),
        pl.BlockSpec(memory_space=pltpu.HBM),
        pl.BlockSpec(memory_space=pltpu.HBM),
        q_seg_spec,
        kv_seg_spec,
    ]
    out_specs = pl.BlockSpec(
        (1, 1, block_q, head_dim), lambda b, h, qi, *_: (b, h, qi, 0)
    )

    scratch_shapes = [
        pltpu.VMEM((block_q, MIN_BLOCK_SIZE), jnp.float32),
        pltpu.VMEM((block_q, MIN_BLOCK_SIZE), jnp.float32),
        pltpu.VMEM((block_q, head_dim), jnp.float32),
        pltpu.VMEM((2, block_k_major, head_dim), k.dtype),
        pltpu.VMEM((2, block_k_major, head_dim), v.dtype),
        pltpu.SemaphoreType.DMA((2,)),
        pltpu.SemaphoreType.DMA((2,)),
    ]
    if has_seg:
        scratch_shapes.extend(
            [
                pltpu.VMEM((2, NUM_SUBLANES, block_k_major), jnp.int32),
                pltpu.SemaphoreType.DMA((2,)),
            ]
        )
    if rem_kv > 0:
        scratch_shapes.extend(
            [
                pltpu.VMEM((rem_kv, head_dim), k.dtype),
                pltpu.VMEM((rem_kv, head_dim), v.dtype),
            ]
        )
        if has_seg:
            scratch_shapes.append(pltpu.VMEM((NUM_SUBLANES, rem_kv), jnp.int32))

    kernel_fn = functools.partial(
        _streaming_sparse_kernel,
        causal=causal,
        scale_log2=float(sm_scale) * _LOG2E,
        block_q=block_q,
        block_k_major=block_k_major,
        block_k=block_k,
        kv_seq_len=kv_seq_len,
        rem_kv=rem_kv,
        tail_bk=tail_bk,
        has_seg=has_seg,
        mask_value=DEFAULT_MASK_VALUE,
    )

    kernel_name = (
        f"fa2_streamv8_q{q_seq_len}_k{kv_seq_len}_d{head_dim}"
        f"_bq{block_q}_bkm{block_k_major}_bk{block_k}_seg{int(has_seg)}_c{int(causal)}"
    )
    return pl.pallas_call(
        kernel_fn,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=4,
            grid=grid,
            in_specs=in_specs,
            out_specs=out_specs,
            scratch_shapes=scratch_shapes,
        ),
        out_shape=jax.ShapeDtypeStruct(shape=q.shape, dtype=q.dtype),
        debug=debug,
        name=kernel_name,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "parallel"),
            vmem_limit_bytes=vmem_limit_bytes,
        ),
    )(
        active_kv_counts,
        active_kv_indices,
        active_block_types,
        tail_block_types,
        q,
        k,
        v,
        q_segment_ids,
        kv_segment_ids,
    )


# =============================================================================
# Top-Level Dispatch & Drop-In flash_attention() API
# =============================================================================


def _flash_attention_k03_opt_impl(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    segment_ids: SegmentIds | None,
    causal: bool,
    sm_scale: float,
    vmem_limit_bytes: int | None,
    debug: bool,
) -> jax.Array:
    """Dispatch to Strict Pure-BF16 Transposed (v8), Single-Step, Standard, or Streaming."""
    _, _, q_seq_len, head_dim = q.shape
    _, _, kv_seq_len, _ = k.shape
    has_seg = segment_ids is not None

    effective_vmem_limit = (
        pltpu.get_tpu_info().vmem_capacity_bytes
        if vmem_limit_bytes is None
        else vmem_limit_bytes
    )

    if head_dim <= MIN_BLOCK_SIZE and head_dim % NUM_SUBLANES == 0:
        # Short-sequence fast path (kv_seq_len <= 1024): zero schedule prep,
        # zero-rescale single-pass S^T + 256-row K-sliced P->O^T (0.031/0.032 ms on Cases 4-5)!
        if kv_seq_len <= 1024:
            return _flash_attention_transposed_single_step_impl(
                q,
                k,
                v,
                segment_ids,
                causal,
                sm_scale,
                vmem_limit_bytes,
                debug,
            )

        block_q, sub_q, fine_bk, sub_bk = _compute_std_vmem_block_sizes(
            q_seq_len,
            kv_seq_len,
            OPT_BLOCK_Q,
            OPT_SUB_Q,
            OPT_FINE_BK,
            OPT_MICRO_BK,
        )
        est_std = _estimate_std_vmem_bytes(
            q.dtype,
            k.dtype,
            head_dim,
            q_seq_len,
            kv_seq_len,
            block_q,
            sub_q,
            has_seg,
            compact_q_seg=bool(OPT_COMPACT_Q_SEG),
        )
        if est_std <= int(effective_vmem_limit * 0.78):
            return _flash_attention_std_vmem_impl(
                q,
                k,
                v,
                segment_ids,
                causal,
                sm_scale,
                vmem_limit_bytes,
                debug,
                block_q=block_q,
                sub_q=sub_q,
                fine_bk=fine_bk,
                sub_bk=sub_bk,
                unroll_full=OPT_UNROLL_FULL,
                compact_q_seg=bool(OPT_COMPACT_Q_SEG),
            )
    else:
        block_q, sub_q, fine_bk, sub_bk = _compute_std_vmem_block_sizes(
            q_seq_len,
            kv_seq_len,
            OPT_STD_BLOCK_Q,
            OPT_STD_SUB_Q,
            OPT_STD_FINE_BK,
            OPT_STD_SUB_BK,
        )
        est_vmem = _estimate_std_vmem_bytes(
            q.dtype,
            k.dtype,
            head_dim,
            q_seq_len,
            kv_seq_len,
            block_q,
            sub_q,
            has_seg,
            compact_q_seg=True,
        )
        if est_vmem <= int(effective_vmem_limit * 0.72):
            return _flash_attention_std_vmem_impl(
                q,
                k,
                v,
                segment_ids,
                causal,
                sm_scale,
                vmem_limit_bytes,
                debug,
                block_q=block_q,
                sub_q=sub_q,
                fine_bk=fine_bk,
                sub_bk=sub_bk,
                unroll_full=1,
                compact_q_seg=True,
            )

    return _flash_attention_streaming_impl(
        q, k, v, segment_ids, causal, sm_scale, vmem_limit_bytes, debug
    )


def _can_use_k03_opt_kernel(
    q,
    k,
    ab,
    block_sizes: BlockSizes | None,
    save_residuals: bool = False,
) -> bool:
    if (
        ab is not None
        or save_residuals
        or block_sizes is not None
        or isinstance(q, jax.ShapeDtypeStruct)
    ):
        return False
    _, _, q_seq_len, head_dim = q.shape
    _, _, kv_seq_len, _ = k.shape
    if q_seq_len < MIN_BLOCK_SIZE or kv_seq_len < MIN_BLOCK_SIZE:
        return False
    if kv_seq_len % MIN_BLOCK_SIZE != 0:
        return False
    if head_dim > MIN_BLOCK_SIZE and head_dim % MIN_BLOCK_SIZE != 0:
        return False
    return True
