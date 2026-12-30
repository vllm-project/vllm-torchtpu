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
"""Wrapper for RPA kernel to match expected interface."""

import dataclasses
import math
from typing import Literal, cast

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.experimental.batched_rpa import (
    configs,
    kernel,
    schedule,
    schedule_cp,
    utils,
)
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# compact_lse="auto" skips decode/small buckets up to 512 tokens
# and falls back above 2 MiB so a single kernel-wide VMEM scratch fits budget.
_COMPACT_LSE_AUTO_MIN_TOKENS = 512
_COMPACT_LSE_MAX_BYTES = 2 * 1024 * 1024


def prepare_inputs(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    q_dtype: jnp.dtype,
    kv_dtype: jnp.dtype,
    k_scale: jax.Array | None = None,
    v_scale: jax.Array | None = None,
    kv_layout: configs.KVLayout = configs.KVLayout.HEAD_ALONG_SUBLANE,
    page_size: int = 128,
) -> tuple[jax.Array, jax.Array]:
    total_q_tokens, actual_num_q_heads, actual_q_head_dim = q.shape
    _, actual_num_kv_heads, actual_kv_head_dim = k.shape
    num_q_heads_per_kv_head = actual_num_q_heads // actual_num_kv_heads

    q_packing = utils.get_dtype_packing(q_dtype)
    kv_packing = utils.get_dtype_packing(kv_dtype)

    aligned_num_q_heads_per_kv_head = utils.align_to(num_q_heads_per_kv_head, q_packing)
    num_lanes = pltpu.get_tpu_info().num_lanes
    num_sublanes = pltpu.get_tpu_info().num_sublanes
    aligned_q_head_dim = utils.align_to(actual_q_head_dim, num_lanes)

    # Compute aligned kv head dimension, accounting for per-token scale if
    # present.
    if kv_layout == configs.KVLayout.SEQ_ALONG_LANE:
        if k_scale is not None and v_scale is not None:
            scale_bits = jax.dtypes.itemsize_bits(k_scale.dtype)
            kv_bits = jax.dtypes.itemsize_bits(kv_dtype)
            num_scale_channels = max(1, scale_bits // kv_bits)
            aligned_kv_head_dim = utils.align_to(
                actual_kv_head_dim + num_scale_channels, num_sublanes * kv_packing
            )
        else:
            aligned_kv_head_dim = utils.align_to(
                actual_kv_head_dim, num_sublanes * kv_packing
            )
    else:
        aligned_kv_head_dim = utils.align_to(actual_kv_head_dim, num_lanes)

    # queries: (T, H, D) -> (T, H_kv, G, D)
    o_hbm_alias_q_hbm = (
        jnp.pad(
            q.reshape(
                total_q_tokens,
                actual_num_kv_heads,
                num_q_heads_per_kv_head,
                actual_q_head_dim,
            ),
            (
                (0, 0),
                (0, 0),
                (0, aligned_num_q_heads_per_kv_head - num_q_heads_per_kv_head),
                (0, aligned_q_head_dim - actual_q_head_dim),
            ),
            constant_values=0,
        )
        .reshape(
            total_q_tokens,
            actual_num_kv_heads,
            aligned_num_q_heads_per_kv_head // q_packing,
            q_packing,
            aligned_q_head_dim,
        )
        .swapaxes(0, 1)
    )

    # Pad keys and values head_dim
    actual_num_kv_heads_x2 = actual_num_kv_heads * 2
    num_kv_heads_x2_aligned = utils.align_to(actual_num_kv_heads_x2, kv_packing)

    if k_scale is not None and v_scale is not None:
        k_scale = k_scale.reshape(total_q_tokens, actual_num_kv_heads)
        v_scale = v_scale.reshape(total_q_tokens, actual_num_kv_heads)

        scale_bits = jax.dtypes.itemsize_bits(k_scale.dtype)
        kv_bits = jax.dtypes.itemsize_bits(k.dtype)
        num_scale_channels = max(1, scale_bits // kv_bits)

        # Bitcast the scale factors to the kv dtype and reshape scale factors to
        # (T, H_kv, num_scale_channels).
        k_scale_split = jax.lax.bitcast_convert_type(k_scale, k.dtype).reshape(
            total_q_tokens, actual_num_kv_heads, num_scale_channels
        )
        v_scale_split = jax.lax.bitcast_convert_type(v_scale, v.dtype).reshape(
            total_q_tokens, actual_num_kv_heads, num_scale_channels
        )

        # k/v have shape (T, H_kv, D) -> (T, H_kv, D + num_scale_channels)
        k = jnp.concatenate([k, k_scale_split], axis=-1)
        v = jnp.concatenate([v, v_scale_split], axis=-1)

        actual_kv_head_dim += num_scale_channels

    if kv_layout == configs.KVLayout.SEQ_ALONG_LANE:
        align_tokens = max(num_lanes, page_size)
        padded_total_tokens = utils.align_to(total_q_tokens, align_tokens)
        new_kv_hbm = (
            jnp.pad(
                jnp.concatenate([k, v], axis=-1).reshape(
                    total_q_tokens, actual_num_kv_heads_x2, actual_kv_head_dim
                ),
                (
                    (0, padded_total_tokens - total_q_tokens),
                    (0, 0),
                    (0, aligned_kv_head_dim - actual_kv_head_dim),
                ),
                constant_values=0,
            )
            .reshape(
                padded_total_tokens,
                actual_num_kv_heads_x2,
                aligned_kv_head_dim // kv_packing,
                kv_packing,
            )
            .transpose(1, 2, 3, 0)
        )
    else:
        new_kv_hbm = jnp.pad(
            jnp.concatenate([k, v], axis=-1).reshape(
                total_q_tokens, actual_num_kv_heads_x2, actual_kv_head_dim
            ),
            (
                (0, 0),
                (0, num_kv_heads_x2_aligned - actual_num_kv_heads_x2),
                (0, aligned_kv_head_dim - actual_kv_head_dim),
            ),
            constant_values=0,
        ).reshape(
            total_q_tokens,
            num_kv_heads_x2_aligned // kv_packing,
            kv_packing,
            aligned_kv_head_dim,
        )
    return o_hbm_alias_q_hbm, new_kv_hbm


def prepare_outputs(out: jax.Array) -> jax.Array:
    kv_heads, max_tokens, q_per_kv_packed, q_packing, d = out.shape
    return out.reshape(kv_heads, max_tokens, q_per_kv_packed * q_packing, d)


def get_kv_cache_shape(
    total_num_pages,
    page_size,
    actual_num_kv_heads,
    actual_head_dim,
    kv_dtype,
    kv_layout: configs.KVLayout = configs.KVLayout.HEAD_ALONG_SUBLANE,
    chip_version: pltpu.ChipVersion = pltpu.ChipVersion.TPU_7X,
    use_per_token_scale: bool = False,
    scale_dtype: jnp.dtype | None = None,
):
    chip_info = pltpu.get_tpu_info_for_chip(chip_version, 1)
    num_lanes, num_sublanes = chip_info.num_lanes, chip_info.num_sublanes
    kv_packing = utils.get_dtype_packing(kv_dtype)
    if kv_layout == configs.KVLayout.SEQ_ALONG_LANE:
        num_scale_channels = 0
        if use_per_token_scale:
            assert scale_dtype is not None
            kv_bits = jax.dtypes.itemsize_bits(kv_dtype)
            scale_bits = jax.dtypes.itemsize_bits(scale_dtype)
            num_scale_channels = max(1, scale_bits // kv_bits)
        base_dim = actual_head_dim + num_scale_channels
        return (
            total_num_pages,
            actual_num_kv_heads * 2,
            utils.align_to(base_dim, num_sublanes * kv_packing) // kv_packing,
            kv_packing,
            page_size,
        )
    return (
        total_num_pages,
        page_size,
        utils.align_to(actual_num_kv_heads * 2, kv_packing) // kv_packing,
        kv_packing,
        utils.align_to(actual_head_dim, num_lanes),
    )


def _is_tpu_8i(tpu_info) -> bool:
    """Returns True on TPU v8i.

    Accepts an enum or a string, since the unit tests mock chip_version with a
    plain string and a strict `==` against the enum would never match.
    """
    return tpu_info.generation == 8 and tpu_info.chip_version in (
        pltpu.ChipVersion.TPU_8I,
        "v8i",
        "8i",
    )


def calculate_block_sizes(
    model_cfgs: configs.ModelConfigs,
    serve_cfgs: configs.ServingConfigs,
    vmem_limit_bytes: int,
    decode_query_size: int = 1,
) -> tuple[configs.BlockSizes, configs.BlockSizes]:
    """Calculate optimal block size for decode and prefill."""

    tpu_info = pltpu.get_tpu_info()
    num_lanes = tpu_info.num_lanes
    mxu_column_size = tpu_info.mxu_column_size

    # Calculate aligned model dimensions.
    aligned_head_dim = utils.align_to(model_cfgs.head_dim, num_lanes)
    aligned_num_q_heads_per_kv_head = utils.align_to(
        model_cfgs.num_q_heads_per_kv_head, serve_cfgs.packing_q
    )
    aligned_num_q_heads = aligned_num_q_heads_per_kv_head * model_cfgs.num_kv_heads
    aligned_num_q_heads_per_kv_head_out = utils.align_to(
        model_cfgs.num_q_heads_per_kv_head, serve_cfgs.packing_out
    )
    aligned_num_q_heads_out = (
        aligned_num_q_heads_per_kv_head_out * model_cfgs.num_kv_heads
    )

    if serve_cfgs.kv_layout == configs.KVLayout.SEQ_ALONG_LANE:
        aligned_num_kv_heads_x2 = model_cfgs.num_kv_heads * 2
    else:
        bkv_stride = pl.cdiv(model_cfgs.num_kv_heads * 2, serve_cfgs.packing_kv)
        if utils.has_bank_conflicts(bkv_stride):
            bkv_stride += 1
        aligned_num_kv_heads_x2 = bkv_stride * serve_cfgs.packing_kv

    q_bytes = jax.dtypes.itemsize_bits(serve_cfgs.dtype_q) / 8
    kv_bytes = jax.dtypes.itemsize_bits(serve_cfgs.dtype_kv) / 8
    out_bytes = jax.dtypes.itemsize_bits(serve_cfgs.dtype_out) / 8

    is_packed_fp4 = serve_cfgs.dtype_kv == jnp.uint8
    physical_kv_head_dim = model_cfgs.head_dim
    if is_packed_fp4:
        physical_kv_head_dim = physical_kv_head_dim // 2

    num_sublanes = tpu_info.num_sublanes
    packing_kv = serve_cfgs.packing_kv

    if serve_cfgs.kv_layout == configs.KVLayout.SEQ_ALONG_LANE:
        num_scale_channels = serve_cfgs.scale_channels
        base_dim = physical_kv_head_dim + num_scale_channels
        aligned_kv_head_dim_val = utils.align_to(base_dim, num_sublanes * packing_kv)
    else:
        aligned_kv_head_dim_val = utils.align_to(model_cfgs.head_dim, num_lanes)

    def calculate_vmem_usage(batch_size: int, bq_sz: int, bkv_sz: int) -> int:
        """Given tile size, calculate VMEM usage of the kernel."""

        # Step 1: Calculate buffer sizes.

        # Calculate size bq & bkv arrays for a single buffer.
        bq_array_size = bq_sz * aligned_num_q_heads * aligned_head_dim
        vmem_bkv_sz = bkv_sz
        if serve_cfgs.kv_layout == configs.KVLayout.SEQ_ALONG_LANE:
            # Allocate extra buffer to perform lane stitching. Must match
            # RpaConfigs.kv_vmem_lanes.
            vmem_bkv_sz += 2 * num_lanes
        bkv_array_size = vmem_bkv_sz * aligned_num_kv_heads_x2 * aligned_kv_head_dim_val

        # Get output buffer size as well (padded to dtype_out packing).
        bo_array_size = bq_sz * aligned_num_q_heads_out * aligned_head_dim

        # Convert to bytes.
        bq_bytes = bq_array_size * q_bytes
        bkv_bytes = bkv_array_size * kv_bytes
        bo_bytes = bo_array_size * out_bytes

        # Account for multiple buffers. These counts are fixed by the pipeline; see
        # `configs.NUM_INPUT_SLOTS` / `configs.NUM_OUTPUT_SLOTS`.
        bq_bytes *= configs.NUM_INPUT_SLOTS
        bkv_bytes *= configs.NUM_INPUT_SLOTS
        bo_bytes *= configs.NUM_OUTPUT_SLOTS

        # Sum up all buffer memory usage (scales are co-located inside bkv_bytes).
        buffer_bytes = bq_bytes + bkv_bytes + bo_bytes

        if serve_cfgs.return_lse and not serve_cfgs.compact_lse:
            lse_array_size = bq_sz * aligned_num_q_heads_out * num_lanes
            lse_bytes = lse_array_size * out_bytes * 2
            buffer_bytes += lse_bytes

        # Step 2: Calculate worst case memory usage during computation.

        # Calculate the size of loaded bq and bkv size.
        loaded_bq_size = bq_sz * model_cfgs.num_q_heads * aligned_head_dim
        loaded_bkv_size = bkv_sz * model_cfgs.num_kv_heads * aligned_head_dim

        # Calculate peak memory requirement of otuput - which is attention weight.
        qk_size = bq_sz * bkv_sz * model_cfgs.num_q_heads

        # Convert to bytes.
        loaded_bq_bytes = loaded_bq_size * q_bytes
        compute_kv_bytes = kv_bytes
        loaded_bkv_bytes = loaded_bkv_size * compute_kv_bytes
        qk_bytes = qk_size * out_bytes

        # Calculate VMEM contribution of active unpacked scale arrays during
        # compute. Note: since flash_attention consumes quantized k/v directly
        # along with our active k_scale and v_scale tensors (no upfront dequantized
        # intermediate copy), we only need to account for unpacked k_scale + v_scale
        # during compute.
        loaded_scale_bytes = 0
        if serve_cfgs.per_token_scale:
            assert serve_cfgs.per_token_scale_dtype is not None
            scale_bits = jax.dtypes.itemsize_bits(serve_cfgs.per_token_scale_dtype)
            scale_bytes = scale_bits // 8
            # Active k_scale and v_scale each have shape (num_kv_heads, bkv_sz)
            loaded_scale_bytes = 2 * bkv_sz * model_cfgs.num_kv_heads * scale_bytes

        # Sum up all compute memory usage.
        compute_bytes = (
            loaded_bq_bytes + loaded_bkv_bytes + qk_bytes + loaded_scale_bytes
        )

        # Step 3: Sum up all memory usage.
        total_bytes = buffer_bytes + compute_bytes

        # Account for batch size.
        total_bytes *= batch_size

        # Online-softmax scratch (m, l, and the output accumulator)
        lm_array_size = (
            model_cfgs.num_kv_heads * bq_sz * aligned_num_q_heads_per_kv_head
        )
        acc_array_size = (
            model_cfgs.num_kv_heads * bq_sz * aligned_num_q_heads_per_kv_head
        )
        # m and l scratches share the same shape.
        scratch_bytes = (2 * lm_array_size + acc_array_size) * out_bytes
        if serve_cfgs.return_lse and serve_cfgs.compact_lse:
            # Kernel-wide single compact LSE buffer (not scaled by batch_size).
            compact_shape = configs.get_lse_compact_shape(
                serve_cfgs.total_q_tokens,
                model_cfgs.num_kv_heads,
                aligned_num_q_heads_per_kv_head_out,
                num_lanes,
            )
            scratch_bytes += math.prod(compact_shape) * out_bytes
        total_bytes += scratch_bytes

        return total_bytes

    def calculate_compute_buffer_time(
        batch_size: int, bq_c_sz: int, bkv_sz: int
    ) -> int:
        """Calculate computational complexity of a single compute block."""

        num_k_rows = pl.cdiv(bkv_sz, mxu_column_size)
        num_k_cols = pl.cdiv(model_cfgs.head_dim, mxu_column_size)
        num_k = num_k_rows * num_k_cols
        num_muls = bq_c_sz * num_k * model_cfgs.num_q_heads

        return batch_size * num_muls

    def find_best_block_sizes(
        max_batch_size: int,
        fixed_bq_sz: int | None = None,
        max_bkv_sz: int | None = None,
    ) -> configs.BlockSizes:
        """Loop through different block sizes to find the most optimal one."""

        # Even if we loose some potential performance, we want to avoid OOM at all
        # costs. Therefore, we conservatively only use 80% of the VMEM budget.
        capped_vmem_limit_bytes = vmem_limit_bytes * 0.8

        # To maximize MXU, we want bkv_sz to be at least MXU size, and always a
        # multiple of page_size so k_idx * bkv_sz aligns with k_idx * bkv_p.
        bkv_default = utils.align_to(mxu_column_size, serve_cfgs.page_size)
        bkv_sz = bkv_stride = bkv_default
        if fixed_bq_sz is None:
            bq_sz = bq_stride = bkv_sz
        else:
            bq_sz = fixed_bq_sz
            bq_stride = 0
        batch_size = max_batch_size

        # Step 1: Lower batch_size if even the smallest bq and bkv size can trigger
        # OOM.

        # If current batch size triggers OOM, decrease batch size until the kernel
        # fits within VMEM limit.
        while (
            batch_size > 1
            and calculate_vmem_usage(batch_size, bq_sz, bkv_sz)
            > capped_vmem_limit_bytes
        ):
            batch_size -= 1

        # Indicates OOM was triggered even when batch_size=1.
        # NOTE: If the function does not exit at this point even when the value is
        # zero, it will trigger infinite loop at the next while loop.
        if batch_size == 0:
            raise ValueError("Cannot find batch size that fits within VMEM limit.")

        # Step 2: Increase block sizes until the kernel is unable to fit into VMEM.
        max_seq_len = serve_cfgs.pages_per_seq * serve_cfgs.page_size
        while (
            calculate_vmem_usage(batch_size, bq_sz, bkv_sz) < capped_vmem_limit_bytes
            and bkv_sz <= max_seq_len
            and bkv_sz <= 4096  # TEMP PATCH
        ):
            # Unless bq is a fixed value, we want to ensure bq size is the same as bkv
            # size. When using causal masking, if bq size is larger than bkv size,
            # entire kv tile can be masked out for some query tokens. Similarly, if
            # bkv size is larger than bq size, entire query tile can be masked out for
            # some kv tokens.
            bkv_sz += bkv_stride
            bq_sz += bq_stride

        # Rollback one step since the last attempted value triggered OOM.
        if bkv_sz > bkv_stride:
            bkv_sz -= bkv_stride
            if fixed_bq_sz is None:
                bq_sz -= bq_stride

        # Apply the caller's cap after rollback (a multiple of bkv_stride).
        if max_bkv_sz is not None and bkv_sz > max_bkv_sz:
            bkv_sz = max_bkv_sz
            if fixed_bq_sz is None:
                bq_sz = max_bkv_sz

        # Indicates OOM was triggered from the starting bkv size.
        if bkv_sz == 0:
            raise ValueError("Cannot find block sizes that fit within VMEM limit.")

        # Step 3: Given current tile size, calculate compute tile size.

        # Threshold value based on hardware generation and precision.
        is_8bit = jnp.dtype(
            serve_cfgs.dtype_q
        ).itemsize == 1 or serve_cfgs.use_fp8_compute(
            is_decode=(fixed_bq_sz is not None)
        )

        match tpu_info.generation:
            case 8 if _is_tpu_8i(tpu_info):
                threshold = 800
            case 7:
                threshold = 1500
            case _:
                threshold = 1500

        if is_8bit:
            # Clamp flops_ratio to [1, 3]: prevents threshold=0 on chips without
            # native FP8 MXU, and avoids collapsing bq_c_sz == bq_sz (losing
            # QK/PV pipelining and inflating peak VMEM) on high FP8/BF16 ratio
            # chips where VPU softmax stays at 1x rate.
            flops_ratio = min(
                3,
                max(1, tpu_info.fp8_ops_per_second // tpu_info.bf16_ops_per_second),
            )
            threshold *= flops_ratio
        num_bq_c = 1
        last_valid_bq_c_sz = bq_c_sz = bq_sz
        bq_c_rem = 0

        while (
            calculate_compute_buffer_time(batch_size, bq_c_sz, bkv_sz) > threshold
            or bq_c_rem != 0
        ) and num_bq_c < bq_sz:
            if bq_c_rem == 0:
                last_valid_bq_c_sz = bq_c_sz
            num_bq_c += 1
            bq_c_sz, bq_c_rem = divmod(bq_sz, num_bq_c)

        return configs.BlockSizes(
            bq_sz=bq_sz,
            bq_c_sz=last_valid_bq_c_sz,
            bkv_sz=bkv_sz,
            batch_size=batch_size,
        )

    # Fixed value based on experimental results.
    decode_batch_size = 8
    prefill_batch_size = 2

    # Decode visits about bkv_sz + W - 1 KV rows per sequence, so growing decode
    # bkv_sz past W // 2 mostly adds masked MXU rows. Gated to the measured
    # case: TPU v7x with W=1024 (Gemma 4).
    decode_max_bkv_sz: int | None = None
    if tpu_info.generation == 7 and model_cfgs.sliding_window == 1024:
        decode_bkv_stride = utils.align_to(mxu_column_size, serve_cfgs.page_size)
        decode_max_bkv_sz = utils.align_to(
            max(decode_bkv_stride, model_cfgs.sliding_window // 2),
            decode_bkv_stride,
        )

    # NEW_TOKENS_ONLY tiles attend only this step's new tokens, causally.
    min_bkv_sz = utils.align_to(mxu_column_size, serve_cfgs.page_size)
    prefill_max_bkv_sz: int | None = None
    if serve_cfgs.attention_scope == configs.AttentionScope.NEW_TOKENS_ONLY:
        new_tokens_bkv_sz = utils.align_to(
            max(mxu_column_size, decode_query_size), serve_cfgs.page_size
        )
        decode_max_bkv_sz = min(
            decode_max_bkv_sz or new_tokens_bkv_sz, new_tokens_bkv_sz
        )
        prefill_max_bkv_sz = 2 * min_bkv_sz

    decode_block_sizes = find_best_block_sizes(
        decode_batch_size, decode_query_size, max_bkv_sz=decode_max_bkv_sz
    )
    prefill_block_sizes = find_best_block_sizes(
        prefill_batch_size, max_bkv_sz=prefill_max_bkv_sz
    )
    # The DCP cache pass gathers every rank's q heads, so VMEM may hold only
    # minimum tiles for prefill_batch_size sequences; one sequence per step with
    # a larger tile then runs fewer, larger steps.
    if (
        serve_cfgs.attention_scope == configs.AttentionScope.CACHE_ONLY
        and prefill_block_sizes.bkv_sz <= min_bkv_sz
    ):
        single = find_best_block_sizes(1, max_bkv_sz=prefill_max_bkv_sz)
        if single.bkv_sz > prefill_block_sizes.bkv_sz:
            prefill_block_sizes = single

    return decode_block_sizes, prefill_block_sizes


@jax.jit(
    static_argnames=(
        "sm_scale",
        "sliding_window",
        "soft_cap",
        "mask_value",
        "use_per_token_scale",
        "per_token_scale_dtype",
        "q_scale",
        "k_scale",
        "v_scale",
        "chunk_prefill_size",
        "decode_block_sizes",
        "prefill_block_sizes",
        "vmem_limit_bytes",
        "debug_mode",
        "out_dtype",
        "use_causal_mask",
        "skip_kv_update",
        "update_kv_cache",
        "kv_layout",
        "decode_query_size",
        "cp_group_size",
        "attention_scope",
        "return_lse",
        "compact_lse",
        "mask_invalid_v",
        "return_raw_output",
        "init_lse",
        "fp8_mode",
        "cache_run_ratio",
        "skip_empty_modes",
        "skip_interior_masks",
        "defer_v_load",
        "trim_sched_flush",
        "dcp_new_partition_bkv",
        "mixed_cache_skip_masks",
        "mixed_cache_carry_only",
        "mixed_cache_qc64",
        "direct_fp8_q_qc64",
        "q_compute_dtype",
    ),
    # Donation of transient inputs can fail for some runtime buffer layouts in
    # the experimental tuning path. Keep donation only for kv_cache, which is
    # the intended long-lived mutable state.
    donate_argnames=("kv_cache",),
)
def ragged_paged_attention(
    queries: jax.Array,
    keys: jax.Array,
    values: jax.Array,
    kv_cache: jax.Array,
    kv_lens: jax.Array,
    page_indices: jax.Array,
    cu_q_lens: jax.Array,
    distribution: jax.Array,
    *,
    sm_scale: float = 1.0,
    sliding_window: int | None = None,
    soft_cap: float | None = None,
    mask_value: float | None = None,
    use_per_token_scale: bool = False,
    per_token_scale_dtype: jnp.dtype | None = None,
    q_scale: float | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
    dynamic_k_scale: jax.Array | None = None,
    dynamic_v_scale: jax.Array | None = None,
    chunk_prefill_size: int | None = None,
    decode_block_sizes: configs.BlockSizes | None = None,
    prefill_block_sizes: configs.BlockSizes | None = None,
    vmem_limit_bytes: int | None = None,
    debug_mode: bool = False,
    out_dtype: jnp.dtype | None = None,
    use_causal_mask: bool = True,
    skip_kv_update: bool = False,
    update_kv_cache: bool | None = None,
    kv_layout: configs.KVLayout = configs.KVLayout.HEAD_ALONG_SUBLANE,
    decode_query_size: int = 1,
    cp_group_size: int | None = None,
    cp_rank: jax.Array | None = None,
    attention_scope: configs.AttentionScope = configs.AttentionScope.FULL,
    return_lse: bool = False,
    compact_lse: bool | Literal["auto"] = False,
    mask_invalid_v: bool | None = None,
    prepared_inputs: tuple[jax.Array, jax.Array] | None = None,
    return_raw_output: bool = False,
    init_lse: bool = True,
    fp8_mode: str | None = None,
    cache_run_ratio: int = 1,
    skip_empty_modes: bool = False,
    skip_interior_masks: bool = False,
    defer_v_load: bool = False,
    trim_sched_flush: bool = False,
    dcp_new_partition_bkv: int | None = None,
    mixed_cache_skip_masks: bool = False,
    mixed_cache_carry_only: bool = False,
    mixed_cache_qc64: bool = False,
    direct_fp8_q_qc64: bool = True,
    q_compute_dtype: jnp.dtype | None = None,
) -> tuple[jax.Array, jax.Array] | tuple[jax.Array, jax.Array, jax.Array]:
    """Perform batched ragged paged attention.

    Args:
        queries: [max_num_tokens, num_q_heads, head_dim]. Output of q projection.
        keys: [max_num_tokens, num_kv_heads, head_dim]. Output of k projection,
            in kv_cache's dtype (quantized by the caller for a quantized cache).
        values: [max_num_tokens, num_kv_heads, head_dim]. Output of v projection,
            in kv_cache's dtype.
        kv_cache: [num_pages, page_size, cdiv(num_kv_heads * 2, kv_packing),
            kv_packing, head_dim]. Stores existing kv cache data where k & vs are
            concatenated along num kv heads dim.
        kv_lens: [max_num_seqs]. Existing kv cache length of each sequence.
        page_indices: [max_num_seqs * pages_per_seqs]. kv cache page table of each
            sequence.
        cu_q_lens: [max_num_seqs + 1]. Cumulative sum of each sequence's query
            length. queries[a:b], keys[a:b], and values[a:b] where a=cu_q_lens[i] and
            b=cu_q_lens[i+1] represents q/k/v of sequence i.
        distribution: [3]. Cumulative sum of number of decode, prefill, and mixed
            sequences (cumulative end indices for decode, prefill-only, and mixed).
            The prefill-only segment is handled by the mixed kernel call.
            distribution[2] represents total number of sequences.
        sm_scale: Softmax scale value.
        sliding_window: Size of sliding window (also known as local attention). kvs
            outside of the window is not fetched from hbm and masked out during
            computation.
        soft_cap: Cap values of softmax inputs.
        mask_value: Value to use for causal masking. Defaults to smallest
            representable value of the activation dtype.
        use_per_token_scale: Whether to use per-token quantization.
        per_token_scale_dtype: Dtype of per-token scale. Defaults to None.
        q_scale: Quantization scale value of queries.
        k_scale: Per-tensor quantization scale value of keys.
        v_scale: Per-tensor quantization scale value of values.
        dynamic_k_scale: Per-token quantization scale value of keys.
        dynamic_v_scale: Per-token quantization scale value of values.
        chunk_prefill_size: Not used.
        decode_block_sizes: Kernel block size to use during decode.
        prefill_block_sizes: Kernel block size to use during prefill.
        vmem_limit_bytes: VMEM size limit of the kernel. Defaults to maximum VMEM
            size of the hardware.
        debug_mode: Not used.
        out_dtype: Dtype of output. Defaults to dtype of queries.
        use_causal_mask: If False, every query attends to all of its sequence's
            KV, including later tokens of the same step; a sliding window then
            is symmetric (|q - k| < sliding_window). Not supported with
            cp_group_size or a non-FULL attention_scope.
        skip_kv_update: If True, don't write keys/values back to kv_cache
            (KV-share). All kv, including this step's tokens, is read from kv_cache.
        update_kv_cache: If set, overrides skip_kv_update (update_kv_cache=False
            is the same as skip_kv_update=True). None (default) uses skip_kv_update.
        decode_query_size: Number of query tokens in decode (1 by default, can be
            higher in case of speculative decoding).
        cp_group_size: Size of the context parallelism (CP) group. KV cache is
            sharded across devices in this group. Defaults to None.
        cp_rank: Rank of the current device within the CP group, which determine
            the token ownership. Defaults to None.
        attention_scope: Which KV positions to attend to. FULL attends all
            positions, CACHE_ONLY skips new tokens, NEW_TOKENS_ONLY skips cached
            tokens. Defaults to FULL.
        return_lse: If True, return log-sum-exp (lse) values along with the
            output. Defaults to False.
        compact_lse: Controls compact 3D `[blks, kv_h * aq, num_lanes]` LSE
            storage when `return_lse=True`. `False` uses the padded 5D LSE
            layout; `"auto"` enables compact LSE for buckets with more than
            `_COMPACT_LSE_AUTO_MIN_TOKENS` tokens when the buffer fits within
            `_COMPACT_LSE_MAX_BYTES` (falling back with a warning if exceeded);
            `True` forces compact LSE and raises `ValueError` if it exceeds
            `_COMPACT_LSE_MAX_BYTES`.
        mask_invalid_v: If True, zero out invalid V token slices before the pv
            matmul so NaNs in unused VMEM or shared new-KV pages cannot propagate via
            0.0 * NaN. Defaults to None (True for SEQ_ALONG_LANE, False for
            HEAD_ALONG_SUBLANE).
        prepared_inputs: (q_hbm, new_kv_hbm), exactly as prepare_inputs returns
            them for the same arguments. If set, queries/keys/values are used
            only for their shapes and dtypes, and dynamic_k_scale /
            dynamic_v_scale must be None (prepare_inputs applies them).
        return_raw_output: If True, return the kernel's output buffer as is,
            without prepare_outputs, slicing or reshaping.
        fp8_mode: Optional FP8 compute mode override ("off", "prefill",
            or "all"). Defaults to TPU_BATCHED_RPA_FP8_MODE.
        dcp_new_partition_bkv: Optional logical KV partition width (4096) for
            DCP NEW_TOKENS_ONLY decode. When 4096 and all eligibility checks
            pass, DECODE shrinks its physical KV window to 512 tokens while
            preserving the 4096 logical partition.

    Returns:
        out: [max_num_tokens, num_q_heads, head_dim]. Output of self attention.
            With return_raw_output=True, the kernel's buffer instead:
            [num_kv_heads, max_num_tokens, q_per_kv // out_packing, out_packing,
            head_dim], with q_per_kv and head_dim padded; the pad heads and
            lanes are not meaningful.
        new_kv_cache: [num_pages, page_size, cdiv(num_kv_heads * 2, kv_packing),
            kv_packing, head_dim]. Result of new kv cache where k & vs are
            concatenated along num kv heads dim.
        lse (only when return_lse=True): [max_num_tokens, num_q_heads].
            Log-sum-exp values (m + log(l)) for each query token and head,
            needed for merging partial attention results in CP.
    """

    if chunk_prefill_size is not None:
        raise ValueError("Specifying chunk prefill size is not supported.")
    if debug_mode:
        raise ValueError("Debug mode is not supported.")
    if prepared_inputs is not None and (
        dynamic_k_scale is not None or dynamic_v_scale is not None
    ):
        raise ValueError(
            "prepared_inputs already has the KV scales applied by prepare_inputs;"
            " dynamic_k_scale / dynamic_v_scale must be None."
        )
    # The kernel writes the new K/V into the cache without a cast; Mosaic would
    # refuse a mismatch only when lowering for the TPU, with a DMA type error.
    if not (keys.dtype == values.dtype == kv_cache.dtype):
        raise ValueError(
            f"Batched RPA kernel: keys ({keys.dtype}) and values ({values.dtype})"
            f" must have the KV cache's dtype ({kv_cache.dtype}); the kernel"
            " writes them to the cache without a cast, so quantize them to it"
            " first."
        )

    # update_kv_cache (as passed by tpu-inference) overrides skip_kv_update when
    # set; update_kv_cache=False (KV-share) is the same as skip_kv_update=True.
    if update_kv_cache is not None:
        skip_kv_update = not update_kv_cache

    if out_dtype is None:
        out_dtype = queries.dtype
    if mask_value is None:
        mask_value = cast(float, jnp.finfo(out_dtype).min)
    if vmem_limit_bytes is None:
        vmem_limit_bytes = cast(int, pltpu.get_tpu_info().vmem_capacity_bytes)
    max_num_seqs = kv_lens.shape[0]
    if kv_layout == configs.KVLayout.SEQ_ALONG_LANE:
        page_size = kv_cache.shape[4]
    else:
        page_size = kv_cache.shape[1]

    total_q_tokens = queries.shape[0]
    num_q_heads = queries.shape[1]
    head_dim = queries.shape[2]
    num_kv_heads = keys.shape[1]
    num_page_indices = page_indices.shape[0]

    resolved_fp8_mode = envs.TPU_BATCHED_RPA_FP8_MODE if fp8_mode is None else fp8_mode

    if cache_run_ratio < 1:
        raise ValueError(f"cache_run_ratio must be >= 1, got {cache_run_ratio}")
    if cache_run_ratio > 1 and attention_scope == configs.AttentionScope.CACHE_ONLY:
        if mask_invalid_v is False:
            raise ValueError(
                "cache_run_ratio > 1 requires mask_invalid_v=True for whole-page "
                "CACHE_ONLY reads so tail padding cannot propagate NaNs."
            )
        mask_invalid_v = True

    resolved_q_compute_dtype = (
        queries.dtype if q_compute_dtype is None else q_compute_dtype
    )
    if utils.get_dtype_bits(resolved_q_compute_dtype) != utils.get_dtype_bits(
        queries.dtype
    ):
        raise ValueError(
            "q_compute_dtype must have the same bit width as queries.dtype, "
            f"got {q_compute_dtype=} and {queries.dtype=}"
        )

    model_cfgs = configs.ModelConfigs(
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        sliding_window=sliding_window,
        sm_scale=sm_scale,
        soft_cap=soft_cap,
        mask_value=mask_value,
        causal=use_causal_mask,
    )

    if k_scale is not None and dynamic_k_scale is not None:
        raise ValueError(
            "Only one of k_scale or dynamic_k_scale can be set. Got"
            f" {k_scale=} and {dynamic_k_scale=}"
        )
    if v_scale is not None and dynamic_v_scale is not None:
        raise ValueError(
            "Only one of v_scale or dynamic_v_scale can be set. Got"
            f" {v_scale=} and {dynamic_v_scale=}"
        )

    k_scale_config = k_scale
    v_scale_config = v_scale
    k_scale_tensor = dynamic_k_scale
    v_scale_tensor = dynamic_v_scale

    num_lanes = pltpu.get_tpu_info().num_lanes
    num_q_heads_per_kv_head = num_q_heads // num_kv_heads
    out_packing = utils.get_dtype_packing(out_dtype)
    aligned_num_q_heads_per_kv_head_out = utils.align_to(
        num_q_heads_per_kv_head, out_packing
    )
    resolved_compact_lse = False
    compact_lse_shape: tuple[int, int, int] | None = None
    if return_lse:
        compact_lse_shape = configs.get_lse_compact_shape(
            total_q_tokens,
            num_kv_heads,
            aligned_num_q_heads_per_kv_head_out,
            num_lanes,
        )
        compact_lse_bytes = math.prod(compact_lse_shape) * jnp.dtype(out_dtype).itemsize
        if compact_lse == "auto":
            if total_q_tokens > _COMPACT_LSE_AUTO_MIN_TOKENS:
                if compact_lse_bytes <= _COMPACT_LSE_MAX_BYTES:
                    resolved_compact_lse = True
                else:
                    logger.warning_once(
                        "Skipping compact LSE in batched RPA: compact buffer "
                        "size %d bytes exceeds %d-byte VMEM cap; falling back "
                        "to padded LSE.",
                        compact_lse_bytes,
                        _COMPACT_LSE_MAX_BYTES,
                    )
        elif compact_lse is True:
            if compact_lse_bytes > _COMPACT_LSE_MAX_BYTES:
                raise ValueError(
                    f"compact_lse=True requested for batched RPA, but compact "
                    f"LSE buffer size {compact_lse_bytes} bytes exceeds "
                    f"{_COMPACT_LSE_MAX_BYTES}-byte limit."
                )
            resolved_compact_lse = True
        elif compact_lse is not False:
            raise ValueError(
                f"compact_lse must be bool or 'auto', got {compact_lse!r}."
            )

    serve_cfgs = configs.ServingConfigs(
        num_seqs=max_num_seqs,
        num_page_indices=num_page_indices,
        total_q_tokens=total_q_tokens,
        dtype_q=resolved_q_compute_dtype,
        dtype_kv=kv_cache.dtype,
        dtype_out=out_dtype,
        page_size=page_size,
        per_token_scale=use_per_token_scale,
        per_token_scale_dtype=per_token_scale_dtype,
        scale_q=q_scale,
        scale_k=k_scale_config,
        scale_v=v_scale_config,
        kv_layout=kv_layout,
        decode_query_size=decode_query_size,
        cp_group_size=cp_group_size,
        attention_scope=attention_scope,
        return_lse=return_lse,
        compact_lse=resolved_compact_lse,
        skip_kv_update=skip_kv_update,
        mask_invalid_v=mask_invalid_v,
        fp8_mode=resolved_fp8_mode,
        cache_run_ratio=cache_run_ratio,
        skip_interior_masks=skip_interior_masks,
        defer_v_load=defer_v_load,
        trim_sched_flush=trim_sched_flush,
        dcp_new_partition_bkv=dcp_new_partition_bkv,
        mixed_cache_skip_masks=mixed_cache_skip_masks,
        mixed_cache_carry_only=mixed_cache_carry_only,
        mixed_cache_qc64=mixed_cache_qc64,
        direct_fp8_q_qc64=direct_fp8_q_qc64,
        q_resident_enabled=envs.TPU_BATCHED_RPA_Q_RESIDENT,
        half_width_decode=envs.TPU_BATCHED_RPA_HALF_WIDTH_DECODE,
    )

    if prepared_inputs is None:
        q_hbm, new_kv_hbm = prepare_inputs(
            queries,
            keys,
            values,
            queries.dtype,
            kv_cache.dtype,
            k_scale_tensor,
            v_scale_tensor,
            kv_layout=kv_layout,
            page_size=page_size,
        )
    else:
        # Same shapes and dtypes as prepare_inputs would return for this call;
        # the kernel runs without bounds checks, so a short buffer would read
        # out of range silently.
        scale = None
        if use_per_token_scale:
            scale = jax.ShapeDtypeStruct(
                (queries.shape[0], keys.shape[1]), per_token_scale_dtype
            )
        expected = jax.eval_shape(
            lambda q, k, v, ks, vs: prepare_inputs(
                q,
                k,
                v,
                queries.dtype,
                kv_cache.dtype,
                ks,
                vs,
                kv_layout=kv_layout,
                page_size=page_size,
            ),
            queries,
            keys,
            values,
            scale,
            scale,
        )
        got = [(tuple(x.shape), jnp.dtype(x.dtype)) for x in prepared_inputs]
        want = [(tuple(x.shape), jnp.dtype(x.dtype)) for x in expected]
        if got != want:
            raise ValueError(
                f"prepared_inputs (shape, dtype) {got} do not match what"
                f" prepare_inputs returns for these arguments: {want}"
            )
        q_hbm, new_kv_hbm = prepared_inputs

    default_decode, default_prefill = calculate_block_sizes(
        model_cfgs,
        serve_cfgs,
        vmem_limit_bytes,
        decode_query_size=decode_query_size,
    )
    decode_fp8 = serve_cfgs.use_fp8_compute(is_decode=True)
    prefill_fp8 = serve_cfgs.use_fp8_compute(is_decode=False)
    # Separate read-only q_hbm from output o_hbm when their dtypes differ
    # (e.g. direct FP8 E4M3FN queries with BF16 output).
    separate_o_hbm = jnp.dtype(q_hbm.dtype) != jnp.dtype(out_dtype)
    if separate_o_hbm:
        aligned_q_head_dim = utils.align_to(head_dim, num_lanes)
        o_hbm_shape = (
            num_kv_heads,
            queries.shape[0],
            aligned_num_q_heads_per_kv_head_out // out_packing,
            out_packing,
            aligned_q_head_dim,
        )
        # Zero-initialize rather than jax.lax.empty: lax.empty lowers to a
        # side-effect-free AllocateBuffer that CSE can merge across layers,
        # forcing an HBM-to-HBM copy per aliased layer output.
        o_hbm_init = jnp.zeros(o_hbm_shape, dtype=out_dtype)
    else:
        o_hbm_init = q_hbm

    if not init_lse and sliding_window is not None:
        raise ValueError("init_lse=False does not support a sliding window.")
    use_fresh_lse = return_lse and (not init_lse) and (not resolved_compact_lse)
    # Pre-allocate LSE buffer.
    lse_shape: tuple[int, ...] | None = None
    lse_hbm_init: jax.Array | jax.ShapeDtypeStruct | None = None
    if return_lse:
        max_tokens = queries.shape[0]
        if resolved_compact_lse:
            assert compact_lse_shape is not None
            lse_hbm_init = jnp.full(
                compact_lse_shape,
                -jnp.inf,
                dtype=out_dtype,
            )
        else:
            lse_shape = (
                num_kv_heads,
                max_tokens,
                aligned_num_q_heads_per_kv_head_out // out_packing,
                out_packing,
                num_lanes,
            )
            if use_fresh_lse:
                lse_hbm_init = jax.ShapeDtypeStruct(lse_shape, out_dtype)
            else:
                lse_hbm_init = jnp.full(lse_shape, -jnp.inf, dtype=out_dtype)

    # Compute per-sequence length parameters for the kernel.
    q_lens = cu_q_lens[1:] - cu_q_lens[:-1]
    global_kv_cache_lens = kv_lens - q_lens

    if attention_scope == configs.AttentionScope.CACHE_ONLY:
        if cp_group_size is not None:
            rank = cp_rank[0] if cp_rank is not None else 0
            kv_cache_lens = utils.cp_local_cache_len(
                global_kv_cache_lens, cp_group_size, rank, page_size
            )
        else:
            kv_cache_lens = global_kv_cache_lens
        kv_new_lens = jnp.zeros_like(q_lens)
        q_offsets = kv_cache_lens
    elif attention_scope == configs.AttentionScope.NEW_TOKENS_ONLY:
        kv_cache_lens = global_kv_cache_lens
        kv_new_lens = q_lens
        q_offsets = global_kv_cache_lens
    else:  # FULL
        kv_cache_lens = global_kv_cache_lens
        kv_new_lens = q_lens
        q_offsets = global_kv_cache_lens

    def prepare_rpa_mode(mode: configs.RpaCase):
        effective_serve = serve_cfgs
        if mode == configs.RpaCase.DECODE:
            eligible_4096_window = (
                serve_cfgs.dcp_new_partition_bkv == 4096
                and serve_cfgs.pages_per_seq * serve_cfgs.page_size >= 4096
                and serve_cfgs.cp_group_size is not None
                and serve_cfgs.attention_scope == configs.AttentionScope.NEW_TOKENS_ONLY
                and model_cfgs.causal
                and model_cfgs.sliding_window is None
                and not serve_cfgs.skip_kv_update
                and serve_cfgs.kv_layout == configs.KVLayout.SEQ_ALONG_LANE
                and serve_cfgs.page_size in (128, 256)
                and serve_cfgs.decode_query_size <= 8
            )
            if eligible_4096_window and decode_block_sizes is None:
                effective_blocks = dataclasses.replace(default_decode, bkv_sz=512)
            elif (
                eligible_4096_window
                and decode_block_sizes is not None
                and decode_block_sizes.bkv_sz == 512
            ):
                effective_blocks = decode_block_sizes
            else:
                effective_blocks = decode_block_sizes or default_decode
                if effective_serve.dcp_new_partition_bkv is not None:
                    effective_serve = dataclasses.replace(
                        effective_serve, dcp_new_partition_bkv=None
                    )
        else:
            effective_blocks = prefill_block_sizes or default_prefill
            if effective_serve.dcp_new_partition_bkv is not None:
                effective_serve = dataclasses.replace(
                    effective_serve, dcp_new_partition_bkv=None
                )

        cfgs = configs.RpaConfigs(
            block=effective_blocks,
            model=model_cfgs,
            serve=effective_serve,
            vmem_limit_bytes=vmem_limit_bytes,
            mode=mode,
        )
        if cfgs.should_use_mixed_cache_qc64(
            prefill_block_sizes_explicit=prefill_block_sizes is not None
        ):
            if (
                direct_fp8_q_qc64
                and jnp.dtype(cfgs.serve.dtype_q) == jnp.float8_e4m3fn
                and cfgs.block.bq_sz == 768
            ):
                cfgs = dataclasses.replace(
                    cfgs,
                    block=dataclasses.replace(
                        cfgs.block, bq_sz=512, bkv_sz=512, bq_c_sz=64
                    ),
                )
            else:
                cfgs = dataclasses.replace(
                    cfgs, block=dataclasses.replace(cfgs.block, bq_c_sz=64)
                )
        cfgs.validate_inputs(
            q=queries,
            k=keys,
            v=values,
            kv_cache=kv_cache,
            kv_lens=kv_lens,
            page_indices=page_indices,
            cu_q_lens=cu_q_lens,
            distribution=distribution,
        )
        if cp_group_size is not None:
            computer_cls = schedule_cp.CPMetadataComputer
            extra_scalars = (cp_rank,) if cp_rank is not None else ()
        else:
            computer_cls = schedule.BaseMetadataComputer
            extra_scalars = ()

        schedule_hbm = schedule.generate_rpa_metadata(
            cu_q_lens,
            q_offsets,
            kv_cache_lens,
            kv_new_lens,
            distribution,
            page_indices,
            cfgs=cfgs,
            computer_cls=computer_cls,
            extra_scalars=extra_scalars,
        )
        return cfgs, computer_cls, schedule_hbm

    def run_rpa_kernel(
        cfgs,
        computer_cls,
        schedule_hbm,
        o_hbm_in: jax.Array,
        kv_cache: jax.Array,
        lse_hbm_in: jax.Array | jax.ShapeDtypeStruct | None,
        *,
        q_hbm_in: jax.Array | None = None,
        alias_q_hbm: bool = False,
    ):
        use_alias_q = alias_q_hbm and separate_o_hbm
        result = kernel.rpa_kernel(
            cu_q_lens,
            q_offsets,
            kv_cache_lens,
            kv_new_lens,
            schedule_hbm,
            (q_hbm if q_hbm_in is None else q_hbm_in) if separate_o_hbm else o_hbm_in,
            new_kv_hbm,
            kv_cache,
            lse_hbm_in,
            cfgs=cfgs,
            computer_cls=computer_cls,
            o_hbm=o_hbm_in if separate_o_hbm else None,
            alias_q_hbm=use_alias_q,
        )
        if use_alias_q:
            o_out, kv_out, lse_raw, q_out = cast(
                tuple[jax.Array, jax.Array, jax.Array | None, jax.Array], result
            )
            return q_out, o_out, kv_out, lse_raw if return_lse else None
        if return_lse:
            o_out, kv_out, lse_out = cast(
                tuple[jax.Array, jax.Array, jax.Array | None], result
            )
        else:
            o_out, kv_out, _ = cast(
                tuple[jax.Array, jax.Array, jax.Array | None], result
            )
            lse_out = None
        return o_out, kv_out, lse_out

    # Keep schedule generation outside jax.lax.cond so XLA can CSE
    # rpa_metadata_schedule across layers while still skipping empty kernels.
    decode_cfgs, decode_computer_cls, decode_schedule = prepare_rpa_mode(
        configs.RpaCase.DECODE
    )
    mixed_cfgs, mixed_computer_cls, mixed_schedule = prepare_rpa_mode(
        configs.RpaCase.MIXED
    )
    if decode_fp8 or prefill_fp8:
        logger.info_once(
            "batched_rpa FP8 compute traced: mode=%s decode_fp8=%s "
            "prefill_fp8=%s decode_blocks=%s prefill_blocks=%s",
            resolved_fp8_mode,
            decode_fp8,
            prefill_fp8,
            decode_cfgs.block,
            mixed_cfgs.block,
        )
    if envs.TPU_BATCHED_RPA_MERGED_PHASES:
        assert decode_computer_cls is mixed_computer_cls
        result = kernel.rpa_kernel(
            cu_q_lens,
            q_offsets,
            kv_cache_lens,
            kv_new_lens,
            decode_schedule,
            q_hbm if separate_o_hbm else o_hbm_init,
            new_kv_hbm,
            kv_cache,
            lse_hbm_init,
            cfgs=decode_cfgs,
            computer_cls=decode_computer_cls,
            o_hbm=o_hbm_init if separate_o_hbm else None,
            extra_phases=((mixed_cfgs, mixed_schedule),),
        )
        o_hbm_alias_q_hbm = result[0]
        kv_cache = result[1]
        lse_hbm = result[2] if return_lse else None
    elif skip_empty_modes:
        lo_d, hi_d = configs.RpaCase.DECODE.get_range(distribution)
        run_decode = jnp.greater(hi_d, lo_d)
        if use_fresh_lse:
            assert lse_shape is not None
            if separate_o_hbm:
                q_hbm_cur, o_hbm_alias_q_hbm, kv_cache, lse_hbm = jax.lax.cond(
                    run_decode,
                    lambda args: cast(
                        tuple[jax.Array, jax.Array, jax.Array, jax.Array | None],
                        run_rpa_kernel(
                            decode_cfgs,
                            decode_computer_cls,
                            decode_schedule,
                            args[1],
                            args[2],
                            jax.ShapeDtypeStruct(lse_shape, out_dtype),
                            q_hbm_in=args[0],
                            alias_q_hbm=True,
                        ),
                    ),
                    lambda args: (*args, jax.lax.empty(lse_shape, out_dtype)),
                    (q_hbm, o_hbm_init, kv_cache),
                )
            else:
                q_hbm_cur = q_hbm
                o_hbm_alias_q_hbm, kv_cache, lse_hbm = jax.lax.cond(
                    run_decode,
                    lambda args: cast(
                        tuple[jax.Array, jax.Array, jax.Array | None],
                        run_rpa_kernel(
                            decode_cfgs,
                            decode_computer_cls,
                            decode_schedule,
                            args[0],
                            args[1],
                            jax.ShapeDtypeStruct(lse_shape, out_dtype),
                        ),
                    ),
                    lambda args: (*args, jax.lax.empty(lse_shape, out_dtype)),
                    (o_hbm_init, kv_cache),
                )
        elif separate_o_hbm:
            q_hbm_cur, o_hbm_alias_q_hbm, kv_cache, lse_hbm = jax.lax.cond(
                run_decode,
                lambda args: cast(
                    tuple[jax.Array, jax.Array, jax.Array, jax.Array | None],
                    run_rpa_kernel(
                        decode_cfgs,
                        decode_computer_cls,
                        decode_schedule,
                        args[1],
                        args[2],
                        args[3],
                        q_hbm_in=args[0],
                        alias_q_hbm=True,
                    ),
                ),
                lambda args: args,
                (q_hbm, o_hbm_init, kv_cache, lse_hbm_init),
            )
        else:
            q_hbm_cur = q_hbm
            o_hbm_alias_q_hbm, kv_cache, lse_hbm = jax.lax.cond(
                run_decode,
                lambda args: cast(
                    tuple[jax.Array, jax.Array, jax.Array | None],
                    run_rpa_kernel(
                        decode_cfgs, decode_computer_cls, decode_schedule, *args
                    ),
                ),
                lambda args: args,
                (o_hbm_init, kv_cache, lse_hbm_init),
            )
        # Batched RPA folds PREFILL [dist[0], dist[1]) into MIXED [dist[0], dist[2]).
        lo_m, hi_m = distribution[0], distribution[2]
        o_hbm_alias_q_hbm, kv_cache, lse_hbm = jax.lax.cond(
            jnp.greater(hi_m, lo_m),
            lambda args: cast(
                tuple[jax.Array, jax.Array, jax.Array | None],
                run_rpa_kernel(
                    mixed_cfgs,
                    mixed_computer_cls,
                    mixed_schedule,
                    *args,
                    q_hbm_in=q_hbm_cur,
                ),
            ),
            lambda args: args,
            (o_hbm_alias_q_hbm, kv_cache, lse_hbm),
        )
    else:
        if separate_o_hbm:
            q_hbm_cur, o_hbm_alias_q_hbm, kv_cache, lse_hbm = cast(
                tuple[jax.Array, jax.Array, jax.Array, jax.Array | None],
                run_rpa_kernel(
                    decode_cfgs,
                    decode_computer_cls,
                    decode_schedule,
                    o_hbm_init,
                    kv_cache,
                    lse_hbm_init,
                    q_hbm_in=q_hbm,
                    alias_q_hbm=True,
                ),
            )
        else:
            q_hbm_cur = q_hbm
            o_hbm_alias_q_hbm, kv_cache, lse_hbm = cast(
                tuple[jax.Array, jax.Array, jax.Array | None],
                run_rpa_kernel(
                    decode_cfgs,
                    decode_computer_cls,
                    decode_schedule,
                    o_hbm_init,
                    kv_cache,
                    lse_hbm_init,
                ),
            )
        o_hbm_alias_q_hbm, kv_cache, lse_hbm = cast(
            tuple[jax.Array, jax.Array, jax.Array | None],
            run_rpa_kernel(
                mixed_cfgs,
                mixed_computer_cls,
                mixed_schedule,
                o_hbm_alias_q_hbm,
                kv_cache,
                lse_hbm,
                q_hbm_in=q_hbm_cur,
            ),
        )

    if return_raw_output:
        o_hbm = o_hbm_alias_q_hbm
    else:
        # before: [kv_heads, max_tokens, q_per_kv // out_packing, out_packing, d]
        o_hbm = prepare_outputs(o_hbm_alias_q_hbm)
        # after: [kv_heads, max_tokens, q_per_kv, d]

        # slice back to original shape if padded
        o_hbm = o_hbm[:, :, :num_q_heads_per_kv_head, :head_dim]
        o_hbm = o_hbm.swapaxes(1, 0).reshape(queries.shape)

    if not return_lse:
        return o_hbm, kv_cache

    # Reshape LSE from 3D compact `[max_blks, kv_h * aq_out, num_lanes]` or 5D
    # padded `[num_kv_heads, max_tokens, q_per_kv_out // out_packing,
    # out_packing, num_lanes]` to `[max_tokens, num_q_heads]`.
    max_tokens = queries.shape[0]
    if resolved_compact_lse:
        assert compact_lse_shape is not None
        max_blks, _, _ = compact_lse_shape
        max_tokens_pad = max_blks * num_lanes
        # [max_blks, kv_h * aq, num_lanes] -> [max_tokens, num_q_heads]
        lse = (
            cast(jax.Array, lse_hbm)
            .reshape(
                max_blks,
                num_kv_heads,
                aligned_num_q_heads_per_kv_head_out,
                num_lanes,
            )
            .transpose(1, 2, 0, 3)[:, :num_q_heads_per_kv_head, :, :]
            .reshape(num_q_heads, max_tokens_pad)[:, :max_tokens]
            .swapaxes(0, 1)
        )
    else:
        # Extract first lane (scalar LSE value per token-head pair).
        lse = cast(jax.Array, lse_hbm).reshape(
            num_kv_heads, max_tokens, aligned_num_q_heads_per_kv_head_out, num_lanes
        )[:, :max_tokens, :num_q_heads_per_kv_head, 0]
        lse = lse.swapaxes(0, 1).reshape(max_tokens, num_q_heads)
    if use_fresh_lse:
        # A kernel reaches every row of a sequence with KV to attend.
        token = jnp.arange(max_tokens)[:, None]
        seq = jnp.arange(kv_lens.shape[0])[None, :]
        reached = (
            (cu_q_lens[:-1][None, :] <= token)
            & (token < cu_q_lens[1:][None, :])
            & (seq < distribution[2])
            & (kv_cache_lens + kv_new_lens > 0)[None, :]
        ).any(axis=1, keepdims=True)
        lse = jnp.where(reached, lse, -jnp.inf).astype(lse.dtype)

    return o_hbm, kv_cache, lse
