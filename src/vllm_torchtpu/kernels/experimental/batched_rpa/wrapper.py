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
from typing import cast

import jax
import jax.numpy as jnp
from jax import lax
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


def _zero_spill_stream_mode() -> str:
    """Normalizes ``TPU_BATCHED_RPA_ZERO_SPILL_STREAM`` (default off).

    Returns ``""`` (off), ``"both"`` (``1``/``true``/``yes``/``on``/``both``),
    ``"decode"`` (``decode``/``dec``) or ``"prefill"`` (``prefill``/``pre``/
    ``mixed``).
    """
    val = envs.TPU_BATCHED_RPA_ZERO_SPILL_STREAM.lower()
    if val in ("1", "true", "yes", "on", "both"):
        return "both"
    if val in ("decode", "dec"):
        return "decode"
    if val in ("prefill", "pre", "mixed"):
        return "prefill"
    return ""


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
        num_lanes = pltpu.get_tpu_info().num_lanes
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


def _is_sfs(tpu_info) -> bool:
    """Returns True on Sunfish (TPU v8i).

    Accepts an enum or a string, since the unit tests mock chip_version with a
    plain string and a strict `==` against the enum would never match.
    """
    return tpu_info.generation == 8 and tpu_info.chip_version in (
        pltpu.ChipVersion.TPU_8I,
        "v8i",
        "8i",
    )


def _is_ergo_batched_rpa_eligible(
    tpu_info,
    model_cfgs: configs.ModelConfigs,
    serve_cfgs: configs.ServingConfigs,
) -> bool:
    """Returns True when Ergo TPU v7x GQA batched_rpa block-size tuning applies."""
    if tpu_info.generation != 7:
        return False
    if model_cfgs.head_dim != 128 or serve_cfgs.page_size not in (128, 512):
        return False
    if (
        model_cfgs.num_kv_heads <= 0
        or model_cfgs.num_q_heads % model_cfgs.num_kv_heads != 0
    ):
        return False
    if model_cfgs.num_q_heads_per_kv_head > 8 or serve_cfgs.pages_per_seq < 1:
        return False
    return model_cfgs.sliding_window is None or model_cfgs.sliding_window > 0


def _large_decode_tile_batch_size(bkv_sz: int, default: int) -> int:
    """Decode batch size for 8K-32K KV tiles when no batch size is given."""
    if bkv_sz >= 32768:
        return 1
    if bkv_sz >= 16384:
        return 2
    if bkv_sz >= 8192:
        return 4
    return default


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

        # Get output buffer size as well - which has same size as query size.
        bo_array_size = bq_array_size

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

        if serve_cfgs.return_lse:
            lse_array_size = bq_sz * aligned_num_q_heads * num_lanes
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
        bkv_cap_override: int | None = None,
        bkv_c_sz: int | None = None,
        fixed_bq_c_sz: bool = False,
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
        bkv_cap = bkv_cap_override if bkv_cap_override is not None else 4096
        while (
            calculate_vmem_usage(batch_size, bq_sz, bkv_sz) < capped_vmem_limit_bytes
            and bkv_sz <= max_seq_len
            and bkv_sz <= bkv_cap  # TEMP PATCH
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

        eff_bkv_c_sz: int | None = None
        if (
            bkv_c_sz is not None
            and batch_size == 1
            and 0 < bkv_c_sz < bkv_sz
            and bkv_sz % bkv_c_sz == 0
            and (
                serve_cfgs.kv_layout != configs.KVLayout.SEQ_ALONG_LANE
                or bkv_c_sz % 128 == 0
            )
        ):
            eff_bkv_c_sz = bkv_c_sz

        # Step 3: Given current tile size, calculate compute tile size.

        # Threshold value based on hardware generation and precision.
        is_8bit = jnp.dtype(serve_cfgs.dtype_q).itemsize == 1

        match tpu_info.generation:
            case 8 if _is_sfs(tpu_info):
                threshold = 800
            case 7:
                threshold = 1500
            case _:
                threshold = 1500

        if is_8bit:
            flops_ratio = tpu_info.fp8_ops_per_second // tpu_info.bf16_ops_per_second
            threshold *= flops_ratio
        num_bq_c = 1
        last_valid_bq_c_sz = bq_c_sz = bq_sz
        bq_c_rem = 0

        bkv_for_compute = eff_bkv_c_sz if eff_bkv_c_sz is not None else bkv_sz

        if not fixed_bq_c_sz and (eff_bkv_c_sz is None or fixed_bq_sz is None):
            while (
                calculate_compute_buffer_time(batch_size, bq_c_sz, bkv_for_compute)
                > threshold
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
            bkv_c_sz=eff_bkv_c_sz,
        )

    # Fixed value based on experimental results.
    decode_batch_size = 8
    prefill_batch_size = 2

    # Decode visits about bkv_sz + W - 1 KV rows per sequence, so growing decode
    # bkv_sz past W // 2 mostly adds masked MXU rows. Gated to the measured
    # case: TPU v7x with W=1024 (Gemma 4).
    decode_max_bkv_sz: int | None = None
    decode_bkv_cap_override: int | None = None
    decode_bkv_c_sz: int | None = None
    decode_fixed_bq_c_sz = False
    prefill_fixed_bq_sz: int | None = None
    prefill_max_bkv_sz: int | None = None
    decode_bkv_stride = utils.align_to(mxu_column_size, serve_cfgs.page_size)
    if tpu_info.generation == 7 and model_cfgs.sliding_window == 1024:
        decode_max_bkv_sz = utils.align_to(
            max(decode_bkv_stride, model_cfgs.sliding_window // 2),
            decode_bkv_stride,
        )

    if envs.VLLM_TPU_ERGO_BATCHED_RPA_TUNED and _is_ergo_batched_rpa_eligible(
        tpu_info, model_cfgs, serve_cfgs
    ):
        is_small_swa = (
            model_cfgs.sliding_window is not None and model_cfgs.sliding_window <= 1024
        )
        is_bf16_kv = jnp.dtype(serve_cfgs.dtype_kv) == jnp.bfloat16
        if is_small_swa:
            decode_max_bkv_sz = 512
        elif is_bf16_kv:
            # Cap BF16 draft decode KV blocks (e.g. DSpark sw=32768, dq=8) at 1024
            # to avoid VREG spills seen at bkv=3072 (crit 18,673 -> 1,791).
            decode_max_bkv_sz = 1024
        # Single-sequence prefill/mixed buckets (e.g., PRE_2048) waste half of
        # batch_size=2 and spill heavily at bq=768, bkv=768.
        prefill_batch_size = 1
        prefill_max_bkv_sz = 512 if is_small_swa or is_bf16_kv else 1024
        target_bq_sz = min(
            512,
            utils.align_to(max(1, serve_cfgs.total_q_tokens), mxu_column_size),
        )
        bkv_default = utils.align_to(mxu_column_size, serve_cfgs.page_size)
        if calculate_vmem_usage(prefill_batch_size, target_bq_sz, bkv_default) <= (
            vmem_limit_bytes * 0.8
        ):
            prefill_fixed_bq_sz = target_bq_sz

    # Opt-in R-7 SWA decode tile knobs (W <= 4096) and global decode tile knobs.
    if (
        tpu_info.generation == 7
        and model_cfgs.sliding_window is not None
        and model_cfgs.sliding_window <= 4096
    ):
        if envs.TPU_BATCHED_RPA_SWA_DECODE_HALF_WINDOW_CAP:
            # Opt-in: apply the W // 2 decode cap above to every W <= 4096
            # (after the Ergo tuned caps), e.g. bkv 256 at W=512, page_size=128.
            decode_max_bkv_sz = utils.align_to(
                max(decode_bkv_stride, model_cfgs.sliding_window // 2),
                decode_bkv_stride,
            )
        swa_bkv = envs.TPU_BATCHED_RPA_SWA_DECODE_BKV_SZ
        if swa_bkv > 0:
            decode_max_bkv_sz = utils.align_to(swa_bkv, decode_bkv_stride)
            decode_bkv_cap_override = decode_max_bkv_sz
        swa_bs = envs.TPU_BATCHED_RPA_SWA_DECODE_BATCH_SIZE
        if swa_bs > 0:
            decode_batch_size = swa_bs
    elif (
        tpu_info.generation == 7
        and model_cfgs.sliding_window is None
        and not (
            envs.VLLM_TPU_ERGO_BATCHED_RPA_TUNED
            and jnp.dtype(serve_cfgs.dtype_kv) == jnp.bfloat16
        )
    ):
        # Large global decode tiles stream 8K-32K KV tokens per HBM DMA with
        # single-pass Q compute (bq_c_sz = bq_sz); the inner KV sub-tile
        # (bkv_c_sz) stays opt-in.
        gl_bkv = envs.TPU_BATCHED_RPA_DECODE_BKV_SZ
        gl_bs = envs.TPU_BATCHED_RPA_DECODE_BATCH_SIZE
        if gl_bkv > 0:
            gl_bkv = utils.align_to(gl_bkv, decode_bkv_stride)
            decode_max_bkv_sz = gl_bkv
            decode_bkv_cap_override = gl_bkv
            if gl_bs == 0:
                decode_batch_size = _large_decode_tile_batch_size(
                    gl_bkv, decode_batch_size
                )
            gl_bkv_c = envs.TPU_BATCHED_RPA_DECODE_BKV_C_SZ
            if gl_bkv_c > 0:
                decode_bkv_c_sz = gl_bkv_c
            elif decode_query_size > 1:
                decode_fixed_bq_c_sz = True
        if gl_bs > 0:
            decode_batch_size = gl_bs
    elif (
        model_cfgs.sliding_window is not None
        and model_cfgs.sliding_window > 4096
        and serve_cfgs.kv_layout == configs.KVLayout.SEQ_ALONG_LANE
        and serve_cfgs.attention_scope != configs.AttentionScope.NEW_TOKENS_ONLY
    ):
        # Opt-in long-SWA decode tiles (e.g. DSpark SWA-32768 layers, which
        # otherwise stay at b8_k4096: 3 KV iterations at 8K ctx instead of 1).
        long_swa_bkv = envs.TPU_BATCHED_RPA_LONG_SWA_DECODE_BKV_SZ
        if long_swa_bkv > 0:
            eff_bkv = min(
                utils.align_to(long_swa_bkv, decode_bkv_stride),
                utils.align_to(model_cfgs.sliding_window, decode_bkv_stride),
            )
            decode_bkv_cap_override = eff_bkv
            decode_max_bkv_sz = eff_bkv
            long_swa_bs = envs.TPU_BATCHED_RPA_LONG_SWA_DECODE_BATCH_SIZE
            if long_swa_bs > 0:
                decode_batch_size = long_swa_bs
            else:
                decode_batch_size = _large_decode_tile_batch_size(
                    eff_bkv, decode_batch_size
                )
            long_swa_bkv_c = envs.TPU_BATCHED_RPA_LONG_SWA_DECODE_BKV_C_SZ
            if long_swa_bkv_c > 0:
                decode_bkv_c_sz = long_swa_bkv_c
            if decode_query_size > 1:
                decode_fixed_bq_c_sz = True

    # Opt-in v7x prefill tile knobs.
    if (
        tpu_info.generation == 7
        and model_cfgs.sliding_window is not None
        and model_cfgs.sliding_window <= 4096
        and envs.TPU_BATCHED_RPA_SWA_PREFILL_BKV_CAP
    ):
        # Short sliding-window prefill (e.g. W=512, page_size=512) wastes 75% of
        # MXU/softmax compute and 2x KV DMA when bq=bkv=1024. Capping bq=bkv to
        # align_to(W, bkv_stride) halves both (~7.3e-4 max_abs on TPU7x from
        # the online-softmax tile order).
        prefill_max_bkv_sz = utils.align_to(
            max(decode_bkv_stride, model_cfgs.sliding_window),
            decode_bkv_stride,
        )
        swa_prefill_bs = envs.TPU_BATCHED_RPA_SWA_PREFILL_BATCH_SIZE
        if swa_prefill_bs > 0:
            prefill_batch_size = swa_prefill_bs
    elif tpu_info.generation == 7 and model_cfgs.sliding_window is None:
        global_prefill_bs = envs.TPU_BATCHED_RPA_GLOBAL_PREFILL_BATCH_SIZE
        if global_prefill_bs > 0:
            prefill_batch_size = global_prefill_bs

    decode_block_sizes = find_best_block_sizes(
        decode_batch_size,
        decode_query_size,
        max_bkv_sz=decode_max_bkv_sz,
        bkv_cap_override=decode_bkv_cap_override,
        bkv_c_sz=decode_bkv_c_sz,
        fixed_bq_c_sz=decode_fixed_bq_c_sz,
    )
    prefill_block_sizes = find_best_block_sizes(
        prefill_batch_size, prefill_fixed_bq_sz, max_bkv_sz=prefill_max_bkv_sz
    )

    prefill_bq_c_sz = 0
    if prefill_max_bkv_sz is not None:
        prefill_bq_c_sz = envs.TPU_BATCHED_RPA_SWA_PREFILL_BQ_C_SZ
        if (
            prefill_bq_c_sz == 0
            and envs.TPU_BATCHED_RPA_PREFILL_BQ_C_SZ_AUTO
            and prefill_block_sizes.bq_sz == 512
            and prefill_block_sizes.bq_c_sz < 128
        ):
            # TPU7x microbench: bq_c_sz=128 is fastest at T=8192 (18.96 vs
            # 20.23 ms/48L for c=64) and ties c=64 at T=4096.
            prefill_bq_c_sz = 128
    elif tpu_info.generation == 7 and model_cfgs.sliding_window is None:
        prefill_bq_c_sz = envs.TPU_BATCHED_RPA_GLOBAL_PREFILL_BQ_C_SZ
    if (
        0 < prefill_bq_c_sz <= prefill_block_sizes.bq_sz
        and prefill_block_sizes.bq_sz % prefill_bq_c_sz == 0
    ):
        prefill_block_sizes = dataclasses.replace(
            prefill_block_sizes, bq_c_sz=prefill_bq_c_sz
        )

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
        "mask_invalid_v",
        "return_raw_output",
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
    mask_invalid_v: bool | None = None,
    prepared_inputs: tuple[jax.Array, jax.Array] | None = None,
    return_raw_output: bool = False,
) -> tuple[jax.Array, jax.Array] | tuple[jax.Array, jax.Array, jax.Array]:
    """Perform batched ragged paged attention.

    Args:
        queries: [max_num_tokens, num_q_heads, head_dim]. Output of q projection.
        keys: [max_num_tokens, num_kv_heads, head_dim]. Output of k projection.
        values: [max_num_tokens, num_kv_heads, head_dim]. Output of v projection.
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
        use_causal_mask: Not used.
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

    Returns:
        out: [max_num_tokens, num_q_heads, head_dim]. Output of self attention.
            With return_raw_output=True, the kernel's buffer instead:
            [num_kv_heads, max_num_tokens, q_per_kv // q_packing, q_packing,
            head_dim], with q_per_kv and head_dim padded; the pad heads and
            lanes are not meaningful.
        new_kv_cache: [num_pages, page_size, cdiv(num_kv_heads * 2, kv_packing),
            kv_packing, head_dim]. Result of new kv cache where k & vs are
            concatenated along num kv heads dim.
        lse (only when return_lse=True): [max_num_tokens, num_q_heads].
            Log-sum-exp values (m + log(l)) for each query token and head,
            needed for merging partial attention results in CP.
    """

    if not use_causal_mask:
        raise ValueError("Only causal attention is supported.")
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

    num_q_heads = queries.shape[1]
    head_dim = queries.shape[2]
    num_kv_heads = keys.shape[1]
    num_page_indices = page_indices.shape[0]

    model_cfgs = configs.ModelConfigs(
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        sliding_window=sliding_window,
        sm_scale=sm_scale,
        soft_cap=soft_cap,
        mask_value=mask_value,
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

    serve_cfgs = configs.ServingConfigs(
        num_seqs=max_num_seqs,
        num_page_indices=num_page_indices,
        total_q_tokens=queries.shape[0],
        dtype_q=queries.dtype,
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
        skip_kv_update=skip_kv_update,
        mask_invalid_v=mask_invalid_v,
        unmasked_interior_prefill=envs.TPU_BATCHED_RPA_UNMASKED_INTERIOR,
        skip_kv_zero_init=envs.TPU_BATCHED_RPA_SKIP_KV_ZERO_INIT,
        zero_spill_stream=_zero_spill_stream_mode(),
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
    # Pre-allocate LSE buffer.
    lse_hbm_init: jax.Array | None = None
    if return_lse:
        num_lanes = pltpu.get_tpu_info().num_lanes
        q_packing = utils.get_dtype_packing(queries.dtype)
        num_q_heads_per_kv_head = num_q_heads // num_kv_heads
        aligned_num_q_heads_per_kv_head = utils.align_to(
            num_q_heads_per_kv_head, q_packing
        )
        max_tokens = queries.shape[0]
        lse_hbm_init = jnp.full(
            [
                num_kv_heads,
                max_tokens,
                aligned_num_q_heads_per_kv_head // q_packing,
                q_packing,
                num_lanes,
            ],
            -jnp.inf,
            dtype=out_dtype,
        )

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

    def mode_configs(mode: configs.RpaCase):
        if mode == configs.RpaCase.DECODE:
            effective_blocks = decode_block_sizes or default_decode
        else:
            effective_blocks = prefill_block_sizes or default_prefill

        cfgs = configs.RpaConfigs(
            block=effective_blocks,
            model=model_cfgs,
            serve=serve_cfgs,
            vmem_limit_bytes=vmem_limit_bytes,
            mode=mode,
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
        # Select metadata computer class.
        if cp_group_size is not None:
            computer_cls = schedule_cp.CPMetadataComputer
            extra_scalars = (cp_rank,) if cp_rank is not None else ()
        else:
            computer_cls = schedule.BaseMetadataComputer
            extra_scalars = ()
        return cfgs, computer_cls, extra_scalars

    def generate_schedule(mode: configs.RpaCase) -> schedule.RpaSchedule:
        cfgs, computer_cls, extra_scalars = mode_configs(mode)
        return schedule.generate_rpa_metadata(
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

    def run_rpa_kernel(
        mode: configs.RpaCase,
        o_hbm_alias_q_hbm: jax.Array,
        kv_cache: jax.Array,
        lse_hbm_in: jax.Array | None,
        schedule_hbm: schedule.RpaSchedule | None = None,
    ):
        cfgs, computer_cls, _ = mode_configs(mode)
        if schedule_hbm is None:
            schedule_hbm = generate_schedule(mode)
        result = kernel.rpa_kernel(
            cu_q_lens,
            q_offsets,
            kv_cache_lens,
            kv_new_lens,
            schedule_hbm,
            o_hbm_alias_q_hbm,
            new_kv_hbm,
            kv_cache,
            lse_hbm_in,
            cfgs=cfgs,
            computer_cls=computer_cls,
        )
        if return_lse:
            o_out, kv_out, lse_out = result
        else:
            o_out, kv_out, _ = result
            lse_out = None
        return o_out, kv_out, lse_out

    if envs.TPU_BATCHED_RPA_SKIP_EMPTY_PASS:
        # Opt-in: skip the RPA kernel call of an empty DECODE / MIXED pass. The
        # schedules stay outside lax.cond so XLA still CSEs them across the
        # layers of a hybrid KV-cache group.
        decode_schedule = generate_schedule(configs.RpaCase.DECODE)
        o_hbm_alias_q_hbm, kv_cache, lse_hbm = lax.cond(
            distribution[0] > 0,
            lambda s: run_rpa_kernel(
                configs.RpaCase.DECODE,
                s[0],
                s[1],
                s[2],
                schedule_hbm=decode_schedule,
            ),
            lambda s: s,
            (q_hbm, kv_cache, lse_hbm_init),
        )
        mixed_schedule = generate_schedule(configs.RpaCase.MIXED)
        o_hbm_alias_q_hbm, kv_cache, lse_hbm = lax.cond(
            distribution[2] > distribution[0],
            lambda s: run_rpa_kernel(
                configs.RpaCase.MIXED,
                s[0],
                s[1],
                s[2],
                schedule_hbm=mixed_schedule,
            ),
            lambda s: s,
            (o_hbm_alias_q_hbm, kv_cache, lse_hbm),
        )
    else:
        o_hbm_alias_q_hbm, kv_cache, lse_hbm = run_rpa_kernel(
            configs.RpaCase.DECODE, q_hbm, kv_cache, lse_hbm_init
        )
        o_hbm_alias_q_hbm, kv_cache, lse_hbm = run_rpa_kernel(
            configs.RpaCase.MIXED, o_hbm_alias_q_hbm, kv_cache, lse_hbm
        )

    num_q_heads_per_kv_head = num_q_heads // num_kv_heads
    if return_raw_output:
        o_hbm = o_hbm_alias_q_hbm
    else:
        # before: [kv_heads, max_tokens, q_per_kv // q_packing, q_packing, d]
        o_hbm = prepare_outputs(o_hbm_alias_q_hbm)
        # after: [kv_heads, max_tokens, q_per_kv, d]

        # slice back to original shape if padded
        o_hbm = o_hbm[:, :, :num_q_heads_per_kv_head, :head_dim]
        o_hbm = o_hbm.swapaxes(1, 0).reshape(queries.shape)

    if not return_lse:
        return o_hbm, kv_cache

    # Reshape LSE from [num_kv_heads, max_tokens, q_per_kv // q_packing, q_packing
    # , num_lanes] to [max_tokens, num_q_heads].
    max_tokens = queries.shape[0]
    # Extract first lane (scalar LSE value per token-head pair).
    lse = cast(jax.Array, lse_hbm).reshape(
        num_kv_heads, max_tokens, aligned_num_q_heads_per_kv_head, num_lanes
    )[:, :max_tokens, :num_q_heads_per_kv_head, 0]
    lse = lse.swapaxes(0, 1).reshape(max_tokens, num_q_heads)

    return o_hbm, kv_cache, lse
