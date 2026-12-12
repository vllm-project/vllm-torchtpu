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
"""Public dispatch wrapper and metadata builder for Batched Ragged Paged Attention.

Validates tensor shapes, selects tuned block sizes, builds DMA schedule tables,
and invokes the Pallas Batched RPA kernel.
"""

import math
from collections.abc import Callable
from typing import cast

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.experimental.batched_rpa import (
    configs,
    kernel,
    schedule,
    schedule_cp,
    utils,
)
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# Share of the VMEM limit the heuristic's tiles may fill (decode with the tuned
# tiles has its own caps), and the tuned prefill table's tiles too: headroom
# against VMEM OOM at the cost of some tile size.
_VMEM_FRACTION = 0.8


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
    tpu_info = configs.get_tpu_info()
    num_lanes = tpu_info.num_lanes
    num_sublanes = tpu_info.num_sublanes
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


def calculate_block_sizes(
    model_cfgs: configs.ModelConfigs,
    serve_cfgs: configs.ServingConfigs,
    vmem_limit_bytes: int,
    decode_query_size: int = 1,
    tile_options: configs.TileOptions = configs.DEFAULT_TILE_OPTIONS,
) -> tuple[configs.BlockSizes, configs.BlockSizes]:
    """Calculate optimal block size for decode and prefill.

    The decode tiles are for ``tile_options.decode_batch_size`` lanes, or for
    the tuned decode lanes (below).

    ``tile_options.tuned_tiles``, which callers opt in to, applies the tile
    rules tuned with this kernel:
    - decode VMEM counts the compute tiles once rather than per lane, plus the
      K/V tiles and sub-chunk scores Mosaic spills when q is split, against a
      cap of 85% of VMEM, for the FULL scope only: a DCP pass (CACHE_ONLY or
      NEW_TOKENS_ONLY) keeps the default decode tiles, which ran faster on
      TPU7x at the Qwen3.5 TP8 + DCP4 shapes (the tuned ones took 1.05x the
      cached-token pass's time and 1.03x the new-token pass's);
    - without LSE, the fp8 compute threshold on a chip with fp8 compute, with
      the fp8/bf16 throughput ratio rounded rather than floored;
    - prefill bq is clamped to the token count aligned to the MXU width;
    - prefill/mixed tiles come from `_TUNED_PREFILL_TILES` for the layer
      shapes it lists;
    - decode lanes come from `_TUNED_DECODE_LANES` for the layer shapes and
      decode query sizes it lists, in place of the default 8
      (`tuned_decode_lanes`).
    They need an fp8 SEQ_ALONG_LANE KV cache, the only cache a TPU test runs
    them on: the decode VMEM model is not checked for any other (with two KV
    heads in the HEAD_ALONG_SUBLANE layout the tuned decode tiles do not fit
    TPU7x VMEM), so any other raises NotImplementedError.
    Off (the default), the tiles are the ones these rules replace, so other
    models keep their tiles.

    TODO(#4466): make the tuned rules the default and
    remove ``tuned_tiles`` once a TPU run shows, for each model, chip, KV dtype
    and layout the default rules serve, kernel times no slower than the
    default tiles' and eval scores within noise.
    """

    tpu_info = configs.get_tpu_info()
    num_lanes = tpu_info.num_lanes
    mxu_column_size = tpu_info.mxu_column_size
    decode_batch_size = tile_options.decode_batch_size
    tuned_tiles = tile_options.tuned_tiles

    is_fp8_kv = jnp.dtype(serve_cfgs.dtype_kv) in (
        jnp.dtype(jnp.float8_e4m3fn),
        jnp.dtype(jnp.float8_e5m2),
    )
    if tuned_tiles and not (
        is_fp8_kv and serve_cfgs.kv_layout == configs.KVLayout.SEQ_ALONG_LANE
    ):
        raise NotImplementedError(
            "tuned_tiles needs an fp8 SEQ_ALONG_LANE KV cache, the only cache a "
            f"TPU test runs its tiles on; got a {jnp.dtype(serve_cfgs.dtype_kv)} "
            f"{serve_cfgs.kv_layout.name} cache. Leave tuned_tiles off."
        )

    if (
        tuned_tiles
        and decode_batch_size == configs.DEFAULT_TILE_OPTIONS.decode_batch_size
    ):
        decode_batch_size = (
            tuned_decode_lanes(model_cfgs, serve_cfgs, tpu_info, decode_query_size)
            or decode_batch_size
        )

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

    def calculate_vmem_usage(
        batch_size: int,
        bq_sz: int,
        bkv_sz: int,
        tuned_decode: bool = False,
    ) -> int:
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
        if tuned_decode:
            # Pipeline buffers are allocated per batch item, whereas active
            # compute tiles are live for one batch item at a time.
            total_bytes = buffer_bytes * batch_size + compute_bytes
            bq_c_sz = pick_bq_c_sz(batch_size, bq_sz, bkv_sz)
            if bq_c_sz < bq_sz:
                # Every q sub-chunk's QK and PV matmuls read the K and V tiles
                # of all lanes, stacked, so Mosaic keeps them in register
                # allocator spill slots across the sub-chunk loop, with one
                # sub-chunk's f32 scores and its two softmax weight tiles.
                stacked_kv_bytes = 2 * loaded_bkv_bytes
                sub_chunk_bytes = (
                    bq_c_sz * model_cfgs.num_q_heads * bkv_sz * (4 + 2 * out_bytes)
                )
                total_bytes += batch_size * (stacked_kv_bytes + sub_chunk_bytes)
        else:
            # Account for batch size.
            total_bytes = (buffer_bytes + compute_bytes) * batch_size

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

    # Threshold value based on hardware generation and precision. With the
    # tuned tiles (an fp8 KV cache), a chip without fp8 compute
    # (fp8_ops_per_second == 0) keeps the bf16 threshold: its ratio would round
    # to 0 and zero the threshold.
    is_8bit = jnp.dtype(serve_cfgs.dtype_q).itemsize == 1 or (
        tuned_tiles and not serve_cfgs.return_lse and tpu_info.fp8_ops_per_second > 0
    )

    match tpu_info.generation:
        case 8 if _is_sfs(tpu_info):
            threshold = 800
        case 7:
            threshold = 1500
        case _:
            threshold = 1500

    if is_8bit:
        if tuned_tiles:
            flops_ratio = round(
                tpu_info.fp8_ops_per_second / tpu_info.bf16_ops_per_second
            )
        else:
            flops_ratio = tpu_info.fp8_ops_per_second // tpu_info.bf16_ops_per_second
        threshold *= flops_ratio

    def pick_bq_c_sz(batch_size: int, bq_sz: int, bkv_sz: int) -> int:
        """Picks the q sub-chunk size the compute threshold allows for a tile."""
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
        return last_valid_bq_c_sz

    def find_best_block_sizes(
        max_batch_size: int,
        fixed_bq_sz: int | None = None,
        max_bkv_sz: int | None = None,
    ) -> configs.BlockSizes:
        """Loop through different block sizes to find the most optimal one."""

        # Even if we lose some potential performance, we want to avoid OOM at all
        # costs, so only part of the VMEM budget is used: 80% by default. With
        # the tuned tiles, decode compute tiles are not replicated across
        # batch_size, which allows a decode cap of 85% (so bkv_sz reaches 4096,
        # 32 pages, with an fp8 KV cache). Without them, decode VMEM is counted
        # and capped like prefill. A DCP pass keeps the default decode tiles
        # (see the docstring).
        tuned_decode = (
            tuned_tiles
            and fixed_bq_sz is not None
            and serve_cfgs.attention_scope == configs.AttentionScope.FULL
        )
        capped_vmem_limit_bytes = vmem_limit_bytes * (
            0.85 if tuned_decode else _VMEM_FRACTION
        )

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
            and calculate_vmem_usage(batch_size, bq_sz, bkv_sz, tuned_decode)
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
            calculate_vmem_usage(batch_size, bq_sz, bkv_sz, tuned_decode)
            < capped_vmem_limit_bytes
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

        if tuned_tiles and fixed_bq_sz is None:
            # Clamp prefill/mixed bq_sz to the aligned total_q_tokens bucket so
            # small token buckets do not allocate 1024-token Q/O VMEM buffers.
            bq_sz = min(
                bq_sz, max_useful_bq_sz(serve_cfgs.total_q_tokens, mxu_column_size)
            )

        # Step 3: Given current tile size, calculate compute tile size.
        return configs.BlockSizes(
            bq_sz=bq_sz,
            bq_c_sz=pick_bq_c_sz(batch_size, bq_sz, bkv_sz),
            bkv_sz=bkv_sz,
            batch_size=batch_size,
        )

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

    decode_block_sizes = find_best_block_sizes(
        decode_batch_size, decode_query_size, max_bkv_sz=decode_max_bkv_sz
    )
    prefill_block_sizes = find_best_block_sizes(prefill_batch_size)
    if tuned_tiles:
        # The table's tiles get the VMEM check and cap the heuristic's prefill
        # tiles get in find_best_block_sizes.
        prefill_block_sizes = tuned_prefill_block_sizes(
            prefill_block_sizes,
            model_cfgs,
            serve_cfgs,
            tpu_info,
            fits=lambda b: calculate_vmem_usage(b.batch_size, b.bq_sz, b.bkv_sz)
            < vmem_limit_bytes * _VMEM_FRACTION,
        )

    return decode_block_sizes, prefill_block_sizes


def max_useful_bq_sz(total_q_tokens: int, mxu_column_size: int) -> int:
    """The largest prefill/mixed bq a call can fill: its token count aligned
    to the MXU width, and at least one MXU width."""
    return max(mxu_column_size, utils.align_to(total_q_tokens, mxu_column_size))


# Prefill/mixed tiles (bq, bq_c, bkv, batch) tuned for one layer shape on one
# chip: (chip, q heads, KV heads, head_dim, fp8 KV) per device. The heuristic
# grows bq and bkv together, so with many q heads per KV head (32 q / 2 KV
# heads on a PP=8 stage of Qwen3.5-397B) VMEM stops both at 256 and every
# 256-key block pays a full accumulator rescale. A 1024-key block with a small
# q sub-chunk fits: 256,32,1024,1 ran the prefill kernel ~20% faster at 87K
# context (standalone kernel benchmark, TPU7x), and 256,16,1024,1 cut the PP8
# prefill engine step a further 4.8% (137.5 -> 130.9 ms) with GSM8K at 97.80%.
# TpuInfo types its chip_version as jax's ChipVersion base class, hence object.
_TUNED_PREFILL_TILES: dict[
    tuple[object, int, int, int, bool], tuple[int, int, int, int]
] = {
    (pltpu.ChipVersion.TPU_7X, 32, 2, 256, True): (256, 16, 1024, 1),
}
# Layer shapes that keep the heuristic's prefill/mixed tiles, listed so that
# the miss log names only shapes nobody has looked at: the decode legs of
# Qwen3.5-397B on TPU7x (16 q / 1 KV head with DP4 x TP2, 4 q / 1 KV head with
# TP8 and DCP4) were measured with the heuristic's tiles.
_HEURISTIC_PREFILL_SHAPES = frozenset(
    {
        (pltpu.ChipVersion.TPU_7X, 16, 1, 256, True),
        (pltpu.ChipVersion.TPU_7X, 4, 1, 256, True),
    }
)
# Tiles that produced wrong outputs at the tuned shape: 128,16,1024,1 scored
# 78.01% on GSM8K (gate 97%). No table entry, and no table entry after the bq
# clamp, may use them.
_UNSAFE_PREFILL_TILES = frozenset({(128, 16, 1024, 1)})


def tuned_prefill_block_sizes(
    default: configs.BlockSizes,
    model_cfgs: configs.ModelConfigs,
    serve_cfgs: configs.ServingConfigs,
    tpu_info: pltpu.TpuInfo,
    *,
    fits: Callable[[configs.BlockSizes], bool],
) -> configs.BlockSizes:
    """The prefill tiles from `_TUNED_PREFILL_TILES` for this chip and layer
    shape, or `default` (the heuristic's). Applied with ``tuned_tiles`` only.

    bq is clamped to the aligned token count as the heuristic does, and bq_c
    to a divisor of bq. A shape the table does not list takes `default` and
    logs its key once, unless `_HEURISTIC_PREFILL_SHAPES` lists it. A page
    size that does not divide the table's bkv, a clamp that lands on
    `_UNSAFE_PREFILL_TILES`, and tiles that do not pass `fits` (the VMEM
    check) each take `default` and log it once.
    """
    is_fp8_kv = jnp.dtype(serve_cfgs.dtype_kv) in (
        jnp.dtype(jnp.float8_e4m3fn),
        jnp.dtype(jnp.float8_e5m2),
    )
    key = (
        tpu_info.chip_version,
        model_cfgs.num_q_heads,
        model_cfgs.num_kv_heads,
        model_cfgs.head_dim,
        is_fp8_kv,
    )
    tiles = _TUNED_PREFILL_TILES.get(key)
    if tiles is None:
        if key not in _HEURISTIC_PREFILL_SHAPES:
            # Once per shape: the heuristic's tiles vary with the token count.
            logger.warning_once(
                "Batched RPA: no tuned prefill tiles for (chip, q heads, KV "
                "heads, head_dim, fp8 KV) = %s; using the heuristic's tiles.",
                key,
            )
        return default
    if tiles in _UNSAFE_PREFILL_TILES:
        raise ValueError(f"prefill tiles {tiles} for {key} are known to be wrong")
    bq, bq_c, bkv, batch = tiles
    if bkv % serve_cfgs.page_size:
        logger.warning_once(
            "Batched RPA: the tuned prefill tiles %s for %s need a page size "
            "that divides bkv %d, not %d; using the heuristic's %s.",
            tiles,
            key,
            bkv,
            serve_cfgs.page_size,
            default,
        )
        return default
    bq = min(bq, max_useful_bq_sz(serve_cfgs.total_q_tokens, tpu_info.mxu_column_size))
    bq_c = math.gcd(bq, min(bq_c, bq))
    clamped = configs.BlockSizes(bq_sz=bq, bq_c_sz=bq_c, bkv_sz=bkv, batch_size=batch)
    if (bq, bq_c, bkv, batch) in _UNSAFE_PREFILL_TILES:
        logger.warning_once(
            "Batched RPA: clamping the tuned prefill tiles %s for %s to %d "
            "tokens gives %s, which are known to be wrong; using the "
            "heuristic's %s.",
            tiles,
            key,
            serve_cfgs.total_q_tokens,
            clamped,
            default,
        )
        return default
    if not fits(clamped):
        logger.warning_once(
            "Batched RPA: the tuned prefill tiles %s for %s do not fit the "
            "VMEM limit; using the heuristic's %s.",
            clamped,
            key,
            default,
        )
        return default
    return clamped


# Decode lanes tuned for one layer shape on one chip, applied with the tuned
# tiles: (chip, q heads, KV heads, head_dim, KV dtype, decode query size) per
# device -> lanes. The decode kernel works on that many sequences at once (the
# default is 8), and fewer lanes leave VMEM for a larger KV block. With 16 q /
# 1 KV head of 256 (the DP4 x TP2 decode leg of Qwen3.5-397B), an fp8_e4m3fn
# cache and 4-token verify windows, 4 lanes allow a 4,096-token KV block where
# 8 lanes get 2,816 tokens, so a ~98K-token sequence takes 25 blocks instead of
# 36 and pays the fixed per-block cost (masks, stitch, lane-chained softmax)
# less often: at ~98K-token contexts the attention call ran 15.1% faster at 64
# rows and 14.6% at 112 rows (standalone kernel benchmark, TPU7x), and the
# decode step 4.3% / 3.8% faster in the engine. The result is not bit-exact
# against 8 lanes (max abs 4.3e-4, bf16 rounding scale). Only that measured
# entry is listed. At 8 q heads or fewer with 4-token windows, and with 1-token
# windows, the tuned tiles give 8 lanes the 4,096-token block already, so fewer
# lanes there would only add kernel steps; other shapes were not measured.
_TUNED_DECODE_LANES: dict[tuple[object, int, int, int, jnp.dtype, int], int] = {
    (pltpu.ChipVersion.TPU_7X, 16, 1, 256, jnp.dtype(jnp.float8_e4m3fn), 4): 4,
}
# The context those lanes were measured at (tokens per sequence). A call whose
# block table holds fewer tokens per sequence keeps the default lanes.
TUNED_DECODE_LANES_MIN_CONTEXT = 98304


def tuned_decode_lanes(
    model_cfgs: configs.ModelConfigs,
    serve_cfgs: configs.ServingConfigs,
    tpu_info: pltpu.TpuInfo,
    decode_query_size: int,
) -> int | None:
    """The decode lanes `_TUNED_DECODE_LANES` lists for this chip, layer
    shape, KV dtype and decode query size, or None (the default lanes).
    Applied with ``tuned_tiles`` only, and only to a FULL-scope call whose
    block table holds at least `TUNED_DECODE_LANES_MIN_CONTEXT` tokens per
    sequence: the lanes were measured on the batched decode kernel at that
    context, and the CACHE_ONLY and NEW_TOKENS_ONLY passes of decode context
    parallelism keep the default."""
    if serve_cfgs.attention_scope != configs.AttentionScope.FULL:
        return None
    context = serve_cfgs.pages_per_seq * serve_cfgs.page_size
    if context < TUNED_DECODE_LANES_MIN_CONTEXT:
        return None
    key = (
        tpu_info.chip_version,
        model_cfgs.num_q_heads,
        model_cfgs.num_kv_heads,
        model_cfgs.head_dim,
        jnp.dtype(serve_cfgs.dtype_kv),
        decode_query_size,
    )
    return _TUNED_DECODE_LANES.get(key)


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
        "tile_options",
        "skip_empty_mixed",
        "cp_group_size",
        "attention_scope",
        "return_lse",
        "mask_invalid_v",
        "return_raw_output",
        "native_fp8",
        "native_fp8_prefill",
        "decode_exp2",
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
    tile_options: configs.TileOptions = configs.DEFAULT_TILE_OPTIONS,
    skip_empty_mixed: bool = False,
    cp_group_size: int | None = None,
    cp_rank: jax.Array | None = None,
    attention_scope: configs.AttentionScope = configs.AttentionScope.FULL,
    return_lse: bool = False,
    mask_invalid_v: bool | None = None,
    prepared_inputs: tuple[jax.Array, jax.Array] | None = None,
    return_raw_output: bool = False,
    native_fp8: configs.NativeFp8 = configs.NATIVE_FP8_OFF,
    native_fp8_prefill: configs.NativeFp8 = configs.NATIVE_FP8_OFF,
    decode_exp2: bool = False,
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
        tile_options: The decode lanes, and whether the default block sizes
            take the tuned tile rules (`configs.TileOptions`, see
            `calculate_block_sizes`). Defaults to 8 lanes and the heuristic's
            tiles. `schedule_capacity` takes the same object.
        skip_empty_mixed: Skip the MIXED call when it has no sequences: a call
            of at most decode_query_size tokens, and at most the DECODE bq_sz,
            without context parallelism (cp_group_size None) runs DECODE alone
            over every sequence, and any other call runs MIXED under a
            `lax.cond` on its sequence range. Defaults to False: DECODE and
            MIXED both run on every call. One conditional per attention layer
            changes how XLA schedules and places the whole compiled step.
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
            0.0 * NaN. It also decides whether the kernel zeroes its KV VMEM
            buffers at the start of each call: if True it does not, since every
            step zeroes the V rows past each lane's KV end as it loads them; if
            False it does, so a row a step does not fetch holds zeros or an
            earlier step's KV, never NaN. Defaults to None (True for
            SEQ_ALONG_LANE, False for HEAD_ALONG_SUBLANE).
        prepared_inputs: (q_hbm, new_kv_hbm), exactly as prepare_inputs returns
            them for the same arguments. If set, queries/keys/values are used
            only for their shapes and dtypes, and dynamic_k_scale /
            dynamic_v_scale must be None (prepare_inputs applies them).
        return_raw_output: If True, return the kernel's output buffer as is,
            without prepare_outputs, slicing or reshaping.
        native_fp8: Which DECODE matmuls run natively in the fp8 KV dtype, and
            how each operand is scaled (`configs.NativeFp8`). Needs an fp8
            SEQ_ALONG_LANE KV cache with static scales, and a chip with the
            fp8 matmul of the KV dtype (v6e has e5m2 x e5m2 only). Defaults
            to every operand off. On TPU7x, at 4 q / 1 KV head of 256 with an
            e4m3 cache and 4-token verify windows, against an f32 reference
            (relative L2 error) and in the time of one decode call at
            64 requests of 33,000 to 39,111 tokens:
            every operand off (the dequantizing kernel) 0.018, 0.598 ms;
            ROW PV 0.019, 0.599 ms; ROW QK 0.072, 0.598 ms;
            ROW QK and PV 0.073, 0.604 ms; STATIC PV 0.021, 0.597 ms;
            STATIC QK 0.080, 0.597 ms; STATIC QK and PV 0.080, 0.599 ms.
        native_fp8_prefill: The same for the PREFILL and MIXED kernels (ROW
            or STATIC operands). Defaults to every operand off.
        decode_exp2: Run the DECODE softmax in base 2; see
            `configs.ServingConfigs.decode_exp2`. Not applied with
            return_lse or soft_cap. Defaults to False.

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
        vmem_limit_bytes = cast(int, configs.get_tpu_info().vmem_capacity_bytes)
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

    if decode_exp2 and return_lse:
        logger.warning_once(
            "Batched RPA: decode_exp2 is not applied to calls that return the "
            "LSE (such as the DCP passes), whose callers merge LSEs in natural "
            "log; those calls keep the base-e decode softmax."
        )
    if decode_exp2 and soft_cap is not None:
        logger.warning_once(
            "Batched RPA: decode_exp2 is not applied with soft_cap, which caps "
            "the base-e scores; those calls keep the base-e decode softmax."
        )
    serve_cfgs = configs.ServingConfigs(
        native_fp8=native_fp8,
        native_fp8_prefill=native_fp8_prefill,
        decode_exp2=decode_exp2,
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
    )
    tpu_info = configs.get_tpu_info()
    # A native operand enters its matmul in the KV dtype against KV in that
    # dtype, so the chip needs that fp8 matmul, not only fp8 compute: v6e
    # reports fp8 throughput but supports e5m2 x e5m2 and not e4m3 x e4m3.
    kv_dtype = jnp.dtype(serve_cfgs.dtype_kv)
    for name in ("native_fp8", "native_fp8_prefill"):
        modes = getattr(serve_cfgs, name)
        if modes.any() and not tpu_info.fp8_ops_per_second:
            raise ValueError(
                f"{name}={modes} runs matmuls in fp8 on the MXU, which this chip "
                f"({tpu_info.chip_version}) does not have; leave {name} off."
            )
        if modes.any() and not tpu_info.is_matmul_supported(kv_dtype, kv_dtype):
            raise ValueError(
                f"{name}={modes} runs {kv_dtype} x {kv_dtype} matmuls in fp8 on "
                f"the MXU, which this chip ({tpu_info.chip_version}) does not "
                f"support; leave {name} off."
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
        tile_options=tile_options,
    )
    # Pre-allocate LSE buffer.
    lse_hbm_init: jax.Array | None = None
    if return_lse:
        num_lanes = configs.get_tpu_info().num_lanes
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

    def run_rpa_kernel(
        mode: configs.RpaCase,
        o_hbm_alias_q_hbm: jax.Array,
        kv_cache: jax.Array,
        lse_hbm_in: jax.Array | None,
        dist: jax.Array = distribution,
    ):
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
            distribution=dist,
        )
        need = configs.worst_case_schedule_chunks(cfgs)
        if need > configs.MAX_SCHEDULE_CHUNKS:
            logger.warning_once(
                "Batched RPA %s: the worst-case batch for this shape needs %d "
                "schedule chunks of %d steps, but the HBM schedule holds %d. A "
                "step whose schedule runs past it drops the steps beyond the "
                "cap: the sequences they cover get no attention output, and "
                "(unless skip_kv_update is set) the new tokens of those steps "
                "are not written to the KV cache, so their later steps are "
                "wrong too.",
                mode,
                need,
                cfgs.max_steps_ub,
                configs.MAX_SCHEDULE_CHUNKS,
            )
        # Select metadata computer class.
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
            dist,
            page_indices,
            cfgs=cfgs,
            computer_cls=computer_cls,
            extra_scalars=extra_scalars,
        )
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

    # With skip_empty_mixed, a call of at most decode_query_size tokens runs
    # DECODE alone over every sequence, and any other call skips MIXED at run
    # time (lax.cond) when its sequence range is empty. Otherwise DECODE and
    # MIXED both run on every call. The conditional, one per attention layer,
    # changes how XLA schedules and places the whole compiled step, which can
    # change the rounding of other ops in the step; so it is opt-in.
    effective_decode_blocks = decode_block_sizes or default_decode
    if (
        skip_empty_mixed
        and serve_cfgs.total_q_tokens
        <= min(decode_query_size, effective_decode_blocks.bq_sz)
        and cp_group_size is None
    ):
        decode_dist = jnp.repeat(distribution[2:3], 3)
        o_hbm_alias_q_hbm, kv_cache, lse_hbm = run_rpa_kernel(
            configs.RpaCase.DECODE, q_hbm, kv_cache, lse_hbm_init, decode_dist
        )
    elif not skip_empty_mixed:
        o_hbm_alias_q_hbm, kv_cache, lse_hbm = run_rpa_kernel(
            configs.RpaCase.DECODE, q_hbm, kv_cache, lse_hbm_init
        )
        o_hbm_alias_q_hbm, kv_cache, lse_hbm = run_rpa_kernel(
            configs.RpaCase.MIXED, o_hbm_alias_q_hbm, kv_cache, lse_hbm
        )
    else:
        o_hbm_alias_q_hbm, kv_cache, lse_hbm = run_rpa_kernel(
            configs.RpaCase.DECODE, q_hbm, kv_cache, lse_hbm_init
        )
        # Skip the MIXED call when its sequence range
        # [distribution[0], distribution[2]) (`configs.RpaConfigs.seq_range`)
        # is empty.
        if return_lse:

            def _do_mixed_lse(args):
                o_in, kv_in, lse_in = args
                return run_rpa_kernel(configs.RpaCase.MIXED, o_in, kv_in, lse_in)

            o_hbm_alias_q_hbm, kv_cache, lse_hbm = jax.lax.cond(
                distribution[0] < distribution[2],
                _do_mixed_lse,
                lambda args: args,
                (o_hbm_alias_q_hbm, kv_cache, lse_hbm),
            )
        else:

            def _do_mixed(args):
                o_in, kv_in = args
                o_out, kv_out, _ = run_rpa_kernel(
                    configs.RpaCase.MIXED, o_in, kv_in, None
                )
                return o_out, kv_out

            o_hbm_alias_q_hbm, kv_cache = jax.lax.cond(
                distribution[0] < distribution[2],
                _do_mixed,
                lambda args: args,
                (o_hbm_alias_q_hbm, kv_cache),
            )
            lse_hbm = None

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


def schedule_capacity(
    *,
    mode: configs.RpaCase,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    num_seqs: int,
    pages_per_seq: int,
    page_size: int,
    dtype_q: jnp.dtype,
    dtype_kv: jnp.dtype,
    kv_layout: configs.KVLayout = configs.KVLayout.HEAD_ALONG_SUBLANE,
    vmem_limit_bytes: int | None = None,
    decode_query_size: int = 1,
    tile_options: configs.TileOptions = configs.DEFAULT_TILE_OPTIONS,
    total_q_tokens: int = 0,
) -> tuple[int, int, int]:
    """(pairs, bq, bkv): how many (query block, KV block) pairs one ``mode``
    call over ``num_seqs`` sequences of ``pages_per_seq`` pages can
    schedule without dropping a step, and the query and KV tiles it plans
    with, as ragged_paged_attention picks them (no sliding window) for
    DECODE queries of up to ``decode_query_size`` tokens, a speculative
    verify window. The runner refuses a step that needs more pairs. A
    non-causal call plans the same tiles and, wherever a step can overflow,
    holds the same pairs; it only schedules more of them for a step.

    ``tile_options`` is ragged_paged_attention's argument of that name, and
    a caller passes the object the layer's kernel runs with: its decode
    lanes and tuned tiles change the tiles and the lanes, and so the pairs.

    Only the tuned tiles read ``total_q_tokens``: they clamp the MIXED bq
    to it, aligned to the MXU width. Pass at least the most query tokens
    of any call the plan is for. A call of no more tokens takes this bq,
    or a smaller one that holds all of its tokens, so each of its
    sequences fits one q block at either bq and it schedules the pairs
    counted with this one. A call of more tokens can take a larger bq that
    this one does not divide, and a causal sequence of it can then need
    more pairs than counted: on TPU7x, at 6 q / 1 KV head of 256 with an
    fp8 SEQ_ALONG_LANE cache, a plan at 512 tokens (bq 512) counts 3 pairs
    for 1,000 tokens behind 1, which a call of 1,024 tokens (bq 768)
    schedules in 4.
    0, the default, plans one MXU width, which divides the bq of every
    call while the page size is a power of two: it counts no fewer pairs
    than a call schedules, and more for a call with a larger bq.

    The schedule kernel packs one pair per lane of every step, so the HBM
    schedule holds max_schedule_size_multiplier * max_steps_ub * batch_size
    pairs. The multiplier grows with the token bucket, but a step can
    overflow only in a bucket whose worst case is past MAX_SCHEDULE_CHUNKS,
    and there the multiplier is the cap (or the serving value, if larger).
    In every other bucket the schedule holds the worst case, so no step
    overflows it. The pairs at the cap are therefore exact wherever a step
    can overflow, and no step that fits is refused.
    """
    if vmem_limit_bytes is None:
        vmem_limit_bytes = cast(int, pltpu.get_tpu_info().vmem_capacity_bytes)
    model_cfgs = configs.ModelConfigs(
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        mask_value=0.0,
    )
    serve_cfgs = configs.ServingConfigs(
        num_seqs=num_seqs,
        page_size=page_size,
        total_q_tokens=total_q_tokens,
        num_page_indices=num_seqs * pages_per_seq,
        dtype_q=jnp.dtype(dtype_q),
        dtype_kv=jnp.dtype(dtype_kv),
        dtype_out=jnp.dtype(dtype_q),
        kv_layout=kv_layout,
        decode_query_size=decode_query_size,
    )
    decode, mixed = calculate_block_sizes(
        model_cfgs,
        serve_cfgs,
        vmem_limit_bytes,
        decode_query_size=decode_query_size,
        tile_options=tile_options,
    )
    block = decode if mode == configs.RpaCase.DECODE else mixed
    cfgs = configs.RpaConfigs(
        block=block,
        model=model_cfgs,
        serve=serve_cfgs,
        mode=mode,
        vmem_limit_bytes=vmem_limit_bytes,
    )
    chunks = max(serve_cfgs.max_schedule_size_multiplier, configs.MAX_SCHEDULE_CHUNKS)
    return chunks * cfgs.max_steps_ub * block.batch_size, block.bq_sz, block.bkv_sz
