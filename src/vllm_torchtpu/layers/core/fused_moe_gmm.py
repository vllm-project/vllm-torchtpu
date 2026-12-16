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

import functools
import os
from typing import Any

import jax
from jax import lax
from jax import numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import numpy as np

import vllm_torchtpu.envs as envs
from vllm_torchtpu.kernels.experimental.moe_dense_expert import (
    can_use_dense_expert,
    dense_expert_moe,
)
from vllm_torchtpu.kernels.megablox.gmm_v2 import (
    get_packing_factor,
    gmm_v2,
    gmm_v2_with_row_sum_sq,
)
from vllm_torchtpu.kernels.megablox.moe_onehot_unpermute import (
    blockwise_onehot_unpermute,
    can_use_blockwise_onehot_unpermute,
)
from vllm_torchtpu.kernels.sparse_core.moe_route_compact import (
    build_halfcube_ep8_luts,
    build_r1_ep_luts,
    build_r2_load_luts,
    build_r2_load_luts_from_thresh,
    can_use_sc_moe_route_and_compact,
    sc_moe_route_and_compact,
)
from vllm_torchtpu.kernels.sparse_core.ragged_gather_reduce import (
    ragged_gather_reduce as ragged_gather_reduce_v1,
)
from vllm_torchtpu.kernels.sparse_core.ragged_gather_reduce_v2.wrapper import (
    ragged_gather_reduce_v2,
)
from vllm_torchtpu.kernels.sparse_core.ragged_gather_reduce_v3 import (
    partition_counts as rgr3_partition_counts,
)
from vllm_torchtpu.kernels.sparse_core.ragged_gather_reduce_v3 import (
    ragged_gather_reduce as ragged_gather_reduce_v3,
)
from vllm_torchtpu.kernels.sparse_core.ragged_gather_reduce_v3 import (
    ragged_gather_reduce_halves as ragged_gather_reduce_v3_halves,
)
from vllm_torchtpu.kernels.sparse_core.ragged_gather_reduce_v3 import (
    token_block_alignment,
)
from vllm_torchtpu.kernels.sparse_core.ragged_gather_v2 import ragged_gather_v2
from vllm_torchtpu.kernels.sparse_core.ragged_gather_v3 import (
    ragged_gather_fp8_colpacked_v3,
    ragged_gather_v3,
    sc_ragged_gather_scales_v3,
    sp_ragged_gather_scales_sc_enabled,
)
from vllm_torchtpu.kernels.sparse_core.support import get_sparse_core_info
from vllm_torchtpu.layers.core.vmem_moe_route_prep import (
    fused_vmem_moe_route_prep,
    supports_vmem_moe_fused_route_prep,
    vmem_moe_fused_route_prep_enabled,
)
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


def _select_ragged_gather_reduce(version: str):
    return {
        "v1": ragged_gather_reduce_v1,
        "v2": ragged_gather_reduce_v2,
        "v3": ragged_gather_reduce_v3,
    }[version]


# The server sets its environment before importing model code, so the selected
# EP combine remains fixed for the process lifetime. The default is v2; set
# RAGGED_GATHER_REDUCE_VERSION=v3 to select the destination-major kernel for EP.
# The non-EP combine in moe_gmm selects that kernel directly.
ragged_gather_reduce = _select_ragged_gather_reduce(envs.RAGGED_GATHER_REDUCE_VERSION)

_ONEHOT_AUTO_CAP = 512
# Fixed at import, like the other MoE algorithm selectors.
_DENSE_EXPERT_THRESHOLD = envs.TPU_MOE_DENSE_EXPERT_THRESHOLD
# Fixed at import: build the MoE permutation from one packed sort.
_SINGLE_SORT = envs.TPU_MOE_SINGLE_SORT
# Fixed at import: let the counting sort replace the comparison sorts on the
# non-ragged paths (EP one-hot permute and non-EP TP). Off, those paths run
# the packed single sort or the three-sort form; ragged permute is unaffected.
_COUNTING_SORT = envs.TPU_MOE_COUNTING_SORT
# Routed-row cap for the one-hot EP permute and non-EP paths. Up to here the
# counting sort (or, where it declines, the packed single sort) replaces the
# three-sort form; above it the three sorts stay. Past this point the single
# sort's inverse-permutation scatter costs more than the sorts it replaces,
# and the counting sort's rank contraction does too at 256+ local experts.
_SINGLE_SORT_MAX_ROWS = 2048
# Rows per block of the counting sort's rank contraction: the triangular
# matmul is B x B, so this trades that against the number of blocks.
_COUNTING_SORT_BLOCK = 512
# Up to one counting-sort block on non-ragged paths, scattering token ids
# through the counting sort's positions is cheaper than the packed value sort
# it replaces and leaves the decode routing prep with no comparison sort.
# Ragged permute keeps the packed sort so SparseCore gather overlap is
# unchanged, and past one block the scatter costs more than that sort.
_COUNTING_SORT_SCATTER_MAX_ROWS = _COUNTING_SORT_BLOCK


def resolve_onehot_permute_threshold() -> int:
    """Routed-row count at/below which MoE permute+combine run as TensorCore
    one-hot matmuls instead of the SparseCore gather/reduce kernels.

    Auto (env unset/empty/negative) resolves to ``min(SC block rows - 1,
    _ONEHOT_AUTO_CAP)`` on SparseCore TPUs and 0 elsewhere. An explicit
    ``ONEHOT_MOE_PERMUTE_THRESHOLD`` wins: 0 disables the one-hot path, a
    positive value forces that threshold.
    """
    explicit = envs.ONEHOT_MOE_PERMUTE_THRESHOLD
    if explicit is not None and explicit >= 0:
        return explicit
    sc_info = get_sparse_core_info()
    if sc_info is None:
        return 0
    block_rows = sc_info.num_lanes * sc_info.num_cores * sc_info.num_subcores
    # Allow M == _ONEHOT_AUTO_CAP (512, e.g. DP=4 c=64 topk=8) to stay on the
    # fast TensorCore one-hot path rather than falling off by 1 row at 511.
    threshold = min(block_rows, _ONEHOT_AUTO_CAP)

    return threshold


def unpack_fp4_to_e2m1(w_packed: jax.Array) -> jax.Array:
    """Unpack a uint8-packed E2M1 weight (2 fp4 per byte along the last axis)
    into ``float4_e2m1fn`` and move the contracting axis into GMM layout. Input
    is the checkpoint layout ``[..., N, K/2]`` (output-major, packed contracting
    dim last); output is ``[..., K, N]`` to match the ``[size_group, size_k,
    size_n]`` rhs gmm_v2 expects. Run this once at weight load so the forward
    pass hands native fp4 straight to the kernel with no per-forward unpack."""
    fp4 = jax.lax.bitcast_convert_type(w_packed, jnp.float4_e2m1fn)
    fp4 = fp4.reshape(*w_packed.shape[:-1], -1)  # [..., N, K]
    return jnp.swapaxes(fp4, -1, -2)  # [..., K, N]


def requant_unpack_kmajor(
    w_packed: jax.Array, scale_f: jax.Array, block: int
) -> tuple[jax.Array, jax.Array]:
    """W4A8 requantization in JAX: unpack the checkpoint block-16 fp4 weight,
    dequantize with its fused scale, requantize to ``block`` fp4, and lay out
    K-major for gmm_v2. Input is checkpoint layout ``[..., N, K/2]`` packed
    uint8 with fused fp32 block-16 ``scale_f`` ``[..., N, K/16]``; output is
    native fp4 ``[..., K, N]`` plus the fp32 kernel scale ``[..., K/block, 1,
    N]``. Requantizing in JAX (not torch) keeps the dequantized weight off the
    host and rounds to fp4 with the cast the kernel expects."""
    fp4 = jax.lax.bitcast_convert_type(w_packed, jnp.float4_e2m1fn)
    fp4 = fp4.reshape(*w_packed.shape[:-1], -1)  # [..., N, K]
    size_k = fp4.shape[-1]
    num_in_blocks = scale_f.shape[-1]
    dequant = (
        fp4.astype(jnp.float32).reshape(
            *fp4.shape[:-1], num_in_blocks, size_k // num_in_blocks
        )
        * scale_f[..., None]
    ).reshape(*fp4.shape[:-1], size_k)
    fp4_max = float(jnp.finfo(jnp.float4_e2m1fn).max)
    blocked = dequant.reshape(*dequant.shape[:-1], size_k // block, block)
    scale = jnp.max(jnp.abs(blocked), axis=-1, keepdims=True) * (1.0 / fp4_max)
    scale_inv = jnp.where(scale == 0, 0.0, 1.0 / scale)
    requant = jnp.clip(blocked * scale_inv, -fp4_max, fp4_max).astype(jnp.float4_e2m1fn)
    requant = requant.reshape(*dequant.shape[:-1], size_k)  # [..., N, K]
    scale = scale.squeeze(-1).astype(jnp.float32)  # [..., N, K/block]
    return (
        jnp.swapaxes(requant, -1, -2),
        jnp.expand_dims(jnp.swapaxes(scale, -1, -2), -2),
    )


def requant_mxfp4_unpack_kmajor(
    w_packed: jax.Array,
    scale_u8: jax.Array,
    block: int = 128,
    *,
    compact_3d: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Requantize block-32 MXFP4 (packed E2M1 + UE8M0) to ``block >= 128`` native FP4.

    Reconstructs exact block-32 weights on-device per expert (bounded scratch HBM)
    and selects the minimum-MSE scale per ``block`` from power-of-2 and amax/6
    candidates, returning K-major ``float4_e2m1fn`` ``[..., K, N]`` and FP32
    ``[..., K//block, 1, N]`` scales (or 3D ``[..., K//block, N]`` when
    ``compact_3d=True`` to eliminate 8x TPU sublane padding and the per-step
    ``{3,2,1,0}->{3,1,2,0}`` scale copy in ``ergo_small_batch_vmem_moe``).
    """
    orig_ndim = w_packed.ndim
    wp_3d = w_packed[None, ...] if orig_ndim == 2 else w_packed
    su8_3d = scale_u8[None, ...] if orig_ndim == 2 else scale_u8
    n_dim = wp_3d.shape[-2]
    size_k = wp_3d.shape[-1] * 2
    if size_k % block != 0 or block % 32 != 0:
        raise ValueError(
            f"requant_mxfp4_unpack_kmajor requires K ({size_k}) % block ({block}) == 0 "
            "and block % 32 == 0."
        )
    num_blocks = size_k // block
    sub_per_blk = block // 32
    fp4_max = float(jnp.finfo(jnp.float4_e2m1fn).max)

    def _requant_one(pair):
        wp_e, su8_e = pair
        fp4 = jax.lax.bitcast_convert_type(wp_e, jnp.float4_e2m1fn).reshape(
            n_dim, size_k
        )
        u32 = su8_e.astype(jnp.uint32)
        bits = jnp.where(
            u32 == 0, jnp.uint32(1 << 22), lax.shift_left(u32, jnp.uint32(23))
        )
        s32 = lax.bitcast_convert_type(bits, jnp.float32)  # [N, K // 32]
        dequant = (
            fp4.astype(jnp.float32).reshape(n_dim, size_k // 32, 32) * s32[..., None]
        ).reshape(n_dim, num_blocks, block)

        s32_max = jnp.max(
            s32.reshape(n_dim, num_blocks, sub_per_blk), axis=-1, keepdims=True
        )
        amax = jnp.max(jnp.abs(dequant), axis=-1, keepdims=True)
        s_amax6 = amax * jnp.float32(1.0 / fp4_max)
        exp_ceil = jnp.ceil(
            jnp.log2(jnp.maximum(s_amax6, jnp.float32(2.0**-126)))
        ).astype(jnp.int32)
        s_pot_ceil = jnp.where(
            amax > 0.0,
            jnp.ldexp(jnp.float32(1.0), jnp.clip(exp_ceil, -126, 127)),
            jnp.float32(0.0),
        )
        cands = jnp.stack(
            [s_pot_ceil, s32_max, s32_max * jnp.float32(0.5), s_amax6], axis=0
        )

        init_err = jnp.full((n_dim, num_blocks, 1), jnp.inf, dtype=jnp.float32)
        init_q = jnp.zeros((n_dim, num_blocks, block), dtype=jnp.float4_e2m1fn)
        init_s = jnp.zeros((n_dim, num_blocks, 1), dtype=jnp.float32)

        def _eval_cand(ci, state):
            best_err, best_q, best_s = state
            sc = cands[ci]
            sc_inv = jnp.where(sc == 0.0, jnp.float32(0.0), jnp.float32(1.0) / sc)
            q_c = jnp.clip(dequant * sc_inv, -fp4_max, fp4_max).astype(
                jnp.float4_e2m1fn
            )
            recon = q_c.astype(jnp.float32) * sc
            err = jnp.sum(jnp.square(dequant - recon), axis=-1, keepdims=True)
            better = err < best_err
            return (
                jnp.where(better, err, best_err),
                jnp.where(better, q_c, best_q),
                jnp.where(better, sc, best_s),
            )

        _, best_q, best_s = lax.fori_loop(0, 4, _eval_cand, (init_err, init_q, init_s))
        best_q = best_q.reshape(n_dim, size_k)
        best_s = best_s.squeeze(-1).astype(jnp.float32)
        best_s = jnp.where(amax.squeeze(-1) == 0.0, jnp.float32(0.0), best_s)
        s_kmajor = jnp.swapaxes(best_s, -1, -2)
        if not compact_3d:
            s_kmajor = jnp.expand_dims(s_kmajor, -2)
        return jnp.swapaxes(best_q, -1, -2), s_kmajor

    w_out, s_out = lax.map(_requant_one, (wp_3d, su8_3d))
    if orig_ndim == 2:
        return w_out[0], s_out[0]
    return w_out, s_out


def promote_mxfp4_to_kmajor_fp8(
    w_packed: jax.Array, scale_u8: jax.Array, block: int
) -> tuple[jax.Array, jax.Array]:
    """Losslessly promote MXFP4 (E2M1 + block-32 UE8M0) to K-major E4M3 FP8.

    Any block whose UE8M0 exponents satisfy ``e_max - e <= 13`` maps
    bit-for-bit identically into ``float8_e4m3fn`` (``max E2M1 = 6``,
    ``6 * 2^6 = 384 <= 448``) with power-of-2 FP32 scale
    ``2^((e_max - 127) - 6)``. On real ``Amazon-FMR/Ergo`` weights, max
    exponent spread is ``<= 8`` even across full K (per-channel), so weight
    reconstruction is 100.0000% bit-exact (``rel_err = 0.0``) while unlocking
    native ``W8A8`` FP8 MXU (4,614 TF/chip on TPU v7x) inside ``gmm_v2``.

    ``block <= 0`` promotes to full per-channel (``block = K``).
    """
    fp4 = jax.lax.bitcast_convert_type(w_packed, jnp.float4_e2m1fn)
    fp4 = fp4.reshape(*w_packed.shape[:-1], -1)  # [..., N, K]
    size_k = fp4.shape[-1]
    blk = size_k if block <= 0 else block
    num_in_blocks = scale_u8.shape[-1]
    in_block = size_k // num_in_blocks
    if size_k % blk != 0 or blk % in_block != 0:
        raise ValueError(
            f"promote_mxfp4_to_kmajor_fp8 requires K ({size_k}) % block ({blk}) == 0 "
            f"and block ({blk}) % in_block ({in_block}) == 0."
        )
    num_out_blocks = size_k // blk
    sub_per_blk = blk // in_block

    e_u8 = scale_u8.astype(jnp.int32).reshape(
        *scale_u8.shape[:-1], num_out_blocks, sub_per_blk
    )
    e_max = jnp.max(e_u8, axis=-1, keepdims=True)
    # Shift exponents so max scale in each block maps to 2^6 (6*64 = 384 <= 448).
    all_zero_e = e_max == 0
    rel_shift = jnp.where(all_zero_e, jnp.int32(0), jnp.int32(6) - (e_max - e_u8))
    rel_scale = jnp.where(
        rel_shift < -15,
        jnp.float32(0.0),
        jnp.ldexp(jnp.float32(1.0), jnp.clip(rel_shift, -15, 6)),
    )
    vals = (
        fp4.astype(jnp.float32).reshape(
            *fp4.shape[:-1], num_out_blocks, sub_per_blk, in_block
        )
        * rel_scale[..., None]
    ).reshape(*fp4.shape[:-1], size_k)
    fp8_max = float(jnp.finfo(jnp.float8_e4m3fn).max)
    w_fp8 = jnp.clip(vals, -fp8_max, fp8_max).astype(jnp.float8_e4m3fn)
    e_max_sq = e_max.squeeze(-1)
    out_exp = jnp.where(e_max_sq == 0, jnp.int32(-127), e_max_sq - jnp.int32(133))
    out_scale = jnp.ldexp(jnp.float32(1.0), out_exp).astype(jnp.float32)
    return (
        jnp.swapaxes(w_fp8, -1, -2),
        jnp.expand_dims(jnp.swapaxes(out_scale, -1, -2), -2),
    )


def quantize_to_native_fp4_kmajor(
    w: jax.Array, block: int, pack: bool = True
) -> tuple[jax.Array, jax.Array]:
    """Quantize K-major float weight ([..., K, N]) to packed uint8 e2m1 and
    per-block FP32 scale.
    Returns uint8 to safely cross the PyTorch/JAX bridge before unpacking in gmm_v2.

    ``pack=False`` returns the same values as ``float4_e2m1fn`` [..., K, N]
    instead -- what the fused EP MoE kernel's FP4 form reads, and what torch
    receives as a native ``torch.float4_e2m1fn_x2`` tensor. Only the transport
    differs: the quantization above is one cast either way, so the two forms
    carry bit-identical weights and a caller may choose per layer.

    TODO: Make a more generic version of this function;
    possibly combine with quantize_tensor_to_fp4
    """

    size_k = w.shape[-2]
    num_blocks = size_k // block
    blocked = w.astype(jnp.float32).reshape(
        *w.shape[:-2], num_blocks, block, w.shape[-1]
    )
    fp4_max = float(jnp.finfo(jnp.float4_e2m1fn).max)
    abs_max = jnp.max(jnp.abs(blocked), axis=-2, keepdims=True)
    scale = abs_max / fp4_max
    scale_inv = jnp.where(scale == 0, 0.0, 1.0 / scale)
    quantized = jnp.clip(blocked * scale_inv, -fp4_max, fp4_max).astype(
        jnp.float4_e2m1fn
    )
    quantized = quantized.reshape(*w.shape[:-2], size_k, w.shape[-1])  # [..., K, N]

    scale = scale.astype(jnp.float32)  # [..., num_blocks, 1, N]
    if not pack:
        return quantized, scale

    # Real e2m1 bit-packing (2 values/byte along K), matching gmm_v2's own
    # should_unpack/bitcast(quant_dtype) unpacking convention.
    pairs = quantized.reshape(*w.shape[:-2], size_k // 2, 2, w.shape[-1])
    pairs = jnp.swapaxes(pairs, -1, -2)  # [..., K/2, N, 2] -- pair axis last
    packed = jax.lax.bitcast_convert_type(pairs, jnp.uint8)  # [..., K/2, N]

    return packed, scale


_ERGO_GMM_FP4_W4A8 = os.environ.get(
    "ERGO_GMM_FP4_W4A8", "0"
).strip().lower() not in ("0", "false", "no", "off")


def _ergo_gmm_folded_rms_norm() -> bool:
    """Opt-in folded per-expert RMSNorm across fast stock-tiled gmm2 + combine."""
    return os.environ.get("ERGO_GMM_FOLDED_RMS_NORM", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _can_use_folded_gmm_rms_norm(
    w2: jax.Array,
    expert_output_norm_scale: jax.Array | None,
    *,
    return_sorted: bool = False,
    topk_weights_dtype: jnp.dtype | None = None,
) -> bool:
    if (
        not _ergo_gmm_folded_rms_norm()
        or return_sorted
        or expert_output_norm_scale is None
    ):
        return False
    if topk_weights_dtype is not None and jnp.dtype(topk_weights_dtype) != jnp.float32:
        return False
    if w2.ndim != 3 or expert_output_norm_scale.ndim != 2:
        return False
    if (
        w2.shape[0] != expert_output_norm_scale.shape[0]
        or w2.shape[-1] != expert_output_norm_scale.shape[1]
    ):
        return False
    try:
        num_lanes = pltpu.get_tpu_info().num_lanes
    except ValueError:
        return False
    return w2.shape[-1] % num_lanes == 0


def gmm_wrapper_with_row_sum_sq(
    lhs,
    rhs,
    rhs_scale,
    rhs_bias,
    group_sizes,
    group_offset,
    zero_initialize=False,
    fuse_act=None,
    preferred_element_type=None,
    rhs_quant_dtype=None,
    expected_m=None,
    out_rms_norm_scale=None,
    lhs_scale=None,
) -> tuple[jax.Array, jax.Array]:
    is_fp4_weight = (
        jnp.issubdtype(rhs.dtype, jnp.floating)
        and jax.dtypes.itemsize_bits(rhs.dtype) == 4
    )
    return gmm_v2_with_row_sum_sq(
        lhs=lhs,
        rhs=rhs,
        rhs_scale=rhs_scale,
        rhs_bias=rhs_bias,
        group_sizes=group_sizes,
        group_offset=group_offset[0],
        zero_initialize=zero_initialize,
        fuse_act=fuse_act,
        preferred_element_type=preferred_element_type,
        maybe_quantize_lhs=(not is_fp4_weight) or _ERGO_GMM_FP4_W4A8,
        rhs_quant_dtype=rhs_quant_dtype,
        out_rms_norm_scale=out_rms_norm_scale,
        expected_m=expected_m,
        lhs_scale=lhs_scale,
    )


def gmm_wrapper(
    lhs,
    rhs,
    rhs_scale,
    rhs_bias,
    group_sizes,
    group_offset,
    zero_initialize=False,
    fuse_act=None,
    preferred_element_type=None,
    rhs_quant_dtype=None,
    expected_m=None,
    out_rms_norm_scale=None,
    lhs_scale=None,
):
    is_fp4_weight = (
        jnp.issubdtype(rhs.dtype, jnp.floating)
        and jax.dtypes.itemsize_bits(rhs.dtype) == 4
    )
    return gmm_v2(
        lhs=lhs,
        rhs=rhs,
        rhs_scale=rhs_scale,
        rhs_bias=rhs_bias,
        group_sizes=group_sizes,
        group_offset=group_offset[0],
        zero_initialize=zero_initialize,
        fuse_act=fuse_act,
        preferred_element_type=preferred_element_type,
        maybe_quantize_lhs=(not is_fp4_weight) or _ERGO_GMM_FP4_W4A8,
        rhs_quant_dtype=rhs_quant_dtype,
        out_rms_norm_scale=out_rms_norm_scale,
        expected_m=expected_m,
        lhs_scale=lhs_scale,
    )


def _counting_sort_positions(
    sort_keys: jax.Array, num_buckets: int
) -> tuple[jax.Array | None, jax.Array | None]:
    """Stable counting sort: row -> its position in the sorted order.

    `jnp.argsort(jnp.argsort(keys))` spends a second comparison sort over M
    distinct values on what is really the inverse of the first permutation.
    The keys take only `num_buckets` values, so the rank within a bucket comes
    from a triangular matmul on the one-hot block -- MXU work proportional to
    M*block*num_buckets instead of a length-M sort -- and the bucket totals
    fall out of the same histogram, which is exactly `group_sizes`.
    """
    m = sort_keys.shape[0]
    block = min(_COUNTING_SORT_BLOCK, m)
    if num_buckets > block:
        # XLA miscompiles the rank matmul here on jaxlib 0.10.2 + libtpu
        # 0.0.44.1: under jit the positions come back not a permutation. Only
        # num_buckets > block is affected, so that is the excluded region.
        return None, None
    pad = -m % block
    if pad:
        # The sentinel bucket sorts after every real one, so padding into it
        # leaves the real bucket bases untouched; the caller slices the
        # sentinel off `counts` anyway.
        sort_keys = jnp.pad(sort_keys, (0, pad), constant_values=num_buckets - 1)
    onehot = jax.nn.one_hot(
        sort_keys.reshape(-1, block), num_buckets, dtype=jnp.bfloat16
    )
    # The histogram rides along as one more row of the contraction the rank
    # matmul already performs. Exact: 0/1 summands, at most `block` of them.
    lower = jnp.concatenate(
        [
            jnp.ones((1, block), jnp.bfloat16),
            jnp.tril(jnp.ones((block, block), jnp.bfloat16), -1),
        ],
        axis=0,
    )
    both = jnp.einsum("ij,bje->bie", lower, onehot, preferred_element_type=jnp.float32)
    hist = both[:, 0, :]
    rank = both[:, 1:, :]
    # Prefix sums via MXU triangular contractions avoid VPU `reduce-window`
    # scans (`jnp.cumsum`), and single-block inputs skip the block prefix.
    upper_buckets = jnp.triu(jnp.ones((num_buckets, num_buckets), jnp.bfloat16), 1)
    if hist.shape[0] == 1:
        counts = hist[0]
        base = jnp.einsum(
            "e,ef->f",
            counts,
            upper_buckets,
            precision=jax.lax.Precision.HIGHEST,
            preferred_element_type=jnp.float32,
        )[None, :]
    else:
        counts = hist.sum(axis=0)
        bucket_offset = jnp.einsum(
            "e,ef->f",
            counts,
            upper_buckets,
            precision=jax.lax.Precision.HIGHEST,
            preferred_element_type=jnp.float32,
        )
        if hist.shape[0] <= _COUNTING_SORT_BLOCK:
            lower_blocks = jnp.tril(
                jnp.ones((hist.shape[0], hist.shape[0]), jnp.bfloat16), -1
            )
            block_offset = jnp.einsum(
                "ab,be->ae",
                lower_blocks,
                hist,
                precision=jax.lax.Precision.HIGHEST,
                preferred_element_type=jnp.float32,
            )
        else:
            block_offset = jnp.cumsum(hist, axis=0) - hist
        base = block_offset + bucket_offset
    pos = ((base[:, None, :] + rank) * onehot).sum(axis=2)
    return pos.reshape(-1)[:m].astype(jnp.int32), counts.astype(jnp.int32)


def _single_sort_permutation(
    sort_keys: jax.Array, topk: int, flat_bits: int
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Returns the stable argsort of `sort_keys`, its inverse, and token ids.

    Packing (key, flat position) into one int32 makes a single unstable sort
    order entries like a stable argsort. The inverse is a scatter, and flat
    position p belongs to token p // topk.
    """
    pos = jnp.arange(sort_keys.shape[0], dtype=jnp.int32)
    packed = jax.lax.sort(jnp.left_shift(sort_keys, flat_bits) | pos, is_stable=False)
    sorted_indices = jnp.bitwise_and(packed, (1 << flat_bits) - 1)
    revert = jnp.zeros_like(pos).at[sorted_indices].set(pos, unique_indices=True)
    return sorted_indices, revert, sorted_indices // topk


def prepare_routed_gmm_inputs(
    hidden_states_local: jax.Array,
    topk_indices_local: jax.Array,
    topk_weights_local: jax.Array,
    *,
    local_num_experts: int,
    topk: int,
    use_ep: bool,
    use_sparse_core: bool,
    onehot_moe_permute_threshold: int = 0,
    skip_padded_tokens: bool = False,
    row_info: jax.Array | None = None,
    hidden_scale: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Prepare the local-only routing layout using already-local expert ids.

    With ``skip_padded_tokens=True`` the valid mask also drops the padded rows'
    routes. With ``row_info`` (BF16 MoE: a 1-element int32 array holding the
    number of valid prefix rows), rows at index ``>= row_info[0]`` are padding,
    and real rows keep stock dispatch even if a routing weight is zero. Without
    ``row_info`` (FP8 / MXFP4 MoE), the caller zeroed the padded rows' routing
    weights and routes whose weight is zero are dropped. ``row_info`` is
    ignored without ``skip_padded_tokens``.

    For non-EP runs `topk_indices_local` is always non-negative, so without
    ``skip_padded_tokens`` the valid-mask path computed below is a no-op
    (jnp.where on an all-True mask). For EP, the caller applies the expert-map
    remap upstream (inside this JIT) and marks non-local entries with a
    negative id which the mask filters out. Always running the masked branch
    keeps a single code path.
    """
    num_tokens_local = hidden_states_local.shape[0]
    topk_indices_flat = topk_indices_local.flatten()
    topk_weights_flat = topk_weights_local.flatten()
    token_indices_flat = jnp.arange(num_tokens_local, dtype=jnp.int32).repeat(topk)

    if skip_padded_tokens and row_info is not None:
        valid_mask = (topk_indices_flat >= 0) & (
            token_indices_flat < row_info.reshape(-1)[0]
        )
    elif skip_padded_tokens:
        # Padded tokens keep their selected expert ids, but carry zero
        # expert routing weights. Treat them as invalid to remove them
        # from GMM work.
        valid_mask = (topk_indices_flat >= 0) & (topk_weights_flat != 0)
    else:
        valid_mask = topk_indices_flat >= 0
    sort_keys = jnp.where(valid_mask, topk_indices_flat, local_num_experts)
    # The keys take only `local_num_experts + 1` values, so a counting sort
    # gives the positions and `group_sizes` without a second comparison sort:
    # on the ragged permute at any row count (as before), and -- unless
    # TPU_MOE_COUNTING_SORT stands it down -- on the one-hot and non-EP paths
    # within the single sort's envelope, where it replaces that sort. On
    # non-ragged paths within `_COUNTING_SORT_SCATTER_MAX_ROWS`, scattering
    # `token_indices_flat` by those positions also removes the packed value
    # sort.
    ragged_permute = (
        use_ep
        and use_sparse_core
        and token_indices_flat.shape[0] > onehot_moe_permute_threshold
    )
    counting_sort = ragged_permute or (
        _COUNTING_SORT and token_indices_flat.shape[0] <= _SINGLE_SORT_MAX_ROWS
    )
    argsort_revert_indices, bucket_counts = (
        _counting_sort_positions(sort_keys, local_num_experts + 1)
        if counting_sort
        else (None, None)
    )
    token_bits = max(1, (num_tokens_local - 1).bit_length())
    packable = (local_num_experts + 1).bit_length() + token_bits < 31
    flat_bits = max(1, (token_indices_flat.shape[0] - 1).bit_length())
    single_sort = (
        _SINGLE_SORT
        and argsort_revert_indices is None
        and not ragged_permute
        and token_indices_flat.shape[0] <= _SINGLE_SORT_MAX_ROWS
        and (local_num_experts + 1).bit_length() + flat_bits < 31
    )
    token_indices_sorted: jax.Array | None = None
    if (
        argsort_revert_indices is not None
        and not ragged_permute
        and token_indices_flat.shape[0] <= _COUNTING_SORT_SCATTER_MAX_ROWS
    ):
        token_indices_sorted = (
            jnp.zeros_like(token_indices_flat)
            .at[argsort_revert_indices]
            .set(token_indices_flat, unique_indices=True)
        )
    sorted_indices = (
        jnp.argsort(sort_keys)
        if token_indices_sorted is None
        and not single_sort
        and (argsort_revert_indices is None or not packable)
        else None
    )

    if argsort_revert_indices is not None:
        group_sizes_local = bucket_counts[:local_num_experts]
    else:
        if single_sort:
            logger.info_once("MoE permutation runs as one packed sort.")
            sorted_indices, argsort_revert_indices, token_indices_sorted = (
                _single_sort_permutation(sort_keys, topk, flat_bits)
            )
        else:
            argsort_revert_indices = jnp.argsort(sorted_indices)
        topk_indices_for_count = jnp.where(valid_mask, topk_indices_flat, 0)
        group_sizes_local = jax.nn.one_hot(
            topk_indices_for_count, local_num_experts, dtype=jnp.int32
        ) * valid_mask[:, None].astype(jnp.int32)
        group_sizes_local = group_sizes_local.sum(axis=0)

    if token_indices_sorted is None:
        if packable:
            # Packing (key, token) into one int32 keeps the payload out of the sort
            # and drops the follow-up gather. Equal packed values carry the same
            # token id, so their order cannot matter.
            packed = jax.lax.sort(
                jnp.left_shift(sort_keys, token_bits) | token_indices_flat,
                is_stable=False,
            )
            token_indices_sorted = jnp.bitwise_and(packed, (1 << token_bits) - 1)
        else:
            token_indices_sorted = token_indices_flat[sorted_indices]

    is_packed_fp8 = hidden_states_local.dtype == jnp.uint8
    if use_ep and use_sparse_core:
        if (
            not is_packed_fp8
            and token_indices_sorted.shape[0] <= onehot_moe_permute_threshold
        ):
            # Use one-hot matmul for permutation, which can be faster for small
            # batch size. When `argsort_revert_indices` came from the counting
            # sort, build the `[M, T]` permutation directly from it so
            # `fused_moe_gmm` does not depend on `token_indices_sorted` (letting
            # XLA DCE its scatter unless owner-output combine uses it).
            if bucket_counts is not None:
                onehot = (
                    jax.nn.one_hot(
                        argsort_revert_indices.reshape(num_tokens_local, topk),
                        argsort_revert_indices.size,
                        dtype=hidden_states_local.dtype,
                    )
                    .sum(axis=1)
                    .T
                )
            else:
                onehot = jax.nn.one_hot(
                    token_indices_sorted,
                    num_tokens_local,
                    dtype=hidden_states_local.dtype,
                )
            x = onehot @ hidden_states_local
        else:
            # Match uLLM/reference EP routing: materialize the valid local
            # expert prefix through SparseCore ragged_gather. Invalid
            # non-local rows are sorted after the valid prefix.
            # For packed FP8 inputs (uint8), bitcast 0-copy to int8 for SC
            # row-packing=4 gather (halves sorted_x HBM & SC write traffic).
            valid_count = group_sizes_local.sum(dtype=jnp.int32)
            if (
                hidden_scale is not None
                and hidden_states_local.dtype == jnp.int32
            ):
                x = ragged_gather_fp8_colpacked_v3(
                    hidden_states_local,
                    hidden_scale,
                    token_indices_sorted,
                    jnp.array([0], dtype=jnp.int32),
                    valid_count[None],
                )
            else:
                gather_in = (
                    lax.bitcast_convert_type(hidden_states_local, jnp.int8)
                    if is_packed_fp8
                    else hidden_states_local
                )
                gather_fn = (
                    ragged_gather_v3
                    if _ergo_sp_ragged_gather_v3()
                    else ragged_gather_v2
                )
                x = gather_fn(
                    gather_in,
                    token_indices_sorted,
                    jnp.array([0], dtype=jnp.int32),
                    valid_count[None],
                )
    else:
        x = hidden_states_local[token_indices_sorted]
    return (
        x,
        group_sizes_local,
        argsort_revert_indices,
        topk_weights_flat,
        valid_mask,
        token_indices_sorted,
    )


def _select_prefix_block_m(num_rows: int, sublane: int) -> int | None:
    """Pick the largest sublane-aligned row block size dividing ``num_rows``."""
    for block_m in (64, 32, 16, 8):
        if block_m >= sublane and block_m % sublane == 0 and num_rows % block_m == 0:
            return block_m
    return None


def _select_h_tile(hidden_size: int, num_lanes: int) -> int:
    """Pick a lane-aligned column tile dividing ``hidden_size``."""
    for h_tile in (1024, 512, 256, 128):
        if h_tile >= num_lanes and h_tile % num_lanes == 0 and hidden_size % h_tile == 0:
            return h_tile
    return hidden_size


def _prefix_relu2_pipeline_body(
    x_block_ref: jax.Ref,
    y_block_ref: jax.Ref,
    *,
    hidden_size: int,
    h_tile: int,
) -> None:
    out_dtype = x_block_ref.dtype
    for h_start in range(0, hidden_size, h_tile):
        sl = pl.ds(h_start, h_tile)
        v = jax.nn.relu(x_block_ref[:, sl].astype(jnp.float32))
        y_block_ref[:, sl] = (v * v).astype(out_dtype)


def _prefix_relu2_kernel(
    valid_count_ref: jax.Ref,
    x_hbm_ref: jax.Ref,
    y_hbm_ref: jax.Ref,
    *,
    hidden_size: int,
    block_m: int,
    h_tile: int,
) -> None:
    valid_count = valid_count_ref[0]
    num_blocks = jnp.maximum(1, pl.cdiv(valid_count, block_m))
    x_spec = pl.BlockSpec(
        (block_m, hidden_size),
        lambda block_id: (block_id, 0),
        pipeline_mode=pl.Buffered(buffer_count=2, use_lookahead=True),
        memory_space=pltpu.VMEM,
    )
    y_spec = pl.BlockSpec(
        (block_m, hidden_size),
        lambda block_id: (block_id, 0),
        pipeline_mode=pl.Buffered(buffer_count=2),
        memory_space=pltpu.VMEM,
    )
    pipeline_fn = pltpu.emit_pipeline(
        functools.partial(
            _prefix_relu2_pipeline_body,
            hidden_size=hidden_size,
            h_tile=h_tile,
        ),
        grid=(num_blocks,),
        in_specs=(x_spec,),
        out_specs=(y_spec,),
        dimension_semantics=("arbitrary",),
    )
    pipeline_fn(x_hbm_ref, y_hbm_ref)


def _prefix_relu2(x: jax.Array, group_sizes: jax.Array) -> jax.Array:
    """Apply FP32 ReLU² -> ``x.dtype`` on only the valid ``group_sizes.sum()`` prefix.

    Under EP=32, 31/32 of ``gmm1_res`` rows are uninitialized tail capacity. On
    TPU this Pallas kernel streams only the valid prefix blocks, skipping the
    padded tail; on CPU or unaligned shapes it falls back to plain JAX.
    """
    try:
        tpu_info = pltpu.get_tpu_info()
    except ValueError:
        tpu_info = None

    if tpu_info is not None and x.ndim == 2:
        num_rows, hidden_size = x.shape
        sublane = tpu_info.get_sublane_tiling(x.dtype)
        block_m = _select_prefix_block_m(num_rows, sublane)
        if block_m is not None and hidden_size % tpu_info.num_lanes == 0:
            h_tile = _select_h_tile(hidden_size, tpu_info.num_lanes)
            vmem_limit = int(tpu_info.vmem_capacity_bytes * 0.85)
            elem_bytes = x.dtype.itemsize
            required_vmem = 4 * block_m * hidden_size * elem_bytes + 4 * 1024 * 1024
            if required_vmem <= vmem_limit:
                valid_count = jnp.minimum(
                    group_sizes.sum(dtype=jnp.int32), jnp.int32(num_rows)
                )[None]
                return pl.pallas_call(
                    functools.partial(
                        _prefix_relu2_kernel,
                        hidden_size=hidden_size,
                        block_m=block_m,
                        h_tile=h_tile,
                    ),
                    out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
                    grid_spec=pltpu.PrefetchScalarGridSpec(
                        num_scalar_prefetch=1,
                        in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
                        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
                    ),
                    compiler_params=pltpu.CompilerParams(
                        vmem_limit_bytes=vmem_limit,
                        disable_bounds_checks=True,
                    ),
                    name=f"ergo_prefix_relu2_h{hidden_size}_bm{block_m}",
                )(valid_count, x)

    return jnp.square(jax.nn.relu(x.astype(jnp.float32))).astype(x.dtype)


def _expert_major_rms_norm_jax(
    x: jax.Array,
    scale: jax.Array,
    group_sizes: jax.Array,
    eps: float,
) -> jax.Array:
    """Pure-JAX per-expert FP32 RMSNorm + round-to-``x.dtype`` in sorted expert-major order."""
    num_rows, padded_h = x.shape
    hidden_size = scale.shape[1]
    group_ends = jnp.cumsum(group_sizes, dtype=jnp.int32)
    valid_count = group_ends[-1]
    row_idx = jnp.arange(num_rows, dtype=jnp.int32)
    expert_ids = jnp.clip(
        jnp.searchsorted(group_ends, row_idx, side="right"),
        0,
        scale.shape[0] - 1,
    )
    valid = row_idx < valid_count

    x_valid = jnp.where(valid[:, None], x[:, :hidden_size], 0).astype(jnp.float32)
    rstd = lax.rsqrt(jnp.mean(x_valid * x_valid, axis=-1, keepdims=True) + eps)
    row_scale = scale[expert_ids].astype(jnp.float32)
    y = (x_valid * rstd * row_scale).astype(x.dtype)
    if hidden_size < padded_h:
        y = jnp.pad(y, ((0, 0), (0, padded_h - hidden_size)))
    return jnp.where(valid[:, None], y, jnp.zeros_like(y))


def _rms_norm_pipeline_body(
    x_block_ref: jax.Ref,
    y_block_ref: jax.Ref,
    *,
    group_bounds_ref: jax.Ref,
    scale_vmem_ref: jax.Ref,
    num_experts: int,
    hidden_size: int,
    block_m: int,
    h_tile: int,
    eps: float,
) -> None:
    """Per-expert FP32 RMSNorm on one ``[block_m, hidden_size]`` sorted row tile."""
    block_id = pl.program_id(0)
    r_start = block_id * block_m
    r_end = r_start + block_m
    inv_h = 1.0 / float(hidden_size)

    def _find_first(e, acc):
        return jnp.where(
            jnp.logical_and(acc == num_experts, group_bounds_ref[e + 1] > r_start),
            e,
            acc,
        )

    e_first = lax.fori_loop(0, num_experts, _find_first, jnp.int32(num_experts))

    def _find_last_excl(e, acc):
        return jnp.where(
            jnp.logical_and(acc == num_experts, group_bounds_ref[e] >= r_end),
            e,
            acc,
        )

    e_last_excl = lax.fori_loop(
        0, num_experts, _find_last_excl, jnp.int32(num_experts)
    )
    e_last_excl = jnp.maximum(e_first, e_last_excl)

    safe_e_first = jnp.minimum(e_first, num_experts - 1)
    is_single_expert = jnp.logical_and(
        e_first < num_experts,
        jnp.logical_and(
            group_bounds_ref[safe_e_first] <= r_start,
            group_bounds_ref[safe_e_first + 1] >= r_end,
        ),
    )

    h_slices = [pl.ds(h, h_tile) for h in range(0, hidden_size, h_tile)]
    sum_sq = sum(
        jnp.sum(
            jnp.square(x_block_ref[:, sl].astype(jnp.float32)),
            axis=-1,
            keepdims=True,
        )
        for sl in h_slices
    )
    rstd = lax.rsqrt(sum_sq * inv_h + eps)
    out_dtype = x_block_ref.dtype

    @pl.when(is_single_expert)
    def _single_block():
        for sl in h_slices:
            x_norm = x_block_ref[:, sl].astype(jnp.float32) * rstd
            y_block_ref[:, sl] = (
                x_norm * scale_vmem_ref[safe_e_first, :, sl]
            ).astype(out_dtype)

    @pl.when(jnp.logical_not(is_single_expert))
    def _multi_block():
        row_idx_2d = r_start + lax.broadcasted_iota(jnp.int32, (block_m, h_tile), 0)
        for sl in h_slices:
            x_norm = x_block_ref[:, sl].astype(jnp.float32) * rstd

            def _expert_step(e, acc, _xn=x_norm, _sl=sl):
                e_start = group_bounds_ref[e]
                e_end = group_bounds_ref[e + 1]
                in_e = jnp.logical_and(row_idx_2d >= e_start, row_idx_2d < e_end)
                return jnp.where(in_e, _xn * scale_vmem_ref[e, :, _sl], acc)

            y_chunk = lax.fori_loop(
                e_first, e_last_excl, _expert_step, jnp.zeros_like(x_norm)
            )
            y_block_ref[:, sl] = y_chunk.astype(out_dtype)


def _rms_norm_kernel(
    group_bounds_ref: jax.Ref,
    scale_vmem_ref: jax.Ref,
    x_hbm_ref: jax.Ref,
    y_hbm_ref: jax.Ref,
    *,
    num_experts: int,
    hidden_size: int,
    block_m: int,
    h_tile: int,
    eps: float,
) -> None:
    valid_count = group_bounds_ref[num_experts]
    num_blocks = jnp.maximum(1, pl.cdiv(valid_count, block_m))
    x_spec = pl.BlockSpec(
        (block_m, hidden_size),
        lambda block_id: (block_id, 0),
        pipeline_mode=pl.Buffered(buffer_count=2, use_lookahead=True),
        memory_space=pltpu.VMEM,
    )
    y_spec = pl.BlockSpec(
        (block_m, hidden_size),
        lambda block_id: (block_id, 0),
        pipeline_mode=pl.Buffered(buffer_count=2),
        memory_space=pltpu.VMEM,
    )
    pipeline_fn = pltpu.emit_pipeline(
        functools.partial(
            _rms_norm_pipeline_body,
            group_bounds_ref=group_bounds_ref,
            scale_vmem_ref=scale_vmem_ref,
            num_experts=num_experts,
            hidden_size=hidden_size,
            block_m=block_m,
            h_tile=h_tile,
            eps=eps,
        ),
        grid=(num_blocks,),
        in_specs=(x_spec,),
        out_specs=(y_spec,),
        dimension_semantics=("arbitrary",),
    )
    pipeline_fn(x_hbm_ref, y_hbm_ref)


def _expert_major_rms_norm_pallas(
    x: jax.Array,
    scale: jax.Array,
    group_sizes: jax.Array,
    eps: float,
    *,
    block_m: int,
    h_tile: int,
    vmem_limit_bytes: int,
) -> jax.Array:
    """TPU Pallas kernel for per-expert FP32 RMSNorm on the valid prefix of ``x``."""
    num_rows = x.shape[0]
    num_experts, hidden_size = scale.shape
    group_bounds = jnp.concatenate(
        [
            jnp.zeros((1,), dtype=jnp.int32),
            jnp.minimum(
                jnp.cumsum(group_sizes, dtype=jnp.int32), jnp.int32(num_rows)
            ),
        ]
    )
    # 3D (E_local, 1, H) makes axis 0 an untiled major dim in Mosaic VMEM so
    # dynamic scalar indexing scale_vmem_ref[e, :, sl] is always aligned.
    scale_3d = scale.astype(jnp.float32)[:, None, :]
    return pl.pallas_call(
        functools.partial(
            _rms_norm_kernel,
            num_experts=num_experts,
            hidden_size=hidden_size,
            block_m=block_m,
            h_tile=h_tile,
            eps=float(eps),
        ),
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.VMEM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        ),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=vmem_limit_bytes,
            disable_bounds_checks=True,
        ),
        name=f"ergo_expert_major_rms_norm_e{num_experts}_h{hidden_size}_bm{block_m}",
    )(group_bounds, scale_3d, x)


def expert_major_rms_norm(
    x: jax.Array,
    scale: jax.Array,
    group_sizes: jax.Array,
    eps: float = 1e-12,
) -> jax.Array:
    """Apply per-expert FP32 RMSNorm + round to ``x.dtype`` on sorted expert-major rows.

    Uses the VMEM-resident TPU Pallas kernel (processing only the valid
    ``group_sizes.sum()`` prefix and skipping the padded tail) when running on
    TPU with compatible alignment and VMEM budget; falls back to pure JAX on
    CPU or non-aligned/huge-expert shapes.
    """
    try:
        tpu_info = pltpu.get_tpu_info()
    except ValueError:
        tpu_info = None

    if tpu_info is not None and x.ndim == 2 and scale.ndim == 2:
        num_rows, padded_h = x.shape
        num_experts, hidden_size = scale.shape
        if padded_h == hidden_size and hidden_size % tpu_info.num_lanes == 0:
            sublane = tpu_info.get_sublane_tiling(x.dtype)
            block_m = _select_prefix_block_m(num_rows, sublane)
            if block_m is not None:
                h_tile = _select_h_tile(hidden_size, tpu_info.num_lanes)
                f32_sublane = tpu_info.get_sublane_tiling(jnp.float32)
                # (E_local, 1, H) fp32 pads axis 1 to f32_sublane in VMEM.
                scale_vmem_bytes = num_experts * f32_sublane * hidden_size * 4
                io_vmem_bytes = 4 * block_m * hidden_size * x.dtype.itemsize
                vmem_limit = int(tpu_info.vmem_capacity_bytes * 0.85)
                if scale_vmem_bytes + io_vmem_bytes + 4 * 1024 * 1024 <= vmem_limit:
                    return _expert_major_rms_norm_pallas(
                        x,
                        scale,
                        group_sizes,
                        eps,
                        block_m=block_m,
                        h_tile=h_tile,
                        vmem_limit_bytes=vmem_limit,
                    )

    return _expert_major_rms_norm_jax(x, scale, group_sizes, eps)


_ERGO_SMALL_BATCH_VMEM_MOE = os.environ.get(
    "ERGO_SMALL_BATCH_VMEM_MOE", "0"
).strip().lower() not in ("0", "false", "no", "off")
_ERGO_VMEM_MOE_IB_RAW = os.environ.get("ERGO_VMEM_MOE_IB", "auto").strip().lower()
# Intermediate block streamed per DMA step. Default "auto" (unset / 0) keeps
# ib=1024 for T<=256 (faster decode up to T=256) and selects ib=512 for
# T=257..512 (avoids T>=288 VMEM OOM while beating gmm_v2 up to T=512).
_ERGO_VMEM_MOE_IB = (
    0 if _ERGO_VMEM_MOE_IB_RAW in ("", "0", "auto") else int(_ERGO_VMEM_MOE_IB_RAW)
)
# Largest token count routed to the VMEM kernel (rounded up to 16 rows inside).
_ERGO_VMEM_MOE_MAX_TOKENS = int(os.environ.get("ERGO_VMEM_MOE_MAX_TOKENS", "16"))
# Inner register sub-tile for W1/W2 inside ib=1024 VMEM MoE (1024 measured 42.3us
# vs 256 45.3us at mt=16; set "auto" / "0" for empirical per-bucket subtile:
# 1024 for mt<=16, 256 for mt>=32 with ib>=1024 [zero VREG spill], 512 for ib=512).
_ERGO_VMEM_MOE_SUBTILE_RAW = os.environ.get(
    "ERGO_VMEM_MOE_SUBTILE", "1024"
).strip().lower()
_ERGO_VMEM_MOE_SUBTILE = (
    0
    if _ERGO_VMEM_MOE_SUBTILE_RAW in ("", "0", "auto")
    else int(_ERGO_VMEM_MOE_SUBTILE_RAW)
)
# 100%-dropless sparse-row VMEM MoE (K1): packs each active expert's routed tokens
# into compact mt-row chunks (looping ceil(cnt/mt) chunks on overflow) to eliminate
# T=36..432 VREG spills and wasted zero-row GEMMs. Set "auto" / "0" for empirical
# per-bucket tile selection on TPU v7x (16 for T<=72, 32 for 72<T<=256 [0-ULP
# bit-exact across the full 4C frontier], 64 for T>256).
_ERGO_VMEM_MOE_SPARSE_ROW = os.environ.get(
    "ERGO_VMEM_MOE_SPARSE_ROW", "1"
).strip().lower() not in ("", "0", "false", "no", "off")
_ERGO_VMEM_MOE_SPARSE_ROW_MIN_TOKENS = int(
    os.environ.get("ERGO_VMEM_MOE_SPARSE_ROW_MIN_TOKENS", "17")
)
_ERGO_VMEM_MOE_SPARSE_ROW_MAX_TOKENS = int(
    os.environ.get("ERGO_VMEM_MOE_SPARSE_ROW_MAX_TOKENS", "160")
)
_ERGO_VMEM_MOE_SPARSE_ROW_TILE_RAW = os.environ.get(
    "ERGO_VMEM_MOE_SPARSE_ROW_TILE", "16"
).strip().lower()
_ERGO_VMEM_MOE_SPARSE_ROW_TILE = (
    0
    if _ERGO_VMEM_MOE_SPARSE_ROW_TILE_RAW in ("", "0", "auto")
    else int(_ERGO_VMEM_MOE_SPARSE_ROW_TILE_RAW)
)
# Opt-in HBM streaming for sparse-row `out_ref` and `chunk_p_pad` (default "0" off):
#   "0" / "off"  : keep `out_ref` and `chunk_p_pad` in VMEM (default; fits up to T=432)
#   "1" / "on"   : stream `chunk_p_pad[ci]` and `out_ref` from/to HBM (0-ULP exact)
#   "auto"       : VMEM-resident when it fits (T<=432), HBM-streamed when resident
#                  exceeds VMEM limit (fits T=512..720 on TP=16 in <=53 MiB VMEM).
_ERGO_VMEM_MOE_SPARSE_ROW_HBM_OUT_RAW = os.environ.get(
    "ERGO_VMEM_MOE_SPARSE_ROW_HBM_OUT", "0"
).strip().lower()


def _ergo_sparse_row_hbm_out_mode() -> str:
    raw = _ERGO_VMEM_MOE_SPARSE_ROW_HBM_OUT_RAW
    if raw in ("", "0", "false", "no", "off"):
        return "off"
    if raw == "auto":
        return "auto"
    return "on"


def _ergo_sparse_row_in_kernel_chunks() -> bool:
    """Opt-in (default 0 off, D-M2): build sparse-row chunks in SMEM + VPU
    inside the VMEM MoE kernel instead of pre-materializing ``chunk_p_pad``
    ``[K, m_tile, m_p_pad]`` via 3x ``gather_fusion`` + ``one_hot`` + ``pad``
    outside the kernel (~0.35-0.45 ms/step + 0.5-1.4 MB VMEM/DMA saved/layer,
    0-ULP bit-exact).
    """
    return os.environ.get(
        "ERGO_VMEM_MOE_IN_KERNEL_CHUNKS", "0"
    ).strip().lower() not in ("", "0", "false", "no", "off")


# Opt-in (default 257 = unchanged): auto picks m_tile=64 from this many tokens
# up. At B=24 spec-verify (T=216) hot experts get 36-63 rows, which m_tile=32
# splits into 2 chunks that each re-stream the expert's full weights; m_tile=64
# keeps them in one chunk. Tiling never changes per-row math (0-ULP).
_ERGO_VMEM_MOE_SPARSE_ROW_TILE64_MIN_T = int(
    os.environ.get("ERGO_VMEM_MOE_SPARSE_ROW_TILE64_MIN_T", "257").strip() or "257"
)
# Opt-in (default 72 = unchanged): auto keeps m_tile=16 up to this many tokens.
# On 8-chip TPU7x (E_local=16, B=12 / T=108 skewed spec blocks),
# m_tile=16 / subtile=1024 outperforms auto m_tile=32.
_ERGO_VMEM_MOE_SPARSE_ROW_TILE16_MAX_T = int(
    os.environ.get("ERGO_VMEM_MOE_SPARSE_ROW_TILE16_MAX_T", "72").strip() or "72"
)


def _resolve_ergo_sparse_row_tile(num_tokens: int) -> int:
    """Select sparse-row ``m_tile`` for ``num_tokens`` (auto: 16 / 32 / 64)."""
    if _ERGO_VMEM_MOE_SPARSE_ROW_TILE > 0:
        return _ERGO_VMEM_MOE_SPARSE_ROW_TILE
    if num_tokens <= max(72, _ERGO_VMEM_MOE_SPARSE_ROW_TILE16_MAX_T):
        return 16
    if num_tokens >= _ERGO_VMEM_MOE_SPARSE_ROW_TILE64_MIN_T:
        return 64
    if num_tokens <= 256:
        return 32
    return 64


def _resolve_ergo_vmem_moe_subtile(
    ib: int, *, use_sparse_row: bool, m_tile: int
) -> int:
    """Select inner register ``subtile`` (auto: 1024 for mt<=16, 256 if ib>=1024 else 512;
    under ``ERGO_VMEM_MOE_ZERO_SPILL_V2``: 512 for all sparse-row mt>=32)."""
    if _ERGO_VMEM_MOE_SUBTILE > 0:
        return _ERGO_VMEM_MOE_SUBTILE
    if not use_sparse_row or m_tile <= 16:
        return 1024
    if _ergo_vmem_moe_zero_spill_v2_mode() != "off":
        return 512
    return 256 if ib >= 1024 else 512


def _should_use_ergo_sparse_row(num_tokens: int) -> bool:
    """Return True when ``num_tokens`` selects the sparse-row VMEM MoE kernel."""
    m_tile = _resolve_ergo_sparse_row_tile(num_tokens)
    min_tokens = max(m_tile + 1, _ERGO_VMEM_MOE_SPARSE_ROW_MIN_TOKENS)
    return (
        _ERGO_VMEM_MOE_SPARSE_ROW
        and m_tile >= 16
        and m_tile % 16 == 0
        and min_tokens <= num_tokens <= _ERGO_VMEM_MOE_SPARSE_ROW_MAX_TOKENS
    )


_ERGO_VMEM_MOE_SCALE_STRIDE0 = os.environ.get(
    "ERGO_VMEM_MOE_SCALE_STRIDE0", "1"
).strip().lower() not in ("", "0", "false", "no", "off")
# Largest token count using orthogonal load-balanced replicated experts (when
# ERGO_EXPERT_REPLICAS > 1); larger buckets slice primary [:n_prim] experts.
_ERGO_EXPERT_REPLICAS_MAX_TOKENS = int(
    os.environ.get("ERGO_EXPERT_REPLICAS_MAX_TOKENS", "144")
)


def _ergo_r2_vmem_chunk_balance() -> bool:
    """Opt-in (default 0 off): weight R>1 sparse-row VMEM MoE load balancing
    by per-expert chunk count ceil(cnt[e] / m_tile) with 2-pass LPT assignment
    so multi-chunk hot experts at T=144..576 are balanced across replicas."""
    return os.environ.get("ERGO_R2_VMEM_CHUNK_BALANCE", "0").strip().lower() not in (
        "",
        "0",
        "false",
        "no",
        "off",
    )


def _ergo_vmem_moe_ikc_unrolled_bf16_out() -> bool:
    """Opt-in (default 0 off): direct VMEM-resident ``bf16`` ``out_ref``
    scatter-add on the unrolled V1 ``ikc`` path (deletes FP32 ``out_acc_ref``,
    saving -8..-22 MiB VMEM and eliminating ``hbm_out`` DMA writeback & final cast)."""
    return os.environ.get(
        "ERGO_VMEM_MOE_IKC_UNROLLED_BF16_OUT", "0"
    ).strip().lower() not in ("", "0", "false", "no", "off")


def _ergo_vmem_moe_zero_spill_mode() -> str:
    """Opt-in (default ``'off'``): zero-spill + zero-``bf8``
    upgrade for the unrolled V1 ``vmem_moe_ikc_bf16o`` path."""
    raw = os.environ.get("ERGO_VMEM_MOE_ZERO_SPILL", "0").strip().lower()
    if raw in ("", "0", "false", "no", "off"):
        return "off"
    if raw in ("2", "full", "all"):
        return "full"
    return "core"


def _ergo_vmem_moe_zero_spill_v2_mode() -> str:
    """Opt-in (default ``'off'``): Zero-Spill V2 for unrolled
    ``vmem_moe_ikc`` (strictly 0-ULP, ``scf.for=0``, ``bf8=0``)."""
    raw = os.environ.get("ERGO_VMEM_MOE_ZERO_SPILL_V2", "0").strip().lower()
    if raw in ("", "0", "false", "no", "off"):
        return "off"
    if raw in ("2", "full", "all"):
        return "full"
    return "core"


def _ergo_r2_prefill_balance_mode() -> str:
    """Opt-in replicated-expert load balancing for large gmm_v2 prefill buckets.

    Env ``ERGO_R2_PREFILL_BALANCE``:
      - ``"0"`` / ``"off"`` (default): disabled (primary-only routing on large buckets).
      - ``"1"`` / ``"load"``: 8-iter damped diffusion on ``[e_tot]`` for ``R=2``
        (eliminates ~96% of prefill straggler imbalance with zero collectives),
        uniform hash split for ``R > 2``.
      - ``"parity"``: uniform hash split across replicas for hot experts (ablation).
    """
    raw = os.environ.get("ERGO_R2_PREFILL_BALANCE", "0").strip().lower()
    if raw in ("", "0", "false", "no", "off"):
        return "off"
    if raw in ("parity", "uniform", "hash"):
        return "parity"
    return "load"


def _ergo_r2_prefill_min_tok() -> int:
    """Minimum token count for an expert to split across replicas in prefill.

    Cold experts with ``cnt_e < ERGO_R2_PREFILL_MIN_TOK`` (default 128, argmin of
    the compute+weight-DMA roofline across real AgentX 4K prefill chunks) route
    solely to primary ``k=0`` so replica slots stay ``group_sizes == 0`` with
    zero HBM weight DMA.
    """
    return max(0, int(os.environ.get("ERGO_R2_PREFILL_MIN_TOK", "128")))


def _ergo_r2_prefill_balance_smem() -> bool:
    """Opt-in SMEM Pallas kernel for ``ERGO_R2_PREFILL_BALANCE=load`` diffusion.

    Env ``ERGO_R2_PREFILL_BALANCE_SMEM`` (default ``0`` off): replaces the
    Python-unrolled 8-iteration ``jnp.roll`` diffusion loop (~600 HLO ops/layer,
    ~35K ops / ~8.2 ms across 63 layers) with a single Scalar-Core SMEM Pallas
    kernel that computes the bit-exact same ``int32`` fixed-point thresholds.
    """
    return os.environ.get("ERGO_R2_PREFILL_BALANCE_SMEM", "0").strip().lower() not in (
        "",
        "0",
        "false",
        "no",
        "off",
    )


def _ergo_r2_prefill_balance_vpu() -> bool:
    """Opt-in VPU Pallas kernel for ``ERGO_R2_PREFILL_BALANCE=load`` diffusion.

    Env ``ERGO_R2_PREFILL_BALANCE_VPU`` (default ``0`` off): replaces the
    Scalar-Core SMEM diffusion loop (2,048 serial software ``int32`` divisions
    = 67.1 us/layer = 4.23 ms @ 25.6K across 63 layers) with a single VMEM/VPU
    Pallas kernel executing all 256 experts in parallel (~2 us/layer = -4.1 ms)
    with deterministic bit-identical thresholds across all EP ranks.
    """
    return os.environ.get("ERGO_R2_PREFILL_BALANCE_VPU", "0").strip().lower() not in (
        "",
        "0",
        "false",
        "no",
        "off",
    )


def _ergo_r2_prefill_diffusion_vpu_kernel(
    cnt_ref,
    p0_ref,
    p1_ref,
    out_ref,
    *,
    hot_thresh: int,
):
    """VPU-vectorized 8-iter damped diffusion for R=2 prefill (0 scalar divs)."""
    cnt = cnt_ref[...].astype(jnp.float32)  # (1, e_tot)
    p0 = p0_ref[...]  # (ep_size, e_tot)
    p1 = p1_ref[...]  # (ep_size, e_tot)
    is_hot = cnt >= jnp.float32(hot_thresh)
    f1_q = jnp.where(is_hot, jnp.float32(128.0), jnp.float32(0.0))
    inv_256 = jnp.float32(1.0 / 256.0)
    for _ in range(8):
        x0 = cnt * ((jnp.float32(256.0) - f1_q) * inv_256)
        x1 = cnt * (f1_q * inv_256)
        loads = jnp.floor(
            jnp.sum(p0 * x0, axis=1, keepdims=True)
            + jnp.sum(p1 * x1, axis=1, keepdims=True)
        )  # (ep_size, 1)
        l0 = jnp.sum(p0 * loads, axis=0, keepdims=True)  # (1, e_tot)
        l1 = jnp.sum(p1 * loads, axis=0, keepdims=True)  # (1, e_tot)
        num = (l0 - l1) * jnp.float32(205.0)
        den = l0 + l1 + jnp.float32(1.0)
        q = jnp.floor(jnp.abs(num) / den)
        step = jnp.where(num >= jnp.float32(0.0), q, -q)
        nf = jnp.clip(f1_q + step, jnp.float32(0.0), jnp.float32(256.0))
        f1_q = jnp.where(is_hot, nf, jnp.float32(0.0))
    out_ref[...] = f1_q.astype(jnp.int32)


def _ergo_r2_prefill_diffusion_vpu(
    cnt: jax.Array,
    shift1: tuple[int, ...],
    *,
    ep_size: int,
    n_prim: int,
    hot_thresh: int,
    owner1_e: tuple[int, ...] | None = None,
    interpret: bool = False,
) -> jax.Array:
    """Compute all ``[e_tot]`` int32 diffusion thresholds on the VPU."""
    e_tot = ep_size * n_prim
    p0_np = np.zeros((ep_size, e_tot), dtype=np.float32)
    p1_np = np.zeros((ep_size, e_tot), dtype=np.float32)
    for r in range(ep_size):
        for j in range(n_prim):
            e = r * n_prim + j
            p0_np[r, e] = 1.0
            r1 = owner1_e[e] if owner1_e is not None else (r + shift1[j]) % ep_size
            p1_np[r1, e] = 1.0
    out = pl.pallas_call(
        functools.partial(
            _ergo_r2_prefill_diffusion_vpu_kernel,
            hot_thresh=hot_thresh,
        ),
        out_shape=jax.ShapeDtypeStruct((1, e_tot), jnp.int32),
        in_specs=[
            pl.BlockSpec((1, e_tot), lambda: (0, 0)),
            pl.BlockSpec((ep_size, e_tot), lambda: (0, 0)),
            pl.BlockSpec((ep_size, e_tot), lambda: (0, 0)),
        ],
        out_specs=pl.BlockSpec((1, e_tot), lambda: (0, 0)),
        grid=(),
        compiler_params=pltpu.CompilerParams(disable_bounds_checks=True),
        interpret=interpret,
        name=f"ergo_r2_prefill_diffusion_vpu_ep{ep_size}_np{n_prim}",
    )(cnt.reshape(1, e_tot), jnp.asarray(p0_np), jnp.asarray(p1_np))
    return out.reshape(e_tot)


def _ergo_r2_prefill_diffusion_smem_kernel(
    cnt_ref,
    owner1_ref,
    owners_inv_ref,
    my_rank_ref,
    thresh_s_ref,
    f1_q_ref,
    loads_ref,
    *,
    ep_size: int,
    n_prim: int,
    hot_thresh: int,
):
    """Scalar-Core SMEM 8-iter int32 fixed-point diffusion for R=2 prefill."""
    e_tot = ep_size * n_prim
    hot_t = jnp.int32(hot_thresh)
    local_e = 2 * n_prim

    def _init_f1(e, _):
        f1_q_ref[e] = jnp.where(cnt_ref[e] >= hot_t, jnp.int32(128), jnp.int32(0))

    lax.fori_loop(0, e_tot, _init_f1, None)

    def _iter(_, __):
        def _zero_load(r, ___):
            loads_ref[r] = jnp.int32(0)

        lax.fori_loop(0, ep_size, _zero_load, None)

        def _acc_r(r, ___):
            def _acc_j(j, ____):
                e = r * n_prim + j
                c = cnt_ref[e]
                f = f1_q_ref[e]
                loads_ref[r] = loads_ref[r] + c * (jnp.int32(256) - f)
                r1 = owner1_ref[e]
                loads_ref[r1] = loads_ref[r1] + c * f

            lax.fori_loop(0, n_prim, _acc_j, None)

        lax.fori_loop(0, ep_size, _acc_r, None)

        def _shift_r(r, ___):
            loads_ref[r] = loads_ref[r] >> jnp.int32(8)

        lax.fori_loop(0, ep_size, _shift_r, None)

        def _upd_r(r, ___):
            l0 = loads_ref[r]

            def _upd_j(j, ____):
                e = r * n_prim + j
                is_hot = cnt_ref[e] >= hot_t
                r1 = owner1_ref[e]
                l1 = loads_ref[r1]
                num = (l0 - l1) * jnp.int32(205)
                den = l0 + l1 + jnp.int32(1)
                abs_num = jnp.where(num >= 0, num, -num)
                q = lax.div(abs_num, den)
                step = jnp.where(num >= 0, q, -q)
                nf = f1_q_ref[e] + step
                nf = jnp.where(
                    nf < jnp.int32(0),
                    jnp.int32(0),
                    jnp.where(nf > jnp.int32(256), jnp.int32(256), nf),
                )
                f1_q_ref[e] = jnp.where(is_hot, nf, jnp.int32(0))

            lax.fori_loop(0, n_prim, _upd_j, None)

        lax.fori_loop(0, ep_size, _upd_r, None)

    lax.fori_loop(0, 8, _iter, None)

    my_rank = my_rank_ref[0]
    row_off = my_rank * jnp.int32(local_e)

    def _out_s(s, _):
        thresh_s_ref[s] = f1_q_ref[owners_inv_ref[row_off + s]]

    lax.fori_loop(0, local_e, _out_s, None)


def _ergo_r2_prefill_diffusion_smem(
    cnt: jax.Array,
    shift1: tuple[int, ...],
    my_rank: jax.Array,
    *,
    ep_size: int,
    n_prim: int,
    hot_thresh: int,
    owner1_e: tuple[int, ...] | None = None,
    owners_inv: tuple[tuple[int, ...], ...] | None = None,
    interpret: bool = False,
) -> jax.Array:
    """Compute local rank's ``[2 * n_prim]`` int32 diffusion thresholds in SMEM."""
    e_tot = ep_size * n_prim
    if owner1_e is None:
        owner1_e = tuple(
            (r + shift1[j]) % ep_size for r in range(ep_size) for j in range(n_prim)
        )
    if owners_inv is None:
        inv_rows: list[tuple[int, ...]] = []
        for r in range(ep_size):
            prim = [r * n_prim + j for j in range(n_prim)]
            rep = [((r + ep_size - shift1[j]) % ep_size) * n_prim + j for j in range(n_prim)]
            inv_rows.append(tuple(prim + rep))
        owners_inv = tuple(inv_rows)
    owner1_arr = jnp.asarray(owner1_e, dtype=jnp.int32)
    owners_inv_flat = jnp.asarray(
        [e for row in owners_inv for e in row], dtype=jnp.int32
    )
    return pl.pallas_call(
        functools.partial(
            _ergo_r2_prefill_diffusion_smem_kernel,
            ep_size=ep_size,
            n_prim=n_prim,
            hot_thresh=hot_thresh,
        ),
        out_shape=jax.ShapeDtypeStruct((2 * n_prim,), jnp.int32),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.SMEM),
                pl.BlockSpec(memory_space=pltpu.SMEM),
                pl.BlockSpec(memory_space=pltpu.SMEM),
                pl.BlockSpec(memory_space=pltpu.SMEM),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.SMEM),
            scratch_shapes=(
                pltpu.SMEM((e_tot,), jnp.int32),
                pltpu.SMEM((ep_size,), jnp.int32),
            ),
        ),
        compiler_params=pltpu.CompilerParams(disable_bounds_checks=True),
        interpret=interpret,
        name=f"ergo_r2_prefill_diffusion_ep{ep_size}_np{n_prim}",
    )(cnt, owner1_arr, owners_inv_flat, my_rank.reshape((1,)))


def _env_ergo_ep_submesh_r2_mode() -> str:
    """Return ``ERGO_EP_SUBMESH_R2`` mode: ``"off"``, ``"mirror"``, or ``"ortho"``.

    - ``"off"`` (default): standard 16-core cyclic orthogonal R=2 shifts.
    - ``"mirror"`` (``1`` / ``true`` / ``mirror``): Z-half mirrored shift ``ep_size // 2``.
    - ``"ortho"`` (``ortho`` / ``halfcube_ortho``): zero-2-cycle Half-Cube
      orthogonal bijection where each physical half-cube holds all experts
      exactly once AND every rank's primary experts fan out uniformly across
      all ``ep_size // 2`` ranks of the opposite half-cube (optimal for BOTH
      Half-Cube EP=8 prefill AND 16-core decode load balance).
    """
    raw = os.environ.get("ERGO_EP_SUBMESH_R2", "0").strip().lower()
    if raw in ("", "0", "false", "no", "off"):
        return "off"
    if raw in ("ortho", "halfcube_ortho", "hc_ortho"):
        return "ortho"
    return "mirror"


def _env_ergo_ep_submesh_r2() -> bool:
    """True when ``ERGO_EP_SUBMESH_R2`` is enabled (``1``/``mirror`` or ``ortho``)."""
    return _env_ergo_ep_submesh_r2_mode() != "off"


def build_ergo_replica_shifts(
    num_experts: int,
    ep_size: int,
    num_replicas: int,
    *,
    submesh_r2: bool | None = None,
) -> tuple[tuple[int, ...], ...]:
    """Build orthogonal cyclic rank shifts ``[num_replicas, n_prim]`` for EP replication.

    Primary expert ``e = r0 * n_prim + j`` lives on EP rank ``r0`` at local slot ``j``
    (``shift[0][j] == 0``). Replica ``k`` lives on rank ``(r0 + shift[k][j]) % ep_size``
    at local slot ``k * n_prim + j``. For ``ep_size=32, n_prim=8``, ``k=1`` uses
    ``(1, 5, 9, 13, 17, 21, 25, 29)`` (all ``1 mod 4`` -> zero 2-cycles across all
    256 experts, no pair of experts shares the same two owner ranks).

    When ``submesh_r2=True`` (or ``ERGO_EP_SUBMESH_R2=1``) with ``num_replicas=2``
    and even ``ep_size``, uses shift ``ep_size // 2`` so each half-slice (e.g. each
    ``2x2x2`` cube on unwrapped ``2x2x4``) holds a complete copy of all experts and
    ``RAGGED_A2A`` crosses 0 links across the unwrapped center Z-cut!
    """
    if ep_size < 1 or num_experts % ep_size != 0:
        raise ValueError(
            f"num_experts ({num_experts}) must be divisible by ep_size ({ep_size})."
        )
    if not (1 <= num_replicas <= ep_size):
        raise ValueError(
            f"num_replicas ({num_replicas}) must be in [1, ep_size={ep_size}]."
        )
    n_prim = num_experts // ep_size
    shifts: list[tuple[int, ...]] = [(0,) * n_prim]
    if num_replicas == 1:
        return tuple(shifts)
    use_submesh = _env_ergo_ep_submesh_r2() if submesh_r2 is None else bool(submesh_r2)
    if use_submesh and num_replicas == 2 and ep_size % 2 == 0:
        return ((0,) * n_prim, (ep_size // 2,) * n_prim)

    step = max(1, ep_size // n_prim)
    # Odd offsets first so k=1 avoids s_a + s_b == 0 (mod ep_size) 2-cycles.
    offsets = [o for o in range(1, step) if o % 2 == 1] + [
        o for o in range(1, step) if o % 2 == 0
    ]
    pool: list[int] = []
    seen_pool: set[int] = {0}
    for o in offsets:
        for j in range(n_prim):
            s = (o + j * step) % ep_size
            if s not in seen_pool:
                pool.append(s)
                seen_pool.add(s)
    for s in range(1, ep_size):
        if s not in seen_pool:
            pool.append(s)
            seen_pool.add(s)

    used_global: set[int] = {0}
    idx = 0
    for k in range(1, num_replicas):
        row: list[int] = []
        for j in range(n_prim):
            used_j = {shifts[kk][j] for kk in range(k)}
            picked: int | None = None
            for _ in range(len(pool)):
                cand = pool[idx % len(pool)]
                idx += 1
                if cand not in used_global and cand not in used_j:
                    picked = cand
                    break
            if picked is None:
                for cand in pool:
                    if cand not in used_j:
                        picked = cand
                        break
            assert picked is not None
            used_global.add(picked)
            row.append(picked)
        shifts.append(tuple(row))
    return tuple(shifts)


def _resolve_submesh_r2_mode(submesh_r2: str | bool | None) -> str:
    if submesh_r2 is None:
        return _env_ergo_ep_submesh_r2_mode()
    if isinstance(submesh_r2, str):
        raw = submesh_r2.strip().lower()
        if raw in ("", "0", "false", "no", "off"):
            return "off"
        if raw in ("ortho", "halfcube_ortho", "hc_ortho"):
            return "ortho"
        return "mirror"
    return "mirror" if submesh_r2 else "off"


def build_ergo_replica_owners(
    num_experts: int,
    ep_size: int,
    num_replicas: int,
    *,
    submesh_r2: str | bool | None = None,
) -> tuple[tuple[int, ...], ...]:
    """Return owner EP rank table ``[num_experts, num_replicas]`` (single source of truth).

    When ``ERGO_EP_SUBMESH_R2=ortho`` (or ``submesh_r2="ortho"``) with
    ``num_replicas == 2`` and even ``ep_size >= 4``, builds the zero-2-cycle
    Half-Cube Orthogonal bijection (`half = ep_size // 2`):
      - Primary ``r < half``: replica at ``half + ((r + j) % half)``
      - Primary ``r >= half``: replica at ``(r - half + j + 1) % half``
    guaranteeing each half-cube holds all ``num_experts`` experts exactly once
    while fanning out every rank's primaries uniformly across the opposite half.
    """
    if ep_size < 1 or num_experts % ep_size != 0:
        raise ValueError(
            f"num_experts ({num_experts}) must be divisible by ep_size ({ep_size})."
        )
    if not (1 <= num_replicas <= ep_size):
        raise ValueError(
            f"num_replicas ({num_replicas}) must be in [1, ep_size={ep_size}]."
        )
    n_prim = num_experts // ep_size
    mode = _resolve_submesh_r2_mode(submesh_r2)
    if mode == "ortho" and num_replicas == 2 and ep_size >= 4 and ep_size % 2 == 0:
        half = ep_size // 2
        owners: list[tuple[int, int]] = []
        for r in range(ep_size):
            for j in range(n_prim):
                if r < half:
                    r_rep = half + ((r + j) % half)
                else:
                    r_rep = (r - half + j + 1) % half
                owners.append((r, r_rep))
        return tuple(owners)
    shifts = build_ergo_replica_shifts(
        num_experts,
        ep_size,
        num_replicas,
        submesh_r2=(mode == "mirror"),
    )
    return tuple(
        tuple((e // n_prim + shifts[k][e % n_prim]) % ep_size for k in range(num_replicas))
        for e in range(num_experts)
    )


def build_ergo_replica_owners_inv(
    num_experts: int,
    ep_size: int,
    num_replicas: int,
    *,
    submesh_r2: str | bool | None = None,
) -> tuple[tuple[int, ...], ...]:
    """Return inverse owner table ``owners_inv[ep_rank][k * n_prim + j] = global_expert_id``.

    Exact inverse of ``build_ergo_replica_owners`` for both cyclic shift modes
    and non-cyclic ``ERGO_EP_SUBMESH_R2=ortho``.
    """
    n_prim = num_experts // ep_size
    owners = build_ergo_replica_owners(
        num_experts, ep_size, num_replicas, submesh_r2=submesh_r2
    )
    inv = [[-1] * (num_replicas * n_prim) for _ in range(ep_size)]
    for e, ranks in enumerate(owners):
        j = e % n_prim
        for k, r in enumerate(ranks):
            slot = k * n_prim + j
            if inv[r][slot] != -1:
                raise RuntimeError(
                    f"Replica slot collision at rank={r}, slot={slot}: "
                    f"existing={inv[r][slot]}, new={e}"
                )
            inv[r][slot] = e
    for r, row in enumerate(inv):
        if any(e < 0 for e in row):
            raise RuntimeError(f"Unfilled replica owner slot on rank={r}")
    return tuple(tuple(row) for row in inv)


def route_halfcube_ep8_experts(
    topk_ids: jax.Array,
    topk_weights: jax.Array,
    my_ep_rank: jax.Array,
    *,
    ep_size: int,
    n_prim: int,
    ep_num_replicas: int,
) -> tuple[jax.Array, jax.Array]:
    """Deterministic zero-diffusion routing for Half-Cube EP=8 prefill (`R_eff = 1`).

    Within each physical half-cube every global expert has exactly one owner
    rank across ``owners_inv[my_ep_rank]``, so owned `(t, k)` pairs map directly
    to their local slot `[0, n_prim * ep_num_replicas)` with no hash split.
    """
    e_tot = n_prim * ep_size
    owners_inv = build_ergo_replica_owners_inv(e_tot, ep_size, ep_num_replicas)
    valid_in = (topk_ids >= 0) & (topk_ids < e_tot) & (topk_weights != 0)
    safe_ids = jnp.where(valid_in, topk_ids.astype(jnp.int32), jnp.int32(0))
    my_rank = my_ep_rank.reshape(()).astype(jnp.int32)
    g_s = jnp.asarray(owners_inv, dtype=jnp.int32)[my_rank]
    match = safe_ids[:, :, None] == g_s[None, None, :]
    keep = valid_in & jnp.any(match, axis=-1)
    local_slot = jnp.argmax(match, axis=-1).astype(jnp.int32)
    out_ids = jnp.where(keep, local_slot, jnp.full_like(local_slot, -1))
    out_weights = jnp.where(keep, topk_weights, jnp.zeros_like(topk_weights))
    return out_ids, out_weights


def route_replicated_prefill_experts(
    topk_ids: jax.Array,
    topk_weights: jax.Array,
    my_ep_rank: jax.Array,
    *,
    ep_size: int,
    n_prim: int,
    ep_num_replicas: int,
    mode: str = "load",
    min_tok: int = 64,
) -> tuple[jax.Array, jax.Array]:
    """Deterministic zero-collective replicated-expert routing for gmm_v2 prefill.

    Maps every valid ``(token, topk_slot)`` pair to exactly one of its
    ``ep_num_replicas`` owner ranks and returns ``(local_ids, masked_weights)``
    where owned pairs hold local slot indices in ``[0, n_prim * ep_num_replicas)``
    and non-owned / invalid / padded pairs hold ``(-1, 0.0)``.

    Cold experts (``cnt_e < min_tok``) route solely to primary (``k=0``) so
    replica weight slots receive ``group_sizes == 0`` (zero HBM DMA). Hot
    experts split across their replica owners using either 8-iteration damped
    load diffusion (``mode="load"``, ``R=2``) or period-immune hash parity
    (``mode="parity"`` or ``R > 2``).
    """
    e_tot = n_prim * ep_size
    shifts = build_ergo_replica_shifts(e_tot, ep_size, ep_num_replicas)
    owners = build_ergo_replica_owners(e_tot, ep_size, ep_num_replicas)
    owners_inv = build_ergo_replica_owners_inv(e_tot, ep_size, ep_num_replicas)
    valid_in = (topk_ids >= 0) & (topk_ids < e_tot) & (topk_weights != 0)
    safe_ids = jnp.where(valid_in, topk_ids.astype(jnp.int32), jnp.int32(0))

    cnt = jnp.zeros((e_tot,), dtype=jnp.int32).at[safe_ids.reshape(-1)].add(
        valid_in.reshape(-1).astype(jnp.int32)
    )
    hot_thresh = jnp.int32(max(1, int(min_tok)))
    is_hot = cnt >= hot_thresh

    # Period-immune uint32 bit-mix hash per (token_idx, expert_id): immune to
    # repeating 2/4-token code patterns while staying O(T * K) lightweight ALU.
    t_idx = jnp.arange(topk_ids.shape[0], dtype=jnp.uint32)[:, None]
    e_u32 = safe_ids.astype(jnp.uint32)
    h = (t_idx * jnp.uint32(0x9E3779B1)) ^ (e_u32 * jnp.uint32(0x85EBCA6B))
    h = h ^ (h >> jnp.uint32(16))
    h = h * jnp.uint32(0x7FEB352D)
    h = h ^ (h >> jnp.uint32(15))

    # Per-rank local slot tables ([n_prim * R] — only 32 ints for EP=16 R=2).
    # Uses owners_inv as single source of truth (exact for both cyclic and ortho).
    my_rank = my_ep_rank.reshape(()).astype(jnp.int32)
    k_flat = jnp.asarray(
        [k for k in range(ep_num_replicas) for _ in range(n_prim)],
        dtype=jnp.int32,
    )
    g_s = jnp.asarray(owners_inv, dtype=jnp.int32)[my_rank]

    if ep_num_replicas == 2 and mode == "load":
        shift1 = shifts[1]
        owner1_e = tuple(owners[e][1] for e in range(e_tot))
        if _ergo_r2_prefill_balance_vpu() and ep_size % 8 == 0 and e_tot % 128 == 0:
            try:
                tpu_info = pltpu.get_tpu_info()
            except ValueError:
                tpu_info = None
            f1_q_flat = _ergo_r2_prefill_diffusion_vpu(
                cnt,
                shift1,
                ep_size=ep_size,
                n_prim=n_prim,
                hot_thresh=max(1, int(min_tok)),
                owner1_e=owner1_e,
                interpret=(tpu_info is None),
            )
            thresh_s = f1_q_flat[g_s]
        elif _ergo_r2_prefill_balance_smem():
            try:
                tpu_info = pltpu.get_tpu_info()
            except ValueError:
                tpu_info = None
            thresh_s = _ergo_r2_prefill_diffusion_smem(
                cnt,
                shift1,
                my_rank,
                ep_size=ep_size,
                n_prim=n_prim,
                hot_thresh=max(1, int(min_tok)),
                owner1_e=owner1_e,
                owners_inv=owners_inv,
                interpret=(tpu_info is None),
            )
        else:
            r0_arr = jnp.asarray([owners[e][0] for e in range(e_tot)], dtype=jnp.int32)
            r1_arr = jnp.asarray(owner1_e, dtype=jnp.int32)
            f1_q_flat = jnp.where(is_hot, jnp.int32(128), jnp.int32(0))
            for _ in range(8):
                loads0 = jnp.sum(
                    (cnt * (jnp.int32(256) - f1_q_flat)).reshape(ep_size, n_prim),
                    axis=1,
                )
                loads1 = jnp.zeros((ep_size,), dtype=jnp.int32).at[r1_arr].add(
                    cnt * f1_q_flat
                )
                loads_s = (loads0 + loads1) >> jnp.int32(8)
                l0 = loads_s[r0_arr]
                l1 = loads_s[r1_arr]
                num = (l0 - l1) * jnp.int32(205)  # 205/256 ~= 0.80 damping step
                den = l0 + l1 + jnp.int32(1)
                step = jnp.where(num >= 0, num // den, -((-num) // den))
                f1_q_flat = jnp.where(
                    is_hot,
                    jnp.clip(f1_q_flat + step, jnp.int32(0), jnp.int32(256)),
                    jnp.int32(0),
                )
            # Gather only 32 local thresholds (never [T, K]!).
            thresh_s = f1_q_flat[g_s]
        u256 = (h & jnp.uint32(255)).astype(jnp.int32)
        slot_ok = jnp.where(
            k_flat[None, None, :] == jnp.int32(1),
            u256[:, :, None] < thresh_s[None, None, :],
            u256[:, :, None] >= thresh_s[None, None, :],
        )
    else:
        is_hot_s = is_hot[g_s]
        u_rep = (h % jnp.uint32(ep_num_replicas)).astype(jnp.int32)
        target_k = jnp.where(is_hot_s[None, None, :], u_rep[:, :, None], jnp.int32(0))
        slot_ok = k_flat[None, None, :] == target_k

    # Local-only [T, K, E_local] fused VMEM match (at most 1 True per (t, k)
    # because all E_local slots hold distinct global experts).
    match = safe_ids[:, :, None] == g_s[None, None, :]
    slot_keep = match & slot_ok
    keep = valid_in & jnp.any(slot_keep, axis=-1)
    local_slot = jnp.argmax(slot_keep, axis=-1).astype(jnp.int32)
    out_ids = jnp.where(keep, local_slot, jnp.full_like(local_slot, -1))
    out_weights = jnp.where(keep, topk_weights, jnp.zeros_like(topk_weights))
    return out_ids, out_weights


def _ergo_sp_fused_moe_route() -> bool:
    """Opt-in SparseCore fused MoE prefill routing, permute, and route compaction.

    Env ``ERGO_SP_FUSED_MOE_ROUTE`` (default ``0`` off): replaces
    ``route_replicated_prefill_experts``'s ``[T, K, E_local]`` match,
    ``_counting_sort_positions``, ``jax.lax.sort``, and
    ``ragged_gather_reduce_v3._prepare_route_metadata``'s boolean ``argsort``
    with a single 16-subcore SparseCore kernel producing 0-ULP bit-exact
    ``(group_sizes, token_indices_sorted, route_metadata, route_weights,
    route_counts)``.
    """
    return os.environ.get("ERGO_SP_FUSED_MOE_ROUTE", "0").strip().lower() not in (
        "",
        "0",
        "false",
        "no",
        "off",
    )


def _ergo_sp_ragged_gather_v3() -> bool:
    """Opt-in flat ``(4 col x 8 row)`` subchunk-balanced SparseCore ragged gather.

    Env ``ERGO_SP_RAGGED_GATHER_V3`` (default ``0`` off): replaces
    ``ragged_gather_v2`` at the MoE prefill token-gather boundary with
    ``ragged_gather_v3`` (zero column-loop restarts, 1.000x subchunk balance).
    """
    return os.environ.get("ERGO_SP_RAGGED_GATHER_V3", "0").strip().lower() not in (
        "",
        "0",
        "false",
        "no",
        "off",
    )


def _compute_r2_prefill_load_luts(
    topk_ids: jax.Array,
    topk_weights: jax.Array,
    my_ep_rank: jax.Array,
    *,
    ep_size: int,
    n_prim: int,
    ep_num_replicas: int,
    min_tok: int = 64,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute 256-entry ``(lut_slot, lut_lo, lut_hi)`` for R=2 load diffusion."""
    e_tot = n_prim * ep_size
    shifts = build_ergo_replica_shifts(e_tot, ep_size, ep_num_replicas)
    owners = build_ergo_replica_owners(e_tot, ep_size, ep_num_replicas)
    owners_inv = build_ergo_replica_owners_inv(e_tot, ep_size, ep_num_replicas)
    shift1 = shifts[1]
    owner1_e = tuple(owners[e][1] for e in range(e_tot))
    valid_in = (topk_ids >= 0) & (topk_ids < e_tot) & (topk_weights != 0)
    safe_ids = jnp.where(valid_in, topk_ids.astype(jnp.int32), jnp.int32(0))
    cnt = jnp.zeros((e_tot,), dtype=jnp.int32).at[safe_ids.reshape(-1)].add(
        valid_in.reshape(-1).astype(jnp.int32)
    )
    hot_thresh = max(1, int(min_tok))
    my_rank = my_ep_rank.reshape(()).astype(jnp.int32)

    vpu_enabled_fn = globals().get("_ergo_r2_prefill_balance_vpu")
    vpu_kernel_fn = globals().get("_ergo_r2_prefill_diffusion_vpu")
    if (
        vpu_enabled_fn is not None
        and vpu_kernel_fn is not None
        and vpu_enabled_fn()
        and ep_size % 8 == 0
        and e_tot % 128 == 0
    ):
        try:
            tpu_info = pltpu.get_tpu_info()
        except ValueError:
            tpu_info = None
        f1_q_flat = vpu_kernel_fn(
            cnt,
            shift1,
            ep_size=ep_size,
            n_prim=n_prim,
            hot_thresh=hot_thresh,
            owner1_e=owner1_e,
            interpret=(tpu_info is None),
        )
        return build_r2_load_luts(
            f1_q_flat,
            my_rank,
            shifts=shifts,
            ep_size=ep_size,
            n_prim=n_prim,
            ep_num_replicas=ep_num_replicas,
            owners_inv=owners_inv,
        )
    if _ergo_r2_prefill_balance_smem():
        try:
            tpu_info = pltpu.get_tpu_info()
        except ValueError:
            tpu_info = None
        thresh_s = _ergo_r2_prefill_diffusion_smem(
            cnt,
            shift1,
            my_rank,
            ep_size=ep_size,
            n_prim=n_prim,
            hot_thresh=hot_thresh,
            owner1_e=owner1_e,
            owners_inv=owners_inv,
            interpret=(tpu_info is None),
        )
        return build_r2_load_luts_from_thresh(
            thresh_s,
            my_rank,
            shifts=shifts,
            ep_size=ep_size,
            n_prim=n_prim,
            ep_num_replicas=ep_num_replicas,
            owners_inv=owners_inv,
        )
    r0_arr = jnp.asarray([owners[e][0] for e in range(e_tot)], dtype=jnp.int32)
    r1_arr = jnp.asarray(owner1_e, dtype=jnp.int32)
    is_hot = cnt >= jnp.int32(hot_thresh)
    f1_q_flat = jnp.where(is_hot, jnp.int32(128), jnp.int32(0))
    for _ in range(8):
        loads0 = jnp.sum(
            (cnt * (jnp.int32(256) - f1_q_flat)).reshape(ep_size, n_prim), axis=1
        )
        loads1 = jnp.zeros((ep_size,), dtype=jnp.int32).at[r1_arr].add(
            cnt * f1_q_flat
        )
        loads_s = (loads0 + loads1) >> jnp.int32(8)
        l0 = loads_s[r0_arr]
        l1 = loads_s[r1_arr]
        num = (l0 - l1) * jnp.int32(205)
        den = l0 + l1 + jnp.int32(1)
        step = jnp.where(num >= 0, num // den, -((-num) // den))
        f1_q_flat = jnp.where(
            is_hot,
            jnp.clip(f1_q_flat + step, jnp.int32(0), jnp.int32(256)),
            jnp.int32(0),
        )
    return build_r2_load_luts(
        f1_q_flat,
        my_rank,
        shifts=shifts,
        ep_size=ep_size,
        n_prim=n_prim,
        ep_num_replicas=ep_num_replicas,
        owners_inv=owners_inv,
    )


def assign_replicated_experts_jax(
    global_active: jax.Array,
    owners: jax.Array,
    my_ep_rank: jax.Array,
    *,
    ep_size: int,
    n_prim: int,
) -> jax.Array:
    """Pure-JAX 2-pass deterministic R-choice assignment matching the TPU SMEM kernel.

    Returns ``local_active`` ``[n_prim * R]`` int32 (1 if local slot is assigned
    to ``my_ep_rank``, 0 otherwise). Every active global expert is assigned to
    exactly one of its ``R`` owner ranks with zero communication.
    """
    e_tot, r_cnt = owners.shape
    loads = jnp.zeros((ep_size,), dtype=jnp.int32)
    act_e = jnp.zeros((e_tot,), dtype=jnp.int32)
    act_k = jnp.zeros((e_tot,), dtype=jnp.int32)

    def _pass1(e, state):
        loads_, act_e_, act_k_, n_act = state
        is_act = global_active[e] != 0

        def _do(st):
            l_, ae_, ak_, na_ = st
            best_k = jnp.int32(0)
            best_r = owners[e, 0]
            best_l = l_[best_r]
            for k in range(1, r_cnt):
                rk = owners[e, k]
                lk = l_[rk]
                take = lk < best_l
                best_k = jnp.where(take, jnp.int32(k), best_k)
                best_r = jnp.where(take, rk, best_r)
                best_l = jnp.where(take, lk, best_l)
            l_ = l_.at[best_r].set(best_l + jnp.int32(1))
            ae_ = ae_.at[na_].set(jnp.int32(e))
            ak_ = ak_.at[na_].set(best_k)
            return (l_, ae_, ak_, na_ + jnp.int32(1))

        return lax.cond(is_act, _do, lambda st: st, (loads_, act_e_, act_k_, n_act))

    loads, act_e, act_k, n_act = lax.fori_loop(
        0, e_tot, _pass1, (loads, act_e, act_k, jnp.int32(0))
    )

    def _pass2(i, state):
        l_, ak_ = state
        e = act_e[i]
        ck = ak_[i]
        cr = owners[e, ck]
        best_k = ck
        best_r = cr
        best_l = l_[cr] - jnp.int32(1)
        for k in range(r_cnt):
            rk = owners[e, k]
            lk = l_[rk]
            take = (jnp.int32(k) != ck) & (lk < best_l)
            best_k = jnp.where(take, jnp.int32(k), best_k)
            best_r = jnp.where(take, rk, best_r)
            best_l = jnp.where(take, lk, best_l)

        def _move(st):
            ll, aa = st
            ll = ll.at[cr].set(ll[cr] - jnp.int32(1))
            ll = ll.at[best_r].set(ll[best_r] + jnp.int32(1))
            aa = aa.at[i].set(best_k)
            return (ll, aa)

        return lax.cond(best_k != ck, _move, lambda st: st, (l_, ak_))

    loads, act_k = lax.fori_loop(0, n_act, _pass2, (loads, act_k))

    my_r = my_ep_rank.reshape(()).astype(jnp.int32)
    local_active = jnp.zeros((n_prim * r_cnt,), dtype=jnp.int32)

    def _collect(i, la):
        e = act_e[i]
        ck = act_k[i]
        slot = ck * n_prim + (e - (e // n_prim) * n_prim)
        return lax.cond(
            owners[e, ck] == my_r,
            lambda a: a.at[slot].set(jnp.int32(1)),
            lambda a: a,
            la,
        )

    return lax.fori_loop(0, n_act, _collect, local_active)


def _decode_ue8m0_bf16(scale_u8: jax.Array) -> jax.Array:
    """Decode compact UE8M0 uint8 bytes ``[blocks, tn]`` to ``[blocks, 1, tn]`` bf16.

    BF16 shares FP32's top 16 bits ([1 sign | 8 exp | 7 mant]), so shifting in
    packed uint16 is bit-identical to uint32->fp32->bf16 for all 256 byte values
    (including subnormal 0 -> 0x0040 = 2^-127) at 2x VPU width.
    """
    u16 = scale_u8.astype(jnp.uint16)
    bits = jnp.where(
        u16 == 0,
        jnp.uint16(1 << 6),
        lax.shift_left(u16, jnp.uint16(7)),
    )
    return lax.bitcast_convert_type(bits, jnp.bfloat16)[:, None, :]


def _decode_ue8m0_u16_pairs_u32(scale_u8: jax.Array) -> jax.Array:
    """Decode compact UE8M0 bytes ``[rows, cols]`` -> ``[rows, cols]`` uint32 ``[bf16 | bf16]``."""
    u32 = scale_u8.astype(jnp.uint32)
    u16 = jnp.where(
        u32 == 0,
        jnp.uint32(1 << 6),
        lax.shift_left(u32, jnp.uint32(7)),
    )
    return u16 | lax.shift_left(u16, jnp.uint32(16))


def _load_bcast_bf16_32rows(s_u32_ref: jax.Ref, blk: int, cols: int) -> jax.Array:
    """Load 1 stored u32 scale row via stride-0 replicated ``vld`` -> ``[32, cols]`` bf16."""
    col_sl = slice(None) if cols == s_u32_ref.shape[2] else pl.ds(0, cols)
    w16 = pltpu.bitcast(
        s_u32_ref[blk, pl.ds(0, 8, stride=0), col_sl], jnp.bfloat16
    )  # [16, cols]
    return jnp.concatenate([w16, w16], axis=0)


def _parse_ergo_vmem_scale_spec(
    w1_scale: jax.Array | None,
    w2_scale: jax.Array | None,
    *,
    e: int,
    h: int,
    inter: int,
) -> tuple[int, jnp.dtype, bool] | None:
    """Validate compact uint8 block-32 scale tensors and return ``(32, uint8, False)`` or None."""
    if w1_scale is None or w2_scale is None or w1_scale.dtype != w2_scale.dtype:
        return None
    if (
        w1_scale.dtype == jnp.uint8
        and w1_scale.shape == (e, h // 32, inter)
        and w2_scale.shape == (e, inter // 32, h)
    ):
        return 32, jnp.uint8, False
    return None


def _vmem_moe_block_step(
    x_act_ref: jax.Ref,
    w1_ref: jax.Ref,
    s1_ref: jax.Ref,
    w2_ref: jax.Ref,
    s2_ref: jax.Ref,
    y_e_ref: jax.Ref,
    sum_sq: jax.Array,
    *,
    b_idx: int,
    n_blocks: int,
    m_act: int,
    h: int,
    ib: int,
    tk: int,
    tn2: int,
    s_scr_ref: jax.Ref | None = None,
    use_stride0_bcast: bool = False,
    subtile: int = 1024,
    zero_spill: bool = False,
    s2_row_off: int = 0,
) -> jax.Array:
    """Shared W1 -> ReLU^2 -> W2 -> RMSNorm sum_sq step for dense & sparse-row VMEM MoE."""
    is_first = b_idx == 0
    is_last = b_idx == n_blocks - 1
    tib = min(subtile, ib)
    n_tib = ib // tib
    tn2_sub = min(subtile, tn2)
    k_blocks = tk // 32
    tk_sub = min(subtile, tk)
    tk_sub_blocks = tk_sub // 32
    tib_blocks = tib // 32
    ib_blocks = ib // 32

    act_subs = []
    if use_stride0_bcast and s_scr_ref is not None:
        k_cap_1 = 128 if (zero_spill and tib > 256) else 256
        k_cap_2 = 128 if (zero_spill and tn2_sub > 256) else 256
        k_chunk_1 = min(k_cap_1, tk_sub)
        chunk_blocks_1 = k_chunk_1 // 32
        k_chunk_2 = min(k_cap_2, tib)
        chunk_blocks_2 = k_chunk_2 // 32
        j_scr_1 = slice(None) if tib == s_scr_ref.shape[2] else pl.ds(0, tib)
        n_scr_2 = slice(None) if tn2_sub == s_scr_ref.shape[2] else pl.ds(0, tn2_sub)

        for ji in range(n_tib):
            j_sl = pl.ds(ji * tib, tib)
            acc1 = jnp.zeros((m_act, tib), dtype=jnp.float32)
            for k in range(0, h, tk):
                s_sl = pl.ds(k // 32, k_blocks)
                s1_pairs = _decode_ue8m0_u16_pairs_u32(s1_ref[s_sl, j_sl])
                for b in range(k_blocks):
                    s_scr_ref[b, 0:1, j_scr_1] = s1_pairs[b : b + 1, :]
                for kk in range(0, tk, tk_sub):
                    sb = kk // 32
                    for kc in range(0, tk_sub_blocks, chunk_blocks_1):
                        parts = []
                        for b2 in range(kc, kc + chunk_blocks_1, 2):
                            k_sl64 = pl.ds(k + kk + b2 * 32, 64)
                            w64 = w1_ref[k_sl64, j_sl].astype(jnp.bfloat16)
                            s_b0 = _load_bcast_bf16_32rows(s_scr_ref, sb + b2, tib)
                            s_b1 = _load_bcast_bf16_32rows(s_scr_ref, sb + b2 + 1, tib)
                            parts.append(w64[:32] * s_b0)
                            parts.append(w64[32:] * s_b1)
                        w_kc = jnp.concatenate(parts, axis=0)
                        acc1 = acc1 + jnp.matmul(
                            x_act_ref[:, pl.ds(k + kk + kc * 32, k_chunk_1)],
                            w_kc,
                            preferred_element_type=jnp.float32,
                        )
            act_subs.append(
                jnp.square(
                    jax.nn.relu(acc1.astype(jnp.bfloat16).astype(jnp.float32))
                ).astype(jnp.bfloat16)
            )

        fold_ss = bool(zero_spill and is_last and (tn2_sub % 128 == 0))
        sum_sq_128 = None
        for n in range(0, h, tn2_sub):
            n_sl = pl.ds(n, tn2_sub)
            s2_pairs = _decode_ue8m0_u16_pairs_u32(s2_ref[:, n_sl])
            for b in range(ib_blocks):
                s_scr_ref[b, 0:1, n_scr_2] = s2_pairs[
                    s2_row_off + b : s2_row_off + b + 1, :
                ]
            acc_n = (
                jnp.zeros((m_act, tn2_sub), dtype=jnp.float32)
                if is_first
                else y_e_ref[:, n_sl]
            )
            for ji in range(n_tib):
                sb = ji * tib_blocks
                for kc in range(0, tib_blocks, chunk_blocks_2):
                    parts = []
                    for b2 in range(kc, kc + chunk_blocks_2, 2):
                        j_sl64 = pl.ds(ji * tib + b2 * 32, 64)
                        w64 = w2_ref[j_sl64, n_sl].astype(jnp.bfloat16)
                        s_b0 = _load_bcast_bf16_32rows(s_scr_ref, sb + b2, tn2_sub)
                        s_b1 = _load_bcast_bf16_32rows(s_scr_ref, sb + b2 + 1, tn2_sub)
                        parts.append(w64[:32] * s_b0)
                        parts.append(w64[32:] * s_b1)
                    w_kc = jnp.concatenate(parts, axis=0)
                    acc_n = acc_n + jnp.matmul(
                        act_subs[ji][:, pl.ds(kc * 32, k_chunk_2)],
                        w_kc,
                        preferred_element_type=jnp.float32,
                    )
            if is_last:
                y_bf16_f32 = acc_n.astype(jnp.bfloat16).astype(jnp.float32)
                y_e_ref[:, n_sl] = y_bf16_f32
                if fold_ss:
                    sq = jnp.square(y_bf16_f32)
                    n_lb = tn2_sub // 128
                    if n_lb == 4:
                        ch = (sq[:, 0:128] + sq[:, 128:256]) + (
                            sq[:, 256:384] + sq[:, 384:512]
                        )
                    elif n_lb == 2:
                        ch = sq[:, 0:128] + sq[:, 128:256]
                    else:
                        ch = sq[:, 0:128]
                        for lb in range(1, n_lb):
                            ch = ch + sq[:, lb * 128 : (lb + 1) * 128]
                    sum_sq_128 = ch if sum_sq_128 is None else (sum_sq_128 + ch)
                else:
                    sum_sq = sum_sq + jnp.sum(
                        jnp.square(y_bf16_f32), axis=-1, keepdims=True
                    )
            else:
                y_e_ref[:, n_sl] = acc_n
        if fold_ss and sum_sq_128 is not None:
            sum_sq = sum_sq + jnp.sum(sum_sq_128, axis=-1, keepdims=True)
        return sum_sq

    for ji in range(n_tib):
        j_sl = pl.ds(ji * tib, tib)
        acc1 = jnp.zeros((m_act, tib), dtype=jnp.float32)
        for k in range(0, h, tk):
            s_sl = pl.ds(k // 32, k_blocks)
            s1_blk = _decode_ue8m0_bf16(s1_ref[s_sl, j_sl])
            for kk in range(0, tk, tk_sub):
                k_sl = pl.ds(k + kk, tk_sub)
                sb = kk // 32
                w1_deq = (
                    w1_ref[k_sl, j_sl]
                    .astype(jnp.bfloat16)
                    .reshape(tk_sub_blocks, 32, tib)
                    * s1_blk[sb : sb + tk_sub_blocks]
                ).reshape(tk_sub, tib)
                acc1 = acc1 + jnp.matmul(
                    x_act_ref[:, k_sl], w1_deq, preferred_element_type=jnp.float32
                )
        act_subs.append(
            jnp.square(
                jax.nn.relu(acc1.astype(jnp.bfloat16).astype(jnp.float32))
            ).astype(jnp.bfloat16)
        )

    fold_ss_fb = bool(zero_spill and is_last and (tn2_sub % 128 == 0))
    sum_sq_128_fb = None
    for n in range(0, h, tn2_sub):
        n_sl = pl.ds(n, tn2_sub)
        s2_blk = _decode_ue8m0_bf16(s2_ref[:, n_sl])[
            s2_row_off : s2_row_off + ib_blocks
        ]
        acc_n = (
            jnp.zeros((m_act, tn2_sub), dtype=jnp.float32)
            if is_first
            else y_e_ref[:, n_sl]
        )
        for ji in range(n_tib):
            j_sl = pl.ds(ji * tib, tib)
            sb = ji * tib_blocks
            w2_deq = (
                w2_ref[j_sl, n_sl]
                .astype(jnp.bfloat16)
                .reshape(tib_blocks, 32, tn2_sub)
                * s2_blk[sb : sb + tib_blocks]
            ).reshape(tib, tn2_sub)
            acc_n = acc_n + jnp.matmul(
                act_subs[ji], w2_deq, preferred_element_type=jnp.float32
            )
        if is_last:
            y_bf16_f32 = acc_n.astype(jnp.bfloat16).astype(jnp.float32)
            y_e_ref[:, n_sl] = y_bf16_f32
            if fold_ss_fb:
                sq = jnp.square(y_bf16_f32)
                n_lb = tn2_sub // 128
                if n_lb == 4:
                    ch = (sq[:, 0:128] + sq[:, 128:256]) + (
                        sq[:, 256:384] + sq[:, 384:512]
                    )
                elif n_lb == 2:
                    ch = sq[:, 0:128] + sq[:, 128:256]
                else:
                    ch = sq[:, 0:128]
                    for lb in range(1, n_lb):
                        ch = ch + sq[:, lb * 128 : (lb + 1) * 128]
                sum_sq_128_fb = (
                    ch if sum_sq_128_fb is None else (sum_sq_128_fb + ch)
                )
            else:
                sum_sq = sum_sq + jnp.sum(
                    jnp.square(y_bf16_f32), axis=-1, keepdims=True
                )
        else:
            y_e_ref[:, n_sl] = acc_n
    if fold_ss_fb and sum_sq_128_fb is not None:
        sum_sq = sum_sq + jnp.sum(sum_sq_128_fb, axis=-1, keepdims=True)
    return sum_sq


def _run_vmem_moe_active_loop(
    count: jax.Array,
    x_ref: jax.Ref,
    coeff_ref: jax.Ref,
    norm_scale_ref: jax.Ref,
    w1_hbm: jax.Ref,
    s1_hbm: jax.Ref,
    w2_hbm: jax.Ref,
    s2_hbm: jax.Ref,
    out_ref: jax.Ref,
    w1_buf: jax.Ref,
    s1_buf: jax.Ref,
    w2_buf: jax.Ref,
    s2_buf: jax.Ref,
    y_e_ref: jax.Ref,
    out_acc_ref: jax.Ref,
    active_ids_ref: jax.Ref,
    s_scr_ref: jax.Ref,
    sem_ref: jax.Ref,
    *,
    m: int,
    h: int,
    inter: int,
    ib: int,
    tk: int,
    tn2: int,
    eps: float,
    use_stride0_bcast: bool = False,
    subtile: int = 1024,
) -> None:
    """Shared cross-expert double-buffered VMEM MoE inner loop for ``count`` experts."""
    expert_columns = lax.broadcasted_iota(jnp.int32, coeff_ref.shape, 1)
    inv_h = 1.0 / float(h)
    n_blocks = inter // ib
    ib_blocks = ib // 32
    cross_expert_prefetch = n_blocks % 2 == 0

    def _block_copies(e, b_idx: int, slot: int):
        ib_sl = pl.ds(b_idx * ib, ib)
        s2_sl = pl.ds(b_idx * ib_blocks, ib_blocks)
        return (
            pltpu.make_async_copy(
                w1_hbm.at[e, :, ib_sl], w1_buf.at[slot], sem_ref.at[slot, 0]
            ),
            pltpu.make_async_copy(
                s1_hbm.at[e, :, ib_sl], s1_buf.at[slot], sem_ref.at[slot, 1]
            ),
            pltpu.make_async_copy(
                w2_hbm.at[e, ib_sl, :], w2_buf.at[slot], sem_ref.at[slot, 2]
            ),
            pltpu.make_async_copy(
                s2_hbm.at[e, s2_sl, :], s2_buf.at[slot], sem_ref.at[slot, 3]
            ),
        )

    def _run_active():
        out_acc_ref[...] = jnp.zeros((m, h), dtype=jnp.float32)

        def _run_one_expert(step, _):
            e = active_ids_ref[step]
            coeff = jnp.sum(
                jnp.where(expert_columns == e, coeff_ref[...], 0.0),
                axis=1,
                keepdims=True,
            )
            if not cross_expert_prefetch:
                for c in _block_copies(e, 0, 0):
                    c.start()

            sum_sq = jnp.zeros((m, 1), dtype=jnp.float32)
            for b_idx in range(n_blocks):
                slot = b_idx & 1
                if b_idx + 1 < n_blocks:
                    for c in _block_copies(e, b_idx + 1, slot ^ 1):
                        c.start()
                elif cross_expert_prefetch:
                    @pl.when(step + 1 < count)
                    def _prefetch_next_expert():
                        e_next = active_ids_ref[jnp.minimum(step + 1, count - 1)]
                        for c in _block_copies(e_next, 0, slot ^ 1):
                            c.start()

                for c in _block_copies(e, b_idx, slot):
                    c.wait()

                sum_sq = _vmem_moe_block_step(
                    x_ref,
                    w1_buf.at[slot],
                    s1_buf.at[slot],
                    w2_buf.at[slot],
                    s2_buf.at[slot],
                    y_e_ref,
                    sum_sq,
                    b_idx=b_idx,
                    n_blocks=n_blocks,
                    m_act=m,
                    h=h,
                    ib=ib,
                    tk=tk,
                    tn2=tn2,
                    s_scr_ref=s_scr_ref,
                    use_stride0_bcast=use_stride0_bcast,
                    subtile=subtile,
                )

            rstd = lax.rsqrt(sum_sq * inv_h + eps)
            for n in range(0, h, tn2):
                n_sl = pl.ds(n, tn2)
                y_norm = (
                    y_e_ref[:, n_sl] * rstd * norm_scale_ref[pl.ds(e, 1), n_sl]
                ).astype(jnp.bfloat16)
                out_acc_ref[:, n_sl] = out_acc_ref[:, n_sl] + jnp.where(
                    coeff != 0.0, y_norm.astype(jnp.float32) * coeff, 0.0
                )
            return None

        if cross_expert_prefetch:
            e0 = active_ids_ref[0]
            for c in _block_copies(e0, 0, 0):
                c.start()
        lax.fori_loop(0, count, _run_one_expert, None)
        out_ref[...] = out_acc_ref[...].astype(jnp.bfloat16)

    def _run_empty():
        out_ref[...] = jnp.zeros((m, h), dtype=jnp.bfloat16)

    lax.cond(count > 0, _run_active, _run_empty)


def _ergo_small_batch_vmem_moe_kernel(
    active_ref: jax.Ref,
    x_ref: jax.Ref,
    coeff_ref: jax.Ref,
    norm_scale_ref: jax.Ref,
    w1_hbm: jax.Ref,
    s1_hbm: jax.Ref,
    w2_hbm: jax.Ref,
    s2_hbm: jax.Ref,
    out_ref: jax.Ref,
    w1_buf: jax.Ref,
    s1_buf: jax.Ref,
    w2_buf: jax.Ref,
    s2_buf: jax.Ref,
    y_e_ref: jax.Ref,
    out_acc_ref: jax.Ref,
    active_ids_ref: jax.Ref,
    s_scr_ref: jax.Ref,
    sem_ref: jax.Ref,
    *,
    m: int,
    h: int,
    inter: int,
    experts: int,
    ib: int,
    tk: int,
    tn2: int,
    eps: float,
    use_stride0_bcast: bool = False,
    subtile: int = 1024,
) -> None:
    """Cross-expert double-buffered VMEM MoE for Ergo MXFP8/MXFP4 (R=1)."""

    def compact(e, count):
        @pl.when(active_ref[e] != 0)
        def record():
            active_ids_ref[count] = e

        return count + (active_ref[e] != 0).astype(jnp.int32)

    count = lax.fori_loop(0, experts, compact, jnp.int32(0))
    _run_vmem_moe_active_loop(
        count,
        x_ref,
        coeff_ref,
        norm_scale_ref,
        w1_hbm,
        s1_hbm,
        w2_hbm,
        s2_hbm,
        out_ref,
        w1_buf,
        s1_buf,
        w2_buf,
        s2_buf,
        y_e_ref,
        out_acc_ref,
        active_ids_ref,
        s_scr_ref,
        sem_ref,
        m=m,
        h=h,
        inter=inter,
        ib=ib,
        tk=tk,
        tn2=tn2,
        eps=eps,
        use_stride0_bcast=use_stride0_bcast,
        subtile=subtile,
    )


def _ergo_replicated_vmem_moe_kernel(
    global_active_ref: jax.Ref,
    owners_flat_ref: jax.Ref,
    rank_ref: jax.Ref,
    x_ref: jax.Ref,
    coeff_ref: jax.Ref,
    norm_scale_ref: jax.Ref,
    w1_hbm: jax.Ref,
    s1_hbm: jax.Ref,
    w2_hbm: jax.Ref,
    s2_hbm: jax.Ref,
    out_ref: jax.Ref,
    w1_buf: jax.Ref,
    s1_buf: jax.Ref,
    w2_buf: jax.Ref,
    s2_buf: jax.Ref,
    y_e_ref: jax.Ref,
    out_acc_ref: jax.Ref,
    active_ids_ref: jax.Ref,
    s_scr_ref: jax.Ref,
    sem_ref: jax.Ref,
    loads_ref: jax.Ref,
    act_e_ref: jax.Ref,
    act_k_ref: jax.Ref,
    *,
    m: int,
    h: int,
    inter: int,
    ib: int,
    tk: int,
    tn2: int,
    eps: float,
    ep_size: int,
    n_prim: int,
    r_cnt: int,
    use_stride0_bcast: bool = False,
    subtile: int = 1024,
) -> None:
    """In-kernel 2-pass SMEM deterministic R-choice load balancer + VMEM MoE."""
    e_tot = ep_size * n_prim
    my_rank = rank_ref[0]

    def _zero_load(r, _):
        loads_ref[r] = jnp.int32(0)
        return None

    lax.fori_loop(0, ep_size, _zero_load, None)

    def _assign_if(cond_heavy: bool):
        def _body(e, n_act):
            w = global_active_ref[e]
            take_e = (w > 1) if cond_heavy else (w == 1)

            @pl.when(take_e)
            def _assign():
                base = e * r_cnt
                best_k = jnp.int32(0)
                best_r = owners_flat_ref[base]
                best_l = loads_ref[best_r]
                for k in range(1, r_cnt):
                    rk = owners_flat_ref[base + k]
                    lk = loads_ref[rk]
                    take = lk < best_l
                    best_k = jnp.where(take, jnp.int32(k), best_k)
                    best_r = jnp.where(take, rk, best_r)
                    best_l = jnp.where(take, lk, best_l)
                loads_ref[best_r] = best_l + w
                act_e_ref[n_act] = e
                act_k_ref[n_act] = best_k

            return n_act + take_e.astype(jnp.int32)

        return _body

    n_act = lax.fori_loop(0, e_tot, _assign_if(True), jnp.int32(0))
    n_act = lax.fori_loop(0, e_tot, _assign_if(False), n_act)

    def _pass2(i, _):
        e = act_e_ref[i]
        w = global_active_ref[e]
        ck = act_k_ref[i]
        base = e * r_cnt
        cr = owners_flat_ref[base + ck]
        best_k = ck
        best_r = cr
        best_l = loads_ref[cr] - w
        for k in range(r_cnt):
            rk = owners_flat_ref[base + k]
            lk = loads_ref[rk]
            take = (jnp.int32(k) != ck) & (lk < best_l)
            best_k = jnp.where(take, jnp.int32(k), best_k)
            best_r = jnp.where(take, rk, best_r)
            best_l = jnp.where(take, lk, best_l)

        @pl.when(best_k != ck)
        def _move():
            loads_ref[cr] = loads_ref[cr] - w
            loads_ref[best_r] = loads_ref[best_r] + w
            act_k_ref[i] = best_k

        return None

    def _collect(i, cnt):
        e = act_e_ref[i]
        ck = act_k_ref[i]
        is_mine = owners_flat_ref[e * r_cnt + ck] == my_rank

        @pl.when(is_mine)
        def _rec():
            active_ids_ref[cnt] = ck * n_prim + (e - (e // n_prim) * n_prim)

        return cnt + is_mine.astype(jnp.int32)

    def _run_pass2_and_collect():
        lax.fori_loop(0, n_act, _pass2, None)
        return lax.fori_loop(0, n_act, _collect, jnp.int32(0))

    count = lax.cond(
        n_act > 0, _run_pass2_and_collect, lambda: jnp.int32(0)
    )
    _run_vmem_moe_active_loop(
        count,
        x_ref,
        coeff_ref,
        norm_scale_ref,
        w1_hbm,
        s1_hbm,
        w2_hbm,
        s2_hbm,
        out_ref,
        w1_buf,
        s1_buf,
        w2_buf,
        s2_buf,
        y_e_ref,
        out_acc_ref,
        active_ids_ref,
        s_scr_ref,
        sem_ref,
        m=m,
        h=h,
        inter=inter,
        ib=ib,
        tk=tk,
        tn2=tn2,
        eps=eps,
        use_stride0_bcast=use_stride0_bcast,
        subtile=subtile,
    )


def _build_sparse_vmem_chunks(
    coeff: jax.Array,
    top_k: int,
    m_pad: int,
    m_tile: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Pack active (expert, row-chunk) work items for 100%-dropless sparse-row VMEM MoE.

    Each active expert with ``cnt`` routed tokens emits ``ceil(cnt / m_tile)``
    chunks so overflow experts (>m_tile tokens) never drop a single token.
    Returns ``(chunk_e [K], chunk_p [K, m_tile, m_pad] bf16, num_chunks [1])``.
    """
    num_tokens, e_cnt = coeff.shape
    act_et = coeff.T != 0.0  # [E, T]
    pos = jnp.cumsum(act_et.astype(jnp.int32), axis=1) - 1
    cnt = jnp.sum(act_et.astype(jnp.int32), axis=1)
    n_chk = (cnt + (m_tile - 1)) // m_tile
    # Exact mathematical upper bound across all routing distributions (0 drops):
    # sum_{cnt>0} ceil(cnt / m_tile) <= min(E * ceil(T / m_tile), E + T*min(K,E)//m_tile).
    max_chunks = min(
        e_cnt * ((num_tokens + m_tile - 1) // m_tile),
        e_cnt + (num_tokens * min(top_k, e_cnt)) // m_tile,
    )
    chk_ends = jnp.cumsum(n_chk, dtype=jnp.int32)
    total_chunks = chk_ends[-1]
    k_iota = jnp.arange(max_chunks, dtype=jnp.int32)
    valid_k = k_iota < total_chunks
    # Vectorized prefix-count avoids jnp.searchsorted's scalar while_loop on TPU.
    e_of_k = jnp.clip(
        jnp.sum((chk_ends[None, :] <= k_iota[:, None]).astype(jnp.int32), axis=1),
        0,
        e_cnt - 1,
    )
    chk_starts = chk_ends - n_chk
    c_local = k_iota - chk_starts[e_of_k]

    act_k = act_et[e_of_k] & valid_k[:, None]
    pos_k = pos[e_of_k] - (c_local * m_tile)[:, None]
    in_chunk = act_k & (pos_k >= 0) & (pos_k < m_tile)
    safe_pos = jnp.where(in_chunk, pos_k, 0)
    p_ktm = jax.nn.one_hot(safe_pos, m_tile, dtype=jnp.bfloat16) * in_chunk[
        :, :, None
    ].astype(jnp.bfloat16)
    p_kmt = jnp.swapaxes(p_ktm, 1, 2)  # [K, m_tile, T]
    if m_pad > num_tokens:
        p_kmt = jnp.pad(p_kmt, ((0, 0), (0, 0), (0, m_pad - num_tokens)))
    return e_of_k, p_kmt, total_chunks[None]


def _build_sparse_vmem_pos_table(
    coeff: jax.Array,
    top_k: int,
    m_p_pad: int,
    m_tile: int,
) -> tuple[jax.Array, jax.Array, int]:
    """Compact per-expert token-ordinal table for in-kernel SMEM chunking (D-M2).

    Replaces ``_build_sparse_vmem_chunks``'s 3x ``gather_fusion`` + ``one_hot``
    + ``[K, m_tile, m_p_pad]`` BF16 pad with:
    - ``e_cnt``: ``[E] int32`` (64-128 B in SMEM)
    - ``pos_pad``: ``[E_pad, m_p_pad] int32`` (8-32 KB in VMEM; ``0..cnt-1`` for
      active tokens of each expert, ``-1`` elsewhere)
    - ``max_chunks``: static exact upper bound on emitted chunks.
    """
    num_tokens, e_cnt_n = coeff.shape
    act_et = coeff.T != 0.0  # [E, T]
    act_i32 = act_et.astype(jnp.int32)
    pos_et = jnp.where(
        act_et, jnp.cumsum(act_i32, axis=1) - jnp.int32(1), jnp.int32(-1)
    )
    e_cnt = jnp.sum(act_i32, axis=1)
    e_pos_pad = max(8, -(-e_cnt_n // 8) * 8)
    pos_pad = jnp.pad(
        pos_et,
        ((0, e_pos_pad - e_cnt_n), (0, m_p_pad - num_tokens)),
        constant_values=jnp.int32(-1),
    )
    max_chunks = max(
        1,
        min(
            e_cnt_n * ((num_tokens + m_tile - 1) // m_tile),
            e_cnt_n + (num_tokens * min(top_k, e_cnt_n)) // m_tile,
        ),
    )
    return e_cnt, pos_pad, max_chunks


def _build_smem_chunk_schedule(
    e_cnt_ref: jax.Ref,
    local_assigned_ref: jax.Ref | None,
    chunk_e_smem: jax.Ref,
    chunk_off_smem: jax.Ref,
    *,
    experts: int,
    m_tile: int,
    group_size: int = 1,
) -> jax.Array:
    """Emit ``(expert_id, row_offset)`` chunk/group pairs in SMEM (16-32 scalar iters)."""
    mt_i32 = jnp.int32(m_tile)
    mt_m1 = jnp.int32(m_tile - 1)
    grp_i32 = jnp.int32(group_size)
    grp_m1 = jnp.int32(group_size - 1)
    grp_rows = jnp.int32(m_tile * group_size)

    def _build_e(e, k):
        c = e_cnt_ref[e]
        if local_assigned_ref is not None:
            c = jnp.where(local_assigned_ref[e] != 0, c, jnp.int32(0))
        n_c = (c + mt_m1) // mt_i32
        n_g = (n_c + grp_m1) // grp_i32 if group_size > 1 else n_c

        def _emit_c(ci, kk):
            chunk_e_smem[kk] = e
            chunk_off_smem[kk] = ci * grp_rows if group_size > 1 else ci * mt_i32
            return kk + jnp.int32(1)

        return lax.fori_loop(0, n_g, _emit_c, k)

    return lax.fori_loop(0, experts, _build_e, jnp.int32(0))


def _run_sparse_row_vmem_moe_loop(
    cnt: jax.Array,
    chunk_e_ref: jax.Ref,
    kept_step_ref: jax.Ref | None,
    x_ref: jax.Ref,
    coeff_ref: jax.Ref,
    norm_scale_ref: jax.Ref,
    p_ref: jax.Ref | None,
    w1_hbm: jax.Ref,
    s1_hbm: jax.Ref,
    w2_hbm: jax.Ref,
    s2_hbm: jax.Ref,
    out_ref: jax.Ref,
    w1_buf: jax.Ref,
    s1_buf: jax.Ref,
    w2_buf: jax.Ref,
    s2_buf: jax.Ref,
    x_tile_ref: jax.Ref,
    y_e_ref: jax.Ref,
    out_acc_ref: jax.Ref,
    s_scr_ref: jax.Ref,
    sem_ref: jax.Ref,
    *,
    m: int,
    m_tile: int,
    h: int,
    inter: int,
    ib: int,
    tk: int,
    tn2: int,
    eps: float,
    use_stride0_bcast: bool = False,
    subtile: int = 1024,
    p_tile_ref: jax.Ref | None = None,
    aux_sem_ref: jax.Ref | None = None,
    hbm_out: bool = False,
    chunk_off_ref: jax.Ref | None = None,
    pos_ref: jax.Ref | None = None,
    m_p_pad: int = 0,
    bf16_out_acc: bool = False,
) -> None:
    """Shared double-buffered sparse-row VMEM MoE loop (R=1 & R=2)."""
    inv_h = 1.0 / float(h)
    n_blocks = inter // ib
    cross_chunk_prefetch = n_blocks % 2 == 0
    ib_blocks = ib // 32

    zs_v2_mode = _ergo_vmem_moe_zero_spill_v2_mode()
    zs_mode = (
        zs_v2_mode if zs_v2_mode != "off" else _ergo_vmem_moe_zero_spill_mode()
    )
    use_zs = zs_mode != "off"
    use_zs_full = bool(
        zs_mode == "full"
        and (pos_ref is not None)
        and (m % 16 == 0)
        and (m_p_pad >= 256)
        and (m_p_pad % 128 == 0)
        and (h % 256 == 0)
    )
    pair_s2_32 = bool(
        (len(s2_buf.shape) == 3)
        and (s2_buf.shape[1] == 2 * ib_blocks)
        and (n_blocks >= 4)
        and (n_blocks % 4 == 0)
    )
    expert_columns = (
        lax.broadcasted_iota(jnp.int32, coeff_ref.shape, 1)
        if not use_zs_full
        else None
    )
    e_cols_64 = (
        lax.broadcasted_iota(jnp.int32, (min(64, m), coeff_ref.shape[1]), 1)
        if use_zs_full
        else None
    )
    row_iota = (
        lax.broadcasted_iota(jnp.int32, (m_tile, m_p_pad), 0)
        if (pos_ref is not None and not use_zs_full)
        else None
    )
    row_iota_256 = (
        lax.broadcasted_iota(jnp.int32, (m_tile, 256), 0)
        if (pos_ref is not None and use_zs_full)
        else None
    )

    def _chunk_idx(i):
        return kept_step_ref[i] if kept_step_ref is not None else i

    def _block_copies(e, b_idx, slot):
        ib_sl = pl.ds(b_idx * ib, ib)
        s2_sl = pl.ds(b_idx * ib_blocks, ib_blocks)
        return (
            pltpu.make_async_copy(
                w1_hbm.at[e, :, ib_sl], w1_buf.at[slot], sem_ref.at[slot, 0]
            ),
            pltpu.make_async_copy(
                s1_hbm.at[e, :, ib_sl], s1_buf.at[slot], sem_ref.at[slot, 1]
            ),
            pltpu.make_async_copy(
                w2_hbm.at[e, ib_sl, :], w2_buf.at[slot], sem_ref.at[slot, 2]
            ),
            pltpu.make_async_copy(
                s2_hbm.at[e, s2_sl, :], s2_buf.at[slot], sem_ref.at[slot, 3]
            ),
        )

    def _block_copies_w12(e, b_idx, slot):
        ib_sl = pl.ds(b_idx * ib, ib)
        return (
            pltpu.make_async_copy(
                w1_hbm.at[e, :, ib_sl], w1_buf.at[slot], sem_ref.at[slot, 0]
            ),
            pltpu.make_async_copy(
                s1_hbm.at[e, :, ib_sl], s1_buf.at[slot], sem_ref.at[slot, 1]
            ),
            pltpu.make_async_copy(
                w2_hbm.at[e, ib_sl, :], w2_buf.at[slot], sem_ref.at[slot, 2]
            ),
        )

    def _s2_pair_copy(e, pair_idx, pslot):
        s2_sl32 = pl.ds(pair_idx * (2 * ib_blocks), 2 * ib_blocks)
        return pltpu.make_async_copy(
            s2_hbm.at[e, s2_sl32, :], s2_buf.at[pslot], sem_ref.at[pslot, 3]
        )

    use_unrolled_bf16_out = bool(
        bf16_out_acc and (not hbm_out) and (m % 16 == 0) and (h % 512 == 0)
    )

    def _one_chunk(step, _):
        ci = _chunk_idx(step)
        e = chunk_e_ref[ci]
        if not cross_chunk_prefetch:
            if pair_s2_32:
                for c in _block_copies_w12(e, 0, 0):
                    c.start()
                _s2_pair_copy(e, 0, 0).start()
            else:
                for c in _block_copies(e, 0, 0):
                    c.start()
        if use_zs_full:
            assert (
                pos_ref is not None
                and chunk_off_ref is not None
                and row_iota_256 is not None
            )
            off = chunk_off_ref[ci]
            # Zero-spill 128x256 gather (<= 16V peak, 100% native K=128 MXU fill);
            # load pos_ref strictly in 256-wide dynamic slices (vector<1x256xi32>,
            # > 128 lanes) so Mosaic infer_vector_layout.cc:2678 picks (1, 128)
            # tiling and apply_vector_layout.cc:6029 allows dynamic `e` on libtpu 0.0.50.
            # p_slices dies BEFORE GMM1+GMM2 so 0 routing VREGs spill across matmuls.
            p_slices = []
            for m0 in range(0, m_p_pad, 256):
                if m0 + 256 <= m_p_pad:
                    pos_256 = pos_ref[pl.ds(e, 1), pl.ds(m0, 256)]
                    p_256 = (pos_256 == (row_iota_256 + off)).astype(jnp.bfloat16)
                    p_slices.append(p_256[:, :128])
                    p_slices.append(p_256[:, 128:])
                else:
                    pos_256 = pos_ref[pl.ds(e, 1), pl.ds(m_p_pad - 256, 256)]
                    p_256 = (pos_256 == (row_iota_256 + off)).astype(jnp.bfloat16)
                    p_slices.append(p_256[:, 128:])
            for k in range(0, h, 256):
                k_sl = pl.ds(k, 256)
                acc_g = jnp.zeros((m_tile, 256), dtype=jnp.float32)
                for mi, m0 in enumerate(range(0, m_p_pad, 128)):
                    acc_g = acc_g + jnp.matmul(
                        p_slices[mi],
                        x_ref[pl.ds(m0, 128), k_sl],
                        preferred_element_type=jnp.float32,
                    )
                x_tile_ref[:, k_sl] = acc_g.astype(jnp.bfloat16)
            del p_slices
            p_mat = None
            c_e = None
        else:
            assert expert_columns is not None
            if pos_ref is not None:
                assert chunk_off_ref is not None and row_iota is not None
                off = chunk_off_ref[ci]
                pos_row = pos_ref[pl.ds(e, 1), :]  # [1, m_p_pad] int32
                p_mat = (pos_row == (row_iota + off)).astype(jnp.bfloat16)
            elif hbm_out:
                assert (
                    p_ref is not None
                    and p_tile_ref is not None
                    and aux_sem_ref is not None
                )
                p_copy = pltpu.make_async_copy(
                    p_ref.at[ci, :, :], p_tile_ref, aux_sem_ref.at[0]
                )
                p_copy.start()
                p_copy.wait()
                p_mat = p_tile_ref[...]
            else:
                assert p_ref is not None
                p_mat = p_ref[ci]  # [m_tile, m_p_pad] bf16
            c_e = jnp.sum(
                jnp.where(expert_columns == e, coeff_ref[...], 0.0),
                axis=1,
                keepdims=True,
            )
            # Hoisted bit-exact gather ONCE per chunk (not repeated per b_idx).
            for k in range(0, h, tk):
                k_sl = pl.ds(k, tk)
                x_tile_ref[:, k_sl] = jnp.matmul(
                    p_mat, x_ref[:, k_sl], preferred_element_type=jnp.float32
                ).astype(jnp.bfloat16)

        sum_sq = jnp.zeros((m_tile, 1), dtype=jnp.float32)
        for b_idx in range(n_blocks):
            slot = b_idx & 1
            if pair_s2_32:
                pair_idx = b_idx // 2
                pslot = pair_idx & 1
                s2_row_off = (b_idx & 1) * ib_blocks
                if b_idx + 1 < n_blocks:
                    for c in _block_copies_w12(e, b_idx + 1, slot ^ 1):
                        c.start()
                elif cross_chunk_prefetch:
                    @pl.when(step + 1 < cnt)
                    def _prefetch_next_chunk_p32():
                        e_next = chunk_e_ref[
                            _chunk_idx(jnp.minimum(step + 1, cnt - 1))
                        ]
                        for c in _block_copies_w12(e_next, 0, slot ^ 1):
                            c.start()
                        _s2_pair_copy(e_next, 0, 0).start()
                if (b_idx & 1) == 0 and (b_idx + 2 < n_blocks):
                    _s2_pair_copy(e, pair_idx + 1, pslot ^ 1).start()
                for c in _block_copies_w12(e, b_idx, slot):
                    c.wait()
                if (b_idx & 1) == 0:
                    _s2_pair_copy(e, pair_idx, pslot).wait()
                s2_cur = s2_buf.at[pslot]
            else:
                s2_row_off = 0
                if b_idx + 1 < n_blocks:
                    for c in _block_copies(e, b_idx + 1, slot ^ 1):
                        c.start()
                elif cross_chunk_prefetch:
                    @pl.when(step + 1 < cnt)
                    def _prefetch_next_chunk():
                        e_next = chunk_e_ref[
                            _chunk_idx(jnp.minimum(step + 1, cnt - 1))
                        ]
                        for c in _block_copies(e_next, 0, slot ^ 1):
                            c.start()
                for c in _block_copies(e, b_idx, slot):
                    c.wait()
                s2_cur = s2_buf.at[slot]

            sum_sq = _vmem_moe_block_step(
                x_tile_ref,
                w1_buf.at[slot],
                s1_buf.at[slot],
                w2_buf.at[slot],
                s2_cur,
                y_e_ref,
                sum_sq,
                b_idx=b_idx,
                n_blocks=n_blocks,
                m_act=m_tile,
                h=h,
                ib=ib,
                tk=tk,
                tn2=tn2,
                s_scr_ref=s_scr_ref,
                use_stride0_bcast=use_stride0_bcast,
                subtile=subtile,
                zero_spill=use_zs,
                s2_row_off=s2_row_off,
            )

        # Per-expert FP32 RMSNorm on compact m_tile rows + bit-exact scatter-add.
        rstd = lax.rsqrt(sum_sq * inv_h + eps)
        if use_zs_full:
            assert (
                pos_ref is not None
                and chunk_off_ref is not None
                and row_iota_256 is not None
                and e_cols_64 is not None
            )
            off = chunk_off_ref[ci]
            # 1. Exact stock y_norm -> dead x_tile_ref [m_tile, h] bf16 (<= 16V, 0-ULP).
            for n in range(0, h, 256):
                n_sl = pl.ds(n, 256)
                x_tile_ref[:, n_sl] = (
                    y_e_ref[:, n_sl] * rstd * norm_scale_ref[pl.ds(e, 1), n_sl]
                ).astype(jnp.bfloat16)

            # 2. Zero-spill 128x256 scatter matmul (<= 32V) + 64x256 slices (<= 16V).
            for m0_256 in range(0, m, 256):
                if m0_256 + 256 <= m_p_pad:
                    pos_256 = pos_ref[pl.ds(e, 1), pl.ds(m0_256, 256)]
                    p_256 = (pos_256 == (row_iota_256 + off)).astype(jnp.bfloat16)
                    half_specs = [(m0_256, p_256[:, :128])]
                    if m0_256 + 128 < m:
                        half_specs.append((m0_256 + 128, p_256[:, 128:]))
                else:
                    pos_256 = pos_ref[pl.ds(e, 1), pl.ds(m_p_pad - 256, 256)]
                    p_256 = (pos_256 == (row_iota_256 + off)).astype(jnp.bfloat16)
                    half_specs = [(m0_256, p_256[:, 128:])]

                for m0, p_128 in half_specs:
                    m_len_128 = min(128, m - m0)
                    c_subs = []
                    for sub in range(0, m_len_128, 64):
                        s_len = min(64, m_len_128 - sub)
                        ec = (
                            e_cols_64
                            if s_len == e_cols_64.shape[0]
                            else lax.broadcasted_iota(
                                jnp.int32, (s_len, coeff_ref.shape[1]), 1
                            )
                        )
                        c_subs.append(
                            jnp.sum(
                                jnp.where(
                                    ec == e,
                                    coeff_ref[pl.ds(m0 + sub, s_len), :],
                                    0.0,
                                ),
                                axis=1,
                                keepdims=True,
                            )
                        )
                    p_t_128 = p_128.T
                    if m_len_128 < 128:
                        p_t_128 = p_t_128[:m_len_128, :]
                    for n in range(0, h, 256):
                        n_sl = pl.ds(n, 256)
                        scattered = jnp.matmul(
                            p_t_128,
                            x_tile_ref[:, n_sl],
                            preferred_element_type=jnp.float32,
                        )
                        for si, sub in enumerate(range(0, m_len_128, 64)):
                            s_len = min(64, m_len_128 - sub)
                            m_sl = pl.ds(m0 + sub, s_len)
                            sc_sub = scattered[sub : sub + s_len, :] * c_subs[si]
                            if use_unrolled_bf16_out:
                                out_ref[m_sl, n_sl] = (
                                    out_ref[m_sl, n_sl].astype(jnp.float32) + sc_sub
                                ).astype(jnp.bfloat16)
                            else:
                                out_acc_ref[m_sl, n_sl] = (
                                    out_acc_ref[m_sl, n_sl] + sc_sub
                                )
            return None

        assert p_mat is not None and c_e is not None
        p_t = p_mat[:, :m].T  # [m, m_tile] bf16
        for n in range(0, h, tn2):
            n_sl = pl.ds(n, tn2)
            y_norm = (
                y_e_ref[:, n_sl] * rstd * norm_scale_ref[pl.ds(e, 1), n_sl]
            ).astype(jnp.bfloat16)
            scattered = jnp.matmul(
                p_t, y_norm, preferred_element_type=jnp.float32
            )
            if use_unrolled_bf16_out:
                out_ref[:, n_sl] = (
                    out_ref[:, n_sl].astype(jnp.float32) + scattered * c_e
                ).astype(jnp.bfloat16)
            else:
                out_acc_ref[:, n_sl] = out_acc_ref[:, n_sl] + scattered * c_e
        return None

    def _run_active():
        if use_unrolled_bf16_out:
            n_z = (512 if h % 512 == 0 else 256) if use_zs_full else tn2
            for r0 in range(0, m, 64):
                r_len = min(64, m - r0)
                for n in range(0, h, n_z):
                    out_ref[pl.ds(r0, r_len), pl.ds(n, n_z)] = jnp.zeros(
                        (r_len, n_z), dtype=jnp.bfloat16
                    )
        elif use_zs_full:
            n_z = 256 if (h % 256 == 0) else h
            for r0 in range(0, m, 64):
                r_len = min(64, m - r0)
                for n in range(0, h, n_z):
                    out_acc_ref[pl.ds(r0, r_len), pl.ds(n, n_z)] = jnp.zeros(
                        (r_len, n_z), dtype=jnp.float32
                    )
        else:
            out_acc_ref[...] = jnp.zeros((m, h), dtype=jnp.float32)
        if cross_chunk_prefetch:
            e0 = chunk_e_ref[_chunk_idx(jnp.int32(0))]
            if pair_s2_32:
                for c in _block_copies_w12(e0, 0, 0):
                    c.start()
                _s2_pair_copy(e0, 0, 0).start()
            else:
                for c in _block_copies(e0, 0, 0):
                    c.start()
        lax.fori_loop(0, cnt, _one_chunk, None)
        if use_unrolled_bf16_out:
            pass
        elif hbm_out:
            assert aux_sem_ref is not None
            for r0 in range(0, m, m_tile):
                r_len = min(m_tile, m - r0)
                r_sl = pl.ds(r0, r_len)
                t_sl = pl.ds(0, r_len)
                x_tile_ref[t_sl, :] = out_acc_ref[r_sl, :].astype(jnp.bfloat16)
                out_copy = pltpu.make_async_copy(
                    x_tile_ref.at[t_sl, :],
                    out_ref.at[r_sl, :],
                    aux_sem_ref.at[0],
                )
                out_copy.start()
                out_copy.wait()
        else:
            out_ref[...] = out_acc_ref[...].astype(jnp.bfloat16)

    def _run_empty():
        if hbm_out:
            assert aux_sem_ref is not None
            x_tile_ref[...] = jnp.zeros((m_tile, h), dtype=jnp.bfloat16)
            for r0 in range(0, m, m_tile):
                r_len = min(m_tile, m - r0)
                out_copy = pltpu.make_async_copy(
                    x_tile_ref.at[pl.ds(0, r_len), :],
                    out_ref.at[pl.ds(r0, r_len), :],
                    aux_sem_ref.at[0],
                )
                out_copy.start()
                out_copy.wait()
        elif use_unrolled_bf16_out:
            for r0 in range(0, m, 64):
                r_len = min(64, m - r0)
                for n in range(0, h, tn2):
                    out_ref[pl.ds(r0, r_len), pl.ds(n, tn2)] = jnp.zeros(
                        (r_len, tn2), dtype=jnp.bfloat16
                    )
        else:
            out_ref[...] = jnp.zeros((m, h), dtype=jnp.bfloat16)

    lax.cond(cnt > 0, _run_active, _run_empty)


def _ergo_sparse_row_vmem_moe_kernel(
    chunk_e_ref: jax.Ref,
    num_chunks_ref: jax.Ref,
    x_ref: jax.Ref,
    coeff_ref: jax.Ref,
    norm_scale_ref: jax.Ref,
    p_ref: jax.Ref,
    w1_hbm: jax.Ref,
    s1_hbm: jax.Ref,
    w2_hbm: jax.Ref,
    s2_hbm: jax.Ref,
    out_ref: jax.Ref,
    w1_buf: jax.Ref,
    s1_buf: jax.Ref,
    w2_buf: jax.Ref,
    s2_buf: jax.Ref,
    x_tile_ref: jax.Ref,
    y_e_ref: jax.Ref,
    out_acc_ref: jax.Ref,
    s_scr_ref: jax.Ref,
    sem_ref: jax.Ref,
    *,
    m: int,
    m_tile: int,
    h: int,
    inter: int,
    ib: int,
    tk: int,
    tn2: int,
    eps: float,
    use_stride0_bcast: bool = False,
    subtile: int = 1024,
) -> None:
    """100%-dropless sparse-row VMEM MoE (K1, R=1) with hoisted x_tile_ref."""
    _run_sparse_row_vmem_moe_loop(
        num_chunks_ref[0],
        chunk_e_ref,
        None,
        x_ref,
        coeff_ref,
        norm_scale_ref,
        p_ref,
        w1_hbm,
        s1_hbm,
        w2_hbm,
        s2_hbm,
        out_ref,
        w1_buf,
        s1_buf,
        w2_buf,
        s2_buf,
        x_tile_ref,
        y_e_ref,
        out_acc_ref,
        s_scr_ref,
        sem_ref,
        m=m,
        m_tile=m_tile,
        h=h,
        inter=inter,
        ib=ib,
        tk=tk,
        tn2=tn2,
        eps=eps,
        use_stride0_bcast=use_stride0_bcast,
        subtile=subtile,
    )


def _ergo_sparse_row_vmem_moe_hbm_kernel(
    chunk_e_ref: jax.Ref,
    num_chunks_ref: jax.Ref,
    x_ref: jax.Ref,
    coeff_ref: jax.Ref,
    norm_scale_ref: jax.Ref,
    p_ref: jax.Ref,
    w1_hbm: jax.Ref,
    s1_hbm: jax.Ref,
    w2_hbm: jax.Ref,
    s2_hbm: jax.Ref,
    out_ref: jax.Ref,
    w1_buf: jax.Ref,
    s1_buf: jax.Ref,
    w2_buf: jax.Ref,
    s2_buf: jax.Ref,
    x_tile_ref: jax.Ref,
    y_e_ref: jax.Ref,
    out_acc_ref: jax.Ref,
    s_scr_ref: jax.Ref,
    sem_ref: jax.Ref,
    p_tile_ref: jax.Ref,
    aux_sem_ref: jax.Ref,
    *,
    m: int,
    m_tile: int,
    h: int,
    inter: int,
    ib: int,
    tk: int,
    tn2: int,
    eps: float,
    use_stride0_bcast: bool = False,
    subtile: int = 1024,
) -> None:
    """Sparse-row VMEM MoE (R=1) with HBM-streamed ``p_ref`` & ``out_ref``."""
    _run_sparse_row_vmem_moe_loop(
        num_chunks_ref[0],
        chunk_e_ref,
        None,
        x_ref,
        coeff_ref,
        norm_scale_ref,
        p_ref,
        w1_hbm,
        s1_hbm,
        w2_hbm,
        s2_hbm,
        out_ref,
        w1_buf,
        s1_buf,
        w2_buf,
        s2_buf,
        x_tile_ref,
        y_e_ref,
        out_acc_ref,
        s_scr_ref,
        sem_ref,
        m=m,
        m_tile=m_tile,
        h=h,
        inter=inter,
        ib=ib,
        tk=tk,
        tn2=tn2,
        eps=eps,
        use_stride0_bcast=use_stride0_bcast,
        subtile=subtile,
        p_tile_ref=p_tile_ref,
        aux_sem_ref=aux_sem_ref,
        hbm_out=True,
    )


def _ergo_replicated_sparse_row_vmem_moe_kernel(
    chunk_e_ref: jax.Ref,
    num_chunks_ref: jax.Ref,
    global_active_ref: jax.Ref,
    owners_flat_ref: jax.Ref,
    rank_ref: jax.Ref,
    x_ref: jax.Ref,
    coeff_ref: jax.Ref,
    norm_scale_ref: jax.Ref,
    p_ref: jax.Ref,
    w1_hbm: jax.Ref,
    s1_hbm: jax.Ref,
    w2_hbm: jax.Ref,
    s2_hbm: jax.Ref,
    out_ref: jax.Ref,
    w1_buf: jax.Ref,
    s1_buf: jax.Ref,
    w2_buf: jax.Ref,
    s2_buf: jax.Ref,
    x_tile_ref: jax.Ref,
    y_e_ref: jax.Ref,
    out_acc_ref: jax.Ref,
    s_scr_ref: jax.Ref,
    sem_ref: jax.Ref,
    loads_ref: jax.Ref,
    act_e_ref: jax.Ref,
    act_k_ref: jax.Ref,
    local_assigned_ref: jax.Ref,
    kept_step_ref: jax.Ref,
    *extra_refs: jax.Ref,
    m: int,
    m_tile: int,
    h: int,
    inter: int,
    ib: int,
    tk: int,
    tn2: int,
    eps: float,
    ep_size: int,
    n_prim: int,
    r_cnt: int,
    use_stride0_bcast: bool = False,
    subtile: int = 1024,
    hbm_out: bool = False,
) -> None:
    """In-kernel 0.6us SMEM 2-pass R-choice balancer + sparse-row VMEM MoE (K1, R>1)."""
    e_tot = ep_size * n_prim
    n_local = n_prim * r_cnt
    my_rank = rank_ref[0]

    def _zero_load(r, _):
        loads_ref[r] = jnp.int32(0)
        return None

    def _zero_local(el, _):
        local_assigned_ref[el] = jnp.int32(0)
        return None

    lax.fori_loop(0, ep_size, _zero_load, None)
    lax.fori_loop(0, n_local, _zero_local, None)

    def _assign_if(cond_heavy: bool):
        def _body(e, n_act):
            w = global_active_ref[e]
            take_e = (w > 1) if cond_heavy else (w == 1)

            @pl.when(take_e)
            def _assign():
                base = e * r_cnt
                best_k = jnp.int32(0)
                best_r = owners_flat_ref[base]
                best_l = loads_ref[best_r]
                for k in range(1, r_cnt):
                    rk = owners_flat_ref[base + k]
                    lk = loads_ref[rk]
                    take = lk < best_l
                    best_k = jnp.where(take, jnp.int32(k), best_k)
                    best_r = jnp.where(take, rk, best_r)
                    best_l = jnp.where(take, lk, best_l)
                loads_ref[best_r] = best_l + w
                act_e_ref[n_act] = e
                act_k_ref[n_act] = best_k

            return n_act + take_e.astype(jnp.int32)

        return _body

    n_act = lax.fori_loop(0, e_tot, _assign_if(True), jnp.int32(0))
    n_act = lax.fori_loop(0, e_tot, _assign_if(False), n_act)

    def _pass2(i, _):
        e = act_e_ref[i]
        w = global_active_ref[e]
        ck = act_k_ref[i]
        base = e * r_cnt
        cr = owners_flat_ref[base + ck]
        best_k = ck
        best_r = cr
        best_l = loads_ref[cr] - w
        for k in range(r_cnt):
            rk = owners_flat_ref[base + k]
            lk = loads_ref[rk]
            take = (jnp.int32(k) != ck) & (lk < best_l)
            best_k = jnp.where(take, jnp.int32(k), best_k)
            best_r = jnp.where(take, rk, best_r)
            best_l = jnp.where(take, lk, best_l)

        @pl.when(best_k != ck)
        def _move():
            loads_ref[cr] = loads_ref[cr] - w
            loads_ref[best_r] = loads_ref[best_r] + w
            act_k_ref[i] = best_k

        return None

    def _mark_mine(i, _):
        e = act_e_ref[i]
        ck = act_k_ref[i]
        is_mine = owners_flat_ref[e * r_cnt + ck] == my_rank

        @pl.when(is_mine)
        def _rec():
            local_assigned_ref[ck * n_prim + (e - (e // n_prim) * n_prim)] = jnp.int32(1)

        return None

    def _filter_chunks(k, keep):
        is_mine = local_assigned_ref[chunk_e_ref[k]] != 0

        @pl.when(is_mine)
        def _keep():
            kept_step_ref[keep] = k

        return keep + is_mine.astype(jnp.int32)

    def _balance_and_filter():
        lax.fori_loop(0, n_act, _pass2, None)
        lax.fori_loop(0, n_act, _mark_mine, None)
        return lax.fori_loop(0, num_chunks_ref[0], _filter_chunks, jnp.int32(0))

    cnt_mine = lax.cond(
        (n_act > 0) & (num_chunks_ref[0] > 0),
        _balance_and_filter,
        lambda: jnp.int32(0),
    )
    _run_sparse_row_vmem_moe_loop(
        cnt_mine,
        chunk_e_ref,
        kept_step_ref,
        x_ref,
        coeff_ref,
        norm_scale_ref,
        p_ref,
        w1_hbm,
        s1_hbm,
        w2_hbm,
        s2_hbm,
        out_ref,
        w1_buf,
        s1_buf,
        w2_buf,
        s2_buf,
        x_tile_ref,
        y_e_ref,
        out_acc_ref,
        s_scr_ref,
        sem_ref,
        m=m,
        m_tile=m_tile,
        h=h,
        inter=inter,
        ib=ib,
        tk=tk,
        tn2=tn2,
        eps=eps,
        use_stride0_bcast=use_stride0_bcast,
        subtile=subtile,
        p_tile_ref=extra_refs[0] if hbm_out else None,
        aux_sem_ref=extra_refs[1] if hbm_out else None,
        hbm_out=hbm_out,
    )


def _ergo_sparse_row_vmem_moe_ikc_kernel(
    e_cnt_ref: jax.Ref,
    x_ref: jax.Ref,
    coeff_ref: jax.Ref,
    norm_scale_ref: jax.Ref,
    pos_ref: jax.Ref,
    w1_hbm: jax.Ref,
    s1_hbm: jax.Ref,
    w2_hbm: jax.Ref,
    s2_hbm: jax.Ref,
    out_ref: jax.Ref,
    w1_buf: jax.Ref,
    s1_buf: jax.Ref,
    w2_buf: jax.Ref,
    s2_buf: jax.Ref,
    x_tile_ref: jax.Ref,
    y_e_ref: jax.Ref,
    out_acc_ref: jax.Ref,
    s_scr_ref: jax.Ref,
    sem_ref: jax.Ref,
    chunk_e_smem: jax.Ref,
    chunk_off_smem: jax.Ref,
    *extra_refs: jax.Ref,
    experts: int,
    m: int,
    m_p_pad: int,
    m_tile: int,
    h: int,
    inter: int,
    ib: int,
    tk: int,
    tn2: int,
    eps: float,
    use_stride0_bcast: bool = False,
    subtile: int = 1024,
    hbm_out: bool = False,
    bf16_out_acc: bool = False,
) -> None:
    """In-kernel SMEM chunk schedule + VPU p_mat sparse-row VMEM MoE (D-M2, R=1)."""
    cnt = _build_smem_chunk_schedule(
        e_cnt_ref,
        None,
        chunk_e_smem,
        chunk_off_smem,
        experts=experts,
        m_tile=m_tile,
    )
    _run_sparse_row_vmem_moe_loop(
        cnt,
        chunk_e_smem,
        None,
        x_ref,
        coeff_ref,
        norm_scale_ref,
        None,
        w1_hbm,
        s1_hbm,
        w2_hbm,
        s2_hbm,
        out_ref,
        w1_buf,
        s1_buf,
        w2_buf,
        s2_buf,
        x_tile_ref,
        y_e_ref,
        out_acc_ref,
        s_scr_ref,
        sem_ref,
        m=m,
        m_tile=m_tile,
        h=h,
        inter=inter,
        ib=ib,
        tk=tk,
        tn2=tn2,
        eps=eps,
        use_stride0_bcast=use_stride0_bcast,
        subtile=subtile,
        aux_sem_ref=extra_refs[0] if hbm_out else None,
        hbm_out=hbm_out,
        chunk_off_ref=chunk_off_smem,
        pos_ref=pos_ref,
        m_p_pad=m_p_pad,
        bf16_out_acc=bf16_out_acc,
    )


def _ergo_replicated_sparse_row_vmem_moe_ikc_kernel(
    e_cnt_ref: jax.Ref,
    global_active_ref: jax.Ref,
    owners_flat_ref: jax.Ref,
    rank_ref: jax.Ref,
    x_ref: jax.Ref,
    coeff_ref: jax.Ref,
    norm_scale_ref: jax.Ref,
    pos_ref: jax.Ref,
    w1_hbm: jax.Ref,
    s1_hbm: jax.Ref,
    w2_hbm: jax.Ref,
    s2_hbm: jax.Ref,
    out_ref: jax.Ref,
    w1_buf: jax.Ref,
    s1_buf: jax.Ref,
    w2_buf: jax.Ref,
    s2_buf: jax.Ref,
    x_tile_ref: jax.Ref,
    y_e_ref: jax.Ref,
    out_acc_ref: jax.Ref,
    s_scr_ref: jax.Ref,
    sem_ref: jax.Ref,
    loads_ref: jax.Ref,
    act_e_ref: jax.Ref,
    act_k_ref: jax.Ref,
    local_assigned_ref: jax.Ref,
    chunk_e_smem: jax.Ref,
    chunk_off_smem: jax.Ref,
    *extra_refs: jax.Ref,
    m: int,
    m_p_pad: int,
    m_tile: int,
    h: int,
    inter: int,
    ib: int,
    tk: int,
    tn2: int,
    eps: float,
    ep_size: int,
    n_prim: int,
    r_cnt: int,
    use_stride0_bcast: bool = False,
    subtile: int = 1024,
    hbm_out: bool = False,
    bf16_out_acc: bool = False,
) -> None:
    """In-kernel SMEM 2-pass R-choice balancer + SMEM chunking + VPU p_mat (D-M2, R>1)."""
    e_tot = ep_size * n_prim
    n_local = n_prim * r_cnt
    my_rank = rank_ref[0]

    def _zero_load(r, _):
        loads_ref[r] = jnp.int32(0)
        return None

    def _zero_local(el, _):
        local_assigned_ref[el] = jnp.int32(0)
        return None

    lax.fori_loop(0, ep_size, _zero_load, None)
    lax.fori_loop(0, n_local, _zero_local, None)

    def _assign_if(cond_heavy: bool):
        def _body(e, n_act):
            w = global_active_ref[e]
            take_e = (w > 1) if cond_heavy else (w == 1)

            @pl.when(take_e)
            def _assign():
                base = e * r_cnt
                best_k = jnp.int32(0)
                best_r = owners_flat_ref[base]
                best_l = loads_ref[best_r]
                for k in range(1, r_cnt):
                    rk = owners_flat_ref[base + k]
                    lk = loads_ref[rk]
                    take = lk < best_l
                    best_k = jnp.where(take, jnp.int32(k), best_k)
                    best_r = jnp.where(take, rk, best_r)
                    best_l = jnp.where(take, lk, best_l)
                loads_ref[best_r] = best_l + w
                act_e_ref[n_act] = e
                act_k_ref[n_act] = best_k

            return n_act + take_e.astype(jnp.int32)

        return _body

    n_act = lax.fori_loop(0, e_tot, _assign_if(True), jnp.int32(0))
    n_act = lax.fori_loop(0, e_tot, _assign_if(False), n_act)

    def _pass2(i, _):
        e = act_e_ref[i]
        w = global_active_ref[e]
        ck = act_k_ref[i]
        base = e * r_cnt
        cr = owners_flat_ref[base + ck]
        best_k = ck
        best_r = cr
        best_l = loads_ref[cr] - w
        for k in range(r_cnt):
            rk = owners_flat_ref[base + k]
            lk = loads_ref[rk]
            take = (jnp.int32(k) != ck) & (lk < best_l)
            best_k = jnp.where(take, jnp.int32(k), best_k)
            best_r = jnp.where(take, rk, best_r)
            best_l = jnp.where(take, lk, best_l)

        @pl.when(best_k != ck)
        def _move():
            loads_ref[cr] = loads_ref[cr] - w
            loads_ref[best_r] = loads_ref[best_r] + w
            act_k_ref[i] = best_k

        return None

    def _mark_mine(i, _):
        e = act_e_ref[i]
        ck = act_k_ref[i]
        is_mine = owners_flat_ref[e * r_cnt + ck] == my_rank

        @pl.when(is_mine)
        def _rec():
            local_assigned_ref[ck * n_prim + (e - (e // n_prim) * n_prim)] = jnp.int32(1)

        return None

    def _balance_and_build():
        lax.fori_loop(0, n_act, _pass2, None)
        lax.fori_loop(0, n_act, _mark_mine, None)
        return _build_smem_chunk_schedule(
            e_cnt_ref,
            local_assigned_ref,
            chunk_e_smem,
            chunk_off_smem,
            experts=n_local,
            m_tile=m_tile,
        )

    cnt_mine = lax.cond(n_act > 0, _balance_and_build, lambda: jnp.int32(0))
    _run_sparse_row_vmem_moe_loop(
        cnt_mine,
        chunk_e_smem,
        None,
        x_ref,
        coeff_ref,
        norm_scale_ref,
        None,
        w1_hbm,
        s1_hbm,
        w2_hbm,
        s2_hbm,
        out_ref,
        w1_buf,
        s1_buf,
        w2_buf,
        s2_buf,
        x_tile_ref,
        y_e_ref,
        out_acc_ref,
        s_scr_ref,
        sem_ref,
        m=m,
        m_tile=m_tile,
        h=h,
        inter=inter,
        ib=ib,
        tk=tk,
        tn2=tn2,
        eps=eps,
        use_stride0_bcast=use_stride0_bcast,
        subtile=subtile,
        aux_sem_ref=extra_refs[0] if hbm_out else None,
        hbm_out=hbm_out,
        chunk_off_ref=chunk_off_smem,
        pos_ref=pos_ref,
        m_p_pad=m_p_pad,
        bf16_out_acc=bf16_out_acc,
    )


def _resolve_ergo_vmem_moe_ib(num_tokens: int, inter: int) -> int:
    """Select DMA intermediate block ``ib`` (auto: 1024 for T<=384 [ikc bf16o] or T<=256, 512 for T<=768)."""
    if _ERGO_VMEM_MOE_IB > 0:
        return min(_ERGO_VMEM_MOE_IB, inter)
    if (
        _should_use_ergo_sparse_row(num_tokens)
        and _ergo_sparse_row_in_kernel_chunks()
        and _ergo_vmem_moe_ikc_unrolled_bf16_out()
        and (_ergo_sparse_row_hbm_out_mode() != "on")
    ):
        if num_tokens <= 384:
            return min(1024, inter)
        if num_tokens <= 768:
            return min(512, inter)
        if inter >= 256:
            return 256
    return min(1024 if num_tokens <= 256 else 512, inter)


def _ergo_vmem_stride0_eligible(
    q_block_size: int,
    ib: int,
    tk: int,
    tn2: int,
    *,
    interpret: bool = False,
    subtile: int | None = None,
) -> tuple[int, int, int, bool]:
    """Return ``(tib, tk_sub, tn2_sub, use_stride0_bcast)`` with loop-exact guards."""
    eff_sub = (
        subtile
        if subtile is not None
        else (_ERGO_VMEM_MOE_SUBTILE if _ERGO_VMEM_MOE_SUBTILE > 0 else 1024)
    )
    tib = min(eff_sub, ib)
    tk_sub = min(eff_sub, tk)
    tn2_sub = min(eff_sub, tn2)
    use_stride0 = (
        _ERGO_VMEM_MOE_SCALE_STRIDE0
        and q_block_size == 32
        and (not interpret)
        and tib >= 128
        and tib % 128 == 0
        and tib % min(256, tib) == 0
        and ib % tib == 0
        and tn2_sub >= 128
        and tn2_sub % 128 == 0
        and tn2 % tn2_sub == 0
        and tk_sub >= 64
        and tk_sub % 64 == 0
        and tk_sub % min(256, tk_sub) == 0
        and tk % tk_sub == 0
        and ib % 64 == 0
    )
    return tib, tk_sub, tn2_sub, use_stride0


def can_use_ergo_small_batch_vmem_moe(
    hidden_states: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array | None,
    w2_scale: jax.Array | None,
    w1_bias: jax.Array | None,
    w2_bias: jax.Array | None,
    expert_output_norm_scale: jax.Array | None,
    *,
    activation: str,
    rhs_quant_dtype: jnp.dtype | None,
    topk: int = 8,
) -> bool:
    """Check whether Ergo small-batch VMEM MoE (MXFP8/MXFP4) applies."""
    if not _ERGO_SMALL_BATCH_VMEM_MOE:
        return False
    if activation != "relu2_no_mul" or expert_output_norm_scale is None:
        return False
    if w1_bias is not None or w2_bias is not None:
        return False
    if hidden_states.dtype != jnp.bfloat16 or hidden_states.ndim != 2:
        return False
    if rhs_quant_dtype not in (None, jnp.float8_e4m3fn, jnp.float4_e2m1fn):
        return False
    if w1.dtype not in (jnp.float8_e4m3fn, jnp.float4_e2m1fn) or w2.dtype != w1.dtype:
        return False
    m, h = hidden_states.shape
    e, k1, inter = w1.shape
    if not (0 < m <= _ERGO_VMEM_MOE_MAX_TOKENS and 0 < e <= 128):
        return False
    if k1 != h or w2.shape != (e, inter, h):
        return False
    if expert_output_norm_scale.shape != (e, h):
        return False
    if h % 1024 != 0 or inter % 1024 != 0:
        return False
    ib = _resolve_ergo_vmem_moe_ib(m, inter)
    if ib < 64 or inter % ib != 0 or ib % 32 != 0:
        return False
    tk = min(1024, h)
    tn2 = min(1024, h)
    spec = _parse_ergo_vmem_scale_spec(w1_scale, w2_scale, e=e, h=h, inter=inter)
    if spec is None:
        return False
    qbs, scale_dtype, _ = spec
    m_pad = max(16, -(-m // 16) * 16)
    m_tile = _resolve_ergo_sparse_row_tile(m)
    use_sparse_row = _should_use_ergo_sparse_row(m)
    subtile = _resolve_ergo_vmem_moe_subtile(
        ib, use_sparse_row=use_sparse_row, m_tile=m_tile
    )
    tib, tk_sub, tn2_sub, use_stride0_bcast = _ergo_vmem_stride0_eligible(
        qbs, ib, tk, tn2, interpret=False, subtile=subtile
    )
    if (
        tib <= 0
        or tk_sub <= 0
        or tn2_sub <= 0
        or ib % tib != 0
        or tk % tk_sub != 0
        or tn2 % tn2_sub != 0
        or tib % qbs != 0
        or tk_sub % qbs != 0
    ):
        return False
    try:
        tpu_info = pltpu.get_tpu_info()
    except ValueError:
        return False
    w_bits = jax.dtypes.itemsize_bits(w1.dtype)
    scale_bytes = jnp.dtype(scale_dtype).itemsize
    in_kernel_chunks = False
    if use_sparse_row:
        m_p_pad = max(128, -(-m_pad // 128) * 128)
        in_kernel_chunks = _ergo_sparse_row_in_kernel_chunks()
        e_pos_pad = max(8, -(-e // 8) * 8)
        max_chunks = max(
            1,
            min(
                e * ((m_pad + m_tile - 1) // m_tile),
                e + (m_pad * min(topk, e)) // m_tile,
            ),
        )
        hbm_mode = _ergo_sparse_row_hbm_out_mode()
        p_res_bytes = (
            e_pos_pad * m_p_pad * 4
            if in_kernel_chunks
            else max_chunks * m_tile * m_p_pad * 2
        )
        p_hbm_bytes = (
            e_pos_pad * m_p_pad * 4
            if in_kernel_chunks
            else m_tile * m_p_pad * 2
        )
        use_ikc_bf16_out_chk = (
            in_kernel_chunks
            and _ergo_vmem_moe_ikc_unrolled_bf16_out()
            and (m_pad % 16 == 0)
            and (h % 512 == 0)
            and (hbm_mode != "on")
        )
        x_in_ikc_bytes = m_p_pad * (h * 2)
        tile_ikc_bytes = m_tile * (h * 6)
        if use_ikc_bf16_out_chk:
            row_bytes_resident = (
                x_in_ikc_bytes
                + m_pad * (h * 2)
                + tile_ikc_bytes
                + m_pad * 128 * 4
                + p_res_bytes
                + 4096
            )
            row_bytes_hbm_out = row_bytes_resident
        else:
            row_bytes_resident = (
                x_in_ikc_bytes
                + m_pad * (h * 6)
                + tile_ikc_bytes
                + m_pad * 128 * 4
                + p_res_bytes
            )
            row_bytes_hbm_out = (
                x_in_ikc_bytes
                + m_pad * (h * 4)
                + tile_ikc_bytes
                + m_pad * 128 * 4
                + p_hbm_bytes
            )
        if hbm_mode == "off":
            row_bytes = row_bytes_resident
        elif use_ikc_bf16_out_chk:
            row_bytes = row_bytes_hbm_out
        else:
            row_bytes = row_bytes_hbm_out + 2 * 1024 * 1024
    else:
        row_bytes = m_pad * (h * 12) + m_pad * 128 * 4
    e_norm_pad = max(8, -(-e // 8) * 8)
    s_scr_bytes = (
        max(tk // 32, ib // 32) * 8 * max(tib, tn2_sub) * 4
        if use_stride0_bcast
        else 0
    )
    w_vmem_bytes = max(1, w_bits // 8)
    use_ikc_pair_s2_32_chk = bool(
        use_sparse_row
        and in_kernel_chunks
        and qbs == 32
        and ib == 512
        and (inter // ib) >= 4
        and (inter // ib) % 4 == 0
        and (inter // qbs) % 32 == 0
    )
    # TPU7x native 1-byte (uint8) HBM tiling is T(32, 128)(4, 1); reject
    # sub-32-row s2_hbm DMAs unless paired into 32-row chunks via pair_s2_32.
    ib_s2_rows = ib // qbs
    if scale_bytes == 1 and (ib_s2_rows < 32 or ib_s2_rows % 32 != 0):
        if not use_ikc_pair_s2_32_chk:
            return False
    extra_s2_bytes = (
        2 * 16 * h * scale_bytes if use_ikc_pair_s2_32_chk else 0
    )
    headroom_bytes = int(2.5 * 1024 * 1024) + (
        10 * 1024 * 1024 if tib > 512 else 0
    )
    req = (
        2 * (h * ib + ib * h) * w_vmem_bytes
        + 2 * ((h // qbs) * ib + (ib // qbs) * h) * scale_bytes
        + e_norm_pad * h * 4
        + row_bytes
        + s_scr_bytes
        + extra_s2_bytes
        + headroom_bytes
    )
    return req <= int(tpu_info.vmem_capacity_bytes * 0.85)


def ergo_small_batch_vmem_moe(
    hidden_states: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array,
    w2_scale: jax.Array,
    topk_weights: jax.Array,
    local_ids: jax.Array,
    expert_output_norm_scale: jax.Array,
    eps: float,
    *,
    interpret: bool = False,
    ep_num_replicas: int = 1,
    ep_size: int = 1,
    my_ep_rank: jax.Array | None = None,
    prequant_x: tuple[jax.Array, jax.Array] | None = None,
) -> jax.Array:
    """Execute Ergo small-batch VMEM MoE (MXFP8/MXFP4) without permutation."""
    del prequant_x
    num_tokens, h = hidden_states.shape
    experts, _, inter = w1.shape
    m = max(16, -(-num_tokens // 16) * 16)
    e_pad = 128
    ib = _resolve_ergo_vmem_moe_ib(num_tokens, inter)
    tk = min(1024, h)
    tn2 = min(1024, h)

    spec = _parse_ergo_vmem_scale_spec(
        w1_scale, w2_scale, e=experts, h=h, inter=inter
    )
    if spec is None:
        raise ValueError(
            f"Unsupported scale spec for ergo_small_batch_vmem_moe: "
            f"w1_scale={w1_scale.shape}/{w1_scale.dtype}, w2_scale={w2_scale.shape}/{w2_scale.dtype}"
        )
    q_block_size, scale_dtype, _ = spec
    s1_in = w1_scale
    s2_in = w2_scale

    m_tile = _resolve_ergo_sparse_row_tile(num_tokens)
    use_sparse_row = _should_use_ergo_sparse_row(num_tokens)
    subtile = _resolve_ergo_vmem_moe_subtile(
        ib, use_sparse_row=use_sparse_row, m_tile=m_tile
    )
    s1_buf_shape = (2, h // q_block_size, ib)
    s2_buf_shape = (2, ib // q_block_size, h)

    x_pad = jnp.pad(hidden_states, ((0, m - num_tokens), (0, 0)))
    norm_scale_2d = expert_output_norm_scale.astype(jnp.float32)
    e_norm_pad = max(8, -(-experts // 8) * 8)
    if e_norm_pad > experts:
        norm_scale_2d = jnp.pad(norm_scale_2d, ((0, e_norm_pad - experts), (0, 0)))

    if interpret:
        vmem_limit = None
    else:
        vmem_limit = int(pltpu.get_tpu_info().vmem_capacity_bytes * 0.85)

    compiler_params = (
        pltpu.CompilerParams(
            vmem_limit_bytes=vmem_limit,
            disable_bounds_checks=True,
        )
        if vmem_limit is not None
        else None
    )
    base_in_specs = [
        pl.BlockSpec(memory_space=pltpu.VMEM),
        pl.BlockSpec(memory_space=pltpu.VMEM),
        pl.BlockSpec(memory_space=pltpu.VMEM),
        pl.BlockSpec(memory_space=pltpu.HBM),
        pl.BlockSpec(memory_space=pltpu.HBM),
        pl.BlockSpec(memory_space=pltpu.HBM),
        pl.BlockSpec(memory_space=pltpu.HBM),
    ]
    tib, _, tn2_sub, use_stride0_bcast = _ergo_vmem_stride0_eligible(
        q_block_size, ib, tk, tn2, interpret=interpret, subtile=subtile
    )
    s_scr_shape = (
        (max(tk // 32, ib // 32), 1, max(tib, tn2_sub))
        if use_stride0_bcast
        else (1, 1, 128)
    )
    base_scratch = [
        pltpu.VMEM((2, h, ib), w1.dtype),
        pltpu.VMEM(s1_buf_shape, scale_dtype),
        pltpu.VMEM((2, ib, h), w2.dtype),
        pltpu.VMEM(s2_buf_shape, scale_dtype),
        pltpu.VMEM((m, h), jnp.float32),
        pltpu.VMEM((m, h), jnp.float32),
        pltpu.SMEM((experts,), jnp.int32),
        pltpu.VMEM(s_scr_shape, jnp.uint32),
        pltpu.SemaphoreType.DMA((2, 4)),
    ]
    want_ikc_bf16_out_acc = bool(
        use_sparse_row
        and _ergo_sparse_row_in_kernel_chunks()
        and _ergo_vmem_moe_ikc_unrolled_bf16_out()
        and (m % 16 == 0)
        and (h % 512 == 0)
        and (_ergo_sparse_row_hbm_out_mode() != "on")
    )
    zs_v2_mode_top = _ergo_vmem_moe_zero_spill_v2_mode()
    use_ikc_zs_v2 = zs_v2_mode_top != "off"
    use_ikc_zero_spill_mode = (
        (zs_v2_mode_top if use_ikc_zs_v2 else _ergo_vmem_moe_zero_spill_mode())
        if (use_sparse_row and _ergo_sparse_row_in_kernel_chunks())
        else "off"
    )
    use_ikc_pair_s2_32 = bool(
        use_sparse_row
        and _ergo_sparse_row_in_kernel_chunks()
        and q_block_size == 32
        and ib == 512
        and (inter // ib) >= 4
        and (inter // ib) % 4 == 0
        and (inter // q_block_size) % 32 == 0
    )
    m_p_pad_hint_zs = max(128, -(-m // 128) * 128)
    use_ikc_zs_full_eff = bool(
        use_ikc_zero_spill_mode == "full"
        and (m % 16 == 0)
        and (m_p_pad_hint_zs >= 256)
        and (h % 256 == 0)
    )
    if use_ikc_zs_v2 and use_ikc_zero_spill_mode != "off":
        zs_tag = "_zs2f" if use_ikc_zs_full_eff else "_zs2c"
    else:
        zs_tag = (
            "_zsf"
            if use_ikc_zs_full_eff
            else ("_zsc" if use_ikc_zero_spill_mode != "off" else "")
        )
    ikc_extra_bytes = (
        2 * 16 * h * jnp.dtype(scale_dtype).itemsize if use_ikc_pair_s2_32 else 0
    )
    ikc_s2_shape = (2, 32, h) if use_ikc_pair_s2_32 else s2_buf_shape
    mode_tag = f"_st{subtile}" if subtile != 1024 else ""

    def _estimate_sparse_row_vmem_req(
        m_p_pad: int,
        max_chunks: int,
        *,
        in_kernel_chunks: bool = False,
        extra_vmem_bytes: int = 0,
        bf16_out_acc: bool = False,
    ) -> tuple[int, int]:
        """Return ``(req_resident_bytes, req_hbm_out_bytes)`` for VMEM budgeting."""
        w_bits = jax.dtypes.itemsize_bits(w1.dtype)
        s_bytes = jnp.dtype(scale_dtype).itemsize
        e_pos_pad = max(8, -(-experts // 8) * 8)
        p_res_bytes = (
            e_pos_pad * m_p_pad * 4
            if in_kernel_chunks
            else max_chunks * m_tile * m_p_pad * 2
        )
        p_hbm_bytes = (
            e_pos_pad * m_p_pad * 4
            if in_kernel_chunks
            else m_tile * m_p_pad * 2
        )
        x_in_ikc = m_p_pad * (h * 2)
        tile_ikc = m_tile * (h * 6)
        if in_kernel_chunks and want_ikc_bf16_out_acc and bf16_out_acc:
            row_res = (
                x_in_ikc
                + m * (h * 2)
                + tile_ikc
                + m * 128 * 4
                + p_res_bytes
                + 4096
            )
            row_hbm = row_res
        else:
            row_res = (
                x_in_ikc
                + m * (h * 6)
                + tile_ikc
                + m * 128 * 4
                + p_res_bytes
            )
            row_hbm = (
                x_in_ikc
                + m * (h * 4)
                + tile_ikc
                + m * 128 * 4
                + p_hbm_bytes
            )
        s_scr_bytes = (
            max(tk // 32, ib // 32) * 8 * max(tib, tn2_sub) * 4
            if use_stride0_bcast
            else 0
        )
        w_vmem_bytes = max(1, w_bits // 8)
        headroom = int(2.5 * 1024 * 1024) + (10 * 1024 * 1024 if tib > 512 else 0)
        fixed = (
            2 * (h * ib + ib * h) * w_vmem_bytes
            + 2 * ((h // q_block_size) * ib + (ib // q_block_size) * h) * s_bytes
            + e_norm_pad * h * 4
            + s_scr_bytes
            + headroom
            + extra_vmem_bytes
        )
        return fixed + row_res, fixed + row_hbm

    def _resolve_sparse_row_hbm_out(
        m_p_pad: int,
        max_chunks: int,
        *,
        in_kernel_chunks: bool = False,
        extra_vmem_bytes: int = 0,
        bf16_out_acc: bool = False,
    ) -> bool:
        if bf16_out_acc:
            return False
        mode = _ergo_sparse_row_hbm_out_mode()
        if mode == "off":
            return False
        if mode == "on":
            return True
        if vmem_limit is None:
            return False
        req_res, _ = _estimate_sparse_row_vmem_req(
            m_p_pad,
            max_chunks,
            in_kernel_chunks=in_kernel_chunks,
            extra_vmem_bytes=extra_vmem_bytes,
            bf16_out_acc=False,
        )
        return req_res > vmem_limit

    def _call_sparse_row(
        coeff_active: jax.Array | None,
        name_tag: str,
        *,
        prepped_route: tuple[jax.Array, jax.Array, jax.Array] | None = None,
    ) -> jax.Array:
        m_p_pad = max(128, -(-m // 128) * 128)
        if prepped_route is not None:
            coeff_pad_sp, e_cnt, pos_pad = prepped_route
            max_chunks = max(
                1,
                min(
                    experts * ((num_tokens + m_tile - 1) // m_tile),
                    experts + (num_tokens * min(local_ids.shape[1], experts)) // m_tile,
                ),
            )
        else:
            assert coeff_active is not None
            coeff_pad_sp = jnp.pad(
                coeff_active, ((0, m - num_tokens), (0, e_pad - experts))
            )
            e_cnt = pos_pad = None
            max_chunks = 1
        if _ergo_sparse_row_in_kernel_chunks():
            if prepped_route is None:
                assert coeff_active is not None
                e_cnt, pos_pad, max_chunks = _build_sparse_vmem_pos_table(
                    coeff_active, local_ids.shape[1], m_p_pad=m_p_pad, m_tile=m_tile
                )
            use_ikc_bf16_eff = False
            if want_ikc_bf16_out_acc:
                if vmem_limit is None:
                    use_ikc_bf16_eff = True
                else:
                    req_bf16_r1, _ = _estimate_sparse_row_vmem_req(
                        m_p_pad,
                        max_chunks,
                        in_kernel_chunks=True,
                        extra_vmem_bytes=ikc_extra_bytes,
                        bf16_out_acc=True,
                    )
                    use_ikc_bf16_eff = req_bf16_r1 <= vmem_limit
            use_hbm_out = _resolve_sparse_row_hbm_out(
                m_p_pad,
                max_chunks,
                in_kernel_chunks=True,
                extra_vmem_bytes=ikc_extra_bytes,
                bf16_out_acc=use_ikc_bf16_eff,
            )
            out_mem = pltpu.HBM if use_hbm_out else pltpu.VMEM
            ikc_out_acc_shape_r1 = (8, 128) if use_ikc_bf16_eff else (m, h)
            extra_scratch = (
                [pltpu.SemaphoreType.DMA((1,))] if use_hbm_out else []
            )
            x_p_pad = jnp.pad(x_pad, ((0, m_p_pad - m), (0, 0)))
            ikc_kernel = functools.partial(
                _ergo_sparse_row_vmem_moe_ikc_kernel,
                experts=experts,
                m=m,
                m_p_pad=m_p_pad,
                m_tile=m_tile,
                h=h,
                inter=inter,
                ib=ib,
                tk=tk,
                tn2=tn2,
                eps=float(eps),
                use_stride0_bcast=use_stride0_bcast,
                subtile=subtile,
                hbm_out=use_hbm_out,
                bf16_out_acc=use_ikc_bf16_eff,
            )
            out_pad_sp = pl.pallas_call(
                ikc_kernel,
                out_shape=jax.ShapeDtypeStruct((m, h), jnp.bfloat16),
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=1,
                    in_specs=[
                        pl.BlockSpec(memory_space=pltpu.VMEM),
                        pl.BlockSpec(memory_space=pltpu.VMEM),
                        pl.BlockSpec(memory_space=pltpu.VMEM),
                        pl.BlockSpec(memory_space=pltpu.VMEM),
                        pl.BlockSpec(memory_space=pltpu.HBM),
                        pl.BlockSpec(memory_space=pltpu.HBM),
                        pl.BlockSpec(memory_space=pltpu.HBM),
                        pl.BlockSpec(memory_space=pltpu.HBM),
                    ],
                    out_specs=pl.BlockSpec(memory_space=out_mem),
                    scratch_shapes=[
                        pltpu.VMEM((2, h, ib), w1.dtype),
                        pltpu.VMEM(s1_buf_shape, scale_dtype),
                        pltpu.VMEM((2, ib, h), w2.dtype),
                        pltpu.VMEM(ikc_s2_shape, scale_dtype),
                        pltpu.VMEM((m_tile, h), jnp.bfloat16),
                        pltpu.VMEM((m_tile, h), jnp.float32),
                        pltpu.VMEM(ikc_out_acc_shape_r1, jnp.float32),
                        pltpu.VMEM(s_scr_shape, jnp.uint32),
                        pltpu.SemaphoreType.DMA((2, 4)),
                        pltpu.SMEM((max_chunks,), jnp.int32),
                        pltpu.SMEM((max_chunks,), jnp.int32),
                        *extra_scratch,
                    ],
                ),
                compiler_params=compiler_params,
                interpret=interpret,
                name=(
                    f"{name_tag}_ikc"
                    + zs_tag
                    + ("_bf16o" if use_ikc_bf16_eff else "")
                    + ("_hbm" if use_hbm_out else "")
                ),
            )(
                e_cnt,
                x_p_pad,
                coeff_pad_sp,
                norm_scale_2d,
                pos_pad,
                w1,
                s1_in,
                w2,
                s2_in,
            )
            return out_pad_sp[:num_tokens]

        x_p_pad = jnp.pad(x_pad, ((0, m_p_pad - m), (0, 0)))
        assert coeff_active is not None
        chunk_e, chunk_p, num_chunks = _build_sparse_vmem_chunks(
            coeff_active, local_ids.shape[1], m_pad=m, m_tile=m_tile
        )
        chunk_p_pad = jnp.pad(
            chunk_p, ((0, 0), (0, 0), (0, m_p_pad - m))
        )
        use_hbm_out = _resolve_sparse_row_hbm_out(m_p_pad, int(chunk_e.shape[0]))
        kernel_fn = (
            _ergo_sparse_row_vmem_moe_hbm_kernel
            if use_hbm_out
            else _ergo_sparse_row_vmem_moe_kernel
        )
        p_mem = pltpu.HBM if use_hbm_out else pltpu.VMEM
        out_mem = pltpu.HBM if use_hbm_out else pltpu.VMEM
        extra_scratch = (
            [
                pltpu.VMEM((m_tile, m_p_pad), jnp.bfloat16),
                pltpu.SemaphoreType.DMA((1,)),
            ]
            if use_hbm_out
            else []
        )
        out_pad_sp = pl.pallas_call(
            functools.partial(
                kernel_fn,
                m=m,
                m_tile=m_tile,
                h=h,
                inter=inter,
                ib=ib,
                tk=tk,
                tn2=tn2,
                eps=float(eps),
                use_stride0_bcast=use_stride0_bcast,
                subtile=subtile,
            ),
            out_shape=jax.ShapeDtypeStruct((m, h), jnp.bfloat16),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=2,
                in_specs=[
                    pl.BlockSpec(memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=p_mem),
                    pl.BlockSpec(memory_space=pltpu.HBM),
                    pl.BlockSpec(memory_space=pltpu.HBM),
                    pl.BlockSpec(memory_space=pltpu.HBM),
                    pl.BlockSpec(memory_space=pltpu.HBM),
                ],
                out_specs=pl.BlockSpec(memory_space=out_mem),
                scratch_shapes=[
                    pltpu.VMEM((2, h, ib), w1.dtype),
                    pltpu.VMEM(s1_buf_shape, scale_dtype),
                    pltpu.VMEM((2, ib, h), w2.dtype),
                    pltpu.VMEM(s2_buf_shape, scale_dtype),
                    pltpu.VMEM((m_tile, h), jnp.bfloat16),
                    pltpu.VMEM((m_tile, h), jnp.float32),
                    pltpu.VMEM((m, h), jnp.float32),
                    pltpu.VMEM(s_scr_shape, jnp.uint32),
                    pltpu.SemaphoreType.DMA((2, 4)),
                    *extra_scratch,
                ],
            ),
            compiler_params=compiler_params,
            interpret=interpret,
            name=f"{name_tag}_hbm" if use_hbm_out else name_tag,
        )(
            chunk_e,
            num_chunks,
            x_p_pad,
            coeff_pad_sp,
            norm_scale_2d,
            chunk_p_pad,
            w1,
            s1_in,
            w2,
            s2_in,
        )
        return out_pad_sp[:num_tokens]

    if ep_num_replicas > 1:
        assert my_ep_rank is not None
        assert experts % ep_num_replicas == 0
        n_prim = experts // ep_num_replicas
        e_tot = n_prim * ep_size
        owners = build_ergo_replica_owners(e_tot, ep_size, ep_num_replicas)
        owners_inv = build_ergo_replica_owners_inv(e_tot, ep_size, ep_num_replicas)
        owners_flat = jnp.asarray(
            [owners[e][k] for e in range(e_tot) for k in range(ep_num_replicas)],
            dtype=jnp.int32,
        )
        owners_inv_arr = jnp.asarray(owners_inv, dtype=jnp.int32)
        rank_scalar = my_ep_rank.reshape(()).astype(jnp.int32)
        rank_1d = rank_scalar[None]
        my_expert_ids = owners_inv_arr[rank_scalar]

        use_fused_rp_r2 = bool(
            use_sparse_row
            and _ergo_sparse_row_in_kernel_chunks()
            and vmem_moe_fused_route_prep_enabled()
            and supports_vmem_moe_fused_route_prep(
                num_tokens,
                int(local_ids.shape[1]),
                experts,
                e_tot,
                m_tile,
                compute_global=True,
            )
        )
        if use_fused_rp_r2:
            m_p_pad = max(128, -(-m // 128) * 128)
            coeff_pad_sp, e_cnt, pos_pad, global_active = fused_vmem_moe_route_prep(
                local_ids,
                topk_weights,
                my_expert_ids,
                num_tokens=num_tokens,
                m=m,
                m_p_pad=m_p_pad,
                experts=experts,
                e_pad=e_pad,
                e_tot=e_tot,
                m_tile=m_tile,
                chunk_balance=_ergo_r2_vmem_chunk_balance(),
                compute_global=True,
                interpret=interpret,
            )
            assert global_active is not None
            max_chunks = max(
                1,
                min(
                    experts * ((num_tokens + m_tile - 1) // m_tile),
                    experts + (num_tokens * min(local_ids.shape[1], experts)) // m_tile,
                ),
            )
            coeff = None
        else:
            valid = (local_ids >= 0) & (local_ids < e_tot) & (topk_weights != 0)
            safe_ids = jnp.where(valid, local_ids, 0)
            safe_w = jnp.where(valid, topk_weights.astype(jnp.float32), 0.0)
            match = valid[:, :, None] & (
                safe_ids[:, :, None] == my_expert_ids[None, None, :]
            )
            coeff = jnp.sum(jnp.where(match, safe_w[:, :, None], 0.0), axis=1)
            if use_sparse_row and _ergo_r2_vmem_chunk_balance():
                global_cnt = jnp.sum(
                    (
                        valid[:, :, None]
                        & (
                            safe_ids[:, :, None]
                            == jnp.arange(e_tot, dtype=jnp.int32)[None, None, :]
                        )
                    ).astype(jnp.int32),
                    axis=(0, 1),
                )
                global_active = (global_cnt + m_tile - 1) // m_tile
            else:
                global_active = jnp.any(
                    valid[:, :, None]
                    & (
                        safe_ids[:, :, None]
                        == jnp.arange(e_tot, dtype=jnp.int32)[None, None, :]
                    ),
                    axis=(0, 1),
                ).astype(jnp.int32)
        if use_sparse_row:
            if not use_fused_rp_r2:
                assert coeff is not None
                m_p_pad = max(128, -(-m // 128) * 128)
                coeff_pad_sp = jnp.pad(
                    coeff, ((0, m - num_tokens), (0, e_pad - experts))
                )
            if _ergo_sparse_row_in_kernel_chunks():
                if not use_fused_rp_r2:
                    assert coeff is not None
                    e_cnt, pos_pad, max_chunks = _build_sparse_vmem_pos_table(
                        coeff, local_ids.shape[1], m_p_pad=m_p_pad, m_tile=m_tile
                    )
                use_ikc_bf16_eff = False
                if want_ikc_bf16_out_acc:
                    if vmem_limit is None:
                        use_ikc_bf16_eff = True
                    else:
                        req_bf16_r2, _ = _estimate_sparse_row_vmem_req(
                            m_p_pad,
                            max_chunks,
                            in_kernel_chunks=True,
                            extra_vmem_bytes=ikc_extra_bytes,
                            bf16_out_acc=True,
                        )
                        use_ikc_bf16_eff = req_bf16_r2 <= vmem_limit
                use_hbm_out = _resolve_sparse_row_hbm_out(
                    m_p_pad,
                    max_chunks,
                    in_kernel_chunks=True,
                    extra_vmem_bytes=ikc_extra_bytes,
                    bf16_out_acc=use_ikc_bf16_eff,
                )
                out_mem = pltpu.HBM if use_hbm_out else pltpu.VMEM
                ikc_out_acc_shape_r2 = (8, 128) if use_ikc_bf16_eff else (m, h)
                rep_extra_scratch = (
                    [pltpu.SemaphoreType.DMA((1,))] if use_hbm_out else []
                )
                x_p_pad = jnp.pad(x_pad, ((0, m_p_pad - m), (0, 0)))
                rep_ikc_kernel = functools.partial(
                    _ergo_replicated_sparse_row_vmem_moe_ikc_kernel,
                    m=m,
                    m_p_pad=m_p_pad,
                    m_tile=m_tile,
                    h=h,
                    inter=inter,
                    ib=ib,
                    tk=tk,
                    tn2=tn2,
                    eps=float(eps),
                    ep_size=ep_size,
                    n_prim=n_prim,
                    r_cnt=ep_num_replicas,
                    use_stride0_bcast=use_stride0_bcast,
                    subtile=subtile,
                    hbm_out=use_hbm_out,
                    bf16_out_acc=use_ikc_bf16_eff,
                )
                out_pad_sp = pl.pallas_call(
                    rep_ikc_kernel,
                    out_shape=jax.ShapeDtypeStruct((m, h), jnp.bfloat16),
                    grid_spec=pltpu.PrefetchScalarGridSpec(
                        num_scalar_prefetch=4,
                        in_specs=[
                            pl.BlockSpec(memory_space=pltpu.VMEM),
                            pl.BlockSpec(memory_space=pltpu.VMEM),
                            pl.BlockSpec(memory_space=pltpu.VMEM),
                            pl.BlockSpec(memory_space=pltpu.VMEM),
                            pl.BlockSpec(memory_space=pltpu.HBM),
                            pl.BlockSpec(memory_space=pltpu.HBM),
                            pl.BlockSpec(memory_space=pltpu.HBM),
                            pl.BlockSpec(memory_space=pltpu.HBM),
                        ],
                        out_specs=pl.BlockSpec(memory_space=out_mem),
                        scratch_shapes=[
                            pltpu.VMEM((2, h, ib), w1.dtype),
                            pltpu.VMEM(s1_buf_shape, scale_dtype),
                            pltpu.VMEM((2, ib, h), w2.dtype),
                            pltpu.VMEM(ikc_s2_shape, scale_dtype),
                            pltpu.VMEM((m_tile, h), jnp.bfloat16),
                            pltpu.VMEM((m_tile, h), jnp.float32),
                            pltpu.VMEM(ikc_out_acc_shape_r2, jnp.float32),
                            pltpu.VMEM(s_scr_shape, jnp.uint32),
                            pltpu.SemaphoreType.DMA((2, 4)),
                            pltpu.SMEM((ep_size,), jnp.int32),
                            pltpu.SMEM((e_tot,), jnp.int32),
                            pltpu.SMEM((e_tot,), jnp.int32),
                            pltpu.SMEM((experts,), jnp.int32),
                            pltpu.SMEM((max_chunks,), jnp.int32),
                            pltpu.SMEM((max_chunks,), jnp.int32),
                            *rep_extra_scratch,
                        ],
                    ),
                    compiler_params=compiler_params,
                    interpret=interpret,
                    name=(
                        f"ergo_rep_sparse_vmem_moe_r{ep_num_replicas}_ep{ep_size}"
                        f"_e{experts}_h{h}_i{inter}_mt{m_tile}{mode_tag}_ikc"
                        + zs_tag
                        + ("_bf16o" if use_ikc_bf16_eff else "")
                        + ("_hbm" if use_hbm_out else "")
                    ),
                )(
                    e_cnt,
                    global_active,
                    owners_flat,
                    rank_1d,
                    x_p_pad,
                    coeff_pad_sp,
                    norm_scale_2d,
                    pos_pad,
                    w1,
                    s1_in,
                    w2,
                    s2_in,
                )
                return out_pad_sp[:num_tokens]
            x_p_pad = jnp.pad(x_pad, ((0, m_p_pad - m), (0, 0)))
            assert coeff is not None
            chunk_e, chunk_p, num_chunks = _build_sparse_vmem_chunks(
                coeff, local_ids.shape[1], m_pad=m, m_tile=m_tile
            )
            max_chunks = chunk_e.shape[0]
            chunk_p_pad = jnp.pad(
                chunk_p, ((0, 0), (0, 0), (0, m_p_pad - m))
            )
            use_hbm_out = _resolve_sparse_row_hbm_out(m_p_pad, int(max_chunks))
            p_mem = pltpu.HBM if use_hbm_out else pltpu.VMEM
            out_mem = pltpu.HBM if use_hbm_out else pltpu.VMEM
            rep_extra_scratch = (
                [
                    pltpu.VMEM((m_tile, m_p_pad), jnp.bfloat16),
                    pltpu.SemaphoreType.DMA((1,)),
                ]
                if use_hbm_out
                else []
            )
            out_pad_sp = pl.pallas_call(
                functools.partial(
                    _ergo_replicated_sparse_row_vmem_moe_kernel,
                    m=m,
                    m_tile=m_tile,
                    h=h,
                    inter=inter,
                    ib=ib,
                    tk=tk,
                    tn2=tn2,
                    eps=float(eps),
                    ep_size=ep_size,
                    n_prim=n_prim,
                    r_cnt=ep_num_replicas,
                    use_stride0_bcast=use_stride0_bcast,
                    subtile=subtile,
                    hbm_out=use_hbm_out,
                ),
                out_shape=jax.ShapeDtypeStruct((m, h), jnp.bfloat16),
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=5,
                    in_specs=[
                        pl.BlockSpec(memory_space=pltpu.VMEM),
                        pl.BlockSpec(memory_space=pltpu.VMEM),
                        pl.BlockSpec(memory_space=pltpu.VMEM),
                        pl.BlockSpec(memory_space=p_mem),
                        pl.BlockSpec(memory_space=pltpu.HBM),
                        pl.BlockSpec(memory_space=pltpu.HBM),
                        pl.BlockSpec(memory_space=pltpu.HBM),
                        pl.BlockSpec(memory_space=pltpu.HBM),
                    ],
                    out_specs=pl.BlockSpec(memory_space=out_mem),
                    scratch_shapes=[
                        pltpu.VMEM((2, h, ib), w1.dtype),
                        pltpu.VMEM(s1_buf_shape, scale_dtype),
                        pltpu.VMEM((2, ib, h), w2.dtype),
                        pltpu.VMEM(s2_buf_shape, scale_dtype),
                        pltpu.VMEM((m_tile, h), jnp.bfloat16),
                        pltpu.VMEM((m_tile, h), jnp.float32),
                        pltpu.VMEM((m, h), jnp.float32),
                        pltpu.VMEM(s_scr_shape, jnp.uint32),
                        pltpu.SemaphoreType.DMA((2, 4)),
                        pltpu.SMEM((ep_size,), jnp.int32),
                        pltpu.SMEM((e_tot,), jnp.int32),
                        pltpu.SMEM((e_tot,), jnp.int32),
                        pltpu.SMEM((experts,), jnp.int32),
                        pltpu.SMEM((max_chunks,), jnp.int32),
                        *rep_extra_scratch,
                    ],
                ),
                compiler_params=compiler_params,
                interpret=interpret,
                name=(
                    f"ergo_rep_sparse_vmem_moe_r{ep_num_replicas}_ep{ep_size}"
                    f"_e{experts}_h{h}_i{inter}_mt{m_tile}{mode_tag}"
                    + ("_hbm" if use_hbm_out else "")
                ),
            )(
                chunk_e,
                num_chunks,
                global_active,
                owners_flat,
                rank_1d,
                x_p_pad,
                coeff_pad_sp,
                norm_scale_2d,
                chunk_p_pad,
                w1,
                s1_in,
                w2,
                s2_in,
            )
            return out_pad_sp[:num_tokens]
        assert coeff is not None
        coeff_pad = jnp.pad(coeff, ((0, m - num_tokens), (0, e_pad - experts)))
        out_pad = pl.pallas_call(
            functools.partial(
                _ergo_replicated_vmem_moe_kernel,
                m=m,
                h=h,
                inter=inter,
                ib=ib,
                tk=tk,
                tn2=tn2,
                eps=float(eps),
                ep_size=ep_size,
                n_prim=n_prim,
                r_cnt=ep_num_replicas,
                use_stride0_bcast=use_stride0_bcast,
                subtile=subtile,
            ),
            out_shape=jax.ShapeDtypeStruct((m, h), jnp.bfloat16),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=3,
                in_specs=base_in_specs,
                out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
                scratch_shapes=[
                    *base_scratch,
                    pltpu.SMEM((ep_size,), jnp.int32),
                    pltpu.SMEM((e_tot,), jnp.int32),
                    pltpu.SMEM((e_tot,), jnp.int32),
                ],
            ),
            compiler_params=compiler_params,
            interpret=interpret,
            name=(
                f"ergo_rep_vmem_moe_r{ep_num_replicas}_ep{ep_size}"
                f"_e{experts}_h{h}_i{inter}{mode_tag}"
            ),
        )(
            global_active,
            owners_flat,
            rank_1d,
            x_pad,
            coeff_pad,
            norm_scale_2d,
            w1,
            s1_in,
            w2,
            s2_in,
        )
        return out_pad[:num_tokens]

    if (
        use_sparse_row
        and _ergo_sparse_row_in_kernel_chunks()
        and vmem_moe_fused_route_prep_enabled()
        and supports_vmem_moe_fused_route_prep(
            num_tokens,
            int(local_ids.shape[1]),
            experts,
            experts,
            m_tile,
            compute_global=False,
        )
    ):
        m_p_pad_r1 = max(128, -(-m // 128) * 128)
        coeff_pad_r1, e_cnt_r1, pos_pad_r1, _ = fused_vmem_moe_route_prep(
            local_ids,
            topk_weights,
            jnp.arange(experts, dtype=jnp.int32),
            num_tokens=num_tokens,
            m=m,
            m_p_pad=m_p_pad_r1,
            experts=experts,
            e_pad=e_pad,
            e_tot=experts,
            m_tile=m_tile,
            chunk_balance=False,
            compute_global=False,
            interpret=interpret,
        )
        return _call_sparse_row(
            None,
            f"ergo_sparse_vmem_moe_e{experts}_h{h}_i{inter}_mt{m_tile}{mode_tag}",
            prepped_route=(coeff_pad_r1, e_cnt_r1, pos_pad_r1),
        )

    valid = (local_ids >= 0) & (local_ids < experts) & (topk_weights != 0)
    safe_ids = jnp.where(valid, local_ids, 0)
    safe_w = jnp.where(valid, topk_weights.astype(jnp.float32), 0.0)
    onehot = jax.nn.one_hot(safe_ids, experts, dtype=jnp.float32)
    coeff = (onehot * safe_w[..., None]).sum(axis=1)  # [num_tokens, experts]
    if use_sparse_row:
        return _call_sparse_row(
            coeff,
            f"ergo_sparse_vmem_moe_e{experts}_h{h}_i{inter}_mt{m_tile}{mode_tag}",
        )
    active = jnp.any(
        valid[:, :, None]
        & (safe_ids[:, :, None] == jnp.arange(experts, dtype=jnp.int32)[None, None, :]),
        axis=(0, 1),
    ).astype(jnp.int32)
    coeff_pad = jnp.pad(coeff, ((0, m - num_tokens), (0, e_pad - experts)))

    out_pad = pl.pallas_call(
        functools.partial(
            _ergo_small_batch_vmem_moe_kernel,
            m=m,
            h=h,
            inter=inter,
            experts=experts,
            ib=ib,
            tk=tk,
            tn2=tn2,
            eps=float(eps),
            use_stride0_bcast=use_stride0_bcast,
            subtile=subtile,
        ),
        out_shape=jax.ShapeDtypeStruct((m, h), jnp.bfloat16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=base_in_specs,
            out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
            scratch_shapes=base_scratch,
        ),
        compiler_params=compiler_params,
        interpret=interpret,
        name=f"ergo_small_batch_vmem_moe_e{experts}_h{h}_i{inter}{mode_tag}",
    )(active, x_pad, coeff_pad, norm_scale_2d, w1, s1_in, w2, s2_in)
    return out_pad[:num_tokens]


def _ergo_sp_overlap_post_gmm_barrier() -> bool:
    """Return True unless ``ERGO_SP_OVERLAP_SHARED_GATHER=pre_gmm`` skips Barrier 2.

    When ``ERGO_SP_SHARED_ASYNC_RS=bf16`` offloads shared-expert reduce-scatter
    to SparseCore, Barrier 1 (before ``gmm1``) forces ``shared_up + shared_down``
    to run in parallel with SparseCore ``ragged_gather_v2``, while skipping
    Barrier 2 lets SparseCore ``reduce-scatter`` launch immediately at ``gmm1``
    start and hide 100% behind ``gmm1 + gmm2`` instead of stalling after
    ``gmm2`` alongside ``ragged_gather_reduce_v3``.
    """
    raw = os.environ.get("ERGO_SP_OVERLAP_SHARED_GATHER", "0").strip().lower()
    return raw not in ("pre_gmm", "pre-gmm", "b1", "barrier1")


def moe_gmm(
    x: jax.Array,
    w1: jax.Array,
    w1_scale: jax.Array | None,
    w1_bias: jax.Array | None,
    w2: jax.Array,
    w2_scale: jax.Array | None,
    w2_bias: jax.Array | None,
    group_sizes: jax.Array,
    argsort_revert_indices: jax.Array | None,
    topk_weights_flat: jax.Array | None,
    valid_mask_flat: jax.Array | None,
    token_indices_sorted: jax.Array,
    *,
    activation: str,
    num_tokens: int,
    topk: int,
    use_ep: bool,
    use_sparse_core: bool,
    onehot_moe_permute_threshold: int = 0,
    rhs_quant_dtype: jnp.dtype | None = None,
    expert_output_norm_scale: jax.Array | None = None,
    expert_output_norm_eps: float = 1e-12,
    expected_m: int | None = None,
    overlap_tensor: jax.Array | None = None,
    return_sorted: bool = False,
    lhs_scale: jax.Array | None = None,
    split_output_halves: bool = False,
    precomputed_routes: tuple[jax.Array, jax.Array, jax.Array] | None = None,
    force_post_gmm_barrier: bool = False,
    return_rgr_state: bool = False,
) -> (
    jax.Array
    | tuple[jax.Array, jax.Array]
    | tuple[jax.Array, jax.Array, jax.Array]
    | tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]
):
    """Run grouped GEMM for routed tokens and reduce back to tokens.

    The valid-mask gating below is a no-op for non-EP runs without
    padded-token skipping (mask is all True); with skipping it also zeroes
    the contributions of the dropped padded routes. It keeps the single code
    path uniform for both EP and non-EP.
    EP uses SparseCore ragged_gather + ragged_gather_reduce for token movement.
    """
    group_offset = jnp.array([0], dtype=jnp.int32)
    out_dtype = jnp.bfloat16 if lhs_scale is not None else x.dtype
    packing_factor = get_packing_factor(w2.dtype, rhs_quant_dtype)

    if activation == "relu2_no_mul":
        gmm1_res = gmm_wrapper(
            x,
            w1,
            w1_scale,
            w1_bias,
            group_sizes,
            group_offset,
            zero_initialize=False,
            fuse_act="relu2_no_mul",
            preferred_element_type=out_dtype,
            rhs_quant_dtype=rhs_quant_dtype,
            expected_m=expected_m,
            lhs_scale=lhs_scale,
        )
    else:
        gmm1_res = gmm_wrapper(
            x,
            w1,
            w1_scale,
            w1_bias,
            group_sizes,
            group_offset,
            zero_initialize=False,
            fuse_act=activation,
            preferred_element_type=out_dtype if lhs_scale is not None else None,
            rhs_quant_dtype=rhs_quant_dtype,
            expected_m=expected_m,
            lhs_scale=lhs_scale,
        )
    gmm1_res = gmm1_res[:, : w2.shape[1] * packing_factor]

    topk_weights = (
        topk_weights_flat.reshape((num_tokens, topk))
        if topk_weights_flat is not None
        else None
    )
    valid_mask = (
        valid_mask_flat.reshape((num_tokens, topk))
        if valid_mask_flat is not None
        else None
    )
    topk_weights_dtype = (
        precomputed_routes[1].dtype
        if precomputed_routes is not None
        else topk_weights_flat.dtype
    )

    fold_gmm2_rms = _can_use_folded_gmm_rms_norm(
        w2,
        expert_output_norm_scale,
        return_sorted=return_sorted,
        topk_weights_dtype=topk_weights_dtype,
    )
    logical_hidden_size = int(w2.shape[-1])
    rstd_sorted: jax.Array | None = None
    if fold_gmm2_rms:
        assert expert_output_norm_scale is not None
        gmm2_res, row_sum_sq = gmm_wrapper_with_row_sum_sq(
            gmm1_res,
            w2,
            w2_scale,
            w2_bias,
            group_sizes,
            group_offset,
            zero_initialize=False,
            preferred_element_type=out_dtype,
            rhs_quant_dtype=rhs_quant_dtype,
            expected_m=expected_m,
            out_rms_norm_scale=expert_output_norm_scale.astype(jnp.float32)[
                :, None, :
            ],
        )
        inv_h = jnp.float32(1.0 / float(logical_hidden_size))
        valid_sorted = jnp.arange(
            gmm2_res.shape[0], dtype=jnp.int32
        ) < group_sizes.sum(dtype=jnp.int32)
        safe_sum_sq = jnp.where(
            valid_sorted, row_sum_sq.astype(jnp.float32), jnp.float32(0.0)
        )
        rstd_sorted = lax.rsqrt(
            safe_sum_sq * inv_h + jnp.float32(expert_output_norm_eps)
        )
    else:
        gmm2_res = gmm_wrapper(
            gmm1_res,
            w2,
            w2_scale,
            w2_bias,
            group_sizes,
            group_offset,
            zero_initialize=False,
            preferred_element_type=out_dtype,
            rhs_quant_dtype=rhs_quant_dtype,
            expected_m=expected_m,
        )
        if expert_output_norm_scale is not None:
            gmm2_res = expert_major_rms_norm(
                gmm2_res,
                expert_output_norm_scale,
                group_sizes,
                expert_output_norm_eps,
            )
    if return_sorted:
        # Invert `argsort_revert_indices` (flat_route -> sorted_pos) into
        # `route_ids` (sorted_pos -> flat_route = tok * topk + k) for direct-write
        # EP combine, skipping SparseCore ragged_gather_reduce completely.
        route_ids = (
            jnp.zeros_like(argsort_revert_indices)
            .at[argsort_revert_indices]
            .set(
                jnp.arange(argsort_revert_indices.shape[0], dtype=jnp.int32),
                unique_indices=True,
            )
        )
        local_count = group_sizes.sum(dtype=jnp.int32)[None]
        return gmm2_res, route_ids, local_count
    if overlap_tensor is not None and (
        force_post_gmm_barrier or _ergo_sp_overlap_post_gmm_barrier()
    ):
        # Barrier 2 (P-M2): hold the consumer of overlap_tensor (e.g.
        # hier_rs(shared_partial)) until gmm2 + expert_major_rms_norm complete,
        # launching it concurrently with SparseCore ragged_gather_reduce.
        if rstd_sorted is not None:
            gmm2_res, rstd_sorted, overlap_tensor = lax.optimization_barrier(
                (gmm2_res, rstd_sorted, overlap_tensor)
            )
        else:
            gmm2_res, overlap_tensor = lax.optimization_barrier(
                (gmm2_res, overlap_tensor)
            )
    if return_rgr_state:
        if precomputed_routes is None or rstd_sorted is None or overlap_tensor is None:
            raise ValueError(
                "return_rgr_state=True requires precomputed_routes, rstd_sorted "
                "(ERGO_GMM_FOLDED_RMS_NORM=1), and overlap_tensor"
            )
        route_meta, route_weights, route_counts = precomputed_routes
        return (
            gmm2_res,
            rstd_sorted,
            route_meta,
            route_weights,
            route_counts,
            overlap_tensor,
        )

    def _finish(
        out: jax.Array,
    ) -> jax.Array | tuple[jax.Array, jax.Array] | tuple[jax.Array, jax.Array, jax.Array]:
        if split_output_halves:
            half = out.shape[-1] // 2
            h0, h1 = out[:, :half], out[:, half:]
            return (h0, h1, overlap_tensor) if overlap_tensor is not None else (h0, h1)
        return (out, overlap_tensor) if overlap_tensor is not None else out

    def _finish_halves(
        h0: jax.Array, h1: jax.Array
    ) -> tuple[jax.Array, jax.Array] | tuple[jax.Array, jax.Array, jax.Array]:
        return (h0, h1, overlap_tensor) if overlap_tensor is not None else (h0, h1)

    def _fold_rstd_into_tc_weights(
        tw_flat: jax.Array, tw_2d: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        if rstd_sorted is None:
            return tw_flat, tw_2d
        rstd_flat = jnp.where(
            valid_mask_flat,
            rstd_sorted[argsort_revert_indices],
            jnp.float32(0.0),
        )
        tw_flat = (tw_flat.astype(jnp.float32) * rstd_flat).astype(tw_flat.dtype)
        return tw_flat, tw_flat.reshape((num_tokens, topk))

    # The destination-major kernel packs source indices into 20 bits and
    # processes 16-lane SparseCore tiles.
    use_local_ragged_combine = (
        # Local SparseCore path; route-pair metadata needs at least two routes.
        use_sparse_core
        and not use_ep
        and topk >= 2
        # TensorCore combine handles top-8 batches.
        and topk != 8
        # Honor the configured SparseCore dispatch cutoff.
        and argsort_revert_indices.size > onehot_moe_permute_threshold
        # BF16 kernel input.
        and gmm2_res.dtype == jnp.bfloat16
        # Packed source-index capacity.
        and gmm2_res.shape[0] <= 1 << 20
    )
    if use_local_ragged_combine:
        try:
            tpu_info = pltpu.get_tpu_info()
        except ValueError:
            # get_tpu_info raises for unsupported device kinds (e.g. CPU hosts).
            tpu_info = None
        sc_info = get_sparse_core_info(tpu_info)
        # Lane-aligned width, 16-lane SparseCore, and v3's own cutoff (two
        # BF16 buffers use at least 60% of VMEM).
        if (
            sc_info is not None
            and sc_info.num_lanes == 16
            and gmm2_res.shape[-1] % tpu_info.num_lanes == 0
            and gmm2_res.size * 4 >= tpu_info.vmem_capacity_bytes * 0.6
        ):
            # The kernel pads destination tokens to one token block per
            # SparseCore row partition: require at least one full block and
            # padding of at most half the batch.
            alignment = token_block_alignment(gmm2_res.shape[-1], tpu_info)
            padded_tokens = -(-num_tokens // alignment) * alignment
            if num_tokens >= alignment and padded_tokens * 2 <= num_tokens * 3:
                if split_output_halves and gmm2_res.shape[-1] % 2 == 0:
                    h0, h1 = ragged_gather_reduce_v3_halves(
                        gmm2_res,
                        argsort_revert_indices,
                        topk_weights_flat,
                        valid_mask_flat,
                        reduce_group_size=topk,
                        source_scales=rstd_sorted,
                    )
                    return _finish_halves(h0.astype(out_dtype), h1.astype(out_dtype))
                return _finish(
                    ragged_gather_reduce_v3(
                        gmm2_res,
                        argsort_revert_indices,
                        topk_weights_flat,
                        valid_mask_flat,
                        reduce_group_size=topk,
                        source_scales=rstd_sorted,
                    ).astype(out_dtype)
                )
    if use_ep and use_sparse_core:
        if (
            precomputed_routes is None
            and argsort_revert_indices is not None
            and argsort_revert_indices.size <= onehot_moe_permute_threshold
        ):
            topk_weights_flat, topk_weights = _fold_rstd_into_tc_weights(
                topk_weights_flat, topk_weights
            )
            # Use onehot + matmul for unpermutation, which can be faster
            # for small batch size.
            # `argsort_revert_indices` is the inverse of the sort, so scattering
            # through it is the gather by the (unmaterialised) forward one.
            topk_weights_sorted = (
                jnp.zeros_like(topk_weights_flat)
                .at[argsort_revert_indices]
                .set(topk_weights_flat)
            )
            valid_count = group_sizes.sum(dtype=jnp.int32)[None]
            if (
                envs.TPU_MOE_OWNER_OUTPUT_MODE.lower() == "on"
                and can_use_blockwise_onehot_unpermute(
                    gmm2_res,
                    token_indices_sorted,
                    topk_weights_sorted,
                    valid_count,
                    num_tokens=num_tokens,
                )
            ):
                logger.info_once(
                    "Selected owner_output blockwise one-hot unpermute: "
                    "routes=%d hidden=%d tokens=%d",
                    gmm2_res.shape[0],
                    gmm2_res.shape[1],
                    num_tokens,
                )
                return _finish(
                    blockwise_onehot_unpermute(
                        gmm2_res,
                        token_indices_sorted,
                        topk_weights_sorted,
                        valid_count,
                        num_tokens=num_tokens,
                    ).astype(out_dtype)
                )
            # Rows past the computed prefix (non-local experts under EP,
            # skipped padded tokens) are never written by the GMM; zero them
            # so stale NaNs cannot spread through the matmul (0 * NaN == NaN).
            computed = jnp.arange(gmm2_res.shape[0], dtype=jnp.int32) < group_sizes.sum(
                dtype=jnp.int32
            )
            gmm2_res = jnp.where(computed[:, None], gmm2_res, 0)
            revert_indices = argsort_revert_indices.reshape(num_tokens, topk)
            onehot = jax.nn.one_hot(
                revert_indices, argsort_revert_indices.size, dtype=gmm2_res.dtype
            )
            combine = (onehot * topk_weights[..., None] * valid_mask[..., None]).sum(
                axis=1
            )
            return _finish((combine @ gmm2_res).astype(out_dtype))
        if ragged_gather_reduce is ragged_gather_reduce_v3:
            if split_output_halves and logical_hidden_size % 2 == 0:
                h0, h1 = ragged_gather_reduce_v3_halves(
                    gmm2_res,
                    argsort_revert_indices,
                    topk_weights_flat,
                    valid_mask_flat,
                    reduce_group_size=topk,
                    source_scales=rstd_sorted,
                    precomputed_routes=precomputed_routes,
                    precomputed_num_tokens=num_tokens if precomputed_routes is not None else None,
                )
                return _finish_halves(h0.astype(out_dtype), h1.astype(out_dtype))
            return _finish(
                ragged_gather_reduce_v3(
                    gmm2_res,
                    argsort_revert_indices,
                    topk_weights_flat,
                    valid_mask_flat,
                    reduce_group_size=topk,
                    source_scales=rstd_sorted,
                    precomputed_routes=precomputed_routes,
                    precomputed_num_tokens=num_tokens if precomputed_routes is not None else None,
                ).astype(out_dtype)
            )
        topk_weights_flat, topk_weights = _fold_rstd_into_tc_weights(
            topk_weights_flat, topk_weights
        )
        return _finish(
            ragged_gather_reduce(
                gmm2_res,
                argsort_revert_indices,
                topk_weights_flat,
                valid_mask_flat,
                reduce_group_size=topk,
            ).astype(out_dtype)
        )

    topk_weights_flat, topk_weights = _fold_rstd_into_tc_weights(
        topk_weights_flat, topk_weights
    )
    token_hidden = gmm2_res[argsort_revert_indices]
    token_topk_hidden = token_hidden.reshape((num_tokens, topk, gmm2_res.shape[-1]))
    token_topk_hidden = token_topk_hidden * jnp.expand_dims(topk_weights, axis=-1)
    token_topk_hidden = jnp.where(valid_mask[:, :, None], token_topk_hidden, 0)
    # FP32 top-k weights can promote BF16 outputs; keep the custom-op dtype.
    return _finish(token_topk_hidden.sum(axis=1).astype(out_dtype))


def moe_gmm_rows(
    x: jax.Array,
    w1: jax.Array,
    w1_scale: jax.Array | None,
    w1_bias: jax.Array | None,
    w2: jax.Array,
    w2_scale: jax.Array | None,
    w2_bias: jax.Array | None,
    group_sizes: jax.Array,
    argsort_revert_indices: jax.Array,
    valid_mask_flat: jax.Array,
    *,
    activation: str,
    num_tokens: int,
    topk: int,
    rhs_quant_dtype: jnp.dtype | None = None,
) -> jax.Array:
    """Run grouped GEMM and return one row per token and selected expert.

    The rows are [num_tokens, topk, N] before the weighted sum, so a model can
    transform each expert's output first. The activation runs in FP32 between
    the two GEMMs, whose outputs round to the activation dtype.
    """
    if activation not in ("silu", "relu2_no_mul"):
        raise NotImplementedError(
            f"Expert rows support silu and relu2_no_mul, got {activation}"
        )
    group_offset = jnp.array([0], dtype=jnp.int32)
    gmm1_out = gmm_wrapper(
        x,
        w1,
        w1_scale,
        w1_bias,
        group_sizes,
        group_offset,
        zero_initialize=False,
        preferred_element_type=x.dtype,
        rhs_quant_dtype=rhs_quant_dtype,
    )
    if activation == "silu":
        gate, up = jnp.split(gmm1_out, 2, axis=-1)
        activated = (
            jax.nn.silu(gate.astype(jnp.float32)) * up.astype(jnp.float32)
        ).astype(x.dtype)
    else:
        activated = jnp.square(jax.nn.relu(gmm1_out.astype(jnp.float32))).astype(
            x.dtype
        )
    rows = gmm_wrapper(
        activated,
        w2,
        w2_scale,
        w2_bias,
        group_sizes,
        group_offset,
        zero_initialize=False,
        preferred_element_type=x.dtype,
        rhs_quant_dtype=rhs_quant_dtype,
    )
    rows = jnp.where(valid_mask_flat[:, None], rows[argsort_revert_indices], 0)
    return rows.reshape(num_tokens, topk, rows.shape[-1])


_FUSED_MOE_STATIC_ARGNAMES = (
    "topk",
    "activation",
    "use_ep",
    "use_sparse_core",
    "onehot_moe_permute_threshold",
    "rhs_quant_dtype",
    "skip_padded_tokens",
    "topk_weights_float32",
    "return_rows",
    "expert_output_norm_eps",
    "ep_num_replicas",
    "ep_size",
    "halfcube_ep8",
)


def _fused_moe_func_impl(
    hidden_states: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array | None,
    w2_scale: jax.Array | None,
    w1_bias: jax.Array | None,
    w2_bias: jax.Array | None,
    topk_weights: jax.Array,
    topk_ids: jax.Array,
    experts_start: jax.Array | None = None,
    row_info: jax.Array | None = None,
    expert_output_norm_scale: jax.Array | None = None,
    overlap_tensor: jax.Array | None = None,
    hidden_scale: jax.Array | None = None,
    prequant_x: tuple[jax.Array, jax.Array] | None = None,
    topk: int = 1,
    activation: str = "silu",
    use_ep: bool = False,
    use_sparse_core: bool = True,
    onehot_moe_permute_threshold: int = 0,
    rhs_quant_dtype: jnp.dtype | None = None,
    skip_padded_tokens: bool = False,
    topk_weights_float32: bool = False,
    return_rows: bool = False,
    return_sorted: bool = False,
    expert_output_norm_eps: float = 1e-12,
    ep_num_replicas: int = 1,
    ep_size: int = 1,
    split_output_halves: bool = False,
    return_early_gate: bool = False,
    halfcube_ep8: bool = False,
    return_rgr_state: bool = False,
):
    """Run MoE with precomputed expert ids and weights.

    For linear EP placement, ``experts_start`` is the first global expert id
    owned by this shard, passed as a 0-d int32 array (real traced data, not a
    Python int/compile-time constant -- every EP rank owns a different value,
    and binding it as a constant would make each rank JIT-compile a
    structurally different program under the same custom-op name, which
    desyncs the in-graph EP collectives). The kernel remaps global ids to
    local ids with an elementwise subtract and masks non-local experts.
    ``use_ep`` is a static flag enabling EP routing (identical across ranks,
    safe to bind as a compile-time constant); ``use_sparse_core`` is a static
    flag selecting the #193 SparseCore ragged gather/gather-reduce (vs the
    pre-#193 plain-JAX path).

    For packed weights, `rhs_quant_dtype` is used to specify the logical dtype of the
    weights. Currently, only INT4 logical weights packed inside INT32 or UINT32 carrier
    containers are supported. Weights must be packed along the contracting dimension
    (K-axis) in LSB-first order.

    With ``return_rows``, the result is the unweighted expert rows
    [num_tokens, topk, hidden] (see ``moe_gmm_rows``) instead of their
    weighted sum.
    """

    # Convert 3D scale [experts, blocks, N] to 4D [experts, blocks, 1, N]
    # expected by gmm_v2, except compact uint8 scales which stay 3D.
    if (
        w1_scale is not None
        and w1_scale.ndim == 3
        and w1_scale.dtype != jnp.uint8
        and not (w1_scale.dtype == jnp.float32 and w1_scale.shape[1] % 8 == 0)
    ):
        w1_scale = jnp.expand_dims(w1_scale, 2)
    if (
        w2_scale is not None
        and w2_scale.ndim == 3
        and w2_scale.dtype != jnp.uint8
        and not (w2_scale.dtype == jnp.float32 and w2_scale.shape[1] % 8 == 0)
    ):
        w2_scale = jnp.expand_dims(w2_scale, 2)

    is_colpacked_fp8 = bool(
        hidden_scale is not None and hidden_states.dtype == jnp.int32
    )
    num_tokens = hidden_states.shape[0]
    hidden_size = (
        hidden_states.shape[1] * 4 if is_colpacked_fp8 else hidden_states.shape[1]
    )

    # NVFP4 weights arrive as native float4_e2m1fn in gmm_v2's K-major layout
    # (unpacked once at load; see fused_moe.load_kmajor_fp4). gmm_v2 picks the
    # regime from the block size: block-16 -> W4A16, block >= MXU -> W4A8.
    _, padded_hidden_size, _ = w1.shape
    packing_factor = get_packing_factor(w1.dtype, rhs_quant_dtype)
    padded_hidden_size *= packing_factor

    assert topk_weights.shape == (num_tokens, topk)
    assert topk_ids.shape == (num_tokens, topk)

    # Pin topk_weights to output dtype (or float32 under
    # additional_config["tpu_moe_topk_weights_float32"]) so the EP mask, GMM
    # reduce, and `where` propagate appropriately.
    out_dtype = jnp.bfloat16 if hidden_scale is not None else hidden_states.dtype
    topk_weights = topk_weights.astype(
        jnp.float32 if topk_weights_float32 else out_dtype
    )

    if (
        hidden_scale is None
        and use_ep
        and use_sparse_core
        and num_tokens * topk <= onehot_moe_permute_threshold
    ):
        # The one-hot permute and unpermute are matmuls across all tokens, and
        # 0 * NaN == NaN: one token with a non-finite hidden state or routing
        # weight would turn every token's output into NaN. Zero those values
        # so the damage stays with that token.
        hidden_states = jnp.where(jnp.isfinite(hidden_states), hidden_states, 0)
        topk_weights = jnp.where(jnp.isfinite(topk_weights), topk_weights, 0)

    use_split_in_moe = bool(
        split_output_halves
        and hidden_size == padded_hidden_size
        and hidden_size % 2 == 0
    )
    combine_out_h = padded_hidden_size // 2 if use_split_in_moe else padded_hidden_size
    gmm_out_dtype = jnp.bfloat16 if hidden_scale is not None else hidden_states.dtype

    def _can_use_fused_sc_route(
        local_e: int, e_tot_hint: int | None = None
    ) -> tuple[bool, int]:
        if not (
            _ergo_sp_fused_moe_route()
            and use_ep
            and use_sparse_core
            and ragged_gather_reduce is ragged_gather_reduce_v3
            and row_info is None
            and not return_rows
            and not return_sorted
            and gmm_out_dtype == jnp.bfloat16
            and num_tokens * topk > onehot_moe_permute_threshold
        ):
            return False, 0
        try:
            tpu_info = pltpu.get_tpu_info()
        except ValueError:
            return False, 0
        if combine_out_h % tpu_info.num_lanes != 0:
            return False, 0
        if num_tokens * topk * padded_hidden_size * 4 < tpu_info.vmem_capacity_bytes * 0.6:
            return False, 0
        num_col_p, num_row_p = rgr3_partition_counts(combine_out_h, tpu_info)
        col_sz = combine_out_h // num_col_p
        if combine_out_h % num_col_p != 0 or padded_hidden_size % col_sz != 0:
            return False, 0
        ok = can_use_sc_moe_route_and_compact(
            num_tokens,
            topk,
            local_e,
            num_row_p,
            e_tot=e_tot_hint,
            tpu_info=tpu_info,
        )
        return ok, num_row_p

    fused_sc_route_info: (
        tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array] | None
    ) = None

    if (
        ep_num_replicas > 1
        and use_ep
        and experts_start is not None
        and ep_size > 1
    ):
        n_prim = w1.shape[0] // ep_num_replicas
        if (
            hidden_scale is None
            and row_info is None
            and not return_rows
            and not return_sorted
            and not halfcube_ep8
            and not return_early_gate
            and expert_output_norm_scale is not None
            and num_tokens <= _ERGO_EXPERT_REPLICAS_MAX_TOKENS
            and can_use_ergo_small_batch_vmem_moe(
                hidden_states,
                w1,
                w2,
                w1_scale,
                w2_scale,
                w1_bias,
                w2_bias,
                expert_output_norm_scale,
                activation=activation,
                rhs_quant_dtype=rhs_quant_dtype,
                topk=topk,
            )
        ):
            logger.info_once(
                "Selected Ergo replicated load-balanced VMEM MoE kernel "
                "(replicas=%d, ep_size=%d, local_e=%d)",
                ep_num_replicas,
                ep_size,
                w1.shape[0],
            )
            assert w1_scale is not None and w2_scale is not None
            my_ep_rank = experts_start // jnp.int32(n_prim)
            out = ergo_small_batch_vmem_moe(
                hidden_states,
                w1,
                w2,
                w1_scale,
                w2_scale,
                topk_weights,
                topk_ids,
                expert_output_norm_scale,
                expert_output_norm_eps,
                ep_num_replicas=ep_num_replicas,
                ep_size=ep_size,
                my_ep_rank=my_ep_rank,
                prequant_x=prequant_x,
            )
            if split_output_halves:
                half = out.shape[-1] // 2
                h0, h1 = out[:, :half], out[:, half:]
                return (h0, h1, overlap_tensor) if overlap_tensor is not None else (h0, h1)
            return (out, overlap_tensor) if overlap_tensor is not None else out
        # Large buckets default to primary-only [0..n_prim) experts without
        # slicing w1/w2 (XLA materializes w1[:n_prim] as a 59.4 ms/step 18 GB
        # HBM copy!). When opt-in ERGO_R2_PREFILL_BALANCE is enabled on the
        # gmm_v2 prefill path (not vmem_moe), deterministically route hot
        # experts across all ep_num_replicas slots [0..n_prim*R) to eliminate
        # prefill gmm straggler barrier wait with zero extra collectives.
        r2_prefill_mode = _ergo_r2_prefill_balance_mode()
        will_use_vmem = (
            hidden_scale is None
            and row_info is None
            and not return_rows
            and not return_sorted
            and not halfcube_ep8
            and not return_early_gate
            and expert_output_norm_scale is not None
            and can_use_ergo_small_batch_vmem_moe(
                hidden_states,
                w1,
                w2,
                w1_scale,
                w2_scale,
                w1_bias,
                w2_bias,
                expert_output_norm_scale,
                activation=activation,
                rhs_quant_dtype=rhs_quant_dtype,
                topk=topk,
            )
        )
        if (
            halfcube_ep8
            and ep_num_replicas == 2
            and ep_size >= 4
            and ep_size % 2 == 0
            and row_info is None
            and not return_rows
            and not will_use_vmem
        ):
            my_ep_rank = experts_start // jnp.int32(n_prim)
            e_tot_hc = n_prim * ep_size
            owners_inv_hc = build_ergo_replica_owners_inv(
                e_tot_hc, ep_size, ep_num_replicas
            )
            use_fused_hc_sc, nrp_sc = _can_use_fused_sc_route(w1.shape[0], e_tot_hc)
            if use_fused_hc_sc:
                logger.info_once(
                    "Selected Ergo Half-Cube EP=8 fused SparseCore MoE prefill "
                    "route+compact (R_eff=1, 0 diffusion, ep_size=%d, local_e=%d, nrp=%d)",
                    ep_size,
                    w1.shape[0],
                    nrp_sc,
                )
                lut_slot, lut_lo, lut_hi = build_halfcube_ep8_luts(
                    my_ep_rank,
                    owners_inv=owners_inv_hc,
                    e_tot=e_tot_hc,
                )
                fused_sc_route_info = sc_moe_route_and_compact(
                    topk_ids,
                    topk_weights,
                    local_num_experts=w1.shape[0],
                    num_row_partitions=nrp_sc,
                    lut_slot=lut_slot,
                    lut_lo=lut_lo,
                    lut_hi=lut_hi,
                    e_tot=e_tot_hc,
                    skip_zero_weights=True,
                    use_r2_hash=False,
                )
            else:
                logger.info_once(
                    "Selected Ergo Half-Cube EP=8 prefill routing (R_eff=1, "
                    "0 diffusion, ep_size=%d, local_e=%d)",
                    ep_size,
                    w1.shape[0],
                )
                topk_ids, topk_weights = route_halfcube_ep8_experts(
                    topk_ids,
                    topk_weights,
                    my_ep_rank,
                    ep_size=ep_size,
                    n_prim=n_prim,
                    ep_num_replicas=ep_num_replicas,
                )
            active_local_experts = w1.shape[0]
            ep_ids_remapped = True
        elif (
            r2_prefill_mode != "off"
            and row_info is None
            and not return_rows
            and not will_use_vmem
        ):
            r2_min_tok = _ergo_r2_prefill_min_tok()
            my_ep_rank = experts_start // jnp.int32(n_prim)
            e_tot_r2 = n_prim * ep_size
            use_fused_r2_sc, nrp_sc = _can_use_fused_sc_route(w1.shape[0], e_tot_r2)
            if use_fused_r2_sc and ep_num_replicas == 2 and r2_prefill_mode == "load":
                logger.info_once(
                    "Selected Ergo fused SparseCore MoE prefill route+compact "
                    "(R=2 load, min_tok=%d, ep_size=%d, local_e=%d, nrp=%d)",
                    r2_min_tok,
                    ep_size,
                    w1.shape[0],
                    nrp_sc,
                )
                lut_slot, lut_lo, lut_hi = _compute_r2_prefill_load_luts(
                    topk_ids,
                    topk_weights,
                    my_ep_rank,
                    ep_size=ep_size,
                    n_prim=n_prim,
                    ep_num_replicas=ep_num_replicas,
                    min_tok=r2_min_tok,
                )
                fused_sc_route_info = sc_moe_route_and_compact(
                    topk_ids,
                    topk_weights,
                    local_num_experts=w1.shape[0],
                    num_row_partitions=nrp_sc,
                    lut_slot=lut_slot,
                    lut_lo=lut_lo,
                    lut_hi=lut_hi,
                    e_tot=e_tot_r2,
                    skip_zero_weights=True,
                    use_r2_hash=True,
                )
            else:
                logger.info_once(
                    "Selected Ergo replicated prefill gmm_v2 balancing "
                    "(mode=%s, min_tok=%d, replicas=%d, ep_size=%d, local_e=%d)",
                    r2_prefill_mode,
                    r2_min_tok,
                    ep_num_replicas,
                    ep_size,
                    w1.shape[0],
                )
                topk_ids, topk_weights = route_replicated_prefill_experts(
                    topk_ids,
                    topk_weights,
                    my_ep_rank,
                    ep_size=ep_size,
                    n_prim=n_prim,
                    ep_num_replicas=ep_num_replicas,
                    mode=r2_prefill_mode,
                    min_tok=r2_min_tok,
                )
            active_local_experts = w1.shape[0]
            ep_ids_remapped = True
        else:
            # Replica slots [n_prim..n_prim*R) receive group_sizes==0 and are
            # skipped with zero DMA and zero compute by vmem_moe, gmm_v2, and
            # expert_major_rms_norm.
            active_local_experts = n_prim
            ep_ids_remapped = False
    else:
        active_local_experts = w1.shape[0]
        ep_ids_remapped = False

    if (
        fused_sc_route_info is None
        and use_ep
        and experts_start is not None
        and not ep_ids_remapped
    ):
        e_tot_r1 = active_local_experts * ep_size
        use_fused_r1_sc, nrp_sc = _can_use_fused_sc_route(active_local_experts, e_tot_r1)
        will_use_dense_r1 = (
            hidden_scale is None
            and expert_output_norm_scale is None
            and 0 < num_tokens <= _DENSE_EXPERT_THRESHOLD
            and can_use_dense_expert(
                hidden_states,
                w1,
                w2,
                w1_scale,
                w2_scale,
                w1_bias,
                w2_bias,
                activation=activation,
                rhs_quant_dtype=rhs_quant_dtype,
                skip_padded_tokens=skip_padded_tokens,
            )
        )
        if (
            use_fused_r1_sc
            and not will_use_dense_r1
            and not (
                hidden_scale is None
                and row_info is None
                and not return_rows
                and not return_sorted
                and not halfcube_ep8
                and not return_early_gate
                and expert_output_norm_scale is not None
                and can_use_ergo_small_batch_vmem_moe(
                    hidden_states,
                    w1,
                    w2,
                    w1_scale,
                    w2_scale,
                    w1_bias,
                    w2_bias,
                    expert_output_norm_scale,
                    activation=activation,
                    rhs_quant_dtype=rhs_quant_dtype,
                    topk=topk,
                )
            )
        ):
            logger.info_once(
                "Selected Ergo fused SparseCore MoE prefill route+compact "
                "(R=1 EP, ep_size=%d, local_e=%d, nrp=%d)",
                ep_size,
                active_local_experts,
                nrp_sc,
            )
            lut_slot, lut_lo, lut_hi = build_r1_ep_luts(
                experts_start,
                e_tot=e_tot_r1,
                active_local_experts=active_local_experts,
            )
            fused_sc_route_info = sc_moe_route_and_compact(
                topk_ids,
                topk_weights,
                local_num_experts=active_local_experts,
                num_row_partitions=nrp_sc,
                lut_slot=lut_slot,
                lut_lo=lut_lo,
                lut_hi=lut_hi,
                e_tot=e_tot_r1,
                skip_zero_weights=skip_padded_tokens,
                use_r2_hash=False,
            )
            ep_ids_remapped = True
        else:
            local_ids = topk_ids - experts_start
            valid = (local_ids >= 0) & (local_ids < active_local_experts)
            topk_weights = jnp.where(valid, topk_weights, jnp.zeros_like(topk_weights))
            topk_ids = jnp.where(valid, local_ids, jnp.full_like(local_ids, -1))

    # Decode services also compile large prefill buckets. Apply the token
    # threshold before kernel admission so those buckets retain routed GMM.
    # The row-count filter (``row_info``) is implemented only in the routed
    # path below; BF16 does not reach the dense-expert kernel today (it admits
    # FP8 weights only), and the first condition keeps it that way if that
    # changes.
    if (
        hidden_scale is None
        and row_info is None
        and not return_rows
        and not return_sorted
        and not halfcube_ep8
        and not return_early_gate
        and expert_output_norm_scale is not None
        and can_use_ergo_small_batch_vmem_moe(
            hidden_states,
            w1,
            w2,
            w1_scale,
            w2_scale,
            w1_bias,
            w2_bias,
            expert_output_norm_scale,
            activation=activation,
            rhs_quant_dtype=rhs_quant_dtype,
            topk=topk,
        )
    ):
        logger.info_once("Selected Ergo small-batch no-permute VMEM MoE kernel")
        assert w1_scale is not None and w2_scale is not None
        out = ergo_small_batch_vmem_moe(
            hidden_states,
            w1,
            w2,
            w1_scale,
            w2_scale,
            topk_weights,
            topk_ids,
            expert_output_norm_scale,
            expert_output_norm_eps,
            prequant_x=prequant_x,
        )
        if split_output_halves:
            half = out.shape[-1] // 2
            h0, h1 = out[:, :half], out[:, half:]
            return (h0, h1, overlap_tensor) if overlap_tensor is not None else (h0, h1)
        return (out, overlap_tensor) if overlap_tensor is not None else out

    if (
        hidden_scale is None
        and row_info is None
        and not return_rows
        and not return_sorted
        and not halfcube_ep8
        and not return_early_gate
        and expert_output_norm_scale is None
        and 0 < num_tokens <= _DENSE_EXPERT_THRESHOLD
        and can_use_dense_expert(
            hidden_states,
            w1,
            w2,
            w1_scale,
            w2_scale,
            w1_bias,
            w2_bias,
            activation=activation,
            rhs_quant_dtype=rhs_quant_dtype,
            skip_padded_tokens=skip_padded_tokens,
        )
    ):
        logger.info_once("Selected experimental dense-expert decode MoE")
        out = dense_expert_moe(
            hidden_states, w1, w2, w1_scale, w2_scale, topk_weights, topk_ids
        )
        if split_output_halves:
            half = out.shape[-1] // 2
            h0, h1 = out[:, :half], out[:, half:]
            return (h0, h1, overlap_tensor) if overlap_tensor is not None else (h0, h1)
        return (out, overlap_tensor) if overlap_tensor is not None else out

    if fused_sc_route_info is not None:
        (
            group_sizes,
            token_indices_sorted,
            pre_route_meta,
            pre_route_weights,
            pre_route_counts,
        ) = fused_sc_route_info
        valid_count = group_sizes.sum(dtype=jnp.int32)
        if is_colpacked_fp8:
            assert hidden_scale is not None
            x = ragged_gather_fp8_colpacked_v3(
                hidden_states,
                hidden_scale,
                token_indices_sorted,
                jnp.array([0], dtype=jnp.int32),
                valid_count[None],
            )
        else:
            gather_in = (
                lax.bitcast_convert_type(hidden_states, jnp.int8)
                if hidden_states.dtype == jnp.uint8
                else hidden_states
            )
            gather_fn = (
                ragged_gather_v3 if _ergo_sp_ragged_gather_v3() else ragged_gather_v2
            )
            x = gather_fn(
                gather_in,
                token_indices_sorted,
                jnp.array([0], dtype=jnp.int32),
                valid_count[None],
            )
        argsort_revert_indices = None
        topk_weights_flat = None
        valid_mask = None
        precomputed_routes: tuple[jax.Array, jax.Array, jax.Array] | None = (
            pre_route_meta,
            pre_route_weights,
            pre_route_counts,
        )
    else:
        (
            x,
            group_sizes,
            argsort_revert_indices,
            topk_weights_flat,
            valid_mask,
            token_indices_sorted,
        ) = prepare_routed_gmm_inputs(
            hidden_states,
            topk_ids,
            topk_weights,
            local_num_experts=active_local_experts,
            topk=topk,
            use_ep=use_ep,
            use_sparse_core=use_sparse_core,
            onehot_moe_permute_threshold=onehot_moe_permute_threshold,
            skip_padded_tokens=skip_padded_tokens,
            row_info=row_info,
            hidden_scale=hidden_scale if is_colpacked_fp8 else None,
        )
        precomputed_routes = None
    if active_local_experts < w1.shape[0]:
        group_sizes = jnp.pad(group_sizes, (0, w1.shape[0] - active_local_experts))
    x = jnp.pad(x, ((0, 0), (0, padded_hidden_size - hidden_size)))
    if hidden_scale is not None and (
        not is_colpacked_fp8 or x.dtype == jnp.float8_e4m3fn
    ):
        if x.dtype != jnp.float8_e4m3fn:
            x = lax.bitcast_convert_type(x, jnp.float8_e4m3fn)
        valid_count = group_sizes.sum(dtype=jnp.int32)
        if sp_ragged_gather_scales_sc_enabled():
            sorted_x_scale: jax.Array | None = sc_ragged_gather_scales_v3(
                hidden_scale,
                token_indices_sorted,
                valid_count,
            )
        else:
            valid_scale = (
                jnp.arange(token_indices_sorted.shape[0], dtype=jnp.int32)
                < valid_count
            )
            scale_idx = jnp.where(
                valid_scale,
                jnp.clip(
                    token_indices_sorted,
                    jnp.int32(0),
                    jnp.int32(hidden_scale.size - 1),
                ),
                jnp.int32(0),
            )
            sorted_x_scale = jnp.where(
                valid_scale,
                hidden_scale.reshape(-1)[scale_idx],
                jnp.float32(0.0),
            )
    else:
        sorted_x_scale = None
    if return_rows:
        rows = moe_gmm_rows(
            x,
            w1,
            w1_scale,
            w1_bias,
            w2,
            w2_scale,
            w2_bias,
            group_sizes,
            argsort_revert_indices,
            valid_mask,
            activation=activation,
            num_tokens=num_tokens,
            topk=topk,
            rhs_quant_dtype=rhs_quant_dtype,
        )
        out_rows = rows[..., :hidden_size]
        return (out_rows, overlap_tensor) if overlap_tensor is not None else out_rows
    early_gate: jax.Array | None = None
    if overlap_tensor is not None:
        # Barrier 1 (P-M2): force the producer of overlap_tensor (shared_up+down
        # on TensorCore) to finish before gmm1 starts, running in parallel with
        # SparseCore ragged_gather_v2 above instead of leaving TC idle.
        # When return_early_gate=True, also emit a 1-element
        # zero int32 gate anchored right after SparseCore ragged_gather so Phase-1
        # Shared FSDP weight-AG launches immediately and overlaps behind gmm1+gmm2.
        if return_early_gate:
            ag_gate_in = jnp.zeros((1,), dtype=jnp.int32)
            if sorted_x_scale is not None:
                x, sorted_x_scale, overlap_tensor, early_gate = (
                    lax.optimization_barrier(
                        (x, sorted_x_scale, overlap_tensor, ag_gate_in)
                    )
                )
            else:
                x, overlap_tensor, early_gate = lax.optimization_barrier(
                    (x, overlap_tensor, ag_gate_in)
                )
        elif sorted_x_scale is not None:
            x, sorted_x_scale, overlap_tensor = lax.optimization_barrier(
                (x, sorted_x_scale, overlap_tensor)
            )
        else:
            x, overlap_tensor = lax.optimization_barrier((x, overlap_tensor))
    expected_m = (
        max(1, (num_tokens * topk + ep_size - 1) // ep_size)
        if use_ep and ep_size > 1
        else None
    )
    if expected_m is not None and active_local_experts < w1.shape[0]:
        # Prefill routes only to primary [0..active_local_experts) experts while
        # w1 retains [n_prim * R] shape to avoid a 59ms slice copy. Scale
        # expected_m by R so gmm_v2's avg_g = eff_m / size_group matches R=1
        # (preserving tile_m=64 and full-K prefill regime instead of decode!).
        expected_m = min(
            x.shape[0], expected_m * (w1.shape[0] // active_local_experts)
        )
    post_gmm_barrier = return_early_gate or _ergo_sp_overlap_post_gmm_barrier()
    moe_out = moe_gmm(
        x,
        w1,
        w1_scale,
        w1_bias,
        w2,
        w2_scale,
        w2_bias,
        group_sizes,
        argsort_revert_indices,
        topk_weights_flat,
        valid_mask,
        token_indices_sorted,
        activation=activation,
        num_tokens=num_tokens,
        topk=topk,
        use_ep=use_ep,
        use_sparse_core=use_sparse_core,
        onehot_moe_permute_threshold=onehot_moe_permute_threshold,
        rhs_quant_dtype=rhs_quant_dtype,
        expert_output_norm_scale=expert_output_norm_scale,
        expert_output_norm_eps=expert_output_norm_eps,
        expected_m=expected_m,
        overlap_tensor=overlap_tensor if post_gmm_barrier else None,
        return_sorted=return_sorted,
        lhs_scale=sorted_x_scale,
        split_output_halves=use_split_in_moe,
        precomputed_routes=precomputed_routes,
        force_post_gmm_barrier=return_early_gate,
        return_rgr_state=return_rgr_state,
    )
    if return_sorted:
        assert isinstance(moe_out, tuple) and len(moe_out) == 3
        sorted_rows, route_ids, local_count = moe_out
        return sorted_rows[:, :hidden_size], route_ids, local_count
    if return_rgr_state:
        assert isinstance(moe_out, tuple) and len(moe_out) == 6
        assert early_gate is not None
        (
            gmm2_res,
            rstd_sorted,
            route_meta,
            route_weights,
            route_counts,
            overlap_out,
        ) = moe_out
        return (
            gmm2_res[:, :hidden_size],
            rstd_sorted,
            route_meta,
            route_weights,
            route_counts,
            early_gate,
            overlap_out,
        )
    if split_output_halves:
        if use_split_in_moe:
            if overlap_tensor is not None:
                if post_gmm_barrier:
                    assert isinstance(moe_out, tuple) and len(moe_out) == 3
                    h0, h1, overlap_out = moe_out
                else:
                    assert isinstance(moe_out, tuple) and len(moe_out) == 2
                    h0, h1 = moe_out
                    overlap_out = overlap_tensor
                if return_early_gate:
                    assert early_gate is not None
                    return h0[:num_tokens], h1[:num_tokens], early_gate, overlap_out
                return h0[:num_tokens], h1[:num_tokens], overlap_out
            assert isinstance(moe_out, tuple) and len(moe_out) == 2
            h0, h1 = moe_out
            return h0[:num_tokens], h1[:num_tokens]
        half = hidden_size // 2
        if overlap_tensor is not None:
            if post_gmm_barrier:
                assert isinstance(moe_out, tuple) and len(moe_out) == 2
                out_x, overlap_out = moe_out
            else:
                assert not isinstance(moe_out, tuple)
                out_x, overlap_out = moe_out, overlap_tensor
            out_x = out_x[:num_tokens, :hidden_size]
            if return_early_gate:
                assert early_gate is not None
                return out_x[:, :half], out_x[:, half:], early_gate, overlap_out
            return out_x[:, :half], out_x[:, half:], overlap_out
        assert not isinstance(moe_out, tuple)
        out_x = moe_out[:num_tokens, :hidden_size]
        return out_x[:, :half], out_x[:, half:]
    if overlap_tensor is not None:
        if post_gmm_barrier:
            assert isinstance(moe_out, tuple)
            out_x, overlap_out = moe_out
        else:
            assert not isinstance(moe_out, tuple)
            out_x, overlap_out = moe_out, overlap_tensor
        if return_early_gate:
            assert early_gate is not None
            return out_x[:num_tokens, :hidden_size], early_gate, overlap_out
        return out_x[:num_tokens, :hidden_size], overlap_out
    assert not isinstance(moe_out, tuple)
    return moe_out[:num_tokens, :hidden_size]


@functools.partial(jax.jit, static_argnames=_FUSED_MOE_STATIC_ARGNAMES)
def fused_moe_func(
    hidden_states: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array | None,
    w2_scale: jax.Array | None,
    w1_bias: jax.Array | None,
    w2_bias: jax.Array | None,
    topk_weights: jax.Array,
    topk_ids: jax.Array,
    experts_start: jax.Array | None = None,
    row_info: jax.Array | None = None,
    expert_output_norm_scale: jax.Array | None = None,
    topk: int = 1,
    activation: str = "silu",
    use_ep: bool = False,
    use_sparse_core: bool = True,
    onehot_moe_permute_threshold: int = 0,
    rhs_quant_dtype: jnp.dtype | None = None,
    skip_padded_tokens: bool = False,
    topk_weights_float32: bool = False,
    return_rows: bool = False,
    expert_output_norm_eps: float = 1e-12,
    ep_num_replicas: int = 1,
    ep_size: int = 1,
    halfcube_ep8: bool = False,
) -> jax.Array:
    """Run MoE with precomputed expert ids and weights (single-tensor return).

    Keeps a non-Union ``-> jax.Array`` return annotation required by
    ``torch_tpu._internal.pallas.pallas._verify_signature``.
    """
    return _fused_moe_func_impl(
        hidden_states,
        w1,
        w2,
        w1_scale,
        w2_scale,
        w1_bias,
        w2_bias,
        topk_weights,
        topk_ids,
        experts_start=experts_start,
        row_info=row_info,
        expert_output_norm_scale=expert_output_norm_scale,
        overlap_tensor=None,
        topk=topk,
        activation=activation,
        use_ep=use_ep,
        use_sparse_core=use_sparse_core,
        onehot_moe_permute_threshold=onehot_moe_permute_threshold,
        rhs_quant_dtype=rhs_quant_dtype,
        skip_padded_tokens=skip_padded_tokens,
        topk_weights_float32=topk_weights_float32,
        return_rows=return_rows,
        expert_output_norm_eps=expert_output_norm_eps,
        ep_num_replicas=ep_num_replicas,
        ep_size=ep_size,
        halfcube_ep8=halfcube_ep8,
    )


@functools.partial(jax.jit, static_argnames=_FUSED_MOE_STATIC_ARGNAMES)
def fused_moe_func_prequant_x(
    hidden_states: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array | None,
    w2_scale: jax.Array | None,
    w1_bias: jax.Array | None,
    w2_bias: jax.Array | None,
    topk_weights: jax.Array,
    topk_ids: jax.Array,
    experts_start: jax.Array | None = None,
    row_info: jax.Array | None = None,
    expert_output_norm_scale: jax.Array | None = None,
    prequant_x_q: jax.Array | None = None,
    prequant_x_s: jax.Array | None = None,
    topk: int = 1,
    activation: str = "silu",
    use_ep: bool = False,
    use_sparse_core: bool = True,
    onehot_moe_permute_threshold: int = 0,
    rhs_quant_dtype: jnp.dtype | None = None,
    skip_padded_tokens: bool = False,
    topk_weights_float32: bool = False,
    return_rows: bool = False,
    expert_output_norm_eps: float = 1e-12,
    ep_num_replicas: int = 1,
    ep_size: int = 1,
    halfcube_ep8: bool = False,
) -> jax.Array:
    """Run MoE consuming pre-quantized ``(prequant_x_q, prequant_x_s)`` FP8 inputs."""
    pq = (
        (prequant_x_q, prequant_x_s)
        if (prequant_x_q is not None and prequant_x_s is not None)
        else None
    )
    return _fused_moe_func_impl(
        hidden_states,
        w1,
        w2,
        w1_scale,
        w2_scale,
        w1_bias,
        w2_bias,
        topk_weights,
        topk_ids,
        experts_start=experts_start,
        row_info=row_info,
        expert_output_norm_scale=expert_output_norm_scale,
        overlap_tensor=None,
        prequant_x=pq,
        topk=topk,
        activation=activation,
        use_ep=use_ep,
        use_sparse_core=use_sparse_core,
        onehot_moe_permute_threshold=onehot_moe_permute_threshold,
        rhs_quant_dtype=rhs_quant_dtype,
        skip_padded_tokens=skip_padded_tokens,
        topk_weights_float32=topk_weights_float32,
        return_rows=return_rows,
        expert_output_norm_eps=expert_output_norm_eps,
        ep_num_replicas=ep_num_replicas,
        ep_size=ep_size,
        halfcube_ep8=halfcube_ep8,
    )


@functools.partial(jax.jit, static_argnames=_FUSED_MOE_STATIC_ARGNAMES)
def fused_moe_func_overlap(
    hidden_states: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array | None,
    w2_scale: jax.Array | None,
    w1_bias: jax.Array | None,
    w2_bias: jax.Array | None,
    topk_weights: jax.Array,
    topk_ids: jax.Array,
    experts_start: jax.Array | None,
    row_info: jax.Array | None,
    expert_output_norm_scale: jax.Array | None,
    overlap_tensor: jax.Array,
    topk: int = 1,
    activation: str = "silu",
    use_ep: bool = False,
    use_sparse_core: bool = True,
    onehot_moe_permute_threshold: int = 0,
    rhs_quant_dtype: jnp.dtype | None = None,
    skip_padded_tokens: bool = False,
    topk_weights_float32: bool = False,
    return_rows: bool = False,
    expert_output_norm_eps: float = 1e-12,
    ep_num_replicas: int = 1,
    ep_size: int = 1,
    halfcube_ep8: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Run MoE with dual-barrier ``overlap_tensor`` passthrough (2-tuple return).

    Uses a concrete ``-> tuple[jax.Array, jax.Array]`` return annotation so
    ``torch_tpu._internal.pallas.pallas._verify_signature`` accepts it.
    """
    return _fused_moe_func_impl(
        hidden_states,
        w1,
        w2,
        w1_scale,
        w2_scale,
        w1_bias,
        w2_bias,
        topk_weights,
        topk_ids,
        experts_start=experts_start,
        row_info=row_info,
        expert_output_norm_scale=expert_output_norm_scale,
        overlap_tensor=overlap_tensor,
        topk=topk,
        activation=activation,
        use_ep=use_ep,
        use_sparse_core=use_sparse_core,
        onehot_moe_permute_threshold=onehot_moe_permute_threshold,
        rhs_quant_dtype=rhs_quant_dtype,
        skip_padded_tokens=skip_padded_tokens,
        topk_weights_float32=topk_weights_float32,
        return_rows=return_rows,
        expert_output_norm_eps=expert_output_norm_eps,
        ep_num_replicas=ep_num_replicas,
        ep_size=ep_size,
        halfcube_ep8=halfcube_ep8,
    )


def sp_optimization_barrier_pair_jax(
    a: jax.Array, b: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Zero-copy 2-tensor XLA scheduling barrier for SP MoE/collective overlap."""
    return lax.optimization_barrier((a, b))


@functools.partial(jax.jit, static_argnames=_FUSED_MOE_STATIC_ARGNAMES)
def fused_moe_func_split(
    hidden_states: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array | None,
    w2_scale: jax.Array | None,
    w1_bias: jax.Array | None,
    w2_bias: jax.Array | None,
    topk_weights: jax.Array,
    topk_ids: jax.Array,
    experts_start: jax.Array | None = None,
    row_info: jax.Array | None = None,
    expert_output_norm_scale: jax.Array | None = None,
    topk: int = 1,
    activation: str = "silu",
    use_ep: bool = False,
    use_sparse_core: bool = True,
    onehot_moe_permute_threshold: int = 0,
    rhs_quant_dtype: jnp.dtype | None = None,
    skip_padded_tokens: bool = False,
    topk_weights_float32: bool = False,
    return_rows: bool = False,
    expert_output_norm_eps: float = 1e-12,
    ep_num_replicas: int = 1,
    ep_size: int = 1,
    halfcube_ep8: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Run MoE returning zero-copy 2-half SparseCore combine ``(out_h0, out_h1)``."""
    return _fused_moe_func_impl(
        hidden_states,
        w1,
        w2,
        w1_scale,
        w2_scale,
        w1_bias,
        w2_bias,
        topk_weights,
        topk_ids,
        experts_start=experts_start,
        row_info=row_info,
        expert_output_norm_scale=expert_output_norm_scale,
        overlap_tensor=None,
        topk=topk,
        activation=activation,
        use_ep=use_ep,
        use_sparse_core=use_sparse_core,
        onehot_moe_permute_threshold=onehot_moe_permute_threshold,
        rhs_quant_dtype=rhs_quant_dtype,
        skip_padded_tokens=skip_padded_tokens,
        topk_weights_float32=topk_weights_float32,
        return_rows=return_rows,
        expert_output_norm_eps=expert_output_norm_eps,
        ep_num_replicas=ep_num_replicas,
        ep_size=ep_size,
        split_output_halves=True,
        halfcube_ep8=halfcube_ep8,
    )


@functools.partial(jax.jit, static_argnames=_FUSED_MOE_STATIC_ARGNAMES)
def fused_moe_func_overlap_split(
    hidden_states: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array | None,
    w2_scale: jax.Array | None,
    w1_bias: jax.Array | None,
    w2_bias: jax.Array | None,
    topk_weights: jax.Array,
    topk_ids: jax.Array,
    experts_start: jax.Array | None,
    row_info: jax.Array | None,
    expert_output_norm_scale: jax.Array | None,
    overlap_tensor: jax.Array,
    topk: int = 1,
    activation: str = "silu",
    use_ep: bool = False,
    use_sparse_core: bool = True,
    onehot_moe_permute_threshold: int = 0,
    rhs_quant_dtype: jnp.dtype | None = None,
    skip_padded_tokens: bool = False,
    topk_weights_float32: bool = False,
    return_rows: bool = False,
    expert_output_norm_eps: float = 1e-12,
    ep_num_replicas: int = 1,
    ep_size: int = 1,
    halfcube_ep8: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Run MoE with dual-barrier overlap and 2-half SparseCore combine ``(h0, h1, overlap_out)``."""
    return _fused_moe_func_impl(
        hidden_states,
        w1,
        w2,
        w1_scale,
        w2_scale,
        w1_bias,
        w2_bias,
        topk_weights,
        topk_ids,
        experts_start=experts_start,
        row_info=row_info,
        expert_output_norm_scale=expert_output_norm_scale,
        overlap_tensor=overlap_tensor,
        topk=topk,
        activation=activation,
        use_ep=use_ep,
        use_sparse_core=use_sparse_core,
        onehot_moe_permute_threshold=onehot_moe_permute_threshold,
        rhs_quant_dtype=rhs_quant_dtype,
        skip_padded_tokens=skip_padded_tokens,
        topk_weights_float32=topk_weights_float32,
        return_rows=return_rows,
        expert_output_norm_eps=expert_output_norm_eps,
        ep_num_replicas=ep_num_replicas,
        ep_size=ep_size,
        split_output_halves=True,
        halfcube_ep8=halfcube_ep8,
    )


@functools.partial(jax.jit, static_argnames=_FUSED_MOE_STATIC_ARGNAMES)
def fused_moe_func_sorted(
    hidden_states: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array | None,
    w2_scale: jax.Array | None,
    w1_bias: jax.Array | None,
    w2_bias: jax.Array | None,
    topk_weights: jax.Array,
    topk_ids: jax.Array,
    experts_start: jax.Array | None = None,
    row_info: jax.Array | None = None,
    expert_output_norm_scale: jax.Array | None = None,
    topk: int = 1,
    activation: str = "silu",
    use_ep: bool = False,
    use_sparse_core: bool = True,
    onehot_moe_permute_threshold: int = 0,
    rhs_quant_dtype: jnp.dtype | None = None,
    skip_padded_tokens: bool = False,
    topk_weights_float32: bool = False,
    return_rows: bool = False,
    expert_output_norm_eps: float = 1e-12,
    ep_num_replicas: int = 1,
    ep_size: int = 1,
    halfcube_ep8: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Run MoE and return normed sorted rows + routing metadata (3-tuple return).

    Skips local SparseCore ``ragged_gather_reduce`` so a downstream communicating
    direct-write combine kernel can DMA each valid sorted row straight to its
    SP owner rank. Uses a concrete ``-> tuple[jax.Array, jax.Array, jax.Array]``
    return annotation required by ``torch_tpu._internal.pallas.pallas._verify_signature``.
    """
    return _fused_moe_func_impl(
        hidden_states,
        w1,
        w2,
        w1_scale,
        w2_scale,
        w1_bias,
        w2_bias,
        topk_weights,
        topk_ids,
        experts_start=experts_start,
        row_info=row_info,
        expert_output_norm_scale=expert_output_norm_scale,
        overlap_tensor=None,
        topk=topk,
        activation=activation,
        use_ep=use_ep,
        use_sparse_core=use_sparse_core,
        onehot_moe_permute_threshold=onehot_moe_permute_threshold,
        rhs_quant_dtype=rhs_quant_dtype,
        skip_padded_tokens=skip_padded_tokens,
        topk_weights_float32=topk_weights_float32,
        return_rows=return_rows,
        return_sorted=True,
        expert_output_norm_eps=expert_output_norm_eps,
        ep_num_replicas=ep_num_replicas,
        ep_size=ep_size,
        halfcube_ep8=halfcube_ep8,
    )


@functools.partial(jax.jit, static_argnames=_FUSED_MOE_STATIC_ARGNAMES)
def fused_moe_func_fp8_lhs_split(
    hidden_states: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array | None,
    w2_scale: jax.Array | None,
    w1_bias: jax.Array | None,
    w2_bias: jax.Array | None,
    topk_weights: jax.Array,
    topk_ids: jax.Array,
    experts_start: jax.Array | None,
    row_info: jax.Array | None,
    expert_output_norm_scale: jax.Array | None,
    hidden_scale: jax.Array,
    topk: int = 1,
    activation: str = "silu",
    use_ep: bool = False,
    use_sparse_core: bool = True,
    onehot_moe_permute_threshold: int = 0,
    rhs_quant_dtype: jnp.dtype | None = None,
    skip_padded_tokens: bool = False,
    topk_weights_float32: bool = False,
    return_rows: bool = False,
    expert_output_norm_eps: float = 1e-12,
    ep_num_replicas: int = 1,
    ep_size: int = 1,
    halfcube_ep8: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Run MoE on FP8 activations + per-row scales returning 2-half SC combine ``(h0, h1)``."""
    return _fused_moe_func_impl(
        hidden_states,
        w1,
        w2,
        w1_scale,
        w2_scale,
        w1_bias,
        w2_bias,
        topk_weights,
        topk_ids,
        experts_start=experts_start,
        row_info=row_info,
        expert_output_norm_scale=expert_output_norm_scale,
        overlap_tensor=None,
        hidden_scale=hidden_scale,
        topk=topk,
        activation=activation,
        use_ep=use_ep,
        use_sparse_core=use_sparse_core,
        onehot_moe_permute_threshold=onehot_moe_permute_threshold,
        rhs_quant_dtype=rhs_quant_dtype,
        skip_padded_tokens=skip_padded_tokens,
        topk_weights_float32=topk_weights_float32,
        return_rows=return_rows,
        expert_output_norm_eps=expert_output_norm_eps,
        ep_num_replicas=ep_num_replicas,
        ep_size=ep_size,
        split_output_halves=True,
        halfcube_ep8=halfcube_ep8,
    )


@functools.partial(jax.jit, static_argnames=_FUSED_MOE_STATIC_ARGNAMES)
def fused_moe_func_fp8_lhs(
    hidden_states: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array | None,
    w2_scale: jax.Array | None,
    w1_bias: jax.Array | None,
    w2_bias: jax.Array | None,
    topk_weights: jax.Array,
    topk_ids: jax.Array,
    experts_start: jax.Array | None,
    row_info: jax.Array | None,
    expert_output_norm_scale: jax.Array | None,
    hidden_scale: jax.Array,
    topk: int = 1,
    activation: str = "silu",
    use_ep: bool = False,
    use_sparse_core: bool = True,
    onehot_moe_permute_threshold: int = 0,
    rhs_quant_dtype: jnp.dtype | None = None,
    skip_padded_tokens: bool = False,
    topk_weights_float32: bool = False,
    return_rows: bool = False,
    expert_output_norm_eps: float = 1e-12,
    ep_num_replicas: int = 1,
    ep_size: int = 1,
    halfcube_ep8: bool = False,
) -> jax.Array:
    """Run MoE directly on pre-quantized uint8 FP8 activations + per-row scales.

    Skips materializing BF16 ``x_full``, runs SparseCore ``ragged_gather_v2`` in
    1-byte ``int8``, and scales ``gmm1`` FP32 accumulators via VMEM ``lhs_scale``.
    Uses a concrete ``-> jax.Array`` annotation for ``pallas._verify_signature``.
    """
    return _fused_moe_func_impl(
        hidden_states,
        w1,
        w2,
        w1_scale,
        w2_scale,
        w1_bias,
        w2_bias,
        topk_weights,
        topk_ids,
        experts_start=experts_start,
        row_info=row_info,
        expert_output_norm_scale=expert_output_norm_scale,
        overlap_tensor=None,
        hidden_scale=hidden_scale,
        topk=topk,
        activation=activation,
        use_ep=use_ep,
        use_sparse_core=use_sparse_core,
        onehot_moe_permute_threshold=onehot_moe_permute_threshold,
        rhs_quant_dtype=rhs_quant_dtype,
        skip_padded_tokens=skip_padded_tokens,
        topk_weights_float32=topk_weights_float32,
        return_rows=return_rows,
        expert_output_norm_eps=expert_output_norm_eps,
        ep_num_replicas=ep_num_replicas,
        ep_size=ep_size,
        halfcube_ep8=halfcube_ep8,
    )


@functools.partial(jax.jit, static_argnames=_FUSED_MOE_STATIC_ARGNAMES)
def fused_moe_func_overlap_fp8_lhs(
    hidden_states: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array | None,
    w2_scale: jax.Array | None,
    w1_bias: jax.Array | None,
    w2_bias: jax.Array | None,
    topk_weights: jax.Array,
    topk_ids: jax.Array,
    experts_start: jax.Array | None,
    row_info: jax.Array | None,
    expert_output_norm_scale: jax.Array | None,
    hidden_scale: jax.Array,
    overlap_tensor: jax.Array,
    topk: int = 1,
    activation: str = "silu",
    use_ep: bool = False,
    use_sparse_core: bool = True,
    onehot_moe_permute_threshold: int = 0,
    rhs_quant_dtype: jnp.dtype | None = None,
    skip_padded_tokens: bool = False,
    topk_weights_float32: bool = False,
    return_rows: bool = False,
    expert_output_norm_eps: float = 1e-12,
    ep_num_replicas: int = 1,
    ep_size: int = 1,
    halfcube_ep8: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Run MoE on pre-quantized uint8 FP8 activations with ``overlap_tensor`` passthrough.

    ``overlap_tensor`` stays the final positional arg so ``_fake_fused_moe`` can
    mirror ``args[-1]`` uniformly across overlap variants. Uses a concrete
    ``-> tuple[jax.Array, jax.Array]`` return annotation for ``pallas._verify_signature``.
    """
    return _fused_moe_func_impl(
        hidden_states,
        w1,
        w2,
        w1_scale,
        w2_scale,
        w1_bias,
        w2_bias,
        topk_weights,
        topk_ids,
        experts_start=experts_start,
        row_info=row_info,
        expert_output_norm_scale=expert_output_norm_scale,
        overlap_tensor=overlap_tensor,
        hidden_scale=hidden_scale,
        topk=topk,
        activation=activation,
        use_ep=use_ep,
        use_sparse_core=use_sparse_core,
        onehot_moe_permute_threshold=onehot_moe_permute_threshold,
        rhs_quant_dtype=rhs_quant_dtype,
        skip_padded_tokens=skip_padded_tokens,
        topk_weights_float32=topk_weights_float32,
        return_rows=return_rows,
        expert_output_norm_eps=expert_output_norm_eps,
        ep_num_replicas=ep_num_replicas,
        ep_size=ep_size,
        halfcube_ep8=halfcube_ep8,
    )


@functools.partial(jax.jit, static_argnames=_FUSED_MOE_STATIC_ARGNAMES)
def fused_moe_func_dual_overlap(
    hidden_states: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array | None,
    w2_scale: jax.Array | None,
    w1_bias: jax.Array | None,
    w2_bias: jax.Array | None,
    topk_weights: jax.Array,
    topk_ids: jax.Array,
    experts_start: jax.Array | None,
    row_info: jax.Array | None,
    expert_output_norm_scale: jax.Array | None,
    overlap_tensor: jax.Array,
    topk: int = 1,
    activation: str = "silu",
    use_ep: bool = False,
    use_sparse_core: bool = True,
    onehot_moe_permute_threshold: int = 0,
    rhs_quant_dtype: jnp.dtype | None = None,
    skip_padded_tokens: bool = False,
    topk_weights_float32: bool = False,
    return_rows: bool = False,
    expert_output_norm_eps: float = 1e-12,
    ep_num_replicas: int = 1,
    ep_size: int = 1,
    halfcube_ep8: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Run MoE returning ``(out, early_gate_post_gather, overlap_post_gmm2)``."""
    return _fused_moe_func_impl(
        hidden_states,
        w1,
        w2,
        w1_scale,
        w2_scale,
        w1_bias,
        w2_bias,
        topk_weights,
        topk_ids,
        experts_start=experts_start,
        row_info=row_info,
        expert_output_norm_scale=expert_output_norm_scale,
        overlap_tensor=overlap_tensor,
        topk=topk,
        activation=activation,
        use_ep=use_ep,
        use_sparse_core=use_sparse_core,
        onehot_moe_permute_threshold=onehot_moe_permute_threshold,
        rhs_quant_dtype=rhs_quant_dtype,
        skip_padded_tokens=skip_padded_tokens,
        topk_weights_float32=topk_weights_float32,
        return_rows=return_rows,
        expert_output_norm_eps=expert_output_norm_eps,
        ep_num_replicas=ep_num_replicas,
        ep_size=ep_size,
        return_early_gate=True,
        halfcube_ep8=halfcube_ep8,
    )


@functools.partial(jax.jit, static_argnames=_FUSED_MOE_STATIC_ARGNAMES)
def fused_moe_func_dual_overlap_fp8_lhs(
    hidden_states: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array | None,
    w2_scale: jax.Array | None,
    w1_bias: jax.Array | None,
    w2_bias: jax.Array | None,
    topk_weights: jax.Array,
    topk_ids: jax.Array,
    experts_start: jax.Array | None,
    row_info: jax.Array | None,
    expert_output_norm_scale: jax.Array | None,
    hidden_scale: jax.Array,
    overlap_tensor: jax.Array,
    topk: int = 1,
    activation: str = "silu",
    use_ep: bool = False,
    use_sparse_core: bool = True,
    onehot_moe_permute_threshold: int = 0,
    rhs_quant_dtype: jnp.dtype | None = None,
    skip_padded_tokens: bool = False,
    topk_weights_float32: bool = False,
    return_rows: bool = False,
    expert_output_norm_eps: float = 1e-12,
    ep_num_replicas: int = 1,
    ep_size: int = 1,
    halfcube_ep8: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Run FP8-LHS MoE returning ``(out, early_gate_post_gather, overlap_post_gmm2)``."""
    return _fused_moe_func_impl(
        hidden_states,
        w1,
        w2,
        w1_scale,
        w2_scale,
        w1_bias,
        w2_bias,
        topk_weights,
        topk_ids,
        experts_start=experts_start,
        row_info=row_info,
        expert_output_norm_scale=expert_output_norm_scale,
        overlap_tensor=overlap_tensor,
        hidden_scale=hidden_scale,
        topk=topk,
        activation=activation,
        use_ep=use_ep,
        use_sparse_core=use_sparse_core,
        onehot_moe_permute_threshold=onehot_moe_permute_threshold,
        rhs_quant_dtype=rhs_quant_dtype,
        skip_padded_tokens=skip_padded_tokens,
        topk_weights_float32=topk_weights_float32,
        return_rows=return_rows,
        expert_output_norm_eps=expert_output_norm_eps,
        ep_num_replicas=ep_num_replicas,
        ep_size=ep_size,
        return_early_gate=True,
        halfcube_ep8=halfcube_ep8,
    )


@functools.partial(jax.jit, static_argnames=_FUSED_MOE_STATIC_ARGNAMES)
def fused_moe_func_dual_overlap_split(
    hidden_states: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array | None,
    w2_scale: jax.Array | None,
    w1_bias: jax.Array | None,
    w2_bias: jax.Array | None,
    topk_weights: jax.Array,
    topk_ids: jax.Array,
    experts_start: jax.Array | None,
    row_info: jax.Array | None,
    expert_output_norm_scale: jax.Array | None,
    overlap_tensor: jax.Array,
    topk: int = 1,
    activation: str = "silu",
    use_ep: bool = False,
    use_sparse_core: bool = True,
    onehot_moe_permute_threshold: int = 0,
    rhs_quant_dtype: jnp.dtype | None = None,
    skip_padded_tokens: bool = False,
    topk_weights_float32: bool = False,
    return_rows: bool = False,
    expert_output_norm_eps: float = 1e-12,
    ep_num_replicas: int = 1,
    ep_size: int = 1,
    halfcube_ep8: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Run 2-half SC-split MoE returning ``(h0, h1, early_gate_post_gather, overlap_post_gmm2)``."""
    return _fused_moe_func_impl(
        hidden_states,
        w1,
        w2,
        w1_scale,
        w2_scale,
        w1_bias,
        w2_bias,
        topk_weights,
        topk_ids,
        experts_start=experts_start,
        row_info=row_info,
        expert_output_norm_scale=expert_output_norm_scale,
        overlap_tensor=overlap_tensor,
        topk=topk,
        activation=activation,
        use_ep=use_ep,
        use_sparse_core=use_sparse_core,
        onehot_moe_permute_threshold=onehot_moe_permute_threshold,
        rhs_quant_dtype=rhs_quant_dtype,
        skip_padded_tokens=skip_padded_tokens,
        topk_weights_float32=topk_weights_float32,
        return_rows=return_rows,
        expert_output_norm_eps=expert_output_norm_eps,
        ep_num_replicas=ep_num_replicas,
        ep_size=ep_size,
        split_output_halves=True,
        return_early_gate=True,
        halfcube_ep8=halfcube_ep8,
    )


@functools.partial(jax.jit, static_argnames=_FUSED_MOE_STATIC_ARGNAMES)
def fused_moe_func_dual_overlap_fp8_lhs_split(
    hidden_states: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array | None,
    w2_scale: jax.Array | None,
    w1_bias: jax.Array | None,
    w2_bias: jax.Array | None,
    topk_weights: jax.Array,
    topk_ids: jax.Array,
    experts_start: jax.Array | None,
    row_info: jax.Array | None,
    expert_output_norm_scale: jax.Array | None,
    hidden_scale: jax.Array,
    overlap_tensor: jax.Array,
    topk: int = 1,
    activation: str = "silu",
    use_ep: bool = False,
    use_sparse_core: bool = True,
    onehot_moe_permute_threshold: int = 0,
    rhs_quant_dtype: jnp.dtype | None = None,
    skip_padded_tokens: bool = False,
    topk_weights_float32: bool = False,
    return_rows: bool = False,
    expert_output_norm_eps: float = 1e-12,
    ep_num_replicas: int = 1,
    ep_size: int = 1,
    halfcube_ep8: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Run FP8-LHS 2-half SC-split MoE returning ``(h0, h1, early_gate, overlap_post_gmm2)``."""
    return _fused_moe_func_impl(
        hidden_states,
        w1,
        w2,
        w1_scale,
        w2_scale,
        w1_bias,
        w2_bias,
        topk_weights,
        topk_ids,
        experts_start=experts_start,
        row_info=row_info,
        expert_output_norm_scale=expert_output_norm_scale,
        overlap_tensor=overlap_tensor,
        hidden_scale=hidden_scale,
        topk=topk,
        activation=activation,
        use_ep=use_ep,
        use_sparse_core=use_sparse_core,
        onehot_moe_permute_threshold=onehot_moe_permute_threshold,
        rhs_quant_dtype=rhs_quant_dtype,
        skip_padded_tokens=skip_padded_tokens,
        topk_weights_float32=topk_weights_float32,
        return_rows=return_rows,
        expert_output_norm_eps=expert_output_norm_eps,
        ep_num_replicas=ep_num_replicas,
        ep_size=ep_size,
        split_output_halves=True,
        return_early_gate=True,
        halfcube_ep8=halfcube_ep8,
    )


@functools.partial(jax.jit, static_argnames=_FUSED_MOE_STATIC_ARGNAMES)
def fused_moe_func_dual_overlap_rgr_state(
    hidden_states: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array | None,
    w2_scale: jax.Array | None,
    w1_bias: jax.Array | None,
    w2_bias: jax.Array | None,
    topk_weights: jax.Array,
    topk_ids: jax.Array,
    experts_start: jax.Array | None = None,
    row_info: jax.Array | None = None,
    expert_output_norm_scale: jax.Array | None = None,
    overlap_tensor: jax.Array | None = None,
    topk: int = 1,
    activation: str = "silu",
    use_ep: bool = False,
    use_sparse_core: bool = True,
    onehot_moe_permute_threshold: int = 0,
    rhs_quant_dtype: jnp.dtype | None = None,
    skip_padded_tokens: bool = False,
    topk_weights_float32: bool = False,
    return_rows: bool = False,
    expert_output_norm_eps: float = 1e-12,
    ep_num_replicas: int = 1,
    ep_size: int = 1,
    halfcube_ep8: bool = False,
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
    """Run pre-RGR MoE returning ``(gmm2_res, rstd, r_meta, r_w, r_cnt, early_gate, overlap_out)``.

    Decouples SparseCore ``RGR_H0`` and ``RGR_H1`` outside ``fused_moe_func`` so
    ``Wqkv AG`` (Barrier 1) strictly precedes ``RGR_H0`` (Barrier 2.5) on SC0
    and ``Shared RS`` strictly overlaps ``RGR_H0`` before ``RGR_H1`` (Barrier 3).
    """
    return _fused_moe_func_impl(
        hidden_states,
        w1,
        w2,
        w1_scale,
        w2_scale,
        w1_bias,
        w2_bias,
        topk_weights,
        topk_ids,
        experts_start=experts_start,
        row_info=row_info,
        expert_output_norm_scale=expert_output_norm_scale,
        overlap_tensor=overlap_tensor,
        topk=topk,
        activation=activation,
        use_ep=use_ep,
        use_sparse_core=use_sparse_core,
        onehot_moe_permute_threshold=onehot_moe_permute_threshold,
        rhs_quant_dtype=rhs_quant_dtype,
        skip_padded_tokens=skip_padded_tokens,
        topk_weights_float32=topk_weights_float32,
        return_rows=return_rows,
        expert_output_norm_eps=expert_output_norm_eps,
        ep_num_replicas=ep_num_replicas,
        ep_size=ep_size,
        split_output_halves=True,
        return_early_gate=True,
        halfcube_ep8=halfcube_ep8,
        return_rgr_state=True,
    )


def _quantize_rows_fp8_block(
    x: jax.Array, block_size: int = 128
) -> tuple[jax.Array, jax.Array]:
    """Quantize ``[M, H]`` BF16 rows into blockwise E4M3 (bitcast ``int8``) + BF16 scales."""
    m, h = x.shape
    nb = h // block_size
    xb = x.reshape(m, nb, block_size).astype(jnp.float32)
    amax = jnp.max(jnp.abs(xb), axis=-1)
    fp8_max = jnp.float32(jnp.finfo(jnp.float8_e4m3fn).max)
    scale = jnp.maximum(amax / fp8_max, jnp.float32(1e-12)).astype(jnp.bfloat16)
    inv_scale = (jnp.float32(1.0) / scale.astype(jnp.float32))[..., None]
    q = jnp.clip(xb * inv_scale, -fp8_max, fp8_max).astype(jnp.float8_e4m3fn)
    return lax.bitcast_convert_type(q.reshape(m, h), jnp.int8), scale


def _dequantize_rows_fp8_block(
    q_i8: jax.Array,
    scale: jax.Array,
    out_dtype: jnp.dtype,
    block_size: int = 128,
) -> jax.Array:
    """Inverse of ``_quantize_rows_fp8_block``."""
    m, h = q_i8.shape
    nb = h // block_size
    q_f32 = lax.bitcast_convert_type(q_i8, jnp.float8_e4m3fn).astype(jnp.float32)
    return (
        q_f32.reshape(m, nb, block_size) * scale.astype(jnp.float32)[..., None]
    ).reshape(m, h).astype(out_dtype)


def _quantize_prefix_fp8_block(
    x: jax.Array,
    valid_count: jax.Array,
    block_size: int = 128,
    block_m: int = 256,
) -> tuple[jax.Array, jax.Array]:
    """Quantize only the first ``valid_count`` rows of ``x`` to blockwise E4M3.

    Avoids spending VPU/HBM bandwidth on the padded tail of ``[cap, H]``
    ``ragged_all_to_all`` buffers when ``total_recv << cap`` (e.g. 4K of 32K).
    Rows at index ``>= ceil(valid_count / block_m) * block_m`` stay zero/one
    and are never read by ``ragged_all_to_all``.
    """
    m, h = x.shape
    if m <= block_m or m % block_m != 0:
        return _quantize_rows_fp8_block(x, block_size=block_size)
    nb = h // block_size
    vc = jnp.clip(valid_count.reshape(()).astype(jnp.int32), 0, m)
    nblk = (vc + jnp.int32(block_m - 1)) // jnp.int32(block_m)
    q0 = jnp.zeros((m, h), dtype=jnp.int8)
    s0 = jnp.ones((m, nb), dtype=jnp.bfloat16)

    def _body(bi, carry):
        q_acc, s_acc = carry
        row = bi * jnp.int32(block_m)
        xb = lax.dynamic_slice(x, (row, 0), (block_m, h))
        qb, sb = _quantize_rows_fp8_block(xb, block_size=block_size)
        q_acc = lax.dynamic_update_slice(q_acc, qb, (row, 0))
        s_acc = lax.dynamic_update_slice(s_acc, sb, (row, 0))
        return q_acc, s_acc

    return lax.fori_loop(jnp.int32(0), nblk, _body, (q0, s0))


def _dequantize_prefix_fp8_block(
    q_i8: jax.Array,
    scale: jax.Array,
    valid_count: jax.Array,
    out_dtype: jnp.dtype,
    block_size: int = 128,
    block_m: int = 256,
) -> jax.Array:
    """Dequantize only the first ``valid_count`` rows of ``(q_i8, scale)``."""
    m, h = q_i8.shape
    if m <= block_m or m % block_m != 0:
        return _dequantize_rows_fp8_block(
            q_i8, scale, out_dtype, block_size=block_size
        )
    nb = h // block_size
    vc = jnp.clip(valid_count.reshape(()).astype(jnp.int32), 0, m)
    nblk = (vc + jnp.int32(block_m - 1)) // jnp.int32(block_m)
    out0 = jnp.zeros((m, h), dtype=out_dtype)

    def _body(bi, out_acc):
        row = bi * jnp.int32(block_m)
        qb = lax.dynamic_slice(q_i8, (row, 0), (block_m, h))
        sb = lax.dynamic_slice(scale, (row, 0), (block_m, nb))
        ob = _dequantize_rows_fp8_block(qb, sb, out_dtype, block_size=block_size)
        return lax.dynamic_update_slice(out_acc, ob, (row, 0))

    return lax.fori_loop(jnp.int32(0), nblk, _body, out0)


_ERGO_HIST_STATE: dict[str, Any] = {}


def _maybe_log_ergo_expert_hist(
    all_e_counts: jax.Array | None,
    ep_to_mesh_arr: jax.Array,
    my_ep_rank: jax.Array | None,
    *,
    t_sp: int,
    e_tot: int,
    ep_num_replicas: int,
    chunks_per_layer: int = 1,
) -> None:
    """Opt-in per-layer global expert routing histogram logger for static EPLB.

    Active ONLY when ``ERGO_LOG_EXPERT_HIST_DIR`` is non-empty and
    ``t_sp >= ERGO_LOG_EXPERT_HIST_MIN_T`` (default 64) with ``ep_num_replicas == 1``.
    Zero ops are emitted into the JAX graph when disabled.

    Touch ``<dir>/RESET`` at any time (e.g., right after precompile finishes)
    to zero accumulators and collect pure AgentX prefill statistics.
    """
    hist_dir = os.environ.get("ERGO_LOG_EXPERT_HIST_DIR", "").strip()
    if not hist_dir or all_e_counts is None or ep_num_replicas != 1:
        return
    min_t = int(os.environ.get("ERGO_LOG_EXPERT_HIST_MIN_T", "64"))
    if t_sp < min_t:
        return

    num_moe_layers = int(os.environ.get("ERGO_LOG_EXPERT_HIST_NUM_LAYERS", "63"))
    first_layer = int(os.environ.get("ERGO_LOG_EXPERT_HIST_FIRST_LAYER", "1"))
    flush_every = max(1, int(os.environ.get("ERGO_LOG_EXPERT_HIST_FLUSH_STEPS", "20")))

    # all_e_counts is [grp, grp, local_e] (or [2, grp, grp, local_e] for tbo2)
    # where the destination axis is indexed by mesh slot. Re-index by
    # ep_to_mesh_arr so the flattened [e_tot] vector is in exact logical
    # checkpoint expert order 0..e_tot-1.
    if all_e_counts.ndim == 4:
        counts_by_slot = jnp.sum(all_e_counts, axis=(0, 1), dtype=jnp.int32)
    else:
        counts_by_slot = jnp.sum(all_e_counts, axis=0, dtype=jnp.int32)
    logical_counts = counts_by_slot[ep_to_mesh_arr].reshape(-1)
    rank_val = (
        my_ep_rank.reshape(()).astype(jnp.int32)
        if my_ep_rank is not None
        else jnp.int32(0)
    )

    def _host_record(counts_np, rank_np):
        if int(rank_np) != 0:
            return
        total = int(counts_np.sum())
        if total <= 0:
            return
        import json as _json
        from pathlib import Path as _Path

        d = _Path(hist_dir)
        state = _ERGO_HIST_STATE.get(hist_dir)
        reset_flag = d / "RESET"
        if state is None or reset_flag.exists():
            d.mkdir(parents=True, exist_ok=True)
            if reset_flag.exists():
                try:
                    reset_flag.unlink()
                except OSError:
                    pass
            state = {
                "call_idx": 0,
                "steps": 0,
                "num_experts": int(e_tot),
                "layers": {
                    str(first_layer + i): [0] * int(e_tot)
                    for i in range(num_moe_layers)
                },
            }
            _ERGO_HIST_STATE[hist_dir] = state

        layer_offset = (state["call_idx"] // chunks_per_layer) % num_moe_layers
        layer_key = str(first_layer + layer_offset)
        acc = state["layers"][layer_key]
        vals = counts_np.tolist()
        for i in range(len(vals)):
            acc[i] += int(vals[i])
        state["call_idx"] += 1
        if state["call_idx"] % (num_moe_layers * chunks_per_layer) == 0:
            state["steps"] += 1
            if state["steps"] % flush_every == 0 or state["steps"] in (1, 5, 10):
                out_path = d / "hist_rank0.json"
                tmp_path = d / "hist_rank0.json.tmp"
                tmp_path.write_text(
                    _json.dumps(
                        {
                            "num_experts": state["num_experts"],
                            "num_moe_layers": num_moe_layers,
                            "first_moe_layer": first_layer,
                            "steps": state["steps"],
                            "layers": state["layers"],
                        },
                        separators=(",", ":"),
                    )
                )
                os.replace(tmp_path, out_path)

    jax.debug.callback(_host_record, logical_counts, rank_val)


def ergo_ep_ragged_a2a_moe_body(
    x_sp: jax.Array,
    w_sp: jax.Array,
    ids_sp: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array | None,
    w2_scale: jax.Array | None,
    norm_scale: jax.Array,
    *,
    axis_name: str,
    ep_size: int,
    ep_to_mesh: tuple[int, ...],
    eps: float = 1e-12,
    cap_factor: int = 8,
    use_sparse_core: bool = True,
    fp8_mode: int = 0,
    fp8_block_size: int = 128,
    ep_num_replicas: int = 1,
    my_ep_rank: jax.Array | None = None,
    submesh_r2: bool | None = None,
) -> jax.Array:
    """Token-routed EP MoE via symmetric ``jax.lax.ragged_all_to_all``.

    Designed to be wrapped in ``jax.shard_map(..., mesh=ep_mesh)`` over all
    ``ep_size`` ranks with sequence-parallel token slices ``x_sp [t_sp, H]``
    (zero duplicate tokens across TP ranks). Cuts ``DP=16 x TP=2`` prefill ICI
    bytes by ~3.87x in BF16 (``fp8_mode=0``); ``fp8_mode=1`` adds block-128
    E4M3 dispatch (-24% total bytes); ``fp8_mode=2`` adds E4M3 dispatch +
    combine (-48.5% total bytes).
    """
    if (
        w1_scale is not None
        and w1_scale.ndim == 3
        and w1_scale.dtype != jnp.uint8
        and not (w1_scale.dtype == jnp.float32 and w1_scale.shape[1] % 8 == 0)
    ):
        w1_scale = jnp.expand_dims(w1_scale, 2)
    if (
        w2_scale is not None
        and w2_scale.ndim == 3
        and w2_scale.dtype != jnp.uint8
        and not (w2_scale.dtype == jnp.float32 and w2_scale.shape[1] % 8 == 0)
    ):
        w2_scale = jnp.expand_dims(w2_scale, 2)

    t_sp, hidden_size = x_sp.shape
    use_fp8_dispatch = (
        fp8_mode >= 1
        and x_sp.dtype == jnp.bfloat16
        and hidden_size % fp8_block_size == 0
    )
    use_fp8_combine = (
        fp8_mode >= 2
        and x_sp.dtype == jnp.bfloat16
        and hidden_size % fp8_block_size == 0
    )
    top_k = ids_sp.shape[1]
    local_e = w1.shape[0]
    n_prim = local_e // ep_num_replicas
    e_tot = ep_size * n_prim
    m_local = t_sp * top_k
    use_submesh_r2 = (
        ep_num_replicas == 2
        and ep_size >= 2
        and ep_size % 2 == 0
        and my_ep_rank is not None
        and (_env_ergo_ep_submesh_r2() if submesh_r2 is None else bool(submesh_r2))
    )
    grp_size = ep_size // 2 if use_submesh_r2 else ep_size
    # Respect explicit cap_factor on both EP=16 and EP=32 (avoid clamping up to
    # ep_size * t_sp = 4 * m_local on EP=32 when the caller requests cap_factor=2..3).
    cap = min(grp_size * m_local, max(cap_factor * m_local, m_local))

    ids_flat = ids_sp.reshape(-1).astype(jnp.int32)
    w_flat = w_sp.reshape(-1).astype(jnp.float32)
    valid = (ids_flat >= 0) & (ids_flat < e_tot) & (w_flat != 0.0)
    safe_ids = jnp.where(valid, ids_flat, 0)

    ep_to_mesh_arr = jnp.asarray(ep_to_mesh, dtype=jnp.int32)
    a2a_groups: list[list[int]] | None = None
    if use_submesh_r2:
        # Mirror-replicated half-cubes (e.g. two 2x2x2 EP=16 cubes inside 2x2x4):
        # 100% of routes stay inside the caller's own half-cube -> 0 bytes and
        # 0 collective barriers cross the unwrapped center Z-cut (2x bisection BW!).
        half_ep = grp_size
        g0 = sorted(ep_to_mesh[r] for r in range(half_ep))
        g1 = sorted(ep_to_mesh[r] for r in range(half_ep, ep_size))
        a2a_groups = [g0, g1]
        mesh_to_slot = {m: i for i, m in enumerate(g0)}
        mesh_to_slot.update({m: i for i, m in enumerate(g1)})
        ep_to_slot_arr = jnp.asarray(
            [mesh_to_slot[ep_to_mesh[r]] for r in range(ep_size)], dtype=jnp.int32
        )
        r_me = my_ep_rank.reshape(()).astype(jnp.int32)
        my_half = r_me // jnp.int32(half_ep)
        my_slot = ep_to_slot_arr[r_me]
        prim_owner = safe_ids // jnp.int32(n_prim)
        in_my_half = (prim_owner // jnp.int32(half_ep)) == my_half
        target_ep = jnp.where(
            in_my_half, prim_owner, (prim_owner + jnp.int32(half_ep)) % jnp.int32(ep_size)
        )
        dst_slot = ep_to_slot_arr[target_ep]
        dst_local_e = jnp.where(
            in_my_half, safe_ids % n_prim, n_prim + (safe_ids % n_prim)
        )
    elif ep_num_replicas > 1:
        # Deterministic 1/R hot-expert load split across orthogonal owner ranks
        # (zero extra ICI; cuts 23x prefill hot-expert skew by R and allows
        # smaller CAP_FACTOR with exact per-token RMSNorm semantics!).
        rank_off = (
            my_ep_rank.reshape(()).astype(jnp.int32)
            if my_ep_rank is not None
            else jnp.int32(0)
        )
        rep_k = (
            (jnp.arange(m_local, dtype=jnp.int32) // top_k) + rank_off
        ) % ep_num_replicas
        owners_arr = jnp.asarray(
            build_ergo_replica_owners(e_tot, ep_size, ep_num_replicas), dtype=jnp.int32
        )
        dst_slot = ep_to_mesh_arr[owners_arr[safe_ids, rep_k]]
        dst_local_e = rep_k * n_prim + (safe_ids % n_prim)
    else:
        dst_slot = ep_to_mesh_arr[safe_ids // local_e]
        dst_local_e = safe_ids % local_e

    use_no_local_e_ra2a = os.environ.get(
        "ERGO_EP_RAGGED_A2A_NO_LOCAL_E_RA2A", "1"
    ).strip().lower() not in ("", "0", "false", "no", "off")

    # 1. Sort local routes by destination rank slot (and local expert when
    # eliminating the 1D dispatch_local_e ragged_all_to_all, which XLA pads
    # 128x to s32[cap,1,128]); invalid/padded routes go last.
    if use_no_local_e_ra2a:
        num_slot_e = grp_size * local_e
        pair_key = dst_slot * local_e + dst_local_e
        sort_key = jnp.where(valid, pair_key, num_slot_e)
        perm = jnp.argsort(sort_key, stable=False)
        src_tok = perm // top_k
        safe_pair = jnp.where(valid, pair_key, 0)
        send_e_counts = (
            jnp.zeros((num_slot_e,), dtype=jnp.int32)
            .at[safe_pair]
            .add(valid.astype(jnp.int32))
            .reshape(grp_size, local_e)
        )
        send_sizes = jnp.sum(send_e_counts, axis=1, dtype=jnp.int32)
    else:
        sort_key = jnp.where(valid, dst_slot, grp_size)
        perm = jnp.argsort(sort_key, stable=False)
        src_tok = perm // top_k
        send_local_e = dst_local_e[perm]
        send_sizes = jnp.sum(
            jax.nn.one_hot(dst_slot, grp_size, dtype=jnp.int32)
            * valid[:, None].astype(jnp.int32),
            axis=0,
        )
    input_offsets = jnp.cumsum(send_sizes, dtype=jnp.int32) - send_sizes

    # 2. Single metadata all_gather replacing 4 dependent all_to_all barriers
    # (and, when use_no_local_e_ra2a=True, also replacing the 128x-padded
    # s32[cap,1,128] dispatch_local_e ragged_all_to_all + slice_reduce_fusion).
    # Avoid jax.lax.axis_index (emits partitionId, unsupported by torch_tpu SPMD).
    if not use_submesh_r2:
        if my_ep_rank is not None:
            my_slot = ep_to_mesh_arr[my_ep_rank.reshape(()).astype(jnp.int32)]
        else:
            my_slot = jax.lax.axis_index(axis_name)
    if use_no_local_e_ra2a:
        if a2a_groups is not None:
            all_e_counts = jax.lax.all_gather(
                send_e_counts,
                axis_name=axis_name,
                axis=0,
                axis_index_groups=a2a_groups,
            )
        else:
            all_e_counts = jax.lax.all_gather(
                send_e_counts, axis_name=axis_name, axis=0
            )
        all_send = jnp.sum(all_e_counts, axis=2, dtype=jnp.int32)
    elif a2a_groups is not None:
        all_send = jax.lax.all_gather(
            send_sizes, axis_name=axis_name, axis=0, axis_index_groups=a2a_groups
        )
    else:
        all_send = jax.lax.all_gather(send_sizes, axis_name=axis_name, axis=0)
    all_in_off = jnp.cumsum(all_send, axis=1, dtype=jnp.int32) - all_send

    def _ra2a(op, out, io, ss, oo, rs):
        if a2a_groups is not None:
            return jax.lax.ragged_all_to_all(
                op, out, io, ss, oo, rs, axis_name=axis_name, axis_index_groups=a2a_groups
            )
        return jax.lax.ragged_all_to_all(op, out, io, ss, oo, rs, axis_name=axis_name)

    _maybe_log_ergo_expert_hist(
        all_e_counts if use_no_local_e_ra2a else None,
        ep_to_mesh_arr,
        my_ep_rank,
        t_sp=t_sp,
        e_tot=e_tot,
        ep_num_replicas=ep_num_replicas,
    )

    # 3. Prepare local dispatch buffer once (reused across any overflow waves).
    # Silicon crossover on TPU v7x (H=8192): TC gather stays in VMEM up to
    # m_local=4096 (47us vs 101us SC), then spills HBM at m_local>=8192
    # (418us TC vs 11.7-194.6us SC = 2.15x-35.8x faster, +14..25.6 ms/63L).
    use_sc_gather = (
        use_sparse_core
        and m_local >= 8192
        and hidden_size >= 128
        and hidden_size % 128 == 0
        and os.environ.get("ERGO_EP_RAGGED_A2A_SC_GATHER", "1").strip().lower()
        not in ("", "0", "false", "no", "off")
    )
    total_send = jnp.sum(send_sizes, dtype=jnp.int32)
    nb = hidden_size // fp8_block_size if (use_fp8_dispatch or use_fp8_combine) else 0
    if use_fp8_dispatch:
        # Quantize once per unique token (t_sp) before top-k gather (8x less work).
        x_q, x_s = _quantize_rows_fp8_block(x_sp, block_size=fp8_block_size)
        if use_sc_gather:
            send_x_q = ragged_gather_v2(
                x_q, src_tok, jnp.array([0], dtype=jnp.int32), total_send[None]
            )
        else:
            send_x_q = x_q[src_tok]
        send_x_s = x_s[src_tok]
        send_x = None
    else:
        if use_sc_gather and x_sp.dtype in (jnp.bfloat16, jnp.float32):
            send_x = ragged_gather_v2(
                x_sp, src_tok, jnp.array([0], dtype=jnp.int32), total_send[None]
            )
        else:
            send_x = x_sp[src_tok]
        send_x_q = None
        send_x_s = None

    cap_iota = jnp.arange(cap, dtype=jnp.int32)
    group_offset = jnp.array([0], dtype=jnp.int32)
    if use_no_local_e_ra2a:
        my_in_e = all_e_counts[:, my_slot, :]  # [grp_size, local_e]
        in_e_end = jnp.cumsum(my_in_e, axis=1, dtype=jnp.int32)
        in_e_start = in_e_end - my_in_e
        all_recv_me = all_send[:, my_slot]
    else:
        in_e_end = None
        in_e_start = None
        all_recv_me = None

    def _run_wave(rem_in_off, rem_send, ret_state, *, fast_onewave: bool = False):
        if fast_onewave:
            step_recv_off = jnp.cumsum(rem_send, axis=0, dtype=jnp.int32) - rem_send
            step_safe = rem_send
        else:
            step_recv_off_raw = (
                jnp.cumsum(rem_send, axis=0, dtype=jnp.int32) - rem_send
            )
            step_recv_off = jnp.minimum(step_recv_off_raw, jnp.int32(cap))
            step_safe = jnp.maximum(
                jnp.int32(0), jnp.minimum(rem_send, jnp.int32(cap) - step_recv_off)
            )
        step_send_sizes = step_safe[my_slot, :]
        step_recv_sizes = step_safe[:, my_slot]
        step_in_off = jnp.where(
            step_send_sizes > 0, rem_in_off[my_slot, :], jnp.int32(0)
        )
        step_out_off = jnp.where(
            step_send_sizes > 0, step_recv_off[my_slot, :], jnp.int32(0)
        )
        step_recv_off_me = jnp.where(
            step_recv_sizes > 0, step_recv_off[:, my_slot], jnp.int32(0)
        )
        step_comb_out_off = jnp.where(
            step_recv_sizes > 0, rem_in_off[:, my_slot], jnp.int32(0)
        )
        step_total_recv = jnp.sum(step_recv_sizes, dtype=jnp.int32)

        if use_fp8_dispatch:
            recv_x_q = _ra2a(
                send_x_q,
                jnp.zeros((cap, hidden_size), dtype=jnp.int8),
                step_in_off,
                step_send_sizes,
                step_out_off,
                step_recv_sizes,
            )
            recv_x_s = _ra2a(
                send_x_s,
                jnp.ones((cap, nb), dtype=jnp.bfloat16),
                step_in_off,
                step_send_sizes,
                step_out_off,
                step_recv_sizes,
            )
            recv_x = _dequantize_prefix_fp8_block(
                recv_x_q,
                recv_x_s,
                step_total_recv,
                x_sp.dtype,
                block_size=fp8_block_size,
            )
        else:
            recv_x = _ra2a(
                send_x,
                jnp.zeros((cap, hidden_size), dtype=x_sp.dtype),
                step_in_off,
                step_send_sizes,
                step_out_off,
                step_recv_sizes,
            )

        recv_valid = cap_iota < step_total_recv
        if use_no_local_e_ra2a:
            if fast_onewave:
                ends_flat = jnp.cumsum(my_in_e.reshape(-1), dtype=jnp.int32)
            else:
                # Reconstruct exact expert ids for this wave's [lo, hi) slice per
                # sender purely locally from the Step-2 [grp, local_e] counts.
                lo = all_recv_me - rem_send[:, my_slot]
                hi = lo + step_recv_sizes
                step_in_e = jnp.maximum(
                    jnp.int32(0),
                    jnp.minimum(in_e_end, hi[:, None])
                    - jnp.maximum(in_e_start, lo[:, None]),
                )
                ends_flat = jnp.cumsum(step_in_e.reshape(-1), dtype=jnp.int32)
            seg = jnp.searchsorted(ends_flat, cap_iota, side="right")
            recv_local_e = seg % jnp.int32(local_e)
        else:
            recv_local_e = _ra2a(
                send_local_e,
                jnp.full((cap,), local_e, dtype=jnp.int32),
                step_in_off,
                step_send_sizes,
                step_out_off,
                step_recv_sizes,
            )

        # 4. Sort received rows by local expert [0..local_e), run GMM1(relu2)+GMM2+RMSNorm.
        e_key = jnp.where(recv_valid, recv_local_e, local_e)

        revert_e, counts_e = _counting_sort_positions(e_key, local_e + 1)
        if revert_e is not None and counts_e is not None:
            group_sizes = counts_e[:local_e]
            fwd_e = jnp.zeros((cap,), dtype=jnp.int32).at[revert_e].set(
                cap_iota, unique_indices=True
            )
        else:
            fwd_e = jnp.argsort(e_key, stable=False)
            revert_e = jnp.zeros((cap,), dtype=jnp.int32).at[fwd_e].set(
                cap_iota, unique_indices=True
            )
            safe_e = jnp.where(recv_valid, recv_local_e, 0)
            group_sizes = (
                jax.nn.one_hot(safe_e, local_e, dtype=jnp.int32)
                * recv_valid[:, None].astype(jnp.int32)
            ).sum(axis=0)

        if use_sparse_core:
            sorted_x = ragged_gather_v2(
                recv_x, fwd_e, jnp.array([0], dtype=jnp.int32), step_total_recv[None]
            )
        else:
            sorted_x = recv_x[fwd_e]

        # sorted_x is statically sized to `cap = cap_factor * m_local`, while the
        # expected valid row count per EP rank is `m_local = t_sp * top_k`. Pass
        # `expected_m=m_local` so gmm_v2 picks decode bucket_base & streamed dequant
        # for the true avg_g rather than the 3-8x inflated capacity pad.
        gmm1_res = gmm_wrapper(
            sorted_x,
            w1,
            w1_scale,
            None,
            group_sizes,
            group_offset,
            zero_initialize=False,
            fuse_act="relu2_no_mul",
            preferred_element_type=x_sp.dtype,
            expected_m=m_local,
        )
        gmm2_res = gmm_wrapper(
            gmm1_res,
            w2,
            w2_scale,
            None,
            group_sizes,
            group_offset,
            zero_initialize=False,
            preferred_element_type=x_sp.dtype,
            expected_m=m_local,
        )
        normed = expert_major_rms_norm(gmm2_res, norm_scale, group_sizes, eps)

        if use_sparse_core:
            out_recv = ragged_gather_v2(
                normed, revert_e, jnp.array([0], dtype=jnp.int32), step_total_recv[None]
            )
        else:
            out_recv = normed[revert_e]

        # 5. Combine: transpose of dispatch ragged_all_to_all into disjoint slices
        # of `ret_state`, preserving rows written by earlier overflow waves.
        if use_fp8_combine:
            ret_q_acc, ret_s_acc = ret_state
            out_q, out_s = _quantize_prefix_fp8_block(
                out_recv,
                step_total_recv,
                block_size=fp8_block_size,
            )
            ret_q_next = _ra2a(
                out_q,
                ret_q_acc,
                step_recv_off_me,
                step_recv_sizes,
                step_comb_out_off,
                step_send_sizes,
            )
            ret_s_next = _ra2a(
                out_s,
                ret_s_acc,
                step_recv_off_me,
                step_recv_sizes,
                step_comb_out_off,
                step_send_sizes,
            )
            next_ret = (ret_q_next, ret_s_next)
        else:
            next_ret = _ra2a(
                out_recv,
                ret_state,
                step_recv_off_me,
                step_recv_sizes,
                step_comb_out_off,
                step_send_sizes,
            )
        return (rem_in_off + step_safe, rem_send - step_safe, next_ret)

    def _make_ret_init():
        if use_fp8_combine:
            return (
                jnp.zeros((m_local, hidden_size), dtype=jnp.int8),
                jnp.ones((m_local, nb), dtype=jnp.bfloat16),
            )
        return jnp.zeros((m_local, hidden_size), dtype=x_sp.dtype)

    # Strictly dropless MoE routing (default ON): whenever any EP rank receives
    # more than `cap = cap_factor * m_local` rows, drain remaining slices in
    # lockstep waves using the identical global `rem_send` matrix (0 extra
    # metadata collectives, 1 wave in 99.5%+ common case, 0.0 dropped pairs!).
    # At decode buckets (m_local <= 1024, ERGO_EP_RAGGED_A2A_FAST_ONEWAVE=auto),
    # guard a straight-line 1-wave fast path under `lax.cond(all_fit, ...)` to
    # eliminate ~18ms/63L of %while loop-carried copies/fusions (#570) while
    # falling back to `while_loop` whenever any rank overflows `cap`.
    use_dropless = os.environ.get(
        "ERGO_EP_RAGGED_A2A_DROPLESS", "1"
    ).strip().lower() not in ("", "0", "false", "no", "off")
    unroll_w0 = os.environ.get(
        "ERGO_EP_RAGGED_A2A_UNROLL_W0", "0"
    ).strip().lower() not in ("", "0", "false", "no", "off")
    fast_onewave_env = os.environ.get(
        "ERGO_EP_RAGGED_A2A_FAST_ONEWAVE", "auto"
    ).strip().lower()
    use_fast_onewave = fast_onewave_env in ("1", "true", "yes", "always") or (
        fast_onewave_env == "auto" and m_local <= 1024
    )
    if use_dropless and cap < grp_size * m_local:
        if unroll_w0:
            rem_io0, rem_s0, ret_w0 = _run_wave(
                all_in_off, all_send, _make_ret_init()
            )
            _, _, ret_final = jax.lax.cond(
                jnp.any(rem_s0 > 0),
                lambda s: jax.lax.while_loop(
                    lambda st: jnp.any(st[1] > 0),
                    lambda st: _run_wave(st[0], st[1], st[2]),
                    s,
                ),
                lambda s: s,
                (rem_io0, rem_s0, ret_w0),
            )
        elif use_fast_onewave:
            all_fit = jnp.all(
                jnp.sum(all_send, axis=0, dtype=jnp.int32) <= jnp.int32(cap)
            )
            ret_final = jax.lax.cond(
                all_fit,
                lambda _: _run_wave(
                    all_in_off, all_send, _make_ret_init(), fast_onewave=True
                )[2],
                lambda _: jax.lax.while_loop(
                    lambda s: jnp.any(s[1] > 0),
                    lambda s: _run_wave(s[0], s[1], s[2]),
                    (all_in_off, all_send, _make_ret_init()),
                )[2],
                operand=None,
            )
        else:
            _, _, ret_final = jax.lax.while_loop(
                lambda s: jnp.any(s[1] > 0),
                lambda s: _run_wave(s[0], s[1], s[2]),
                (all_in_off, all_send, _make_ret_init()),
            )
    else:
        _, _, ret_final = _run_wave(
            all_in_off, all_send, _make_ret_init(), fast_onewave=True
        )

    if use_fp8_combine:
        returned = _dequantize_rows_fp8_block(
            ret_final[0], ret_final[1], x_sp.dtype, block_size=fp8_block_size
        )
    else:
        returned = ret_final

    # 6. Restore [t_sp, top_k, H] on owner rank and perform FP32 weighted sum.
    inv_perm = jnp.zeros((m_local,), dtype=jnp.int32).at[perm].set(
        jnp.arange(m_local, dtype=jnp.int32), unique_indices=True
    )
    use_sc_combine = (
        use_sparse_core
        and returned.dtype == jnp.bfloat16
        and os.environ.get("ERGO_EP_RAGGED_A2A_SC_COMBINE", "1").strip().lower()
        not in ("", "0", "false", "no", "off")
    )
    if use_sc_combine:
        try:
            tpu_info = pltpu.get_tpu_info()
        except Exception:
            tpu_info = None
        sc_info = get_sparse_core_info(tpu_info)
        if (
            sc_info is not None
            and sc_info.num_lanes == 16
            and returned.shape[-1] % tpu_info.num_lanes == 0
            and returned.size * 4 >= tpu_info.vmem_capacity_bytes * 0.6
        ):
            alignment = token_block_alignment(returned.shape[-1], tpu_info)
            padded_tokens = -(-t_sp // alignment) * alignment
            if t_sp >= alignment and padded_tokens * 2 <= t_sp * 3:
                return ragged_gather_reduce_v3(
                    returned,
                    inv_perm,
                    w_flat,
                    valid,
                    reduce_group_size=top_k,
                ).astype(x_sp.dtype)
    rows_bf16 = returned[inv_perm].reshape(t_sp, top_k, hidden_size)
    valid_2d = valid.reshape(t_sp, top_k)
    weighted = jnp.where(
        valid_2d[:, :, None],
        rows_bf16.astype(jnp.float32) * w_sp[:, :, None].astype(jnp.float32),
        0.0,
    )
    return jnp.sum(weighted, axis=1).astype(x_sp.dtype)


def ergo_ep_ragged_a2a_moe_body_tbo2(
    x_sp: jax.Array,
    w_sp: jax.Array,
    ids_sp: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array | None,
    w2_scale: jax.Array | None,
    norm_scale: jax.Array,
    *,
    axis_name: str,
    ep_size: int,
    ep_to_mesh: tuple[int, ...],
    eps: float = 1e-12,
    cap_factor: int = 8,
    use_sparse_core: bool = True,
    fp8_mode: int = 0,
    fp8_block_size: int = 128,
    ep_num_replicas: int = 1,
    my_ep_rank: jax.Array | None = None,
    submesh_r2: bool | None = None,
) -> jax.Array:
    """Two-Batch Overlap (TBO-2) ping-pong ``ragged_all_to_all`` MoE body.

    Splits ``x_sp [t_sp, H]`` into two equal microbatches ``c0, c1`` of length
    ``t_half = t_sp // 2`` and explicitly interleaves their Wave-0 collectives
    and GMM compute so XLA's Latency Hiding Scheduler overlaps:
      - ONE fused metadata ``all_gather`` for both chunks (1 barrier vs 2),
      - ``dispatch_ra2a(c1)`` in parallel with ``gmm1+gmm2+norm(c0)``,
      - ``combine_ra2a(c0)`` in parallel with ``gmm1+gmm2+norm(c1)``,
      - ``combine_ra2a(c1)`` in parallel with ``sc_combine/weighted_sum(c0)``.

    Strictly 100% dropless: any overflow beyond ``cap = cap_factor * m_half``
    in either microbatch is drained via lockstep ``jax.lax.cond(..., while_loop)``
    with zero dropped pairs (bit-exact parity with ``ergo_ep_ragged_a2a_moe_body``).
    """
    if (
        w1_scale is not None
        and w1_scale.ndim == 3
        and w1_scale.dtype != jnp.uint8
        and not (w1_scale.dtype == jnp.float32 and w1_scale.shape[1] % 8 == 0)
    ):
        w1_scale = jnp.expand_dims(w1_scale, 2)
    if (
        w2_scale is not None
        and w2_scale.ndim == 3
        and w2_scale.dtype != jnp.uint8
        and not (w2_scale.dtype == jnp.float32 and w2_scale.shape[1] % 8 == 0)
    ):
        w2_scale = jnp.expand_dims(w2_scale, 2)

    t_total, hidden_size = x_sp.shape
    assert t_total % 2 == 0 and t_total >= 2
    t_half = t_total // 2
    top_k = ids_sp.shape[1]
    local_e = w1.shape[0]
    n_prim = local_e // ep_num_replicas
    e_tot = ep_size * n_prim
    m_half = t_half * top_k

    use_fp8_dispatch = (
        fp8_mode >= 1
        and x_sp.dtype == jnp.bfloat16
        and hidden_size % fp8_block_size == 0
    )
    use_fp8_combine = (
        fp8_mode >= 2
        and x_sp.dtype == jnp.bfloat16
        and hidden_size % fp8_block_size == 0
    )
    use_submesh_r2 = (
        ep_num_replicas == 2
        and ep_size >= 2
        and ep_size % 2 == 0
        and my_ep_rank is not None
        and (_env_ergo_ep_submesh_r2() if submesh_r2 is None else bool(submesh_r2))
    )
    grp_size = ep_size // 2 if use_submesh_r2 else ep_size
    cap = min(grp_size * m_half, max(cap_factor * m_half, m_half))
    ep_to_mesh_arr = jnp.asarray(ep_to_mesh, dtype=jnp.int32)
    a2a_groups: list[list[int]] | None = None
    if use_submesh_r2:
        half_ep = grp_size
        g0 = sorted(ep_to_mesh[r] for r in range(half_ep))
        g1 = sorted(ep_to_mesh[r] for r in range(half_ep, ep_size))
        a2a_groups = [g0, g1]
        mesh_to_slot = {m: i for i, m in enumerate(g0)}
        mesh_to_slot.update({m: i for i, m in enumerate(g1)})
        ep_to_slot_arr = jnp.asarray(
            [mesh_to_slot[ep_to_mesh[r]] for r in range(ep_size)], dtype=jnp.int32
        )
        r_me = my_ep_rank.reshape(()).astype(jnp.int32)
        my_half = r_me // jnp.int32(half_ep)
        my_slot = ep_to_slot_arr[r_me]
    else:
        if my_ep_rank is not None:
            my_slot = ep_to_mesh_arr[my_ep_rank.reshape(()).astype(jnp.int32)]
        else:
            my_slot = jax.lax.axis_index(axis_name)
        ep_to_slot_arr = None
        my_half = None

    use_no_local_e_ra2a = os.environ.get(
        "ERGO_EP_RAGGED_A2A_NO_LOCAL_E_RA2A", "1"
    ).strip().lower() not in ("", "0", "false", "no", "off")
    use_sc_gather = (
        use_sparse_core
        and m_half >= 8192
        and hidden_size >= 128
        and hidden_size % 128 == 0
        and os.environ.get("ERGO_EP_RAGGED_A2A_SC_GATHER", "1").strip().lower()
        not in ("", "0", "false", "no", "off")
    )
    nb = hidden_size // fp8_block_size if (use_fp8_dispatch or use_fp8_combine) else 0
    owners_arr = (
        jnp.asarray(
            build_ergo_replica_owners(e_tot, ep_size, ep_num_replicas), dtype=jnp.int32
        )
        if (ep_num_replicas > 1 and not use_submesh_r2)
        else None
    )

    def _ra2a(op, out, io, ss, oo, rs):
        if a2a_groups is not None:
            return jax.lax.ragged_all_to_all(
                op, out, io, ss, oo, rs, axis_name=axis_name, axis_index_groups=a2a_groups
            )
        return jax.lax.ragged_all_to_all(op, out, io, ss, oo, rs, axis_name=axis_name)

    def _prep_chunk(xc, wc, idsc, chunk_idx: int):
        ids_flat = idsc.reshape(-1).astype(jnp.int32)
        w_flat = wc.reshape(-1).astype(jnp.float32)
        valid = (ids_flat >= 0) & (ids_flat < e_tot) & (w_flat != 0.0)
        safe_ids = jnp.where(valid, ids_flat, 0)
        if use_submesh_r2:
            assert ep_to_slot_arr is not None and my_half is not None
            prim_owner = safe_ids // jnp.int32(n_prim)
            in_my_half = (prim_owner // jnp.int32(grp_size)) == my_half
            target_ep = jnp.where(
                in_my_half,
                prim_owner,
                (prim_owner + jnp.int32(grp_size)) % jnp.int32(ep_size),
            )
            dst_slot = ep_to_slot_arr[target_ep]
            dst_local_e = jnp.where(
                in_my_half, safe_ids % n_prim, n_prim + (safe_ids % n_prim)
            )
        elif ep_num_replicas > 1:
            assert owners_arr is not None
            rank_off = (
                my_ep_rank.reshape(()).astype(jnp.int32)
                if my_ep_rank is not None
                else jnp.int32(0)
            )
            tok_off = jnp.int32(chunk_idx * t_half)
            rep_k = (
                (tok_off + (jnp.arange(m_half, dtype=jnp.int32) // top_k)) + rank_off
            ) % ep_num_replicas
            dst_slot = ep_to_mesh_arr[owners_arr[safe_ids, rep_k]]
            dst_local_e = rep_k * n_prim + (safe_ids % n_prim)
        else:
            dst_slot = ep_to_mesh_arr[safe_ids // local_e]
            dst_local_e = safe_ids % local_e

        if use_no_local_e_ra2a:
            num_slot_e = grp_size * local_e
            pair_key = dst_slot * local_e + dst_local_e
            sort_key = jnp.where(valid, pair_key, num_slot_e)
            perm = jnp.argsort(sort_key, stable=False)
            src_tok = perm // top_k
            safe_pair = jnp.where(valid, pair_key, 0)
            send_e_counts = (
                jnp.zeros((num_slot_e,), dtype=jnp.int32)
                .at[safe_pair]
                .add(valid.astype(jnp.int32))
                .reshape(grp_size, local_e)
            )
            send_sizes = jnp.sum(send_e_counts, axis=1, dtype=jnp.int32)
            send_local_e = None
        else:
            sort_key = jnp.where(valid, dst_slot, grp_size)
            perm = jnp.argsort(sort_key, stable=False)
            src_tok = perm // top_k
            send_local_e = dst_local_e[perm]
            send_e_counts = None
            send_sizes = jnp.sum(
                jax.nn.one_hot(dst_slot, grp_size, dtype=jnp.int32)
                * valid[:, None].astype(jnp.int32),
                axis=0,
            )

        total_send = jnp.sum(send_sizes, dtype=jnp.int32)
        if use_fp8_dispatch:
            x_q, x_s = _quantize_rows_fp8_block(xc, block_size=fp8_block_size)
            if use_sc_gather:
                send_x_q = ragged_gather_v2(
                    x_q, src_tok, jnp.array([0], dtype=jnp.int32), total_send[None]
                )
            else:
                send_x_q = x_q[src_tok]
            send_x_s = x_s[src_tok]
            send_x = None
        else:
            if use_sc_gather and xc.dtype in (jnp.bfloat16, jnp.float32):
                send_x = ragged_gather_v2(
                    xc, src_tok, jnp.array([0], dtype=jnp.int32), total_send[None]
                )
            else:
                send_x = xc[src_tok]
            send_x_q = None
            send_x_s = None

        return {
            "w_sp": wc,
            "w_flat": w_flat,
            "valid": valid,
            "perm": perm,
            "send_e_counts": send_e_counts,
            "send_sizes": send_sizes,
            "send_local_e": send_local_e,
            "send_x": send_x,
            "send_x_q": send_x_q,
            "send_x_s": send_x_s,
        }

    p0 = _prep_chunk(x_sp[:t_half], w_sp[:t_half], ids_sp[:t_half], 0)
    p1 = _prep_chunk(x_sp[t_half:], w_sp[t_half:], ids_sp[t_half:], 1)

    # Single fused metadata all_gather for BOTH chunks (1 collective barrier).
    if use_no_local_e_ra2a:
        both_e = jnp.stack([p0["send_e_counts"], p1["send_e_counts"]], axis=0)
        if a2a_groups is not None:
            all_both_e = jax.lax.all_gather(
                both_e,
                axis_name=axis_name,
                axis=1,
                axis_index_groups=a2a_groups,
            )
        else:
            all_both_e = jax.lax.all_gather(both_e, axis_name=axis_name, axis=1)
        _maybe_log_ergo_expert_hist(
            all_both_e,
            ep_to_mesh_arr,
            my_ep_rank,
            t_sp=t_total,
            e_tot=e_tot,
            ep_num_replicas=ep_num_replicas,
            chunks_per_layer=1,
        )
        all_e_0, all_e_1 = all_both_e[0], all_both_e[1]
        all_send_0 = jnp.sum(all_e_0, axis=2, dtype=jnp.int32)
        all_send_1 = jnp.sum(all_e_1, axis=2, dtype=jnp.int32)
    else:
        both_s = jnp.stack([p0["send_sizes"], p1["send_sizes"]], axis=0)
        if a2a_groups is not None:
            all_both_s = jax.lax.all_gather(
                both_s,
                axis_name=axis_name,
                axis=1,
                axis_index_groups=a2a_groups,
            )
        else:
            all_both_s = jax.lax.all_gather(both_s, axis_name=axis_name, axis=1)
        all_e_0 = all_e_1 = None
        all_send_0, all_send_1 = all_both_s[0], all_both_s[1]

    for p, all_e, all_send in ((p0, all_e_0, all_send_0), (p1, all_e_1, all_send_1)):
        p["all_send"] = all_send
        p["all_in_off"] = jnp.cumsum(all_send, axis=1, dtype=jnp.int32) - all_send
        if use_no_local_e_ra2a:
            my_in_e = all_e[:, my_slot, :]
            in_e_end = jnp.cumsum(my_in_e, axis=1, dtype=jnp.int32)
            p["in_e_end"] = in_e_end
            p["in_e_start"] = in_e_end - my_in_e
            p["all_recv_me"] = all_send[:, my_slot]
        else:
            p["in_e_end"] = p["in_e_start"] = p["all_recv_me"] = None

    cap_iota = jnp.arange(cap, dtype=jnp.int32)
    group_offset = jnp.array([0], dtype=jnp.int32)

    def _wave_dispatch(p, rem_in_off, rem_send):
        step_recv_off_raw = jnp.cumsum(rem_send, axis=0, dtype=jnp.int32) - rem_send
        step_recv_off = jnp.minimum(step_recv_off_raw, jnp.int32(cap))
        step_safe = jnp.maximum(
            jnp.int32(0), jnp.minimum(rem_send, jnp.int32(cap) - step_recv_off)
        )
        step_send_sizes = step_safe[my_slot, :]
        step_recv_sizes = step_safe[:, my_slot]
        step_in_off = jnp.where(
            step_send_sizes > 0, rem_in_off[my_slot, :], jnp.int32(0)
        )
        step_out_off = jnp.where(
            step_send_sizes > 0, step_recv_off[my_slot, :], jnp.int32(0)
        )
        step_recv_off_me = jnp.where(
            step_recv_sizes > 0, step_recv_off[:, my_slot], jnp.int32(0)
        )
        step_comb_out_off = jnp.where(
            step_recv_sizes > 0, rem_in_off[:, my_slot], jnp.int32(0)
        )
        step_total_recv = jnp.sum(step_recv_sizes, dtype=jnp.int32)

        if use_fp8_dispatch:
            recv_q = _ra2a(
                p["send_x_q"],
                jnp.zeros((cap, hidden_size), dtype=jnp.int8),
                step_in_off,
                step_send_sizes,
                step_out_off,
                step_recv_sizes,
            )
            recv_s = _ra2a(
                p["send_x_s"],
                jnp.ones((cap, nb), dtype=jnp.bfloat16),
                step_in_off,
                step_send_sizes,
                step_out_off,
                step_recv_sizes,
            )
            recv_payload = (recv_q, recv_s)
        else:
            recv_payload = _ra2a(
                p["send_x"],
                jnp.zeros((cap, hidden_size), dtype=x_sp.dtype),
                step_in_off,
                step_send_sizes,
                step_out_off,
                step_recv_sizes,
            )

        recv_local_e_ra2a = None
        if not use_no_local_e_ra2a:
            recv_local_e_ra2a = _ra2a(
                p["send_local_e"],
                jnp.full((cap,), local_e, dtype=jnp.int32),
                step_in_off,
                step_send_sizes,
                step_out_off,
                step_recv_sizes,
            )

        meta = (
            step_safe,
            step_send_sizes,
            step_recv_sizes,
            step_recv_off_me,
            step_comb_out_off,
            step_total_recv,
            rem_send[:, my_slot],
            recv_local_e_ra2a,
        )
        return recv_payload, meta

    def _wave_compute(p, recv_payload, meta):
        (
            _step_safe,
            _step_send_sizes,
            step_recv_sizes,
            _step_recv_off_me,
            _step_comb_out_off,
            step_total_recv,
            rem_recv_me,
            recv_local_e_ra2a,
        ) = meta
        if use_fp8_dispatch:
            recv_x = _dequantize_prefix_fp8_block(
                recv_payload[0],
                recv_payload[1],
                step_total_recv,
                x_sp.dtype,
                block_size=fp8_block_size,
            )
        else:
            recv_x = recv_payload

        recv_valid = cap_iota < step_total_recv
        if use_no_local_e_ra2a:
            lo = p["all_recv_me"] - rem_recv_me
            hi = lo + step_recv_sizes
            step_in_e = jnp.maximum(
                jnp.int32(0),
                jnp.minimum(p["in_e_end"], hi[:, None])
                - jnp.maximum(p["in_e_start"], lo[:, None]),
            )
            ends_flat = jnp.cumsum(step_in_e.reshape(-1), dtype=jnp.int32)
            seg = jnp.searchsorted(ends_flat, cap_iota, side="right")
            recv_local_e = seg % jnp.int32(local_e)
        else:
            recv_local_e = recv_local_e_ra2a

        e_key = jnp.where(recv_valid, recv_local_e, local_e)
        revert_e, counts_e = _counting_sort_positions(e_key, local_e + 1)
        if revert_e is not None and counts_e is not None:
            group_sizes = counts_e[:local_e]
            fwd_e = jnp.zeros((cap,), dtype=jnp.int32).at[revert_e].set(
                cap_iota, unique_indices=True
            )
        else:
            fwd_e = jnp.argsort(e_key, stable=False)
            revert_e = jnp.zeros((cap,), dtype=jnp.int32).at[fwd_e].set(
                cap_iota, unique_indices=True
            )
            safe_e = jnp.where(recv_valid, recv_local_e, 0)
            group_sizes = (
                jax.nn.one_hot(safe_e, local_e, dtype=jnp.int32)
                * recv_valid[:, None].astype(jnp.int32)
            ).sum(axis=0)

        if use_sparse_core:
            sorted_x = ragged_gather_v2(
                recv_x, fwd_e, jnp.array([0], dtype=jnp.int32), step_total_recv[None]
            )
        else:
            sorted_x = recv_x[fwd_e]

        gmm1_res = gmm_wrapper(
            sorted_x,
            w1,
            w1_scale,
            None,
            group_sizes,
            group_offset,
            zero_initialize=False,
            fuse_act="relu2_no_mul",
            preferred_element_type=x_sp.dtype,
            expected_m=m_half,
        )
        gmm2_res = gmm_wrapper(
            gmm1_res,
            w2,
            w2_scale,
            None,
            group_sizes,
            group_offset,
            zero_initialize=False,
            preferred_element_type=x_sp.dtype,
            expected_m=m_half,
        )
        normed = expert_major_rms_norm(gmm2_res, norm_scale, group_sizes, eps)
        if use_sparse_core:
            out_recv = ragged_gather_v2(
                normed, revert_e, jnp.array([0], dtype=jnp.int32), step_total_recv[None]
            )
        else:
            out_recv = normed[revert_e]
        return out_recv

    def _wave_combine(out_recv, rem_in_off, rem_send, ret_state, meta):
        (
            step_safe,
            step_send_sizes,
            step_recv_sizes,
            step_recv_off_me,
            step_comb_out_off,
            step_total_recv,
            _rem_recv_me,
            _recv_local_e_ra2a,
        ) = meta
        if use_fp8_combine:
            ret_q_acc, ret_s_acc = ret_state
            out_q, out_s = _quantize_prefix_fp8_block(
                out_recv, step_total_recv, block_size=fp8_block_size
            )
            ret_q_next = _ra2a(
                out_q,
                ret_q_acc,
                step_recv_off_me,
                step_recv_sizes,
                step_comb_out_off,
                step_send_sizes,
            )
            ret_s_next = _ra2a(
                out_s,
                ret_s_acc,
                step_recv_off_me,
                step_recv_sizes,
                step_comb_out_off,
                step_send_sizes,
            )
            next_ret = (ret_q_next, ret_s_next)
        else:
            next_ret = _ra2a(
                out_recv,
                ret_state,
                step_recv_off_me,
                step_recv_sizes,
                step_comb_out_off,
                step_send_sizes,
            )
        return (rem_in_off + step_safe, rem_send - step_safe, next_ret)

    def _run_full_wave(p, st):
        rem_io, rem_s, ret_st = st
        recv_p, meta = _wave_dispatch(p, rem_io, rem_s)
        out_r = _wave_compute(p, recv_p, meta)
        return _wave_combine(out_r, rem_io, rem_s, ret_st, meta)

    def _make_ret_init():
        if use_fp8_combine:
            return (
                jnp.zeros((m_half, hidden_size), dtype=jnp.int8),
                jnp.ones((m_half, nb), dtype=jnp.bfloat16),
            )
        return jnp.zeros((m_half, hidden_size), dtype=x_sp.dtype)

    # Wave 0: explicit ping-pong interleave exposing independent collectives
    # and GMM compute to XLA's Latency Hiding Scheduler:
    #   dispatch(c0) -> [dispatch(c1) || compute(c0)]
    #                -> [combine(c0)  || compute(c1)]
    #                -> [combine(c1)  || finalize(c0)]
    ret0_init = _make_ret_init()
    ret1_init = _make_ret_init()
    recv0, meta0 = _wave_dispatch(p0, p0["all_in_off"], p0["all_send"])
    recv1, meta1 = _wave_dispatch(p1, p1["all_in_off"], p1["all_send"])
    out_recv0 = _wave_compute(p0, recv0, meta0)
    st0 = _wave_combine(out_recv0, p0["all_in_off"], p0["all_send"], ret0_init, meta0)
    out_recv1 = _wave_compute(p1, recv1, meta1)
    st1 = _wave_combine(out_recv1, p1["all_in_off"], p1["all_send"], ret1_init, meta1)

    # Strictly 100% dropless overflow draining for either microbatch.
    use_dropless = os.environ.get(
        "ERGO_EP_RAGGED_A2A_DROPLESS", "1"
    ).strip().lower() not in ("", "0", "false", "no", "off")
    if use_dropless and cap < grp_size * m_half:
        st0 = jax.lax.cond(
            jnp.any(st0[1] > 0),
            lambda s: jax.lax.while_loop(
                lambda cur: jnp.any(cur[1] > 0),
                lambda cur: _run_full_wave(p0, cur),
                s,
            ),
            lambda s: s,
            st0,
        )
        st1 = jax.lax.cond(
            jnp.any(st1[1] > 0),
            lambda s: jax.lax.while_loop(
                lambda cur: jnp.any(cur[1] > 0),
                lambda cur: _run_full_wave(p1, cur),
                s,
            ),
            lambda s: s,
            st1,
        )

    use_sc_combine = (
        use_sparse_core
        and x_sp.dtype == jnp.bfloat16
        and os.environ.get("ERGO_EP_RAGGED_A2A_SC_COMBINE", "1").strip().lower()
        not in ("", "0", "false", "no", "off")
    )
    try:
        tpu_info = pltpu.get_tpu_info() if use_sc_combine else None
    except Exception:
        tpu_info = None
    sc_info = get_sparse_core_info(tpu_info) if tpu_info is not None else None

    def _finalize(p, ret_final):
        if use_fp8_combine:
            returned = _dequantize_rows_fp8_block(
                ret_final[0], ret_final[1], x_sp.dtype, block_size=fp8_block_size
            )
        else:
            returned = ret_final
        inv_perm = jnp.zeros((m_half,), dtype=jnp.int32).at[p["perm"]].set(
            jnp.arange(m_half, dtype=jnp.int32), unique_indices=True
        )
        if (
            use_sc_combine
            and sc_info is not None
            and sc_info.num_lanes == 16
            and returned.shape[-1] % tpu_info.num_lanes == 0
            and returned.size * 4 >= tpu_info.vmem_capacity_bytes * 0.6
        ):
            alignment = token_block_alignment(returned.shape[-1], tpu_info)
            padded_tokens = -(-t_half // alignment) * alignment
            if t_half >= alignment and padded_tokens * 2 <= t_half * 3:
                return ragged_gather_reduce_v3(
                    returned,
                    inv_perm,
                    p["w_flat"],
                    p["valid"],
                    reduce_group_size=top_k,
                ).astype(x_sp.dtype)
        rows_bf16 = returned[inv_perm].reshape(t_half, top_k, hidden_size)
        valid_2d = p["valid"].reshape(t_half, top_k)
        weighted = jnp.where(
            valid_2d[:, :, None],
            rows_bf16.astype(jnp.float32) * p["w_sp"][:, :, None].astype(jnp.float32),
            0.0,
        )
        return jnp.sum(weighted, axis=1).astype(x_sp.dtype)

    out0 = _finalize(p0, st0[2])
    out1 = _finalize(p1, st1[2])
    return jnp.concatenate([out0, out1], axis=0)
