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
# Provenance: model-owned copy of
#   src/vllm_torchtpu/layers/core/fused_moe_gmm.py
#   (reference at 2da662afb2f6a7). Qwen3.8 non-EP changes:
#   non-EP packed-sort permute, SparseCore sc_padded/sc_fp8 gather,
#   expert-range chunked dispatch, bucket/experts_per_visit=2/fused-MLP
#   dispatch, packed & dense/presorted SparseCore combine, and explicit
#   static config arguments (no global envs read).

import dataclasses
import functools
from collections.abc import Callable
from typing import Required, TypedDict

import jax
from jax import numpy as jnp
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.experimental.moe_dense_expert import (
    can_use_dense_expert,
    dense_expert_moe,
)
from vllm_torchtpu.kernels.sparse_core.ragged_gather_reduce import (
    ragged_gather_reduce as ragged_gather_reduce_v1,
)
from vllm_torchtpu.kernels.sparse_core.ragged_gather_reduce_v2.wrapper import (
    ragged_gather_reduce_v2,
)
from vllm_torchtpu.kernels.sparse_core.support import get_sparse_core_info
from vllm_torchtpu.logger import init_logger

from ... import envs
from . import tc_gather_reduce as tc_combine
from .gmm_v2 import (
    LHS_QUANT_BLOCK,
    Dimensions,
    InputConfigs,
    TileFn,
    TileSizes,
    calculate_tiling,
    get_packing_factor,
    gmm_mlp_v2,
    gmm_v2,
    pack_fp8_rows,
)
from .ragged_gather_reduce_v3 import (
    packed_gather_words,
    token_block_alignment,
)
from .ragged_gather_reduce_v3 import (
    ragged_gather_reduce as ragged_gather_reduce_v3,
)
from .ragged_gather_v2 import padded_gather_rows, ragged_gather_v2

logger = init_logger(__name__)


def _select_ragged_gather_reduce(version: str) -> Callable[..., jax.Array]:
    return {
        "v1": ragged_gather_reduce_v1,
        "v2": ragged_gather_reduce_v2,
        "v3": ragged_gather_reduce_v3,
    }[version]


# The EP combine uses v2 in this model-owned copy; the non-EP combine in
# moe_gmm selects ragged_gather_reduce_v3 directly.
ragged_gather_reduce = _select_ragged_gather_reduce("v2")

_ONEHOT_AUTO_CAP = 512
# Stock defaults matching shared fused_moe_gmm.py; callers may override
# dense_expert_threshold per call without importing global envs.
_DENSE_EXPERT_THRESHOLD = 0
_SINGLE_SORT = True
_COUNTING_SORT = True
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


def _chunk_row_align(dtype: jnp.dtype) -> int:
    """Row alignment of each dispatch chunk's output rows (the activation
    dtype's sublane block) so consecutive chunks never share a sublane group."""
    try:
        return pltpu.get_tpu_info().get_sublane_tiling(jnp.dtype(dtype))
    except ValueError:
        return 16


def resolve_onehot_permute_threshold(explicit: int | None = None) -> int:
    """Routed-row count at/below which MoE permute+combine run as TensorCore
    one-hot matmuls instead of the SparseCore gather/reduce kernels.

    Auto (``explicit`` is None or negative) resolves to
    ``min(SC block rows - 1, _ONEHOT_AUTO_CAP)`` on SparseCore TPUs and 0
    elsewhere. A non-negative ``explicit`` value wins: 0 disables the one-hot
    path, a positive value forces that threshold.
    """
    if explicit is not None and explicit >= 0:
        return explicit
    sc_info = get_sparse_core_info()
    if sc_info is None:
        return 0
    block_rows = sc_info.num_lanes * sc_info.num_cores * sc_info.num_subcores
    threshold = min(block_rows - 1, _ONEHOT_AUTO_CAP)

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


class _MlpKwargs(TypedDict, total=False):
    fuse_act: Required[str]
    rhs_quant_dtype: jnp.dtype | None
    bucket: int
    experts_per_visit: int
    pack_out: bool
    lhs_packed_dtype: jnp.dtype | None


class _CombineEligibilityKwargs(TypedDict):
    use_sparse_core: bool
    use_ep: bool
    topk: int
    num_routes: int
    onehot_moe_permute_threshold: int
    num_tokens: int


@functools.cache
def tiling_with_bucket(bucket: int) -> TileFn:
    """Default ``gmm_v2`` tiling with a row-bucket base of ``bucket`` rows when
    single-K, finer than the default, and dividing ``tile_m``."""

    def tiling(
        dims: Dimensions,
        lhs_cfgs: InputConfigs,
        rhs_cfgs: InputConfigs,
        vmem_limit_bytes: int,
        fuse_act: str | None = None,
    ) -> TileSizes:
        t = calculate_tiling(dims, lhs_cfgs, rhs_cfgs, vmem_limit_bytes, fuse_act)
        if (
            not bucket
            or t.tile_k < dims.size_k
            or bucket >= t.bucket_base
            or t.tile_m % bucket
        ):
            return t
        return dataclasses.replace(t, bucket_base=bucket)

    return tiling


def gmm_wrapper(
    lhs: jax.Array,
    rhs: jax.Array,
    rhs_scale: jax.Array | None,
    rhs_bias: jax.Array | None,
    group_sizes: jax.Array,
    group_offset: jax.Array,
    zero_initialize: bool = False,
    fuse_act: str | None = None,
    preferred_element_type: jnp.dtype | None = None,
    rhs_quant_dtype: jnp.dtype | None = None,
    experts_per_visit: int = 1,
    pack_out: bool = False,
    bucket: int = 0,
    lhs_packed_dtype: jnp.dtype | None = None,
) -> jax.Array:
    # fp4 weights: keep bf16 activations. Quantizing activations to fp8 collapses
    # fp4 accuracy (error compounds across MoE layers) with no decode speedup
    # (decode is weight-HBM-bound). fp8/int4 weights keep the default fp8 act.
    is_fp4_weight = (
        jnp.issubdtype(rhs.dtype, jnp.floating)
        and jax.dtypes.itemsize_bits(rhs.dtype) == 4
    )
    # Four-expert visits are validated only in the fused MLP (gmm_mlp_v2); the
    # unfused GMMs visit two experts (same output bits).
    experts_per_visit = min(experts_per_visit, 2)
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
        maybe_quantize_lhs=not is_fp4_weight,
        rhs_quant_dtype=rhs_quant_dtype,
        **({"tile_info": tiling_with_bucket(bucket)} if bucket else {}),
        **({"experts_per_visit": experts_per_visit} if experts_per_visit > 1 else {}),
        **({"pack_out": True} if pack_out else {}),
        **(
            {"lhs_packed_dtype": lhs_packed_dtype}
            if lhs_packed_dtype is not None
            else {}
        ),
    )


def mlp_wrapper(
    x: jax.Array,
    w1: jax.Array,
    w1_scale: jax.Array | None,
    w2: jax.Array,
    w2_scale: jax.Array | None,
    group_sizes: jax.Array,
    *,
    fuse_act: str,
    rhs_quant_dtype: jnp.dtype | None = None,
    bucket: int = 0,
    experts_per_visit: int = 1,
    pack_out: bool = False,
    lhs_packed_dtype: jnp.dtype | None = None,
    out_buffer: jax.Array | None = None,
    out_row_offset: jax.Array | int | None = None,
    chunk_epilogue: int | str | None = None,
    window_rows: int | str | None = None,
    rhs_lookahead: bool | None = None,
) -> jax.Array:
    """Both non-EP GMMs as one fused expert-MLP kernel (``gmm_v2.gmm_mlp_v2``,
    ``nonep_fused_mlp``): bit-identical to gmm_wrapper(gmm_wrapper(x, w1,
    fuse_act), w2) with the same tiling. Raises ValueError where the two GMMs'
    tilings cannot share one pipeline (the caller falls back).

    ``chunk_epilogue``: ``gmm_mlp_v2`` mode (0 to 3); None reads
    ``TPU_MOE_NONEP_GMM_CHUNK_EPILOGUE``. ``window_rows``: ``gmm_mlp_v2`` row
    window; None reads ``TPU_MOE_NONEP_GMM_WINDOW_ROWS``. ``rhs_lookahead``:
    ``gmm_mlp_v2``'s; None reads ``TPU_MOE_NONEP_GMM_LOOKAHEAD``.
    """
    if chunk_epilogue is None:
        chunk_epilogue = envs.TPU_MOE_NONEP_GMM_CHUNK_EPILOGUE
    if window_rows is None:
        window_rows = envs.TPU_MOE_NONEP_GMM_WINDOW_ROWS
    if rhs_lookahead is None:
        rhs_lookahead = envs.TPU_MOE_NONEP_GMM_LOOKAHEAD
    chunk_epilogue_int = int(chunk_epilogue)
    window_rows_int = int(window_rows)
    if chunk_epilogue_int:
        logger.info_once(
            "Fused expert MLP chunk epilogue mode %s.",
            chunk_epilogue_int,
            scope="process",
        )
    tile_info = tiling_with_bucket(bucket) if bucket else None
    extra: dict[str, int] = {}
    if chunk_epilogue_int:
        extra["chunk_epilogue"] = chunk_epilogue_int
    if window_rows_int:
        extra["window_rows"] = window_rows_int
    if rhs_lookahead:
        extra["rhs_lookahead"] = True
    return gmm_mlp_v2(
        x,
        w1,
        w2,
        group_sizes,
        w1_scale,
        w2_scale,
        fuse_act=fuse_act,
        tile_info1=tile_info,
        tile_info2=tile_info,
        rhs_quant_dtype=rhs_quant_dtype,
        pack_out=pack_out,
        experts_per_visit=experts_per_visit,
        lhs_packed_dtype=lhs_packed_dtype,
        out_buffer=out_buffer,
        out_row_offset=out_row_offset if out_buffer is not None else None,
        **extra,
    )


def nonep_chunked_mlp(
    src: jax.Array,
    token_indices_sorted: jax.Array,
    group_sizes: jax.Array,
    argsort_revert_indices: jax.Array,
    w1: jax.Array,
    w1_scale: jax.Array | None,
    w2: jax.Array,
    w2_scale: jax.Array | None,
    *,
    chunks: int,
    copy_mode: str,
    mlp_kw: _MlpKwargs,
    route_bounds: jax.Array | None = None,
    bounds: tuple[int, ...] | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Gather and run the fused expert MLP in ``chunks`` expert-range chunks so
    SparseCore gathers chunk k+1 while TensorCore runs chunk k's GMMs.

    Chunk k covers experts ``[bounds[k], bounds[k + 1])`` (default
    ``nonep_chunk_bounds(E, chunks)``). Output rows land at
    ``R_k = sum_{j < k} align(n_j, sublane)`` inside one aliased output buffer,
    and ``argsort_revert_indices`` is shifted by ``R_k - start_k`` so every
    route reads the exact same output row.

    route_bounds (optional, int32[chunks]): the valid routes below each chunk's
    end expert, the values of cumsum(group_sizes) there, counted straight from
    the routing (nonep_chunk_route_bounds) so the gathers do not wait for the
    group-size reduce.
    """
    e = group_sizes.shape[0]
    lhs_packed_dtype = mlp_kw.get("lhs_packed_dtype")
    act_dtype = src.dtype if lhs_packed_dtype is None else jnp.dtype(lhs_packed_dtype)
    a = _chunk_row_align(act_dtype)
    if bounds is None:
        bounds = nonep_chunk_bounds(e, chunks)
    assert len(bounds) == chunks + 1 and bounds[0] == 0 and bounds[-1] == e, bounds
    if route_bounds is None:
        csum = jnp.cumsum(group_sizes, dtype=jnp.int32)
        ends = [csum[b - 1] for b in bounds[1:]]
    else:
        ends = [route_bounds[k] for k in range(chunks)]
    zero = jnp.zeros((), jnp.int32)
    starts = [zero] + ends[:-1]
    ns = [ends[k] - starts[k] for k in range(chunks)]
    pads = [(-ns[k]) % a for k in range(chunks - 1)] + [zero]
    offs: list[jax.Array] = []
    r = zero
    for k in range(chunks):
        offs.append(r)
        r = r + ns[k] + pads[k]
    # Spare rows for the alignment gaps regardless of the kernel's row blocking.
    idx = jnp.pad(token_indices_sorted, (0, a * chunks))
    experts = jnp.arange(e, dtype=jnp.int32)
    out: jax.Array | None = None
    for k in range(chunks):
        x_k = ragged_gather_v2(
            src,
            jnp.roll(idx, -starts[k]),
            jnp.array([0], jnp.int32),
            ns[k][None],
            trim_rows=False,
            copy_mode=copy_mode,
        )
        in_chunk = (experts >= bounds[k]) & (experts < bounds[k + 1])
        sizes_k = jnp.where(in_chunk, group_sizes, 0)
        if out is None:
            out = mlp_wrapper(
                x_k,
                w1,
                w1_scale,
                w2,
                w2_scale,
                sizes_k,
                fuse_act=mlp_kw["fuse_act"],
                rhs_quant_dtype=mlp_kw.get("rhs_quant_dtype"),
                bucket=mlp_kw.get("bucket", 0),
                experts_per_visit=mlp_kw.get("experts_per_visit", 1),
                pack_out=mlp_kw.get("pack_out", False),
                lhs_packed_dtype=mlp_kw.get("lhs_packed_dtype"),
            )
        else:
            out = mlp_wrapper(
                x_k,
                w1,
                w1_scale,
                w2,
                w2_scale,
                sizes_k,
                out_buffer=out,
                out_row_offset=offs[k],
                fuse_act=mlp_kw["fuse_act"],
                rhs_quant_dtype=mlp_kw.get("rhs_quant_dtype"),
                bucket=mlp_kw.get("bucket", 0),
                experts_per_visit=mlp_kw.get("experts_per_visit", 1),
                pack_out=mlp_kw.get("pack_out", False),
                lhs_packed_dtype=mlp_kw.get("lhs_packed_dtype"),
            )
    assert out is not None
    chunk_of = jnp.searchsorted(
        jnp.stack(starts[1:]), argsort_revert_indices, side="right"
    )
    delta = jnp.stack([offs[k] - starts[k] for k in range(chunks)])
    return out, (argsort_revert_indices + delta[chunk_of]).astype(
        argsort_revert_indices.dtype
    )


def nonep_chunk_bounds(
    num_experts: int, chunks: int, chunk0_experts: int = 0, align: int = 1
) -> tuple[int, ...]:
    """Expert bounds of the dispatch chunks: an even split, or chunk 0 holding
    chunk0_experts (TPU_MOE_NONEP_CHUNK0_EXPERTS) and the rest split evenly,
    inner bounds rounded down to `align` (whole multi-expert visits). A smaller
    first chunk shortens the exposed first gather; each later gather still runs
    under the previous chunk's GMMs."""
    if not chunk0_experts or chunks < 2:
        return tuple(k * num_experts // chunks for k in range(chunks + 1))
    if not 0 < chunk0_experts < num_experts:
        raise ValueError(f"chunk0_experts={chunk0_experts}: not in (0, {num_experts})")
    rest = num_experts - chunk0_experts
    inner = [chunk0_experts + k * rest // (chunks - 1) for k in range(chunks - 1)]
    return (0,) + tuple(b // align * align for b in inner) + (num_experts,)


def nonep_chunk_route_bounds(
    topk_ids_flat: jax.Array, valid_mask_flat: jax.Array, bounds: tuple[int, ...]
) -> jax.Array:
    """int32[chunks]: the valid routes to experts below each dispatch chunk's end
    expert, equal to cumsum(group_sizes) there (TPU_MOE_NONEP_ROUTE_BOUNDS). A
    compare-and-count over the routes: the chunk gathers can start without the
    group-size reduce, which then overlaps the first gather."""
    ends = jnp.array(bounds[1:], jnp.int32)
    below = valid_mask_flat[:, None] & (topk_ids_flat[:, None] < ends[None, :])
    return jnp.sum(below, axis=0, dtype=jnp.int32)


def nonep_fp8_dispatch_ok(
    hidden_states: jax.Array,
    w1: jax.Array,
    w1_scale: jax.Array | None,
    w1_bias: jax.Array | None,
    w2_bias: jax.Array | None,
    *,
    activation: str | None,
    use_sparse_core: bool,
    rhs_quant_dtype: jnp.dtype | None,
    padded_hidden_size: int,
) -> bool:
    """Whether packed FP8 dispatch (``nonep_gather="sc_fp8"``) can serve this
    call: SparseCore path with FP8 E4M3 weights carrying scales, BF16
    activations with no width padding, no biases, and FP8 TPU hardware."""
    if not (
        use_sparse_core
        and activation is not None
        and w1_bias is None
        and w2_bias is None
        and w1_scale is not None
        and hidden_states.dtype == jnp.bfloat16
        and w1.dtype == jnp.float8_e4m3fn
        and get_packing_factor(w1.dtype, rhs_quant_dtype) == 1
        and hidden_states.shape[1] == padded_hidden_size
        and hidden_states.shape[1] % LHS_QUANT_BLOCK == 0
    ):
        return False
    try:
        return pltpu.get_tpu_info().fp8_ops_per_second > 0
    except ValueError:
        return False


def _counting_sort_positions(
    sort_keys: jax.Array, num_buckets: int, block: int = _COUNTING_SORT_BLOCK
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
    block = min(block, m)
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


def packed_sorts_fit(num_routes: int, num_keys: int) -> bool:
    """Whether ``_packed_sorts_permutation`` can pack this routing into int32:
    (key, flat position) in 31 bits, and (position, rank) in 32."""
    flat_bits = max(1, (num_routes - 1).bit_length())
    key_bits = max(1, (num_keys - 1).bit_length())
    return key_bits + flat_bits <= 31 and 2 * flat_bits <= 32


def _packed_sorts_permutation(
    sort_keys: jax.Array, topk: int
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Routing permutation from two single-operand packed sorts and no scatter.

    Returns ``(sorted_indices, revert, token_indices_sorted)``, matching the
    three-sort path bitwise. Caller checks ``packed_sorts_fit`` first.
    """
    m = sort_keys.shape[0]
    flat_bits = max(1, (m - 1).bit_length())
    mask = (1 << flat_bits) - 1
    pos = jnp.arange(m, dtype=jnp.int32)
    packed = jax.lax.sort(
        jnp.left_shift(sort_keys.astype(jnp.int32), flat_bits) | pos,
        is_stable=False,
    )
    sorted_indices = jnp.bitwise_and(packed, mask)
    high = sorted_indices
    if 2 * flat_bits == 32:
        high = high - (1 << (flat_bits - 1))
    inverse = jax.lax.sort(jnp.left_shift(high, flat_bits) | pos, is_stable=False)
    revert = jnp.bitwise_and(inverse, mask)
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
    nonep_permute: str = "sorts",
    nonep_gather: str = "xla",
) -> tuple[jax.Array | None, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Prepare the local-only routing layout using already-local expert ids.

    With ``skip_padded_tokens=True`` the valid mask also drops the padded rows'
    routes. With ``row_info`` (BF16 MoE: a 1-element int32 array holding the
    number of valid prefix rows), rows at index ``>= row_info[0]`` are padding,
    and real rows keep stock dispatch even if a routing weight is zero. Without
    ``row_info`` (FP8 / MXFP4 MoE), the caller zeroed the padded rows' routing
    weights and routes whose weight is zero are dropped. ``row_info`` is
    ignored without ``skip_padded_tokens``.

    ``nonep_permute`` (``"sorts"`` or ``"packed_onehot"``) and ``nonep_gather``
    (``"xla"``, ``"sc_padded"``, ``"sc_fp8"``, or ``"none"`` for chunked
    dispatch) select how the non-EP path builds its permutation and gathers the
    routed rows. Every choice gives bitwise the same outputs.
    """
    if nonep_permute not in ("sorts", "packed_onehot"):
        raise ValueError(
            f"nonep_permute={nonep_permute!r}: expected 'sorts' or 'packed_onehot'"
        )
    if nonep_gather not in ("xla", "sc_padded", "sc_fp8", "none"):
        raise ValueError(
            f"nonep_gather={nonep_gather!r}: "
            "expected 'xla', 'sc_padded', 'sc_fp8', or 'none'"
        )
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
    use_packed_sorts = (
        not use_ep
        and not ragged_permute
        and not single_sort
        and argsort_revert_indices is None
        and nonep_permute == "packed_onehot"
        and packed_sorts_fit(token_indices_flat.shape[0], local_num_experts + 1)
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
        and not use_packed_sorts
        and (argsort_revert_indices is None or not packable)
        else None
    )

    if argsort_revert_indices is not None:
        assert bucket_counts is not None
        group_sizes_local = bucket_counts[:local_num_experts]
    else:
        if use_packed_sorts:
            logger.info_once("MoE permutation runs as two packed sorts.")
            sorted_indices, argsort_revert_indices, token_indices_sorted = (
                _packed_sorts_permutation(sort_keys, topk)
            )
        elif single_sort:
            logger.info_once("MoE permutation runs as one packed sort.")
            sorted_indices, argsort_revert_indices, token_indices_sorted = (
                _single_sort_permutation(sort_keys, topk, flat_bits)
            )
        else:
            assert sorted_indices is not None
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

    x: jax.Array | None
    if use_ep and use_sparse_core:
        if token_indices_sorted.shape[0] <= onehot_moe_permute_threshold:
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
            valid_count = group_sizes_local.sum(dtype=jnp.int32)
            x = ragged_gather_v2(
                hidden_states_local,
                token_indices_sorted,
                jnp.array([0], dtype=jnp.int32),
                valid_count[None],
            )
    elif not use_ep and use_sparse_core and nonep_gather == "sc_fp8":
        # Quantize each token row once into packed f32 carrier rows and gather
        # DMA-only; the caller checks nonep_fp8_dispatch_ok and passes
        # lhs_packed_dtype to the GMM.
        x = ragged_gather_v2(
            pack_fp8_rows(hidden_states_local),
            token_indices_sorted,
            jnp.array([0], dtype=jnp.int32),
            jnp.array([token_indices_sorted.shape[0]], dtype=jnp.int32),
            trim_rows=False,
            copy_mode="dma",
        )
    elif not use_ep and use_sparse_core and nonep_gather == "sc_padded":
        # Keep the kernel's whole row blocks without trimming copy; GMM visits
        # only rows inside expert groups and combine reads rows by index.
        x = ragged_gather_v2(
            hidden_states_local,
            token_indices_sorted,
            jnp.array([0], dtype=jnp.int32),
            jnp.array([token_indices_sorted.shape[0]], dtype=jnp.int32),
            trim_rows=False,
        )
    elif not use_ep and nonep_gather == "none":
        # Chunked dispatch: moe_gmm gathers per expert-range chunk.
        x = None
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


def _local_ragged_combine_eligible(
    num_rows: int,
    width: int,
    dtype: jnp.dtype,
    *,
    use_sparse_core: bool,
    use_ep: bool,
    topk: int,
    num_routes: int,
    onehot_moe_permute_threshold: int,
    num_tokens: int,
    packed: bool = False,
) -> bool:
    """Whether the non-EP combine of a [num_rows, width] expert output runs on
    the destination-major SparseCore kernel (ragged_gather_reduce_v3)."""
    if not (
        # Local SparseCore path; route-pair metadata needs at least two routes.
        use_sparse_core
        and not use_ep
        and topk >= 2
        # TensorCore combine handles top-8 batches.
        and topk != 8
        # Honor the configured SparseCore dispatch cutoff.
        and num_routes > onehot_moe_permute_threshold
        # BF16 kernel input.
        and dtype == jnp.bfloat16
        # Packed source-index capacity.
        and num_rows <= 1 << 20
    ):
        return False
    try:
        tpu_info = pltpu.get_tpu_info()
    except ValueError:
        # get_tpu_info raises for unsupported device kinds (e.g. CPU hosts).
        return False
    sc_info = get_sparse_core_info(tpu_info)
    # Lane-aligned width, 16-lane SparseCore, and v3's own cutoff (two BF16
    # buffers use at least 60% of VMEM).
    if (
        sc_info is None
        or sc_info.num_lanes != 16
        or width % tpu_info.num_lanes != 0
        or num_rows * width * 4 < tpu_info.vmem_capacity_bytes * 0.6
    ):
        return False
    # The kernel pads destination tokens to one 64-token block per SparseCore
    # row partition: require at least one full block and padding of at most
    # half the batch.
    alignment = token_block_alignment(width, tpu_info, packed)
    if packed and packed_gather_words(width, tpu_info) % tpu_info.num_lanes:
        # Partition offsets must be lane-tile aligned (e.g., 320 words is not).
        return False
    padded_tokens = -(-num_tokens // alignment) * alignment
    return num_tokens >= alignment and padded_tokens * 2 <= num_tokens * 3


def tc_share_tokens(num_tokens: int, hidden: int, topk: int, share: float) -> int:
    """Tokens [0, n) of a packed non-EP combine that TPU_MOE_NONEP_COMBINE_TC_SHARE
    gives the TensorCore; 0 = all on the SparseCore. The SparseCore keeps the rest
    rounded up to its token block alignment, so its output needs no trim."""
    if not tc_combine.supports(hidden, topk):
        return 0
    align = token_block_alignment(hidden, pltpu.get_tpu_info(), packed=True)
    sc_tokens = int(num_tokens * (1.0 - share))
    n = num_tokens - -(-sc_tokens // align) * align
    if n <= 0 or n % tc_combine.TOKEN_BLOCK or n * topk > tc_combine.max_routes():
        return 0
    return n


def tc_split_packed_combine(
    x, indices, weights, valid, *, topk, tc_tokens, combine_extra_kw
):
    """TPU_MOE_NONEP_COMBINE_TC_SHARE: the packed combine with tokens [0, tc_tokens)
    on the TensorCore (tc_gather_reduce) while the SparseCore kernel reduces the
    rest into rows [tc_tokens, T) of its output; the TensorCore rows are then
    written in place. Both kernels add a token's valid routes in the same order
    from +0.0 in f32: same bits."""
    k = tc_tokens * topk
    sc = ragged_gather_reduce_v3(
        x,
        indices[k:],
        weights[k:],
        valid[k:],
        reduce_group_size=topk,
        x_packed=True,
        out_row_offset=tc_tokens,
        **combine_extra_kw,
    )
    tc = tc_combine.tc_gather_reduce(x, indices[:k], weights[:k], valid[:k], topk=topk)
    return jax.lax.dynamic_update_slice(sc, tc, (0, 0))


def moe_gmm(
    x: jax.Array | None,
    w1: jax.Array,
    w1_scale: jax.Array | None,
    w1_bias: jax.Array | None,
    w2: jax.Array,
    w2_scale: jax.Array | None,
    w2_bias: jax.Array | None,
    group_sizes: jax.Array,
    argsort_revert_indices: jax.Array,
    topk_weights_flat: jax.Array,
    valid_mask_flat: jax.Array,
    token_indices_sorted: jax.Array,
    *,
    activation: str,
    num_tokens: int,
    topk: int,
    use_ep: bool,
    use_sparse_core: bool,
    onehot_moe_permute_threshold: int = 0,
    rhs_quant_dtype: jnp.dtype | None = None,
    nonep_gmm_experts_per_visit: int = 1,
    nonep_combine_packed: bool = False,
    nonep_gmm_bucket: int = 0,
    nonep_fused_mlp: bool = False,
    nonep_lhs_packed_dtype: jnp.dtype | None = None,
    nonep_chunks: int = 1,
    chunk_src: jax.Array | None = None,
    chunk_route_bounds: jax.Array | None = None,
    chunk_bounds: tuple[int, ...] | None = None,
    chunk_copy_mode: str = "vector",
    combine_presorted: bool = False,
    sc_combine_dense: str = "",
    nonep_combine_tc_share: float = 0.0,
) -> jax.Array:
    """Run grouped GEMM for routed tokens and reduce back to tokens.

    The valid-mask gating below is a no-op for non-EP runs without
    padded-token skipping (mask is all True); with skipping it also zeroes
    the contributions of the dropped padded routes.
    """
    group_offset = jnp.array([0], dtype=jnp.int32)
    if x is None:
        assert chunk_src is not None and nonep_chunks > 1
        act_dtype = (
            chunk_src.dtype
            if nonep_lhs_packed_dtype is None
            else jnp.dtype(nonep_lhs_packed_dtype)
        )
        num_rows = padded_gather_rows(
            token_indices_sorted.shape[0] + _chunk_row_align(act_dtype) * nonep_chunks
        )
    else:
        num_rows = x.shape[0]
        act_dtype = (
            x.dtype
            if nonep_lhs_packed_dtype is None
            else jnp.dtype(nonep_lhs_packed_dtype)
        )
    epv = 1 if use_ep else nonep_gmm_experts_per_visit
    bucket = 0 if use_ep else nonep_gmm_bucket

    topk_weights = topk_weights_flat.reshape((num_tokens, topk))
    valid_mask = valid_mask_flat.reshape((num_tokens, topk))

    combine_kw: _CombineEligibilityKwargs = {
        "use_sparse_core": use_sparse_core,
        "use_ep": use_ep,
        "topk": topk,
        "num_routes": argsort_revert_indices.size,
        "onehot_moe_permute_threshold": onehot_moe_permute_threshold,
        "num_tokens": num_tokens,
    }
    combine_extra_kw: dict[str, str] = {}
    if sc_combine_dense:
        combine_extra_kw["dense_mode"] = sc_combine_dense
    if combine_presorted:
        combine_extra_kw["presorted"] = "check"
    size_n = w2.shape[-1]

    # Packed combine: gmm2 stores each row's bf16 column pairs (j, j + hidden
    # / 2) as whole 32-bit words (gmm_v2 pack_out) and the SparseCore combine
    # gathers single rows instead of row pairs.
    packed = (
        nonep_combine_packed
        and not use_ep
        and w2_bias is None
        and act_dtype == jnp.bfloat16
        and get_packing_factor(w2.dtype, rhs_quant_dtype) == 1
        and size_n % 2 == 0
        and _local_ragged_combine_eligible(
            num_rows,
            size_n,
            act_dtype,
            use_sparse_core=combine_kw["use_sparse_core"],
            use_ep=combine_kw["use_ep"],
            topk=combine_kw["topk"],
            num_routes=combine_kw["num_routes"],
            onehot_moe_permute_threshold=combine_kw["onehot_moe_permute_threshold"],
            num_tokens=combine_kw["num_tokens"],
            packed=True,
        )
    )
    fused_mlp = (
        nonep_fused_mlp
        and not use_ep
        and activation is not None
        and w1_bias is None
        and w2_bias is None
        and get_packing_factor(w1.dtype, rhs_quant_dtype) == 1
        and get_packing_factor(w2.dtype, rhs_quant_dtype) == 1
        and jax.dtypes.itemsize_bits(w1.dtype) == 8
        and jax.dtypes.itemsize_bits(w2.dtype) == 8
        and w1.shape[2] == 2 * w2.shape[1]
    )
    gmm2_res = None
    if fused_mlp and nonep_chunks > 1:
        assert chunk_src is not None
        try:
            gmm2_res, argsort_revert_indices = nonep_chunked_mlp(
                chunk_src,
                token_indices_sorted,
                group_sizes,
                argsort_revert_indices,
                w1,
                w1_scale,
                w2,
                w2_scale,
                chunks=nonep_chunks,
                copy_mode=chunk_copy_mode,
                route_bounds=chunk_route_bounds,
                bounds=chunk_bounds,
                mlp_kw=dict(
                    fuse_act=activation,
                    rhs_quant_dtype=rhs_quant_dtype,
                    bucket=bucket,
                    experts_per_visit=epv,
                    pack_out=packed,
                    lhs_packed_dtype=nonep_lhs_packed_dtype,
                ),
            )
            logger.info_once(
                "MoE dispatch runs in %d expert-range chunks.", nonep_chunks
            )
        except ValueError as e:
            logger.info_once("Chunked dispatch not applicable here (%s); one chunk.", e)
    if gmm2_res is None and x is None:
        assert chunk_src is not None
        x = ragged_gather_v2(
            chunk_src,
            token_indices_sorted,
            jnp.array([0], jnp.int32),
            jnp.array([token_indices_sorted.shape[0]], jnp.int32),
            trim_rows=False,
            copy_mode=chunk_copy_mode,
        )
    if fused_mlp and gmm2_res is None:
        assert x is not None
        try:
            gmm2_res = mlp_wrapper(
                x,
                w1,
                w1_scale,
                w2,
                w2_scale,
                group_sizes,
                fuse_act=activation,
                rhs_quant_dtype=rhs_quant_dtype,
                bucket=bucket,
                experts_per_visit=epv,
                pack_out=packed,
                lhs_packed_dtype=nonep_lhs_packed_dtype,
            )
            logger.info_once("MoE expert GMMs run as one fused expert-MLP kernel.")
        except ValueError as e:
            logger.info_once(
                "Fused expert MLP not applicable here (%s); two GMM kernels.", e
            )
    if gmm2_res is None:
        assert x is not None
        gmm1_res = gmm_wrapper(
            x,
            w1,
            w1_scale,
            w1_bias,
            group_sizes,
            group_offset,
            zero_initialize=False,
            fuse_act=activation,
            rhs_quant_dtype=rhs_quant_dtype,
            experts_per_visit=epv,
            bucket=bucket,
            lhs_packed_dtype=nonep_lhs_packed_dtype,
        )
        packing_factor = get_packing_factor(w2.dtype, rhs_quant_dtype)
        gmm1_res = gmm1_res[:, : w2.shape[1] * packing_factor]
        gmm2_res = gmm_wrapper(
            gmm1_res,
            w2,
            w2_scale,
            w2_bias,
            group_sizes,
            group_offset,
            zero_initialize=False,
            preferred_element_type=act_dtype,
            rhs_quant_dtype=rhs_quant_dtype,
            experts_per_visit=epv,
            pack_out=packed,
            bucket=bucket,
        )
    tc_tokens = (
        tc_share_tokens(
            argsort_revert_indices.size // topk, size_n, topk, nonep_combine_tc_share
        )
        if packed and nonep_combine_tc_share
        else 0
    )
    if tc_tokens:
        logger.info_once(
            "Packed MoE combine: %d of %d tokens on the TensorCore.",
            tc_tokens,
            argsort_revert_indices.size // topk,
        )
        return tc_split_packed_combine(
            gmm2_res,
            argsort_revert_indices,
            topk_weights_flat,
            valid_mask_flat,
            topk=topk,
            tc_tokens=tc_tokens,
            combine_extra_kw=combine_extra_kw,
        ).astype(act_dtype)
    if packed:
        return ragged_gather_reduce_v3(
            gmm2_res,
            argsort_revert_indices,
            topk_weights_flat,
            valid_mask_flat,
            reduce_group_size=topk,
            x_packed=True,
            **combine_extra_kw,
        ).astype(act_dtype)
    # The destination-major kernel packs source indices into 20 bits and
    # processes 16-lane SparseCore tiles.
    if _local_ragged_combine_eligible(
        gmm2_res.shape[0],
        gmm2_res.shape[-1],
        gmm2_res.dtype,
        use_sparse_core=combine_kw["use_sparse_core"],
        use_ep=combine_kw["use_ep"],
        topk=combine_kw["topk"],
        num_routes=combine_kw["num_routes"],
        onehot_moe_permute_threshold=combine_kw["onehot_moe_permute_threshold"],
        num_tokens=combine_kw["num_tokens"],
    ):
        return ragged_gather_reduce_v3(
            gmm2_res,
            argsort_revert_indices,
            topk_weights_flat,
            valid_mask_flat,
            reduce_group_size=topk,
            **combine_extra_kw,
        ).astype(act_dtype)
    if use_ep and use_sparse_core:
        if argsort_revert_indices.size <= onehot_moe_permute_threshold:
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
            return (combine @ gmm2_res).astype(act_dtype)
        return ragged_gather_reduce(
            gmm2_res,
            argsort_revert_indices,
            topk_weights_flat,
            valid_mask_flat,
            reduce_group_size=topk,
        ).astype(act_dtype)

    token_hidden = gmm2_res[argsort_revert_indices]
    token_topk_hidden = token_hidden.reshape((num_tokens, topk, gmm2_res.shape[-1]))
    token_topk_hidden = token_topk_hidden * jnp.expand_dims(topk_weights, axis=-1)
    token_topk_hidden = jnp.where(valid_mask[:, :, None], token_topk_hidden, 0)
    # FP32 top-k weights can promote BF16 outputs; keep the custom-op dtype.
    return token_topk_hidden.sum(axis=1).astype(act_dtype)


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
    if activation != "silu":
        raise NotImplementedError(f"Expert rows support silu, got {activation}")
    group_offset = jnp.array([0], dtype=jnp.int32)
    gate_up = gmm_wrapper(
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
    gate, up = jnp.split(gate_up, 2, axis=-1)
    activated = (jax.nn.silu(gate.astype(jnp.float32)) * up.astype(jnp.float32)).astype(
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


@functools.partial(
    jax.jit,
    static_argnames=(
        "topk",
        "activation",
        "use_ep",
        "use_sparse_core",
        "onehot_moe_permute_threshold",
        "rhs_quant_dtype",
        "skip_padded_tokens",
        "topk_weights_float32",
        "return_rows",
        "nonep_permute",
        "nonep_gather",
        "nonep_dispatch_chunks",
        "nonep_gmm_experts_per_visit",
        "nonep_combine_packed",
        "nonep_gmm_bucket",
        "nonep_fused_mlp",
        "combine_presorted",
        "sc_combine_dense",
        "dense_expert_threshold",
        "nonep_combine_tc_share",
        "nonep_route_bounds",
        "nonep_chunk0_experts",
    ),
)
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
    topk: int = 1,
    activation: str = "silu",
    use_ep: bool = False,
    use_sparse_core: bool = True,
    onehot_moe_permute_threshold: int = 0,
    rhs_quant_dtype: jnp.dtype | None = None,
    skip_padded_tokens: bool = False,
    topk_weights_float32: bool = False,
    return_rows: bool = False,
    nonep_permute: str = "sorts",
    nonep_gather: str = "xla",
    nonep_dispatch_chunks: int = 1,
    nonep_gmm_experts_per_visit: int = 1,
    nonep_combine_packed: bool = False,
    nonep_gmm_bucket: int = 0,
    nonep_fused_mlp: bool = False,
    combine_presorted: bool = False,
    sc_combine_dense: str = "",
    dense_expert_threshold: int | None = None,
    nonep_combine_tc_share: float = 0.0,
    nonep_route_bounds: bool = False,
    nonep_chunk0_experts: int = 0,
) -> jax.Array:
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
    # expected by gmm_v2.
    if w1_scale is not None and w1_scale.ndim == 3:
        w1_scale = jnp.expand_dims(w1_scale, 2)
    if w2_scale is not None and w2_scale.ndim == 3:
        w2_scale = jnp.expand_dims(w2_scale, 2)

    num_tokens, hidden_size = hidden_states.shape

    # NVFP4 weights arrive as native float4_e2m1fn in gmm_v2's K-major layout
    # (unpacked once at load; see fused_moe.load_kmajor_fp4). gmm_v2 picks the
    # regime from the block size: block-16 -> W4A16, block >= MXU -> W4A8.
    _, padded_hidden_size, _ = w1.shape
    packing_factor = get_packing_factor(w1.dtype, rhs_quant_dtype)
    padded_hidden_size *= packing_factor

    assert topk_weights.shape == (num_tokens, topk)
    assert topk_ids.shape == (num_tokens, topk)

    # Pin topk_weights to hidden_states.dtype (or float32 under
    # additional_config["tpu_moe_topk_weights_float32"]) so the EP mask, GMM
    # reduce, and `where` propagate appropriately.
    topk_weights = topk_weights.astype(
        jnp.float32 if topk_weights_float32 else hidden_states.dtype
    )

    if use_ep and use_sparse_core and num_tokens * topk <= onehot_moe_permute_threshold:
        # The one-hot permute and unpermute are matmuls across all tokens, and
        # 0 * NaN == NaN: one token with a non-finite hidden state or routing
        # weight would turn every token's output into NaN. Zero those values
        # so the damage stays with that token.
        hidden_states = jnp.where(jnp.isfinite(hidden_states), hidden_states, 0)
        topk_weights = jnp.where(jnp.isfinite(topk_weights), topk_weights, 0)

    if use_ep and experts_start is not None:
        local_ids = topk_ids - experts_start
        valid = (local_ids >= 0) & (local_ids < w1.shape[0])
        topk_weights = jnp.where(valid, topk_weights, jnp.zeros_like(topk_weights))
        topk_ids = jnp.where(valid, local_ids, jnp.full_like(local_ids, -1))

    # Decode services also compile large prefill buckets. Apply the token
    # threshold before kernel admission so those buckets retain routed GMM.
    # The row-count filter (``row_info``) is implemented only in the routed
    # path below; BF16 does not reach the dense-expert kernel today (it admits
    # FP8 weights only), and the first condition keeps it that way if that
    # changes.
    if (
        row_info is None
        and not return_rows
        and 0
        < num_tokens
        <= (
            _DENSE_EXPERT_THRESHOLD
            if dense_expert_threshold is None
            else dense_expert_threshold
        )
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
        return dense_expert_moe(
            hidden_states, w1, w2, w1_scale, w2_scale, topk_weights, topk_ids
        )

    # Packed FP8 dispatch where applicable; elsewhere sc_padded (bf16).
    lhs_packed_dtype = None
    if nonep_gather == "sc_fp8" and not use_ep:
        if not return_rows and nonep_fp8_dispatch_ok(
            hidden_states,
            w1,
            w1_scale,
            w1_bias,
            w2_bias,
            activation=activation,
            use_sparse_core=use_sparse_core,
            rhs_quant_dtype=rhs_quant_dtype,
            padded_hidden_size=padded_hidden_size,
        ):
            lhs_packed_dtype = hidden_states.dtype
            logger.info_once(
                "MoE dispatch gathers packed fp8 rows (sc_fp8).", scope="process"
            )
        else:
            nonep_gather = "sc_padded"
            logger.info_once(
                "MoE sc_fp8 dispatch not applicable here; sc_padded.", scope="process"
            )

    # Expert-range chunked dispatch (SparseCore gather + fused MLP per chunk);
    # chunks hold whole multi-expert visits.
    visit = max(2, nonep_gmm_experts_per_visit)
    chunks = (
        nonep_dispatch_chunks
        if nonep_dispatch_chunks > 1
        and not use_ep
        and not return_rows
        and use_sparse_core
        and nonep_gather in ("sc_padded", "sc_fp8")
        and w1.shape[0] % (visit * nonep_dispatch_chunks) == 0
        and hidden_states.shape[1] == padded_hidden_size
        else 1
    )
    chunk_src = None
    chunk_copy_mode = "vector"
    if chunks > 1:
        chunk_src = (
            pack_fp8_rows(hidden_states)
            if lhs_packed_dtype is not None
            else hidden_states
        )
        chunk_copy_mode = "dma" if lhs_packed_dtype is not None else "vector"
    chunk_bounds = None
    if chunks > 1:
        e = w1.shape[0]
        c0 = nonep_chunk0_experts
        if c0 and (c0 % visit or c0 >= e):
            logger.warning_once(
                "TPU_MOE_NONEP_CHUNK0_EXPERTS=%d is not a multiple of %d below %d "
                "experts; the chunks split evenly.",
                c0,
                visit,
                e,
            )
            c0 = 0
        chunk_bounds = nonep_chunk_bounds(e, chunks, c0, align=visit)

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
        local_num_experts=w1.shape[0],
        topk=topk,
        use_ep=use_ep,
        use_sparse_core=use_sparse_core,
        onehot_moe_permute_threshold=onehot_moe_permute_threshold,
        skip_padded_tokens=skip_padded_tokens,
        row_info=row_info,
        nonep_permute=nonep_permute,
        nonep_gather="none" if chunks > 1 else nonep_gather,
    )
    if lhs_packed_dtype is None and x is not None:
        x = jnp.pad(x, ((0, 0), (0, padded_hidden_size - hidden_size)))
    chunk_route_bounds = None
    # Unused (dead code for XLA) when moe_gmm falls back from the chunked MLP.
    if chunk_bounds is not None and nonep_route_bounds:
        chunk_route_bounds = nonep_chunk_route_bounds(
            topk_ids.reshape(-1), valid_mask, chunk_bounds
        )
    if return_rows:
        assert x is not None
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
        return rows[..., :hidden_size]
    x = moe_gmm(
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
        nonep_gmm_experts_per_visit=nonep_gmm_experts_per_visit,
        nonep_combine_packed=nonep_combine_packed,
        nonep_gmm_bucket=nonep_gmm_bucket,
        nonep_fused_mlp=nonep_fused_mlp,
        nonep_lhs_packed_dtype=lhs_packed_dtype,
        nonep_chunks=chunks,
        chunk_src=chunk_src,
        chunk_route_bounds=chunk_route_bounds,
        chunk_bounds=chunk_bounds,
        chunk_copy_mode=chunk_copy_mode,
        combine_presorted=combine_presorted,
        sc_combine_dense=sc_combine_dense,
        nonep_combine_tc_share=nonep_combine_tc_share,
    )
    return x[:num_tokens, :hidden_size]
