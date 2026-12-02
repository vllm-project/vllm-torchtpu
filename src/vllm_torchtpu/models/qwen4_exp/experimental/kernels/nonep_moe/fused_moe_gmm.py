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
#   non-EP permute/gather modes, combine column-splitting, packed
#   combine, tile_m/bucket/hoist-quant/rhs-split/experts_per_visit/
#   fused-MLP dispatch into sibling gmm_v2 and SparseCore copies, and
#   explicit static config arguments (no global envs read).

import dataclasses
import functools

import jax
from jax import numpy as jnp
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.experimental.moe_dense_expert import (
    can_use_dense_expert,
    dense_expert_moe,
)
from vllm_torchtpu.kernels.megablox.moe_onehot_unpermute import (
    blockwise_onehot_unpermute,
    can_use_blockwise_onehot_unpermute,
)
from vllm_torchtpu.kernels.sparse_core.ragged_gather_reduce import (
    ragged_gather_reduce as ragged_gather_reduce_v1,
)
from vllm_torchtpu.kernels.sparse_core.ragged_gather_reduce_v2.wrapper import (
    ragged_gather_reduce_v2,
)
from vllm_torchtpu.kernels.sparse_core.support import get_sparse_core_info
from vllm_torchtpu.logger import init_logger

from .gmm_v2 import (
    calculate_tiling,
    estimate_gmm_vmem_bytes,
    get_packing_factor,
    gmm_mlp_v2,
    gmm_v2,
)
from .ragged_gather_reduce_v3 import (
    packed_gather_words,
    token_block_alignment,
)
from .ragged_gather_reduce_v3 import (
    ragged_gather_reduce as ragged_gather_reduce_v3,
)
from .ragged_gather_v2 import ragged_gather_v2

logger = init_logger(__name__)


def _select_ragged_gather_reduce(version: str):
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
# The non-EP path has 513 buckets (512 experts plus the sentinel), so its
# counting sort takes the next block size up.
_NONEP_COUNTING_SORT_BLOCK = 1024
# Largest gather source table measured in VMEM on TPU v7x: bf16[3200, 2560]
# fits in VMEM and gathers at ~4.2 ns per row; bf16[6400, 2560] stays in HBM
# and gathers at ~36 ns per row.
_NONEP_GATHER_SOURCE_BYTES = 3200 * 2560 * 2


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


@functools.cache
def tiling_with_tile_m(tile_m: int):
    """gmm_v2's default tiling with ``tile_m`` rows per m-tile (one cached
    function per value, so it is a stable static argument). A tile boundary
    inside an expert's rows streams that expert's weights once more, so
    larger m-tiles stream fewer weight bytes. The bucket base grows with the
    tile to keep at most four row buckets. Only the m-tiling changes: every
    row is computed exactly as before."""

    def tiling(dims, lhs_cfgs, rhs_cfgs, vmem_limit_bytes, fuse_act=None):
        t = calculate_tiling(dims, lhs_cfgs, rhs_cfgs, vmem_limit_bytes, fuse_act)
        if t.tile_k < dims.size_k:
            return t
        tm = min(tile_m, align_to_multiple(dims.size_m, t.bucket_base))
        if tm == t.tile_m or tm % t.bucket_base:
            return t
        cand = dataclasses.replace(
            t, tile_m=tm, bucket_base=max(t.bucket_base, tm // 4)
        )
        if (
            vmem_limit_bytes > 0
            and lhs_cfgs is not None
            and rhs_cfgs is not None
            and estimate_gmm_vmem_bytes(
                cand.tile_m,
                cand.tile_n,
                cand.tile_k,
                lhs_cfgs,
                rhs_cfgs,
                fuse_act=fuse_act,
            )
            > vmem_limit_bytes
        ):
            return t
        return cand

    return tiling


@functools.cache
def tiling_with_bucket(tile_m: int, bucket: int):
    """tiling_with_tile_m(tile_m) (default tiling when 0) with a row-bucket
    base of ``bucket`` rows when it is finer than the default and divides the
    m-tile. A visit computes its m-tile's rows rounded up to a bucket; at
    prefill sizes an expert has ~125 rows, so with the default 128-row base
    most visits compute 256 rows. Every row is computed exactly as before
    (rows are independent), only fewer padding rows are."""
    base_tiling = tiling_with_tile_m(tile_m) if tile_m else calculate_tiling

    def tiling(dims, lhs_cfgs, rhs_cfgs, vmem_limit_bytes, fuse_act=None):
        t = base_tiling(dims, lhs_cfgs, rhs_cfgs, vmem_limit_bytes, fuse_act)
        if (
            not bucket
            or t.tile_k < dims.size_k
            or bucket >= t.bucket_base
            or t.tile_m % bucket
        ):
            return t
        return dataclasses.replace(t, bucket_base=bucket)

    return tiling


def align_to_multiple(x: int, a: int) -> int:
    return -(-x // a) * a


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
    n_window=None,
    tile_m=0,
    hoist_lhs_quant=False,
    rhs_split=1,
    experts_per_visit=1,
    pack_out=False,
    bucket=0,
):
    # fp4 weights: keep bf16 activations. Quantizing activations to fp8 collapses
    # fp4 accuracy (error compounds across MoE layers) with no decode speedup
    # (decode is weight-HBM-bound). fp8/int4 weights keep the default fp8 act.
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
        maybe_quantize_lhs=not is_fp4_weight,
        rhs_quant_dtype=rhs_quant_dtype,
        n_window=n_window,
        **(
            {"tile_info": tiling_with_bucket(tile_m, bucket)}
            if bucket
            else {"tile_info": tiling_with_tile_m(tile_m)}
            if tile_m
            else {}
        ),
        **({"hoist_lhs_quant": True} if hoist_lhs_quant else {}),
        **({"rhs_split": rhs_split} if rhs_split > 1 else {}),
        **({"experts_per_visit": experts_per_visit} if experts_per_visit > 1 else {}),
        **({"pack_out": True} if pack_out else {}),
    )


def mlp_wrapper(
    x,
    w1,
    w1_scale,
    w2,
    w2_scale,
    group_sizes,
    *,
    fuse_act,
    rhs_quant_dtype=None,
    tile_m=0,
    bucket=0,
    experts_per_visit=1,
    pack_out=False,
):
    """Both non-EP GMMs as one fused expert-MLP kernel (``gmm_v2.gmm_mlp_v2``,
    ``nonep_fused_mlp``): bit-identical to gmm_wrapper(gmm_wrapper(x, w1,
    fuse_act), w2) with the same tiling. Raises ValueError where the two GMMs'
    tilings cannot share one pipeline (the caller falls back)."""
    tile_info = (
        tiling_with_bucket(tile_m, bucket)
        if bucket
        else tiling_with_tile_m(tile_m)
        if tile_m
        else None
    )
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
    )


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
    nonep_gather_cols: int = 0,
    nonep_gather_chunk: int = 16384,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Prepare the local-only routing layout using already-local expert ids.

    With ``skip_padded_tokens=True`` the valid mask also drops the padded rows'
    routes. With ``row_info`` (BF16 MoE: a 1-element int32 array holding the
    number of valid prefix rows), rows at index ``>= row_info[0]`` are padding,
    and real rows keep stock dispatch even if a routing weight is zero. Without
    ``row_info`` (FP8 / MXFP4 MoE), the caller zeroed the padded rows' routing
    weights and routes whose weight is zero are dropped. ``row_info`` is
    ignored without ``skip_padded_tokens``.

    ``nonep_permute`` and ``nonep_gather`` select how the non-EP path above the
    single-sort row cap builds its permutation and gathers the routed rows.
    Every choice gives bitwise the same outputs.

    For non-EP runs `topk_indices_local` is always non-negative, so without
    ``skip_padded_tokens`` the valid-mask path computed below is a no-op
    (jnp.where on an all-True mask). For EP, the caller applies the expert-map
    remap upstream (inside this JIT) and marks non-local entries with a
    negative id which the mask filters out. Always running the masked branch
    keeps a single code path.
    """
    valid_permutes = ("sorts", "two_sorts", "counting")
    if nonep_permute not in valid_permutes:
        raise ValueError(
            f"nonep_permute={nonep_permute!r}: expected one of {valid_permutes}"
        )
    valid_gathers = ("xla", "xla_colchunk", "xla_chunked", "sc", "sc_padded")
    if nonep_gather not in valid_gathers:
        raise ValueError(
            f"nonep_gather={nonep_gather!r}: expected one of {valid_gathers}"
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
    sorted_key_counts: jax.Array | None = None
    # The whole-expert path above the single-sort cap: one argsort for the
    # forward permutation, then either a second argsort (its inverse) and a
    # packed sort (the token ids), or the token ids by division, or the
    # inverse and the group sizes from the counting sort.
    if (
        not use_ep
        and not ragged_permute
        and not single_sort
        and argsort_revert_indices is None
        and nonep_permute != "sorts"
    ):
        if sorted_indices is None:
            sorted_indices = jnp.argsort(sort_keys)
        # jnp.argsort is stable, so this is the packed sort's token order.
        token_indices_sorted = sorted_indices // topk
        if nonep_permute == "two_sorts":
            # Group sizes from the sorted keys: bucket boundaries by binary
            # search instead of a [rows, experts] one-hot reduction. Invalid
            # rows carry the sentinel key, which sorts after every expert.
            bounds = jnp.searchsorted(
                sort_keys[sorted_indices],
                jnp.arange(local_num_experts + 1, dtype=sort_keys.dtype),
                side="left",
            ).astype(jnp.int32)
            sorted_key_counts = bounds[1:] - bounds[:-1]
        if nonep_permute == "counting":
            argsort_revert_indices, bucket_counts = _counting_sort_positions(
                sort_keys, local_num_experts + 1, block=_NONEP_COUNTING_SORT_BLOCK
            )
            if bucket_counts is None:
                raise ValueError(
                    "the counting sort needs a block of at least "
                    f"{local_num_experts + 1} rows"
                )

    if argsort_revert_indices is not None:
        assert bucket_counts is not None
        group_sizes_local = bucket_counts[:local_num_experts]
    else:
        if single_sort:
            logger.info_once("MoE permutation runs as one packed sort.")
            sorted_indices, argsort_revert_indices, token_indices_sorted = (
                _single_sort_permutation(sort_keys, topk, flat_bits)
            )
        else:
            assert sorted_indices is not None
            argsort_revert_indices = jnp.argsort(sorted_indices)
        if sorted_key_counts is not None:
            group_sizes_local = sorted_key_counts
        else:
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

    if use_ep and use_sparse_core:
        if token_indices_sorted.shape[0] <= onehot_moe_permute_threshold:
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
            valid_count = group_sizes_local.sum(dtype=jnp.int32)
            x = ragged_gather_v2(
                hidden_states_local,
                token_indices_sorted,
                jnp.array([0], dtype=jnp.int32),
                valid_count[None],
            )
    elif not use_ep and use_sparse_core and nonep_gather in ("sc", "sc_padded"):
        # "sc_padded" keeps the kernel's whole row blocks (64,000 routed rows
        # come back as 65,536): the GMMs visit only rows inside expert groups
        # and the combine reads rows by index, so the extra rows are never read,
        # and the trimming copy (~1.2 ms per 6,400-token prefill step on v7x)
        # goes away. The rows that are read are the same.
        x = ragged_gather_v2(
            hidden_states_local,
            token_indices_sorted,
            jnp.array([0], dtype=jnp.int32),
            jnp.array([token_indices_sorted.shape[0]], dtype=jnp.int32),
            trim_rows=nonep_gather == "sc",
        )
    elif not use_ep and nonep_gather == "xla_colchunk":
        x = column_chunked_gather(
            hidden_states_local,
            token_indices_sorted,
            nonep_gather_cols
            or auto_gather_cols(
                hidden_states_local.shape[0],
                hidden_states_local.shape[1],
                hidden_states_local.dtype.itemsize,
            ),
        )
    elif not use_ep and nonep_gather == "xla_chunked":
        x = chunked_gather(
            hidden_states_local, token_indices_sorted, nonep_gather_chunk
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


def auto_gather_cols(
    num_rows: int, hidden: int, itemsize: int, lanes: int = 128
) -> int:
    """Widest column block for ``column_chunked_gather`` whose source table fits
    the measured VMEM size: ``hidden`` itself when the whole table fits,
    otherwise the widest multiple of ``lanes`` dividing ``hidden`` that does
    (``lanes`` at the least)."""
    if num_rows * hidden * itemsize <= _NONEP_GATHER_SOURCE_BYTES:
        return hidden
    for cols in range(hidden - lanes, lanes - 1, -lanes):
        if (
            hidden % cols == 0
            and num_rows * cols * itemsize <= _NONEP_GATHER_SOURCE_BYTES
        ):
            return cols
    return lanes


def chunked_gather(x: jax.Array, indices: jax.Array, chunk: int) -> jax.Array:
    """``x[indices]`` as a concatenation of gathers of at most ``chunk`` rows."""
    n = indices.shape[0]
    if n <= chunk:
        return x[indices]
    pieces = [x[indices[start : start + chunk]] for start in range(0, n, chunk)]
    return jnp.concatenate(pieces, axis=0)


def column_chunked_gather(x: jax.Array, indices: jax.Array, cols: int) -> jax.Array:
    """``x[indices]`` gathered per block of ``cols`` columns, concatenated along
    the columns, so each gather reads a source table of ``cols`` columns."""
    hidden = x.shape[1]
    if hidden <= cols:
        return x[indices]
    pieces = [x[:, start : start + cols][indices] for start in range(0, hidden, cols)]
    return jnp.concatenate(pieces, axis=1)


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


def moe_gmm(
    x: jax.Array,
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
    nonep_combine_split: int = 1,
    nonep_gmm_tile_m: int = 0,
    nonep_gmm_hoist_quant: bool = False,
    nonep_gmm2_rhs_split: int = 1,
    nonep_gmm_experts_per_visit: int = 1,
    nonep_combine_packed: bool = False,
    nonep_gmm_bucket: int = 0,
    nonep_gmm2_experts_per_visit: int = 0,
    nonep_fused_mlp: bool = False,
    sc_combine_dense: str = "",
    sc_combine_bench: str = "",
    owner_output_mode: str = "off",
) -> jax.Array:
    """Run grouped GEMM for routed tokens and reduce back to tokens.

    ``nonep_combine_split`` > 1 runs the second GMM and the SparseCore combine
    per block of output columns, so each block's combine can run on the
    SparseCores while the TensorCore computes the next block. Every column is
    computed and reduced exactly as unsplit.

    The valid-mask gating below is a no-op for non-EP runs without
    padded-token skipping (mask is all True); with skipping it also zeroes
    the contributions of the dropped padded routes. It keeps the single code
    path uniform for both EP and non-EP.
    EP uses SparseCore ragged_gather + ragged_gather_reduce for token movement.
    """
    group_offset = jnp.array([0], dtype=jnp.int32)
    # m-tile override of the non-EP GMMs; 0 = default.
    tile_m = 0 if use_ep else nonep_gmm_tile_m
    hoist = nonep_gmm_hoist_quant and not use_ep
    # gmm2's weight tile as this many concurrent column-part DMAs (non-EP).
    rhs_split = 1 if use_ep else nonep_gmm2_rhs_split
    # Consecutive experts per gmm_v2 pipeline step in both GMMs (non-EP: all
    # groups local, no group offset).
    epv = 1 if use_ep else nonep_gmm_experts_per_visit
    # gmm2's own experts per step; 0 = gmm1's. gmm2's per-expert weight block
    # is half gmm1's, so it streams slower; more experts per step give it
    # larger blocks.
    epv2 = (
        epv
        if use_ep or not nonep_gmm2_experts_per_visit
        else nonep_gmm2_experts_per_visit
    )
    # Finer row buckets for both non-EP GMMs; 0 = default.
    bucket = 0 if use_ep else nonep_gmm_bucket

    # Fused expert MLP: both GMMs in one kernel (one weight step of w1 + w2
    # per expert visit), bit-identical to the two calls below.
    fused_mlp = (
        nonep_fused_mlp
        and not use_ep
        and activation is not None
        and w1_bias is None
        and w2_bias is None
        and rhs_split == 1
        and not hoist
        and nonep_combine_split == 1
        and epv2 == epv
        and get_packing_factor(w1.dtype, rhs_quant_dtype) == 1
        and get_packing_factor(w2.dtype, rhs_quant_dtype) == 1
        and jax.dtypes.itemsize_bits(w1.dtype) == 8
        and jax.dtypes.itemsize_bits(w2.dtype) == 8
        and w1.shape[2] == 2 * w2.shape[1]
    )
    if fused_mlp:
        # shapes only; gmm2 below runs both GMMs from x
        gmm1_res = jax.ShapeDtypeStruct((x.shape[0], w2.shape[1]), x.dtype)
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
            rhs_quant_dtype=rhs_quant_dtype,
            tile_m=tile_m,
            hoist_lhs_quant=hoist,
            experts_per_visit=epv,
            bucket=bucket,
        )
        packing_factor = get_packing_factor(w2.dtype, rhs_quant_dtype)
        gmm1_res = gmm1_res[:, : w2.shape[1] * packing_factor]

    topk_weights = topk_weights_flat.reshape((num_tokens, topk))
    valid_mask = valid_mask_flat.reshape((num_tokens, topk))

    combine_kw = dict(
        use_sparse_core=use_sparse_core,
        use_ep=use_ep,
        topk=topk,
        num_routes=argsort_revert_indices.size,
        onehot_moe_permute_threshold=onehot_moe_permute_threshold,
        num_tokens=num_tokens,
    )
    combine_extra_kw: dict[str, str] = {}
    if sc_combine_dense:
        combine_extra_kw["dense_mode"] = sc_combine_dense
    if sc_combine_bench:
        combine_extra_kw["bench_mode"] = sc_combine_bench
    size_n = w2.shape[-1]
    split_width = size_n // nonep_combine_split if nonep_combine_split > 1 else 0
    if (
        split_width
        and size_n % nonep_combine_split == 0
        and w2_bias is None
        and get_packing_factor(w2.dtype, rhs_quant_dtype) == 1
        and _local_ragged_combine_eligible(
            gmm1_res.shape[0], split_width, x.dtype, **combine_kw
        )
    ):
        blocks = []
        for start in range(0, size_n, split_width):
            block = gmm_wrapper(
                gmm1_res,
                w2,
                w2_scale,
                w2_bias,
                group_sizes,
                group_offset,
                zero_initialize=False,
                preferred_element_type=x.dtype,
                rhs_quant_dtype=rhs_quant_dtype,
                n_window=(start, split_width),
                tile_m=tile_m,
                hoist_lhs_quant=hoist,
                rhs_split=rhs_split,
                experts_per_visit=epv2,
                bucket=bucket,
            )
            blocks.append(
                ragged_gather_reduce_v3(
                    block,
                    argsort_revert_indices,
                    topk_weights_flat,
                    valid_mask_flat,
                    reduce_group_size=topk,
                    **combine_extra_kw,
                ).astype(x.dtype)
            )
        return jnp.concatenate(blocks, axis=1)

    # Packed combine: gmm2 stores each row's bf16 column pairs (j, j + hidden
    # / 2) as whole 32-bit words (gmm_v2 pack_out) and the SparseCore combine
    # gathers single rows instead of row pairs: half the gather bytes, the same
    # values and sums.
    packed = (
        nonep_combine_packed
        and not use_ep
        and w2_bias is None
        and rhs_split == 1
        and x.dtype == jnp.bfloat16
        and get_packing_factor(w2.dtype, rhs_quant_dtype) == 1
        and size_n % 2 == 0
        and _local_ragged_combine_eligible(
            gmm1_res.shape[0], size_n, x.dtype, packed=True, **combine_kw
        )
    )
    gmm2_res = None
    if fused_mlp:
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
                tile_m=tile_m,
                bucket=bucket,
                experts_per_visit=epv,
                pack_out=packed,
            )
            logger.info_once("MoE expert GMMs run as one fused expert-MLP kernel.")
        except ValueError as e:
            # e.g. small batches whose two GMM tilings differ: the two-kernel path
            logger.info_once(
                "Fused expert MLP not applicable here (%s); two GMM kernels.", e
            )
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
                tile_m=tile_m,
                hoist_lhs_quant=hoist,
                experts_per_visit=epv,
                bucket=bucket,
            )[:, : w2.shape[1] * get_packing_factor(w2.dtype, rhs_quant_dtype)]
    if gmm2_res is None:
        gmm2_res = gmm_wrapper(
            gmm1_res,
            w2,
            w2_scale,
            w2_bias,
            group_sizes,
            group_offset,
            zero_initialize=False,
            preferred_element_type=x.dtype,
            rhs_quant_dtype=rhs_quant_dtype,
            tile_m=tile_m,
            hoist_lhs_quant=hoist,
            rhs_split=rhs_split,
            experts_per_visit=epv2,
            pack_out=packed,
            bucket=bucket,
        )
    if packed:
        return ragged_gather_reduce_v3(
            gmm2_res,
            argsort_revert_indices,
            topk_weights_flat,
            valid_mask_flat,
            reduce_group_size=topk,
            x_packed=True,
            **combine_extra_kw,
        ).astype(x.dtype)
    # The destination-major kernel packs source indices into 20 bits and
    # processes 16-lane SparseCore tiles.
    if _local_ragged_combine_eligible(
        gmm2_res.shape[0], gmm2_res.shape[-1], gmm2_res.dtype, **combine_kw
    ):
        return ragged_gather_reduce_v3(
            gmm2_res,
            argsort_revert_indices,
            topk_weights_flat,
            valid_mask_flat,
            reduce_group_size=topk,
            **combine_extra_kw,
        ).astype(x.dtype)
    if use_ep and use_sparse_core:
        if argsort_revert_indices.size <= onehot_moe_permute_threshold:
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
            if owner_output_mode.lower() == "on" and can_use_blockwise_onehot_unpermute(
                gmm2_res,
                token_indices_sorted,
                topk_weights_sorted,
                valid_count,
                num_tokens=num_tokens,
            ):
                logger.info_once(
                    "Selected owner_output blockwise one-hot unpermute: "
                    "routes=%d hidden=%d tokens=%d",
                    gmm2_res.shape[0],
                    gmm2_res.shape[1],
                    num_tokens,
                )
                return blockwise_onehot_unpermute(
                    gmm2_res,
                    token_indices_sorted,
                    topk_weights_sorted,
                    valid_count,
                    num_tokens=num_tokens,
                ).astype(x.dtype)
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
            return (combine @ gmm2_res).astype(x.dtype)
        return ragged_gather_reduce(
            gmm2_res,
            argsort_revert_indices,
            topk_weights_flat,
            valid_mask_flat,
            reduce_group_size=topk,
        ).astype(x.dtype)

    token_hidden = gmm2_res[argsort_revert_indices]
    token_topk_hidden = token_hidden.reshape((num_tokens, topk, gmm2_res.shape[-1]))
    token_topk_hidden = token_topk_hidden * jnp.expand_dims(topk_weights, axis=-1)
    token_topk_hidden = jnp.where(valid_mask[:, :, None], token_topk_hidden, 0)
    # FP32 top-k weights can promote BF16 outputs; keep the custom-op dtype.
    return token_topk_hidden.sum(axis=1).astype(x.dtype)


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
        "nonep_gather_cols",
        "nonep_gather_chunk",
        "nonep_combine_split",
        "nonep_gmm_tile_m",
        "nonep_gmm_hoist_quant",
        "nonep_gmm2_rhs_split",
        "nonep_gmm_experts_per_visit",
        "nonep_combine_packed",
        "nonep_gmm_bucket",
        "nonep_gmm2_experts_per_visit",
        "nonep_fused_mlp",
        "sc_combine_dense",
        "sc_combine_bench",
        "dense_expert_threshold",
        "owner_output_mode",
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
    nonep_gather_cols: int = 0,
    nonep_gather_chunk: int = 16384,
    nonep_combine_split: int = 1,
    nonep_gmm_tile_m: int = 0,
    nonep_gmm_hoist_quant: bool = False,
    nonep_gmm2_rhs_split: int = 1,
    nonep_gmm_experts_per_visit: int = 1,
    nonep_combine_packed: bool = False,
    nonep_gmm_bucket: int = 0,
    nonep_gmm2_experts_per_visit: int = 0,
    nonep_fused_mlp: bool = False,
    sc_combine_dense: str = "",
    sc_combine_bench: str = "",
    dense_expert_threshold: int | None = None,
    owner_output_mode: str = "off",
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
        nonep_gather=nonep_gather,
        nonep_gather_cols=nonep_gather_cols,
        nonep_gather_chunk=nonep_gather_chunk,
    )
    x = jnp.pad(x, ((0, 0), (0, padded_hidden_size - hidden_size)))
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
        nonep_combine_split=nonep_combine_split,
        nonep_gmm_tile_m=nonep_gmm_tile_m,
        nonep_gmm_hoist_quant=nonep_gmm_hoist_quant,
        nonep_gmm2_rhs_split=nonep_gmm2_rhs_split,
        nonep_gmm_experts_per_visit=nonep_gmm_experts_per_visit,
        nonep_combine_packed=nonep_combine_packed,
        nonep_gmm_bucket=nonep_gmm_bucket,
        nonep_gmm2_experts_per_visit=nonep_gmm2_experts_per_visit,
        nonep_fused_mlp=nonep_fused_mlp,
        sc_combine_dense=sc_combine_dense,
        sc_combine_bench=sc_combine_bench,
        owner_output_mode=owner_output_mode,
    )
    return x[:num_tokens, :hidden_size]
