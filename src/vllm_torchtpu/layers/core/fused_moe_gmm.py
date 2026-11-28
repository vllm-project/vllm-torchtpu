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

import jax
from jax import numpy as jnp
from jax.experimental.pallas import tpu as pltpu

import vllm_torchtpu.envs as envs
from vllm_torchtpu.kernels.experimental.moe_dense_expert import (
    can_use_dense_expert,
    dense_expert_moe,
)
from vllm_torchtpu.kernels.megablox.gmm_v2 import (
    DEFAULT_SCATTER_STAGE_SLOTS,
    ScatterStage,
    get_packing_factor,
    gmm_v2,
    gmm_v2_mlp,
    gmm_v2_mlp_scatter,
    mlp_unsupported_reason,
    scatter_rows_supported,
)
from vllm_torchtpu.kernels.megablox.moe_onehot_unpermute import (
    blockwise_onehot_unpermute,
    can_use_blockwise_onehot_unpermute,
)
from vllm_torchtpu.kernels.megablox.row_copy import gather_rows
from vllm_torchtpu.kernels.sparse_core.ragged_gather_reduce import (
    ragged_gather_reduce as ragged_gather_reduce_v1,
)
from vllm_torchtpu.kernels.sparse_core.ragged_gather_reduce_v2.wrapper import (
    ragged_gather_reduce_v2,
)
from vllm_torchtpu.kernels.sparse_core.ragged_gather_reduce_v3 import (
    ragged_gather_reduce as ragged_gather_reduce_v3,
)
from vllm_torchtpu.kernels.sparse_core.ragged_gather_reduce_v3 import (
    token_block_alignment,
)
from vllm_torchtpu.kernels.sparse_core.ragged_gather_v2 import ragged_gather_v2
from vllm_torchtpu.kernels.sparse_core.support import get_sparse_core_info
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
# Largest decode step (routed rows) the auto threshold moves to the one-hot
# path for the ragged all-to-all exchange. The one-hot matmuls grow with
# tokens x routed rows, so larger steps keep the SparseCore kernels.
_ONEHOT_DECODE_CAP = 3840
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


def resolve_onehot_permute_threshold(step_routed_rows: int = 0) -> int:
    """Routed-row count at/below which MoE permute+combine run as TensorCore
    one-hot matmuls instead of the SparseCore gather/reduce kernels.

    Auto (env unset/empty/negative) resolves to ``min(SC block rows - 1,
    _ONEHOT_AUTO_CAP)`` on SparseCore TPUs and 0 elsewhere, raised to
    ``step_routed_rows`` (at most ``_ONEHOT_DECODE_CAP``), which the ragged
    all-to-all exchange passes so its full decode step takes the one-hot path
    while larger buckets keep the SparseCore kernels. An explicit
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
    threshold = min(block_rows - 1, _ONEHOT_AUTO_CAP)

    return max(threshold, min(step_routed_rows, _ONEHOT_DECODE_CAP))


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


def _quantize_blocks_to_fp4(
    blocked: jax.Array, axis: int
) -> tuple[jax.Array, jax.Array]:
    """Absmax-scale float32 ``blocked`` along ``axis`` (one block) to native
    ``float4_e2m1fn``: scale = absmax / 6 (fp32, kept as a size-1 axis),
    multiply by its reciprocal (0 for an all-zero block), clip, cast. The
    K-major and N-major quantizers share it so their bytes cannot drift."""
    fp4_max = float(jnp.finfo(jnp.float4_e2m1fn).max)
    abs_max = jnp.max(jnp.abs(blocked), axis=axis, keepdims=True)
    scale = abs_max / fp4_max
    scale_inv = jnp.where(scale == 0, 0.0, 1.0 / scale)
    quantized = jnp.clip(blocked * scale_inv, -fp4_max, fp4_max).astype(
        jnp.float4_e2m1fn
    )
    return quantized, scale.astype(jnp.float32)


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
    quantized, scale = _quantize_blocks_to_fp4(blocked, axis=-2)
    quantized = quantized.reshape(*w.shape[:-2], size_k, w.shape[-1])  # [..., K, N]
    # scale: [..., num_blocks, 1, N]
    if not pack:
        return quantized, scale

    # Real e2m1 bit-packing (2 values/byte along K), matching gmm_v2's own
    # should_unpack/bitcast(quant_dtype) unpacking convention.
    pairs = quantized.reshape(*w.shape[:-2], size_k // 2, 2, w.shape[-1])
    pairs = jnp.swapaxes(pairs, -1, -2)  # [..., K/2, N, 2] -- pair axis last
    packed = jax.lax.bitcast_convert_type(pairs, jnp.uint8)  # [..., K/2, N]

    return packed, scale


def quantize_nmajor_to_packed_fp4_kmajor(
    w: jax.Array, block: int
) -> tuple[jax.Array, jax.Array]:
    """``quantize_to_native_fp4_kmajor(swapaxes(w, -1, -2), block)`` for an
    N-major float weight ``[..., N, K]``, without transposing the float input.

    Quantizes along K in the input layout, packs pairs along K to uint8
    ``[..., N, K/2]`` and transposes only the packed bytes to ``[..., K/2, N]``.
    Returns the same packed weight and fp32 scale ``[..., K/block, 1, N]``,
    bit for bit: the per-element math and the pair order in each byte match.
    """
    size_n, size_k = w.shape[-2], w.shape[-1]
    num_blocks = size_k // block
    blocked = w.astype(jnp.float32).reshape(*w.shape[:-1], num_blocks, block)
    quantized, scale = _quantize_blocks_to_fp4(blocked, axis=-1)
    pairs = quantized.reshape(*w.shape[:-1], size_k // 2, 2)  # [..., N, K/2, 2]
    packed = jax.lax.bitcast_convert_type(pairs, jnp.uint8)  # [..., N, K/2]
    packed = jnp.swapaxes(packed, -1, -2)  # [..., K/2, N]
    scale = jnp.swapaxes(scale.reshape(*w.shape[:-2], size_n, num_blocks), -1, -2)
    return packed, jnp.expand_dims(scale, -2)


def unpack_packed_fp4_kmajor(w_packed: jax.Array) -> jax.Array:
    """Inverse of the packing in ``quantize_to_native_fp4_kmajor(pack=True)``.

    uint8 ``[..., K/2, N]`` (two e2m1 values per byte along K) -> native
    ``float4_e2m1fn`` ``[..., K, N]``. Lets a caller join packed chunks with a
    uint8 concatenation, which torch supports on TPU where a
    ``float4_e2m1fn_x2`` one is not, and unpack once.
    """
    pairs = jax.lax.bitcast_convert_type(w_packed, jnp.float4_e2m1fn)
    pairs = jnp.swapaxes(pairs, -1, -2)  # [..., K/2, 2, N]
    return pairs.reshape(
        *w_packed.shape[:-2], w_packed.shape[-2] * 2, w_packed.shape[-1]
    )


def _is_fp4_weight(rhs: jax.Array) -> bool:
    return (
        jnp.issubdtype(rhs.dtype, jnp.floating)
        and jax.dtypes.itemsize_bits(rhs.dtype) == 4
    )


# Fixed at import, like the other MoE algorithm selectors: the expert GMMs keep
# two weight buffers with lookahead instead of three (gmm_v2 weight_lookahead).
_GMM_WEIGHT_LOOKAHEAD = envs.TPU_MOE_GMM_WEIGHT_LOOKAHEAD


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
):
    # fp4 weights: keep bf16 activations. Quantizing activations to fp8 collapses
    # fp4 accuracy (error compounds across MoE layers) with no decode speedup
    # (decode is weight-HBM-bound). fp8/int4 weights keep the default fp8 act.
    is_fp4_weight = _is_fp4_weight(rhs)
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
        weight_lookahead=_GMM_WEIGHT_LOOKAHEAD,
    )


# Fixed at import, like the other MoE algorithm selectors: run gate/up and down
# as one kernel (gmm_v2_mlp) where it applies.
_FUSED_EXPERT_MLP = envs.TPU_MOE_FUSED_EXPERT_MLP
# Largest routed-row count (static GMM rows) that runs gate/up and down as one
# kernel; the largest step timed had 3840. Under EP the rows are the DP group's
# gathered tokens times top-k, so larger decode steps and prefill chunks keep
# the two kernels.
_MLP_KERNEL_MAX_ROWS = 4096
# Row buckets of the planned owner combine's scattering expert kernel below
# its 64-row tile (see scatter_mlp_buckets; the other callers keep gmm_v2's
# default): decode steps route ~10 rows to an expert, so a 16-row body covers
# most tiles.
_SCATTER_MLP_BUCKETS = (16, 32)


def scatter_mlp_buckets(rows_per_expert: float) -> tuple[int, ...]:
    """Row buckets of the scattering expert kernel for experts that get
    ``rows_per_expert`` routes on average: the buckets below that are left
    out. Each bucket compiles a gate/up and a down body; at 128 tokens per
    member (~27 rows per expert) the 16-row bodies ran rarely and made the
    tile loop's code an instruction overlay reloaded at every call."""
    return tuple(
        b
        for i, b in enumerate(_SCATTER_MLP_BUCKETS)
        if b >= rows_per_expert or i + 1 == len(_SCATTER_MLP_BUCKETS)
    )


def expert_mlp(
    x,
    w1,
    w1_scale,
    w1_bias,
    w2,
    w2_scale,
    w2_bias,
    group_sizes,
    group_offset,
    *,
    activation,
    rhs_quant_dtype=None,
):
    """Gate/up GMM with the fused activation, then the down GMM, per routed row.

    With TPU_MOE_FUSED_EXPERT_MLP, steps of up to _MLP_KERNEL_MAX_ROWS rows run
    both in one kernel (`gmm_v2_mlp`, same results), which streams every
    expert's weights once and keeps the activation in VMEM.
    """
    maybe_quantize_lhs = not _is_fp4_weight(w1)
    if _FUSED_EXPERT_MLP:
        if x.shape[0] > _MLP_KERNEL_MAX_ROWS:
            reason = f"{x.shape[0]} routed rows exceed {_MLP_KERNEL_MAX_ROWS}"
        elif w1_bias is not None or w2_bias is not None:
            reason = "expert biases"
        elif w1.dtype != w2.dtype:
            reason = f"w1 dtype {w1.dtype} differs from w2 dtype {w2.dtype}"
        else:
            reason = mlp_unsupported_reason(
                x,
                w1,
                w1_scale,
                w2,
                w2_scale,
                group_sizes,
                fuse_act=activation,
                maybe_quantize_lhs=maybe_quantize_lhs,
                rhs_quant_dtype=rhs_quant_dtype,
            )
        if reason is None:
            return gmm_v2_mlp(
                x,
                w1,
                w2,
                group_sizes,
                w1_scale,
                w2_scale,
                group_offset[0],
                fuse_act=activation,
                maybe_quantize_lhs=maybe_quantize_lhs,
                rhs_quant_dtype=rhs_quant_dtype,
            )
        logger.info_once("MoE expert MLP runs as two gmm_v2 kernels: %s", reason)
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
    )
    packing_factor = get_packing_factor(w2.dtype, rhs_quant_dtype)
    gmm1_res = gmm1_res[:, : w2.shape[1] * packing_factor]
    return gmm_wrapper(
        gmm1_res,
        w2,
        w2_scale,
        w2_bias,
        group_sizes,
        group_offset,
        zero_initialize=False,
        preferred_element_type=x.dtype,
        rhs_quant_dtype=rhs_quant_dtype,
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


def _valid_group_sizes(
    ids: jax.Array, valid: jax.Array, local_num_experts: int
) -> jax.Array:
    """Routes per local expert: a one-hot count of the valid flat ``ids``."""
    counts = jax.nn.one_hot(
        jnp.where(valid, ids, 0), local_num_experts, dtype=jnp.int32
    ) * valid[:, None].astype(jnp.int32)
    return counts.sum(axis=0)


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
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Prepare the local-only routing layout using already-local expert ids.

    With ``skip_padded_tokens=True`` the valid mask also drops the padded rows'
    routes. With ``row_info`` (BF16 MoE: a 1-D boolean padding mask of length
    ``num_tokens_local`` where ``True`` marks a padded row), padded rows are
    dropped by mask and real rows keep stock dispatch even if a routing weight
    is zero. Without ``row_info`` (FP8 / MXFP4 MoE), the caller zeroed the
    padded rows' routing weights and routes whose weight is zero are dropped.
    ``row_info`` is ignored without ``skip_padded_tokens``.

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
        is_padding = row_info.reshape(-1)
        assert is_padding.shape[0] == num_tokens_local, (
            f"row_info length ({is_padding.shape[0]}) != num_tokens "
            f"({num_tokens_local})"
        )
        valid_mask = (topk_indices_flat >= 0) & (~is_padding.astype(jnp.bool_)).repeat(
            topk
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
        group_sizes_local = _valid_group_sizes(
            topk_indices_flat, valid_mask, local_num_experts
        )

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
) -> jax.Array:
    """Run grouped GEMM for routed tokens and reduce back to tokens.

    The valid-mask gating below is a no-op for non-EP runs without
    padded-token skipping (mask is all True); with skipping it also zeroes
    the contributions of the dropped padded routes. It keeps the single code
    path uniform for both EP and non-EP.
    EP uses SparseCore ragged_gather + ragged_gather_reduce for token movement.
    """
    group_offset = jnp.array([0], dtype=jnp.int32)

    topk_weights = topk_weights_flat.reshape((num_tokens, topk))
    valid_mask = valid_mask_flat.reshape((num_tokens, topk))

    gmm2_res = expert_mlp(
        x,
        w1,
        w1_scale,
        w1_bias,
        w2,
        w2_scale,
        w2_bias,
        group_sizes,
        group_offset,
        activation=activation,
        rhs_quant_dtype=rhs_quant_dtype,
    )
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
            # The kernel pads destination tokens to one 64-token block per
            # SparseCore row partition: require at least one full block and
            # padding of at most half the batch.
            alignment = token_block_alignment(gmm2_res.shape[-1], tpu_info)
            padded_tokens = -(-num_tokens // alignment) * alignment
            if num_tokens >= alignment and padded_tokens * 2 <= num_tokens * 3:
                return ragged_gather_reduce_v3(
                    gmm2_res,
                    argsort_revert_indices,
                    topk_weights_flat,
                    valid_mask_flat,
                    reduce_group_size=topk,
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


def local_expert_routing(
    topk_weights: jax.Array,
    topk_ids: jax.Array,
    experts_start: jax.Array,
    local_num_experts: int,
) -> tuple[jax.Array, jax.Array]:
    """EP routing in local expert ids: a route to another rank's expert gets
    id -1 and weight 0."""
    local_ids = topk_ids - experts_start
    valid = (local_ids >= 0) & (local_ids < local_num_experts)
    topk_weights = jnp.where(valid, topk_weights, jnp.zeros_like(topk_weights))
    topk_ids = jnp.where(valid, local_ids, jnp.full_like(local_ids, -1))
    return topk_weights, topk_ids


def sort_local_routes(
    topk_weights: jax.Array,
    topk_ids: jax.Array,
    *,
    local_num_experts: int,
    max_local_routes: int,
    skip_padded_tokens: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """The first ``max_local_routes`` flat routes (``token * topk + k``) in
    expert order, where the one-hot path of ``prepare_routed_gmm_inputs``
    places them: ``(route_sorted, weights_sorted, valid_sorted, group_sizes)``.

    ``topk_ids`` [S, K] holds local expert ids, -1 for no local expert
    (``skip_padded_tokens`` also drops zero-weight routes). Valid routes sort
    first, each expert's in route order; ``valid_sorted`` flags them. One
    sort orders packed (expert, route) keys and carries the weights, so no
    gather or inverse permutation is needed.
    """
    ids = topk_ids.reshape(-1)
    weights = topk_weights.reshape(-1)
    num_routes = ids.shape[0]
    valid = (ids >= 0) & (weights != 0) if skip_padded_tokens else ids >= 0
    keys = jnp.where(valid, ids, local_num_experts)
    route_bits = max(1, (num_routes - 1).bit_length())
    assert local_num_experts.bit_length() + route_bits < 32
    route = jnp.arange(num_routes, dtype=jnp.int32)
    # Keys are unique, so the order is the stable argsort of the expert ids.
    packed, weights_sorted = jax.lax.sort(
        (jnp.left_shift(keys, route_bits) | route, weights), num_keys=1
    )
    packed = packed[:max_local_routes]
    weights_sorted = weights_sorted[:max_local_routes]
    route_sorted = jnp.bitwise_and(packed, (1 << route_bits) - 1)
    valid_sorted = jnp.right_shift(packed, route_bits) < local_num_experts
    group_sizes = _valid_group_sizes(ids, valid, local_num_experts)
    return route_sorted, weights_sorted, valid_sorted, group_sizes


def onehot_moe_local_routes(
    hidden_states: jax.Array,
    w1: jax.Array,
    w1_scale: jax.Array | None,
    w1_bias: jax.Array | None,
    w2: jax.Array,
    w2_scale: jax.Array | None,
    w2_bias: jax.Array | None,
    topk_weights: jax.Array,
    topk_ids: jax.Array,
    *,
    max_local_routes: int,
    padded_hidden_size: int,
    activation: str,
    rhs_quant_dtype: jnp.dtype | None = None,
    skip_padded_tokens: bool = False,
) -> jax.Array:
    """One-hot permute, expert GMM and one-hot combine over the first
    ``max_local_routes`` routes in expert order.

    The caller guarantees that at most ``max_local_routes`` routes are valid
    (local expert ids, ``topk_ids`` >= 0). Valid routes sort first, so every
    one of them keeps the position it has in the one-hot path of
    ``prepare_routed_gmm_inputs`` and ``moe_gmm`` (``sort_local_routes``),
    and the permuted rows, GMM rows and combine weights are the ones that path
    computes; the matmuls skip the rows of the invalid routes.
    """
    num_tokens = hidden_states.shape[0]
    topk = topk_ids.shape[1]
    route_sorted, weights_sorted, valid_sorted, group_sizes = sort_local_routes(
        topk_weights,
        topk_ids,
        local_num_experts=w1.shape[0],
        max_local_routes=max_local_routes,
        skip_padded_tokens=skip_padded_tokens,
    )
    token_sorted = route_sorted // topk

    onehot = jax.nn.one_hot(token_sorted, num_tokens, dtype=hidden_states.dtype)
    x = onehot @ hidden_states
    x = jnp.pad(x, ((0, 0), (0, padded_hidden_size - x.shape[1])))
    group_offset = jnp.array([0], dtype=jnp.int32)
    gmm2_res = expert_mlp(
        x,
        w1,
        w1_scale,
        w1_bias,
        w2,
        w2_scale,
        w2_bias,
        group_sizes,
        group_offset,
        activation=activation,
        rhs_quant_dtype=rhs_quant_dtype,
    )
    # Rows past the computed prefix are never written by the GMM.
    computed = jnp.arange(gmm2_res.shape[0], dtype=jnp.int32) < group_sizes.sum(
        dtype=jnp.int32
    )
    gmm2_res = jnp.where(computed[:, None], gmm2_res, 0)
    combine = onehot.T.astype(gmm2_res.dtype) * weights_sorted * valid_sorted
    return (combine @ gmm2_res).astype(x.dtype)


def scatter_moe_supported(
    hidden_states,
    w1,
    w2,
    w1_scale,
    w2_scale,
    *,
    num_routes: int,
    max_local_routes: int,
    activation: str,
    use_sparse_core: bool,
    onehot_moe_permute_threshold: int,
    rhs_quant_dtype=None,
    row_gather: bool = False,
    stage: ScatterStage | None = None,
) -> bool:
    """Whether `fused_moe_scatter` takes these static shapes: the EP step runs
    the local-routes one-hot path of `fused_moe_func` with the fused expert
    kernel, within `expert_mlp`'s row cap and `gmm_v2_mlp`'s admission.
    ``row_gather``: the routes' rows come from `gather_rows`, not the one-hot
    permute, so neither its bound nor the row cap applies (the expert kernel
    computes only the routes a step has). ``stage``: the expert kernel's row
    stages, whose VMEM it counts (default: its default stage slots, no owner
    tail); with ``stage.wave`` the routes' rows land while it runs
    (`fused_moe_scatter_planned`'s ``wave_lhs``), which takes whole fp8 tiles
    of rows.

    The exchange calls `gmm_v2_mlp_scatter` itself, so this admission does not
    depend on TPU_MOE_FUSED_EXPERT_MLP, which picks `expert_mlp`'s kernels."""
    if w1_scale is None or w2_scale is None:
        return False
    if w1_scale.ndim == 3:
        w1_scale = jax.ShapeDtypeStruct(
            w1_scale.shape[:2] + (1,) + w1_scale.shape[2:], w1_scale.dtype
        )
    if w2_scale.ndim == 3:
        w2_scale = jax.ShapeDtypeStruct(
            w2_scale.shape[:2] + (1,) + w2_scale.shape[2:], w2_scale.dtype
        )
    num_tokens, hidden_size = hidden_states.shape
    local_routes = min(max_local_routes or num_routes, num_routes)
    if not (
        use_sparse_core
        and (row_gather or local_routes <= onehot_moe_permute_threshold)
        and envs.TPU_MOE_OWNER_OUTPUT_MODE.lower() != "on"
        and not (0 < num_tokens <= _DENSE_EXPERT_THRESHOLD)
        and (row_gather or local_routes <= _MLP_KERNEL_MAX_ROWS)
        and w1.dtype == w2.dtype
        and get_packing_factor(w1.dtype, rhs_quant_dtype) == 1
        and w1.shape[1] == hidden_size
        and w2.shape[2] == hidden_size
        and scatter_rows_supported(hidden_states.dtype, hidden_size)
    ):
        return False
    rows = jax.ShapeDtypeStruct((local_routes, hidden_size), hidden_states.dtype)
    reason = mlp_unsupported_reason(
        rows,
        w1,
        w1_scale,
        w2,
        w2_scale,
        jax.ShapeDtypeStruct((w1.shape[0],), jnp.int32),
        fuse_act=activation,
        maybe_quantize_lhs=not _is_fp4_weight(w1),
        rhs_quant_dtype=rhs_quant_dtype,
        stage=stage or ScatterStage(DEFAULT_SCATTER_STAGE_SLOTS),
    )
    return reason is None


def scatter_route_plan(
    topk_weights: jax.Array,
    topk_ids: jax.Array,
    experts_start: jax.Array,
    row_member: jax.Array,
    row_dest: jax.Array,
    *,
    local_num_experts: int,
    topk: int,
    skip_padded_tokens: bool,
    max_local_routes: int,
    dtype,
):
    """The local routes of `fused_moe_scatter`'s rows in expert order: per
    sorted route, its row and destination (member, row), and the routes per
    local expert. Sorted entries past the local routes are never computed.
    The routing is masked as `fused_moe_func`'s one-hot EP path masks it and
    sorted by its `sort_local_routes`, so the rows are the ones it computes."""
    topk_weights = topk_weights.astype(dtype)
    topk_weights = jnp.where(jnp.isfinite(topk_weights), topk_weights, 0)
    topk_weights, topk_ids = local_expert_routing(
        topk_weights, topk_ids, experts_start, local_num_experts
    )
    route_sorted, _, _, group_sizes = sort_local_routes(
        topk_weights,
        topk_ids,
        local_num_experts=local_num_experts,
        max_local_routes=max_local_routes,
        skip_padded_tokens=skip_padded_tokens,
    )
    token_sorted = route_sorted // topk
    dest_member = row_member[token_sorted]
    dest_row = row_dest.reshape(-1)[route_sorted]
    return token_sorted, group_sizes, dest_member, dest_row


@functools.partial(
    jax.jit,
    static_argnames=(
        "topk",
        "activation",
        "rhs_quant_dtype",
        "skip_padded_tokens",
        "max_local_routes",
        "num_recv_rows",
        "num_extra_recv_rows",
        "axis",
        "num_members",
        "collective_id",
    ),
)
def fused_moe_scatter(
    hidden_states: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array,
    w2_scale: jax.Array,
    topk_weights: jax.Array,
    topk_ids: jax.Array,
    experts_start: jax.Array,
    row_member: jax.Array,
    row_dest: jax.Array,
    me: jax.Array,
    expected: jax.Array,
    extra: tuple[jax.Array, ...] | None = None,
    tail=None,
    *,
    topk: int,
    activation: str,
    rhs_quant_dtype=None,
    skip_padded_tokens: bool = False,
    max_local_routes: int,
    num_recv_rows: int,
    num_extra_recv_rows: int = 0,
    axis,
    num_members,
    collective_id: int,
):
    """The EP local-routes path of `fused_moe_func` up to the expert outputs,
    which go to their owners instead of being combined here.

    Row `r` of ``hidden_states`` belongs to member ``row_member[r]``; its
    route ``k`` lands at row ``row_dest[r, k]`` of that member's receive
    buffer, unweighted (the owner applies the routing weights). Returns this
    member's receive buffer, with ``extra`` the (receive, second receive) pair,
    with ``tail`` the engine's owner sums (see `gmm_v2_mlp_scatter`);
    ``expected`` counts the rows other members send here. Expert outputs are the
    ones `fused_moe_func` combines (same permute, same GMM rows).
    """
    token_sorted, group_sizes, dest_member, dest_row = scatter_route_plan(
        topk_weights,
        topk_ids,
        experts_start,
        row_member,
        row_dest,
        local_num_experts=w1.shape[0],
        topk=topk,
        skip_padded_tokens=skip_padded_tokens,
        max_local_routes=max_local_routes,
        dtype=hidden_states.dtype,
    )
    return fused_moe_scatter_planned(
        hidden_states,
        w1,
        w2,
        w1_scale,
        w2_scale,
        token_sorted,
        group_sizes,
        dest_member,
        dest_row,
        me,
        expected,
        extra,
        tail=tail,
        activation=activation,
        rhs_quant_dtype=rhs_quant_dtype,
        num_recv_rows=num_recv_rows,
        num_extra_recv_rows=num_extra_recv_rows,
        axis=axis,
        num_members=num_members,
        collective_id=collective_id,
    )


def onehot_permute(hidden_states: jax.Array, token_sorted: jax.Array) -> jax.Array:
    """Rows ``token_sorted`` of ``hidden_states`` (out of range: a zero row)
    by a one-hot matmul."""
    num_tokens = hidden_states.shape[0]
    # As fused_moe_func's one-hot paths: non-finite values stay with their token.
    hidden_states = jnp.where(jnp.isfinite(hidden_states), hidden_states, 0)
    onehot = jax.nn.one_hot(token_sorted, num_tokens, dtype=hidden_states.dtype)
    return onehot @ hidden_states


# Its own jit puts its ops under a jit(fused_moe_scatter_planned) name scope in
# HLO dumps and profiles, whichever traced caller runs it.
@functools.partial(
    jax.jit,
    static_argnames=(
        "activation",
        "rhs_quant_dtype",
        "num_recv_rows",
        "num_extra_recv_rows",
        "axis",
        "num_members",
        "collective_id",
        "row_gather",
        "fp8_combine",
        "buckets",
        "stage_slots",
    ),
)
def fused_moe_scatter_planned(
    hidden_states: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array,
    w2_scale: jax.Array,
    token_sorted: jax.Array,
    group_sizes: jax.Array,
    dest_member: jax.Array,
    dest_row: jax.Array,
    me: jax.Array,
    expected: jax.Array,
    extra: tuple[jax.Array, ...] | None = None,
    src_rows=None,
    tail=None,
    row_scale=None,
    wave_lhs=None,
    *,
    activation: str,
    rhs_quant_dtype=None,
    num_recv_rows: int,
    num_extra_recv_rows: int = 0,
    axis,
    num_members,
    collective_id: int,
    row_gather: bool = False,
    fp8_combine: bool = False,
    buckets: tuple[int, ...] | None = None,
    stage_slots: int = DEFAULT_SCATTER_STAGE_SLOTS,
):
    """`fused_moe_scatter` from its route plan (see `scatter_route_plan`):
    sorted route ``j`` computes row ``token_sorted[j]`` of ``hidden_states``
    (out of range: a zero row) with the expert its position in
    ``group_sizes`` names, and its output goes to row ``dest_row[j]`` of
    member ``dest_member[j]``.

    ``row_gather``: ``hidden_states`` holds whole-tile rows [R, 16, H / 16]
    and `gather_rows` copies out the computed routes' rows, the same rows
    the one-hot permute gives; ``src_rows`` [1] (default R) bounds the rows
    they come from. ``row_scale`` [R] (with ``row_gather``): ``hidden_states``
    holds fp8 row words [R, 8, H / 32] and row ``r`` stands for bf16
    ``hidden_states[r] * row_scale[r]`` (see `gather_rows`).

    ``wave_lhs`` = (recv, row_scale_sorted, wave_sems, sentinels, runs): the
    routes' rows instead land while the expert kernel runs (see
    `gmm_v2_mlp_scatter`), fp8 row words in runs, sorted route ``j``'s
    where ``runs`` (`local_route_plan`'s sender regions) puts it, with token
    scale ``row_scale_sorted[j]``, and ``sentinels[0]`` more rows on the
    last semaphore; ``hidden_states`` and ``token_sorted`` are not read. The
    routes are a multiple of 16.

    ``fp8_combine`` (with ``tail``): the output rows travel as fp8 with a
    float32 scale each (see `gmm_v2_mlp_scatter`). ``stage_slots``: see
    `gmm_v2_mlp_scatter`."""
    if w1_scale.ndim == 3:
        w1_scale = jnp.expand_dims(w1_scale, 2)
    if w2_scale.ndim == 3:
        w2_scale = jnp.expand_dims(w2_scale, 2)
    if wave_lhs is not None:
        x = None
    elif row_gather:
        # The expert kernel takes rows in whole 16-row tiles; it pads the
        # same way when the routes are not.
        pad = -token_sorted.shape[0] % 16
        if pad:
            token_sorted, dest_member, dest_row = (
                jnp.pad(a, (0, pad)) for a in (token_sorted, dest_member, dest_row)
            )
        if src_rows is None:
            src_rows = jnp.full((1,), hidden_states.shape[0], jnp.int32)
        x = gather_rows(hidden_states, token_sorted, group_sizes, src_rows, row_scale)
    else:
        x = onehot_permute(hidden_states, token_sorted)
    return gmm_v2_mlp_scatter(
        x,
        w1,
        w2,
        group_sizes,
        w1_scale,
        w2_scale,
        jnp.array([0], dtype=jnp.int32),
        dest_member,
        dest_row,
        me,
        expected,
        extra,
        tail,
        wave_lhs,
        num_recv_rows=num_recv_rows,
        num_extra_recv_rows=num_extra_recv_rows,
        axis=axis,
        num_members=num_members,
        collective_id=collective_id,
        fuse_act=activation,
        buckets=buckets,
        maybe_quantize_lhs=not _is_fp4_weight(w1),
        rhs_quant_dtype=rhs_quant_dtype,
        fp8_combine=fp8_combine,
        stage_slots=stage_slots,
    )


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
        "max_local_routes",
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
    max_local_routes: int = 0,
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

    ``max_local_routes`` > 0 promises that at most that many routes hit a local
    expert: the one-hot EP path then runs as ``onehot_moe_local_routes`` and
    permutes, multiplies and combines only those rows, with the same results.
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

    num_routes = num_tokens * topk
    # The local-routes path materializes only the routes it is promised, so
    # those (not all routes) decide whether its one-hot matmuls are cheap.
    local_routes = min(max_local_routes, num_routes)
    local_routes_path = (
        max_local_routes > 0
        and use_ep
        and use_sparse_core
        and local_routes <= onehot_moe_permute_threshold
        and envs.TPU_MOE_OWNER_OUTPUT_MODE.lower() != "on"
    )
    assert not local_routes_path or (row_info is None and not return_rows), (
        "max_local_routes takes neither row_info nor return_rows"
    )
    if (
        use_ep and use_sparse_core and num_routes <= onehot_moe_permute_threshold
    ) or local_routes_path:
        # The one-hot permute and unpermute are matmuls across all tokens, and
        # 0 * NaN == NaN: one token with a non-finite hidden state or routing
        # weight would turn every token's output into NaN. Zero those values
        # so the damage stays with that token.
        hidden_states = jnp.where(jnp.isfinite(hidden_states), hidden_states, 0)
        topk_weights = jnp.where(jnp.isfinite(topk_weights), topk_weights, 0)

    if use_ep and experts_start is not None:
        topk_weights, topk_ids = local_expert_routing(
            topk_weights, topk_ids, experts_start, w1.shape[0]
        )

    # Decode services also compile large prefill buckets. Apply the token
    # threshold before kernel admission so those buckets retain routed GMM.
    # The row-mask filter (``row_info``) is implemented only in the routed
    # path below; BF16 does not reach the dense-expert kernel today (it admits
    # FP8 weights only), and the first condition keeps it that way if that
    # changes.
    if (
        row_info is None
        and not return_rows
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
        return dense_expert_moe(
            hidden_states, w1, w2, w1_scale, w2_scale, topk_weights, topk_ids
        )

    if local_routes_path:
        return onehot_moe_local_routes(
            hidden_states,
            w1,
            w1_scale,
            w1_bias,
            w2,
            w2_scale,
            w2_bias,
            topk_weights,
            topk_ids,
            max_local_routes=local_routes,
            padded_hidden_size=padded_hidden_size,
            activation=activation,
            rhs_quant_dtype=rhs_quant_dtype,
            skip_padded_tokens=skip_padded_tokens,
        )[:num_tokens, :hidden_size]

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
    )
    return x[:num_tokens, :hidden_size]
