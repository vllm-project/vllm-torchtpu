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
from collections.abc import Mapping
from typing import NamedTuple

import jax
from jax import numpy as jnp
from jax.experimental.pallas import tpu as pltpu

import vllm_torchtpu.envs as envs
from vllm_torchtpu.kernels.experimental.moe_dense_expert import (
    can_use_dense_expert,
    dense_expert_moe,
)
from vllm_torchtpu.kernels.experimental.moe_lowtok import (
    MOE_LOWTOK_MAX_TOKENS,
    can_use_moe_lowtok,
    moe_lowtok,
)
from vllm_torchtpu.kernels.experimental.moe_lowtok import (
    routing_table as moe_lowtok_routing_table,
)
from vllm_torchtpu.kernels.megablox.gmm_v2 import get_packing_factor, gmm_v2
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


_ragged_gather_reduce_v2_bf16 = functools.partial(
    ragged_gather_reduce_v2, direct_bf16=True
)


def _select_ragged_gather_reduce(version: str):
    return {
        "v1": ragged_gather_reduce_v1,
        "v2": ragged_gather_reduce_v2,
        "v2_bf16": _ragged_gather_reduce_v2_bf16,
        "v3": ragged_gather_reduce_v3,
    }[version]


# The server sets its environment before importing model code, so the selected
# EP combine remains fixed for the process lifetime. The default is v2; set
# RAGGED_GATHER_REDUCE_VERSION=v2_bf16 for direct packed BF16 output from v2,
# or set RAGGED_GATHER_REDUCE_VERSION=v3 for the destination-major EP kernel.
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
# The few-token kernel's row cap for routed ids, 0 while it is not armed. A
# model rule sets it at weight load (set_lowtok_max_tokens). The fused MoE op
# takes the cap as fused_moe_func's static `lowtok_max_tokens` and keys its
# cache on it (layers/adapter/fused_moe.py), so an op built under one cap is
# never reused under another.
_MOE_LOWTOK_MAX_TOKENS = 0


def set_lowtok_max_tokens(rows: int) -> None:
    """Arm (0 < rows <= MOE_LOWTOK_MAX_TOKENS) or disarm (0) the few-token
    kernel for routed ids, for the fused MoE ops built from then on."""
    global _MOE_LOWTOK_MAX_TOKENS
    rows = int(rows)
    if not 0 <= rows <= MOE_LOWTOK_MAX_TOKENS:
        raise ValueError(
            f"the few-token MoE row cap must be 0 (off) to "
            f"{MOE_LOWTOK_MAX_TOKENS}, the most rows its kernel is built for; "
            f"got {rows}"
        )
    _MOE_LOWTOK_MAX_TOKENS = rows


def armed_lowtok_max_tokens() -> int:
    """The few-token kernel's row cap for routed ids, 0 when it is not armed."""
    return _MOE_LOWTOK_MAX_TOKENS


# The few-token kernel's row cap per expert-parallel size, set by the rule of
# a model it was measured on (set_lowtok_row_caps); empty, the default, keeps
# every model on the grouped path. The FP8 MoE method's few-token prebuild
# (layers/adapter/quantization/moe_lowtok_scores) arms a layer at its size's
# cap. Like the rule's other settings, the caps last for the whole process;
# nothing clears them.
_LOWTOK_ROW_CAPS: dict[int, int] = {}


def set_lowtok_row_caps(caps: Mapping[int, int]) -> None:
    """The few-token kernel's row cap (rows per MoE call across the node, at
    most MOE_LOWTOK_MAX_TOKENS) for each expert-parallel size in ``caps``;
    every other size keeps the grouped path."""
    global _LOWTOK_ROW_CAPS
    for ep, rows in caps.items():
        if not 0 < int(rows) <= MOE_LOWTOK_MAX_TOKENS:
            raise ValueError(
                f"the few-token MoE row cap at EP{ep} must be 1 to "
                f"{MOE_LOWTOK_MAX_TOKENS}; got {rows}"
            )
    _LOWTOK_ROW_CAPS = {int(ep): int(rows) for ep, rows in caps.items()}


def lowtok_row_cap(ep_size: int) -> int:
    """The few-token kernel's row cap at this expert-parallel size, 0 where no
    model rule set one."""
    return _LOWTOK_ROW_CAPS.get(int(ep_size), 0)


class GmmFp8MoeSchedule(NamedTuple):
    """The grouped matmul's FP8 MoE schedule: gmm_v2's static ``rhs_stream``
    and ``tuned_fp8_moe``."""

    rhs_stream: bool = False
    tuned_fp8_moe: bool = False


# The schedule the MoE ops ask gmm_v2 for, off until a model rule sets it at
# load (set_gmm_fp8_moe_schedule). Every op that runs fused_moe_func's grouped
# path reads it when the op is built, passes it as fused_moe_func's static
# `gmm_rhs_stream` and `gmm_tuned_fp8_moe` and keys its cache on it (the fused
# MoE op in layers/adapter/fused_moe.py, and the GMM paths of the fused MoE
# decode and TP decode ops, for example). The TPU compilation hash covers it
# too, so an op or program built under one schedule is never reused under
# another. gmm_v2's other callers (the linear layers) never pass it.
_GMM_FP8_MOE_SCHEDULE = GmmFp8MoeSchedule()


def set_gmm_fp8_moe_schedule(*, rhs_stream: bool, tuned_fp8_moe: bool) -> None:
    """Set the grouped matmul schedule for the MoE ops built from then on:
    whole-expert rhs slabs streamed through emit_pipeline's look-ahead
    buffers, the first slab's copy started by hand (``rhs_stream``), and the
    tuned FP8 MoE tiles with the rhs-scale hoist (``tuned_fp8_moe``)."""
    global _GMM_FP8_MOE_SCHEDULE
    _GMM_FP8_MOE_SCHEDULE = GmmFp8MoeSchedule(bool(rhs_stream), bool(tuned_fp8_moe))


def gmm_fp8_moe_schedule() -> GmmFp8MoeSchedule:
    """The grouped matmul schedule the MoE ops pass to gmm_v2."""
    return _GMM_FP8_MOE_SCHEDULE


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
    rhs_global_scale=None,
    rhs_stream=False,
    tuned_fp8_moe=False,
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
        rhs_global_scale=rhs_global_scale,
        rhs_stream=rhs_stream,
        tuned_fp8_moe=tuned_fp8_moe,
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
    # The non-EP path without the counting sort or the single packed sort
    # (above the single-sort cap, or with both turned off): one argsort for
    # the forward permutation and one for its inverse. token_indices_flat
    # repeats each token id topk times, so the token ids in sorted order
    # are the forward permutation divided by topk, with no packed sort.
    if not use_ep and sorted_indices is not None and argsort_revert_indices is None:
        token_indices_sorted = sorted_indices // topk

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
    w1_global_scale: jax.Array | None = None,
    w2_global_scale: jax.Array | None = None,
    rhs_stream: bool = False,
    tuned_fp8_moe: bool = False,
) -> jax.Array:
    """Run grouped GEMM for routed tokens and reduce back to tokens.

    The valid-mask gating below is a no-op for non-EP runs without
    padded-token skipping (mask is all True); with skipping it also zeroes
    the contributions of the dropped padded routes. It keeps the single code
    path uniform for both EP and non-EP.
    EP uses SparseCore ragged_gather + ragged_gather_reduce for token movement.
    ``rhs_stream`` and ``tuned_fp8_moe`` are gmm_v2's, for both projections.
    """
    group_offset = jnp.array([0], dtype=jnp.int32)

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
        rhs_global_scale=w1_global_scale,
        rhs_stream=rhs_stream,
        tuned_fp8_moe=tuned_fp8_moe,
    )
    packing_factor = get_packing_factor(w2.dtype, rhs_quant_dtype)
    gmm1_res = gmm1_res[:, : w2.shape[1] * packing_factor]

    topk_weights = topk_weights_flat.reshape((num_tokens, topk))
    valid_mask = valid_mask_flat.reshape((num_tokens, topk))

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
        rhs_global_scale=w2_global_scale,
        rhs_stream=rhs_stream,
        tuned_fp8_moe=tuned_fp8_moe,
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
        "lowtok_max_tokens",
        "num_primary_experts",
        "gmm_rhs_stream",
        "gmm_tuned_fp8_moe",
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
    w1_global_scale: jax.Array | None = None,
    w2_global_scale: jax.Array | None = None,
    topk: int = 1,
    activation: str = "silu",
    use_ep: bool = False,
    use_sparse_core: bool = True,
    onehot_moe_permute_threshold: int = 0,
    rhs_quant_dtype: jnp.dtype | None = None,
    skip_padded_tokens: bool = False,
    topk_weights_float32: bool = False,
    return_rows: bool = False,
    lowtok_max_tokens: int = 0,
    num_primary_experts: int | None = None,
    gmm_rhs_stream: bool = False,
    gmm_tuned_fp8_moe: bool = False,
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

    For NVFP4 compact block scales, ``w1_scale`` / ``w2_scale`` may be 3D
    ``uint8`` (bitcast ``float8_e4m3fn``) with shape ``[E, K // block, N]``,
    paired with required FP32 ``w1_global_scale`` / ``w2_global_scale`` of
    shape ``[E, 1, N]`` forwarded to ``gmm_v2(..., rhs_global_scale=...)``.

    ``lowtok_max_tokens`` (static) arms the few-token kernel for EP calls of at
    most that many rows (0, the default: off); the fused MoE op passes the cap
    armed when it was built (``set_lowtok_max_tokens``).

    ``num_primary_experts`` bounds the local expert ids (copy slots follow the
    primaries); ``None``, the default, uses every local slot.

    ``gmm_rhs_stream`` and ``gmm_tuned_fp8_moe`` (static, default off) are
    gmm_v2's ``rhs_stream`` and ``tuned_fp8_moe`` for the grouped path; each
    MoE op that calls it passes the schedule set when the op was built
    (``set_gmm_fp8_moe_schedule``).
    """

    # Compact 3D uint8 E4M3 block scales require their paired FP32 global scales.
    for name, scale, gscale in (
        ("w1_scale", w1_scale, w1_global_scale),
        ("w2_scale", w2_scale, w2_global_scale),
    ):
        if (
            scale is not None
            and scale.ndim == 3
            and scale.dtype == jnp.uint8
            and gscale is None
        ):
            raise ValueError(
                f"Compact 3D uint8 {name} requires its corresponding global scale."
            )
    # Convert 3D non-compact scale [experts, blocks, N] to 4D [experts, blocks, 1, N]
    # expected by gmm_v2; preserve compact 3D uint8 E4M3 scales.
    if w1_scale is not None and w1_scale.ndim == 3 and w1_scale.dtype != jnp.uint8:
        w1_scale = jnp.expand_dims(w1_scale, 2)
    if w2_scale is not None and w2_scale.ndim == 3 and w2_scale.dtype != jnp.uint8:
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

    owned = w1.shape[0]
    if use_ep and experts_start is not None:
        owned = w1.shape[0] if num_primary_experts is None else num_primary_experts
        if not 0 < owned <= w1.shape[0]:
            raise ValueError(
                f"num_primary_experts={num_primary_experts} must be between 1 "
                f"and the {w1.shape[0]} local weight slots (w1.shape[0])"
            )
        local_ids = topk_ids - experts_start
        valid = (local_ids >= 0) & (local_ids < owned)
        topk_weights = jnp.where(valid, topk_weights, jnp.zeros_like(topk_weights))
        topk_ids = jnp.where(valid, local_ids, jnp.full_like(local_ids, -1))

    # Like the dense-expert branch below, the few-token kernel returns the
    # weighted sum and reads neither the row mask nor global scales.
    if (
        lowtok_max_tokens > 0
        and row_info is None
        and not return_rows
        and w1_global_scale is None
        and w2_global_scale is None
        and use_ep
        and experts_start is not None
        and 0 < num_tokens <= lowtok_max_tokens
        and can_use_moe_lowtok(
            hidden_states,
            w1,
            w2,
            w1_scale,
            w2_scale,
            w1_bias,
            w2_bias,
            activation=activation,
            rhs_quant_dtype=rhs_quant_dtype,
        )
    ):
        logger.info_once(
            "Selected the experimental few-token MoE kernel (max tokens %d)",
            lowtok_max_tokens,
        )
        route = moe_lowtok_routing_table(topk_ids, topk_weights, owned)
        return moe_lowtok(hidden_states, route, w1, w1_scale, w2, w2_scale)

    # Decode services also compile large prefill buckets. Apply the token
    # threshold before kernel admission so those buckets retain routed GMM.
    # The row-mask filter (``row_info``) is implemented only in the routed
    # path below; BF16 does not reach the dense-expert kernel today (it admits
    # FP8 weights only), and the first condition keeps it that way if that
    # changes.
    if (
        row_info is None
        and not return_rows
        and w1_global_scale is None
        and w2_global_scale is None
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
            hidden_states,
            w1,
            w2,
            w1_scale,
            w2_scale,
            topk_weights,
            topk_ids,
            num_primary_experts=owned,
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
        local_num_experts=owned,
        topk=topk,
        use_ep=use_ep,
        use_sparse_core=use_sparse_core,
        onehot_moe_permute_threshold=onehot_moe_permute_threshold,
        skip_padded_tokens=skip_padded_tokens,
        row_info=row_info,
    )
    x = jnp.pad(x, ((0, 0), (0, padded_hidden_size - hidden_size)))
    if return_rows:
        if w1_global_scale is not None or w2_global_scale is not None:
            raise NotImplementedError(
                "fused_moe_func does not support return_rows=True with "
                "w1_global_scale or w2_global_scale."
            )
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
        w1_global_scale=w1_global_scale,
        w2_global_scale=w2_global_scale,
        rhs_stream=gmm_rhs_stream,
        tuned_fp8_moe=gmm_tuned_fp8_moe,
    )
    return x[:num_tokens, :hidden_size]
