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
import re
from typing import NamedTuple

import jax
from jax import numpy as jnp
from jax.experimental.pallas import tpu as pltpu

import vllm_torchtpu.envs as envs
from vllm_torchtpu.kernels import moe_replica_assign
from vllm_torchtpu.kernels.collectives import combine_reduce_scatter as combine_rs
from vllm_torchtpu.kernels.experimental.moe_dense_expert import (
    can_use_dense_expert,
    dense_expert_moe,
)
from vllm_torchtpu.kernels.experimental.moe_dense_expert_fp4 import (
    can_use_dense_expert_fp4,
    dense_expert_moe_fp4,
)
from vllm_torchtpu.kernels.megablox import moe_route_plan
from vllm_torchtpu.kernels.megablox import moe_route_prep
from vllm_torchtpu.kernels.megablox import pair_combine, scale_pairs
from vllm_torchtpu.kernels.megablox import tc_combine as tc_combine_mod
from vllm_torchtpu.kernels.megablox.gmm_v2 import (
    decode_stream_applies,
    dequantize_rows_fp8,
    get_packing_factor,
    gmm_v2,
    gmm_v2_mlp,
)
from vllm_torchtpu.kernels.megablox.moe_onehot_bounded import (
    bounded_onehot_combine,
    bounded_onehot_permute,
    can_use_bounded_onehot,
)
from vllm_torchtpu.kernels.megablox.moe_onehot_unpermute import (
    blockwise_onehot_unpermute,
    can_use_blockwise_onehot_unpermute,
)
from vllm_torchtpu.kernels.megablox.moe_tc_combine import (
    tc_slab_combine,
    tc_slab_combine_ok,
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


def _get_topk_weights_dtype(default_dtype: jnp.dtype) -> jnp.dtype:
    """Returns jnp.float32 if TPU_MOE_TOPK_WEIGHTS_FLOAT32 is enabled,
    else default_dtype.
    """
    return jnp.float32 if envs.TPU_MOE_TOPK_WEIGHTS_FLOAT32 else default_dtype


logger = init_logger(__name__)

# Log once at module import (eager) for env flags
if envs.TPU_MOE_DECODE_STREAM_ROW_MASK:
    logger.info_once(
        "fused_moe_gmm: TPU_MOE_DECODE_STREAM_ROW_MASK=1: row mask output ON for"
        " decode-stream gmm_v2_mlp (fp4 MoE, stream applies, not zero_tail)"
    )
if envs.TPU_MOE_ROUTE_PREP:
    logger.info_once(
        "fused_moe_gmm: TPU_MOE_ROUTE_PREP=1: one-kernel routing prep (remap, sort,"
        " one-hot perm/comb) ON for EP one-hot decode steps with T*topk <= 512"
    )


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
_V3_PAYLOAD_SORT = (
    envs.TPU_MOE_V3_PAYLOAD_SORT and envs.RAGGED_GATHER_REDUCE_VERSION == "v3"
)
if _V3_PAYLOAD_SORT:
    ragged_gather_reduce = functools.partial(
        ragged_gather_reduce_v3, payload_sort=True
    )
# Fixed at import: EP steps of at least this many tokens combine the expert
# outputs on the TensorCore (0 = never). See moe_tc_combine.
_TC_COMBINE_MIN_TOKENS = envs.TPU_MOE_TC_COMBINE_MIN_TOKENS
_FLAT_ROUTING_MIN_TOKENS = envs.TPU_MOE_FLAT_ROUTING_MIN_TOKENS
# Skip padded rows (skip_padded_tokens) only in batches of at least this many
# routes (T * top_k). Below it the rows still run, so the grouped matmul and the
# one-hot permute see the same layout as with the skip off and real rows come
# out bitwise identical; their zero routing weights only drop them from the
# combine. 0 = skip at every size.
_SKIP_PADDED_MIN_ROUTES = envs.TPU_MOE_SKIP_PADDED_MIN_ROUTES
if _TC_COMBINE_MIN_TOKENS or _V3_PAYLOAD_SORT or _FLAT_ROUTING_MIN_TOKENS:
    logger.info(
        "MoE row movement: TPU_MOE_TC_COMBINE_MIN_TOKENS=%d "
        "TPU_MOE_V3_PAYLOAD_SORT=%d TPU_MOE_FLAT_ROUTING_MIN_TOKENS=%d",
        _TC_COMBINE_MIN_TOKENS,
        int(_V3_PAYLOAD_SORT),
        _FLAT_ROUTING_MIN_TOKENS,
    )

_ONEHOT_AUTO_CAP = 512
# Fixed at import, like the other MoE algorithm selectors.
_DENSE_EXPERT_THRESHOLD = envs.TPU_MOE_DENSE_EXPERT_THRESHOLD
_DENSE_FP4_MAX_TOKENS = envs.TPU_MOE_DENSE_FP4_MAX_TOKENS
# Fixed at import: steps of up to this many tokens run the dense fp4 kernel on
# the dual layout's TP-sliced experts when the op passes them.
_DUAL_LAYOUT_MAX_TOKENS = envs.TPU_MOE_DUAL_LAYOUT_MAX_TOKENS
# Fixed at import (from r15-merge): steps above _DENSE_FP4_MAX_TOKENS and up
# to this many tokens run the dense fp4 kernel on each expert's own routes
# (sparse rows) instead of sort + permute + GMM + combine. 0 = off.
_DENSE_FP4_SPARSE_MAX_TOKENS = envs.TPU_MOE_DENSE_FP4_SPARSE_MAX_TOKENS
# The dense fp4 kernel serves EP ranks; TP-MoE ranks (every expert's slice,
# all ids local) only while a dense fp4 lever from r15-merge is set, so with
# those unset the TP-MoE path is unchanged.
_DENSE_FP4_TP_MOE = _DENSE_FP4_SPARSE_MAX_TOKENS > 0
# Fixed at import: one-hot permute/combine over the valid prefix only.
_BOUNDED_ONEHOT = envs.TPU_MOE_BOUNDED_ONEHOT
# Fixed at import: build the MoE permutation from one packed sort.
_SINGLE_SORT = envs.TPU_MOE_SINGLE_SORT
# Fixed at import: let the counting sort replace the comparison sorts on the
# non-ragged paths (EP one-hot permute and non-EP TP). Off, those paths run
# the packed single sort or the three-sort form; ragged permute is unaffected.
_COUNTING_SORT = envs.TPU_MOE_COUNTING_SORT
# Fixed at import: the valid route count comes from the counting sort.
_VALID_COUNT_FROM_SORT = envs.TPU_MOE_VALID_COUNT_FROM_SORT
if _VALID_COUNT_FROM_SORT:
    # warning: imported before vLLM sets the worker log level; the proof line.
    logger.warning(
        "TPU_MOE_VALID_COUNT_FROM_SORT=1 on: the MoE combine's computed-row "
        "count comes from the counting sort's bucket bases"
    )
# Fixed at import: the EP one-hot decode routing metadata from one kernel.
_ROUTE_PLAN_KERNEL = envs.TPU_MOE_ROUTE_PLAN_KERNEL
if _ROUTE_PLAN_KERNEL:
    logger.warning(
        "TPU_MOE_ROUTE_PLAN_KERNEL=1 on: EP one-hot MoE routing metadata from "
        "the moe_route_plan kernel"
    )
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


def onehot_permute_threshold_bound() -> int:
    """An upper bound of `resolve_onehot_permute_threshold` that reads no
    device info (so a traced forward can call it): the explicit value, else
    the auto cap."""
    explicit = envs.ONEHOT_MOE_PERMUTE_THRESHOLD
    if explicit is not None and explicit >= 0:
        return explicit
    return _ONEHOT_AUTO_CAP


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


class TpSlicedExperts(NamedTuple):
    """Rank r's TP slice of every routed expert (TPU_MOE_DUAL_LAYOUT_MAX_TOKENS):
    intermediate columns [r * i / R, (r + 1) * i / R) of each expert's gate,
    up and down, in the K-major fp4 layout and per-128-row f32 block scales of
    the EP weights (`fused_moe_func`'s dual layout)."""

    w1: jax.Array  # [E, h, 2 * i / R] fp4: [gate | up]
    w2: jax.Array  # [E, i / R, h] fp4
    s1: jax.Array  # [E, h / 128, 1, 2 * i / R] f32
    s2: jax.Array  # [E, i / 128 / R, 1, h] f32


def _fp4_to_words(w: jax.Array) -> jax.Array:
    """fp4 [..., n] -> int32 [..., n / 8]: collectives take no 4-bit type."""
    pairs = w.reshape(*w.shape[:-1], -1, 2)
    octets = jax.lax.bitcast_convert_type(pairs, jnp.uint8)
    quads = octets.reshape(*w.shape[:-1], -1, 4)
    return jax.lax.bitcast_convert_type(quads, jnp.int32)


def _words_to_fp4(words: jax.Array) -> jax.Array:
    """Inverse of `_fp4_to_words`."""
    octets = jax.lax.bitcast_convert_type(words, jnp.uint8)
    fp4 = jax.lax.bitcast_convert_type(
        octets.reshape(*words.shape[:-1], -1), jnp.float4_e2m1fn
    )
    return fp4.reshape(*words.shape[:-1], -1)


def tp_slice_sends(
    w1: jax.Array, w2: jax.Array, s1: jax.Array, s2: jax.Array, num_ranks: int
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """An EP rank's routed experts ([E_local, h, 2i] fp4 [gate | up], [E_local,
    i, h] fp4 and their [.., K/128, 1, N] f32 scales) cut into `num_ranks`
    TP slices of the intermediate dim, destination-major: rows [q * E_local,
    (q + 1) * E_local) of each result are rank q's slice of this rank's
    experts, ready for an all-to-all; fp4 travels as int32 words."""
    e, h, two_i = w1.shape
    i_r = two_i // 2 // num_ranks
    blocks = i_r // 128

    def by_rank(v, axis, width):
        # [.., i, ..] -> [R, .., i / R, ..] with the rank axis leading.
        v = v.reshape(*v.shape[:axis], num_ranks, width, *v.shape[axis + 1 :])
        return jnp.moveaxis(v, axis, 0)

    def gate_up(v):  # [E, .., 2i] -> [R, E, .., 2i / R], [gate | up] per rank
        v = v.reshape(*v.shape[:-1], 2, num_ranks, i_r)
        v = jnp.moveaxis(v, -2, 0)
        return v.reshape(*v.shape[:-2], 2 * i_r)

    def flat(v):
        return v.reshape(num_ranks * e, *v.shape[2:])

    return (
        flat(_fp4_to_words(gate_up(w1))),
        flat(_fp4_to_words(by_rank(w2, 1, i_r))),
        flat(gate_up(s1)),
        flat(by_rank(s2, 1, blocks)),
    )


def tp_slices_from_received(
    w1: jax.Array, w2: jax.Array, s1: jax.Array, s2: jax.Array
) -> TpSlicedExperts:
    """The all-to-all of `tp_slice_sends`' results (source-major, i.e. global
    expert order under linear EP placement) as this rank's TpSlicedExperts."""
    return TpSlicedExperts(_words_to_fp4(w1), _words_to_fp4(w2), s1, s2)


def requant_unpack_kmajor(
    w_packed: jax.Array,
    scale_f: jax.Array,
    block: int,
    scale_dtype: jnp.dtype = jnp.float32,
) -> tuple[jax.Array, jax.Array]:
    """W4A8 requantization in JAX: unpack the checkpoint block-16 fp4 weight,
    dequantize with its fused scale, requantize to ``block`` fp4, and lay out
    K-major for gmm_v2. Input is checkpoint layout ``[..., N, K/2]`` packed
    uint8 with fused fp32 block-16 ``scale_f`` ``[..., N, K/16]``; output is
    native fp4 ``[..., K, N]`` plus the fp32 kernel scale ``[..., K/block, 1,
    N]``; with ``scale_dtype`` bfloat16 the scale is rounded to bf16 before the
    weight is quantized against it and returned as bf16 pairs (scale_pairs).
    Requantizing in JAX (not torch) keeps the dequantized weight off the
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
    scale = scale.astype(scale_dtype).astype(jnp.float32)
    scale_inv = jnp.where(scale == 0, 0.0, 1.0 / scale)
    requant = jnp.clip(blocked * scale_inv, -fp4_max, fp4_max).astype(jnp.float4_e2m1fn)
    requant = requant.reshape(*dequant.shape[:-1], size_k)  # [..., N, K]
    scale = scale.squeeze(-1)  # [..., N, K/block]
    scale = jnp.expand_dims(jnp.swapaxes(scale, -1, -2), -2)  # [..., K/block, 1, N]
    if scale_dtype == jnp.bfloat16:
        scale = scale_pairs.pack(scale)
    return jnp.swapaxes(requant, -1, -2), scale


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


def _is_fp4_weight(rhs: jax.Array) -> bool:
    """Native fp4 (not a packed carrier) rhs."""
    return (
        jnp.issubdtype(rhs.dtype, jnp.floating)
        and jax.dtypes.itemsize_bits(rhs.dtype) == 4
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
    )


def _counting_sort_positions(
    sort_keys: jax.Array, num_buckets: int
) -> tuple[jax.Array | None, jax.Array | None, jax.Array | None]:
    """Stable counting sort: row -> its position in the sorted order.

    `jnp.argsort(jnp.argsort(keys))` spends a second comparison sort over M
    distinct values on what is really the inverse of the first permutation.
    The keys take only `num_buckets` values, so the rank within a bucket comes
    from a triangular matmul on the one-hot block -- MXU work proportional to
    M*block*num_buckets instead of a length-M sort -- and the bucket totals
    fall out of the same histogram, which is exactly `group_sizes`. The
    third value is the base of the last bucket (the sentinel) as an int32
    ``[1]``: the number of rows in the real buckets.
    """
    m = sort_keys.shape[0]
    block = min(_COUNTING_SORT_BLOCK, m)
    if num_buckets > block:
        # XLA miscompiles the rank matmul here on jaxlib 0.10.2 + libtpu
        # 0.0.44.1: under jit the positions come back not a permutation. Only
        # num_buckets > block is affected, so that is the excluded region.
        return None, None, None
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
        last_base = base[0, num_buckets - 1 :]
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
        last_base = bucket_offset[num_buckets - 1 :]
    pos = ((base[:, None, :] + rank) * onehot).sum(axis=2)
    # Exact: a HIGHEST-precision sum of at most m integer counts in f32.
    return (
        pos.reshape(-1)[:m].astype(jnp.int32),
        counts.astype(jnp.int32),
        last_base.astype(jnp.int32),
    )


def _zero_non_finite(x: jax.Array) -> jax.Array:
    return jnp.where(jnp.isfinite(x), x, 0)


def _use_bounded_onehot(num_tokens: int, num_slots: int, rows: jax.Array) -> bool:
    return (
        _BOUNDED_ONEHOT
        and rows.dtype == jnp.bfloat16
        and can_use_bounded_onehot(num_tokens, num_slots, rows.shape[1])
    )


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
    with_valid_count: bool = False,
    defer_bounded_permute: bool = False,
    hidden_row_scale: jax.Array | None = None,
    rows_dtype: jnp.dtype | None = None,
) -> tuple[jax.Array, ...]:
    """Prepare the local-only routing layout using already-local expert ids.

    ``rows_dtype`` (with `hidden_row_scale`): `hidden_states_local` are int32
    words holding the e4m3 rows (`ragged_gather_v2`'s); only the SparseCore
    ragged permute takes them.

    With `hidden_row_scale` (f32 ``[T, 1]``, TPU_MOE_SP_E4M3_LHS) the hidden
    states are e4m3 rows: they are gathered as they are and a last value holds
    the routed rows' scales: ``[T * topk, 128]`` lane-broadcast from the
    SparseCore gather (column 0 is the scale), ``[T * topk, 1]`` otherwise. The one-hot permute does not take them (the caller
    dequantizes for it).

    With `defer_bounded_permute`, the routed rows are None where the bounded
    one-hot permute would build them (the caller runs it, or folds it into
    the expert kernel: TPU_MOE_DECODE_STREAM_FOLD_COMBINE).

    With `with_valid_count`, a seventh value: the number of valid local
    routes as int32 ``[1]`` from the counting sort, or None without it.

    For non-EP runs `topk_indices_local` is always non-negative, so the
    valid-mask path computed below is a no-op (jnp.where on an all-True
    mask). For EP, the caller applies the expert-map remap upstream
    (inside this JIT) and marks non-local entries with a negative id which
    the mask filters out. Always running the masked branch keeps a single
    code path.
    """
    num_tokens_local = topk_indices_local.shape[0]
    row_scale_sorted = None
    topk_indices_flat = topk_indices_local.flatten()
    topk_weights_flat = topk_weights_local.flatten()
    token_indices_flat = jnp.arange(num_tokens_local, dtype=jnp.int32).repeat(topk)

    if skip_padded_tokens:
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
    argsort_revert_indices, bucket_counts, sorted_valid_count = (
        _counting_sort_positions(sort_keys, local_num_experts + 1)
        if counting_sort
        else (None, None, None)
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

    if use_ep and use_sparse_core:
        if token_indices_sorted.shape[0] <= onehot_moe_permute_threshold:
            assert hidden_row_scale is None, "one-hot permute takes bf16 rows"
            # Use one-hot matmul for permutation, which can be faster for small
            # batch size. Non-finite hidden states are zeroed first (every
            # branch, the bounded kernel in VMEM): the matmul would spread them
            # to every slot (0 * NaN == NaN). When `argsort_revert_indices` came
            # from the counting sort, build the `[M, T]` permutation directly
            # from it so `fused_moe_gmm` does not depend on `token_indices_sorted`
            # (letting XLA DCE its scatter unless owner-output combine uses it).
            # The bounded kernel runs only the valid local prefix of slots.
            if bucket_counts is not None and _use_bounded_onehot(
                num_tokens_local, argsort_revert_indices.size, hidden_states_local
            ):
                x = None if defer_bounded_permute else bounded_onehot_permute(
                    hidden_states_local,
                    argsort_revert_indices,
                    sorted_valid_count
                    if _VALID_COUNT_FROM_SORT and sorted_valid_count is not None
                    else group_sizes_local.sum(dtype=jnp.int32)[None],
                )
            elif bucket_counts is not None:
                onehot = (
                    jax.nn.one_hot(
                        argsort_revert_indices.reshape(num_tokens_local, topk),
                        argsort_revert_indices.size,
                        dtype=hidden_states_local.dtype,
                    )
                    .sum(axis=1)
                    .T
                )
                x = onehot @ _zero_non_finite(hidden_states_local)
            else:
                onehot = jax.nn.one_hot(
                    token_indices_sorted,
                    num_tokens_local,
                    dtype=hidden_states_local.dtype,
                )
                x = onehot @ _zero_non_finite(hidden_states_local)
        else:
            # Match uLLM/reference EP routing: materialize the valid local
            # expert prefix through SparseCore ragged_gather. Invalid
            # non-local rows are sorted after the valid prefix.
            valid_count = (
                sorted_valid_count
                if _VALID_COUNT_FROM_SORT and sorted_valid_count is not None
                else group_sizes_local.sum(dtype=jnp.int32)[None]
            )
            x = ragged_gather_v2(
                hidden_states_local,
                token_indices_sorted,
                jnp.array([0], dtype=jnp.int32),
                valid_count,
                **({} if rows_dtype is None else {"rows_dtype": rows_dtype}),
            )
            if hidden_row_scale is not None:
                # The row scales ride the same SparseCore gather, lane-broadcast
                # to one f32 row each (it needs lane-wide rows; an XLA take of
                # [T, 1] costs ~150 us per call). gmm_v2 reads column 0.
                row_scale_sorted = ragged_gather_v2(
                    jnp.broadcast_to(
                        hidden_row_scale, (hidden_row_scale.shape[0], 128)
                    ),
                    token_indices_sorted,
                    jnp.array([0], dtype=jnp.int32),
                    valid_count,
                )
    else:
        if rows_dtype is not None:
            raise ValueError("int32 row words need the SparseCore ragged permute")
        x = hidden_states_local[token_indices_sorted]
    out = (
        x,
        group_sizes_local,
        argsort_revert_indices,
        topk_weights_flat,
        valid_mask,
        token_indices_sorted,
    )
    if with_valid_count:
        out = out + (sorted_valid_count,)
    if hidden_row_scale is not None:
        # Rows past the valid prefix are never computed.
        if row_scale_sorted is None:
            row_scale_sorted = hidden_row_scale[token_indices_sorted]
        out = out + (row_scale_sorted,)
    return out


def _flat_onehot_combine(
    revert: jax.Array, topk_weights: jax.Array, valid_mask: jax.Array
) -> jax.Array:
    """The dense combine matrix ``[T, T * topk]`` of `moe_gmm`'s one-hot
    unpermute, ``sum_k onehot(revert[t, k]) * w[t, k] * valid[t, k]``, without
    reshaping the flat revert indices to ``[T, topk]`` (TPU_MOE_ONEHOT_COMBINE_FLAT):
    that reshape is a lane relayout of a tiny int array (2.3 us per MoE layer
    at c48 T=96, j-224a8aae). Instead ``W[t, i]`` (route ``i = t * topk + k``'s
    weight, a static one-hot) contracts with ``P[j, i] = (revert[i] == j)``,
    whose revert indices stay on lanes. `revert` is a permutation, so every
    output is one product (or none) accumulated in f32: the same bf16 values
    as the reshaped form. Needs `topk_weights` in the routed rows' dtype."""
    num_tokens, topk = topk_weights.shape
    m = revert.size
    dtype = topk_weights.dtype
    slots = (
        jnp.arange(num_tokens, dtype=jnp.int32)[:, None] * topk
        + jnp.arange(topk, dtype=jnp.int32)[None, :]
    )
    spread = jax.nn.one_hot(slots, m, dtype=dtype)
    weights = (spread * topk_weights[..., None] * valid_mask[..., None]).sum(axis=1)
    lanes = jnp.arange(m, dtype=jnp.int32)
    perm = (revert.reshape(1, m) == lanes[:, None]).astype(dtype)
    return jnp.einsum(
        "ti,ji->tj", weights, perm, preferred_element_type=jnp.float32
    ).astype(dtype)


def _routed_mlp(
    x: jax.Array,
    w1: jax.Array,
    w1_scale: jax.Array | None,
    w1_bias: jax.Array | None,
    w2: jax.Array,
    w2_scale: jax.Array | None,
    w2_bias: jax.Array | None,
    group_sizes: jax.Array,
    *,
    activation: str,
    num_tokens: int,
    rhs_quant_dtype: jnp.dtype | None,
) -> jax.Array:
    """The grouped gate_up + activation + down over expert-sorted rows ``x``."""
    group_offset = jnp.array([0], dtype=jnp.int32)
    if (
        _is_fp4_weight(w1)
        and _is_fp4_weight(w2)
        and get_packing_factor(w1.dtype, rhs_quant_dtype) == 1
        and get_packing_factor(w2.dtype, rhs_quant_dtype) == 1
        and w1_bias is None
        and w2_bias is None
    ):
        # One kernel for both gmms (gmm_v2_mlp): down's first weight block
        # loads under gate_up's last step instead of after it. Packing
        # factor 1 means rhs_quant_dtype carries nothing gmm_v2_mlp needs.
        gmm2_res = gmm_v2_mlp(
            x,
            w1,
            w2,
            group_sizes,
            rhs1_scale=w1_scale,
            rhs2_scale=w2_scale,
            group_offset=group_offset,
            fuse_act=activation,
            preferred_element_type=x.dtype,
            maybe_quantize_lhs=False,
            max_group_size=num_tokens,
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
            rhs_quant_dtype=rhs_quant_dtype,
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
            preferred_element_type=x.dtype,
            rhs_quant_dtype=rhs_quant_dtype,
        )
    return gmm2_res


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
    shared: tuple | None = None,
    valid_count: jax.Array | None = None,
    combine_experts: int | None = None,
    combine_matrix: jax.Array | None = None,
    layer: jax.Array | None = None,
    lhs_row_scale: jax.Array | None = None,
    reduce_scatter: tuple | None = None,
) -> jax.Array:
    """Run grouped GEMM for routed tokens and reduce back to tokens.

    ``reduce_scatter`` (rank, ``combine_reduce_scatter.RowScatter``), with
    ``shared``: the TensorCore combine and the TP row reduce-scatter of its
    output run as one kernel, and the result is this rank's
    [num_tokens / 8, H] rows of the sum over ranks; any other path raises.

    ``layer`` (TPU_MINIMAX_M3_MK_BACKBONE): w1/w2 and scales are [L, ...]
    stacks read at this row (fp4 gmm_v2_mlp path only).

    ``lhs_row_scale`` (f32 [M, 1] or lane-broadcast [M, 128], TPU_MOE_SP_E4M3_LHS): ``x`` is e4m3 rows
    with these per-row scales; the fp4 expert MLP's gate_up contracts them as
    its pre-quantized lhs (gmm_v2), and the result is bf16.

    ``combine_matrix`` (bf16 [T, M], TPU_MOE_ROUTE_PREP): the dense one-hot
    combine's matrix, already built (`moe_route_prep`); the revert indices,
    weights and mask are then unused (None allowed for the indices).

    ``combine_experts``: the TensorCore combine takes only the first that
    many groups (the trailing ones are known empty); None = all.

    ``shared`` (act, w, scale, routed_scale), only passed when
    ``_tc_shared_applies``: the TensorCore combine also adds the shared
    expert's down projection (``tc_combine_shared``).

    `valid_count` (int32 ``[1]``, optional) is ``group_sizes.sum()`` computed
    elsewhere (`TPU_MOE_VALID_COUNT_FROM_SORT`).

    The valid-mask gating below is a no-op for non-EP runs (mask is all
    True) and keeps the single code path uniform for both EP and non-EP.
    EP uses SparseCore ragged_gather + ragged_gather_reduce for token movement.
    """
    group_offset = jnp.array([0], dtype=jnp.int32)
    fp4_mlp = (
        _is_fp4_weight(w1)
        and _is_fp4_weight(w2)
        and get_packing_factor(w1.dtype, rhs_quant_dtype) == 1
        and get_packing_factor(w2.dtype, rhs_quant_dtype) == 1
        and w1_bias is None
        and w2_bias is None
    )
    if lhs_row_scale is not None and not fp4_mlp:
        x = dequantize_rows_fp8(x, lhs_row_scale)
        lhs_row_scale = None
    # The routed rows' logical dtype (bf16 for e4m3 rows).
    x_dtype = jnp.dtype(jnp.bfloat16) if lhs_row_scale is not None else x.dtype

    topk_weights = topk_weights_flat.reshape((num_tokens, topk))
    valid_mask = valid_mask_flat.reshape((num_tokens, topk))
    # TPU_MOE_DECODE_STREAM_ZERO_TAIL: the streamed kernel zeroes the rows
    # past the computed prefix, so the one-hot combine below needs no row mask.
    zero_tail = False
    # TPU_MOE_DECODE_STREAM_ROW_MASK: the streamed kernel also returns the
    # combine's row mask (int32 [M, 1] in VMEM).
    row_mask = None

    if fp4_mlp:
        # e4m3 rows run as two gmm_v2 calls (gmm_v2_mlp), never streamed.
        if lhs_row_scale is not None:
            stream = False
        elif layer is None:
            stream = decode_stream_applies(x, w1, w2, w1_scale, w2_scale, activation)
        else:
            from vllm_torchtpu.kernels.stacked import layer_view

            stream = decode_stream_applies(
                x, layer_view(w1), layer_view(w2), layer_view(w1_scale),
                layer_view(w2_scale), activation,
            )
        zero_tail = envs.TPU_MOE_DECODE_STREAM_ZERO_TAIL and stream
        want_mask = envs.TPU_MOE_DECODE_STREAM_ROW_MASK and stream and not zero_tail
        # One kernel for both gmms (gmm_v2_mlp): down's first weight block
        # loads under gate_up's last step instead of after it. Packing
        # factor 1 means rhs_quant_dtype carries nothing gmm_v2_mlp needs.
        gmm2_res = gmm_v2_mlp(
            x,
            w1,
            w2,
            group_sizes,
            rhs1_scale=w1_scale,
            rhs2_scale=w2_scale,
            group_offset=group_offset,
            fuse_act=activation,
            preferred_element_type=x_dtype,
            maybe_quantize_lhs=False,
            max_group_size=num_tokens,
            zero_tail=zero_tail,
            row_mask=want_mask,
            layer=layer,
            **({} if lhs_row_scale is None else {"lhs_row_scale": lhs_row_scale}),
        )
        if want_mask:
            gmm2_res, row_mask = gmm2_res
    else:
        if layer is not None:
            raise NotImplementedError("stacked experts: fp4 gmm_v2_mlp path only")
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

        gmm2_res = gmm_wrapper(
            gmm1_res,
            w2,
            w2_scale,
            w2_bias,
            group_sizes,
            group_offset,
            zero_initialize=False,
            preferred_element_type=x_dtype,
            rhs_quant_dtype=rhs_quant_dtype,
        )
    if (
        envs.TPU_MOE_PAIR_COMBINE
        and not use_ep
        and shared is None
        and topk == _PAIR_COMBINE_TOPK
        and num_tokens >= _PAIR_COMBINE_MIN_TOKENS
        and pair_combine.supported(
            num_tokens,
            gmm2_res.shape[0],
            gmm2_res.shape[1],
            topk,
            gmm2_res.dtype,
            topk_weights_flat.dtype,
        )
    ):
        # TPU_MOE_PAIR_COMBINE. TP-sliced experts: every expert is local, so a
        # token's rows lie in every expert's range; the pair kernel DMAs each
        # route's own row pair. Invalid routes read pair 0, and a valid row's
        # pair can hold the first row past the GMM's valid prefix: zero the
        # rows the GMM did not write among those so a zero weight cannot carry
        # stale NaN.
        rows = gmm2_res.shape[0]
        computed = group_sizes.sum(dtype=jnp.int32)
        for edge in (computed, jnp.maximum(computed, 1)):
            row = jnp.minimum(edge, rows - 1)
            unwritten = (edge >= computed) & (edge < rows)
            gmm2_res = gmm2_res.at[row].set(
                jnp.where(unwritten, 0, gmm2_res[row]).astype(gmm2_res.dtype)
            )
        pieces = _pair_combine_pieces(num_tokens, gmm2_res, topk, topk_weights_flat)
        per = num_tokens // pieces
        out = []
        for i in range(pieces):
            routes = slice(i * per * topk, (i + 1) * per * topk)
            routed = pair_combine.pair_combine(
                gmm2_res,
                argsort_revert_indices[routes],
                topk_weights_flat[routes],
                valid_mask_flat[routes],
                topk=topk,
            )
            # Per piece, so a piece's consumer need not wait for the rest.
            out.append(routed.astype(x_dtype))
        return out[0] if pieces == 1 else jnp.concatenate(out)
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
                ).astype(x_dtype)
    if use_ep and use_sparse_core:
        if num_tokens * topk <= onehot_moe_permute_threshold:
            # Use onehot + matmul for unpermutation, which can be faster
            # for small batch size.
            if valid_count is None:
                valid_count = group_sizes.sum(dtype=jnp.int32)[None]
            if combine_matrix is not None:
                if row_mask is not None:
                    gmm2_res = jnp.where(row_mask != 0, gmm2_res, 0)
                elif not zero_tail:
                    computed = (
                        jnp.arange(gmm2_res.shape[0], dtype=jnp.int32) < valid_count[0]
                    )
                    gmm2_res = jnp.where(computed[:, None], gmm2_res, 0)
                return (combine_matrix @ gmm2_res).astype(x_dtype)
            # `argsort_revert_indices` is the inverse of the sort, so scattering
            # through it is the gather by the (unmaterialised) forward one.
            topk_weights_sorted = (
                jnp.zeros_like(topk_weights_flat)
                .at[argsort_revert_indices]
                .set(topk_weights_flat)
            )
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
                ).astype(x_dtype)
            # The dense combine one-hot takes the weights' dtype; the kernel
            # multiplies in the routed rows' dtype.
            if topk_weights.dtype == gmm2_res.dtype and _use_bounded_onehot(
                num_tokens, argsort_revert_indices.size, gmm2_res
            ):
                return bounded_onehot_combine(
                    gmm2_res,
                    argsort_revert_indices,
                    jnp.where(valid_mask, topk_weights, 0),
                    valid_count,
                ).astype(x_dtype)
            # Rows past the computed prefix (non-local experts under EP,
            # skipped padded tokens) are never written by the GMM; zero them
            # so stale NaNs cannot spread through the matmul (0 * NaN == NaN).
            # With zero_tail the kernel wrote those zeros itself: the mask (a
            # scalar valid count and a row mask XLA keeps in HBM across the
            # GMM, ~1.8 us per MoE layer at c16 decode) would change nothing.
            if row_mask is not None:
                # The kernel's mask: the same rows as the iota below.
                gmm2_res = jnp.where(row_mask != 0, gmm2_res, 0)
            elif not zero_tail:
                computed = (
                    jnp.arange(gmm2_res.shape[0], dtype=jnp.int32) < valid_count[0]
                )
                gmm2_res = jnp.where(computed[:, None], gmm2_res, 0)
            flat_cap = envs.TPU_MOE_ONEHOT_COMBINE_FLAT_MAX_ROUTES
            if (
                envs.TPU_MOE_ONEHOT_COMBINE_FLAT
                and topk_weights.dtype == gmm2_res.dtype
                and (flat_cap <= 0 or argsort_revert_indices.size <= flat_cap)
            ):
                logger.warning_once(
                    "TPU_MOE_ONEHOT_COMBINE_FLAT=1 on: dense MoE combine one-hot "
                    "from the flat revert indices"
                )
                combine = _flat_onehot_combine(
                    argsort_revert_indices, topk_weights, valid_mask
                )
                return (combine @ gmm2_res).astype(x_dtype)
            revert_indices = argsort_revert_indices.reshape(num_tokens, topk)
            onehot = jax.nn.one_hot(
                revert_indices, argsort_revert_indices.size, dtype=gmm2_res.dtype
            )
            combine = (onehot * topk_weights[..., None] * valid_mask[..., None]).sum(
                axis=1
            )
            return (combine @ gmm2_res).astype(x_dtype)
        combine_sizes = group_sizes[:combine_experts]
        tc_args = (gmm2_res.shape[-1], topk, combine_sizes.shape[0], gmm2_res.dtype)
        if shared is not None or (
            envs.TPU_MOE_TC_COMBINE and tc_combine_mod.supported(num_tokens, *tc_args)
        ):
            pieces = _combine_pieces(num_tokens, tc_args)
            if reduce_scatter is not None:
                if shared is None or pieces != 1:
                    raise ValueError(
                        "the fused combine reduce-scatter needs one "
                        "shared-in-combine TensorCore combine call"
                    )
                rank, spec = reduce_scatter
                act, ws, wscale, routed_scale, *row = shared
                return combine_rs.combine_reduce_scatter(
                    gmm2_res,
                    argsort_revert_indices,
                    topk_weights_flat,
                    valid_mask_flat,
                    combine_sizes,
                    act,
                    ws,
                    wscale,
                    rank,
                    spec.tab(),
                    topk=topk,
                    routed_scale=routed_scale,
                    parts=spec.parts,
                    layer=row[0] if row else None,
                ).astype(x_dtype)
            per = num_tokens // pieces
            out = []
            for i in range(pieces):
                routes = slice(i * per * topk, (i + 1) * per * topk)
                common = (
                    gmm2_res,
                    argsort_revert_indices[routes],
                    topk_weights_flat[routes],
                    valid_mask_flat[routes],
                    combine_sizes,
                )
                # The routes are sorted stably by expert, so each expert's
                # rows are in token order and no call needs the gather
                # fallback. Without its conditional XLA overlaps a piece's
                # consumer (an SP reduce-scatter) with the next piece, and
                # schedules the kernel's operand prep (_plan, the shared
                # activation's copy) outside the branch.
                if shared is None:
                    routed = tc_combine_mod.tc_combine(
                        *common, topk=topk, fallback=False
                    )
                else:
                    act, ws, wscale, routed_scale, *row = shared
                    routed = tc_combine_mod.tc_combine_shared(
                        *common,
                        act[i * per : (i + 1) * per],
                        ws,
                        wscale,
                        topk=topk,
                        routed_scale=routed_scale,
                        fallback=False,
                        layer=row[0] if row else None,
                    )
                out.append(routed.astype(x_dtype))
            return out[0] if pieces == 1 else jnp.concatenate(out)

        def sc_combine():
            return ragged_gather_reduce(
                gmm2_res,
                argsort_revert_indices,
                topk_weights_flat,
                valid_mask_flat,
                reduce_group_size=topk,
            ).astype(x_dtype)

        if (
            _TC_COMBINE_MIN_TOKENS
            and num_tokens >= _TC_COMBINE_MIN_TOKENS
            and gmm2_res.dtype == jnp.bfloat16
            and tc_slab_combine_ok(num_tokens, gmm2_res.shape[-1])
        ):
            logger.info_once(
                "TPU_MOE_TC_COMBINE_MIN_TOKENS=%d: TensorCore MoE combine "
                "(tc_slab_combine) armed",
                _TC_COMBINE_MIN_TOKENS,
            )
            out, overflow = tc_slab_combine(
                gmm2_res,
                argsort_revert_indices,
                topk_weights_flat,
                valid_mask_flat,
                topk=topk,
            )
            # A token block whose routes need more slabs or extra routes than
            # the kernel stages (far above the EP mean) takes the SparseCore
            # combine.
            return jax.lax.cond(overflow, sc_combine, lambda: out.astype(x_dtype))
        return sc_combine()

    token_hidden = gmm2_res[argsort_revert_indices]
    token_topk_hidden = token_hidden.reshape((num_tokens, topk, gmm2_res.shape[-1]))
    token_topk_hidden = token_topk_hidden * jnp.expand_dims(topk_weights, axis=-1)
    token_topk_hidden = jnp.where(valid_mask[:, :, None], token_topk_hidden, 0)
    # FP32 top-k weights can promote BF16 outputs; keep the custom-op dtype.
    return token_topk_hidden.sum(axis=1).astype(x_dtype)


# Mixed / prefill-sized steps only: decode and drafter buckets keep one
# combine call, and with 2 pieces every piece keeps >= 2048 tokens, like the
# SP row pieces it feeds (TPU_MINIMAX_M3_SP_FFN_PIECES_MIN_TOKENS).
_COMBINE_PIECES_MIN_TOKENS = 4096


def _combine_pieces(num_tokens: int, tc_args: tuple) -> int:
    """TPU_MOE_TC_COMBINE_PIECES on steps of at least 4096 tokens whose
    pieces the TensorCore combine takes (whole token blocks); else 1."""
    pieces = envs.TPU_MOE_TC_COMBINE_PIECES
    if (
        pieces <= 1
        or num_tokens < _COMBINE_PIECES_MIN_TOKENS
        or num_tokens % pieces
        or not tc_combine_mod.supported(num_tokens // pieces, *tc_args)
    ):
        return 1
    return pieces


# The pair combine's measured envelope (TPU_MOE_PAIR_COMBINE): MiniMax-M3's
# top-4 routing on prefill-sized steps.
_PAIR_COMBINE_TOPK = 4
_PAIR_COMBINE_MIN_TOKENS = 1024


def _pair_combine_pieces(
    num_tokens: int, x: jax.Array, topk: int, weights: jax.Array
) -> int:
    """`_combine_pieces` for the pair combine (TPU_MOE_TC_COMBINE_PIECES):
    each token's sum is its own, so the pieces' outputs equal one call's."""
    pieces = envs.TPU_MOE_TC_COMBINE_PIECES
    if pieces <= 1 or num_tokens < _COMBINE_PIECES_MIN_TOKENS or num_tokens % pieces:
        return 1
    ok = pair_combine.supported(
        num_tokens // pieces, x.shape[0], x.shape[1], topk, x.dtype, weights.dtype
    )
    return pieces if ok else 1


def _tc_shared_applies(
    num_tokens: int,
    hidden: int,
    topk: int,
    local_num_experts: int,
    dtype,
    shared_k: int,
    shared_w_dtype,
    *,
    use_ep: bool,
    use_sparse_core: bool,
    onehot_moe_permute_threshold: int,
) -> bool:
    """Whether moe_gmm combines on the TensorCore (its EP branch with
    TPU_MOE_TC_COMBINE) with room for the shared expert's resident weight."""
    return (
        use_ep
        and use_sparse_core
        and num_tokens * topk > onehot_moe_permute_threshold
        and envs.TPU_MOE_TC_COMBINE
        and tc_combine_mod.supported_shared(
            num_tokens, hidden, topk, local_num_experts, dtype, shared_k, shared_w_dtype
        )
    )


def combine_rs_applies(
    num_tokens: int,
    hidden: int,
    topk: int,
    local_experts: int,
    native_experts: int | None,
    shared_k: int,
    shared_w_dtype,
    parts: int,
) -> bool:
    """Whether an EP shared-in-combine ``fused_moe_func`` step reaches
    moe_gmm's TensorCore combine in one call and the fused combine
    reduce-scatter takes it (``reduce_scatter=``): past the dense-expert caps
    and the one-hot threshold, on the groups the combine plans for
    (``combine_experts``), without TPU_MOE_TC_COMBINE_PIECES pieces. A dual
    layout or a padded hidden size is not checked here: fused_moe_func
    raises on them."""
    if not envs.USE_MOE_SPARSE_CORE:
        return False
    onehot = resolve_onehot_permute_threshold()
    dense_cap = max(
        _DENSE_EXPERT_THRESHOLD, _DENSE_FP4_MAX_TOKENS, _DENSE_FP4_SPARSE_MAX_TOKENS
    )
    if num_tokens <= dense_cap or num_tokens * topk <= onehot:
        return False
    above_cap = num_tokens * topk > moe_replica_assign.MAX_ROUTES
    experts = (
        native_experts if native_experts is not None and above_cap else local_experts
    )
    args = (num_tokens, hidden, topk, experts, jnp.bfloat16, shared_k, shared_w_dtype)
    if _combine_pieces(num_tokens, (hidden, topk, experts, jnp.bfloat16)) != 1:
        return False
    return _tc_shared_applies(
        *args, use_ep=True, use_sparse_core=True, onehot_moe_permute_threshold=onehot
    ) and combine_rs.supported(*args, parts=parts)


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
        "shared_routed_scale",
        "native_experts",
        "reduce_scatter",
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
    topk: int = 1,
    activation: str = "silu",
    use_ep: bool = False,
    use_sparse_core: bool = True,
    onehot_moe_permute_threshold: int = 0,
    rhs_quant_dtype: jnp.dtype | None = None,
    skip_padded_tokens: bool = False,
    shared_act: jax.Array | None = None,
    shared_w: jax.Array | None = None,
    shared_scale: jax.Array | None = None,
    shared_routed_scale: float = 1.0,
    native_experts: int | None = None,
    tp_experts: "TpSlicedExperts | None" = None,
    layer: jax.Array | None = None,
    hidden_row_scale: jax.Array | None = None,
    reduce_scatter: "combine_rs.RowScatter | None" = None,
    rs_rank: jax.Array | None = None,
) -> jax.Array:
    """Run MoE with precomputed expert ids and weights.

    ``reduce_scatter`` (static) with ``rs_rank`` (this rank's mesh index):
    the shared-in-combine TensorCore combine runs fused with the TP row
    reduce-scatter of its output (``combine_reduce_scatter``) and the result
    is this rank's [T / 8, H] rows of the sum over ranks; a step that would
    take another path raises.

    ``layer`` (int32 [1], TPU_MINIMAX_M3_MK_BACKBONE): w1, w2 and their scales
    are ``[L, ...]`` stacks (layers/adapter/mkb_layout.py) read in place at
    this row by the routed GMM kernels; shape checks use the per-layer view.
    Only the routed-GMM paths take stacks (no dense-expert, fold or dual
    layout kernels), and the scales must already be 4-D per layer.

    ``hidden_row_scale`` (f32 [T, 1], TPU_MOE_SP_E4M3_LHS): ``hidden_states``
    is e4m3 rows with these per-row scales. The SparseCore-gathered fp4
    expert path (`_e4m3_lhs_applies`) moves and contracts them as they are;
    every other path takes them dequantized to bf16. The result is bf16.
    The e4m3 rows may come as int32 words [T / 4, H]
    (TPU_MINIMAX_M3_SP_FFN_WORDS, `ragged_gather_v2`'s ``rows_dtype``),
    which only that path takes: any other raises.

    ``tp_experts`` is the dual layout of EP weights (TPU_MOE_DUAL_LAYOUT_MAX_TOKENS,
    layers/adapter/dense_fp4_dual.py): this rank's TP slice of every routed
    expert. Steps of up to TPU_MOE_DUAL_LAYOUT_MAX_TOKENS tokens run the
    dense fp4 kernel on it with the global ids (every rank streams the same
    share of the touched experts, where EP leaves the busiest rank to set the
    step time); the result is a per-rank partial like the EP one.

    ``native_experts``: under redundant experts (``moe_redundant``), the
    local experts before this rank's replica slots. Batches above the
    replica assignment's route cap only route to native slots, so their
    TensorCore combine plans for these groups only (a replica group more
    would push the combine past its VMEM budget). This holds because
    ``moe_redundant.to_physical`` maps to native slots on the same
    ``T * K > MAX_ROUTES`` gate, over the same routes.

    With ``shared_act`` [T, Ks], ``shared_w`` [Ks, H] and ``shared_scale``
    [H], the result is ``bf16(routed) * shared_routed_scale`` plus the shared
    expert's down projection ``bf16(shared_act @ bf16(shared_w)) *
    shared_scale``, with the roundings of computing them apart
    (``tc_combine._shared_epilogue``); on the TensorCore-combine path the
    combine kernel adds it in its output pass.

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
    """

    stacked = layer is not None
    if stacked:
        from vllm_torchtpu.kernels.stacked import layer_view

        for name, t in (("w1_scale", w1_scale), ("w2_scale", w2_scale)):
            if t is not None and t.ndim != 5:
                # An expand_dims on a stack would relayout (copy) all of it.
                raise ValueError(f"stacked {name} must be [L, E, blocks, 1, N], got {t.shape}")
        if tp_experts is not None or w1_bias is not None or w2_bias is not None:
            raise NotImplementedError("stacked experts: no dual layout, no bias")
        # Shape/dtype checks below read the per-layer views.
        w1v, w2v = layer_view(w1), layer_view(w2)
        w1sv, w2sv = layer_view(w1_scale), layer_view(w2_scale)
    else:
        w1v, w2v, w1sv, w2sv = w1, w2, w1_scale, w2_scale

    # Convert 3D scale [experts, blocks, N] to 4D [experts, blocks, 1, N]
    # expected by gmm_v2.
    if w1_scale is not None and w1_scale.ndim == 3:
        w1_scale = jnp.expand_dims(w1_scale, 2)
    if w2_scale is not None and w2_scale.ndim == 3:
        w2_scale = jnp.expand_dims(w2_scale, 2)

    num_tokens, hidden_size = hidden_states.shape
    rows_dtype = None
    if hidden_states.dtype == jnp.int32:
        if hidden_row_scale is None:
            raise ValueError("int32 hidden states are e4m3 row words with scales")
        rows_dtype = jnp.dtype(jnp.float8_e4m3fn)
        num_tokens = hidden_row_scale.shape[0]
    if hidden_row_scale is not None and not _e4m3_lhs_applies(
        jax.ShapeDtypeStruct((num_tokens, hidden_size), rows_dtype)
        if rows_dtype is not None
        else hidden_states,
        w1v, w2v, w1_bias, w2_bias,
        topk=topk, use_ep=use_ep, use_sparse_core=use_sparse_core,
        onehot_moe_permute_threshold=onehot_moe_permute_threshold,
        rhs_quant_dtype=rhs_quant_dtype, dual=tp_experts is not None,
    ):
        if rows_dtype is not None:
            raise ValueError(
                "TPU_MINIMAX_M3_SP_FFN_WORDS: this step does not take the "
                "SparseCore e4m3 permute, the only reader of row words"
            )
        hidden_states = dequantize_rows_fp8(hidden_states, hidden_row_scale)
        hidden_row_scale = None
    # The hidden rows' logical dtype (bf16 for e4m3 rows).
    act_dtype = (
        jnp.dtype(jnp.bfloat16) if hidden_row_scale is not None else hidden_states.dtype
    )
    shared = None
    if shared_act is not None and shared_w.ndim == 3:
        # TPU_MINIMAX_M3_MK_BACKBONE_XLA_STACKS=shared: shared_w [L, Ks, H] / shared_scale [L, H] f32 are the
        # stacks, read at row `layer` (the EP row = the MoE-layer row) in place; an astype here would copy them.
        if layer is None:
            raise ValueError("stacked shared_w needs layer")
        if shared_scale.dtype != jnp.float32:
            raise ValueError(f"stacked shared_scale must be float32, got {shared_scale.dtype}")
        shared = (shared_act.astype(jnp.bfloat16), shared_w, shared_scale, float(shared_routed_scale), layer)
    elif shared_act is not None:
        shared = (
            shared_act.astype(jnp.bfloat16),
            # Cast where it is consumed: the TensorCore combine converts an
            # fp8 weight in VMEM, once per call (tc_combine_shared).
            shared_w,
            shared_scale.astype(jnp.bfloat16).reshape(1, -1),
            float(shared_routed_scale),
        )

    # NVFP4 weights arrive as native float4_e2m1fn in gmm_v2's K-major layout
    # (unpacked once at load; see fused_moe.load_kmajor_fp4). gmm_v2 picks the
    # regime from the block size: block-16 -> W4A16, block >= MXU -> W4A8.
    _, padded_hidden_size, _ = w1v.shape
    packing_factor = get_packing_factor(w1v.dtype, rhs_quant_dtype)
    padded_hidden_size *= packing_factor

    assert topk_weights.shape == (num_tokens, topk)
    assert topk_ids.shape == (num_tokens, topk)

    # Pin topk_weights to hidden_states.dtype (or float32 if
    # TPU_MOE_TOPK_WEIGHTS_FLOAT32 is enabled) so the EP mask, GMM reduce,
    # and `where` propagate appropriately.
    topk_weights = topk_weights.astype(_get_topk_weights_dtype(act_dtype))

    if (
        tp_experts is not None
        and use_ep
        and 0 < num_tokens <= _DUAL_LAYOUT_MAX_TOKENS
        and rhs_quant_dtype is None
        and w1_bias is None
        and w2_bias is None
        and can_use_dense_expert_fp4(hidden_states, *tp_experts, activation=activation)
    ):
        # The TP-sliced copy holds every expert: global ids are local.
        logger.info_once("Selected dense fp4 decode MoE on TP-sliced experts")
        return _with_shared(
            dense_expert_moe_fp4(
                hidden_states,
                *tp_experts,
                topk_weights,
                topk_ids,
                activation=activation,
            ),
            shared,
        )

    onehot_permute = (
        use_ep and use_sparse_core and num_tokens * topk <= onehot_moe_permute_threshold
    )
    if onehot_permute:
        # The one-hot permute and unpermute are matmuls across all tokens, and
        # 0 * NaN == NaN: one token with a non-finite hidden state or routing
        # weight would turn every token's output into NaN. Zero those values
        # so the damage stays with that token (the permute zeroes the hidden
        # states, see prepare_routed_gmm_inputs).
        topk_weights = jnp.where(jnp.isfinite(topk_weights), topk_weights, 0)

    raw_ids, raw_weights = topk_ids, topk_weights
    physical_ids, routed_weights = topk_ids, topk_weights
    if use_ep and experts_start is not None:
        local_ids = topk_ids - experts_start
        valid = (local_ids >= 0) & (local_ids < w1v.shape[0])
        topk_weights = jnp.where(valid, topk_weights, jnp.zeros_like(topk_weights))
        topk_ids = jnp.where(valid, local_ids, jnp.full_like(local_ids, -1))

    if skip_padded_tokens and num_tokens * topk < _SKIP_PADDED_MIN_ROUTES:
        skip_padded_tokens = False

    # Decode services also compile large prefill buckets. Apply the token
    # threshold before kernel admission so those buckets retain routed GMM.
    if not stacked and 0 < num_tokens <= _DENSE_EXPERT_THRESHOLD and can_use_dense_expert(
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
    ):
        logger.info_once("Selected experimental dense-expert decode MoE")
        if onehot_permute:
            hidden_states = _zero_non_finite(hidden_states)
        return _with_shared(
            dense_expert_moe(
                hidden_states, w1, w2, w1_scale, w2_scale, topk_weights, topk_ids
            ),
            shared,
        )

    # Decode under EP: a core holds few routed rows per expert and weight
    # streaming binds, so the permutation-free kernel skips the routing sort,
    # permute and combine around the GMM. Above the dense cap and up to the
    # sparse one, the kernel evaluates each expert on its own routes' rows
    # only (16-row tiles).
    sparse_rows = num_tokens > _DENSE_FP4_MAX_TOKENS
    if stacked and 0 < num_tokens <= max(_DENSE_FP4_MAX_TOKENS, _DENSE_FP4_SPARSE_MAX_TOKENS):
        # No stacked dense-expert fp4 kernel: the routed GMM takes these steps.
        logger.info_once("stacked experts (MKB): dense-expert fp4 MoE skipped, routed GMM instead")
    if (
        not stacked
        and (use_ep or _DENSE_FP4_TP_MOE)
        and 0 < num_tokens <= max(_DENSE_FP4_MAX_TOKENS, _DENSE_FP4_SPARSE_MAX_TOKENS)
        and rhs_quant_dtype is None
        and w1_bias is None
        and w2_bias is None
        and can_use_dense_expert_fp4(
            hidden_states,
            w1,
            w2,
            w1_scale,
            w2_scale,
            activation=activation,
            sparse_rows=sparse_rows,
        )
    ):
        logger.info_once(
            "Selected dense-expert fp4 sparse-rows MoE"
            if sparse_rows
            else "Selected dense-expert fp4 decode MoE"
        )
        return _with_shared(
            dense_expert_moe_fp4(
                hidden_states,
                w1,
                w2,
                w1_scale,
                w2_scale,
                topk_weights,
                topk_ids,
                activation=activation,
                sparse_rows=sparse_rows,
            ),
            shared,
        )
    if (
        _FLAT_ROUTING_MIN_TOKENS
        and num_tokens >= _FLAT_ROUTING_MIN_TOKENS
        and use_ep
        and num_tokens * topk > onehot_moe_permute_threshold
    ):
        # [T, top_k] is lane-padded 32x in HBM; read it once into flat arrays
        # so every later view (flat, counting-sort blocks, v3 blocks) is a
        # cheap reshape of dense data instead of another padded relayout.
        logger.info_once(
            "TPU_MOE_FLAT_ROUTING_MIN_TOKENS=%d: flat MoE routing armed",
            _FLAT_ROUTING_MIN_TOKENS,
        )
        ids_flat, weights_flat = jax.lax.optimization_barrier(
            (topk_ids.reshape(-1), topk_weights.reshape(-1))
        )
        topk_ids = ids_flat.reshape(num_tokens, topk)
        topk_weights = weights_flat.reshape(num_tokens, topk)

    fold = (
        _stream_fold_plan(
            # stacked: the per-layer views (shape / dtype reads only; the fold kernel reads row `layer` in place)
            hidden_states, w1v, w2v, w1sv, w2sv, topk_weights,
            topk=topk, activation=activation, rhs_quant_dtype=rhs_quant_dtype,
            padded_hidden_size=padded_hidden_size,
            onehot_moe_permute_threshold=onehot_moe_permute_threshold,
            tc_shared=shared is not None and _tc_shared_applies(
                num_tokens, padded_hidden_size, topk, w1v.shape[0],
                hidden_states.dtype, shared[0].shape[1], shared[1].dtype, use_ep=use_ep,
                use_sparse_core=use_sparse_core,
                onehot_moe_permute_threshold=onehot_moe_permute_threshold,
            ),
        )
        if onehot_permute and w1_bias is None and w2_bias is None
        else None
    )
    # One-hot steps never combine on the TensorCore (_tc_shared_applies), so
    # the shared expert is added after the combine, as on moe_gmm's path.
    if (
        _ROUTE_PLAN_KERNEL
        and fold is not None
        and experts_start is not None
        and layer is None
        # A bucket that is not whole lanes reaches here only when the fold
        # took it (TPU_MOE_DECODE_STREAM_FOLD_RAGGED): fold_plan pads its
        # transposed row table to whole lanes with -1 rows.
        and moe_route_plan.fold_supported(
            num_tokens, topk, w1v.shape[0], sublane=num_tokens % 128 != 0
        )
    ):
        out = _route_plan_fold_moe(
            fold, hidden_states, w1, w1_scale, w2, w2_scale, physical_ids,
            routed_weights, experts_start, topk_ids, topk_weights,
            activation=activation, topk=topk, use_ep=use_ep,
            use_sparse_core=use_sparse_core,
            onehot_moe_permute_threshold=onehot_moe_permute_threshold,
            skip_padded_tokens=skip_padded_tokens, rhs_quant_dtype=rhs_quant_dtype,
        )
        return _with_shared(out, shared)
    if (
        _ROUTE_PLAN_KERNEL
        and fold is None
        and onehot_permute
        and experts_start is not None
        and layer is None
        and _route_plan_applies(
            hidden_states, routed_weights, topk, w1v.shape[0], padded_hidden_size
        )
    ):
        out = _route_plan_moe(
            hidden_states, w1, w1_scale, w1_bias, w2, w2_scale, w2_bias,
            physical_ids, routed_weights, experts_start,
            activation=activation, skip_padded_tokens=skip_padded_tokens,
            rhs_quant_dtype=rhs_quant_dtype, padded_hidden_size=padded_hidden_size,
        )
        return _with_shared(out, shared)
    if fold is None and _route_prep_applies(
        hidden_states, w1v, w2v, w1_bias, w2_bias, raw_weights, experts_start,
        topk=topk, onehot_permute=onehot_permute,
        skip_padded_tokens=skip_padded_tokens, rhs_quant_dtype=rhs_quant_dtype,
        padded_hidden_size=padded_hidden_size, shared=shared, use_ep=use_ep,
        use_sparse_core=use_sparse_core,
        onehot_moe_permute_threshold=onehot_moe_permute_threshold,
    ):
        # TPU_MOE_ROUTE_PREP: remap, counting sort, group sizes and both
        # one-hot matrices in one kernel (same values as the path below).
        perm, comb, group_sizes = moe_route_prep.route_prep(
            raw_ids, raw_weights, experts_start, num_groups=w1v.shape[0]
        )
        x = jnp.einsum("tm,th->mh", perm, _zero_non_finite(hidden_states))
        x = moe_gmm(
            x, w1, w1_scale, None, w2, w2_scale, None, group_sizes, None,
            topk_weights.reshape(-1), topk_ids.reshape(-1) >= 0, None,
            activation=activation, num_tokens=num_tokens, topk=topk,
            use_ep=use_ep, use_sparse_core=use_sparse_core,
            onehot_moe_permute_threshold=onehot_moe_permute_threshold,
            rhs_quant_dtype=rhs_quant_dtype, combine_matrix=comb, layer=layer,
        )
        return _with_shared(x[:num_tokens, :hidden_size], shared)
    (
        x,
        group_sizes,
        argsort_revert_indices,
        topk_weights_flat,
        valid_mask,
        token_indices_sorted,
        *rest,
    ) = prepare_routed_gmm_inputs(
        hidden_states,
        topk_ids,
        topk_weights,
        local_num_experts=w1v.shape[0],
        topk=topk,
        use_ep=use_ep,
        use_sparse_core=use_sparse_core,
        onehot_moe_permute_threshold=onehot_moe_permute_threshold,
        skip_padded_tokens=skip_padded_tokens,
        with_valid_count=_VALID_COUNT_FROM_SORT,
        defer_bounded_permute=fold is not None,
        **({} if hidden_row_scale is None else {"hidden_row_scale": hidden_row_scale}),
        **({} if rows_dtype is None else {"rows_dtype": rows_dtype}),
    )
    x_row_scale = None
    if hidden_row_scale is not None:
        *rest, x_row_scale = rest
    sorted_valid_count = rest
    if fold is not None and x is not None and fold[2] < num_tokens * topk:
        fold = None  # the bounded permute did not apply; nothing deferred
    # (A ragged fold keeping every routed row in VMEM never reads x: the dense
    # permute prepare_routed_gmm_inputs built is dead code.)
    if fold is not None:
        valid_count = (
            sorted_valid_count[0]
            if sorted_valid_count and sorted_valid_count[0] is not None
            else group_sizes.sum(dtype=jnp.int32)[None]
        )
        out = _stream_fold_moe(
            fold,
            hidden_states,
            w1, w1_scale, w2, w2_scale, group_sizes, argsort_revert_indices,
            topk_weights_flat, valid_mask, token_indices_sorted, valid_count,
            activation=activation, num_tokens=num_tokens, topk=topk,
            use_ep=use_ep, use_sparse_core=use_sparse_core,
            onehot_moe_permute_threshold=onehot_moe_permute_threshold,
            rhs_quant_dtype=rhs_quant_dtype, layer=layer,
        )
        return _with_shared(out, shared)
    x = jnp.pad(x, ((0, 0), (0, padded_hidden_size - hidden_size)))
    combine_experts = (
        native_experts
        if native_experts is not None
        and num_tokens * topk > moe_replica_assign.MAX_ROUTES
        else None
    )
    tc_shared = shared is not None and _tc_shared_applies(
        num_tokens,
        padded_hidden_size,
        topk,
        combine_experts or w1v.shape[0],
        act_dtype,
        shared[0].shape[1],
        shared[1].dtype,
        use_ep=use_ep,
        use_sparse_core=use_sparse_core,
        onehot_moe_permute_threshold=onehot_moe_permute_threshold,
    ) and padded_hidden_size == hidden_size
    if reduce_scatter is not None and not tc_shared:
        raise ValueError(
            "the fused combine reduce-scatter needs the shared-in-combine "
            "TensorCore combine"
        )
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
        shared=shared if tc_shared else None,
        valid_count=sorted_valid_count[0] if sorted_valid_count else None,
        combine_experts=combine_experts,
        layer=layer,
        **({} if x_row_scale is None else {"lhs_row_scale": x_row_scale}),
        reduce_scatter=None if reduce_scatter is None else (rs_rank, reduce_scatter),
    )
    if reduce_scatter is not None:
        return x
    x = x[:num_tokens, :hidden_size]
    return x if tc_shared else _with_shared(x, shared)


def e4m3_lhs_step(
    num_tokens: int, topk: int, *, use_sparse_core: bool,
    onehot_moe_permute_threshold: int, dual: bool,
) -> bool:
    """`_e4m3_lhs_applies`' conditions on the step alone (no weights): an EP
    step of ``num_tokens`` would take the SparseCore ragged gather (no
    one-hot, dense or decode path)."""
    decode_cap = max(
        _DUAL_LAYOUT_MAX_TOKENS if dual else 0,
        _DENSE_EXPERT_THRESHOLD,
        _DENSE_FP4_MAX_TOKENS,
        _DENSE_FP4_SPARSE_MAX_TOKENS,
    )
    return (
        use_sparse_core
        and num_tokens * topk > onehot_moe_permute_threshold
        and num_tokens > decode_cap
    )


def _e4m3_lhs_applies(
    hidden_states, w1, w2, w1_bias, w2_bias, *, topk, use_ep, use_sparse_core,
    onehot_moe_permute_threshold, rhs_quant_dtype, dual,
) -> bool:
    """Whether `fused_moe_func` keeps e4m3 hidden rows (TPU_MOE_SP_E4M3_LHS)
    as they are: the step takes the SparseCore ragged gather into
    `moe_gmm`'s fp4 expert MLP (no dense, decode, one-hot, fold or route-prep
    path, which all take bf16 rows) with unpadded hidden rows."""
    num_tokens, hidden_size = hidden_states.shape
    return (
        hidden_states.dtype == jnp.float8_e4m3fn
        and use_ep
        and e4m3_lhs_step(
            num_tokens, topk, use_sparse_core=use_sparse_core,
            onehot_moe_permute_threshold=onehot_moe_permute_threshold, dual=dual,
        )
        and rhs_quant_dtype is None
        and w1_bias is None
        and w2_bias is None
        and _is_fp4_weight(w1)
        and _is_fp4_weight(w2)
        and w1.shape[1] == hidden_size
    )


_route_prep_logged: set[int] = set()


def _route_prep_applies(
    hidden_states, w1, w2, w1_bias, w2_bias, topk_weights, experts_start, *,
    topk, onehot_permute, skip_padded_tokens, rhs_quant_dtype,
    padded_hidden_size, shared, use_ep, use_sparse_core,
    onehot_moe_permute_threshold,
) -> bool:
    """TPU_MOE_ROUTE_PREP on an EP one-hot step that would otherwise run the
    counting sort, the dense one-hot permute (not the bounded kernel) and
    `moe_gmm`'s dense one-hot combine around the fp4 expert MLP."""
    if not envs.TPU_MOE_ROUTE_PREP:
        return False
    num_tokens, hidden_size = hidden_states.shape
    rows = num_tokens * topk
    ok = (
        onehot_permute
        and use_ep
        and experts_start is not None
        and not skip_padded_tokens
        and w1_bias is None
        and w2_bias is None
        and _COUNTING_SORT
        and rows <= _SINGLE_SORT_MAX_ROWS
        and hidden_states.dtype == jnp.bfloat16
        and topk_weights.dtype == hidden_states.dtype
        and padded_hidden_size == hidden_size
        and _is_fp4_weight(w1)
        and _is_fp4_weight(w2)
        and get_packing_factor(w1.dtype, rhs_quant_dtype) == 1
        and get_packing_factor(w2.dtype, rhs_quant_dtype) == 1
        and envs.TPU_MOE_OWNER_OUTPUT_MODE.lower() != "on"
        and not _use_bounded_onehot(num_tokens, rows, hidden_states)
        and moe_route_prep.supported(num_tokens, topk, w1.shape[0])
        and not (
            shared is not None
            and _tc_shared_applies(
                num_tokens, padded_hidden_size, topk, w1.shape[0],
                hidden_states.dtype, shared[0].shape[1], shared[1].dtype,
                use_ep=use_ep, use_sparse_core=use_sparse_core,
                onehot_moe_permute_threshold=onehot_moe_permute_threshold,
            )
        )
    )
    if ok and num_tokens not in _route_prep_logged:
        _route_prep_logged.add(num_tokens)
        logger.info(
            "TPU_MOE_ROUTE_PREP=1 on: T=%d routes %d groups %d",
            num_tokens, rows, w1.shape[0],
        )
    return ok


def _route_plan_applies(
    hidden_states: jax.Array,
    topk_weights: jax.Array,
    topk: int,
    local_num_experts: int,
    padded_hidden_size: int,
) -> bool:
    """Whether TPU_MOE_ROUTE_PLAN_KERNEL takes an EP one-hot step: the step
    would otherwise run the dense one-hot permute and combine (not the
    bounded kernels, which the permute picks at the hidden width and the
    combine at the padded one, nor the owner-output combine), with the
    combine matrix in the routed rows' dtype, at a shape the kernel lays out."""
    num_tokens, hidden_size = hidden_states.shape
    rows = num_tokens * topk
    padded = jax.ShapeDtypeStruct((rows, padded_hidden_size), hidden_states.dtype)
    return (
        moe_route_plan.supported(num_tokens, topk, local_num_experts)
        and not _use_bounded_onehot(num_tokens, rows, hidden_states)
        and not _use_bounded_onehot(num_tokens, rows, padded)
        and envs.TPU_MOE_OWNER_OUTPUT_MODE.lower() != "on"
        and topk_weights.dtype == hidden_states.dtype
    )


def _route_plan_moe(
    hidden_states, w1, w1_scale, w1_bias, w2, w2_scale, w2_bias, topk_ids,
    topk_weights, experts_start, *, activation, skip_padded_tokens,
    rhs_quant_dtype, padded_hidden_size,
) -> jax.Array:
    """prepare_routed_gmm_inputs' dense one-hot permute, the grouped MLP and
    moe_gmm's dense one-hot combine, with the routing metadata from
    moe_route_plan (TPU_MOE_ROUTE_PLAN_KERNEL). Same values.

    ``topk_ids`` are physical (before the EP remap): the kernel remaps them
    against ``experts_start`` itself."""
    num_tokens, hidden_size = hidden_states.shape
    group_sizes, dispatch, combine, computed = moe_route_plan.route_plan(
        topk_ids,
        # bf16 values, exact in f32: the f32 operand needs no relayout.
        topk_weights.astype(jnp.float32),
        experts_start,
        num_experts=w1.shape[0],
        skip_padded=skip_padded_tokens,
        dispatch_dtype=hidden_states.dtype,
        combine_dtype=hidden_states.dtype,
    )
    x = dispatch.T @ _zero_non_finite(hidden_states)
    x = jnp.pad(x, ((0, 0), (0, padded_hidden_size - hidden_size)))
    gmm2_res = _routed_mlp(
        x, w1, w1_scale, w1_bias, w2, w2_scale, w2_bias, group_sizes,
        activation=activation, num_tokens=num_tokens,
        rhs_quant_dtype=rhs_quant_dtype,
    )
    # Rows past the computed prefix are never written by the GMM: zero them
    # so stale NaNs cannot spread through the matmul (0 * NaN == NaN).
    gmm2_res = jnp.where(computed[:, None] > 0, gmm2_res, 0)
    return (combine @ gmm2_res).astype(x.dtype)[:num_tokens, :hidden_size]


def _route_plan_fold_moe(
    fold, hidden_states, w1, w1_scale, w2, w2_scale, physical_ids, routed_weights,
    experts_start, topk_ids, topk_weights, *, activation, topk, use_ep,
    use_sparse_core, onehot_moe_permute_threshold, skip_padded_tokens,
    rhs_quant_dtype,
) -> jax.Array:
    """`_stream_fold_moe` with the folded kernel's routing metadata from
    moe_route_plan.fold_plan (TPU_MOE_ROUTE_PLAN_KERNEL) instead of the EP
    remap, counting sort and valid count as XLA ops: the same stable sort of
    the routes by local slot, so the same values. A step with more valid rows
    than the fold keeps in VMEM takes the unfolded path, metadata included,
    in the other branch of a cond.

    ``physical_ids`` / ``routed_weights``: before the EP remap (the kernel
    remaps them); ``topk_ids`` / ``topk_weights``: after it."""
    from vllm_torchtpu.kernels.megablox import gmm_decode_stream

    chunk, slots, rcap = fold
    num_tokens = hidden_states.shape[0]
    group_sizes, revert_t, weights, valid_count = moe_route_plan.fold_plan(
        physical_ids,
        routed_weights,
        experts_start,
        num_experts=w1.shape[0],
        skip_padded=skip_padded_tokens,
    )

    def folded():
        return gmm_decode_stream.gmm_decode_stream_fold(
            hidden_states, revert_t, weights, valid_count, w1, w2, group_sizes,
            w1_scale, w2_scale, jnp.array([0], dtype=jnp.int32),
            fuse_act=activation, chunk_rows=chunk, slots=slots, rcap=rcap,
            overlap=_fold_overlap(num_tokens),
            combine_cols=envs.TPU_MOE_DECODE_STREAM_FOLD_COMBINE_COLS,
        )

    def unfolded():
        x, sizes, revert, w_flat, valid_mask, token_indices, *count = (
            prepare_routed_gmm_inputs(
                hidden_states, topk_ids, topk_weights, local_num_experts=w1.shape[0],
                topk=topk, use_ep=use_ep, use_sparse_core=use_sparse_core,
                onehot_moe_permute_threshold=onehot_moe_permute_threshold,
                skip_padded_tokens=skip_padded_tokens,
                with_valid_count=_VALID_COUNT_FROM_SORT,
            )
        )
        return moe_gmm(
            x, w1, w1_scale, None, w2, w2_scale, None, sizes, revert, w_flat,
            valid_mask, token_indices, activation=activation, num_tokens=num_tokens,
            topk=topk, use_ep=use_ep, use_sparse_core=use_sparse_core,
            onehot_moe_permute_threshold=onehot_moe_permute_threshold,
            rhs_quant_dtype=rhs_quant_dtype, valid_count=count[0] if count else None,
        )[:num_tokens]

    if rcap >= num_tokens * topk:
        return folded()
    return jax.lax.cond(valid_count[0] <= rcap, folded, unfolded)


def _fold_spec() -> int | None:
    """TPU_MOE_DECODE_STREAM_FOLD_COMBINE: None off, 0 automatic routed-row
    cap, N > 1 at most N routed rows in VMEM."""
    raw = (envs.TPU_MOE_DECODE_STREAM_FOLD_COMBINE or "").strip().lower()
    if raw in ("", "0", "off", "false", "no"):
        return None
    if raw in ("1", "on", "true", "yes"):
        return 0
    return int(raw)


_fold_logged: set[tuple[int, int]] = set()
# Largest decode bucket the fold serves by default: the T=384 kernel with a
# 1024-row cap and 3 slots (~53 MiB of VMEM) exceeds scoped VMEM at compile
# time in the served decode program (S2, c48/c64 k=7 buckets). Larger steps
# run unfolded (same values) unless TPU_MOE_DECODE_STREAM_FOLD_MAX_TOKENS
# raises the bucket; those then keep at most _large_fold_rcap() rows in VMEM.
_FOLD_MAX_TOKENS = 256


def _fold_max_tokens() -> int:
    return max(_FOLD_MAX_TOKENS, envs.TPU_MOE_DECODE_STREAM_FOLD_MAX_TOKENS)


def _large_fold_rcap() -> int:
    return envs.TPU_MOE_DECODE_STREAM_FOLD_LARGE_RCAP


def _fold_ragged(num_tokens: int) -> bool:
    """TPU_MOE_DECODE_STREAM_FOLD_RAGGED: "" off; "1"/"on" any bucket in
    whole 16-row tiles; else a comma/slash list of the buckets it applies to
    (e.g. "192"). On, the fold also serves buckets that are not a multiple
    of its gather tile (32-96 small-m plans, 160, 192, ...). Same values."""
    raw = (envs.TPU_MOE_DECODE_STREAM_FOLD_RAGGED or "").strip().lower()
    if raw in ("", "0", "off", "false", "no"):
        return False
    if raw in ("1", "on", "true", "yes"):
        return True
    return num_tokens in {int(x) for x in raw.replace("/", ",").split(",") if x.strip()}


def _stream_fold_plan(
    hidden_states, w1, w2, w1_scale, w2_scale, topk_weights, *, topk,
    activation, rhs_quant_dtype, padded_hidden_size,
    onehot_moe_permute_threshold, tc_shared,
) -> tuple[int, int, int] | None:
    """(chunk rows, slots, routed-row cap) when TPU_MOE_DECODE_STREAM_FOLD_COMBINE
    folds this EP one-hot step's bounded permute and combine into the streamed
    decode MLP kernel, else None. Static: the step must otherwise run the
    bounded one-hot permute, gmm_decode_stream_mlp and the bounded combine."""
    max_rcap = _fold_spec()
    if max_rcap is None:
        return None
    from vllm_torchtpu.kernels.megablox import gmm_decode_stream
    from vllm_torchtpu.kernels.megablox.gmm_v2 import _decode_stream_spec

    stream = _decode_stream_spec()
    num_tokens, hidden_size = hidden_states.shape
    rows = num_tokens * topk
    ragged = _fold_ragged(num_tokens)
    bounded = _use_bounded_onehot(num_tokens, rows, hidden_states)
    if (
        stream is None
        or num_tokens > _fold_max_tokens()
        or tc_shared
        or not (_BOUNDED_ONEHOT and _COUNTING_SORT and rows <= _SINGLE_SORT_MAX_ROWS)
        or envs.TPU_MOE_OWNER_OUTPUT_MODE.lower() == "on"
        or topk_weights.dtype != hidden_states.dtype
        or hidden_states.dtype != jnp.bfloat16
        or padded_hidden_size != hidden_size
        or not (_is_fp4_weight(w1) and _is_fp4_weight(w2))
        or get_packing_factor(w1.dtype, rhs_quant_dtype) != 1
        or get_packing_factor(w2.dtype, rhs_quant_dtype) != 1
        or rows > onehot_moe_permute_threshold
        or not (bounded or ragged)
    ):
        return None
    chunk, slots, max_m = stream
    w1_scale = w1_scale if w1_scale is None or w1_scale.ndim == 4 else w1_scale[:, :, None]
    w2_scale = w2_scale if w2_scale is None or w2_scale.ndim == 4 else w2_scale[:, :, None]
    lhs = jax.ShapeDtypeStruct((rows, hidden_size), hidden_states.dtype)
    if gmm_decode_stream.eligible(
        lhs, w1, w2, w1_scale, w2_scale, activation, chunk, max_m
    ) is not None:
        return None
    if num_tokens > _FOLD_MAX_TOKENS:
        large = _large_fold_rcap()
        max_rcap = min(max_rcap, large) if max_rcap else large
    rcap = gmm_decode_stream.fold_rcap(
        num_tokens, topk, hidden_size, w2.shape[1], w2.shape[2], chunk, slots,
        max_rcap, ragged=ragged,
        combine_cols=envs.TPU_MOE_DECODE_STREAM_FOLD_COMBINE_COLS,
        pad_caps=envs.TPU_MOE_DECODE_STREAM_FOLD_PAD_CAP,
    )
    if rcap is None:
        return None
    if not bounded and rcap < rows:
        # No bounded one-hot kernels at this shape for the unfolded branch of
        # the cond: fold only when every routed row stays in VMEM.
        return None
    if (num_tokens, rcap) not in _fold_logged:
        _fold_logged.add((num_tokens, rcap))
        logger.info(
            "TPU_MOE_DECODE_STREAM_FOLD_COMBINE=%s on: T=%d routed rows %d, "
            "rows in VMEM %d (%s), stream %d:%d, overlap %r, compact %d",
            envs.TPU_MOE_DECODE_STREAM_FOLD_COMBINE, num_tokens, rows, rcap,
            "all" if rcap >= rows else "more take the unfolded path", chunk, slots,
            _fold_overlap(num_tokens), _fold_compact(num_tokens),
        )
    return chunk, slots, rcap


def _fold_overlap(num_tokens: int) -> str:
    """TPU_MOE_DECODE_STREAM_FOLD_OVERLAP as gmm_decode_stream_fold's items,
    for buckets of at least TPU_MOE_DECODE_STREAM_FOLD_OVERLAP_MIN_TOKENS."""
    raw = (envs.TPU_MOE_DECODE_STREAM_FOLD_OVERLAP or "").strip().lower()
    if raw in ("", "0", "off", "false"):
        return ""
    if num_tokens < envs.TPU_MOE_DECODE_STREAM_FOLD_OVERLAP_MIN_TOKENS:
        return ""
    if raw in ("1", "on", "true"):
        return "comb+hid+mask"
    items = [x for x in raw.replace(",", "+").split("+") if x]
    bad = set(items) - {"comb", "hid", "mask"}
    if bad:
        raise ValueError(f"TPU_MOE_DECODE_STREAM_FOLD_OVERLAP={raw!r}: unknown {sorted(bad)}")
    return "+".join(items)


def _fold_compact(num_tokens: int) -> int:
    """gmm_decode_stream_fold's compact level for this bucket from
    TPU_MOE_DECODE_STREAM_FOLD_COMPACT: ``<lo>-<hi>[:<level>]`` token ranges
    (level 1 or 2, default 2) separated by ``;`` or ``,``; 0 outside them."""
    raw = (envs.TPU_MOE_DECODE_STREAM_FOLD_COMPACT or "").strip()
    spans = []
    for span in filter(None, (x.strip() for x in raw.replace(",", ";").split(";"))):
        m = re.fullmatch(r"(\d+)\s*-\s*(\d+)(?:\s*:\s*([12]))?", span)
        if m is None or int(m.group(1)) > int(m.group(2)):
            raise ValueError(
                f"TPU_MOE_DECODE_STREAM_FOLD_COMPACT={raw!r}: "
                "want <lo>-<hi>[:<level 1|2>][;...] with lo <= hi"
            )
        lo, hi = int(m.group(1)), int(m.group(2))
        if any(lo <= s_hi and s_lo <= hi for s_lo, s_hi, _ in spans):
            raise ValueError(
                f"TPU_MOE_DECODE_STREAM_FOLD_COMPACT={raw!r}: {span!r} overlaps"
            )
        spans.append((lo, hi, int(m.group(3) or 2)))
    return next((lvl for lo, hi, lvl in spans if lo <= num_tokens <= hi), 0)


def _stream_fold_moe(
    fold, hidden_states, w1, w1_scale, w2, w2_scale, group_sizes,
    argsort_revert_indices, topk_weights_flat, valid_mask_flat,
    token_indices_sorted, valid_count, *, activation, num_tokens, topk,
    use_ep, use_sparse_core, onehot_moe_permute_threshold, rhs_quant_dtype,
    layer=None,
) -> jax.Array:
    """The bounded permute, the streamed expert MLP and the bounded combine as
    one kernel (gmm_decode_stream_fold) when the valid routed rows fit its
    VMEM cap; above it (a 2-branch cond) the three run apart as before.
    `layer`: stacked experts ([L, ...]) read at row `layer` by both branches."""
    from vllm_torchtpu.kernels.megablox import gmm_decode_stream

    chunk, slots, rcap = fold
    group_offset = jnp.array([0], dtype=jnp.int32)
    weights = jnp.where(
        valid_mask_flat.reshape(num_tokens, topk),
        topk_weights_flat.reshape(num_tokens, topk),
        0,
    )

    def folded():
        return gmm_decode_stream.gmm_decode_stream_fold(
            hidden_states, argsort_revert_indices, weights, valid_count,
            w1, w2, group_sizes, w1_scale, w2_scale, group_offset,
            fuse_act=activation, chunk_rows=chunk, slots=slots, rcap=rcap,
            overlap=_fold_overlap(num_tokens),
            combine_cols=envs.TPU_MOE_DECODE_STREAM_FOLD_COMBINE_COLS,
            layer=layer,
            compact=_fold_compact(num_tokens),
        )

    def unfolded():
        x = bounded_onehot_permute(hidden_states, argsort_revert_indices, valid_count)
        return moe_gmm(
            x, w1, w1_scale, None, w2, w2_scale, None, group_sizes,
            argsort_revert_indices, topk_weights_flat, valid_mask_flat,
            token_indices_sorted, activation=activation, num_tokens=num_tokens,
            topk=topk, use_ep=use_ep, use_sparse_core=use_sparse_core,
            onehot_moe_permute_threshold=onehot_moe_permute_threshold,
            rhs_quant_dtype=rhs_quant_dtype, valid_count=valid_count, layer=layer,
        )[:num_tokens]

    if rcap >= num_tokens * topk:
        return folded()
    return jax.lax.cond(valid_count[0] <= rcap, folded, unfolded)


def _with_shared(routed: jax.Array, shared: tuple | None) -> jax.Array:
    if shared is None:
        return routed
    if len(shared) == 5:  # stacked (XLA_STACKS=shared): this layer's rows, an XLA dynamic slice of one row
        act, w, scale, routed_scale, layer = shared
        layer = jnp.asarray(layer, jnp.int32).reshape(-1)[0]
        w = jax.lax.dynamic_index_in_dim(w, layer, keepdims=False)
        scale = jax.lax.dynamic_index_in_dim(scale, layer, keepdims=True).astype(jnp.bfloat16)
        shared = (act, w, scale, routed_scale)
    return tc_combine_mod._shared_epilogue(routed, shared)
