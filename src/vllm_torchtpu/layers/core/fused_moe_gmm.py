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
from vllm_torchtpu.kernels.megablox import moe_route_plan, moe_route_prep
from vllm_torchtpu.kernels.megablox import pair_combine, pair_gather, scale_pairs
from vllm_torchtpu.kernels.megablox import tc_combine as tc_combine_mod
from vllm_torchtpu.kernels.megablox.gmm_v2 import (
    FP8_DECODE_MAX_M,
    decode_stream_applies,
    get_packing_factor,
    gmm_v2,
    gmm_v2_mlp,
    lhs_scale_supported,
    quantize_rows_fp8,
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
from vllm_torchtpu.kernels.sparse_core.ragged_gather_v2 import (
    ragged_gather_v2,
    words_to_rows,
)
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

# Model-plan levers for this shared MoE path (default off). A model sets them
# at load through `set_model_levers` (minimax_m3: experimental/moe.py, from
# its model_plan knobs), not through env vars; they are read at trace time.
#   route_plan: EP one-hot decode routing metadata from one Pallas kernel
#     (kernels/megablox/moe_route_plan.py), also the fold's metadata.
#   fold_partial_tiles: TPU_MOE_DECODE_STREAM_FOLD_COMBINE also folds buckets
#     off whole stream tiles (T=192..352; from 128 tokens up).
#   fold_windows: the folded kernel runs routed rows past its VMEM cap in
#     further in-kernel windows instead of a lax.cond to the unfolded path.
#   fold_untiled_all: with fold_partial_tiles, off-tile buckets past
#     _FOLD_UNTILED_MAX_TOKENS (T=448/480) fold too (r5 f8676d523e).
#   fold_small_buckets: the route-plan fold also takes buckets of at most
#     TPU_MOE_DECODE_STREAM_FOLD_SMALL_MAX_TOKENS tokens (r5 68386b4894).
#   fold_dense_permute: the fold also takes the steps the bounded one-hot
#     kernels refuse, deferring the dense permute, from 96 tokens up
#     (r5 4a2fe0c168).
_MODEL_LEVERS = {
    "route_plan": False,
    "fold_partial_tiles": False,
    "fold_windows": False,
    "fold_untiled_all": False,
    "fold_small_buckets": False,
    "fold_dense_permute": False,
}


def set_model_levers(**levers: bool) -> None:
    bad = set(levers) - set(_MODEL_LEVERS)
    if bad:
        raise ValueError(f"fused_moe_gmm.set_model_levers: unknown {sorted(bad)}")
    for name, on in levers.items():
        on = bool(on)
        if on and not _MODEL_LEVERS[name]:
            logger.info("fused_moe_gmm: model lever %s on", name)
        _MODEL_LEVERS[name] = on


def _lever(name: str) -> bool:
    return _MODEL_LEVERS[name]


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
_REPLICA_SPLIT_MIN_TOKENS = envs.TPU_MOE_REPLICA_SPLIT_MIN_TOKENS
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
# Fixed at import: the EP one-hot decode routing metadata from one kernel
# (also on with the route_plan model lever, see `_route_plan_on`).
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


def _nonep_rows_items(raw: str) -> frozenset[str]:
    """TPU_MOE_NONEP_ROWS items: "sort", "combine", "permute"; "all" / "1"
    = those three. "e4m3" (named only): the routed rows move as e4m3 with f32
    row scales into gate_up (gmm_v2 lhs_scale), see `_nonep_e4m3_applies`."""
    known = frozenset(("sort", "combine", "permute"))
    items = frozenset(i.strip().lower() for i in raw.split("+") if i.strip())
    if items & {"all", "1"}:
        items = (items - {"all", "1"}) | known
    bad = items - known - {"e4m3"}
    if bad:
        raise ValueError(f"TPU_MOE_NONEP_ROWS: unknown items {sorted(bad)}")
    return items


# Fixed at import: non-EP (PP x TP1) row movement on the TensorCore, bitwise.
_NONEP_ROWS = _nonep_rows_items(envs.TPU_MOE_NONEP_ROWS)
if _NONEP_ROWS:
    logger.warning(
        "TPU_MOE_NONEP_ROWS=%s on: non-EP MoE %s",
        envs.TPU_MOE_NONEP_ROWS,
        "+".join(sorted(_NONEP_ROWS)),
    )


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


def tc_combine_min_tokens(topk: int) -> int | None:
    """The fewest tokens from which an EP ``fused_moe_func`` step (no dual
    layout) passes every token-count route before moe_gmm's TensorCore
    combine: above the one-hot threshold and the dense-expert caps. None when
    no step combines on the TensorCore (no SparseCore movement or no
    TPU_MOE_TC_COMBINE)."""
    if not envs.USE_MOE_SPARSE_CORE or not envs.TPU_MOE_TC_COMBINE:
        return None
    return (
        max(
            resolve_onehot_permute_threshold() // topk,
            _DENSE_EXPERT_THRESHOLD,
            _DENSE_FP4_MAX_TOKENS,
            _DENSE_FP4_SPARSE_MAX_TOKENS,
        )
        + 1
    )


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


def _revert_onehot_permute(
    hidden_states: jax.Array, argsort_revert_indices: jax.Array, topk: int
) -> jax.Array:
    """Routed rows [T * topk, H] as one dense one-hot matmul built from the
    counting sort's revert indices (the shapes the bounded kernel refuses)."""
    num_tokens = hidden_states.shape[0]
    onehot = (
        jax.nn.one_hot(
            argsort_revert_indices.reshape(num_tokens, topk),
            argsort_revert_indices.size,
            dtype=hidden_states.dtype,
        )
        .sum(axis=1)
        .T
    )
    return onehot @ _zero_non_finite(hidden_states)


def _fold_dense_permute() -> bool:
    """fold_dense_permute lever (with fold_partial_tiles): the decode fold
    also takes the steps the bounded one-hot kernels refuse, deferring the
    dense permute."""
    return _lever("fold_dense_permute") and _lever("fold_partial_tiles")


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
    defer_dense_permute: bool = False,
    rows_dtype: jnp.dtype | None = None,
    row_scale: jax.Array | None = None,
) -> tuple[jax.Array, ...]:
    """Prepare the local-only routing layout using already-local expert ids.

    ``rows_dtype``: ``hidden_states_local`` are 32-bit words holding rows of
    that dtype (`ragged_gather_v2`'s); only the SparseCore ragged permute
    takes it. ``row_scale`` (f32 [T, 1]): the routed rows come as (rows,
    their scales [T * topk, 1]): on the ragged permute both from the
    permute; on the non-EP paths the scales ride the argsort as its payload
    (a TensorCore gather of 32,768 of them costs ~150 us, the payload next
    to nothing), or are gathered where that sort does not run.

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
    counting_sort = (
        ragged_permute
        or (_COUNTING_SORT and token_indices_flat.shape[0] <= _SINGLE_SORT_MAX_ROWS)
        # TPU_MOE_NONEP_ROWS "sort": the same stable order at any row count.
        or ("sort" in _NONEP_ROWS and not use_ep)
    )
    argsort_revert_indices, bucket_counts, sorted_valid_count = (
        _counting_sort_positions(sort_keys, local_num_experts + 1)
        if counting_sort
        else (None, None, None)
    )
    token_bits = max(1, (num_tokens_local - 1).bit_length())
    packable = (local_num_experts + 1).bit_length() + token_bits < 31
    flat_bits = max(1, (token_indices_flat.shape[0] - 1).bit_length())
    flat_packable = (local_num_experts + 1).bit_length() + flat_bits < 31
    single_sort = (
        _SINGLE_SORT
        and argsort_revert_indices is None
        and not ragged_permute
        and token_indices_flat.shape[0] <= _SINGLE_SORT_MAX_ROWS
        and flat_packable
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
    # Non-EP e4m3 rows: each route's row scale, sorted with the routes.
    scale_flat = (
        None
        if row_scale is None or ragged_permute
        else jnp.repeat(row_scale[:, 0], topk)
    )
    sorted_indices = sorted_scale = None
    if (
        token_indices_sorted is None
        and not single_sort
        and (argsort_revert_indices is None or not packable)
    ):
        if scale_flat is None or not flat_packable:
            sorted_indices = jnp.argsort(sort_keys)
        else:
            # The scales ride the sort as its payload. Keys packed with route
            # ids are unique, so this is jnp.argsort's stable order, and the
            # packed key|token sort's below: equal keys keep route order,
            # which is token order.
            iota = jnp.arange(sort_keys.shape[0], dtype=jnp.int32)
            packed_ki, sorted_scale = jax.lax.sort(
                (jnp.left_shift(sort_keys, flat_bits) | iota, scale_flat),
                num_keys=1,
                is_stable=False,
            )
            sorted_indices = jnp.bitwise_and(packed_ki, (1 << flat_bits) - 1)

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
                x = None if defer_dense_permute else _revert_onehot_permute(
                    hidden_states_local, argsort_revert_indices, topk
                )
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
            # e4m3 row kwargs only when set (bf16 rows: the plain call).
            rows_kw = (
                {}
                if rows_dtype is None and row_scale is None
                else {"rows_dtype": rows_dtype, "row_scale": row_scale}
            )
            x = ragged_gather_v2(
                hidden_states_local,
                token_indices_sorted,
                jnp.array([0], dtype=jnp.int32),
                valid_count,
                **rows_kw,
            )
    elif (
        "permute" in _NONEP_ROWS
        and not use_ep
        and pair_gather.supported(
            num_tokens_local,
            token_indices_sorted.shape[0],
            hidden_states_local.shape[1],
            hidden_states_local.dtype,
        )
    ):
        # TPU_MOE_NONEP_ROWS "permute": the same rows, copied bit for bit.
        x = pair_gather.pair_gather(hidden_states_local, token_indices_sorted)
    else:
        x = hidden_states_local[token_indices_sorted]
    assert rows_dtype is None or ragged_permute
    assert row_scale is None or ragged_permute or not use_ep
    if scale_flat is not None:
        x = (
            x,
            row_scale[token_indices_sorted]
            if sorted_scale is None
            else sorted_scale[:, None],
        )
    out = (
        x,
        group_sizes_local,
        argsort_revert_indices,
        topk_weights_flat,
        valid_mask,
        token_indices_sorted,
    )
    if with_valid_count:
        return out + (sorted_valid_count,)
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


def _fp4_mlp(w1, w2, w1_bias, w2_bias, rhs_quant_dtype) -> bool:
    """Whether `_routed_mlp` runs both gmms as `gmm_v2_mlp` (native fp4)."""
    return (
        _is_fp4_weight(w1)
        and _is_fp4_weight(w2)
        and get_packing_factor(w1.dtype, rhs_quant_dtype) == 1
        and get_packing_factor(w2.dtype, rhs_quant_dtype) == 1
        and w1_bias is None
        and w2_bias is None
    )


def _nonep_e4m3_applies(
    hidden_states: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    *,
    topk: int,
    use_ep: bool,
    rhs_quant_dtype: jnp.dtype | None,
    padded_hidden_size: int,
) -> bool:
    """TPU_MOE_NONEP_ROWS "e4m3" takes this step: a non-EP (PP x TP1) prefill
    step whose gate_up runs fp8 x fp8 (TPU_GMM_FP8_W8A8, rows past the decode
    size) on fp4 experts. The rows are then quantized once per token
    (`quantize_rows_fp8`, the math gate_up's buckets apply per row), the
    permute moves half the bytes, and gate_up skips its own row quant."""
    num_tokens, hidden_size = hidden_states.shape
    return (
        "e4m3" in _NONEP_ROWS
        and not use_ep
        and envs.TPU_GMM_FP8_W8A8
        and num_tokens * topk > FP8_DECODE_MAX_M
        and hidden_states.dtype == jnp.bfloat16
        and padded_hidden_size == hidden_size
        and hidden_size % 4 == 0
        and _is_fp4_weight(w1)
        and _is_fp4_weight(w2)
        and get_packing_factor(w1.dtype, rhs_quant_dtype) == 1
        and get_packing_factor(w2.dtype, rhs_quant_dtype) == 1
    )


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
    lhs_scale: jax.Array | None = None,
    zero_tail: bool = False,
    row_mask: bool = False,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """The grouped gate_up + activation + down over expert-sorted rows ``x``.
    ``lhs_scale``: f32 [M, 1] row scales of e4m3 ``x`` (`_e4m3_rows_apply`,
    TPU_MOE_NONEP_ROWS "e4m3"), which gate_up contracts as they are; the
    result is then bf16. ``zero_tail`` / ``row_mask``
    (TPU_MOE_DECODE_STREAM_ZERO_TAIL / _ROW_MASK, fp4 path only): gmm_v2_mlp's;
    with ``row_mask`` the result is (rows, int32 [M, 1] row mask)."""
    group_offset = jnp.array([0], dtype=jnp.int32)
    if _fp4_mlp(w1, w2, w1_bias, w2_bias, rhs_quant_dtype):
        # One kernel for both gmms (gmm_v2_mlp): down's first weight block
        # loads under gate_up's last step instead of after it. Packing
        # factor 1 means rhs_quant_dtype carries nothing gmm_v2_mlp needs.
        return gmm_v2_mlp(
            x,
            w1,
            w2,
            group_sizes,
            rhs1_scale=w1_scale,
            rhs2_scale=w2_scale,
            group_offset=group_offset,
            fuse_act=activation,
            preferred_element_type=jnp.bfloat16 if lhs_scale is not None else x.dtype,
            maybe_quantize_lhs=False,
            max_group_size=num_tokens,
            zero_tail=zero_tail,
            row_mask=row_mask,
            lhs_scale=lhs_scale,
        )
    assert lhs_scale is None, "e4m3 rows need the fp4 gmm_v2 path"
    assert not (zero_tail or row_mask), "zero_tail / row_mask need the fp4 path"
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


def _routed_mlp_col_blocks(
    x: jax.Array,
    w1: jax.Array,
    w1_scale: jax.Array | None,
    w2: jax.Array,
    w2_scale: jax.Array | None,
    group_sizes: jax.Array,
    *,
    activation: str,
    blocks: int,
    lhs_scale: jax.Array,
) -> list[jax.Array]:
    """`_routed_mlp` on e4m3 rows (`gmm_v2_mlp`'s two calls) with the down
    projection in ``blocks`` hidden-column blocks, one gmm_v2 call each
    (``n_block``): each block is ready for its consumer while the next is
    computed. Same bits as the one down call."""
    group_offset = jnp.array([0], dtype=jnp.int32)
    h = gmm_v2(
        x,
        w1,
        group_sizes,
        rhs_scale=w1_scale,
        group_offset=group_offset,
        zero_initialize=False,
        fuse_act=activation,
        maybe_quantize_lhs=False,
        lhs_scale=lhs_scale,
    )[:, : w2.shape[1]]
    return [
        gmm_v2(
            h,
            w2,
            group_sizes,
            rhs_scale=w2_scale,
            group_offset=group_offset,
            zero_initialize=False,
            preferred_element_type=jnp.bfloat16,
            maybe_quantize_lhs=False,
            n_block=(j, blocks),
        )
        for j in range(blocks)
    ]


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
    lhs_scale: jax.Array | None = None,
    reduce_scatter: tuple | None = None,
    row_pieces: tuple[int, int] | None = None,
) -> jax.Array:
    """Run grouped GEMM for routed tokens and reduce back to tokens.

    ``combine_matrix`` (bf16 [T, M], TPU_MOE_ROUTE_PREP): the dense one-hot
    combine's matrix, already built (`moe_route_prep`); the revert indices,
    weights and mask are then unused (None allowed for the indices).

    ``lhs_scale``: f32 [M, 1] row scales of e4m3 ``x`` (`_routed_mlp`'s);
    the result is then bf16.

    ``reduce_scatter`` (rank, ``combine_reduce_scatter.RowScatter``), with
    ``shared``: the TensorCore combine and the row reduce-scatter of its
    output over the TP mesh run as one kernel, and the result is this
    rank's [num_tokens / 8, H] rows of the sum over ranks.

    ``row_pieces``: `fused_moe_func`'s, with ``shared``.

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
    if reduce_scatter is not None and shared is None:
        raise ValueError(
            "the fused combine reduce-scatter needs the shared-in-combine path"
        )
    # TPU_MOE_NONEP_ROWS "e4m3" / SP e4m3 rows: x holds e4m3 rows with f32
    # row scales (gmm_v2 lhs_scale); the routed result is bf16.
    out_dt = jnp.bfloat16 if lhs_scale is not None else x.dtype

    topk_weights = topk_weights_flat.reshape((num_tokens, topk))
    valid_mask = valid_mask_flat.reshape((num_tokens, topk))
    # TPU_MOE_DECODE_STREAM_ZERO_TAIL: the streamed kernel zeroes the rows
    # past the computed prefix, so the one-hot combine below needs no row mask.
    zero_tail = False
    # TPU_MOE_DECODE_STREAM_ROW_MASK: the streamed kernel also returns the
    # combine's row mask (int32 [M, 1] in VMEM).
    row_mask = None
    want_mask = False
    # w1 / w2 may be None where a test stubs _routed_mlp.
    if w1 is not None and _fp4_mlp(w1, w2, w1_bias, w2_bias, rhs_quant_dtype):
        stream = decode_stream_applies(x, w1, w2, w1_scale, w2_scale, activation)
        zero_tail = bool(envs.TPU_MOE_DECODE_STREAM_ZERO_TAIL and stream)
        want_mask = bool(
            envs.TPU_MOE_DECODE_STREAM_ROW_MASK and stream and not zero_tail
        )

    down_blocks = 1 if combine_matrix is not None or row_pieces is not None else _down_col_blocks(
        num_tokens,
        w1,
        w2,
        w1_bias,
        w2_bias,
        topk,
        group_sizes[:combine_experts].shape[0],
        use_ep=use_ep and use_sparse_core,
        onehot=argsort_revert_indices.size <= onehot_moe_permute_threshold,
        # The routed-only combine (shared None) takes column blocks only on
        # the TensorCore combine path below.
        tc_combine=reduce_scatter is None
        and (
            shared is not None
            or (
                envs.TPU_MOE_TC_COMBINE
                and tc_combine_mod.supported(
                    num_tokens,
                    w2.shape[-1],
                    topk,
                    group_sizes[:combine_experts].shape[0],
                    jnp.bfloat16,
                )
            )
        ),
        rhs_quant_dtype=rhs_quant_dtype,
        x_scale=lhs_scale,
    )
    if down_blocks > 1:
        downs = _routed_mlp_col_blocks(
            x,
            w1,
            w1_scale,
            w2,
            w2_scale,
            group_sizes,
            activation=activation,
            blocks=down_blocks,
            lhs_scale=lhs_scale,
        )
        combine_sizes = group_sizes[:combine_experts]
        common = (argsort_revert_indices, topk_weights_flat, valid_mask_flat)
        blocks = [
            _tc_combine_block(
                down,
                *common,
                combine_sizes,
                shared,
                topk,
                (j, down_blocks),
                narrow=True,
            ).astype(out_dt)
            for j, down in enumerate(downs)
        ]
        return jnp.concatenate(blocks, axis=1)
    gmm2_res = _routed_mlp(
        x,
        w1,
        w1_scale,
        w1_bias,
        w2,
        w2_scale,
        w2_bias,
        group_sizes,
        activation=activation,
        num_tokens=num_tokens,
        rhs_quant_dtype=rhs_quant_dtype,
        lhs_scale=lhs_scale,
        zero_tail=zero_tail,
        row_mask=want_mask,
    )
    if want_mask:
        gmm2_res, row_mask = gmm2_res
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
        gmm2_res = _zero_pair_edges(gmm2_res, group_sizes)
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
            out.append(routed.astype(out_dt))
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
                if "combine" in _NONEP_ROWS and _nonep_pair_combine_ok(
                    gmm2_res, topk, topk_weights_flat
                ):
                    # TPU_MOE_NONEP_ROWS "combine": v3's sums, bit for bit.
                    return _nonep_pair_combine(
                        gmm2_res,
                        group_sizes,
                        argsort_revert_indices,
                        topk_weights_flat,
                        valid_mask_flat,
                        num_tokens=num_tokens,
                        topk=topk,
                    ).astype(out_dt)
                return ragged_gather_reduce_v3(
                    gmm2_res,
                    argsort_revert_indices,
                    topk_weights_flat,
                    valid_mask_flat,
                    reduce_group_size=topk,
                ).astype(out_dt)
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
                return (combine_matrix @ gmm2_res).astype(out_dt)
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
                ).astype(out_dt)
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
                ).astype(out_dt)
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
                return (combine @ gmm2_res).astype(out_dt)
            revert_indices = argsort_revert_indices.reshape(num_tokens, topk)
            onehot = jax.nn.one_hot(
                revert_indices, argsort_revert_indices.size, dtype=gmm2_res.dtype
            )
            combine = (onehot * topk_weights[..., None] * valid_mask[..., None]).sum(
                axis=1
            )
            return (combine @ gmm2_res).astype(out_dt)
        combine_sizes = group_sizes[:combine_experts]
        tc_args = (gmm2_res.shape[-1], topk, combine_sizes.shape[0], gmm2_res.dtype)
        if shared is not None or (
            envs.TPU_MOE_TC_COMBINE and tc_combine_mod.supported(num_tokens, *tc_args)
        ):
            if reduce_scatter is not None:
                rank, spec = reduce_scatter
                act, ws, wscale, routed_scale = shared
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
                ).astype(out_dt)
            col_blocks = (
                1
                if row_pieces is not None or _combine_pieces(num_tokens, tc_args) > 1
                else combine_col_blocks(num_tokens, gmm2_res.shape[-1])
            )
            # e4m3 rows without the shared expert (an SP step whose shared
            # expert ran on the rank's own rows) are combined in column blocks
            # too, for the same per-block reduce-scatter.
            blocked = shared is not None or lhs_scale is not None
            if blocked and col_blocks > 1:
                common = (argsort_revert_indices, topk_weights_flat, valid_mask_flat)
                blocks = [
                    _tc_combine_block(
                        gmm2_res,
                        *common,
                        combine_sizes,
                        shared,
                        topk,
                        (j, col_blocks),
                        narrow=False,
                    ).astype(out_dt)
                    for j in range(col_blocks)
                ]
                return jnp.concatenate(blocks, axis=1)
            revert, weights, valid, act = (
                argsort_revert_indices,
                topk_weights_flat,
                valid_mask_flat,
                None if shared is None else shared[0],
            )
            if row_pieces is None:
                pieces = _combine_pieces(num_tokens, tc_args)
            else:
                pieces = row_pieces[1]
                # Every kernel block must sit inside one block's part.
                parts = row_pieces[0] * pieces
                block = tc_combine_mod.TOKEN_BLOCK
                if num_tokens % parts or num_tokens // parts % block:
                    raise ValueError(f"{row_pieces} pieces of {num_tokens} tokens")
                if not tc_combine_mod.supported(num_tokens // pieces, *tc_args):
                    raise ValueError(f"no TensorCore combine of {row_pieces} pieces")
                # Token-major operands in the pieces' order, so each piece is
                # a contiguous run.
                revert, weights, valid = (
                    _piece_major(v, *row_pieces) for v in (revert, weights, valid)
                )
                if act is not None:
                    act = _piece_major(act, *row_pieces)
            per = num_tokens // pieces
            out = []
            for i in range(pieces):
                routes = slice(i * per * topk, (i + 1) * per * topk)
                common = (
                    gmm2_res,
                    revert[routes],
                    weights[routes],
                    valid[routes],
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
                    _, ws, wscale, routed_scale = shared
                    routed = tc_combine_mod.tc_combine_shared(
                        *common,
                        act[i * per : (i + 1) * per],
                        ws,
                        wscale,
                        topk=topk,
                        routed_scale=routed_scale,
                        fallback=False,
                    )
                out.append(routed.astype(out_dt))
            return out[0] if pieces == 1 else jnp.concatenate(out)

        def sc_combine():
            return ragged_gather_reduce(
                gmm2_res,
                argsort_revert_indices,
                topk_weights_flat,
                valid_mask_flat,
                reduce_group_size=topk,
            ).astype(out_dt)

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
            return jax.lax.cond(overflow, sc_combine, lambda: out.astype(out_dt))
        return sc_combine()

    token_hidden = gmm2_res[argsort_revert_indices]
    token_topk_hidden = token_hidden.reshape((num_tokens, topk, gmm2_res.shape[-1]))
    token_topk_hidden = token_topk_hidden * jnp.expand_dims(topk_weights, axis=-1)
    token_topk_hidden = jnp.where(valid_mask[:, :, None], token_topk_hidden, 0)
    # FP32 top-k weights can promote BF16 outputs; keep the custom-op dtype.
    return token_topk_hidden.sum(axis=1).astype(out_dt)


def _tc_combine_block(
    x, pos, weights, valid, group_sizes, shared, topk, col_block, *, narrow
):
    """Column block ``col_block`` (j, n) of the TensorCore combine, with the
    shared expert's down projection when ``shared`` (act, w, scale,
    routed_scale). ``narrow``: ``x`` holds only the block's columns (else all
    of them)."""
    if shared is None:
        # The routed-only kernel sizes the block from x: a block-wide x is the
        # whole combine of its columns.
        return tc_combine_mod.tc_combine(
            x,
            pos,
            weights,
            valid,
            group_sizes,
            topk=topk,
            fallback=False,
            col_block=(0, 1) if narrow else col_block,
        )
    act, ws, wscale, routed_scale = shared
    return tc_combine_mod.tc_combine_shared(
        x,
        pos,
        weights,
        valid,
        group_sizes,
        act,
        ws,
        wscale,
        topk=topk,
        routed_scale=routed_scale,
        fallback=False,
        col_block=col_block,
    )


def _down_col_blocks(
    num_tokens: int,
    w1: jax.Array,
    w2: jax.Array,
    w1_bias: jax.Array | None,
    w2_bias: jax.Array | None,
    topk: int,
    combine_experts: int,
    *,
    use_ep: bool,
    onehot: bool,
    tc_combine: bool,
    rhs_quant_dtype: jnp.dtype | None,
    x_scale: jax.Array | None,
) -> int:
    """Column blocks in which moe_gmm runs the down projection as well as
    the TensorCore combine (TPU_MOE_COMBINE_COL_BLOCKS_DOWN), shared-in-combine
    or routed-only (``tc_combine``):
    the EP SparseCore path's combine in column blocks (`combine_col_blocks`,
    not in row pieces) after `gmm_v2_mlp`'s two calls (native fp4, e4m3
    rows). 1 = the down projection runs as one call."""
    hidden = w2.shape[-1]
    tc_args = (hidden, topk, combine_experts, jnp.bfloat16)
    if not (
        envs.TPU_MOE_COMBINE_COL_BLOCKS_DOWN
        and use_ep
        and not onehot
        and tc_combine
        and x_scale is not None
        and _fp4_mlp(w1, w2, w1_bias, w2_bias, rhs_quant_dtype)
        and _combine_pieces(num_tokens, tc_args) == 1
    ):
        return 1
    return combine_col_blocks(num_tokens, hidden)


def combine_col_blocks(num_tokens: int, hidden: int) -> int:
    """Hidden-column blocks of the shared-in-combine TensorCore combine
    (TPU_MOE_COMBINE_COL_BLOCKS on steps of at least
    TPU_MOE_COMBINE_COL_BLOCKS_MIN_TOKENS tokens), one kernel call each;
    1 = one call. A combine split into row pieces (TPU_MOE_TC_COMBINE_PIECES)
    stays in rows. The caller's reduce-scatter takes the same count from the
    output's hidden size (`MiniMaxM3MoE.output_col_blocks`)."""
    blocks = envs.TPU_MOE_COMBINE_COL_BLOCKS
    row_pieces = (
        envs.TPU_MOE_TC_COMBINE_PIECES > 1 and num_tokens >= _COMBINE_PIECES_MIN_TOKENS
    )
    if (
        blocks <= 1
        or row_pieces
        or num_tokens < envs.TPU_MOE_COMBINE_COL_BLOCKS_MIN_TOKENS
        or hidden % (blocks * tc_combine_mod.SHARED_N_CHUNK)
    ):
        return 1
    return blocks


# Mixed / prefill-sized steps only: decode and drafter buckets keep one
# combine call, and with 2 pieces every piece keeps >= 2048 tokens, like the
# SP row pieces it feeds (MiniMax M3 sp_ffn_pieces_min_tokens).
_COMBINE_PIECES_MIN_TOKENS = 4096


def _piece_major(x: jax.Array, blocks: int, pieces: int) -> jax.Array:
    """Token-major ``x`` (leading dim: tokens, or tokens x topk routes) in
    `fused_moe_func` ``row_pieces``' order: piece i holds the i-th part of
    each of the `blocks` equal blocks, in block order."""
    parts = x.reshape(blocks, pieces, -1, *x.shape[1:])
    return jnp.swapaxes(parts, 0, 1).reshape(x.shape)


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


def _zero_pair_edges(gmm2_res: jax.Array, group_sizes: jax.Array) -> jax.Array:
    """Zero the rows past the GMM's valid prefix that a pair kernel can read
    (pair 0 for invalid routes, the mate of the last valid row), so a zero
    weight cannot carry stale NaN."""
    rows = gmm2_res.shape[0]
    computed = group_sizes.sum(dtype=jnp.int32)
    for edge in (computed, jnp.maximum(computed, 1)):
        row = jnp.minimum(edge, rows - 1)
        unwritten = (edge >= computed) & (edge < rows)
        gmm2_res = gmm2_res.at[row].set(
            jnp.where(unwritten, 0, gmm2_res[row]).astype(gmm2_res.dtype)
        )
    return gmm2_res


def _nonep_pair_tokens(num_tokens: int, topk: int) -> tuple[int, int]:
    """(tokens per piece, padded tokens) of `_nonep_pair_combine`."""
    blk = pair_combine.TOKEN_BLOCK
    per = max(blk, (pair_combine._MAX_ROUTES // topk) // blk * blk)
    padded = -(-num_tokens // blk) * blk
    return min(per, padded), padded


def _nonep_pair_combine_ok(
    gmm2_res: jax.Array, topk: int, topk_weights_flat: jax.Array
) -> bool:
    """Whether `_nonep_pair_combine` takes a step v3 would combine."""
    num_tokens = topk_weights_flat.shape[0] // topk
    per, _ = _nonep_pair_tokens(num_tokens, topk)
    return pair_combine.supported(
        per,
        gmm2_res.shape[0],
        gmm2_res.shape[1],
        topk,
        gmm2_res.dtype,
        topk_weights_flat.dtype,
    )


def _nonep_pair_combine(
    gmm2_res: jax.Array,
    group_sizes: jax.Array,
    revert: jax.Array,
    topk_weights_flat: jax.Array,
    valid_mask_flat: jax.Array,
    *,
    num_tokens: int,
    topk: int,
) -> jax.Array:
    """TPU_MOE_NONEP_ROWS "combine": ragged_gather_reduce_v3's result on the
    TensorCore. v3 sums a token's valid routes into an f32 zero in route
    order, each term the exact f32 product of a bf16 row and a bf16 weight,
    and rounds once to bf16. pair_combine adds, per route in the same order,
    an MXU product with one nonzero term (that same exact product) and zeros,
    so every partial sum is the same; invalid routes add zeros (the sum is
    never -0). Tokens are padded to its 64-token blocks with invalid routes
    and run in pieces under its route cap (the last one shorter); each
    token's sum is its own."""
    per, padded = _nonep_pair_tokens(num_tokens, topk)
    gmm2_res = _zero_pair_edges(gmm2_res, group_sizes)
    pad = (padded - num_tokens) * topk
    if pad:
        revert = jnp.pad(revert, (0, pad))
        topk_weights_flat = jnp.pad(topk_weights_flat, (0, pad))
        valid_mask_flat = jnp.pad(valid_mask_flat, (0, pad))
    out = []
    for start in range(0, padded, per):
        routes = slice(start * topk, min(start + per, padded) * topk)
        out.append(
            pair_combine.pair_combine(
                gmm2_res,
                revert[routes],
                topk_weights_flat[routes],
                valid_mask_flat[routes],
                topk=topk,
            )
        )
    out = out[0] if len(out) == 1 else jnp.concatenate(out)
    return out[:num_tokens] if pad else out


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


def _e4m3_rows_apply(
    num_tokens: int,
    topk: int,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array | None,
    w1_bias: jax.Array | None,
    w2_bias: jax.Array | None,
    *,
    activation: str,
    use_ep: bool,
    use_sparse_core: bool,
    onehot_moe_permute_threshold: int,
    rhs_quant_dtype: jnp.dtype | None,
    dual_layout: bool,
) -> bool:
    """Whether `fused_moe_func` keeps e4m3 rows (``hidden_scale``) e4m3 through
    the SparseCore ragged permute into gate_up: the step takes that permute
    (none of the dense or one-hot kernels before it), and gate_up is the
    native fp4 `gmm_v2_mlp` whose every bucket runs fp8 x fp8."""
    return (
        num_tokens
        > max(
            _DENSE_EXPERT_THRESHOLD,
            _DENSE_FP4_MAX_TOKENS,
            _DENSE_FP4_SPARSE_MAX_TOKENS,
            _DUAL_LAYOUT_MAX_TOKENS if dual_layout else 0,
        )
        and use_ep
        and use_sparse_core
        and num_tokens * topk > onehot_moe_permute_threshold
        and _fp4_mlp(w1, w2, w1_bias, w2_bias, rhs_quant_dtype)
        and lhs_scale_supported(
            num_tokens * topk,
            w1,
            w1_scale,
            w1.shape[0],
            fuse_act=activation,
        )
    )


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
    reduce_scatter: "combine_rs.RowScatter | None" = None,
) -> bool:
    """Whether moe_gmm combines on the TensorCore (its EP branch with
    TPU_MOE_TC_COMBINE) with room for the shared expert's resident weight;
    with ``reduce_scatter``, in the fused combine reduce-scatter kernel."""
    if reduce_scatter is not None:
        fits = combine_rs.supported(
            num_tokens,
            hidden,
            topk,
            local_num_experts,
            dtype,
            shared_k,
            shared_w_dtype,
            parts=reduce_scatter.parts,
        )
    else:
        fits = tc_combine_mod.supported_shared(
            num_tokens, hidden, topk, local_num_experts, dtype, shared_k, shared_w_dtype
        )
    return (
        use_ep
        and use_sparse_core
        and num_tokens * topk > onehot_moe_permute_threshold
        and envs.TPU_MOE_TC_COMBINE
        and fits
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
        "shared_routed_scale",
        "native_experts",
        "reduce_scatter",
        "row_pieces",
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
    reduce_scatter: "combine_rs.RowScatter | None" = None,
    rs_rank: jax.Array | None = None,
    hidden_scale: jax.Array | None = None,
    fold_plan: tuple[jax.Array, ...] | None = None,
    row_pieces: tuple[int, int] | None = None,
) -> jax.Array:
    """Run MoE with precomputed expert ids and weights.

    With ``hidden_scale`` (f32 [T, 1]), ``hidden_states`` are e4m3 rows
    standing for ``bf16(hidden_states * hidden_scale)`` and the result is
    bf16. Where `_e4m3_rows_apply` holds, the SparseCore permute moves the
    e4m3 rows and gate_up contracts them with their scales as they are (its
    fp8 x fp8 buckets would requantize the bf16 rows per row); every other
    path takes the bf16 rows. The e4m3 rows may come as int32 words
    [T, H / 4] (`ragged_gather_v2`'s ``rows_dtype``), which the permute
    reads as they are.

    ``reduce_scatter`` (static) with ``rs_rank`` (this rank's mesh index):
    the shared-in-combine TensorCore combine runs fused with the TP row
    reduce-scatter of its output (``combine_reduce_scatter``) and the result
    is this rank's [T / 8, H] rows of the sum over ranks; a step that would
    take another path raises.

    ``row_pieces`` (static, (blocks, n)), on the shared-in-combine TensorCore
    combine: the result's rows come in n pieces, piece i holding the i-th
    part of each of the token rows' `blocks` equal blocks (an SP step's TP
    shards), each combined by its own kernel call, so a consumer of piece i
    (its reduce-scatter) can run while piece i + 1 is combined. A step that
    would take another combine raises.

    ``fold_plan``: `moe_route_plan.fold_plan`'s outputs for these ids and
    weights, made by the routing kernel (moe_route_select); a step that takes
    the route-plan fold uses it in place of its own fold_plan call, any
    other step ignores it.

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
    ``T * K > MAX_ROUTES`` gate, over the same routes, except on batches of
    at least TPU_MOE_REPLICA_SPLIT_MIN_TOKENS tokens, which it may split
    onto the replica slots: those combine every group.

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

    # Convert 3D scale [experts, blocks, N] to 4D [experts, blocks, 1, N]
    # expected by gmm_v2.
    if w1_scale is not None and w1_scale.ndim == 3:
        w1_scale = jnp.expand_dims(w1_scale, 2)
    if w2_scale is not None and w2_scale.ndim == 3:
        w2_scale = jnp.expand_dims(w2_scale, 2)

    num_tokens, hidden_size = hidden_states.shape
    rows_dtype = None
    if hidden_states.dtype == jnp.int32:
        assert hidden_scale is not None, "int32 words are e4m3 rows with scales"
        rows_dtype = jnp.float8_e4m3fn
        hidden_size *= 4
    if hidden_scale is not None and not _e4m3_rows_apply(
        num_tokens,
        topk,
        w1,
        w2,
        w1_scale,
        w1_bias,
        w2_bias,
        activation=activation,
        use_ep=use_ep,
        use_sparse_core=use_sparse_core,
        onehot_moe_permute_threshold=onehot_moe_permute_threshold,
        rhs_quant_dtype=rhs_quant_dtype,
        dual_layout=tp_experts is not None,
    ):
        if rows_dtype is not None:
            logger.warning_once(
                "MoE e4m3 row words relaid out in XLA: the step does not take "
                "the SparseCore permute into fp8 x fp8 gate_up"
            )
            hidden_states = words_to_rows(hidden_states, rows_dtype)
            rows_dtype = None
        hidden_states = (hidden_states.astype(jnp.float32) * hidden_scale).astype(
            jnp.bfloat16
        )
        hidden_scale = None
    act_dtype = jnp.bfloat16 if hidden_scale is not None else hidden_states.dtype
    shared = None
    if shared_act is not None:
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
    _, padded_hidden_size, _ = w1.shape
    packing_factor = get_packing_factor(w1.dtype, rhs_quant_dtype)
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
    if use_ep and experts_start is not None:
        local_ids = topk_ids - experts_start
        valid = (local_ids >= 0) & (local_ids < w1.shape[0])
        topk_weights = jnp.where(valid, topk_weights, jnp.zeros_like(topk_weights))
        topk_ids = jnp.where(valid, local_ids, jnp.full_like(local_ids, -1))

    if skip_padded_tokens and num_tokens * topk < _SKIP_PADDED_MIN_ROUTES:
        skip_padded_tokens = False

    # Decode services also compile large prefill buckets. Apply the token
    # threshold before kernel admission so those buckets retain routed GMM.
    if 0 < num_tokens <= _DENSE_EXPERT_THRESHOLD and can_use_dense_expert(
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
    if (
        (use_ep or _DENSE_FP4_TP_MOE)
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

    route_plan_fold = (
        _route_plan_on()
        and experts_start is not None
        and moe_route_plan.fold_supported(num_tokens, topk, w1.shape[0])
        # fold_plan pads the tokens to whole lanes; without
        # fold_partial_tiles the folded kernel takes whole-lane buckets only.
        and (_lever("fold_partial_tiles") or num_tokens % 128 == 0)
    )
    fold = (
        _stream_fold_plan(
            hidden_states, w1, w2, w1_scale, w2_scale, topk_weights,
            topk=topk, activation=activation, rhs_quant_dtype=rhs_quant_dtype,
            padded_hidden_size=padded_hidden_size,
            onehot_moe_permute_threshold=onehot_moe_permute_threshold,
            route_plan_fold=route_plan_fold,
            tc_shared=shared is not None and _tc_shared_applies(
                num_tokens, padded_hidden_size, topk, w1.shape[0],
                hidden_states.dtype, shared[0].shape[1], shared[1].dtype,
                use_ep=use_ep,
                use_sparse_core=use_sparse_core,
                onehot_moe_permute_threshold=onehot_moe_permute_threshold,
            ),
        )
        if onehot_permute and w1_bias is None and w2_bias is None
        else None
    )
    # One-hot steps never combine on the TensorCore (_tc_shared_applies), so
    # the shared expert is added after the combine, as on moe_gmm's path.
    if route_plan_fold and fold is not None:
        out = _route_plan_fold_moe(
            fold, hidden_states, w1, w1_scale, w2, w2_scale, raw_ids,
            raw_weights, experts_start, topk_ids, topk_weights,
            activation=activation, topk=topk, use_ep=use_ep,
            use_sparse_core=use_sparse_core,
            onehot_moe_permute_threshold=onehot_moe_permute_threshold,
            skip_padded_tokens=skip_padded_tokens, rhs_quant_dtype=rhs_quant_dtype,
            plan=fold_plan,
        )
        return _with_shared(out, shared)
    if (
        _route_plan_on()
        and fold is None
        and onehot_permute
        and experts_start is not None
        and w1_bias is None
        and w2_bias is None
        and _route_plan_applies(
            hidden_states, raw_weights, topk, w1.shape[0], padded_hidden_size
        )
    ):
        out = _route_plan_moe(
            hidden_states, w1, w1_scale, w1_bias, w2, w2_scale, w2_bias,
            raw_ids, raw_weights, experts_start,
            activation=activation, skip_padded_tokens=skip_padded_tokens,
            rhs_quant_dtype=rhs_quant_dtype, padded_hidden_size=padded_hidden_size,
        )
        return _with_shared(out, shared)
    if fold is None and _route_prep_applies(
        hidden_states, w1, w2, w1_bias, w2_bias, raw_weights, experts_start,
        topk=topk, onehot_permute=onehot_permute,
        skip_padded_tokens=skip_padded_tokens, rhs_quant_dtype=rhs_quant_dtype,
        padded_hidden_size=padded_hidden_size, shared=shared, use_ep=use_ep,
        use_sparse_core=use_sparse_core,
        onehot_moe_permute_threshold=onehot_moe_permute_threshold,
    ):
        # TPU_MOE_ROUTE_PREP: remap, counting sort, group sizes and both
        # one-hot matrices in one kernel (same values as the path below).
        perm, comb, group_sizes = moe_route_prep.route_prep(
            raw_ids, raw_weights, experts_start, num_groups=w1.shape[0]
        )
        x = jnp.einsum("tm,th->mh", perm, _zero_non_finite(hidden_states))
        x = moe_gmm(
            x, w1, w1_scale, None, w2, w2_scale, None, group_sizes, None,
            topk_weights.reshape(-1), topk_ids.reshape(-1) >= 0, None,
            activation=activation, num_tokens=num_tokens, topk=topk,
            use_ep=use_ep, use_sparse_core=use_sparse_core,
            onehot_moe_permute_threshold=onehot_moe_permute_threshold,
            rhs_quant_dtype=rhs_quant_dtype, combine_matrix=comb,
        )
        return _with_shared(x[:num_tokens, :hidden_size], shared)
    rows8 = row_scale = None
    if fold is None and hidden_scale is None and _nonep_e4m3_applies(
        hidden_states, w1, w2, topk=topk, use_ep=use_ep,
        rhs_quant_dtype=rhs_quant_dtype, padded_hidden_size=padded_hidden_size,
    ):
        # TPU_MOE_NONEP_ROWS "e4m3": quantize each token once, move e4m3.
        # The rows are permuted as e4m3: a uint32 word view needs a
        # [T, H // 4, 4] relayout that costs 3x the routed step (j-a22dddfb,
        # 22.3 vs 6.8 ms at T 16384).
        rows8, row_scale = quantize_rows_fp8(hidden_states)
    (
        x,
        group_sizes,
        argsort_revert_indices,
        topk_weights_flat,
        valid_mask,
        token_indices_sorted,
        *sorted_valid_count,
    ) = prepare_routed_gmm_inputs(
        rows8 if rows8 is not None else hidden_states,
        topk_ids,
        topk_weights,
        local_num_experts=w1.shape[0],
        topk=topk,
        use_ep=use_ep,
        use_sparse_core=use_sparse_core,
        onehot_moe_permute_threshold=onehot_moe_permute_threshold,
        skip_padded_tokens=skip_padded_tokens,
        with_valid_count=_VALID_COUNT_FROM_SORT,
        defer_bounded_permute=fold is not None,
        defer_dense_permute=fold is not None and _fold_dense_permute(),
        rows_dtype=rows_dtype,
        row_scale=hidden_scale if hidden_scale is not None else row_scale,
    )
    # e4m3 rows (SP hidden_scale, rows8): the permute returns (rows, scales).
    x, lhs_scale = (
        x if hidden_scale is not None or rows8 is not None else (x, None)
    )
    if fold is not None and x is not None:
        fold = None  # the bounded permute did not apply; nothing deferred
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
            rhs_quant_dtype=rhs_quant_dtype,
        )
        return _with_shared(out, shared)
    x = jnp.pad(x, ((0, 0), (0, padded_hidden_size - hidden_size)))
    combine_experts = (
        native_experts
        if native_experts is not None
        and num_tokens * topk > moe_replica_assign.MAX_ROUTES
        and not moe_replica_assign.splits(
            num_tokens, topk, _REPLICA_SPLIT_MIN_TOKENS
        )
        else None
    )
    tc_shared = shared is not None and _tc_shared_applies(
        num_tokens,
        padded_hidden_size,
        topk,
        combine_experts or w1.shape[0],
        jnp.bfloat16 if lhs_scale is not None else x.dtype,
        shared[0].shape[1],
        shared[1].dtype,
        use_ep=use_ep,
        use_sparse_core=use_sparse_core,
        onehot_moe_permute_threshold=onehot_moe_permute_threshold,
        reduce_scatter=reduce_scatter,
    ) and padded_hidden_size == hidden_size
    if (reduce_scatter is not None or row_pieces is not None) and not tc_shared:
        raise ValueError(
            "the fused combine reduce-scatter and row pieces need the "
            "shared-in-combine TensorCore combine"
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
        lhs_scale=lhs_scale,
        reduce_scatter=None if reduce_scatter is None else (rs_rank, reduce_scatter),
        row_pieces=row_pieces,
    )
    if reduce_scatter is not None:
        return x
    x = x[:num_tokens, :hidden_size]
    return x if tc_shared else _with_shared(x, shared)


def _route_plan_on() -> bool:
    """EP one-hot decode routing metadata from moe_route_plan: the route_plan
    model lever or TPU_MOE_ROUTE_PLAN_KERNEL."""
    return _lever("route_plan") or _ROUTE_PLAN_KERNEL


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
    """Whether `_route_plan_on` takes an EP one-hot step: the step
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
    moe_route_plan (route_plan lever or TPU_MOE_ROUTE_PLAN_KERNEL). Same
    values.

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
    rhs_quant_dtype, plan=None,
) -> jax.Array:
    """`_stream_fold_moe` with the folded kernel's routing metadata from
    moe_route_plan.fold_plan (`_route_plan_on`) instead of the EP remap,
    counting sort and valid count as XLA ops: the same stable sort of the
    routes by local slot, so the same values. A step with more valid rows
    than the fold keeps in VMEM runs further in-kernel windows
    (fold_windows), else takes the unfolded path, metadata included, in the
    other branch of a cond.

    ``physical_ids`` / ``routed_weights``: before the EP remap (the kernel
    remaps them); ``topk_ids`` / ``topk_weights``: after it. ``plan``: their
    fold plan, already made (fused_moe_func's ``fold_plan``)."""
    from vllm_torchtpu.kernels.megablox import gmm_decode_stream

    chunk, slots, rcap = fold
    num_tokens = hidden_states.shape[0]
    windows = _lever("fold_windows")
    if plan is None:
        plan = moe_route_plan.fold_plan(
            physical_ids,
            routed_weights,
            experts_start,
            num_experts=w1.shape[0],
            skip_padded=skip_padded_tokens,
        )
    group_sizes, revert_t, weights, valid_count = plan

    def folded():
        return gmm_decode_stream.gmm_decode_stream_fold(
            hidden_states, revert_t, weights, valid_count, w1, w2, group_sizes,
            w1_scale, w2_scale, jnp.array([0], dtype=jnp.int32),
            fuse_act=activation, chunk_rows=chunk, slots=slots, rcap=rcap,
            overlap=_fold_overlap(num_tokens), windows=windows,
            compact=_fold_compact(num_tokens),
            partial_tiles=_lever("fold_partial_tiles"),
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

    if windows or rcap >= num_tokens * topk:
        return folded()
    return jax.lax.cond(valid_count[0] <= rcap, folded, unfolded)


def route_plan_fold_tokens(num_tokens: int, topk: int, local_num_experts: int) -> bool:
    """Whether an EP decode step of ``num_tokens`` may take the route-plan
    fold (fused_moe_func's ``fold_plan`` is then worth making): the static
    gates of that path that do not depend on the step's tensors. A step it
    admits can still take another path, which ignores the plan."""
    return (
        _route_plan_on()
        and moe_route_plan.fold_supported(num_tokens, topk, local_num_experts)
        and (_lever("fold_partial_tiles") or num_tokens % 128 == 0)
        and _fold_spec() is not None
        and (
            _FOLD_MIN_TOKENS <= num_tokens <= _fold_max_tokens()
            or num_tokens <= _fold_small_max_tokens()
        )
    )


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
# fold_partial_tiles: decode buckets the fold serves, from _FOLD_MIN_TOKENS
# (smaller buckets keep the unfolded path), and off whole 128-token tiles
# only up to _FOLD_UNTILED_MAX_TOKENS (one TensorCore, 18 local experts:
# faster at T=192..352, slower at 448 and 480 while overflow took a cond);
# fold_untiled_all lifts that cap (with fold_windows, T=448/480 fold faster).
_FOLD_MIN_TOKENS = 128
_FOLD_UNTILED_MAX_TOKENS = 384
# fold_dense_permute: smallest bucket. Below it the dense permute and combine
# the fold removes cost less than the in-kernel gather and combine it adds
# (tpu7x, MiniMax M3 EP8, fold vs unfolded per call: +1.1 us at T=32, +0.8 at
# T=48, +6.0 at T=64, -2.1 at T=96, -11.5 at T=192).
_FOLD_DENSE_MIN_TOKENS = 96


def _fold_max_tokens() -> int:
    return max(_FOLD_MAX_TOKENS, envs.TPU_MOE_DECODE_STREAM_FOLD_MAX_TOKENS)


def _fold_small_max_tokens() -> int:
    """Buckets below _FOLD_MIN_TOKENS the route-plan fold serves too
    (fold_small_buckets lever with fold_partial_tiles: up to
    TPU_MOE_DECODE_STREAM_FOLD_SMALL_MAX_TOKENS; 0 = none)."""
    if not (_lever("fold_small_buckets") and _lever("fold_partial_tiles")):
        return 0
    return min(envs.TPU_MOE_DECODE_STREAM_FOLD_SMALL_MAX_TOKENS, _FOLD_MIN_TOKENS - 1)


def _large_fold_rcap() -> int:
    return envs.TPU_MOE_DECODE_STREAM_FOLD_LARGE_RCAP


def _stream_fold_plan(
    hidden_states, w1, w2, w1_scale, w2_scale, topk_weights, *, topk,
    activation, rhs_quant_dtype, padded_hidden_size,
    onehot_moe_permute_threshold, tc_shared, route_plan_fold=False,
) -> tuple[int, int, int] | None:
    """(chunk rows, slots, routed-row cap) when TPU_MOE_DECODE_STREAM_FOLD_COMBINE
    folds this EP one-hot step's bounded permute and combine into the streamed
    decode MLP kernel, else None. Static: the step must otherwise run the
    bounded one-hot permute, gmm_decode_stream_mlp and the bounded combine,
    or (``route_plan_fold`` with fold_partial_tiles) take
    moe_route_plan.fold_plan's metadata, whose folded kernel needs no bounded
    permute (buckets the bounded kernels do not lay out, such as T=192, then
    fold too), or (fold_dense_permute) defer the dense permute."""
    max_rcap = _fold_spec()
    if max_rcap is None:
        return None
    from vllm_torchtpu.kernels.megablox import gmm_decode_stream
    from vllm_torchtpu.kernels.megablox.gmm_v2 import _decode_stream_spec

    num_tokens, hidden_size = hidden_states.shape
    rows = num_tokens * topk
    stream = _decode_stream_spec(rows)
    partial = _lever("fold_partial_tiles")
    if partial:
        dense = _fold_dense_permute()
        min_tokens = _FOLD_DENSE_MIN_TOKENS if dense else _FOLD_MIN_TOKENS
        size_ok = (
            min_tokens <= num_tokens <= _fold_max_tokens()
            and not (
                num_tokens % 128
                and num_tokens > _FOLD_UNTILED_MAX_TOKENS
                and not _lever("fold_untiled_all")
            )
        ) or (route_plan_fold and num_tokens <= _fold_small_max_tokens())
        bounded_ok = (
            dense
            or route_plan_fold
            or _use_bounded_onehot(num_tokens, rows, hidden_states)
        )
    else:
        size_ok = num_tokens <= _fold_max_tokens()
        bounded_ok = _use_bounded_onehot(num_tokens, rows, hidden_states)
    if (
        stream is None
        or not size_ok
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
        or not bounded_ok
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
        max_rcap, pad_rows=route_plan_fold and num_tokens < _FOLD_MIN_TOKENS,
        partial_tiles=partial,
    )
    if rcap is None:
        return None
    if (num_tokens, rcap) not in _fold_logged:
        _fold_logged.add((num_tokens, rcap))
        logger.info(
            "TPU_MOE_DECODE_STREAM_FOLD_COMBINE=%s on: T=%d routed rows %d, "
            "rows in VMEM %d (%s), stream %d:%d, overlap %r, compact %d",
            envs.TPU_MOE_DECODE_STREAM_FOLD_COMBINE, num_tokens, rows, rcap,
            "all" if rcap >= rows
            else "more in further windows" if _lever("fold_windows")
            else "more take the unfolded path",
            chunk, slots,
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


# Model opt-in (`set_fold_compact`); "" leaves TPU_MOE_DECODE_STREAM_FOLD_COMPACT.
_FOLD_COMPACT = ""


def set_fold_compact(spec: str) -> None:
    """Model opt-in (call at model build): gmm_decode_stream_fold's compact
    levels per bucket, as TPU_MOE_DECODE_STREAM_FOLD_COMPACT; "" leaves the
    env var in effect."""
    global _FOLD_COMPACT
    _FOLD_COMPACT = (spec or "").strip()
    _fold_compact(0)  # parse now


def _fold_compact(num_tokens: int) -> int:
    """gmm_decode_stream_fold's compact level for this bucket from
    `set_fold_compact`, else TPU_MOE_DECODE_STREAM_FOLD_COMPACT:
    ``<lo>-<hi>[:<level>]`` entries (level 1, 2 or 3, default 2) separated by
    ``;`` or ``,``; 0 outside them."""
    raw = _FOLD_COMPACT or (envs.TPU_MOE_DECODE_STREAM_FOLD_COMPACT or "").strip()
    spans = []
    for span in filter(None, (x.strip() for x in raw.replace(",", ";").split(";"))):
        m = re.fullmatch(r"(\d+)\s*-\s*(\d+)(?:\s*:\s*([123]))?", span)
        if m is None or int(m.group(1)) > int(m.group(2)):
            raise ValueError(
                f"TPU_MOE_DECODE_STREAM_FOLD_COMPACT={raw!r}: "
                "want <lo>-<hi>[:<level 1|2|3>][;...], lo <= hi"
            )
        lo, hi = int(m.group(1)), int(m.group(2))
        if any(lo <= t_hi and t_lo <= hi for t_lo, t_hi, _ in spans):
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
) -> jax.Array:
    """The bounded permute, the streamed expert MLP and the bounded combine as
    one kernel (gmm_decode_stream_fold) when the valid routed rows fit its
    VMEM cap; above it (a 2-branch cond) the three run apart as before, or,
    with fold_windows, the kernel runs the rest in further windows."""
    from vllm_torchtpu.kernels.megablox import gmm_decode_stream

    chunk, slots, rcap = fold
    windows = _lever("fold_windows")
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
            overlap=_fold_overlap(num_tokens), windows=windows,
            compact=_fold_compact(num_tokens),
            partial_tiles=_lever("fold_partial_tiles"),
        )

    def unfolded():
        x = bounded_onehot_permute(hidden_states, argsort_revert_indices, valid_count)
        return moe_gmm(
            x, w1, w1_scale, None, w2, w2_scale, None, group_sizes,
            argsort_revert_indices, topk_weights_flat, valid_mask_flat,
            token_indices_sorted, activation=activation, num_tokens=num_tokens,
            topk=topk, use_ep=use_ep, use_sparse_core=use_sparse_core,
            onehot_moe_permute_threshold=onehot_moe_permute_threshold,
            rhs_quant_dtype=rhs_quant_dtype, valid_count=valid_count,
        )[:num_tokens]

    if windows or rcap >= num_tokens * topk:
        return folded()
    return jax.lax.cond(valid_count[0] <= rcap, folded, unfolded)


def _with_shared(routed: jax.Array, shared: tuple | None) -> jax.Array:
    if shared is None:
        return routed
    return tc_combine_mod._shared_epilogue(routed, shared)
