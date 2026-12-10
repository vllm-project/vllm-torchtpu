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

import dataclasses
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
    LHS_QUANT_BLOCK,
    calculate_tiling,
    get_packing_factor,
    gmm_mlp_v2,
    gmm_v2,
    pack_fp8_rows,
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
from vllm_torchtpu.kernels.sparse_core.ragged_gather_reduce_v3 import (
    ragged_gather_reduce as ragged_gather_reduce_v3,
)
from vllm_torchtpu.kernels.sparse_core.ragged_gather_reduce_v3 import (
    packed_gather_words,
    token_block_alignment,
)
from vllm_torchtpu.kernels.sparse_core.ragged_gather_v2 import ragged_gather_v2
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
# Above 2,048 routed rows, the inverse-permutation scatter costs more than
# the two sorts it replaces when `ragged_permute` is off (e.g. non-EP prefill).
_SINGLE_SORT_MAX_ROWS = 2048
# The non-EP path has 513 buckets (512 experts plus the sentinel), so its
# counting sort takes the next block size up.
_NONEP_COUNTING_SORT_BLOCK = 1024
# Largest gather source table measured in VMEM on v7x: a bf16[3200, 2560]
# source carries S(1) in the aa1 prefill xprof and gathers at ~4.2 ns per row;
# bf16[6400, 2560] stays in HBM and gathers at ~36 ns per row.
_NONEP_GATHER_SOURCE_BYTES = 3200 * 2560 * 2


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
    try:
        sc_info = pltpu.get_tpu_info().sparse_core
    except ValueError:
        # get_tpu_info raises for unsupported device kinds (e.g. CPU hosts).
        return 0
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


@functools.lru_cache(maxsize=None)
def tiling_with_tile_m(tile_m: int):
    """gmm_v2's default tiling with ``tile_m`` rows per m-tile (one cached
    function per value, so it is a stable static argument). A tile boundary
    inside an expert's rows streams that expert's weights once more, so
    larger m-tiles stream fewer weight bytes. The bucket base grows with the
    tile to keep at most four row buckets. Only the m-tiling changes: every
    row is computed exactly as before."""

    def tiling(dims, lhs_cfgs, rhs_cfgs, vmem_limit_bytes, fuse_act=None):
        t = calculate_tiling(dims, lhs_cfgs, rhs_cfgs, vmem_limit_bytes, fuse_act)
        tm = min(tile_m, align_to_multiple(dims.size_m, t.bucket_base))
        if tm == t.tile_m or tm % t.bucket_base:
            return t
        return dataclasses.replace(
            t, tile_m=tm, bucket_base=max(t.bucket_base, tm // 4)
        )

    return tiling


@functools.lru_cache(maxsize=None)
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
        if not bucket or bucket >= t.bucket_base or t.tile_m % bucket:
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
    lhs_packed_dtype=None,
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
        **({"tile_info": tiling_with_bucket(tile_m, bucket)} if bucket
           else {"tile_info": tiling_with_tile_m(tile_m)} if tile_m else {}),
        **({"hoist_lhs_quant": True} if hoist_lhs_quant else {}),
        **({"rhs_split": rhs_split} if rhs_split > 1 else {}),
        **({"experts_per_visit": experts_per_visit} if experts_per_visit > 1 else {}),
        **({"pack_out": True} if pack_out else {}),
        **({"lhs_packed_dtype": lhs_packed_dtype} if lhs_packed_dtype is not None else {}),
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
    lhs_packed_dtype=None,
    out_buffer=None,
    out_row_offset=None,
    chunk_epilogue=None,
    window_rows=None,
):
    """Both non-EP GMMs as one fused expert-MLP kernel (gmm_v2.gmm_mlp_v2,
    TPU_MOE_NONEP_FUSED_MLP): bit-identical to gmm_wrapper(gmm_wrapper(x, w1,
    fuse_act), w2) with the same tiling. Raises ValueError where the two GMMs'
    tilings cannot share one pipeline (the caller falls back).
    chunk_epilogue: gmm_mlp_v2's (0 to 3); None reads
    TPU_MOE_NONEP_GMM_CHUNK_EPILOGUE. window_rows: gmm_mlp_v2's; None reads
    TPU_MOE_NONEP_GMM_WINDOW_ROWS."""
    if chunk_epilogue is None:
        chunk_epilogue = envs.TPU_MOE_NONEP_GMM_CHUNK_EPILOGUE
    if window_rows is None:
        window_rows = int(envs.TPU_MOE_NONEP_GMM_WINDOW_ROWS)
    if int(chunk_epilogue):
        logger.info_once(
            "Fused expert MLP chunk epilogue mode %s.", chunk_epilogue, scope="process"
        )
    tile_info = (
        tiling_with_bucket(tile_m, bucket) if bucket
        else tiling_with_tile_m(tile_m) if tile_m else None
    )
    return gmm_mlp_v2(
        x, w1, w2, group_sizes, w1_scale, w2_scale,
        fuse_act=fuse_act,
        tile_info1=tile_info,
        tile_info2=tile_info,
        rhs_quant_dtype=rhs_quant_dtype,
        pack_out=pack_out,
        experts_per_visit=experts_per_visit,
        **({"lhs_packed_dtype": lhs_packed_dtype} if lhs_packed_dtype is not None else {}),
        **({"out_buffer": out_buffer, "out_row_offset": out_row_offset} if out_buffer is not None else {}),
        **({"chunk_epilogue": int(chunk_epilogue)} if int(chunk_epilogue) else {}),
        **({"window_rows": int(window_rows)} if int(window_rows) else {}),
    )


# Row alignment of each dispatch chunk's output rows (the activation dtype's
# sublane block): a chunk never shares a sublane group with the next one.
_CHUNK_ROW_ALIGN = 16


def nonep_chunked_mlp(src, token_indices_sorted, group_sizes, argsort_revert_indices, w1, w1_scale, w2, w2_scale, *,
                      chunks, copy_mode, mlp_kw):
    """TPU_MOE_NONEP_DISPATCH_CHUNKS: the dispatch gather and the fused expert
    MLP in `chunks` expert-range chunks, so the SparseCore gathers chunk k+1's
    rows while the TensorCore runs chunk k's GMMs.

    Chunk k covers experts [k*E/c, (k+1)*E/c). Its rows (sorted positions
    [start_k, start_k + n_k)) are gathered into their own buffer from row 0
    (the index array rolled by -start_k), and its GMM output rows land at
    R_k = sum_{j<k} align16(n_j) in one output buffer (chunk 0 a plain call,
    later chunks gmm_mlp_v2 out_buffer/out_row_offset, in place). R_k is a
    multiple of the sublane block, so no two chunks share a block: a chunk's
    last partial block writes masked zeros only into its own alignment gap,
    which no route reads. The combine's revert indices are moved by
    R_k - start_k, so every route reads the row the unchunked path would, with
    the same value: same output bits.
    Returns (gmm2 output, remapped revert indices)."""
    e = group_sizes.shape[0]
    a = _CHUNK_ROW_ALIGN
    bounds = [k * e // chunks for k in range(chunks + 1)]
    csum = jnp.cumsum(group_sizes, dtype=jnp.int32)
    zero = jnp.zeros((), jnp.int32)
    starts = [zero] + [csum[b - 1] for b in bounds[1:-1]]
    ends = starts[1:] + [csum[-1]]
    ns = [ends[k] - starts[k] for k in range(chunks)]
    pads = [(-ns[k]) % a for k in range(chunks - 1)] + [zero]
    offs, r = [], zero
    for k in range(chunks):
        offs.append(r)
        r = r + ns[k] + pads[k]
    # spare output rows for the alignment gaps, whatever the kernel's row blocking
    idx = jnp.pad(token_indices_sorted, (0, a * chunks))
    experts = jnp.arange(e, dtype=jnp.int32)
    out = None
    for k in range(chunks):
        x_k = ragged_gather_v2(
            src, jnp.roll(idx, -starts[k]), jnp.array([0], jnp.int32), ns[k][None],
            trim_rows=False, copy_mode=copy_mode,
        )
        in_chunk = (experts >= bounds[k]) & (experts < bounds[k + 1])
        sizes_k = jnp.where(in_chunk, group_sizes, 0)
        if out is None:
            out = mlp_wrapper(x_k, w1, w1_scale, w2, w2_scale, sizes_k, **mlp_kw)
        else:
            out = mlp_wrapper(x_k, w1, w1_scale, w2, w2_scale, sizes_k, out_buffer=out, out_row_offset=offs[k],
                              **mlp_kw)
    chunk_of = jnp.searchsorted(jnp.stack(starts[1:]), argsort_revert_indices, side="right")
    delta = jnp.stack([offs[k] - starts[k] for k in range(chunks)])
    return out, (argsort_revert_indices + delta[chunk_of]).astype(argsort_revert_indices.dtype)


def nonep_fp8_dispatch_ok(
    hidden_states, w1, w1_scale, w1_bias, w2_bias, *, activation, use_ep, use_sparse_core,
    rhs_quant_dtype, padded_hidden_size,
) -> bool:
    """Whether the packed fp8 dispatch (TPU_MOE_NONEP_GATHER=sc_fp8 on the
    non-EP path, TPU_MOE_EP_GATHER=sc_fp8 on the EP path) can serve this call:
    the SparseCore path with fp8 E4M3 weights carrying scales (so gmm_v2
    quantizes its lhs to fp8 per LHS_QUANT_BLOCK columns), bf16 activations
    whose width needs no padding, and no biases. Otherwise the caller uses
    sc_padded (the same routed rows, bf16). use_ep is accepted for the
    caller's convenience; the conditions are the same on both paths."""
    del use_ep
    return (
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
        and pltpu.get_tpu_info().fp8_ops_per_second > 0
    )


def log_nonep_fp8_choice(applied: bool) -> None:
    """Log the TPU_MOE_NONEP_GATHER=sc_fp8 outcome once per process.

    scope="process", not vLLM's default "local": "local" prints only on each
    host's local rank 0, so on a one-host PP8 prefill only PP0 showed the line
    and PP1-PP7 could not be checked (Q38 FR9 arm A read). Every worker
    decides sc_fp8 for its own stage, so every worker reports it."""
    if applied:
        logger.info_once("MoE dispatch gathers packed fp8 rows (sc_fp8).", scope="process")
    else:
        logger.info_once(
            "MoE sc_fp8 dispatch not applicable here; sc_padded.", scope="process"
        )


# Rows per block of the rank contraction: the triangular matmul is B x B, so this
# trades that against the number of blocks.
_COUNTING_SORT_BLOCK = 512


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
    counts = hist.sum(axis=0)
    base = (jnp.cumsum(hist, axis=0) - hist) + (jnp.cumsum(counts) - counts)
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
    """Whether `_packed_sorts_permutation` can pack this routing into int32:
    (key, flat position) in 31 bits, and (position, rank) in 32."""
    flat_bits = max(1, (num_routes - 1).bit_length())
    key_bits = max(1, (num_keys - 1).bit_length())
    return key_bits + flat_bits <= 31 and 2 * flat_bits <= 32


def _packed_sorts_permutation(
    sort_keys: jax.Array, topk: int, num_keys: int, sizes_from_keys: bool = True
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array | None]:
    """The routing permutation from two single-operand packed sorts and no scatter
    (TPU_MOE_EP_PACKED_SORTS on EP path D, TPU_MOE_NONEP_PERMUTE=packed).

    Returns (sorted_indices, revert, token_indices_sorted, group_sizes), the same
    integer arrays as the three-sort path (argsort, argsort of it, packed token
    sort) and its one-hot group-size reduce:
    - (key << flat_bits | position) is unique per route, so one unstable sort
      orders routes exactly as the stable argsort of the keys;
    - flat position p belongs to token p // topk, and within one key the
      positions ascend, so the token ids ascend as in the packed token sort;
    - sorted_indices is a permutation, so sorting (sorted_indices[r] << flat_bits
      | r) returns, at index p, the rank r with sorted_indices[r] == p: the
      inverse, without the TensorCore scatter that loses to two sorts above
      2,048 routes (_SINGLE_SORT_MAX_ROWS). When 2 * flat_bits == 32 the high
      part is offset by 2^(flat_bits - 1) to stay in signed int32 order;
    - the group sizes are the bucket bounds of the sorted keys (keys
      num_keys - 1 = the sentinel of invalid routes sort last); with
      sizes_from_keys=False they are None and the caller keeps its one-hot reduce
      (which, unlike the bounds, does not wait for the sort).
    The caller checks packed_sorts_fit first.
    """
    m = sort_keys.shape[0]
    flat_bits = max(1, (m - 1).bit_length())
    mask = (1 << flat_bits) - 1
    pos = jnp.arange(m, dtype=jnp.int32)
    packed = jax.lax.sort(
        jnp.left_shift(sort_keys.astype(jnp.int32), flat_bits) | pos, is_stable=False
    )
    sorted_indices = jnp.bitwise_and(packed, mask)
    sorted_keys = jnp.right_shift(packed, flat_bits)
    high = sorted_indices
    if 2 * flat_bits == 32:
        high = high - (1 << (flat_bits - 1))
    inverse = jax.lax.sort(jnp.left_shift(high, flat_bits) | pos, is_stable=False)
    revert = jnp.bitwise_and(inverse, mask)
    group_sizes = None
    if sizes_from_keys:
        bounds = jnp.searchsorted(
            sorted_keys, jnp.arange(num_keys, dtype=jnp.int32), side="left"
        ).astype(jnp.int32)
        group_sizes = bounds[1:] - bounds[:-1]
    return sorted_indices, revert, sorted_indices // topk, group_sizes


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
    nonep_permute: str = "sorts",
    nonep_gather: str = "xla",
    nonep_gather_cols: int = 0,
    nonep_gather_chunk: int = 16384,
    ep_counting_sort: bool = True,
    ep_gather: str = "sc",
    ep_packed_sorts: str = "",
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Prepare the local-only routing layout using already-local expert ids.

    ``ep_packed_sorts`` (``TPU_MOE_EP_PACKED_SORTS``: "on" or "onehot") on EP
    path D, and ``nonep_permute="packed"`` / ``"packed_onehot"`` on the non-EP
    path above the single-sort cap, build the permutation with
    `_packed_sorts_permutation` (two packed sorts) where it fits int32, with the
    group sizes from the sorted keys or ("onehot") from the served one-hot
    reduce; the same arrays.

    ``ep_counting_sort=False`` (``TPU_MOE_EP_ARGSORT_PERMUTE``) builds the EP
    SparseCore path's positions and group sizes with argsort instead of the
    counting sort, keeping the SparseCore gather: the counting sort's rank
    matmul returns wrong positions at some route counts on TPU (q38 G2M-2).

    ``nonep_permute`` and ``nonep_gather`` select how the non-EP path above the
    single-sort row cap builds its permutation and gathers the routed rows
    (``TPU_MOE_NONEP_PERMUTE``, ``TPU_MOE_NONEP_GATHER``). Every choice gives
    bitwise the same outputs.

    For non-EP runs `topk_indices_local` is always non-negative, so the
    valid-mask path computed below is a no-op (jnp.where on an all-True
    mask). For EP, the caller applies the expert-map remap upstream
    (inside this JIT) and marks non-local entries with a negative id which
    the mask filters out. Always running the masked branch keeps a single
    code path.
    """
    num_tokens_local = hidden_states_local.shape[0]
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
    # gives the positions and `group_sizes` without a second comparison sort.
    # Ragged permute only: under the one-hot permute these positions break MTP.
    ragged_permute = (
        use_ep
        and use_sparse_core
        and token_indices_flat.shape[0] > onehot_moe_permute_threshold
    )
    argsort_revert_indices, bucket_counts = (
        _counting_sort_positions(sort_keys, local_num_experts + 1)
        if ragged_permute and ep_counting_sort
        else (None, None)
    )
    token_bits = max(1, (num_tokens_local - 1).bit_length())
    packable = (local_num_experts + 1).bit_length() + token_bits < 31
    flat_bits = max(1, (token_indices_flat.shape[0] - 1).bit_length())
    single_sort = (
        _SINGLE_SORT
        and not ragged_permute
        and token_indices_flat.shape[0] <= _SINGLE_SORT_MAX_ROWS
        and (local_num_experts + 1).bit_length() + flat_bits < 31
    )
    # TPU_MOE_EP_PACKED_SORTS (EP path D) / TPU_MOE_NONEP_PERMUTE=packed: two
    # packed sorts and the group sizes from the sorted keys; the same arrays.
    if ep_packed_sorts not in ("", "on", "onehot"):
        raise ValueError(f"ep_packed_sorts must be '', 'on' or 'onehot', got {ep_packed_sorts!r}")
    packed_mode = (
        ep_packed_sorts
        if ragged_permute and not ep_counting_sort
        else {"packed": "on", "packed_onehot": "onehot"}.get(nonep_permute, "")
        if not use_ep and not ragged_permute and not single_sort
        else ""
    )
    packed_perm = (
        _packed_sorts_permutation(
            sort_keys, topk, local_num_experts + 1, sizes_from_keys=packed_mode == "on"
        )
        if packed_mode and packed_sorts_fit(token_indices_flat.shape[0], local_num_experts + 1)
        else None
    )
    sorted_indices = (
        jnp.argsort(sort_keys)
        if packed_perm is None
        and not single_sort
        and (argsort_revert_indices is None or not packable)
        else None
    )
    token_indices_sorted: jax.Array | None = None
    sorted_key_counts: jax.Array | None = None
    # The whole-expert path above the single-sort cap: one argsort for the
    # forward permutation, then either a second argsort (its inverse) and a
    # packed sort (the token ids), or the token ids by division, or the
    # inverse and the group sizes from the counting sort.
    if (
        packed_perm is None
        and not use_ep
        and not ragged_permute
        and not single_sort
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

    if packed_perm is not None:
        logger.info_once("MoE permutation runs as two packed sorts.")
        sorted_indices, argsort_revert_indices, token_indices_sorted, group_sizes_local = (
            packed_perm
        )
        if group_sizes_local is None:
            topk_indices_for_count = jnp.where(valid_mask, topk_indices_flat, 0)
            group_sizes_local = jax.nn.one_hot(
                topk_indices_for_count, local_num_experts, dtype=jnp.int32
            ) * valid_mask[:, None].astype(jnp.int32)
            group_sizes_local = group_sizes_local.sum(axis=0)
    elif argsort_revert_indices is not None:
        group_sizes_local = bucket_counts[:local_num_experts]
    else:
        if single_sort:
            logger.info_once("MoE permutation runs as one packed sort.")
            sorted_indices, argsort_revert_indices, token_indices_sorted = (
                _single_sort_permutation(sort_keys, topk, flat_bits)
            )
        else:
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
            # Use one-hot matmul for permutation, which can be faster
            # for small batch size
            onehot = jax.nn.one_hot(
                token_indices_sorted, num_tokens_local, dtype=hidden_states_local.dtype
            )
            x = onehot @ hidden_states_local
        else:
            # Match uLLM/reference EP routing: materialize the valid local
            # expert prefix through SparseCore ragged_gather. Invalid
            # non-local rows are sorted after the valid prefix.
            valid_count = group_sizes_local.sum(dtype=jnp.int32)
            # TPU_MOE_EP_GATHER: "sc" trims the kernel's padded row blocks (a
            # copy of the whole output); "sc_padded" keeps them, as the non-EP
            # sc_padded does (the GMMs visit only the valid prefix's groups and
            # the combine reads rows by index); "sc_fp8" gathers the packed fp8
            # carrier rows DMA-only (the caller checks nonep_fp8_dispatch_ok and
            # passes lhs_packed_dtype to the GMM). Same rows read either way.
            src, gkw = hidden_states_local, {}
            if ep_gather == "sc_padded":
                gkw = dict(trim_rows=False)
            elif ep_gather == "sc_fp8":
                src, gkw = pack_fp8_rows(hidden_states_local), dict(trim_rows=False, copy_mode="dma")
            x = ragged_gather_v2(
                src,
                token_indices_sorted,
                jnp.array([0], dtype=jnp.int32),
                valid_count[None],
                **gkw,
            )
    elif not use_ep and nonep_gather == "sc_fp8":
        # The routed rows already quantized: each token row is quantized once
        # (pack_fp8_rows, gmm_v2's own lhs quantizer) into a packed f32
        # carrier of 768 words (fp8 bytes + block scales), and the SparseCore
        # gathers those rows DMA-only, 3,072 bytes per routed row instead of
        # 5,120. The GMM reads them with lhs_packed_dtype and multiplies the
        # same values and scales it would compute from the bf16 rows. Padded
        # row blocks are kept as in sc_padded. The caller checks
        # nonep_fp8_dispatch_ok first.
        x = ragged_gather_v2(
            pack_fp8_rows(hidden_states_local),
            token_indices_sorted,
            jnp.array([0], dtype=jnp.int32),
            jnp.array([token_indices_sorted.shape[0]], dtype=jnp.int32),
            trim_rows=False,
            copy_mode="dma",
        )
    elif not use_ep and nonep_gather in ("sc", "sc_padded"):
        # "sc_padded" keeps the kernel's whole row blocks (64,000 routed rows
        # come back as 65,536): the GMMs visit only rows inside expert groups
        # and the combine reads rows by index, so the extra rows are never read,
        # and the trimming copy (1.2 ms per 6,400-token stage step in screen1)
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
    elif not use_ep and nonep_gather == "none":
        # chunked dispatch (TPU_MOE_NONEP_DISPATCH_CHUNKS): moe_gmm gathers per chunk
        x = None
    elif not use_ep and nonep_gather == "xla_chunked":
        x = chunked_gather(hidden_states_local, token_indices_sorted, nonep_gather_chunk)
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


def auto_gather_cols(num_rows: int, hidden: int, itemsize: int, lanes: int = 128) -> int:
    """Widest column block for ``column_chunked_gather`` whose source table fits
    the measured VMEM size: ``hidden`` itself when the whole table fits,
    otherwise the widest multiple of ``lanes`` dividing ``hidden`` that does
    (``lanes`` at the least)."""
    if num_rows * hidden * itemsize <= _NONEP_GATHER_SOURCE_BYTES:
        return hidden
    for cols in range(hidden - lanes, lanes - 1, -lanes):
        if hidden % cols == 0 and num_rows * cols * itemsize <= _NONEP_GATHER_SOURCE_BYTES:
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
    sc_info = tpu_info.sparse_core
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
        # partition offsets must be lane-tile aligned (mb7: 320 words failed to compile)
        return False
    padded_tokens = -(-num_tokens // alignment) * alignment
    return num_tokens >= alignment and padded_tokens * 2 <= num_tokens * 3


def ep_all_valid_routes(rows, revert, weights, valid):
    """The EP combine's routes made all valid (TPU_MOE_EP_COMBINE=dense).

    Non-local routes (and skipped padded tokens) read row z = rows.shape[0] - 1
    with weight 0, and z is set to zeros when any route is invalid; then every
    destination block is all-valid, so the SparseCore combine takes its dense
    run-table path (and, with packed rows, half the gather bytes), as on the
    non-EP path. z is never a computed row while a route is invalid: the GMMs
    write only the valid-route prefix, which is then shorter than the route
    count <= rows.shape[0]. Same output bits as the valid-mask combine: each
    destination's f32 accumulator starts at +0.0 and adds its routes in route
    order; an accumulator that starts at +0.0 is never -0.0 under round-to-
    nearest, so the extra terms (0 * +0.0 = +0.0) leave every value and sign
    unchanged, and a zero row cannot carry a stale NaN into them (0 * NaN)."""
    z = rows.shape[0] - 1
    any_invalid = jnp.logical_not(jnp.all(valid))
    rows = rows.at[z].set(jnp.where(any_invalid, jnp.zeros_like(rows[z]), rows[z]))
    revert = jnp.where(valid, revert, z).astype(revert.dtype)
    weights = jnp.where(valid, weights, jnp.zeros_like(weights))
    return rows, revert, weights, jnp.ones_like(valid)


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
    nonep_lhs_packed_dtype: jnp.dtype | None = None,
    ep_gmm_stack: bool = False,
    ep_combine: str = "served",
    nonep_chunks: int = 1,
    chunk_src: jax.Array | None = None,
    chunk_copy_mode: str = "vector",
    combine_presorted: bool = False,
) -> jax.Array:
    """Run grouped GEMM for routed tokens and reduce back to tokens.

    ``nonep_chunks`` > 1 (``TPU_MOE_NONEP_DISPATCH_CHUNKS``): ``x`` is None and
    the routed rows are gathered from ``chunk_src`` per expert-range chunk
    (nonep_chunked_mlp), overlapping each chunk's gather with the previous
    chunk's fused GMMs. Needs the fused expert MLP; same output bits.
    ``combine_presorted`` (``TPU_MOE_COMBINE_PRESORTED``): the SparseCore
    combine skips its per-block partition sort where the valid routes already
    form a prefix: statically under ``ep_combine="dense"`` (all routes valid),
    by a runtime check on the non-EP path. Same output bits.

    ``ep_gmm_stack`` (``TPU_MOE_EP_GMM_STACK``): the non-EP GMM knobs (experts
    per visit, gmm2's experts per visit, row bucket, fused expert MLP) apply on
    the EP path too. EP keeps group offset 0 and every local group, which is
    what they need; the combine stays the EP combine. Same output bits.
    ``ep_combine="dense"`` (``TPU_MOE_EP_COMBINE``): the EP combine runs the
    non-EP SparseCore combine (packed with TPU_MOE_NONEP_COMBINE_PACKED) on
    all-valid routes (ep_all_valid_routes). Same output bits.

    ``nonep_lhs_packed_dtype`` set: ``x`` is the packed fp8 carrier of routed
    rows of that dtype (``TPU_MOE_NONEP_GATHER=sc_fp8``); gmm1 reads it as is.

    ``nonep_combine_split`` > 1 (``TPU_MOE_NONEP_COMBINE_SPLIT``) runs the
    second GMM and the SparseCore combine per block of output columns, so each
    block's combine can run on the SparseCores while the TensorCore computes
    the next block. Every column is computed and reduced exactly as unsplit.

    The valid-mask gating below is a no-op for non-EP runs (mask is all
    True) and keeps the single code path uniform for both EP and non-EP.
    EP uses SparseCore ragged_gather + ragged_gather_reduce for token movement.
    """
    group_offset = jnp.array([0], dtype=jnp.int32)
    if nonep_chunks > 1 and x is None:
        # shape only (the chunks gather their own rows): the dtype and a row count for the combine checks below
        x = jax.ShapeDtypeStruct(
            (token_indices_sorted.shape[0] + _CHUNK_ROW_ALIGN * nonep_chunks, chunk_src.shape[1]), chunk_src.dtype)
    # The routed rows' activation dtype (x may be their packed fp8 carrier).
    act_dtype = x.dtype if nonep_lhs_packed_dtype is None else jnp.dtype(nonep_lhs_packed_dtype)
    # passed only when set, so the bf16 path's GMM calls are unchanged
    lpkw = {} if nonep_lhs_packed_dtype is None else {"lhs_packed_dtype": nonep_lhs_packed_dtype}
    # m-tile override of the non-EP GMMs (TPU_MOE_NONEP_GMM_TILE_M); 0 = default.
    tile_m = 0 if use_ep else nonep_gmm_tile_m
    hoist = nonep_gmm_hoist_quant and not use_ep
    # gmm2's weight tile as this many concurrent column-part DMAs (non-EP).
    rhs_split = 1 if use_ep else nonep_gmm2_rhs_split
    # The GMM stack knobs below apply on the non-EP path, and on the EP path
    # with ep_gmm_stack (TPU_MOE_EP_GMM_STACK).
    stack = not use_ep or ep_gmm_stack
    # Consecutive experts per gmm_v2 pipeline step in both GMMs (all groups
    # local, no group offset).
    epv = nonep_gmm_experts_per_visit if stack else 1
    # gmm2's own experts per step (TPU_MOE_NONEP_GMM2_EXPERTS_PER_VISIT); 0 =
    # gmm1's. gmm2's per-expert weight block is half gmm1's, so it streams
    # slower; more experts per step give it larger blocks.
    epv2 = epv if not stack or not nonep_gmm2_experts_per_visit else nonep_gmm2_experts_per_visit
    # Finer row buckets for both GMMs (TPU_MOE_NONEP_GMM_BUCKET); 0 = default.
    bucket = nonep_gmm_bucket if stack else 0

    # TPU_MOE_NONEP_FUSED_MLP: both GMMs in one kernel (one weight step of w1 +
    # w2 per expert visit), bit-identical to the two calls below.
    fused_mlp = (
        nonep_fused_mlp
        and stack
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
    )
    if nonep_chunks > 1 and not fused_mlp:
        # chunked dispatch needs the fused expert MLP: gather every routed row now
        x = ragged_gather_v2(chunk_src, token_indices_sorted, jnp.array([0], jnp.int32),
                             jnp.array([token_indices_sorted.shape[0]], jnp.int32), trim_rows=False,
                             copy_mode=chunk_copy_mode)
        nonep_chunks = 1
    if fused_mlp:
        # shapes only; gmm2 below runs both GMMs from x
        gmm1_res = jax.ShapeDtypeStruct((x.shape[0], w2.shape[1]), act_dtype)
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
            **lpkw,
        )
        packing_factor = get_packing_factor(w2.dtype, rhs_quant_dtype)
        gmm1_res = gmm1_res[:, : w2.shape[1] * packing_factor]

    topk_weights = topk_weights_flat.reshape((num_tokens, topk))
    valid_mask = valid_mask_flat.reshape((num_tokens, topk))

    # TPU_MOE_EP_COMBINE=dense: the EP combine on all-valid routes, through the
    # non-EP combine selection below (above the one-hot cutoff only).
    ep_dense = (
        use_ep
        and ep_combine == "dense"
        and use_sparse_core
        and argsort_revert_indices.size > onehot_moe_permute_threshold
    )
    # TPU_MOE_COMBINE_PRESORTED: a runtime prefix check selects the identity or
    # the partition sort; after ep_all_valid_routes (below) every route is
    # valid, so the identity holds by construction ("static").
    pkw = {"presorted": "check"} if combine_presorted else {}
    combine_kw = dict(
        use_sparse_core=use_sparse_core,
        use_ep=use_ep and not ep_dense,
        topk=topk,
        num_routes=argsort_revert_indices.size,
        onehot_moe_permute_threshold=onehot_moe_permute_threshold,
        num_tokens=num_tokens,
    )
    size_n = w2.shape[-1]
    split_width = size_n // nonep_combine_split if nonep_combine_split > 1 else 0
    if (
        split_width
        and size_n % nonep_combine_split == 0
        and w2_bias is None
        and get_packing_factor(w2.dtype, rhs_quant_dtype) == 1
        and _local_ragged_combine_eligible(
            gmm1_res.shape[0], split_width, act_dtype, **combine_kw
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
                preferred_element_type=act_dtype,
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
                    **pkw,
                ).astype(act_dtype)
            )
        return jnp.concatenate(blocks, axis=1)

    # TPU_MOE_NONEP_COMBINE_PACKED: gmm2 stores each row's bf16 column pairs
    # (j, j + hidden / 2) as whole 32-bit words (gmm_v2 pack_out) and the
    # SparseCore combine gathers single rows instead of row pairs: half the
    # gather bytes, the same values and sums.
    packed = (
        nonep_combine_packed
        and (not use_ep or ep_dense)
        and w2_bias is None
        and rhs_split == 1
        and act_dtype == jnp.bfloat16
        and get_packing_factor(w2.dtype, rhs_quant_dtype) == 1
        and (size_n // 2) % 128 == 0
        and _local_ragged_combine_eligible(
            gmm1_res.shape[0], size_n, act_dtype, packed=True, **combine_kw
        )
    )
    gmm2_res = None
    if fused_mlp and nonep_chunks > 1:
        try:
            gmm2_res, argsort_revert_indices = nonep_chunked_mlp(
                chunk_src, token_indices_sorted, group_sizes, argsort_revert_indices,
                w1, w1_scale, w2, w2_scale, chunks=nonep_chunks, copy_mode=chunk_copy_mode,
                mlp_kw=dict(fuse_act=activation, rhs_quant_dtype=rhs_quant_dtype, tile_m=tile_m, bucket=bucket,
                            experts_per_visit=epv, pack_out=packed, **lpkw))
            logger.info_once("MoE dispatch runs in %d expert-range chunks.", nonep_chunks)
        except ValueError as e:
            logger.info_once("Chunked dispatch not applicable here (%s); one chunk.", e)
            gmm2_res = None
    if gmm2_res is None and nonep_chunks > 1:
        # unchunked fallback: gather every routed row now (the chunked path's source)
        x = ragged_gather_v2(chunk_src, token_indices_sorted, jnp.array([0], jnp.int32),
                             jnp.array([token_indices_sorted.shape[0]], jnp.int32), trim_rows=False,
                             copy_mode=chunk_copy_mode)
    if fused_mlp and gmm2_res is None:
        try:
            gmm2_res = mlp_wrapper(
                x, w1, w1_scale, w2, w2_scale, group_sizes,
                fuse_act=activation,
                rhs_quant_dtype=rhs_quant_dtype,
                tile_m=tile_m,
                bucket=bucket,
                experts_per_visit=epv,
                pack_out=packed,
                **lpkw,
            )
            logger.info_once("MoE expert GMMs run as one fused expert-MLP kernel.")
        except ValueError as e:
            # e.g. small batches whose two GMM tilings differ: the two-kernel path
            logger.info_once("Fused expert MLP not applicable here (%s); two GMM kernels.", e)
            gmm1_res = gmm_wrapper(
                x, w1, w1_scale, w1_bias, group_sizes, group_offset,
                zero_initialize=False, fuse_act=activation, rhs_quant_dtype=rhs_quant_dtype,
                tile_m=tile_m, hoist_lhs_quant=hoist, experts_per_visit=epv, bucket=bucket,
                **lpkw,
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
            preferred_element_type=act_dtype,
            rhs_quant_dtype=rhs_quant_dtype,
            tile_m=tile_m,
            hoist_lhs_quant=hoist,
            rhs_split=rhs_split,
            experts_per_visit=epv2,
            pack_out=packed,
            bucket=bucket,
        )
    if ep_dense and _local_ragged_combine_eligible(
        gmm2_res.shape[0], size_n, act_dtype, packed=packed, **combine_kw
    ):
        gmm2_res, argsort_revert_indices, topk_weights_flat, valid_mask_flat = (
            ep_all_valid_routes(gmm2_res, argsort_revert_indices, topk_weights_flat, valid_mask_flat)
        )
        if combine_presorted:
            pkw = {"presorted": "static"}
        logger.info_once("EP MoE combine runs on all-valid routes (dense%s).", ", packed" if packed else "")
    if packed:
        return ragged_gather_reduce_v3(
            gmm2_res,
            argsort_revert_indices,
            topk_weights_flat,
            valid_mask_flat,
            reduce_group_size=topk,
            x_packed=True,
            **pkw,
        ).astype(act_dtype)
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
            **pkw,
        ).astype(act_dtype)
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
                ).astype(act_dtype)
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
        "ep_counting_sort",
        "ep_gather",
        "ep_gmm_stack",
        "ep_combine",
        "nonep_dispatch_chunks",
        "ep_packed_sorts",
        "combine_presorted",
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
    ep_counting_sort: bool = True,
    ep_gather: str = "sc",
    ep_gmm_stack: bool = False,
    ep_combine: str = "served",
    nonep_dispatch_chunks: int = 1,
    ep_packed_sorts: str = "",
    combine_presorted: bool = False,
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

    # Pin topk_weights to hidden_states.dtype so the EP mask, GMM
    # reduce, and `where` propagate in BF16 — some custom_routing_fn
    # callers return FP32 weights and would otherwise promote downstream.
    topk_weights = topk_weights.astype(hidden_states.dtype)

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
        return dense_expert_moe(
            hidden_states, w1, w2, w1_scale, w2_scale, topk_weights, topk_ids
        )

    # TPU_MOE_NONEP_GATHER=sc_fp8 where it applies; elsewhere sc_padded, which
    # gathers the same routed rows in bf16.
    lhs_packed_dtype = None
    # On the EP path the SparseCore gather runs only above the one-hot permute
    # threshold (below it the routed rows come from a matmul, in bf16).
    ep_fp8 = (
        use_ep and ep_gather == "sc_fp8" and num_tokens * topk > onehot_moe_permute_threshold
    )
    if use_ep and ep_gather == "sc_fp8" and not ep_fp8:
        ep_gather = "sc_padded"
    if (nonep_gather == "sc_fp8" and not use_ep) or ep_fp8:
        if nonep_fp8_dispatch_ok(
            hidden_states, w1, w1_scale, w1_bias, w2_bias, activation=activation,
            use_ep=use_ep, use_sparse_core=use_sparse_core,
            rhs_quant_dtype=rhs_quant_dtype, padded_hidden_size=padded_hidden_size,
        ):
            lhs_packed_dtype = hidden_states.dtype
            log_nonep_fp8_choice(True)
        else:
            nonep_gather = "sc_padded" if nonep_gather == "sc_fp8" else nonep_gather
            ep_gather = "sc_padded" if ep_gather == "sc_fp8" else ep_gather
            log_nonep_fp8_choice(False)

    # TPU_MOE_NONEP_DISPATCH_CHUNKS: the non-EP SparseCore gather (sc_padded or
    # sc_fp8) and the fused expert MLP per expert-range chunk (moe_gmm).
    chunks = (
        nonep_dispatch_chunks
        if nonep_dispatch_chunks in (2, 4)
        and not use_ep
        and use_sparse_core
        and nonep_gather in ("sc_padded", "sc_fp8")
        and w1.shape[0] % (2 * nonep_dispatch_chunks) == 0
        and hidden_states.shape[1] == padded_hidden_size
        else 1
    )
    chunk_src = chunk_copy_mode = None
    if chunks > 1:
        chunk_src = pack_fp8_rows(hidden_states) if lhs_packed_dtype is not None else hidden_states
        chunk_copy_mode = "dma" if lhs_packed_dtype is not None else "vector"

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
        nonep_permute=nonep_permute,
        nonep_gather="none" if chunks > 1 else nonep_gather,
        nonep_gather_cols=nonep_gather_cols,
        nonep_gather_chunk=nonep_gather_chunk,
        ep_counting_sort=ep_counting_sort,
        ep_gather=ep_gather,
        ep_packed_sorts=ep_packed_sorts,
    )
    if lhs_packed_dtype is None and x is not None:
        x = jnp.pad(x, ((0, 0), (0, padded_hidden_size - hidden_size)))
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
        nonep_lhs_packed_dtype=lhs_packed_dtype,
        ep_gmm_stack=ep_gmm_stack,
        ep_combine=ep_combine,
        **({"nonep_chunks": chunks, "chunk_src": chunk_src, "chunk_copy_mode": chunk_copy_mode} if chunks > 1 else {}),
        combine_presorted=combine_presorted,
    )
    return x[:num_tokens, :hidden_size]
