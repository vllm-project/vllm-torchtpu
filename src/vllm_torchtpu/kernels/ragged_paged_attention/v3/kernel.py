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
"""TPU-Friendly Ragged Paged Attention kernel.

This kernel offers a highly optimized implementation of ragged paged attention,
specifically designed for TPU and compatible with a wide range of model
specifications. It supports mixed prefill and decoding, enhancing throughput
during inference.
"""

import dataclasses
import functools
import itertools
import math
from collections.abc import Callable, Sequence
from enum import Enum
from typing import Any, NamedTuple, cast

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.ragged_paged_attention.v3.util import (
    align_to,
    cdiv,
    get_dtype_packing,
    get_tpu_version,
    next_power_of_2,
)

_NUM_SUBLANES = 8
_NUM_LANES = 128
_MXU_COLS = 256
_LOG2E = math.log2(math.e)

_TPV_MIN_TPU_VERSION = 6
_TPV_V7_VERSION = 7
_TPV_SUPPORTED_HEAD_DIMS = frozenset((128, 256))
_TPV_SUPPORTED_DTYPES = frozenset(
    (
        (jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.bfloat16)),
        (jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float8_e4m3fn)),
        (jnp.dtype(jnp.float32), jnp.dtype(jnp.float32)),
    )
)
_TPV_MIN_BKV_CSZ = 256
_TPV_MIN_BKV_CSZ_FOR_SUBTILING = 512
_TPV_MAX_SINGLE_TILE_COLS = 512
_TPV_V7_MIN_Q_COLS = 1024
_TPV_UNROLL_FACTORS = (8, 4, 2)
# Shared IMEM budget: unroll_factor * single_chunk_wave_count * (head_dim / 128)
# must not exceed 64 (8*8, 4*16, and 2*32).
_TPV_MAX_UNROLLED_WAVES_X_DIM = 64
_TPV_EPILOGUE_MAX_COLS_PACKED = 512
_TPV_EPILOGUE_MAX_COLS_UNPACKED = 256

_V7_TPV_MAX_BQ_COLS = 4096
_V7_TPV_MAX_TOTAL_Q_COLS = 8192
_V7_TPV_MAX_BQ_SZ = 512
_V7_TPV_MIN_Q_BLOCKS_FOR_BOOST = 4
_V7_TPV_BOOSTED_BKV_SZ = 4096
_V7_TPV_MIN_KV_FOR_4K_BKV = 8192
_V7_TPV_MIN_Q_FOR_4K_BKV = 1024
_V7_TPV_MAX_PAGES_PER_BKV = 32
# Reserve ~31% of VMEM (20 MiB on a 64 MiB TPU7x core, leaving a 44 MiB
# scratch budget) for compiler-internal scratch and VREG spills that
# get_vmem_estimate_bytes does not count.
_V7_TPV_VMEM_FRACTION = 0.6875

# lax.dot_general dimension numbers for 2D matmuls without explicit transposes.
_DOT_RHS_T = (((1,), (1,)), ((), ()))
_DOT_NN = (((1,), (0,)), ((), ()))


class RpaCase(Enum):
    """Represents the different cases for Ragged Paged Attention.

    - DECODE: Sequences are in decode-only mode (q_len = 1).
    - PREFILL: Sequences are in prefill-only mode (q_len > 1, static).
    - MIXED: Sequences can be a mix of prefill and decode (q_len > 1, dynamic).
    """

    DECODE = 0
    PREFILL = 1
    MIXED = 2

    @property
    def symbol(self):
        return {
            RpaCase.DECODE: "d",
            RpaCase.PREFILL: "p",
            RpaCase.MIXED: "m",
        }[self]

    def get_range(self, distribution):
        assert distribution.shape == (3,)
        if self == RpaCase.DECODE:
            return 0, distribution[0]
        elif self == RpaCase.PREFILL:
            return distribution[0], distribution[1]
        elif self == RpaCase.MIXED:
            return distribution[1], distribution[2]
        else:
            raise ValueError(f"Unsupported RPA case: {self}")


def ref_ragged_paged_attention(
    queries: jax.Array,  # [max_num_tokens, actual_num_q_heads, actual_head_dim]
    keys: jax.Array,  # [max_num_tokens, actual_num_kv_heads, actual_head_dim]
    values: jax.Array,  # [max_num_tokens, actual_num_kv_heads, actual_head_dim]
    # [total_num_pages, page_size, num_kv_heads_x2 // kv_packing, kv_packing, head_dim]
    kv_cache: jax.Array,
    kv_lens: jax.Array,  # i32[max_num_seqs]
    page_indices: jax.Array,  # i32[max_num_seqs * pages_per_seq]
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    distribution: jax.Array,  # i32[3]
    *,
    use_causal_mask: bool = True,
    skip_kv_mask: bool = False,
    skip_kv_update: bool = False,
    kv_update_only: bool = False,
    sm_scale: float = 1.0,
    sliding_window: int | None = None,
    soft_cap: float | None = None,
    out_dtype: Any = None,
    mask_value: float | None = None,
    q_scale: float | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
):
    _validate_kv_update_flags(skip_kv_update, kv_update_only)
    if out_dtype is None:
        out_dtype = jnp.float32 if queries.dtype == jnp.float32 else jnp.bfloat16

    if mask_value is None:
        # We do not set to -inf directly because (-inf) - (-inf) is nan.
        mask_value = cast(float, jnp.finfo(out_dtype).min)
    dynamic_validate_inputs(
        queries,
        keys,
        values,
        kv_cache,
        kv_lens,
        page_indices,
        cu_q_lens,
        distribution,
        use_causal_mask=use_causal_mask,
        skip_kv_mask=skip_kv_mask,
        sm_scale=sm_scale,
        sliding_window=sliding_window,
        soft_cap=soft_cap,
        out_dtype=out_dtype,
        mask_value=mask_value,
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
    )
    actual_head_dim = queries.shape[2]
    actual_num_q_heads = queries.shape[1]
    actual_num_kv_heads = keys.shape[1]
    merged_kv = merge_kv(keys, values)
    assert merged_kv.shape[-3:] == kv_cache.shape[-3:]

    _, page_size, num_kv_heads_x2_per_kv_packing, kv_packing, head_dim = kv_cache.shape
    num_kv_heads_x2 = num_kv_heads_x2_per_kv_packing * kv_packing
    assert num_kv_heads_x2 % 2 == 0
    assert actual_num_q_heads % actual_num_kv_heads == 0
    assert head_dim % 128 == 0
    assert get_dtype_packing(kv_cache.dtype) == kv_packing
    assert num_kv_heads_x2 == align_to(actual_num_kv_heads * 2, kv_packing)
    actual_num_q_heads_per_kv_head = actual_num_q_heads // actual_num_kv_heads
    max_num_seqs = kv_lens.shape[0]
    num_page_indices = page_indices.shape[0]
    assert num_page_indices % max_num_seqs == 0
    pages_per_seq = num_page_indices // max_num_seqs
    outputs = []

    for i in range(distribution[-1]):
        q_start = cu_q_lens[i]
        q_end = cu_q_lens[i + 1]
        q_len = q_end - q_start

        kv_len = kv_lens[i]
        indices_start = i * pages_per_seq
        indices_end = indices_start + cdiv(kv_len, page_size)
        indices = page_indices[indices_start:indices_end]
        q = queries[q_start:q_end, :, :actual_head_dim]

        # Update the kv cache.
        assert kv_len - q_len >= 0
        gathered_kv = kv_cache[indices]
        gathered_shape = gathered_kv.shape
        gathered_kv = gathered_kv.reshape(-1, *gathered_shape[-3:])
        if not skip_kv_update:
            # KV-sharing (cross-layer) layers reuse the target layer's K/V that
            # is already present in the (shared) cache, so they must neither
            # insert their own K/V nor write the cache back.
            gathered_kv = gathered_kv.at[kv_len - q_len : kv_len].set(
                merged_kv[q_start:q_end]
            )
            kv_cache = kv_cache.at[indices].set(gathered_kv.reshape(gathered_shape))
        if kv_update_only:
            outputs.append(
                jnp.zeros((q_len, actual_num_q_heads, actual_head_dim), out_dtype)
            )
            continue

        kv = gathered_kv.reshape(-1, num_kv_heads_x2, head_dim)[
            :, : actual_num_kv_heads * 2, :
        ].reshape(-1, actual_num_kv_heads, head_dim * 2)
        k = kv[:kv_len, :, :head_dim][:, :, :actual_head_dim]
        v = kv[:kv_len, :, head_dim:][:, :, :actual_head_dim]
        k = jnp.repeat(k, actual_num_q_heads_per_kv_head, axis=1)
        v = jnp.repeat(v, actual_num_q_heads_per_kv_head, axis=1)

        if q_scale is not None:
            q = q / q_scale
            if jnp.issubdtype(k.dtype, jnp.floating):
                dtype_info = jnp.finfo(k.dtype)
                minval = float(dtype_info.min)
                maxval = float(dtype_info.max)
                q = jnp.clip(q, min=minval, max=maxval)
            q = q.astype(k.dtype)

        attn = jnp.einsum(
            "qhd,khd->hqk", q, k, preferred_element_type=jnp.float32
        ).astype(out_dtype)
        attn *= sm_scale
        if k_scale is not None:
            attn *= k_scale
        if q_scale is not None:
            attn *= q_scale
        if soft_cap is not None:
            attn = soft_cap * jnp.tanh(attn / soft_cap)

        if use_causal_mask:
            q_span = (kv_len - q_len) + jax.lax.broadcasted_iota(
                jnp.int32, attn.shape, 1
            )
            kv_span = jax.lax.broadcasted_iota(jnp.int32, attn.shape, 2)
            mask = q_span >= kv_span
            if sliding_window is not None:
                mask = jnp.logical_and(mask, q_span < kv_span + sliding_window)
            attn = jnp.where(mask, attn, mask_value)
        attn = jax.nn.softmax(attn, axis=-1).astype(v.dtype)

        out = jnp.einsum("hqk,khd->qhd", attn, v).astype(out_dtype)
        if v_scale is not None:
            out *= v_scale

        outputs.append(out)

    result = jnp.concatenate(outputs, axis=0)
    return result, kv_cache


def get_smem_estimate_bytes(max_num_seqs, pages_per_seq):
    total_bits = (
        # kv_lens_ref: i32[max_num_seqs]
        align_to(max_num_seqs, 128) * 32
        +
        # page_indices_ref: i32[max_num_seqs * pages_per_seq]
        align_to(max_num_seqs * pages_per_seq, 128) * 32
        +
        # cu_q_lens_ref: i32[max_num_seqs + 1]
        align_to(max_num_seqs + 1, 128) * 32
        +
        # distribution_ref: i32[3]
        128 * 32
        +
        # sem_ids_ref: i32[3]
        128 * 32
        +
        # bo_ids_ref: i32[4]
        128 * 32
        +
        # bkv_update_ids_ref: i32[6]
        128 * 32
    )
    return cdiv(total_bits, 8)


def _should_use_transposed_pv(
    *,
    tpu_version: int,
    case: RpaCase,
    head_dim: int,
    q_dtype: jax.typing.DTypeLike,
    kv_dtype: jax.typing.DTypeLike,
    bq_sz: int,
    bq_csz: int,
    bkv_csz: int,
    num_q_heads_per_kv_head: int,
    out_dtype: jax.typing.DTypeLike | None = None,
    static_q_len: int | None = None,
    kv_update_only: bool = False,
) -> bool:
    """Returns whether to compute S^T = K @ Q^T and O^T = V^T @ P^T.

    For head_dim=128, transposing turns PV's N=128 (50% MXU) into M=128,
    N=n_comp (100% MXU) when n_comp >= 256 and 256-aligned. For both
    head_dim=128 and head_dim=256 (where PV is already 256-wide), it also
    shrinks l/m scratch 16x in elements (8x in bytes for BF16 since l/m use
    FP32, 16x for FP32), turns softmax into sublane exp2 reductions, and
    enables the 3-stage wave pipeline.

    Args:
        tpu_version: Numeric TPU generation from get_tpu_version().
        case: Execution regime (DECODE, PREFILL, or MIXED).
        head_dim: Padded head dimension (multiple of 128).
        q_dtype: Query tensor dtype.
        kv_dtype: KV cache tensor dtype.
        bq_sz: Query fetch block size in tokens.
        bq_csz: Query compute block size in tokens.
        bkv_csz: KV compute chunk size in tokens.
        num_q_heads_per_kv_head: Query heads per KV head, aligned to q_packing.
        out_dtype: Accumulator/output dtype; defaults to q_dtype when None.
        static_q_len: Static query length for chunked prefill or decode; None
            for dynamic ragged lengths (uses the full bq_sz).
        kv_update_only: If True, attention is skipped so transposed P @ V is
            disabled to stay on the exact upstream KV-update-only path.

    Returns:
        True when the transposed P @ V kernel path is eligible.
    """
    if (
        kv_update_only
        or tpu_version < _TPV_MIN_TPU_VERSION
        or case == RpaCase.DECODE
        or head_dim not in _TPV_SUPPORTED_HEAD_DIMS
    ):
        return False
    q_dt = jnp.dtype(q_dtype)
    kv_dt = jnp.dtype(kv_dtype)
    out_dt = q_dt if out_dtype is None else jnp.dtype(out_dtype)
    if out_dt != q_dt or (q_dt, kv_dt) not in _TPV_SUPPORTED_DTYPES:
        return False
    if bkv_csz < _TPV_MIN_BKV_CSZ:
        return False
    actual_bq_sz = bq_sz if static_q_len is None else min(bq_sz, static_q_len)
    actual_bq_csz = min(bq_csz, actual_bq_sz)
    if actual_bq_csz <= 0 or actual_bq_sz % actual_bq_csz != 0:
        return False
    compute_q_cols = actual_bq_csz * num_q_heads_per_kv_head
    block_q_cols = bq_sz * num_q_heads_per_kv_head
    # On TPU v7+, small query blocks lack enough micro-tiles to amortize the
    # V^T transpose and fill the wave pipeline.
    if tpu_version >= _TPV_V7_VERSION and block_q_cols < _TPV_V7_MIN_Q_COLS:
        return False
    # block_q_cols % _NUM_LANES == 0 only binds when static_q_len < bq_sz,
    # keeping the full VMEM scratch allocation lane-aligned.
    return (
        compute_q_cols >= _MXU_COLS
        and compute_q_cols % _MXU_COLS == 0
        and block_q_cols % _NUM_LANES == 0
    )


def _is_power_of_2(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def _select_tpv_mask_int_dtype(
    q_dtype: jax.typing.DTypeLike,
    tpu_version: int,
    max_kv_len: int,
    sliding_window: int | None,
) -> jax.typing.DTypeLike:
    """Returns int16 when safe for transposed mask indices, otherwise int32."""
    # Keep int16 only when sliding_window is None: on TPU7x (jax 0.12.0,
    # libtpu 0.0.50), int16 is 0.7-2.9% faster than int32 and matches int32 on
    # causal-only masks, whereas int16 with sliding_window=256 fails on even
    # queries (even rel_l2 ~0.090 vs ~0.0057 with int32; odd queries match).
    # Using int32 for sliding_window also prevents k_span + sliding_window from
    # overflowing int16.
    # TODO: Re-enable int16 for sliding_window (with
    # max_kv_len + sliding_window <= int16.max) once a newer libtpu passes
    # test_tpu_parity_sliding_window_even_odd_queries with int16.
    if (
        get_dtype_packing(q_dtype) != 1
        and tpu_version >= _TPV_MIN_TPU_VERSION
        and max_kv_len <= jnp.iinfo(jnp.int16).max
        and sliding_window is None
    ):
        return jnp.int16
    return jnp.int32


def _compute_tpv_mask_value(
    mask_value: float | None, out_dtype: jax.typing.DTypeLike
) -> float:
    """Converts mask_value into base-2 log space, clamped to out_dtype min."""
    min_out_value = float(jnp.finfo(out_dtype).min)
    if mask_value is None:
        return min_out_value
    return max(float(mask_value) * _LOG2E, min_out_value)


def _try_q_tile_for_cols(
    target_cols: int, num_q_heads_per_kv_head: int, actual_bq_sz: int
) -> int | None:
    """Returns query tokens yielding target_cols if evenly divisible."""
    if target_cols % num_q_heads_per_kv_head != 0:
        return None
    q_tile = target_cols // num_q_heads_per_kv_head
    if q_tile <= 0 or actual_bq_sz % q_tile != 0:
        return None
    return q_tile


@dataclasses.dataclass(frozen=True)
class _TpvWaveConfig:
    """Micro-tile and wave-packing geometry for transposed P @ V.

    Attributes:
        sub_bq_csz: Query tokens per micro-tile.
        kv_heads_per_wave: KV heads paired within one pipeline wave (1 or 2).
        q_tiles_per_wave: Query micro-tiles paired within one wave (1 or 2).
        single_chunk_wave_count: Waves emitted for a single KV compute chunk.
    """

    sub_bq_csz: int
    kv_heads_per_wave: int
    q_tiles_per_wave: int
    single_chunk_wave_count: int

    @property
    def interleave_slots(self) -> bool:
        """Whether waves carry paired slots and emit PV -> SM -> QK per slot."""
        return self.kv_heads_per_wave > 1 or self.q_tiles_per_wave > 1


def _select_tpv_wave_config(
    *,
    is_v7_plus: bool,
    actual_num_kv_heads: int,
    num_q_heads_per_kv_head: int,
    actual_bq_sz: int,
    actual_bq_csz: int,
    bkv_csz: int,
) -> _TpvWaveConfig:
    """Chooses wave micro-tile packing to saturate both MXUs and cap live ranges.

    Pairs two 256-column micro-tiles across KV heads when H_kv >= 2, and across
    query tiles on TPU v7+ when H_kv == 1; otherwise uses single-slot waves
    capped at 512 columns when divisibility permits.

    Args:
        is_v7_plus: Whether targeting TPU v7 or newer.
        actual_num_kv_heads: Number of KV heads per shard.
        num_q_heads_per_kv_head: Query heads per KV head, aligned to q_packing.
        actual_bq_sz: Effective query fetch block size in tokens.
        actual_bq_csz: Effective query compute block size in tokens.
        bkv_csz: KV compute chunk size in tokens.

    Returns:
        The selected _TpvWaveConfig.
    """
    q_tile_256 = (
        _try_q_tile_for_cols(_MXU_COLS, num_q_heads_per_kv_head, actual_bq_sz)
        if bkv_csz >= _TPV_MIN_BKV_CSZ_FOR_SUBTILING
        else None
    )
    kv_heads_per_wave = 1
    q_tiles_per_wave = 1
    if actual_num_kv_heads >= 2 and q_tile_256 is not None:
        sub_bq_csz = min(actual_bq_csz, q_tile_256)
        kv_heads_per_wave = 2
    elif (
        is_v7_plus
        and actual_num_kv_heads == 1
        and q_tile_256 is not None
        and actual_bq_sz // q_tile_256 >= 2
    ):
        sub_bq_csz = min(actual_bq_csz, q_tile_256)
        q_tiles_per_wave = 2
    else:
        sub_bq_csz = actual_bq_csz
        if (
            bkv_csz >= _TPV_MIN_BKV_CSZ_FOR_SUBTILING
            and actual_bq_csz * num_q_heads_per_kv_head > _TPV_MAX_SINGLE_TILE_COLS
        ):
            q_tile_512 = _try_q_tile_for_cols(
                _TPV_MAX_SINGLE_TILE_COLS, num_q_heads_per_kv_head, actual_bq_sz
            )
            if q_tile_512 is not None:
                sub_bq_csz = q_tile_512

    num_q_tiles = actual_bq_sz // sub_bq_csz
    single_chunk_wave_count = cdiv(actual_num_kv_heads, kv_heads_per_wave) * cdiv(
        num_q_tiles, q_tiles_per_wave
    )
    return _TpvWaveConfig(
        sub_bq_csz=sub_bq_csz,
        kv_heads_per_wave=kv_heads_per_wave,
        q_tiles_per_wave=q_tiles_per_wave,
        single_chunk_wave_count=single_chunk_wave_count,
    )


def _select_tpv_unroll_factor(
    *,
    is_v7_plus: bool,
    bkv_sz: int,
    bkv_csz: int,
    single_chunk_wave_count: int,
    head_dim: int,
) -> int:
    """Returns the largest unroll factor in (8, 4, 2, 1) within IMEM budget."""
    waves_x_dim = single_chunk_wave_count * (head_dim // _NUM_LANES)
    for factor in _TPV_UNROLL_FACTORS:
        if factor == 8 and not is_v7_plus:
            continue
        if (
            bkv_sz >= factor * bkv_csz
            and waves_x_dim * factor <= _TPV_MAX_UNROLLED_WAVES_X_DIM
        ):
            return factor
    return 1


def _select_tpv_epilogue_bq_csz(
    *,
    head_dim: int,
    q_packing: int,
    actual_bq_sz: int,
    actual_bq_csz: int,
    num_q_heads_per_kv_head: int,
    num_q_heads_per_kv_head_per_packing: int,
) -> int:
    """Returns query tokens per epilogue slice to bound VREGs at D=256."""
    if head_dim <= _NUM_LANES:
        return actual_bq_csz
    max_cols = (
        _TPV_EPILOGUE_MAX_COLS_PACKED
        if q_packing >= 2
        else _TPV_EPILOGUE_MAX_COLS_UNPACKED
    )
    if actual_bq_csz * num_q_heads_per_kv_head <= max_cols:
        return actual_bq_csz
    candidate = max_cols // num_q_heads_per_kv_head
    if (
        candidate > 0
        and actual_bq_sz % candidate == 0
        and (candidate * num_q_heads_per_kv_head) % _NUM_LANES == 0
        and (candidate * num_q_heads_per_kv_head_per_packing) % _NUM_SUBLANES == 0
    ):
        return candidate
    return actual_bq_csz


class _TpvWaveItem(NamedTuple):
    """Single micro-tile scheduled in a non-staggered transposed P @ V wave.

    Attributes:
        cache_group: Static Python (chunk_or_pair_slot, head_base) key used to
            flush local (K, V^T) cache; bkv_idx itself is a tracer and cannot
            be compared.
        bkv_idx: KV compute chunk index (int or JAX/Pallas tracer).
        kv_head_idx: KV head index for this micro-tile.
        bq_start: Starting query token offset inside the current bq block.
        is_merge: True for the second (merge) sub-chunk of a deferred pair.
    """

    cache_group: tuple[int, int]
    bkv_idx: Any
    kv_head_idx: int
    bq_start: int
    is_merge: bool = False


class _TpvPendingSoftmax(NamedTuple):
    """Stage-1 QK output awaiting stage-2 softmax in the standard pipeline."""

    bkv_start: Any
    tile_slice: tuple[int, slice, Any]
    bq_start: int
    scores: Any  # [bkv_csz, n_q]
    v_t: Any  # [head_dim, bkv_csz]


class _TpvPendingPv(NamedTuple):
    """Stage-2 softmax output awaiting stage-3 PV in the standard pipeline."""

    tile_slice: tuple[int, slice, Any]
    probs: Any  # [bkv_csz, n_q]
    v_t: Any  # [head_dim, bkv_csz]
    rescale_prev: Any  # [_NUM_SUBLANES, n_q]


class _DeferredPendingSoftmax(NamedTuple):
    """Stage-1 QK output awaiting local or merge softmax in deferred path."""

    is_merge: bool
    tile_slice: tuple[int, slice, Any]
    kv_head_idx: int
    bq_start: int
    scores: Any  # [bkv_csz, n_q]
    v_t: Any  # [head_dim, bkv_csz]


class _DeferredLocalPv(NamedTuple):
    """Local sub-chunk probabilities awaiting register-only PV computation."""

    kv_head_idx: int
    bq_start: int
    probs: Any  # [bkv_csz, n_q]
    v_t: Any  # [head_dim, bkv_csz]


class _DeferredMergePv(NamedTuple):
    """Merge sub-chunk probabilities awaiting fused VMEM accumulator update."""

    tile_slice: tuple[int, slice, Any]
    kv_head_idx: int
    bq_start: int
    probs: Any  # [bkv_csz, n_q]
    v_t: Any  # [head_dim, bkv_csz]
    rescale_prev: Any  # [_NUM_SUBLANES, n_q]
    rescale_local: Any  # [1, n_q]


class _StaggeredItem(NamedTuple):
    """Single micro-tile in one stream of the phase-staggered schedule."""

    group_idx: int
    is_merge: bool
    bkv_idx: Any
    kv_head_idx: int
    bq_start: int


@dataclasses.dataclass(frozen=True)
class _TpvBlockState:
    """Per-bkv-block runtime arguments threaded through _TpvKernelRunner.

    Attributes:
        bq_sem_idx: Active double-buffer slot index for queries.
        bkv_sem_idx: Active double-buffer slot index for KV.
        actual_bq_sz: Effective query fetch block size in tokens.
        wave_cfg: Selected micro-tile wave-packing configuration.
        processed_q_len: Starting sequence token index of the current Q block.
        processed_kv_len: Starting sequence token index of the current KV block.
        effective_kv_len: Exclusive upper bound of valid KV tokens for this Q
            block.
    """

    bq_sem_idx: Any
    bkv_sem_idx: Any
    actual_bq_sz: int
    wave_cfg: _TpvWaveConfig
    processed_q_len: Any
    processed_kv_len: Any
    effective_kv_len: Any


def _build_standard_tpv_waves(
    bkv_indices: Sequence[Any],
    bq_starts: Sequence[int],
    actual_num_kv_heads: int,
    wave_cfg: _TpvWaveConfig,
) -> list[list[_TpvWaveItem]]:
    """Builds wave lists for the standard (non-deferred) 3-stage pipeline."""
    waves: list[list[_TpvWaveItem]] = []
    # Track slot_i as a static Python int because bkv_idx_c is a JAX/Pallas
    # tracer and cannot be compared in Python for local KV cache invalidation.
    for slot_i, bkv_idx_c in enumerate(bkv_indices):
        for h_base in range(0, actual_num_kv_heads, wave_cfg.kv_heads_per_wave):
            head_end = min(h_base + wave_cfg.kv_heads_per_wave, actual_num_kv_heads)
            cache_group = (slot_i, h_base)
            if head_end - h_base == 1 and wave_cfg.q_tiles_per_wave > 1:
                for qi in range(0, len(bq_starts), wave_cfg.q_tiles_per_wave):
                    waves.append(
                        [
                            _TpvWaveItem(cache_group, bkv_idx_c, h_base, bq_s)
                            for bq_s in bq_starts[qi : qi + wave_cfg.q_tiles_per_wave]
                        ]
                    )
            else:
                for bq_start in bq_starts:
                    waves.append(
                        [
                            _TpvWaveItem(cache_group, bkv_idx_c, kv_head_idx, bq_start)
                            for kv_head_idx in range(h_base, head_end)
                        ]
                    )
    return waves


def _build_deferred_tpv_waves(
    bkv_indices: Sequence[Any],
    bq_starts: Sequence[int],
    actual_num_kv_heads: int,
    kv_heads_per_wave: int,
) -> list[list[_TpvWaveItem]]:
    """Builds local/merge wave pairs for the non-staggered deferred fallback."""
    waves: list[list[_TpvWaveItem]] = []
    for pair_i in range(0, len(bkv_indices), 2):
        chunk_pair = (
            (False, bkv_indices[pair_i]),
            (True, bkv_indices[pair_i + 1]),
        )
        for h_base in range(0, actual_num_kv_heads, kv_heads_per_wave):
            head_end = min(h_base + kv_heads_per_wave, actual_num_kv_heads)
            cache_group = (pair_i, h_base)
            for bq_start in bq_starts:
                for is_merge, chunk_idx in chunk_pair:
                    waves.append(
                        [
                            _TpvWaveItem(
                                cache_group,
                                chunk_idx,
                                kv_head_idx,
                                bq_start,
                                is_merge,
                            )
                            for kv_head_idx in range(h_base, head_end)
                        ]
                    )
    return waves


def _build_staggered_streams(
    bkv_indices: Sequence[Any],
    bq_starts: Sequence[int],
    actual_num_kv_heads: int,
    *,
    pair_kv_heads: bool,
) -> tuple[list[_StaggeredItem], list[_StaggeredItem]]:
    """Builds the two micro-tile streams for phase-staggered deferred execution.

    Each stream alternates local (is_merge=False) and merge (is_merge=True)
    sub-chunks. When pair_kv_heads is True, streams hold even vs. odd KV heads;
    otherwise (H_kv == 1 on TPU v7+), streams hold even vs. odd query tiles.

    Args:
        bkv_indices: Even-length sequence of KV chunk indices.
        bq_starts: Query tile starting token offsets within the block.
        actual_num_kv_heads: Number of KV heads per shard.
        pair_kv_heads: Whether to split streams across KV heads rather than Q
            tiles.

    Returns:
        Tuple of (stream0, stream1) of equal length.
    """
    stream0: list[_StaggeredItem] = []
    stream1: list[_StaggeredItem] = []
    group_idx = 0
    for pair_i in range(0, len(bkv_indices), 2):
        chunk_pair = (
            (False, bkv_indices[pair_i]),
            (True, bkv_indices[pair_i + 1]),
        )
        if pair_kv_heads:
            for h_base in range(0, actual_num_kv_heads, 2):
                h0, h1 = h_base, h_base + 1
                for bq_start in bq_starts:
                    for is_merge, chunk_idx in chunk_pair:
                        stream0.append(
                            _StaggeredItem(group_idx, is_merge, chunk_idx, h0, bq_start)
                        )
                        stream1.append(
                            _StaggeredItem(group_idx, is_merge, chunk_idx, h1, bq_start)
                        )
                group_idx += 1
        else:
            for q_pair_i in range(0, len(bq_starts), 2):
                q0, q1 = bq_starts[q_pair_i], bq_starts[q_pair_i + 1]
                for is_merge, chunk_idx in chunk_pair:
                    stream0.append(
                        _StaggeredItem(group_idx, is_merge, chunk_idx, 0, q0)
                    )
                    stream1.append(
                        _StaggeredItem(group_idx, is_merge, chunk_idx, 0, q1)
                    )
            group_idx += 1
    return stream0, stream1


def _staggered_stream_order(step: int) -> tuple[int, int]:
    """Returns merge-first stream execution order for staggered wave step.

    Stream 1 is delayed by 1 wave relative to stream 0, so flipping parity runs
    the stream executing a merge PV first, freeing its deferred pv0 before the
    peer allocates a new local pv0 (keeping peak live pv0 at 1 instead of 2).

    Args:
        step: Zero-based staggered pipeline wave step.
    """
    return (0, 1) if (step % 2 == 1) else (1, 0)


def _staggered_wave_items(
    stream0: Sequence[_StaggeredItem],
    stream1: Sequence[_StaggeredItem],
    step: int,
) -> tuple[_StaggeredItem | None, _StaggeredItem | None]:
    """Returns (stream0_item, delayed_stream1_item) entering QK at wave step."""
    n_stream = len(stream0)
    return (
        stream0[step] if step < n_stream else None,
        stream1[step - 1] if 1 <= step <= n_stream else None,
    )


def _compute_last_kv_uses(
    stream0: Sequence[_StaggeredItem],
    stream1: Sequence[_StaggeredItem],
) -> dict[tuple[int, bool, int], tuple[int, int]]:
    """Maps each (group_idx, is_merge, kv_head_idx) to final (step, stream)."""
    last_use: dict[tuple[int, bool, int], tuple[int, int]] = {}
    for step in range(len(stream0) + 1):
        wave_items = _staggered_wave_items(stream0, stream1, step)
        for stream_id in _staggered_stream_order(step):
            item = wave_items[stream_id]
            if item is not None:
                last_use[(item.group_idx, item.is_merge, item.kv_head_idx)] = (
                    step,
                    stream_id,
                )
    return last_use


def _execute_wave_pipeline[WaveItemT, SoftmaxItemT, PvItemT, WaveStateT](
    waves: Sequence[Sequence[WaveItemT]],
    prepare_wave: Callable[[Sequence[WaveItemT]], WaveStateT],
    emit_qk: Callable[[WaveItemT, WaveStateT], SoftmaxItemT],
    run_softmax: Callable[[SoftmaxItemT], PvItemT],
    run_pv: Callable[[PvItemT], None],
    *,
    interleave_slots: bool,
) -> None:
    """Runs a 3-stage QK -> softmax -> PV pipeline over waves and drains tail.

    When interleave_slots is True (paired micro-tiles), emits
    PV(w-2) -> SM(w-1) -> QK(w) per slot to free completed PV live ranges
    before allocating QK outputs and interleave MXU and VPU ops. Otherwise emits
    QK -> SM -> PV per stage, then drains the two remaining in-flight waves.

    Args:
        waves: Ordered sequence of waves, each holding 1 or more items.
        prepare_wave: Called once at the start of each wave to update cache
            state and return shared per-wave state passed to emit_qk.
        emit_qk: Emits stage-1 QK and returns an item queued for softmax.
        run_softmax: Emits stage-2 softmax and returns an item queued for PV.
        run_pv: Emits stage-3 PV for a completed softmax item.
        interleave_slots: Whether to interleave stages slot-by-slot in a wave.
    """
    pending_softmax: list[SoftmaxItemT] = []
    pending_pv: list[PvItemT] = []
    for wave in waves:
        wave_state = prepare_wave(wave)
        next_softmax: list[SoftmaxItemT] = []
        next_pv: list[PvItemT] = []
        if interleave_slots:
            for pv_item, sm_item, qk_item in itertools.zip_longest(
                pending_pv, pending_softmax, wave
            ):
                if pv_item is not None:
                    run_pv(pv_item)
                if sm_item is not None:
                    next_pv.append(run_softmax(sm_item))
                if qk_item is not None:
                    next_softmax.append(emit_qk(qk_item, wave_state))
        else:
            for qk_item in wave:
                next_softmax.append(emit_qk(qk_item, wave_state))
            for sm_item in pending_softmax:
                next_pv.append(run_softmax(sm_item))
            for pv_item in pending_pv:
                run_pv(pv_item)
        pending_pv = next_pv
        pending_softmax = next_softmax

    for pv_item in pending_pv:
        run_pv(pv_item)
    for sm_item in pending_softmax:
        run_pv(run_softmax(sm_item))


@dataclasses.dataclass(frozen=True)
class _TpvKernelRunner:
    """Traces the transposed P @ V (S^T = K @ Q^T, O^T = V^T @ P^T) kernel path.

    Holds static kernel parameters, VMEM scratch refs, and baseline load/store
    callbacks so the transposed math, wave pipelines, unrolling, and chunked
    epilogue live cleanly at module scope, separate from the baseline
    attention loop.

    Because TPU VMEM's minimum 2D tile is (8, 128), l_ref and m_ref store 8
    identical sublane rows of shape [_NUM_SUBLANES, n_q] in FP32; stage helpers
    slice [0:1, :] when broadcasting over axis 0.

    Attributes:
        actual_num_kv_heads: Number of KV heads per shard.
        num_q_heads_per_kv_head: Query heads per KV head, aligned to q_packing.
        num_q_heads_per_kv_head_per_packing: Packed Q-head count per KV head.
        head_dim: Padded head dimension (multiple of 128).
        bq_sz: Query fetch block size in tokens.
        bkv_sz: KV fetch block size in tokens.
        bkv_csz: KV compute chunk size in tokens.
        q_packing: Number of query elements packed into 32 bits.
        q_dtype: Query tensor dtype.
        kv_dtype: KV cache tensor dtype.
        out_dtype: Accumulator/output tensor dtype.
        tpu_version: Numeric TPU generation from get_tpu_version().
        mask_int_dtype: Integer dtype used for mask index comparisons.
        mask_value: Mask fill value scaled into base-2 log space.
        use_causal_mask: Whether causal masking is active.
        skip_kv_mask: Whether trailing KV-length masking is disabled.
        sm_scale: Softmax attention scale.
        sliding_window: Optional sliding-window length in tokens.
        soft_cap: Optional logit soft-capping value.
        q_scale: Optional query quantization scale.
        k_scale: Optional key dequantization scale.
        v_scale: Optional value dequantization scale.
        l_ref: Running softmax denominator scratch [H_kv, 8, n_bq] FP32.
        m_ref: Running softmax max scratch [H_kv, 8, n_bq] FP32.
        acc_ref: Running output accumulator [H_kv, head_dim, n_bq] in out_dtype.
        bo_x2_ref: Double-buffered output VMEM ref in baseline packed layout.
        load_bq: Callback loading a query tile from bq_x2_ref.
        load_bkv: Callback loading (K, V) tiles from bkv_x2_ref.
        strided_store: Callback writing a packed output slice to bo_x2_ref.
        mask_and: Callback combining optional boolean masks.
    """

    actual_num_kv_heads: int
    num_q_heads_per_kv_head: int
    num_q_heads_per_kv_head_per_packing: int
    head_dim: int
    bq_sz: int
    bkv_sz: int
    bkv_csz: int
    q_packing: int
    q_dtype: Any
    kv_dtype: Any
    out_dtype: Any
    tpu_version: int
    mask_int_dtype: Any
    mask_value: float
    use_causal_mask: bool
    skip_kv_mask: bool
    sm_scale: float
    sliding_window: int | None
    soft_cap: float | None
    q_scale: float | None
    k_scale: float | None
    v_scale: float | None
    l_ref: Any
    m_ref: Any
    acc_ref: Any
    bo_x2_ref: Any
    load_bq: Callable[..., Any]
    load_bkv: Callable[..., tuple[Any, Any]]
    strided_store: Callable[..., None]
    mask_and: Callable[[Any, Any], Any]

    @property
    def is_v7_plus(self) -> bool:
        """Whether targeting TPU v7 or newer."""
        return self.tpu_version >= _TPV_V7_VERSION

    def run_bkv_block(
        self,
        *,
        bq_sem_idx: Any,
        bkv_sem_idx: Any,
        actual_bq_sz: int,
        actual_bq_csz: int,
        processed_q_len: Any,
        processed_kv_len: Any,
        effective_kv_len: Any,
        effective_bkv_sz: Any,
        num_loops: Any,
    ) -> None:
        """Runs attention for one prefetched KV block against current Q block."""
        wave_cfg = _select_tpv_wave_config(
            is_v7_plus=self.is_v7_plus,
            actual_num_kv_heads=self.actual_num_kv_heads,
            num_q_heads_per_kv_head=self.num_q_heads_per_kv_head,
            actual_bq_sz=actual_bq_sz,
            actual_bq_csz=actual_bq_csz,
            bkv_csz=self.bkv_csz,
        )
        block = _TpvBlockState(
            bq_sem_idx=bq_sem_idx,
            bkv_sem_idx=bkv_sem_idx,
            actual_bq_sz=actual_bq_sz,
            wave_cfg=wave_cfg,
            processed_q_len=processed_q_len,
            processed_kv_len=processed_kv_len,
            effective_kv_len=effective_kv_len,
        )
        # Split interior chunks where causal, KV-length, and sliding-window
        # bounds are provably all-true to skip mask generation, comparisons,
        # and selects.
        unmasked_end = self._compute_unmasked_chunk_end(
            block, num_loops=num_loops, effective_bkv_sz=effective_bkv_sz
        )
        if self.sliding_window is None:
            self._emit_chunk_range(block, 0, unmasked_end, apply_mask=False)
            if self.use_causal_mask or not self.skip_kv_mask:
                self._emit_chunk_range(block, unmasked_end, num_loops, apply_mask=True)
            return

        # Under causal masking, an unmasked chunk requires both k_min + W > q_max
        # and k_min + bkv_csz - 1 <= q_min; subtracting yields
        # W >= bkv_csz + (q_max - q_min) = bkv_csz + actual_bq_sz - 1.
        if (
            self.use_causal_mask
            and self.sliding_window < self.bkv_csz + actual_bq_sz - 1
        ):
            self._emit_chunk_range(block, 0, num_loops, apply_mask=True)
            return

        # Use an all-or-nothing check rather than a 3-way split to avoid
        # emitting extra loop code (IMEM) for sliding-window boundary blocks.
        q_max_plus_1 = processed_q_len + actual_bq_sz
        unmasked_start = jnp.minimum(
            cdiv(
                jnp.maximum(q_max_plus_1 - self.sliding_window - processed_kv_len, 0),
                self.bkv_csz,
            ),
            num_loops,
        )
        all_unmasked = jnp.logical_and(unmasked_start == 0, unmasked_end == num_loops)

        @pl.when(all_unmasked)
        def _sw_unmasked():
            self._emit_chunk_range(block, 0, num_loops, apply_mask=False)

        @pl.when(jnp.logical_not(all_unmasked))
        def _sw_masked():
            self._emit_chunk_range(block, 0, num_loops, apply_mask=True)

    def store_output(
        self,
        *,
        bo_sem_idx: Any,
        actual_bq_sz: int,
        actual_bq_csz: int,
    ) -> None:
        """Normalizes, transposes, and stores acc_ref slices into bo_x2_ref.

        Chunks per (kv_head, epilogue_bq_csz) to limit VREG pressure: for
        head_dim > 128, slices down to 512 columns (packed) or 256 columns
        (unpacked) when the smaller width divides and aligns cleanly;
        otherwise keeps actual_bq_csz. Casts to q_dtype before transposing
        so transpose work stays minimal if mixed FP32 accumulation with BF16 Q
        is enabled later (currently a no-op because out_dtype == q_dtype).

        Args:
            bo_sem_idx: Active output double-buffer slot index (already waited).
            actual_bq_sz: Effective query fetch block size in tokens.
            actual_bq_csz: Effective query compute block size in tokens.
        """
        epilogue_bq_csz = _select_tpv_epilogue_bq_csz(
            head_dim=self.head_dim,
            q_packing=self.q_packing,
            actual_bq_sz=actual_bq_sz,
            actual_bq_csz=actual_bq_csz,
            num_q_heads_per_kv_head=self.num_q_heads_per_kv_head,
            num_q_heads_per_kv_head_per_packing=(
                self.num_q_heads_per_kv_head_per_packing
            ),
        )
        packed_heads = self.num_q_heads_per_kv_head_per_packing
        for kv_head_idx in range(self.actual_num_kv_heads):
            out_head_ref = (
                self.bo_x2_ref.bitcast(jnp.int32)
                .at[bo_sem_idx, kv_head_idx]
                .reshape(self.bq_sz * packed_heads, self.head_dim)
            )
            for bq_start in range(0, actual_bq_sz, epilogue_bq_csz):
                tile_slice = self._tile_slice(kv_head_idx, bq_start, epilogue_bq_csz)
                acc_h = self.acc_ref.at[*tile_slice][...]
                l_h = self.l_ref.at[*tile_slice][...]
                l_inv_h = (
                    pltpu.reciprocal(l_h[0:1, :], approx=True)
                    if self.out_dtype != jnp.float32
                    else 1.0 / l_h[0:1, :]
                )
                out_h = (acc_h * l_inv_h.astype(self.out_dtype)).astype(self.q_dtype).T
                out_packed = pltpu.bitcast(out_h, out_head_ref.dtype)
                self.strided_store(
                    out_head_ref,
                    bq_start * packed_heads,
                    epilogue_bq_csz * packed_heads,
                    1,
                    out_packed,
                )

    def _tile_slice(
        self, kv_head_idx: int, bq_start: int, q_tokens: int
    ) -> tuple[int, slice, Any]:
        """Returns a VMEM ref slice for [kv_head_idx, :, q_col_start:end]."""
        return (
            kv_head_idx,
            slice(None),
            pl.ds(
                bq_start * self.num_q_heads_per_kv_head,
                q_tokens * self.num_q_heads_per_kv_head,
            ),
        )

    def _compute_qk_tile(
        self,
        block: _TpvBlockState,
        kv_head_idx: int,
        bq_start: int,
        bk_c: Any,
    ) -> tuple[tuple[int, slice, Any], Any]:
        """Loads one query micro-tile, returning its VMEM slice and scores."""
        sub_bq_csz = block.wave_cfg.sub_bq_csz
        bq_c = self.load_bq(block.bq_sem_idx, kv_head_idx, bq_start, sub_bq_csz)
        tile_slice = self._tile_slice(kv_head_idx, bq_start, sub_bq_csz)
        return tile_slice, self._stage1_qk(bq_c, bk_c)

    def _prepare_v(
        self,
        v: Any,  # [bkv_csz, head_dim]
        *,
        processed_kv_len: Any,
        effective_kv_len: Any,
        apply_mask: bool = True,
    ) -> Any:  # [head_dim, bkv_csz]
        """Optionally zeroes padded KV rows past effective_kv_len and transposes."""
        assert v.shape == (self.bkv_csz, self.head_dim)
        if apply_mask and not self.skip_kv_mask:
            int_ty = self.mask_int_dtype
            v_span = processed_kv_len.astype(int_ty) + lax.broadcasted_iota(
                int_ty, v.shape, 0
            )
            v = jnp.where(v_span < effective_kv_len.astype(int_ty), v, 0.0)
        return v.T

    def _load_kv(
        self,
        block: _TpvBlockState,
        kv_head_idx: int,
        bkv_start: Any,
        *,
        apply_mask: bool,
    ) -> tuple[Any, Any]:
        """Loads (K, V^T) for one KV head and chunk, upcasting FP8 if needed."""
        bk_c, bv_c = self.load_bkv(
            block.bkv_sem_idx, kv_head_idx, bkv_start, self.bkv_csz
        )
        if self.kv_dtype != self.q_dtype:
            # Upcast FP8 V once per cached chunk to avoid 8-bit transposes and
            # unsupported FP8 LHS P @ V matmuls. Upcast FP8 K unless q_scale
            # enables native FP8 x FP8 QK matmuls on TPU v7+.
            bv_c = bv_c.astype(self.q_dtype)
            if self.q_scale is None or not self.is_v7_plus:
                bk_c = bk_c.astype(self.q_dtype)
        bv_t = self._prepare_v(
            bv_c,
            processed_kv_len=block.processed_kv_len + bkv_start,
            effective_kv_len=block.effective_kv_len,
            apply_mask=apply_mask,
        )
        return bk_c, bv_t

    def _stage1_qk(
        self,
        q: Any,  # [n_q, head_dim]
        k: Any,  # [bkv_csz, head_dim]
    ) -> Any:  # [bkv_csz, n_q]
        """Computes scaled transposed attention scores S^T = K @ Q^T."""
        # Fold log2(e) into the score scale for base-2 softmax; when soft_cap
        # is active, apply it after tanh to preserve soft-cap precision.
        log2e_pre = _LOG2E if self.soft_cap is None else 1.0
        if self.q_scale is None:
            q_pre_scale = self.sm_scale * log2e_pre
            if q_pre_scale != 1.0:
                # Retain trailing cast to guard against dtype promotion edges.
                q = (q * jnp.asarray(q_pre_scale, dtype=q.dtype)).astype(q.dtype)
            post_scale = self.k_scale
        else:
            q = q / self.q_scale
            if jnp.issubdtype(self.kv_dtype, jnp.floating):
                dtype_info = jnp.finfo(self.kv_dtype)
                q = jnp.clip(q, min=float(dtype_info.min), max=float(dtype_info.max))
            # Round Q through kv_dtype even when K was upcast to q_dtype on TPU
            # v6e so FP8 quantization semantics stay consistent across gens.
            q = q.astype(self.kv_dtype)
            if k.dtype != self.kv_dtype:
                q = q.astype(k.dtype)
            combined_scale = (
                self.sm_scale
                * (self.k_scale if self.k_scale is not None else 1.0)
                * self.q_scale
                * log2e_pre
            )
            post_scale = None if combined_scale == 1.0 else combined_scale

        scores = lax.dot_general(
            k, q, _DOT_RHS_T, preferred_element_type=jnp.float32
        ).astype(self.out_dtype)
        if post_scale is not None:
            scores *= post_scale
        if self.soft_cap is not None:
            scores = (self.soft_cap * _LOG2E) * jnp.tanh(scores / self.soft_cap)
        return scores

    def _apply_score_mask(
        self,
        scores: Any,  # [bkv_csz, n_q]
        *,
        processed_q_len: Any,
        processed_kv_len: Any,
        effective_kv_len: Any,
    ) -> Any:  # [bkv_csz, n_q]
        """Applies causal, KV-length, and sliding-window masks to S^T."""
        int_ty = self.mask_int_dtype
        processed_q_len_int = processed_q_len.astype(int_ty)
        processed_kv_len_int = processed_kv_len.astype(int_ty)
        effective_kv_len_int = effective_kv_len.astype(int_ty)
        q_iota = lax.broadcasted_iota(jnp.int32, (1, scores.shape[1]), 1)
        # Avoid integer division when the GQA group size is a power of 2.
        q_tok = (
            lax.shift_right_logical(
                q_iota, jnp.int32(self.num_q_heads_per_kv_head.bit_length() - 1)
            )
            if _is_power_of_2(self.num_q_heads_per_kv_head)
            else lax.div(q_iota, jnp.int32(self.num_q_heads_per_kv_head))
        )
        q_span = jnp.broadcast_to(
            processed_q_len_int + q_tok.astype(int_ty), scores.shape
        )
        k_span = processed_kv_len_int + lax.broadcasted_iota(int_ty, scores.shape, 0)

        mask = None
        if self.use_causal_mask:
            assert not self.skip_kv_mask
            mask = self.mask_and(mask, k_span <= q_span)
        if not self.skip_kv_mask:
            mask = self.mask_and(mask, k_span < effective_kv_len_int)
        if self.sliding_window is not None:
            mask = self.mask_and(mask, k_span + self.sliding_window > q_span)
        if mask is not None:
            scores = jnp.where(mask, scores, self.mask_value)
        return scores

    def _stage2_softmax(
        self,
        scores: Any,  # [bkv_csz, n_q]
        l_tile_ref: Any,  # [_NUM_SUBLANES, n_q]
        m_tile_ref: Any,  # [_NUM_SUBLANES, n_q]
        *,
        processed_q_len: Any,
        processed_kv_len: Any,
        effective_kv_len: Any,
        apply_mask: bool = True,
    ) -> tuple[Any, Any]:
        """Runs column-wise exp2 softmax and updates (m, l) scratch in place."""
        if apply_mask and (
            self.use_causal_mask
            or not self.skip_kv_mask
            or self.sliding_window is not None
        ):
            scores = self._apply_score_mask(
                scores,
                processed_q_len=processed_q_len,
                processed_kv_len=processed_kv_len,
                effective_kv_len=effective_kv_len,
            )
        s_colmax = jnp.max(scores, axis=0, keepdims=True).astype(jnp.float32)
        m_prev = m_tile_ref[...]
        m_curr = jnp.maximum(m_prev, s_colmax)
        m_tile_ref[...] = m_curr
        probs = jnp.exp2(scores - m_curr[0:1, :].astype(self.out_dtype))
        p_colsum = jnp.sum(probs, axis=0, keepdims=True, dtype=self.out_dtype).astype(
            jnp.float32
        )
        rescale_prev = jnp.exp2(m_prev - m_curr)  # [_NUM_SUBLANES, n_q]
        l_prev = l_tile_ref[...]
        l_tile_ref[...] = rescale_prev * l_prev + p_colsum
        return probs, rescale_prev

    def _stage2_softmax_local(
        self,
        scores: Any,  # [bkv_csz, n_q]
    ) -> tuple[Any, Any, Any]:
        """Computes local (probs, max, sum) without touching (m, l) refs."""
        m0 = jnp.max(scores, axis=0, keepdims=True).astype(jnp.float32)
        p0 = jnp.exp2(scores - m0[0:1, :].astype(self.out_dtype))
        l0 = jnp.sum(p0, axis=0, keepdims=True, dtype=self.out_dtype).astype(
            jnp.float32
        )
        return p0, m0, l0

    def _stage2_softmax_merge(
        self,
        scores: Any,  # [bkv_csz, n_q]
        m0: Any,  # [1, n_q]
        l0: Any,  # [1, n_q]
        l_tile_ref: Any,  # [_NUM_SUBLANES, n_q]
        m_tile_ref: Any,  # [_NUM_SUBLANES, n_q]
    ) -> tuple[Any, Any, Any]:
        """Fuses a deferred local sub-chunk and current sub-chunk into (m, l)."""
        m1 = jnp.max(scores, axis=0, keepdims=True).astype(jnp.float32)
        m_pair = jnp.maximum(m0, m1)
        m_prev = m_tile_ref[...]
        m_curr = jnp.maximum(m_prev, m_pair)
        m_tile_ref[...] = m_curr
        p1 = jnp.exp2(scores - m_curr[0:1, :].astype(self.out_dtype))
        l1 = jnp.sum(p1, axis=0, keepdims=True, dtype=self.out_dtype).astype(
            jnp.float32
        )
        rescale_prev = jnp.exp2(m_prev - m_curr)  # [_NUM_SUBLANES, n_q]
        rescale_local = jnp.exp2(m0 - m_curr[0:1, :])  # [1, n_q]
        l_prev = l_tile_ref[...]
        l_tile_ref[...] = rescale_prev * l_prev + (rescale_local * l0 + l1)
        return p1, rescale_prev, rescale_local

    def _compute_pv(
        self,
        probs: Any,  # [bkv_csz, n_q]
        v_t: Any,  # [head_dim, bkv_csz]
    ) -> Any:  # [head_dim, n_q]
        """Computes scaled V^T @ P^T for a single micro-tile."""
        assert v_t.shape == (self.head_dim, self.bkv_csz)
        assert probs.shape[0] == self.bkv_csz
        assert probs.shape[1] % self.num_q_heads_per_kv_head == 0
        pv = lax.dot_general(
            v_t, probs, _DOT_NN, preferred_element_type=jnp.float32
        ).astype(self.out_dtype)
        if self.v_scale is not None:
            pv *= self.v_scale
        return pv

    def _stage3_pv(
        self,
        probs: Any,  # [bkv_csz, n_q]
        v_t: Any,  # [head_dim, bkv_csz]
        rescale_prev: Any,  # [_NUM_SUBLANES, n_q]
        o_tile_ref: Any,  # [head_dim, n_q]
    ) -> None:
        """Rescales o_tile_ref and accumulates V^T @ P^T."""
        assert rescale_prev.shape == (_NUM_SUBLANES, probs.shape[1])
        assert o_tile_ref.shape == (self.head_dim, probs.shape[1])
        pv = self._compute_pv(probs, v_t)
        o_prev = o_tile_ref[...]
        o_tile_ref[...] = o_prev * rescale_prev[0:1, :].astype(self.out_dtype) + pv

    def _stage3_pv_merge(
        self,
        probs: Any,  # [bkv_csz, n_q]
        v_t: Any,  # [head_dim, bkv_csz]
        pv0: Any,  # [head_dim, n_q]
        rescale_prev: Any,  # [_NUM_SUBLANES, n_q]
        rescale_local: Any,  # [1, n_q]
        o_tile_ref: Any,  # [head_dim, n_q]
    ) -> None:
        """Merges prior accumulator, deferred pv0, and current V^T @ P^T once."""
        assert rescale_prev.shape == (_NUM_SUBLANES, probs.shape[1])
        assert o_tile_ref.shape == (self.head_dim, probs.shape[1])
        pv1 = self._compute_pv(probs, v_t)
        o_prev = o_tile_ref[...]
        o_tile_ref[...] = (
            o_prev * rescale_prev[0:1, :].astype(self.out_dtype)
            + pv0 * rescale_local.astype(self.out_dtype)
            + pv1
        )

    def _run_chunks(
        self,
        block: _TpvBlockState,
        bkv_indices: Sequence[Any],
        *,
        apply_mask: bool = True,
    ) -> None:
        """Processes KV chunks with the standard 3-stage wave pipeline."""
        wave_cfg = block.wave_cfg
        bq_starts = list(range(0, block.actual_bq_sz, wave_cfg.sub_bq_csz))
        waves = _build_standard_tpv_waves(
            bkv_indices, bq_starts, self.actual_num_kv_heads, wave_cfg
        )
        cur_group: tuple[int, int] | None = None
        kv_cache_local: dict[int, tuple[Any, Any]] = {}

        def _prepare_wave(wave: Sequence[_TpvWaveItem]) -> Any:
            nonlocal cur_group
            first = wave[0]
            bkv_start = first.bkv_idx * self.bkv_csz
            if cur_group != first.cache_group:
                kv_cache_local.clear()
                cur_group = first.cache_group
            return bkv_start

        def _emit_qk(item: _TpvWaveItem, bkv_start: Any) -> _TpvPendingSoftmax:
            cached = kv_cache_local.get(item.kv_head_idx)
            if cached is None:
                cached = self._load_kv(
                    block, item.kv_head_idx, bkv_start, apply_mask=apply_mask
                )
                kv_cache_local[item.kv_head_idx] = cached
            bk_c, bv_t = cached
            tile_slice, scores = self._compute_qk_tile(
                block, item.kv_head_idx, item.bq_start, bk_c
            )
            return _TpvPendingSoftmax(
                bkv_start=bkv_start,
                tile_slice=tile_slice,
                bq_start=item.bq_start,
                scores=scores,
                v_t=bv_t,
            )

        def _run_softmax(entry: _TpvPendingSoftmax) -> _TpvPendingPv:
            probs, rescale_prev = self._stage2_softmax(
                entry.scores,
                self.l_ref.at[*entry.tile_slice],
                self.m_ref.at[*entry.tile_slice],
                processed_q_len=block.processed_q_len + entry.bq_start,
                processed_kv_len=block.processed_kv_len + entry.bkv_start,
                effective_kv_len=block.effective_kv_len,
                apply_mask=apply_mask,
            )
            return _TpvPendingPv(entry.tile_slice, probs, entry.v_t, rescale_prev)

        def _run_pv(entry: _TpvPendingPv) -> None:
            self._stage3_pv(
                entry.probs,
                entry.v_t,
                entry.rescale_prev,
                self.acc_ref.at[*entry.tile_slice],
            )

        _execute_wave_pipeline(
            waves,
            _prepare_wave,
            _emit_qk,
            _run_softmax,
            _run_pv,
            interleave_slots=wave_cfg.interleave_slots,
        )

    def _run_chunks_deferred(
        self,
        block: _TpvBlockState,
        bkv_indices: Sequence[Any],
    ) -> None:
        """Processes unmasked KV chunk pairs with deferred acc/l/m merging.

        Computes local softmax and P @ V for the first sub-chunk of each pair
        and merges (m, l, acc) into VMEM once on the second sub-chunk, halving
        accumulator and statistics VMEM traffic while keeping per-wave score
        and probability tiles bounded at bkv_csz.

        Args:
            block: Current KV-block runtime state.
            bkv_indices: Even-length sequence of unmasked KV chunk indices.
        """
        assert len(bkv_indices) % 2 == 0
        wave_cfg = block.wave_cfg
        bq_starts = list(range(0, block.actual_bq_sz, wave_cfg.sub_bq_csz))
        # Keyed by (kv_head_idx, bq_start); populated on local sub-chunks and
        # popped on the matching merge sub-chunk.
        deferred_sm: dict[tuple[int, int], tuple[Any, Any]] = {}
        deferred_pv: dict[tuple[int, int], Any] = {}

        def _run_softmax(
            entry: _DeferredPendingSoftmax,
        ) -> _DeferredLocalPv | _DeferredMergePv:
            tile_key = (entry.kv_head_idx, entry.bq_start)
            if not entry.is_merge:
                p0, m0, l0 = self._stage2_softmax_local(entry.scores)
                deferred_sm[tile_key] = (m0, l0)
                return _DeferredLocalPv(
                    entry.kv_head_idx, entry.bq_start, p0, entry.v_t
                )
            m0, l0 = deferred_sm.pop(tile_key)
            p1, rescale_prev, rescale_local = self._stage2_softmax_merge(
                entry.scores,
                m0,
                l0,
                self.l_ref.at[*entry.tile_slice],
                self.m_ref.at[*entry.tile_slice],
            )
            return _DeferredMergePv(
                entry.tile_slice,
                entry.kv_head_idx,
                entry.bq_start,
                p1,
                entry.v_t,
                rescale_prev,
                rescale_local,
            )

        def _run_pv(entry: _DeferredLocalPv | _DeferredMergePv) -> None:
            tile_key = (entry.kv_head_idx, entry.bq_start)
            if isinstance(entry, _DeferredLocalPv):
                deferred_pv[tile_key] = self._compute_pv(entry.probs, entry.v_t)
            else:
                pv0 = deferred_pv.pop(tile_key)
                self._stage3_pv_merge(
                    entry.probs,
                    entry.v_t,
                    pv0,
                    entry.rescale_prev,
                    entry.rescale_local,
                    self.acc_ref.at[*entry.tile_slice],
                )

        can_stagger_dual_head = (
            wave_cfg.kv_heads_per_wave == 2 and self.actual_num_kv_heads % 2 == 0
        )
        can_stagger_single_head = (
            self.actual_num_kv_heads == 1
            and wave_cfg.q_tiles_per_wave == 2
            and len(bq_starts) % 2 == 0
        )
        if can_stagger_dual_head or can_stagger_single_head:
            self._run_staggered_deferred(
                block,
                bkv_indices,
                bq_starts,
                pair_kv_heads=can_stagger_dual_head,
                run_softmax=_run_softmax,
                run_pv=_run_pv,
            )
            assert not deferred_sm and not deferred_pv
            return

        waves = _build_deferred_tpv_waves(
            bkv_indices,
            bq_starts,
            self.actual_num_kv_heads,
            wave_cfg.kv_heads_per_wave,
        )
        cur_group: tuple[int, int] | None = None
        kv_cache_local: dict[tuple[bool, int], tuple[Any, Any]] = {}

        def _prepare_wave(wave: Sequence[_TpvWaveItem]) -> Any:
            nonlocal cur_group
            first = wave[0]
            bkv_start = first.bkv_idx * self.bkv_csz
            if cur_group != first.cache_group:
                kv_cache_local.clear()
                cur_group = first.cache_group
            return bkv_start

        def _emit_qk(item: _TpvWaveItem, bkv_start: Any) -> _DeferredPendingSoftmax:
            cache_key = (item.is_merge, item.kv_head_idx)
            cached = kv_cache_local.get(cache_key)
            if cached is None:
                cached = self._load_kv(
                    block, item.kv_head_idx, bkv_start, apply_mask=False
                )
                kv_cache_local[cache_key] = cached
            bk_c, bv_t = cached
            tile_slice, scores = self._compute_qk_tile(
                block, item.kv_head_idx, item.bq_start, bk_c
            )
            return _DeferredPendingSoftmax(
                item.is_merge,
                tile_slice,
                item.kv_head_idx,
                item.bq_start,
                scores,
                bv_t,
            )

        _execute_wave_pipeline(
            waves,
            _prepare_wave,
            _emit_qk,
            _run_softmax,
            _run_pv,
            interleave_slots=wave_cfg.interleave_slots,
        )
        assert not deferred_sm and not deferred_pv

    def _run_staggered_deferred(
        self,
        block: _TpvBlockState,
        bkv_indices: Sequence[Any],
        bq_starts: Sequence[int],
        *,
        pair_kv_heads: bool,
        run_softmax: Callable[
            [_DeferredPendingSoftmax], _DeferredLocalPv | _DeferredMergePv
        ],
        run_pv: Callable[[_DeferredLocalPv | _DeferredMergePv], None],
    ) -> None:
        """Runs two phase-staggered streams with merge-first alternating order.

        Delays stream 1 by one wave relative to stream 0 and flips stream
        execution order every wave so each steady-state wave pairs one merge
        sub-chunk (run first to free its deferred pv0) with one local
        sub-chunk, spreading merge-side VMEM updates across waves instead of
        pairing two merges together, while keeping peak live deferred pv0 at 1.

        Args:
            block: Current KV-block runtime state.
            bkv_indices: Even-length sequence of unmasked KV chunk indices.
            bq_starts: Query tile starting token offsets within the block.
            pair_kv_heads: Whether streams pair KV heads (True) or Q tiles.
            run_softmax: Callback executing stage-2 local/merge softmax.
            run_pv: Callback executing stage-3 local/merge PV.
        """
        stream0, stream1 = _build_staggered_streams(
            bkv_indices,
            bq_starts,
            self.actual_num_kv_heads,
            pair_kv_heads=pair_kv_heads,
        )
        last_qk_use = _compute_last_kv_uses(stream0, stream1)
        kv_cache_local: dict[tuple[int, bool, int], tuple[Any, Any]] = {}
        pending_softmax: list[_DeferredPendingSoftmax | None] = [None, None]
        pending_pv: list[_DeferredLocalPv | _DeferredMergePv | None] = [
            None,
            None,
        ]

        def _emit_qk(
            item: _StaggeredItem, step: int, stream_id: int
        ) -> _DeferredPendingSoftmax:
            bkv_start = item.bkv_idx * self.bkv_csz
            cache_key = (item.group_idx, item.is_merge, item.kv_head_idx)
            is_last = last_qk_use[cache_key] == (step, stream_id)
            cached = (
                kv_cache_local.pop(cache_key, None)
                if is_last
                else kv_cache_local.get(cache_key)
            )
            if cached is None:
                cached = self._load_kv(
                    block, item.kv_head_idx, bkv_start, apply_mask=False
                )
                if not is_last:
                    kv_cache_local[cache_key] = cached
            bk_c, bv_t = cached
            tile_slice, scores = self._compute_qk_tile(
                block, item.kv_head_idx, item.bq_start, bk_c
            )
            return _DeferredPendingSoftmax(
                item.is_merge,
                tile_slice,
                item.kv_head_idx,
                item.bq_start,
                scores,
                bv_t,
            )

        # Run N + 1 active waves plus 2 drain waves (step = 0 .. N + 2).
        for step in range(len(stream0) + 3):
            wave_items = _staggered_wave_items(stream0, stream1, step)
            next_softmax: list[_DeferredPendingSoftmax | None] = [None, None]
            next_pv: list[_DeferredLocalPv | _DeferredMergePv | None] = [
                None,
                None,
            ]
            for stream_id in _staggered_stream_order(step):
                pv_item = pending_pv[stream_id]
                if pv_item is not None:
                    run_pv(pv_item)
                sm_item = pending_softmax[stream_id]
                if sm_item is not None:
                    next_pv[stream_id] = run_softmax(sm_item)
                qk_item = wave_items[stream_id]
                if qk_item is not None:
                    next_softmax[stream_id] = _emit_qk(qk_item, step, stream_id)
            pending_pv = next_pv
            pending_softmax = next_softmax

        assert not kv_cache_local

    def _emit_chunk_range(
        self,
        block: _TpvBlockState,
        start_c: Any,
        end_c: Any,
        *,
        apply_mask: bool,
    ) -> None:
        """Emits IMEM-guarded unrolled loops over KV chunks [start_c, end_c)."""

        def _run_batch(indices: Sequence[Any]) -> None:
            if not apply_mask and len(indices) % 2 == 0:
                self._run_chunks_deferred(block, indices)
            else:
                self._run_chunks(block, indices, apply_mask=apply_mask)

        def _emit_grouped_loop(
            loop_start: Any, loop_count: Any, group_size: int
        ) -> None:
            @pl.loop(0, loop_count, unroll=False)
            def _group_loop(group_idx):
                base = loop_start + group_idx * group_size
                _run_batch([base if k == 0 else base + k for k in range(group_size)])

        def _emit_singles_loop(loop_start: Any, loop_end: Any) -> None:
            @pl.loop(loop_start, loop_end, unroll=False)
            def _single_loop(idx):
                _run_batch([idx])

        def _emit_odd_remainder(rem_base: Any, num_pairs: Any, rem_count: Any) -> None:
            @pl.when(rem_count % 2 == 1)
            def _odd_rem():
                _run_batch([rem_base + num_pairs * 2])

        num_chunks = end_c - start_c
        unroll = (
            1
            if apply_mask
            else _select_tpv_unroll_factor(
                is_v7_plus=self.is_v7_plus,
                bkv_sz=self.bkv_sz,
                bkv_csz=self.bkv_csz,
                single_chunk_wave_count=block.wave_cfg.single_chunk_wave_count,
                head_dim=self.head_dim,
            )
        )
        if unroll == 1:
            _emit_singles_loop(start_c, end_c)
            return

        num_groups = num_chunks // unroll
        _emit_grouped_loop(start_c, num_groups, unroll)
        if unroll == 8:
            rem_start = start_c + num_groups * 8
            rem_count = end_c - rem_start
            num_pairs = rem_count // 2
            _emit_grouped_loop(rem_start, num_pairs, 2)
            _emit_odd_remainder(rem_start, num_pairs, rem_count)
        elif unroll == 4:
            # Keep unroll=4 remainders as singles to preserve the original IMEM
            # footprint instead of emitting a separate deferred-pair loop.
            _emit_singles_loop(start_c + num_groups * 4, end_c)
        else:
            # unroll == 2.
            _emit_odd_remainder(start_c, num_groups, num_chunks)

    def _compute_unmasked_chunk_end(
        self,
        block: _TpvBlockState,
        *,
        num_loops: Any,
        effective_bkv_sz: Any,
    ) -> Any:
        """Returns exclusive index of the last leading unmasked KV chunk."""
        unmasked_end = num_loops
        if not self.skip_kv_mask:
            # Chunk c is fully in-bounds when (c + 1) * bkv_csz <= effective_bkv_sz.
            unmasked_end = jnp.minimum(unmasked_end, effective_bkv_sz // self.bkv_csz)
        if self.use_causal_mask:
            # Chunk c satisfies k <= q_min for every k in chunk c when
            # processed_kv_len + (c + 1) * bkv_csz - 1 <= processed_q_len.
            q_min = block.processed_q_len
            unmasked_end = jnp.minimum(
                unmasked_end,
                jnp.maximum(q_min + 1 - block.processed_kv_len, 0) // self.bkv_csz,
            )
        return unmasked_end


def get_vmem_estimate_bytes(
    actual_num_kv_heads,
    actual_num_q_heads_per_kv_head,
    actual_head_dim,
    bq_sz,
    bkv_sz,
    q_dtype,
    kv_dtype,
    *,
    use_transposed_pv: bool = False,
):
    """Estimates VMEM scratch bytes for the given block sizes and dtypes.

    When use_transposed_pv is True, l_ref and m_ref shrink from 128 lanes to
    _NUM_SUBLANES (8) sublanes per query head-token. Both paths count 32 bits
    per l/m element (exact for transposed FP32 scratch; conservative for BF16).

    Args:
        actual_num_kv_heads: Unpadded KV head count.
        actual_num_q_heads_per_kv_head: Unpadded query heads per KV head.
        actual_head_dim: Unpadded head dimension.
        bq_sz: Query fetch block size in tokens.
        bkv_sz: KV fetch block size in tokens.
        q_dtype: Query tensor dtype.
        kv_dtype: KV cache tensor dtype.
        use_transposed_pv: Whether transposed P @ V scratch layout is used.

    Returns:
        Estimated scratch allocation size in bytes.
    """
    q_packing = get_dtype_packing(q_dtype)
    kv_packing = get_dtype_packing(kv_dtype)
    num_q_heads_per_kv_head = align_to(actual_num_q_heads_per_kv_head, q_packing)
    bkv_stride = cdiv(actual_num_kv_heads * 2, kv_packing)
    if has_bank_conflicts(bkv_stride):
        bkv_stride += 1
    head_dim = align_to(actual_head_dim, 128)
    lm_elements_per_query = _NUM_SUBLANES if use_transposed_pv else _NUM_LANES

    total_bits = (
        # bkv_x2_ref
        (2 * bkv_sz * bkv_stride * kv_packing * head_dim) * (32 // kv_packing)
        +
        # bq_x2_ref + bo_x2_ref
        2
        * (2 * actual_num_kv_heads * bq_sz * num_q_heads_per_kv_head * head_dim)
        * (32 // q_packing)
        +
        # l_ref + m_ref
        2
        * (
            actual_num_kv_heads
            * bq_sz
            * num_q_heads_per_kv_head
            * lm_elements_per_query
        )
        * 32
        +
        # acc_ref
        (actual_num_kv_heads * bq_sz * num_q_heads_per_kv_head * head_dim) * 32
    )
    return cdiv(total_bits, 8)


def get_kv_cache_shape(
    total_num_pages,
    page_size,
    actual_num_kv_heads,
    actual_head_dim,
    kv_dtype,
):
    kv_packing = get_dtype_packing(kv_dtype)
    return (
        total_num_pages,
        page_size,
        align_to(actual_num_kv_heads * 2, kv_packing) // kv_packing,
        kv_packing,
        align_to(actual_head_dim, 128),
    )


def _ragged_paged_attention_kernel(*args, **kwargs):
    distribution_ref = args[3]
    start_seq_idx, end_seq_idx = kwargs["case"].get_range(distribution_ref)

    @pl.loop(start_seq_idx, end_seq_idx)
    def _(seq_idx):
        return _ragged_paged_attention_kernel_loop(
            seq_idx,
            *args,
            **kwargs,
        )


def _ragged_paged_attention_kernel_loop(
    seq_idx,
    # Prefetch
    kv_lens_ref,  # [max_num_seqs]
    page_indices_ref,  # [max_num_seqs * pages_per_seq]
    cu_q_lens_ref,  # [max_num_seqs + 1]
    # TODO: merge these into one so we can save SMEM.
    distribution_ref,  # [3] (decode_end, prefill_end, mixed_end)
    sem_ids_ref,  # [3] (bq_sem_idx, bkv_sem_idx, bo_sem_idx)
    # [4] (bo_sem_0_seq_idx, bo_sem_1_seq_idx, bo_sem_0_bo_idx, bo_sem_1_bo_idx)
    bo_ids_ref,
    # [6] (bkv_sem_0_seq_idx, bkv_sem_1_seq_idx, bkv_sem_0_offset, bkv_sem_1_offset,
    #     bkv_sem_0_sz, bkv_sem_1_sz)
    bkv_update_ids_ref,
    # Input
    # [actual_num_kv_heads, max_num_tokens, num_q_heads_per_kv_head // q_packing,
    #     q_packing, head_dim]
    q_hbm_ref,
    kv_hbm_ref,  # [max_num_tokens, num_kv_heads_x2 // kv_packing, kv_packing, head_dim]
    # [total_num_pages, page_size, num_kv_heads_x2 // kv_packing, kv_packing, head_dim]
    kv_cache_hbm_ref,
    # Output
    # [actual_num_kv_heads, max_num_tokens, num_q_heads_per_kv_head // q_packing,
    #     q_packing, head_dim]
    o_hbm_ref,
    # [total_num_pages, page_size, num_kv_heads_x2 // kv_packing, kv_packing, head_dim]
    updated_kv_cache_hbm_ref,
    # Scratch
    ## Add one extra to handle bank conflicts for strided load if needed.
    # [2, bkv_sz, num_kv_heads_x2 // kv_packing (+ 1), kv_packing, head_dim]
    bkv_x2_ref,
    # [2, actual_num_kv_heads, bq_sz, num_q_heads_per_kv_head // q_packing, q_packing,
    #     head_dim]
    bq_x2_ref,
    # [2, actual_num_kv_heads, bq_sz, num_q_heads_per_kv_head // q_packing, q_packing,
    #     head_dim]
    bo_x2_ref,
    sems,  # [4, 2]
    # Baseline: [H_kv, n_bq, 128]; transposed P @ V: [H_kv, 8, n_bq] (fp32).
    l_ref,
    m_ref,
    # Baseline: [H_kv, n_bq, head_dim]; transposed: [H_kv, head_dim, n_bq].
    acc_ref,
    *,
    use_causal_mask: bool = True,
    skip_kv_mask: bool = False,
    skip_kv_update: bool = False,
    kv_update_only: bool = False,
    sm_scale: float,
    sliding_window: int | None = None,
    soft_cap: float | None = None,
    mask_value: float | None = None,
    q_scale: float | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
    static_q_len: int | None = None,
    bq_sz,  # bq fetch size
    bkv_sz,  # bkv prefetch size
    bq_csz,  # bq compute size
    bkv_csz,  # bkv compute size
    tpu_version: int,
    case: RpaCase = RpaCase.MIXED,
    use_transposed_pv: bool = False,
    debug_mode: bool = False,
):
    assert q_hbm_ref.shape == o_hbm_ref.shape
    assert q_hbm_ref.shape[-1] == kv_cache_hbm_ref.shape[-1]

    if case == RpaCase.DECODE:
        use_causal_mask = False

    out_dtype = acc_ref.dtype
    (
        actual_num_kv_heads,
        max_num_tokens,
        num_q_heads_per_kv_head_per_packing,
        q_packing,
        head_dim,
    ) = q_hbm_ref.shape
    (
        total_num_pages,
        page_size,
        num_kv_heads_x2_per_kv_packing,
        kv_packing,
        _,
    ) = kv_cache_hbm_ref.shape
    bkv_stride = bkv_x2_ref.shape[2]
    assert bkv_stride in (
        num_kv_heads_x2_per_kv_packing,
        num_kv_heads_x2_per_kv_packing + 1,
    )
    max_num_seqs = kv_lens_ref.shape[0]
    num_page_indices = page_indices_ref.shape[0]
    assert num_page_indices % max_num_seqs == 0
    pages_per_seq = num_page_indices // max_num_seqs
    # num_kv_heads_x2 = num_kv_heads_x2_per_kv_packing * kv_packing
    num_q_heads_per_kv_head = num_q_heads_per_kv_head_per_packing * q_packing
    q_dtype = q_hbm_ref.dtype
    kv_dtype = kv_cache_hbm_ref.dtype
    assert o_hbm_ref.dtype == q_dtype
    assert get_dtype_packing(q_dtype) == q_packing
    assert get_dtype_packing(kv_dtype) == kv_packing
    assert head_dim % 128 == 0
    assert bkv_sz % page_size == 0
    bkv_p = bkv_sz // page_size
    start_seq_idx, end_seq_idx = case.get_range(distribution_ref)
    num_seqs = end_seq_idx - start_seq_idx

    q_start = cu_q_lens_ref[seq_idx]
    q_end = cu_q_lens_ref[seq_idx + 1]
    q_len = q_end - q_start
    kv_len = kv_lens_ref[seq_idx]
    kv_q_gap = kv_len - q_len
    cur_seq_start_bkv_idx = 0
    next_seq_start_bkv_idx = 0

    if kv_update_only or sliding_window is not None:
        next_seq_idx = jnp.minimum(seq_idx + 1, end_seq_idx - 1)
        next_q_len = cu_q_lens_ref[next_seq_idx + 1] - cu_q_lens_ref[next_seq_idx]
        next_kv_q_gap = kv_lens_ref[next_seq_idx] - next_q_len
        if kv_update_only:
            # Start at the KV block holding the first new token: the blocks
            # before it hold only cached tokens, which this mode neither reads
            # nor writes. Every new token is written, even with a sliding
            # window.
            cur_seq_start_bkv_idx = kv_q_gap // bkv_sz
            next_seq_start_bkv_idx = next_kv_q_gap // bkv_sz
        else:
            # TODO: can skip by page_size instead of bkv_sz.
            cur_seq_start_bkv_idx = jnp.maximum(kv_q_gap - sliding_window, 0) // bkv_sz
            next_seq_start_bkv_idx = (
                jnp.maximum(next_kv_q_gap - sliding_window, 0) // bkv_sz
            )

    def debug_print(msg, *args):
        if debug_mode:
            pl.debug_print(msg, *args)

    debug_print("[RPA debug] ======= In loop seq_idx={}", seq_idx)
    debug_print("[RPA debug] start_seq_idx={}", start_seq_idx)
    debug_print("[RPA debug] end_seq_idx={}", end_seq_idx)
    debug_print("[RPA debug] num_seqs={}", num_seqs)
    debug_print("[RPA debug] bkv_p={}", bkv_p)
    debug_print("[RPA debug] page_size={}", page_size)
    debug_print("[RPA debug] pages_per_seq={}", pages_per_seq)
    debug_print("[RPA debug] bkv_sz={}", bkv_sz)
    debug_print("[RPA debug] bq_sz={}", bq_sz)
    debug_print(f"[RPA debug] static_q_len={static_q_len}")
    debug_print("[RPA debug] q_start={}", q_start)
    debug_print("[RPA debug] q_end={}", q_end)
    debug_print("[RPA debug] q_len={}", q_len)
    debug_print("[RPA debug] kv_len={}", kv_len)
    debug_print("[RPA debug] kv_q_gap={}", kv_q_gap)
    debug_print(f"[RPA debug] sliding_window={sliding_window}")
    debug_print("[RPA debug] cur_seq_start_bkv_idx={}", cur_seq_start_bkv_idx)
    debug_print("[RPA debug] next_seq_start_bkv_idx={}", next_seq_start_bkv_idx)

    def flash_attention_step1_qk_softmax(
        q,  # [actual_bq_csz * num_q_heads_per_kv_head, head_dim]
        k,  # [bkv_csz, head_dim]
        v,  # [bkv_csz, head_dim]
        l_ref,  # [actual_bq_csz * num_q_heads_per_kv_head, 128]
        m_ref,  # [actual_bq_csz * num_q_heads_per_kv_head, 128]
        *,
        processed_q_len,
        processed_kv_len,
        effective_kv_len,
    ):
        assert len(q.shape) == 2
        assert q.shape[0] % num_q_heads_per_kv_head == 0
        assert q.shape[1] == head_dim
        actual_bq_csz = q.shape[0] // num_q_heads_per_kv_head
        assert k.shape == (bkv_csz, head_dim)
        assert v.shape == (bkv_csz, head_dim)
        assert l_ref.shape == (actual_bq_csz * num_q_heads_per_kv_head, 128)
        assert m_ref.shape == (actual_bq_csz * num_q_heads_per_kv_head, 128)
        assert k.dtype == v.dtype

        # Follow FlashAttention-2 forward pass.
        if q_scale is not None:
            q = q / q_scale
            if jnp.issubdtype(k.dtype, jnp.floating):
                dtype_info = jnp.finfo(k.dtype)
                minval = float(dtype_info.min)
                maxval = float(dtype_info.max)
                q = jnp.clip(q, min=minval, max=maxval)
            q = q.astype(k.dtype)

        s = jnp.matmul(q, k.T, preferred_element_type=jnp.float32).astype(out_dtype)
        s *= sm_scale
        if k_scale is not None:
            s *= k_scale
        if q_scale is not None:
            s *= q_scale
        if soft_cap is not None:
            s = soft_cap * jnp.tanh(s / soft_cap)

        max_kv_len = pages_per_seq * page_size
        int_ty = jnp.int32
        if (
            get_dtype_packing(q_dtype) != 1
            and get_tpu_version() >= 6
            and max_kv_len <= jnp.iinfo(jnp.int16).max
        ):
            int_ty = jnp.int16
        processed_q_len_int = processed_q_len.astype(int_ty)
        processed_kv_len_int = processed_kv_len.astype(int_ty)
        effective_kv_len_int = effective_kv_len.astype(int_ty)
        q_span = processed_q_len_int + (
            lax.broadcasted_iota(jnp.int32, s.shape, 0) // num_q_heads_per_kv_head
        ).astype(int_ty)
        k_span = processed_kv_len_int + lax.broadcasted_iota(int_ty, s.shape, 1)
        v_span = processed_kv_len_int + lax.broadcasted_iota(int_ty, v.shape, 0)

        mask = None
        if use_causal_mask:
            assert not skip_kv_mask
            mask = mask_and(mask, q_span >= k_span)

        if not skip_kv_mask:
            mask = mask_and(mask, k_span < effective_kv_len_int)
            v = jnp.where(v_span < effective_kv_len_int, v, 0.0)

        if sliding_window is not None:
            mask = mask_and(mask, q_span < k_span + sliding_window)

        if mask is not None:
            s = jnp.where(mask, s, cast(float, mask_value))

        s_rowmax = jnp.max(s, axis=1, keepdims=True)
        m_prev = m_ref[...]
        m_curr = jnp.maximum(m_prev, s_rowmax)
        m_ref[...] = m_curr
        p = jnp.exp(s - broadcast_minor(m_curr, s.shape))

        p_rowsum = jnp.sum(p, axis=1, keepdims=True, dtype=out_dtype)
        exp_m_diff = jnp.exp(m_prev - m_curr)
        l_prev = l_ref[...]
        l_ref[...] = exp_m_diff * l_prev + p_rowsum

        return p, v, exp_m_diff

    def flash_attention_step2_pv(
        p,  # [actual_bq_csz * num_q_heads_per_kv_head, bkv_csz]
        v,  # [bkv_csz, head_dim]
        exp_m_diff,  # [actual_bq_csz * num_q_heads_per_kv_head, 128]
        o_ref,  # [actual_bq_csz * num_q_heads_per_kv_head, head_dim]
    ):
        assert len(p.shape) == 2
        assert p.shape[0] % num_q_heads_per_kv_head == 0
        assert p.shape[1] == bkv_csz
        actual_bq_csz = p.shape[0] // num_q_heads_per_kv_head
        assert v.shape == (bkv_csz, head_dim)
        assert exp_m_diff.shape == (actual_bq_csz * num_q_heads_per_kv_head, 128)
        assert o_ref.shape == (actual_bq_csz * num_q_heads_per_kv_head, head_dim)
        pv = jnp.matmul(p, v, preferred_element_type=jnp.float32).astype(out_dtype)
        if v_scale is not None:
            pv *= v_scale
        o_prev = o_ref[...]
        o_ref[...] = broadcast_minor(exp_m_diff, o_prev.shape) * o_prev + pv

    def _async_copy(src, dst, sem, wait):
        if debug_mode:
            # Skip DMA if debug mode is enabled.
            return
        cp = pltpu.make_async_copy(src, dst, sem)
        if wait:
            cp.wait()
        else:
            cp.start()

    def _fetch_bkv(seq_idx, bkv_idx, bkv_sem_idx, *, wait=False):
        sem = sems.at[0, bkv_sem_idx]
        vmem_ref = bkv_x2_ref.at[bkv_sem_idx, :, :num_kv_heads_x2_per_kv_packing]

        cache_hbm_shape = kv_cache_hbm_ref.shape
        cache_hbm_ref = kv_cache_hbm_ref.reshape(
            cache_hbm_shape[0] * cache_hbm_shape[1], *cache_hbm_shape[2:]
        )
        kv_len = kv_lens_ref[seq_idx]
        kv_len_start = bkv_idx * bkv_sz
        kv_p_start = bkv_idx * bkv_p
        q_start = cu_q_lens_ref[seq_idx]
        q_end = cu_q_lens_ref[seq_idx + 1]
        q_len = q_end - q_start

        kv_left = kv_len - kv_len_start
        if skip_kv_update:
            # KV-sharing layer: the target layer already wrote all kv (including
            # the current step's tokens) into the shared cache, so fetch every
            # token from the cache and write nothing back (bkv_sz_frm_new == 0,
            # so update_sz == 0 and start_update_kv_cache is never triggered).
            kv_left_frm_cache = kv_left
        else:
            kv_left_frm_cache = jnp.maximum(kv_left - q_len, 0)
        kv_left_frm_new = kv_left - kv_left_frm_cache

        bkv_sz_frm_cache = jnp.minimum(kv_left_frm_cache, bkv_sz)
        bkv_sz_frm_new = jnp.minimum(bkv_sz - bkv_sz_frm_cache, kv_left_frm_new)
        page_indices_offset = seq_idx * pages_per_seq + kv_p_start

        debug_print(
            f"[RPA debug] -----------{'wait' if wait else 'start'}_fetch_bkv-----------"
        )
        debug_print("[RPA debug] seq_idx={}", seq_idx)
        debug_print("[RPA debug] bkv_idx={}", bkv_idx)
        debug_print("[RPA debug] bkv_sem_idx={}", bkv_sem_idx)
        debug_print("[RPA debug] kv_len_start={}", kv_len_start)
        debug_print("[RPA debug] kv_p_start={}", kv_p_start)
        debug_print("[RPA debug] kv_left={}", kv_left)
        debug_print("[RPA debug] kv_left_frm_cache={}", kv_left_frm_cache)
        debug_print("[RPA debug] kv_left_frm_new={}", kv_left_frm_new)
        debug_print("[RPA debug] bkv_sz_frm_cache={}", bkv_sz_frm_cache)
        debug_print("[RPA debug] bkv_sz_frm_new={}", bkv_sz_frm_new)
        debug_print("[RPA debug] page_indices_offset={}", page_indices_offset)

        if not wait:
            # Make sure the current bkv buffer is safe to overwrite.
            wait_update_kv_cache(bkv_sem_idx)

            # Fetch effective kv from kv cache. To pipeline multiple DMA calls, we
            # utilize static for loop instead of dynamic for loop. kv_update_only
            # skips it: the cached tokens in this block are neither attended nor
            # written back (the write starts at the first new token).
            for i in range(0 if kv_update_only else bkv_p):
                # Ensure only effective kvs are copied.
                sz = jnp.clip(kv_left_frm_cache - i * page_size, 0, page_size)
                # If the page index is out of bound, we set page_idx to the last page.
                # And there will be no copy since sz will be 0.
                page_idx = jnp.minimum(page_indices_offset + i, num_page_indices - 1)
                _async_copy(
                    cache_hbm_ref.at[pl.ds(page_indices_ref[page_idx] * page_size, sz)],
                    vmem_ref.at[pl.ds(i * page_size, sz)],
                    sem,
                    wait=False,
                )
                debug_print("[RPA debug] loop_body i={}, sz={}", i, sz)

            new_kv_len_start = q_end - kv_left_frm_new
            debug_print("[RPA debug] new_kv_len_start={}", new_kv_len_start)
            _async_copy(
                kv_hbm_ref.at[pl.ds(new_kv_len_start, bkv_sz_frm_new)],
                vmem_ref.at[pl.ds(bkv_sz_frm_cache, bkv_sz_frm_new)],
                sem,
                wait,
            )
        else:
            fetched_sz = bkv_sz_frm_new
            if not kv_update_only:
                fetched_sz += bkv_sz_frm_cache
            dst = vmem_ref.at[pl.ds(0, fetched_sz)]
            _async_copy(
                src=dst,
                dst=dst,
                sem=sem,
                wait=True,
            )
        return kv_len_start + bkv_sz_frm_cache, bkv_sz_frm_new

    def _update_kv_cache(seq_idx, bkv_sem_idx, offset, update_sz, *, wait=False):
        sem = sems.at[3, bkv_sem_idx]
        vmem_ref = bkv_x2_ref.at[bkv_sem_idx, :, :num_kv_heads_x2_per_kv_packing]
        bkv_id = offset // bkv_sz
        kv_p_start = offset // page_size
        kv_p_end = cdiv(offset + update_sz, page_size)
        ignore = offset % page_size
        p_ignore = kv_p_start - bkv_id * bkv_p
        page_indices_offset = seq_idx * pages_per_seq + kv_p_start

        cache_hbm_shape = updated_kv_cache_hbm_ref.shape
        cache_hbm_ref = updated_kv_cache_hbm_ref.reshape(
            cache_hbm_shape[0] * cache_hbm_shape[1], *cache_hbm_shape[2:]
        )

        debug_print(
            "[RPA debug]"
            f" -----------{'wait' if wait else 'start'}_update_kv_cache-----------"
        )
        debug_print("[RPA debug] seq_idx={}", seq_idx)
        debug_print("[RPA debug] bkv_sem_idx={}", bkv_sem_idx)
        debug_print("[RPA debug] offset={}", offset)
        debug_print("[RPA debug] update_sz={}", update_sz)
        debug_print("[RPA debug] bkv_id={}", bkv_id)
        debug_print("[RPA debug] kv_p_start={}", kv_p_start)
        debug_print("[RPA debug] kv_p_end={}", kv_p_end)
        debug_print("[RPA debug] ignore={}", ignore)
        debug_print("[RPA debug] p_ignore={}", p_ignore)
        debug_print("[RPA debug] page_indices_offset={}", page_indices_offset)

        def loop_body(i, states):
            update_sz, ignore = states
            sz = jnp.minimum(page_size - ignore, update_sz)

            _async_copy(
                vmem_ref.at[pl.ds((p_ignore + i) * page_size + ignore, sz)],
                cache_hbm_ref.at[
                    pl.ds(
                        page_indices_ref[page_indices_offset + i] * page_size + ignore,
                        sz,
                    )
                ],
                sem,
                wait,
            )
            debug_print("[RPA debug] loop_body i={}, sz={}", i, sz)
            return update_sz - sz, 0

        if not wait:
            lax.fori_loop(
                0,
                kv_p_end - kv_p_start,
                loop_body,
                (update_sz, ignore),  # total transfer size
                unroll=False,
            )
        else:
            dst = cache_hbm_ref.at[pl.ds(0, update_sz)]
            _async_copy(
                src=dst,
                dst=dst,
                sem=sem,
                wait=True,
            )

    def _fetch_bq(seq_idx, bq_idx, bq_sem_idx, *, wait=False):
        sem = sems.at[1, bq_sem_idx]
        vmem_ref = bq_x2_ref.at[bq_sem_idx]
        q_len_start = cu_q_lens_ref[seq_idx] + bq_idx * bq_sz
        q_end = cu_q_lens_ref[seq_idx + 1]
        sz = jnp.minimum(bq_sz, q_end - q_len_start)

        debug_print(
            f"[RPA debug] -----------{'wait' if wait else 'start'}_fetch_bq-----------"
        )
        debug_print("[RPA debug] seq_idx={}", seq_idx)
        debug_print("[RPA debug] bq_idx={}", bq_idx)
        debug_print("[RPA debug] bq_sem_idx={}", bq_sem_idx)
        debug_print("[RPA debug] q_len_start={}", q_len_start)
        debug_print("[RPA debug] q_end={}", q_end)
        debug_print("[RPA debug] sz={}", sz)

        _async_copy(
            q_hbm_ref.at[:, pl.ds(q_len_start, sz)],
            vmem_ref.at[:, pl.ds(0, sz)],
            sem,
            wait,
        )

    def _send_bo(seq_idx, bo_idx, bo_sem_idx, *, wait=False):
        sem = sems.at[2, bo_sem_idx]
        vmem_ref = bo_x2_ref.at[bo_sem_idx]
        q_len_start = cu_q_lens_ref[seq_idx] + bo_idx * bq_sz
        q_end = cu_q_lens_ref[seq_idx + 1]
        sz = jnp.minimum(bq_sz, q_end - q_len_start)

        debug_print(
            f"[RPA debug] -----------{'wait' if wait else 'start'}_send_bo-----------"
        )
        debug_print("[RPA debug] seq_idx={}", seq_idx)
        debug_print("[RPA debug] bo_idx={}", bo_idx)
        debug_print("[RPA debug] bo_sem_idx={}", bo_sem_idx)
        debug_print("[RPA debug] q_len_start={}", q_len_start)
        debug_print("[RPA debug] q_end={}", q_end)
        debug_print("[RPA debug] sz={}", sz)

        _async_copy(
            vmem_ref.at[:, pl.ds(0, sz)],
            o_hbm_ref.at[:, pl.ds(q_len_start, sz)],
            sem,
            wait,
        )

    def start_fetch_bkv(seq_idx, bkv_idx, bkv_sem_idx):
        return _fetch_bkv(seq_idx, bkv_idx, bkv_sem_idx)

    def wait_fetch_bkv(seq_idx, bkv_idx, bkv_sem_idx):
        return _fetch_bkv(seq_idx, bkv_idx, bkv_sem_idx, wait=True)

    def start_fetch_bq(seq_idx, bq_idx, bq_sem_idx):
        return _fetch_bq(seq_idx, bq_idx, bq_sem_idx)

    def wait_fetch_bq(seq_idx, bq_idx, bq_sem_idx):
        return _fetch_bq(seq_idx, bq_idx, bq_sem_idx, wait=True)

    def start_send_bo(seq_idx, bo_idx, bo_sem_idx):
        bo_ids_ref[bo_sem_idx] = seq_idx
        bo_ids_ref[bo_sem_idx + 2] = bo_idx
        _send_bo(seq_idx, bo_idx, bo_sem_idx)

    def wait_send_bo(bo_sem_idx):
        old_seq_idx = bo_ids_ref[bo_sem_idx]
        old_bo_idx = bo_ids_ref[bo_sem_idx + 2]

        @pl.when(jnp.logical_and(start_seq_idx <= old_seq_idx, old_seq_idx <= seq_idx))
        def _():
            _send_bo(old_seq_idx, old_bo_idx, bo_sem_idx, wait=True)

    def start_update_kv_cache(seq_idx, bkv_sem_idx, offset, update_sz):
        bkv_update_ids_ref[bkv_sem_idx] = seq_idx
        bkv_update_ids_ref[bkv_sem_idx + 2] = offset
        bkv_update_ids_ref[bkv_sem_idx + 4] = update_sz
        _update_kv_cache(seq_idx, bkv_sem_idx, offset, update_sz)

    def wait_update_kv_cache(bkv_sem_idx):
        update_sz = bkv_update_ids_ref[bkv_sem_idx + 4]

        @pl.when(update_sz > 0)
        def _():
            seq_idx = bkv_update_ids_ref[bkv_sem_idx]
            offset = bkv_update_ids_ref[bkv_sem_idx + 2]
            bkv_update_ids_ref[bkv_sem_idx + 4] = 0
            _update_kv_cache(seq_idx, bkv_sem_idx, offset, update_sz, wait=True)

    def strided_load(ref, start, sz, step, *, dtype=None):
        assert get_dtype_packing(ref.dtype) == 1
        assert len(ref.shape) == 2
        r, l = ref.shape  # noqa
        assert l % 128 == 0
        folds = l // 128
        ref = ref.reshape(r * folds, 128)
        start *= folds
        sz *= folds
        step *= folds
        assert sz % step == 0
        vec = jnp.concat(
            [ref[pl.ds(start + i, sz // step, step)] for i in range(folds)], axis=1
        )
        if dtype is not None:
            vec = pltpu.bitcast(vec, dtype)
        return vec

    def strided_store(ref, start, sz, step, val):
        assert get_dtype_packing(ref.dtype) == 1
        assert ref.dtype == val.dtype
        assert len(ref.shape) == 2
        r, l = ref.shape  # noqa
        assert l % 128 == 0
        assert start + sz <= r
        folds = l // 128
        ref = ref.reshape(r * folds, 128)
        start *= folds
        sz *= folds
        step *= folds
        assert sz % step == 0
        assert val.shape == (sz // step, l)
        for i in range(folds):
            ref[pl.ds(start + i, sz // step, step)] = val[:, i * 128 : (i + 1) * 128]

    def load_bq(bq_sem_idx, kv_head_idx, start, sz):
        q_ref = (
            bq_x2_ref.bitcast(jnp.uint32)
            .at[bq_sem_idx, kv_head_idx]
            .reshape(bq_sz * num_q_heads_per_kv_head_per_packing, head_dim)
        )
        start *= num_q_heads_per_kv_head_per_packing
        sz *= num_q_heads_per_kv_head_per_packing
        return strided_load(q_ref, start, sz, 1, dtype=q_dtype)

    def load_bkv(bkv_sem_idx, kv_head_idx, start, sz):
        start *= bkv_stride
        sz *= bkv_stride
        step = bkv_stride
        kv_ref = (
            bkv_x2_ref.bitcast(jnp.uint32)
            .at[bkv_sem_idx]
            .reshape(bkv_sz * step, head_dim)
        )

        if kv_packing == 1:
            start += kv_head_idx * 2
            k = strided_load(kv_ref, start, sz, step, dtype=kv_dtype)
            v = strided_load(kv_ref, start + 1, sz, step, dtype=kv_dtype)
            k = pltpu.bitcast(k, kv_dtype)
            v = pltpu.bitcast(v, kv_dtype)
            return k, v

        num_kv_per_load = kv_packing // 2
        offset = kv_head_idx // num_kv_per_load
        kv_idx_in_load = kv_head_idx % num_kv_per_load
        kv = strided_load(kv_ref, start + offset, sz, step)
        bitwidth = 32 // kv_packing
        repack_ty = jnp.dtype(f"uint{bitwidth}")
        k = kv >> (kv_idx_in_load * 2 * bitwidth)
        v = k >> bitwidth
        k = pltpu.bitcast(k.astype(repack_ty), kv_dtype)
        v = pltpu.bitcast(v.astype(repack_ty), kv_dtype)
        return k, v

    def broadcast_minor(src, shape):
        if src.shape == shape:
            return src
        assert src.shape[:-1] == shape[:-1]
        assert src.shape[-1] % 128 == 0
        target_minor = align_to(shape[-1], src.shape[-1])
        # no-op concatenation.
        return jnp.concatenate(
            [src for _ in range(target_minor // src.shape[-1])], axis=-1
        )[..., : shape[-1]]

    def mask_and(mask, new_mask):
        if mask is None:
            return new_mask
        return jnp.logical_and(mask, new_mask)

    tpv_runner: _TpvKernelRunner | None = None
    if use_transposed_pv:
        tpv_runner = _TpvKernelRunner(
            actual_num_kv_heads=actual_num_kv_heads,
            num_q_heads_per_kv_head=num_q_heads_per_kv_head,
            num_q_heads_per_kv_head_per_packing=(num_q_heads_per_kv_head_per_packing),
            head_dim=head_dim,
            bq_sz=bq_sz,
            bkv_sz=bkv_sz,
            bkv_csz=bkv_csz,
            q_packing=q_packing,
            q_dtype=q_dtype,
            kv_dtype=kv_dtype,
            out_dtype=out_dtype,
            tpu_version=tpu_version,
            mask_int_dtype=_select_tpv_mask_int_dtype(
                q_dtype, tpu_version, pages_per_seq * page_size, sliding_window
            ),
            mask_value=_compute_tpv_mask_value(mask_value, out_dtype),
            use_causal_mask=use_causal_mask,
            skip_kv_mask=skip_kv_mask,
            sm_scale=sm_scale,
            sliding_window=sliding_window,
            soft_cap=soft_cap,
            q_scale=q_scale,
            k_scale=k_scale,
            v_scale=v_scale,
            l_ref=l_ref,
            m_ref=m_ref,
            acc_ref=acc_ref,
            bo_x2_ref=bo_x2_ref,
            load_bq=load_bq,
            load_bkv=load_bkv,
            strided_store=strided_store,
            mask_and=mask_and,
        )

    def process(static_q_len=None):
        if static_q_len is None:
            actual_bq_sz = bq_sz
            num_bq = cdiv(q_len, actual_bq_sz)
        else:
            actual_bq_sz = min(bq_sz, static_q_len)
            num_bq = cdiv(static_q_len, actual_bq_sz)
        if kv_update_only:
            # No queries are read, so one pass over the KV blocks writes them all.
            num_bq = 1

        actual_bq_csz = min(bq_csz, actual_bq_sz)

        def get_next_bq_ids(seq_idx, bq_idx, bq_sem_idx):
            next_bq_idx = bq_idx + 1
            is_last_bq = next_bq_idx == num_bq
            next_bq_idx = lax.select(is_last_bq, 0, next_bq_idx)
            next_seq_idx = lax.select(is_last_bq, seq_idx + 1, seq_idx)
            next_bq_sem_idx = lax.select(bq_sem_idx == 0, 1, 0)
            return next_seq_idx, next_bq_idx, next_bq_sem_idx

        def get_next_bkv_ids(seq_idx, bq_idx, bkv_idx, bkv_sem_idx, *, num_bkv):
            next_bkv_idx = bkv_idx + 1
            is_last_bkv = next_bkv_idx == num_bkv
            next_bq_idx = lax.select(is_last_bkv, bq_idx + 1, bq_idx)
            is_last_bq = next_bq_idx == num_bq
            next_bq_idx = lax.select(is_last_bq, 0, next_bq_idx)
            next_seq_idx = lax.select(is_last_bq, seq_idx + 1, seq_idx)
            next_bkv_sem_idx = lax.select(bkv_sem_idx == 0, 1, 0)

            next_bq_start_bkv_idx = 0
            if sliding_window is not None:
                next_bq_start_bkv_idx = (
                    jnp.maximum(
                        kv_q_gap + (bq_idx + 1) * actual_bq_sz - sliding_window, 0
                    )
                    // bkv_sz
                )
            next_bkv_idx = lax.select(is_last_bkv, next_bq_start_bkv_idx, next_bkv_idx)
            next_bkv_idx = lax.select(is_last_bq, next_seq_start_bkv_idx, next_bkv_idx)
            return next_seq_idx, next_bq_idx, next_bkv_idx, next_bkv_sem_idx

        @pl.loop(0, num_bq, unroll=False)
        def compute_with_bq(bq_idx):
            if not kv_update_only:
                # Re-initialize l, m, acc to 0 before bkv loop.
                l_ref[...] = jnp.full_like(l_ref, 0.0)
                m_ref[...] = jnp.full_like(m_ref, -jnp.inf)
                acc_ref[...] = jnp.full_like(acc_ref, 0.0)

            bq_sem_idx = sem_ids_ref[0]
            next_seq_idx, next_bq_idx, next_bq_sem_idx = get_next_bq_ids(
                seq_idx, bq_idx, bq_sem_idx
            )

            processed_q_len = kv_q_gap + bq_idx * actual_bq_sz
            start_bkv_idx = 0
            if kv_update_only:
                start_bkv_idx = cur_seq_start_bkv_idx
            elif sliding_window is not None:
                # Recalculate the start_bkv_idx based on the processed_q_len.
                start_bkv_idx = (
                    jnp.maximum(processed_q_len - sliding_window, 0) // bkv_sz
                )
            if use_causal_mask and not kv_update_only:
                effective_kv_len = jnp.minimum(kv_len, processed_q_len + actual_bq_sz)
            else:
                effective_kv_len = kv_len
            end_bkv_idx = cdiv(effective_kv_len, bkv_sz)

            if not kv_update_only:
                # Prefetch next bq
                @pl.when(next_seq_idx < end_seq_idx)
                def prefetch_next_bq():
                    sem_ids_ref[0] = next_bq_sem_idx
                    start_fetch_bq(next_seq_idx, next_bq_idx, next_bq_sem_idx)

            @pl.loop(start_bkv_idx, end_bkv_idx, unroll=False)
            def compute_with_bkv(bkv_idx):
                assert bkv_sz % kv_packing == 0

                # Get next bkv ids.
                bkv_sem_idx = sem_ids_ref[1]
                next_seq_idx, _, next_bkv_idx, next_bkv_sem_idx = get_next_bkv_ids(
                    seq_idx, bq_idx, bkv_idx, bkv_sem_idx, num_bkv=end_bkv_idx
                )
                processed_kv_len = bkv_idx * bkv_sz

                # Prefetch next bkv
                @pl.when(next_seq_idx < end_seq_idx)
                def prefetch_next_bkv():
                    sem_ids_ref[1] = next_bkv_sem_idx
                    start_fetch_bkv(next_seq_idx, next_bkv_idx, next_bkv_sem_idx)

                if not kv_update_only:
                    # Wait for cur bq if not ready yet
                    @pl.when(bkv_idx == start_bkv_idx)
                    def wait_cur_bq():
                        wait_fetch_bq(seq_idx, bq_idx, bq_sem_idx)

                # Wait for cur bkv
                offset, update_sz = wait_fetch_bkv(seq_idx, bkv_idx, bkv_sem_idx)

                # Start updating bkv to kv cache if applicable.
                # Only needed in last bq loop.
                @pl.when(jnp.logical_and(update_sz > 0, bq_idx == num_bq - 1))
                def update_cur_bkv_to_cache():
                    start_update_kv_cache(seq_idx, bkv_sem_idx, offset, update_sz)

                debug_print("[RPA debug] -----------flash attention-----------")
                debug_print("[RPA debug] seq_idx={}", seq_idx)
                debug_print("[RPA debug] bq_idx={}", bq_idx)
                debug_print("[RPA debug] bkv_idx={}", bkv_idx)
                if debug_mode or kv_update_only:
                    # Skip flash attention in debug mode and kv_update_only mode.
                    return

                # Flash attention with cur bkv and bq
                effective_bkv_sz = jnp.minimum(
                    effective_kv_len - bkv_idx * bkv_sz, bkv_sz
                )
                effective_bkv_sz = jnp.maximum(effective_bkv_sz, 0)

                num_loops = cdiv(effective_bkv_sz, bkv_csz)

                if tpv_runner is not None:
                    tpv_runner.run_bkv_block(
                        bq_sem_idx=bq_sem_idx,
                        bkv_sem_idx=bkv_sem_idx,
                        actual_bq_sz=actual_bq_sz,
                        actual_bq_csz=actual_bq_csz,
                        processed_q_len=processed_q_len,
                        processed_kv_len=processed_kv_len,
                        effective_kv_len=effective_kv_len,
                        effective_bkv_sz=effective_bkv_sz,
                        num_loops=num_loops,
                    )
                    return

                @pl.loop(0, num_loops, unroll=False)
                def attention_loop(idx):
                    prev_lm_slice = None
                    prev_p = None
                    prev_v = None
                    prev_exp_m_diff = None
                    bkv_start = idx * bkv_csz

                    for bq_start in range(0, actual_bq_sz, actual_bq_csz):
                        for kv_head_idx in range(actual_num_kv_heads):
                            bk_c, bv_c = load_bkv(
                                bkv_sem_idx,
                                kv_head_idx,
                                bkv_start,
                                bkv_csz,
                            )
                            bq_c = load_bq(
                                bq_sem_idx, kv_head_idx, bq_start, actual_bq_csz
                            )

                            lm_slice_start = bq_start * num_q_heads_per_kv_head
                            lm_slice_size = actual_bq_csz * num_q_heads_per_kv_head
                            lm_slice = (
                                kv_head_idx,
                                pl.ds(lm_slice_start, lm_slice_size),
                            )

                            # FlashAttn is divided into
                            # `flash_attention_step1_qk_softmax` and
                            # `flash_attention_step2_pv` to pipeline the computation.
                            # `step2_pv` for the previous KV head, which depends on the
                            # softmax output, is overlapped with `step1_qk_softmax` for
                            # the current KV head, reducing overall wait times.
                            cur_p, cur_v, cur_exp_m_diff = (
                                flash_attention_step1_qk_softmax(
                                    bq_c,
                                    bk_c,
                                    bv_c,
                                    l_ref.at[*lm_slice],
                                    m_ref.at[*lm_slice],
                                    processed_q_len=processed_q_len + bq_start,
                                    processed_kv_len=processed_kv_len + bkv_start,
                                    effective_kv_len=effective_kv_len,
                                )
                            )
                            if prev_lm_slice is not None:
                                flash_attention_step2_pv(
                                    prev_p,
                                    prev_v,
                                    prev_exp_m_diff,
                                    acc_ref.at[*prev_lm_slice],
                                )
                            prev_lm_slice = lm_slice
                            prev_p = cur_p
                            prev_v = cur_v
                            prev_exp_m_diff = cur_exp_m_diff

                    # Execute pv of last iteration.
                    assert prev_lm_slice is not None
                    flash_attention_step2_pv(
                        prev_p,
                        prev_v,
                        prev_exp_m_diff,
                        acc_ref.at[*prev_lm_slice],
                    )

            if kv_update_only:
                # Leave the output unwritten.
                return

            if tpv_runner is not None:
                # Wait before the chunked store loop so TPV writes directly
                # into bo_x2_ref without holding the entire output in VREGs
                # (unlike baseline, which overlaps full-buffer normalization
                # with wait_send_bo).
                bo_sem_idx = sem_ids_ref[2]
                sem_ids_ref[2] = lax.select(bo_sem_idx == 0, 1, 0)
                wait_send_bo(bo_sem_idx)
                tpv_runner.store_output(
                    bo_sem_idx=bo_sem_idx,
                    actual_bq_sz=actual_bq_sz,
                    actual_bq_csz=actual_bq_csz,
                )
            else:
                # Load acc and calculate final output.
                acc = acc_ref[...]
                l = broadcast_minor(l_ref[...], acc.shape)  # noqa
                out = (
                    acc * pl.reciprocal(l, approx=True)
                    if (l.dtype == jnp.float32 and out_dtype != jnp.float32)
                    else lax.div(acc, l)
                ).astype(out_dtype)

                # Wait for previous bo to be fully sent before storing new bo.
                bo_sem_idx = sem_ids_ref[2]
                sem_ids_ref[2] = lax.select(bo_sem_idx == 0, 1, 0)
                wait_send_bo(bo_sem_idx)

                # Store output from acc to bo.
                out_ref = (
                    bo_x2_ref.at[bo_sem_idx]
                    .bitcast(jnp.int32)
                    .reshape(
                        actual_num_kv_heads
                        * bq_sz
                        * num_q_heads_per_kv_head_per_packing,
                        head_dim,
                    )
                )
                out = pltpu.bitcast(out, out_ref.dtype).reshape(out_ref.shape)
                strided_store(out_ref, 0, out_ref.shape[0], 1, out)

            # Send cur bo
            start_send_bo(seq_idx, bq_idx, bo_sem_idx)

    ### ------- Kernel start ------- ###

    @pl.when(seq_idx == start_seq_idx)
    def prologue():
        if not kv_update_only:
            start_fetch_bq(seq_idx=start_seq_idx, bq_idx=0, bq_sem_idx=0)
        start_fetch_bkv(
            seq_idx=start_seq_idx, bkv_idx=cur_seq_start_bkv_idx, bkv_sem_idx=0
        )

    @pl.when(jnp.logical_and(start_seq_idx <= seq_idx, seq_idx < end_seq_idx))
    def pipeline():
        process(static_q_len=static_q_len)

    @pl.when(seq_idx == end_seq_idx - 1)
    def epilogue():
        for i in range(2):
            if not kv_update_only:
                wait_send_bo(bo_sem_idx=i)
            wait_update_kv_cache(bkv_sem_idx=i)

    ### ------- Kernel end ------- ###


def has_bank_conflicts(stride, distance=24, num_banks=32):
    banks = set()
    for i in range(distance):
        bank = (i * stride) % num_banks
        if bank in banks:
            return True
        banks.add(bank)
    return False


def merge_kv(
    k: jax.Array,  # [max_num_tokens, actual_num_kv_heads, actual_head_dim],
    v: jax.Array,  # [max_num_tokens, actual_num_kv_heads, actual_head_dim],
):
    assert k.shape == v.shape
    assert k.dtype == v.dtype
    max_num_tokens, actual_num_kv_heads, actual_head_dim = k.shape
    kv_packing = get_dtype_packing(k.dtype)
    actual_num_kv_heads_x2 = actual_num_kv_heads * 2
    num_kv_heads_x2 = align_to(actual_num_kv_heads_x2, kv_packing)

    head_dim = align_to(actual_head_dim, 128)
    kv = jnp.pad(
        jnp.concat([k, v], axis=-1).reshape(
            max_num_tokens, actual_num_kv_heads_x2, actual_head_dim
        ),
        (
            (0, 0),
            (0, num_kv_heads_x2 - actual_num_kv_heads_x2),
            (0, head_dim - actual_head_dim),
        ),
        constant_values=0,
    ).reshape(
        max_num_tokens,
        num_kv_heads_x2 // kv_packing,
        kv_packing,
        head_dim,
    )
    return kv


def prepare_inputs(
    q: jax.Array,  # [max_num_tokens, actual_num_q_heads, actual_head_dim],
    k: jax.Array,  # [max_num_tokens, actual_num_kv_heads, actual_head_dim],
    v: jax.Array,  # [max_num_tokens, actual_num_kv_heads, actual_head_dim],
    *,
    fuse_non_tiling_axis_swap: bool | None = None,
):
    if fuse_non_tiling_axis_swap is None:
        fuse_non_tiling_axis_swap = envs.USE_RPA_PIPELINED_DMA_STAGING
    max_num_tokens, actual_num_q_heads, actual_head_dim = q.shape
    actual_num_kv_heads = k.shape[1]
    assert actual_num_q_heads % actual_num_kv_heads == 0
    actual_num_q_heads_per_kv_head = actual_num_q_heads // actual_num_kv_heads
    q_packing = get_dtype_packing(q.dtype)
    num_q_heads_per_kv_head = align_to(actual_num_q_heads_per_kv_head, q_packing)
    head_dim = align_to(actual_head_dim, 128)
    q_reshaped = jnp.pad(
        q.reshape(
            max_num_tokens,
            actual_num_kv_heads,
            actual_num_q_heads_per_kv_head,
            actual_head_dim,
        ),
        (
            (0, 0),
            (0, 0),
            (0, num_q_heads_per_kv_head - actual_num_q_heads_per_kv_head),
            (0, head_dim - actual_head_dim),
        ),
        constant_values=0,
    ).reshape(
        max_num_tokens,
        actual_num_kv_heads,
        num_q_heads_per_kv_head // q_packing,
        q_packing,
        head_dim,
    )
    if not fuse_non_tiling_axis_swap:  # noqa: SIM108 (one comment per path)
        # Legacy path: Separate query axis swap emitting
        # xlu.transpose (Transpose::Execute).
        q = q_reshaped.swapaxes(0, 1)
    else:
        # Fused DMA layout path: Leave query in token-major layout
        # [max_num_tokens, actual_num_kv_heads, ...] and carry axis permutation
        # directly in Pallas strided DMA descriptors.
        q = q_reshaped
    # TODO: Add kv quantization here.
    kv = merge_kv(k, v)
    return q, kv


def prepare_outputs(
    # [actual_num_kv_heads, max_num_tokens, num_q_heads_per_kv_head // q_packing,
    #     q_packing, head_dim]
    out,
    actual_num_q_heads_per_kv_head: int,
    actual_head_dim: int,
    *,
    fuse_non_tiling_axis_swap: bool | None = None,
):
    if fuse_non_tiling_axis_swap is None:
        fuse_non_tiling_axis_swap = envs.USE_RPA_PIPELINED_DMA_STAGING
    if not fuse_non_tiling_axis_swap:
        (
            actual_num_kv_heads,
            max_num_tokens,
            num_q_heads_per_kv_head_per_q_packing,
            q_packing,
            head_dim,
        ) = out.shape
        actual_num_q_heads = actual_num_q_heads_per_kv_head * actual_num_kv_heads
        return (
            out.swapaxes(0, 1)
            .reshape(
                max_num_tokens,
                actual_num_kv_heads,
                num_q_heads_per_kv_head_per_q_packing * q_packing,
                head_dim,
            )[:, :, :actual_num_q_heads_per_kv_head, :actual_head_dim]
            .reshape(max_num_tokens, actual_num_q_heads, actual_head_dim)
        )
    else:
        # Direct reshape without redundant inverse axis swap
        (
            max_num_tokens,
            actual_num_kv_heads,
            num_q_heads_per_kv_head_per_q_packing,
            q_packing,
            head_dim,
        ) = out.shape
        actual_num_q_heads = actual_num_q_heads_per_kv_head * actual_num_kv_heads
        return out.reshape(
            max_num_tokens,
            actual_num_kv_heads,
            num_q_heads_per_kv_head_per_q_packing * q_packing,
            head_dim,
        )[:, :, :actual_num_q_heads_per_kv_head, :actual_head_dim].reshape(
            max_num_tokens, actual_num_q_heads, actual_head_dim
        )


# Expect to run this validation during runtime.
def dynamic_validate_inputs(
    queries: jax.Array,  # [max_num_tokens, actual_num_q_heads, actual_head_dim]
    keys: jax.Array,  # [max_num_tokens, actual_num_kv_heads, actual_head_dim]
    values: jax.Array,  # [max_num_tokens, actual_num_kv_heads, actual_head_dim]
    # [total_num_pages, page_size, num_kv_heads_x2 // kv_packing, kv_packing, head_dim]
    kv_cache: jax.Array,
    kv_lens: jax.Array,  # i32[max_num_seqs]
    page_indices: jax.Array,  # i32[max_num_seqs * pages_per_seq]
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    distribution: jax.Array,  # i32[3]
    *,
    use_causal_mask: bool = True,
    skip_kv_mask: bool = False,
    sm_scale: float = 1.0,
    sliding_window: int | None = None,
    soft_cap: float | None = None,
    out_dtype: Any = None,
    mask_value: float | None = None,
    q_scale: float | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
    # Kernel optimization params.
    chunk_prefill_size: int | None = None,
    # Kernel tuning params.
    d_block_sizes: tuple[int, int, int, int] | None = None,
    p_block_sizes: tuple[int, int, int, int] | None = None,
    m_block_sizes: tuple[int, int, int, int] | None = None,
    vmem_limit_bytes: int | None = None,
):
    q, k, v = queries, keys, values
    static_validate_inputs(
        q,
        k,
        v,
        kv_cache,
        kv_lens,
        page_indices,
        cu_q_lens,
        distribution,
        use_causal_mask=use_causal_mask,
        skip_kv_mask=skip_kv_mask,
        sm_scale=sm_scale,
        sliding_window=sliding_window,
        soft_cap=soft_cap,
        out_dtype=out_dtype,
        mask_value=mask_value,
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        chunk_prefill_size=chunk_prefill_size,
        d_block_sizes=d_block_sizes,
        p_block_sizes=p_block_sizes,
        m_block_sizes=m_block_sizes,
        vmem_limit_bytes=vmem_limit_bytes,
    )
    max_num_tokens = q.shape[0]
    total_num_pages = kv_cache.shape[0]
    page_size = kv_cache.shape[1]
    max_num_seqs = kv_lens.shape[0]
    num_page_indices = page_indices.shape[0]
    assert num_page_indices % max_num_seqs == 0
    pages_per_seq = num_page_indices // max_num_seqs

    i, j, k = distribution
    if not (i <= j <= k):
        raise ValueError(f"Invalid distribution: {distribution=}")

    if k > max_num_seqs:
        raise ValueError(f"num_seqs={k} must be <= {max_num_seqs=}")

    if cu_q_lens[k] > max_num_tokens:
        raise ValueError(f"Total q tokens {cu_q_lens[k]} must be <= {max_num_tokens=}.")
    for i in range(k):
        q_len = cu_q_lens[i + 1] - cu_q_lens[i]
        kv_len = kv_lens[i]
        if not (0 < q_len <= kv_len):
            raise ValueError(f"Require 0 < {q_len=} <= {kv_len=} at sequence {i}.")
        page_cnt = cdiv(kv_len, page_size)
        if page_cnt > pages_per_seq:
            raise ValueError(
                f"Require {page_cnt=} <= {pages_per_seq=} at sequence {i} where"
                f" {kv_len=} and {page_size=}."
            )
        for p in range(page_cnt):
            page_idx = page_indices[i * pages_per_seq + p]
            if not (0 <= page_idx < total_num_pages):
                raise ValueError(
                    f"Require 0 <= {page_idx=} < {total_num_pages=} at sequence"
                    f" {i} where {kv_len=} and {page_size=}."
                )


def _validate_kv_update_flags(skip_kv_update: bool, kv_update_only: bool) -> None:
    if skip_kv_update and kv_update_only:
        raise ValueError(
            "skip_kv_update (attend without writing K/V) and kv_update_only "
            "(write K/V without attending) are mutually exclusive; set one."
        )


# Expect to run this validation during compile time.
def static_validate_inputs(
    queries: jax.Array,  # [max_num_tokens, actual_num_q_heads, actual_head_dim]
    keys: jax.Array,  # [max_num_tokens, actual_num_kv_heads, actual_head_dim]
    values: jax.Array,  # [max_num_tokens, actual_num_kv_heads, actual_head_dim]
    # [total_num_pages, page_size, num_kv_heads_x2 // kv_packing, kv_packing, head_dim]
    kv_cache: jax.Array,
    kv_lens: jax.Array,  # i32[max_num_seqs]
    page_indices: jax.Array,  # i32[max_num_seqs * pages_per_seq]
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    distribution: jax.Array,  # i32[3]
    *,
    use_causal_mask: bool = True,
    skip_kv_mask: bool = False,
    sm_scale: float = 1.0,
    sliding_window: int | None = None,
    soft_cap: float | None = None,
    out_dtype: Any = None,
    mask_value: float | None = None,
    q_scale: float | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
    # Kernel optimization params.
    chunk_prefill_size: int | None = None,
    # Kernel tuning params.
    d_block_sizes: tuple[int, int, int, int] | None = None,
    p_block_sizes: tuple[int, int, int, int] | None = None,
    m_block_sizes: tuple[int, int, int, int] | None = None,
    vmem_limit_bytes: int | None = None,
):
    """Validate inputs to the RPA kernel statically."""
    if use_causal_mask and skip_kv_mask:
        raise ValueError("Can not skip kv mask when using causal mask.")

    q, k, v = queries, keys, values
    if not (len(q.shape) == len(k.shape) == len(v.shape) == 3):
        raise ValueError(f"Expected 3D array for {q.shape=}, {k.shape=}, {v.shape=}")
    if k.shape != v.shape:
        raise ValueError(f"Expected {k.shape=} to be equal to {v.shape=}")
    if not (q.shape[0] == k.shape[0] == v.shape[0]):
        raise ValueError(
            f"Expected {q.shape[0]=} to be equal to {k.shape[0]=} and {v.shape[0]=}"
        )
    if not (q.shape[2] == k.shape[2] == v.shape[2]):
        raise ValueError(
            f"Expected {q.shape[2]=} to be equal to {k.shape[2]=} and {v.shape[2]=}"
        )

    actual_head_dim = q.shape[2]
    actual_num_q_heads = q.shape[1]
    actual_num_kv_heads = k.shape[1]

    if actual_num_q_heads % actual_num_kv_heads != 0:
        raise ValueError(
            f"Expected {actual_num_q_heads=} to be divisible by {actual_num_kv_heads=}."
        )

    expected_kv_cache_shape = get_kv_cache_shape(
        kv_cache.shape[0],
        kv_cache.shape[1],
        actual_num_kv_heads,
        actual_head_dim,
        kv_cache.dtype,
    )

    if kv_cache.shape != expected_kv_cache_shape:
        raise ValueError(
            f"Expected {kv_cache.shape=} to be equal to {expected_kv_cache_shape=}"
        )

    (
        _,
        page_size,
        num_kv_heads_x2_per_kv_packing,
        kv_packing,
        head_dim,
    ) = kv_cache.shape

    if head_dim != align_to(actual_head_dim, 128):
        raise ValueError(
            f"Expected {head_dim=} is equal to {align_to(actual_head_dim, 128)=}"
        )
    # Note: we expect the kv quantization happens outside of the RPA kernel.
    if not (kv_cache.dtype == k.dtype == v.dtype):
        raise ValueError(
            f"Expected {kv_cache.dtype=} to be equal to {k.dtype=} and {v.dtype=}."
        )
    # Integer kv quantization is currently not supported.
    if not jnp.issubdtype(kv_cache.dtype, jnp.floating):
        raise ValueError(f"Expected {kv_cache.dtype=} to be a floating point.")
    if kv_packing != get_dtype_packing(kv_cache.dtype):
        raise ValueError(f"{kv_packing=} does not match with {kv_cache.dtype=}")

    num_kv_heads_x2 = num_kv_heads_x2_per_kv_packing * kv_packing
    if num_kv_heads_x2 % 2 != 0:
        raise ValueError(
            f"Combined KV heads must be divisible by 2, but got {num_kv_heads_x2}"
        )
    if num_kv_heads_x2 % kv_packing != 0 or num_kv_heads_x2 // 2 < actual_num_kv_heads:
        raise ValueError(
            f"Invalid {num_kv_heads_x2=}, {actual_num_kv_heads=}, {kv_packing=}"
        )

    if not (
        jnp.int32
        == kv_lens.dtype
        == page_indices.dtype
        == cu_q_lens.dtype
        == distribution.dtype
    ):
        raise ValueError(
            f"Expected int32 dtype for {kv_lens.dtype=}, {page_indices.dtype=},"
            f" {cu_q_lens.dtype=}, {distribution.dtype=}"
        )

    if not (len(kv_lens.shape) == len(page_indices.shape) == len(cu_q_lens.shape) == 1):
        raise ValueError(
            f"Expected 1D array for {kv_lens.shape=}, {page_indices.shape=},"
            f" {cu_q_lens.shape=}"
        )

    max_num_seqs = kv_lens.shape[0]
    num_page_indices = page_indices.shape[0]
    if num_page_indices % max_num_seqs != 0:
        raise ValueError(
            f"Expected {num_page_indices=} to be divisible by {max_num_seqs=}."
        )
    if cu_q_lens.shape != (max_num_seqs + 1,):
        raise ValueError(f"Expected {cu_q_lens.shape=} to be ({max_num_seqs + 1},).")
    if distribution.shape != (3,):
        raise ValueError(f"Expected {distribution.shape=} to be (3,).")

    if page_size % kv_packing != 0:
        raise ValueError(f"{page_size=} must be divisible by {kv_packing=}.")
    if sliding_window is not None and sliding_window <= 0:
        raise ValueError(f"{sliding_window=} must be positive.")
    if soft_cap is not None and soft_cap == 0.0:
        raise ValueError(f"{soft_cap=} must not be 0.0.")
    if chunk_prefill_size is not None and chunk_prefill_size <= 0:
        raise ValueError(f"{chunk_prefill_size=} must be positive.")

    def _validate_block_sizes(block_sizes, prefix):
        if block_sizes is None:
            return
        bq_sz, bkv_sz, bq_csz, bkv_csz = block_sizes
        if not (bq_csz > 0 and bq_sz % bq_csz == 0):
            raise ValueError(
                f"{prefix} {bq_csz=} and {bq_sz=} must satisfy (0 < bq_csz and bq_sz"
                " % bq_csz == 0)."
            )
        if not (bkv_csz > 0 and bkv_sz % bkv_csz == 0):
            raise ValueError(
                f"{prefix} {bkv_csz=} and {bkv_sz=} must satisfy (0 < bkv_csz and"
                " bkv_sz % bkv_csz == 0)."
            )
        if bkv_sz % page_size != 0:
            raise ValueError(f"{prefix} {bkv_sz=} must be divisible by {page_size=}.")
        if bkv_csz % page_size != 0:
            raise ValueError(f"{prefix} {bkv_csz=} must be divisible by {page_size=}.")

    _validate_block_sizes(d_block_sizes, "decode")
    _validate_block_sizes(p_block_sizes, "prefill")
    _validate_block_sizes(m_block_sizes, "mixed")

    if vmem_limit_bytes is not None and vmem_limit_bytes <= 0:
        raise ValueError(f"{vmem_limit_bytes=} must be positive.")

    # No constraints for the following inputs.
    del sm_scale
    del mask_value
    del out_dtype
    del q_scale
    del k_scale
    del v_scale


def _maybe_boost_v7_tpv_block_sizes(
    *,
    tpu_version: int,
    case: RpaCase,
    q_dtype: jax.typing.DTypeLike,
    kv_dtype: jax.typing.DTypeLike,
    out_dtype: jax.typing.DTypeLike | None,
    actual_num_q_heads: int,
    actual_num_kv_heads: int,
    num_q_heads_per_kv_head_p2: int,
    head_dim: int,
    page_size: int,
    max_q: int,
    max_kv: int,
    static_q_len: int | None,
    kv_update_only: bool,
    vmem_limit_bytes: int | None,
    bq_sz: int,
    bkv_sz: int,
    bq_csz: int,
    bkv_csz: int,
) -> tuple[int, int, int]:
    """Returns boosted (bq_sz, bq_csz, bkv_sz) on TPU v7 when TPV fits VMEM."""
    if kv_update_only:
        return bq_sz, bq_csz, bkv_sz
    if vmem_limit_bytes is None:
        vmem_limit_bytes = int(pltpu.get_tpu_info().vmem_capacity_bytes)
    vmem_cap_bytes = int(_V7_TPV_VMEM_FRACTION * vmem_limit_bytes)
    raw_q_heads_per_kv = actual_num_q_heads // actual_num_kv_heads
    aligned_q_heads_per_kv = align_to(raw_q_heads_per_kv, get_dtype_packing(q_dtype))
    effective_max_q = max_q if static_q_len is None else min(max_q, static_q_len)
    aligned_bkv_csz = align_to(bkv_csz, page_size)

    def _fits_tpv_and_vmem(cand_bq_sz: int, cand_bq_csz: int, cand_bkv_sz: int) -> bool:
        return (
            _should_use_transposed_pv(
                tpu_version=tpu_version,
                case=case,
                head_dim=head_dim,
                q_dtype=q_dtype,
                kv_dtype=kv_dtype,
                bq_sz=cand_bq_sz,
                bq_csz=cand_bq_csz,
                bkv_csz=aligned_bkv_csz,
                num_q_heads_per_kv_head=aligned_q_heads_per_kv,
                out_dtype=out_dtype,
                static_q_len=static_q_len,
                kv_update_only=kv_update_only,
            )
            and get_vmem_estimate_bytes(
                actual_num_kv_heads,
                raw_q_heads_per_kv,
                head_dim,
                cand_bq_sz,
                cand_bkv_sz,
                q_dtype,
                kv_dtype,
                use_transposed_pv=True,
            )
            <= vmem_cap_bytes
        )

    # Transposed P @ V shrinks l/m VMEM scratch by 16x in elements (8x in bytes
    # for BF16), allowing larger query tiles that amortize K/V loads and V^T
    # transposes across more Q sub-tiles
    # when sequence length is large enough to stay balanced.
    h_kv_p2 = next_power_of_2(actual_num_kv_heads)
    target_bq = min(
        _V7_TPV_MAX_BQ_COLS // num_q_heads_per_kv_head_p2,
        _V7_TPV_MAX_TOTAL_Q_COLS // (h_kv_p2 * num_q_heads_per_kv_head_p2),
        _V7_TPV_MAX_BQ_SZ,
    )
    if (
        target_bq > bq_sz
        and effective_max_q >= _V7_TPV_MIN_Q_BLOCKS_FOR_BOOST * target_bq
    ):
        cand_bq_csz = max(bq_csz, target_bq // 2)
        if _fits_tpv_and_vmem(target_bq, cand_bq_csz, bkv_sz):
            bq_sz = target_bq
            bq_csz = cand_bq_csz

    # On long sequences where transposed P @ V is active and VMEM headroom
    # permits, double bkv_sz to 4096 to halve KV-block pipeline drains.
    boosted_bkv = _V7_TPV_BOOSTED_BKV_SZ
    if (
        max_kv >= _V7_TPV_MIN_KV_FOR_4K_BKV
        and effective_max_q >= _V7_TPV_MIN_Q_FOR_4K_BKV
        and boosted_bkv > bkv_sz
        and boosted_bkv % page_size == 0
        and boosted_bkv % aligned_bkv_csz == 0
        and boosted_bkv // page_size <= _V7_TPV_MAX_PAGES_PER_BKV
        and _fits_tpv_and_vmem(bq_sz, min(bq_csz, bq_sz), boosted_bkv)
    ):
        bkv_sz = boosted_bkv

    return bq_sz, bq_csz, bkv_sz


def get_default_block_sizes(
    q_dtype,
    kv_dtype,
    actual_num_q_heads,
    actual_num_kv_heads,
    head_dim,
    page_size,
    max_num_tokens,
    max_num_seqs,
    pages_per_seq,
    *,
    case: RpaCase = RpaCase.MIXED,
    out_dtype: Any = None,
    static_q_len: int | None = None,
    kv_update_only: bool = False,
    use_transposed_pv: bool = False,
    vmem_limit_bytes: int | None = None,
):
    """Get (bq, bkv_sz, bq_csz, bkv_csz) by some heuristic formulas.

    Note the default block sizes are not necessarily optimal.

    Args:
        q_dtype: Query tensor dtype.
        kv_dtype: KV cache tensor dtype.
        actual_num_q_heads: Unpadded query head count.
        actual_num_kv_heads: Unpadded KV head count.
        head_dim: Head dimension (aligned to 128 internally).
        page_size: KV cache page size in tokens.
        max_num_tokens: Maximum batched query token count.
        max_num_seqs: Maximum batched sequence count.
        pages_per_seq: Maximum KV cache pages per sequence.
        case: Execution regime (DECODE, PREFILL, or MIXED).
        out_dtype: Optional accumulator/output dtype used to check transposed
            P @ V eligibility on TPU v7; defaults to q_dtype when None.
        static_q_len: Optional static query length for chunked prefill or
            decode; None for dynamic ragged lengths.
        kv_update_only: If True, attention is skipped so TPV tile boosts are
            disabled.
        use_transposed_pv: If True, allow TPU v7 TPV block-size boosts when
            the transposed P @ V path is eligible and fits the VMEM budget.
        vmem_limit_bytes: Optional VMEM limit used to bound TPU v7 TPV tile
            boosts; defaults to pltpu.get_tpu_info().vmem_capacity_bytes.

    Returns:
        Mapping with keys bq_sz, bkv_sz, bq_csz, and bkv_csz.
    """
    tpu_version = get_tpu_version()

    kv_packing = get_dtype_packing(kv_dtype)
    num_kv_heads_x2 = next_power_of_2(align_to(actual_num_kv_heads * 2, kv_packing))
    head_dim = align_to(head_dim, 128)
    num_q_heads_per_kv_head = next_power_of_2(actual_num_q_heads // actual_num_kv_heads)

    max_q = next_power_of_2(max_num_tokens)
    max_kv = pages_per_seq * page_size

    min_bkv_sz_to_peak = (
        16 * 1024 * 1024 * kv_packing // 4 // head_dim // num_kv_heads_x2
    )

    match tpu_version:
        case 5 | 6:
            if case == RpaCase.DECODE:
                bq_sz = 1
                bkv_sz = min(min_bkv_sz_to_peak, max_kv)
                bq_csz = 1
                bkv_csz = min(min_bkv_sz_to_peak, max_kv)
            else:
                bq_sz = min(1024 // num_q_heads_per_kv_head, max_q // 2)
                bkv_sz = min(1024, max_kv)
                bq_csz = min(512 // num_q_heads_per_kv_head, max_q)
                bkv_csz = min(512, align_to(max_kv // 2, page_size))
        case 7:
            if case == RpaCase.DECODE:
                bq_sz = 1
                bkv_sz = min(min_bkv_sz_to_peak, max_kv)
                bq_csz = 1
                bkv_csz = min(min_bkv_sz_to_peak, max_kv)
            else:
                bq_sz = min(2048 // num_q_heads_per_kv_head, max_q // 2)
                bkv_sz = min(2048, max_kv)
                bq_csz = min(1024 // num_q_heads_per_kv_head, max_q // 2)
                bkv_csz = min(512, align_to(max_kv // 2, page_size))
                if use_transposed_pv:
                    bq_sz, bq_csz, bkv_sz = _maybe_boost_v7_tpv_block_sizes(
                        tpu_version=tpu_version,
                        case=case,
                        q_dtype=q_dtype,
                        kv_dtype=kv_dtype,
                        out_dtype=out_dtype,
                        actual_num_q_heads=actual_num_q_heads,
                        actual_num_kv_heads=actual_num_kv_heads,
                        num_q_heads_per_kv_head_p2=num_q_heads_per_kv_head,
                        head_dim=head_dim,
                        page_size=page_size,
                        max_q=max_q,
                        max_kv=max_kv,
                        static_q_len=static_q_len,
                        kv_update_only=kv_update_only,
                        vmem_limit_bytes=vmem_limit_bytes,
                        bq_sz=bq_sz,
                        bkv_sz=bkv_sz,
                        bq_csz=bq_csz,
                        bkv_csz=bkv_csz,
                    )
        case _:
            raise NotImplementedError(f"Unsupported {tpu_version=}.")

    # The query compute block should never exceed the query fetch block.
    bq_csz = min(bq_csz, bq_sz)

    return {
        "bq_sz": max(1, bq_sz),
        "bkv_sz": align_to(bkv_sz, page_size),
        "bq_csz": max(1, bq_csz),
        "bkv_csz": align_to(bkv_csz, page_size),
    }


@jax.jit(
    static_argnames=(
        "use_causal_mask",
        "skip_kv_mask",
        "skip_kv_update",
        "kv_update_only",
        "sm_scale",
        "sliding_window",
        "soft_cap",
        "out_dtype",
        "mask_value",
        "q_scale",
        "k_scale",
        "v_scale",
        "chunk_prefill_size",
        "use_transposed_pv",
        "d_block_sizes",
        "p_block_sizes",
        "m_block_sizes",
        "vmem_limit_bytes",
        "debug_mode",
        "disable_bounds_checks",
        "disable_semaphore_checks",
    ),
    donate_argnames=("queries", "keys", "values", "kv_cache"),
)
def ragged_paged_attention(
    queries: jax.Array,  # [max_num_tokens, actual_num_q_heads, actual_head_dim]
    keys: jax.Array,  # [max_num_tokens, actual_num_kv_heads, actual_head_dim]
    values: jax.Array,  # [max_num_tokens, actual_num_kv_heads, actual_head_dim]
    # [total_num_pages, page_size, num_kv_heads_x2 // kv_packing, kv_packing, head_dim]
    kv_cache: jax.Array,
    kv_lens: jax.Array,  # i32[max_num_seqs]
    page_indices: jax.Array,  # i32[max_num_seqs * pages_per_seq]
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    distribution: jax.Array,  # i32[3]
    *,
    use_causal_mask: bool = True,
    skip_kv_mask: bool = False,
    skip_kv_update: bool = False,
    kv_update_only: bool = False,
    sm_scale: float = 1.0,
    sliding_window: int | None = None,
    soft_cap: float | None = None,
    out_dtype: Any = None,
    mask_value: float | None = None,
    q_scale: float | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
    # Kernel optimization params.
    chunk_prefill_size: int | None = None,
    use_transposed_pv: bool = False,
    # Kernel tuning params for decode, prefill, and mixed cases.
    # Each case takes a tuple of (bq_sz, bkv_sz, bq_csz, bkv_csz).
    # - bq_sz: the block size for the query fetching.
    # - bkv_sz: the block size for the kv fetching.
    # - bq_csz: the compute size of the block query.
    # - bkv_csz: the compute size of the block kv.
    d_block_sizes: tuple[int, int, int, int] | None = None,
    p_block_sizes: tuple[int, int, int, int] | None = None,
    m_block_sizes: tuple[int, int, int, int] | None = None,
    vmem_limit_bytes: int | None = None,
    # Debug params.
    debug_mode: bool = False,
    disable_bounds_checks: bool = True,
    disable_semaphore_checks: bool = True,
):
    """Ragged paged attention that supports mixed prefill and decode.

    Args:
      queries: concatenated all sequences' queries.
      keys: concatenated all sequences' keys (quantized).
      values: concatenated all sequences' values (quantized).
      kv_cache: paged KV cache with TPU-friendly shape.
      kv_lens: padded kv lengths. Only the first num_seqs values are valid.
      page_indices: flattened page indices look-up table by (seq_id, page_id).
      cu_q_lens: the cumulative sum of the effective query lengths. Similar to
        kv_lens, only the first num_seqs+1 values are valid.
      distribution: (i, j, k) represents that sequences[0:i] are decode-only,
        sequences[i:j] are chunked-prefill-only, and sequences[j:k] are mixed. The
        k is also the total number of sequences.
      use_causal_mask: if true, use causal mask.
      skip_kv_mask: only set to true if use_causal_mask=False and each dynamic
        kv_len % bkv_csz == 0. Set to true can improve performance.
      kv_update_only: if true, only write keys/values into kv_cache and skip
        the attention. The cache matches a normal call's, except that every new
        token is written: with a sliding window a normal call may skip new
        tokens that no later query can see. Cached tokens are not read and
        queries are ignored; the returned output is unspecified. Mutually
        exclusive with skip_kv_update.
      sm_scale: the softmax scale which will be applied to the Q@K^T.
      sliding_window: the sliding window size for the attention.
      soft_cap: the logit soft cap for the attention.
      out_dtype: the dtype of the output and the accumulator for matmul. Set
        lower for better performance, set higher for better accuracy. If None, it
        uses q.dtype.
      mask_value: mask value for causal mask.
      q_scale: the scale for the query.
      k_scale: the scale for the key.
      v_scale: the scale for the value.
      chunk_prefill_size: the chunk prefill size for the attention.
      use_transposed_pv: if true, enable the transposed P @ V path on
        eligible prefill and mixed stages (decode, kv_update_only, and
        ineligible shapes or dtypes stay on the baseline path).
      d_block_sizes: the block sizes for the decode case.
      p_block_sizes: the block sizes for the prefill case.
      m_block_sizes: the block sizes for the mixed case.
      vmem_limit_bytes: the vmem limit for the pallas kernel.
      debug_mode: if true, RPA does not issue any DMAs or run flash attention but
        print debug info. Need to compile with `--xla_tpu_enable_log_recorder`.
      disable_bounds_checks: if true, disable bounds checks.
      disable_semaphore_checks: if true, disable semaphore checks.

    Returns:
      The output of the attention.
    """
    _validate_kv_update_flags(skip_kv_update, kv_update_only)
    q, k, v = queries, keys, values
    tpu_version = get_tpu_version()

    if out_dtype is None:
        out_dtype = jnp.float32 if q.dtype == jnp.float32 else jnp.bfloat16

    if mask_value is None:
        # We do not set to -inf directly because (-inf) - (-inf) is nan.
        mask_value = cast(float, jnp.finfo(out_dtype).min)

    if vmem_limit_bytes is None:
        # TODO: change this to use
        # `get_vmem_estimate_bytes` when VREG spilling is fixed.
        vmem_limit_bytes = pltpu.get_tpu_info().vmem_capacity_bytes

    static_validate_inputs(
        q,
        k,
        v,
        kv_cache,
        kv_lens,
        page_indices,
        cu_q_lens,
        distribution,
        use_causal_mask=use_causal_mask,
        skip_kv_mask=skip_kv_mask,
        sm_scale=sm_scale,
        sliding_window=sliding_window,
        soft_cap=soft_cap,
        out_dtype=out_dtype,
        mask_value=mask_value,
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        chunk_prefill_size=chunk_prefill_size,
        d_block_sizes=d_block_sizes,
        p_block_sizes=p_block_sizes,
        m_block_sizes=m_block_sizes,
        vmem_limit_bytes=vmem_limit_bytes,
    )

    actual_num_q_heads = q.shape[1]
    actual_head_dim = q.shape[2]
    actual_num_kv_heads = k.shape[1]

    actual_num_q_heads_per_kv_head = actual_num_q_heads // actual_num_kv_heads
    q, kv = prepare_inputs(q, k, v, fuse_non_tiling_axis_swap=False)
    (
        _,
        max_num_tokens,
        num_q_heads_per_kv_head_per_q_packing,
        q_packing,
        head_dim,
    ) = q.shape
    page_size = kv_cache.shape[1]
    num_kv_heads_x2_per_kv_packing = kv_cache.shape[2]
    max_num_seqs = kv_lens.shape[0]
    num_page_indices = page_indices.shape[0]
    assert num_page_indices % max_num_seqs == 0
    pages_per_seq = num_page_indices // max_num_seqs
    num_q_heads_per_kv_head = num_q_heads_per_kv_head_per_q_packing * q_packing

    # (bq_sem_idx, bkv_sem_idx, bo_sem_idx)
    init_sem_ids = jnp.zeros((3,), jnp.int32)
    # (bo_sem_0_seq_idx, bo_sem_1_seq_idx, bo_sem_0_bo_idx, bo_sem_1_bo_idx)
    init_bo_ids = jnp.full((4,), -1, jnp.int32)
    # (bkv_sem_0_seq_idx, bkv_sem_1_seq_idx, bkv_sem_0_offset, bkv_sem_1_offset,
    #     bkv_sem_0_sz, bkv_sem_1_sz)
    init_bkv_update_ids = jnp.full((6,), -1, jnp.int32)

    def run_rpa_kernel(
        q,
        kv_cache,
        *,
        bq_sz,
        bkv_sz,
        bq_csz,
        bkv_csz,
        static_q_len=None,
        case: RpaCase = RpaCase.MIXED,
    ):
        in_specs = [
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ]

        out_specs = [
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ]

        bkv_stride = num_kv_heads_x2_per_kv_packing
        if has_bank_conflicts(bkv_stride):
            bkv_stride += 1

        bkv_double_buf = pltpu.VMEM(
            (2, bkv_sz, bkv_stride, *kv_cache.shape[3:]),
            kv_cache.dtype,
        )

        bq_double_buf = pltpu.VMEM(
            (2, actual_num_kv_heads, bq_sz, *q.shape[2:]),
            q.dtype,
        )

        enable_tpv = use_transposed_pv and _should_use_transposed_pv(
            tpu_version=tpu_version,
            case=case,
            head_dim=head_dim,
            q_dtype=q.dtype,
            kv_dtype=kv_cache.dtype,
            bq_sz=bq_sz,
            bq_csz=bq_csz,
            bkv_csz=bkv_csz,
            num_q_heads_per_kv_head=num_q_heads_per_kv_head,
            out_dtype=out_dtype,
            static_q_len=static_q_len,
            kv_update_only=kv_update_only,
        )

        bo_double_buf = bq_double_buf

        num_q_cols = bq_sz * num_q_heads_per_kv_head
        if enable_tpv:
            l_scratch = pltpu.VMEM(
                (actual_num_kv_heads, _NUM_SUBLANES, num_q_cols),
                jnp.float32,
            )
            acc_scratch = pltpu.VMEM(
                (actual_num_kv_heads, head_dim, num_q_cols),
                out_dtype,
            )
        else:
            l_scratch = pltpu.VMEM(
                (actual_num_kv_heads, num_q_cols, _NUM_LANES),
                out_dtype,
            )
            acc_scratch = pltpu.VMEM(
                (actual_num_kv_heads, num_q_cols, head_dim),
                out_dtype,
            )
        m_scratch = l_scratch

        scratch_shapes = [
            bkv_double_buf,  # (bkv_x2_ref) Double buffering for kv block.
            bq_double_buf,  # (bq_x2_ref) Double buffering for q block.
            bo_double_buf,  # (bo_x2_ref) Double buffering for output block.
            # Semaphores for double buffering of bkv, bq, bo and bkv_update.
            pltpu.SemaphoreType.DMA((4, 2)),
            # Intermediate buffers per kv head for flash attention.
            l_scratch,
            m_scratch,
            acc_scratch,
        ]

        scalar_prefetches = (
            kv_lens,
            # TODO: can we use ragged page_indices to save some smem?
            page_indices,
            cu_q_lens,
            distribution,
            init_sem_ids,
            init_bo_ids,
            init_bkv_update_ids,
        )

        scope_name = (
            f"RPA{case.symbol}-p_{page_size}-bq_{bq_sz}_{bq_csz}-bkv_{bkv_sz}_{bkv_csz}"
        )
        if sliding_window is not None:
            scope_name += f"-sw_{sliding_window}"
        if kv_update_only:
            scope_name += "-kv_update_only"
        if enable_tpv:
            scope_name += "-tpv"
        kernel = pl.pallas_call(
            functools.partial(
                _ragged_paged_attention_kernel,
                use_causal_mask=use_causal_mask,
                skip_kv_mask=skip_kv_mask,
                skip_kv_update=skip_kv_update,
                kv_update_only=kv_update_only,
                sm_scale=sm_scale,
                sliding_window=sliding_window,
                soft_cap=soft_cap,
                mask_value=mask_value,
                q_scale=q_scale,
                k_scale=k_scale,
                v_scale=v_scale,
                static_q_len=static_q_len,
                bq_sz=bq_sz,
                bkv_sz=bkv_sz,
                bq_csz=bq_csz,
                bkv_csz=bkv_csz,
                tpu_version=tpu_version,
                case=case,
                use_transposed_pv=enable_tpv,
                debug_mode=debug_mode,
            ),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=len(scalar_prefetches),
                in_specs=in_specs,
                out_specs=out_specs,
                grid=(1,),
                scratch_shapes=scratch_shapes,
            ),
            compiler_params=pltpu.CompilerParams(
                # TODO: since each sequence depends on the previous
                # one, we need some extra work to support Megacore mode.
                dimension_semantics=("arbitrary",),
                vmem_limit_bytes=vmem_limit_bytes,
                # Paged attention invokes multiple small DMAs for each pages
                # instead of a single large DMA. Therefore, the overhead of bounds
                # checking becomes too significant so we disable it.
                disable_bounds_checks=disable_bounds_checks,
                # Only set to true if you gurantee there is no race condition.
                disable_semaphore_checks=disable_semaphore_checks,
                # Interleave independent wave stages evenly across the loop.
                flags=(
                    {"XLA_TPU_EVENLY_DISTRIBUTE_CRITICAL_NODES": True}
                    if enable_tpv
                    else None
                ),
            ),
            out_shape=[
                pltpu.HBM(shape=q.shape, dtype=q.dtype),
                pltpu.HBM(shape=kv_cache.shape, dtype=kv_cache.dtype),
            ]
            if tpu_version >= 7
            else [
                jax.ShapeDtypeStruct(shape=q.shape, dtype=q.dtype),
                jax.ShapeDtypeStruct(shape=kv_cache.shape, dtype=kv_cache.dtype),
            ],
            input_output_aliases={7: 0, 9: 1},
            name=scope_name,
        )

        if tpu_version >= 7:
            # jit to color the memory since the q, kv are just preprocessed.
            @jax.jit
            def run(scalar_prefetches, q, kv, kv_cache):
                return kernel(
                    *scalar_prefetches,
                    pltpu.with_memory_space_constraint(q, pltpu.HBM),
                    pltpu.with_memory_space_constraint(kv, pltpu.HBM),
                    pltpu.with_memory_space_constraint(kv_cache, pltpu.HBM),
                )
        else:
            # TODO: v6 has issues with pinning aliased memory.
            def run(scalar_prefetches, q, kv, kv_cache):
                return kernel(*scalar_prefetches, q, kv, kv_cache)

        return run(scalar_prefetches, q, kv, kv_cache)

    def _prepare_block_sizes(block_sizes, case, static_q_len=None):
        if block_sizes is None:
            return get_default_block_sizes(
                q.dtype,
                kv_cache.dtype,
                actual_num_q_heads,
                actual_num_kv_heads,
                head_dim,
                page_size,
                max_num_tokens,
                max_num_seqs,
                pages_per_seq,
                case=case,
                out_dtype=out_dtype,
                static_q_len=static_q_len,
                kv_update_only=kv_update_only,
                use_transposed_pv=use_transposed_pv,
                vmem_limit_bytes=vmem_limit_bytes,
            )
        return {
            "bq_sz": block_sizes[0],
            "bkv_sz": block_sizes[1],
            "bq_csz": block_sizes[2],
            "bkv_csz": block_sizes[3],
        }

    # Decode-only
    q, kv_cache = run_rpa_kernel(
        q,
        kv_cache,
        **_prepare_block_sizes(d_block_sizes, RpaCase.DECODE, static_q_len=1),
        static_q_len=1,
        case=RpaCase.DECODE,
    )
    if chunk_prefill_size is not None:
        # Prefill-only
        q, kv_cache = run_rpa_kernel(
            q,
            kv_cache,
            **_prepare_block_sizes(
                p_block_sizes, RpaCase.PREFILL, static_q_len=chunk_prefill_size
            ),
            static_q_len=chunk_prefill_size,
            case=RpaCase.PREFILL,
        )
    # Mixed
    q, kv_cache = run_rpa_kernel(
        q,
        kv_cache,
        **_prepare_block_sizes(m_block_sizes, RpaCase.MIXED, static_q_len=None),
        static_q_len=None,
        case=RpaCase.MIXED,
    )

    return (
        prepare_outputs(
            q,
            actual_num_q_heads_per_kv_head,
            actual_head_dim,
            fuse_non_tiling_axis_swap=False,
        ),
        kv_cache,
    )


@jax.jit(
    static_argnames=(
        "use_causal_mask",
        "skip_kv_mask",
        "skip_kv_update",
        "sm_scale",
        "sliding_window",
        "soft_cap",
        "out_dtype",
        "mask_value",
        "q_scale",
        "k_scale",
        "v_scale",
        "chunk_prefill_size",
        "use_transposed_pv",
        "d_block_sizes",
        "p_block_sizes",
        "m_block_sizes",
        "vmem_limit_bytes",
        "debug_mode",
        "disable_bounds_checks",
        "disable_semaphore_checks",
        "kv_update_only",
    ),
    donate_argnames=("queries", "keys", "values", "kv_cache_bundle"),
)
def ragged_paged_attention_bundled(
    queries: jax.Array,
    keys: jax.Array,
    values: jax.Array,
    kv_cache_bundle: jax.Array,  # [num_pages, num_layers, page_size, K2/p, p, H]
    layer_idx: jax.Array,  # i32 scalar, dynamic
    kv_lens: jax.Array,
    page_indices: jax.Array,
    cu_q_lens: jax.Array,
    distribution: jax.Array,
    **kwargs,
):
    """Executes ragged paged attention directly against a bundled block-major
    KV cache in place.

    Flattens the multi-layer bundle (shape `[num_pages, num_layers, page_size, ...]`)
    into a flat page view (`[num_pages * num_layers, page_size, ...]`) via zero-copy
    metadata reshape. Logical page indices are remapped to target the specific
    layer's contiguous slots:

      flat_page = page * num_layers + layer_idx

    Because the bundle is laid out block-major (blocks outermost, layers second),
    element `bundle[page, layer]` maps directly to flat row `page * num_layers + layer`.
    The inner Pallas kernel writes exclusively into the target layer's slots.

    JAX buffer donation (`donate_argnames`) aliases the output directly to the input
    buffer, ensuring in-place updates without emitting `dynamic_update_slice` or
    incurring intermediate HBM memory traffic.
    """
    if kwargs.get("kv_update_only", False):
        raise ValueError(
            "kv_update_only is not supported by the bundled block-major entry; "
            "call ragged_paged_attention on a per-layer cache instead"
        )
    num_blocks = kv_cache_bundle.shape[0]
    num_layers = kv_cache_bundle.shape[1]
    flat_bundle = kv_cache_bundle.reshape(
        num_blocks * num_layers, *kv_cache_bundle.shape[2:]
    )
    flat_page_indices = page_indices * num_layers + layer_idx
    out, new_flat_bundle = ragged_paged_attention(
        queries,
        keys,
        values,
        flat_bundle,
        kv_lens,
        flat_page_indices,
        cu_q_lens,
        distribution,
        **kwargs,
    )
    new_bundle = new_flat_bundle.reshape(
        num_blocks, num_layers, *new_flat_bundle.shape[1:]
    )
    return out, new_bundle
