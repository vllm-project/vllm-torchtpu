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
"""Fused QK RMSNorm + l^1 interleaved RoPE + batched_rpa SEQ_ALONG_LANE input prep for Ergo.

Opt-in via ``ERGO_FUSED_QKV_POSTPROC=1`` (default OFF).

Eliminates the non-matmul QKV post-processing gap between ``wqkv`` and
``batched_rpa`` (~21.35 ms at T=25,600 across 64 layers: ``{1,0}->{0,1}``
transpose copy of ``qkv``, interleaved RoPE ``pad_maximum_fusion`` + transpose
copies, and K/V FP8 ``SEQ_ALONG_LANE`` repack) by streaming ``qkv [T, 768]``
through a single sub-tiled Pallas TPU kernel (<= 26 live VREGs vs 64 TPU7x
architectural VREGs across all 15 buckets T=1..33792) that:

1. Runs FP32 per-head QK RMSNorm (matching ``ErgoRMSNorm`` exactly) in 32-row
   (or 16-row) sub-chunks.
2. Applies FP32 interleaved RoPE (``is_neox_style=False``, SWA layers only) via
   a single in-register ``l^1`` lane gather (``partner = iota ^ 1``) against
   pre-expanded ``(cos_128, sin_128)`` vectors (CSE'd once per step across all
   48 SWA layers by XLA) with ZERO weight permutation.
3. Packs Q heads directly into ``batched_rpa``'s ``(1, T, num_q_heads//2, 2, 128)``
   BF16 layout, transposes K & V in 128-row FP32 slabs (fast XLU ``.T``, 16 VREGs
   peak), quantizes to FP8, and stores directly into ``batched_rpa``'s
   ``SEQ_ALONG_LANE`` ``(2, 32, 4, align(T, max(128, page_size)))`` buffer.
4. Hands ``prepared_inputs=(q_hbm, new_kv_hbm)`` directly to
   ``batched_rpa.ragged_paged_attention`` inside a pre-registered
   ``torch_tpu._internal.pallas.jax_op`` boundary (built once outside
   ``torch.compile`` via ``tpu_runner._prebuild_module_ops``) so zero
   intermediate HBM layout copies and zero Dynamo graph breaks occur.

Composes natively with both standard ``QKVParallelLinear`` and
``ERGO_PREFILL_ULYSSES_QKV`` (both produce ``qkv [T, (num_q_heads + 2) * 128]``).
"""

from __future__ import annotations

from dataclasses import dataclass
import functools
import math
import os
from typing import Any, Callable, cast

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.experimental.batched_rpa import (
    configs as batched_rpa_configs,
    wrapper as batched_rpa_wrapper,
)
from vllm_torchtpu.kernels.fused_attn_proj.common import layout_util

_HEAD_DIM = 128
_KV_PACKING_FP8 = 4
_SUBLANE_BF16 = 16
_NORM_SUBTILE_ROWS = 32


def ergo_fused_qkv_postproc_enabled() -> bool:
    """Whether ``ERGO_FUSED_QKV_POSTPROC=1`` is enabled (default OFF)."""
    return os.environ.get("ERGO_FUSED_QKV_POSTPROC", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _align_to(x: int, a: int) -> int:
    return ((x + a - 1) // a) * a


def _qkv_postproc_kernel(
    qkv_ref: jax.Array,  # (bt, (num_q_heads + 2) * 128) bf16
    qw_ref: jax.Array,  # (1, 128) f32
    kw_ref: jax.Array,  # (1, 128) f32
    *rest: Any,
    num_q_heads: int,
    eps: float,
    use_rope: bool,
    k_scale: float,
    v_scale: float,
    kv_dtype: jnp.dtype,
    kv_write_lanes: int,
) -> None:
    """Zero-spill sub-tiled Pallas TPU kernel (<= 26 live VREGs vs 64 TPU7x VREGs).

    Sub-tiles QK-RMSNorm + l^1 interleaved RoPE in ``r_step in {16, 32}`` rows
    (<= 24 live VREGs) and K/V transpose + FP8 pack in ``128``-row slabs
    (16 VREGs peak), eliminating all register-file spills across T=1..33792.
    """
    if use_rope:
        cos_ref, sin_ref, q_out_ref, kv_out_ref = rest
    else:
        q_out_ref, kv_out_ref = rest
        cos_ref = None
        sin_ref = None

    bt = int(qkv_ref.shape[0])
    r_step = _NORM_SUBTILE_ROWS if (bt % _NORM_SUBTILE_ROWS == 0) else _SUBLANE_BF16
    qw = qw_ref[0:1, :]  # (1, 128) f32
    kw = kw_ref[0:1, :]  # (1, 128) f32
    partner = (
        lax.broadcasted_iota(jnp.int32, (r_step, _HEAD_DIM), 1) ^ jnp.int32(1)
        if use_rope
        else None
    )

    def _norm_and_rope_chunk(
        x_bf16: jax.Array,
        w_f32: jax.Array,
        cos_c: jax.Array | None,
        sin_c: jax.Array | None,
    ) -> jax.Array:
        x32 = x_bf16.astype(jnp.float32)
        rstd = lax.rsqrt(
            jnp.mean(x32 * x32, axis=-1, keepdims=True) + jnp.float32(eps)
        )
        y = x32 * rstd * w_f32
        if use_rope:
            assert partner is not None and cos_c is not None and sin_c is not None
            y_swap = jnp.take_along_axis(
                y,
                partner,
                axis=1,
                mode="promise_in_bounds",
                wrap_negative_indices=False,
            )
            y = y * cos_c + y_swap * sin_c
        return y.astype(jnp.bfloat16)

    # 1. Stream Q heads in r_step-row chunks (reusing cos_c/sin_c across all Q heads).
    num_q_groups = num_q_heads // 2
    for r0 in range(0, bt, r_step):
        r_sl = pl.ds(r0, r_step)
        cos_c = cos_ref[r_sl, :] if use_rope else None
        sin_c = sin_ref[r_sl, :] if use_rope else None
        q_row_ref = q_out_ref.at[0, r_sl]
        for g in range(num_q_groups):
            h0 = _norm_and_rope_chunk(
                qkv_ref[r_sl, pl.ds((2 * g) * _HEAD_DIM, _HEAD_DIM)],
                qw,
                cos_c,
                sin_c,
            )
            h1 = _norm_and_rope_chunk(
                qkv_ref[r_sl, pl.ds((2 * g + 1) * _HEAD_DIM, _HEAD_DIM)],
                qw,
                cos_c,
                sin_c,
            )
            packed_u32 = layout_util.pack_heads([h0, h1])
            layout_util.strided_store_heads(q_row_ref, g, packed_u32)

    # 2. Stream K and V in 128-row slabs into SEQ_ALONG_LANE FP8 KV layout.
    k_col = num_q_heads * _HEAD_DIM
    v_col = (num_q_heads + 1) * _HEAD_DIM
    finfo = jnp.finfo(kv_dtype)
    fp8_min = jnp.float32(finfo.min)
    fp8_max = jnp.float32(finfo.max)
    kv_lanes = int(kv_out_ref.shape[-1])
    k_slab_ref = (
        kv_out_ref.at[0]
        .bitcast(jnp.uint32)
        .reshape(_HEAD_DIM // _KV_PACKING_FP8, kv_lanes)
    )
    v_slab_ref = (
        kv_out_ref.at[1]
        .bitcast(jnp.uint32)
        .reshape(_HEAD_DIM // _KV_PACKING_FP8, kv_lanes)
    )

    def _transpose_quant_store_slab(
        slab_ref: Any, s0: int, mat_128_f32: jax.Array, scale: float
    ) -> None:
        mat_t = mat_128_f32.T  # (128, 128) f32 -> 16 VREGs
        if scale != 1.0:
            mat_t = mat_t / jnp.float32(scale)
        mat_fp8 = jnp.clip(mat_t, fp8_min, fp8_max).astype(kv_dtype)
        slab_ref[:, pl.ds(s0, _HEAD_DIM)] = pltpu.bitcast(mat_fp8, jnp.uint32)

    for s0 in range(0, kv_write_lanes, _HEAD_DIM):
        valid = min(_HEAD_DIM, max(0, bt - s0))
        # K slab: compute in r_step-row chunks (BF16 = <= 8 VREGs), transpose in FP32.
        k_chunks: list[jax.Array] = []
        for c0 in range(s0, s0 + valid, r_step):
            c_sl = pl.ds(c0, r_step)
            cos_c = cos_ref[c_sl, :] if use_rope else None
            sin_c = sin_ref[c_sl, :] if use_rope else None
            k_chunks.append(
                _norm_and_rope_chunk(
                    qkv_ref[c_sl, pl.ds(k_col, _HEAD_DIM)], kw, cos_c, sin_c
                )
            )
        if valid < _HEAD_DIM:
            k_chunks.append(
                jnp.zeros((_HEAD_DIM - valid, _HEAD_DIM), dtype=jnp.bfloat16)
            )
        k_slab_bf16 = (
            k_chunks[0] if len(k_chunks) == 1 else jnp.concatenate(k_chunks, axis=0)
        )
        _transpose_quant_store_slab(
            k_slab_ref, s0, k_slab_bf16.astype(jnp.float32), k_scale
        )

        # V slab (K slab is dead): load valid rows, pad to 128 if needed, transpose in FP32.
        if valid == _HEAD_DIM:
            v_slab_bf16 = qkv_ref[pl.ds(s0, _HEAD_DIM), pl.ds(v_col, _HEAD_DIM)]
        elif valid > 0:
            v_slab_bf16 = jnp.concatenate(
                [
                    qkv_ref[pl.ds(s0, valid), pl.ds(v_col, _HEAD_DIM)],
                    jnp.zeros((_HEAD_DIM - valid, _HEAD_DIM), dtype=jnp.bfloat16),
                ],
                axis=0,
            )
        else:
            v_slab_bf16 = jnp.zeros((_HEAD_DIM, _HEAD_DIM), dtype=jnp.bfloat16)
        _transpose_quant_store_slab(
            v_slab_ref, s0, v_slab_bf16.astype(jnp.float32), v_scale
        )

    # Zero trailing pad lanes in batched_rpa's token alignment (4 VREGs).
    if kv_lanes > kv_write_lanes:
        zero_slab = jnp.zeros(
            (_HEAD_DIM // _KV_PACKING_FP8, _HEAD_DIM), dtype=jnp.uint32
        )
        for s0 in range(kv_write_lanes, kv_lanes, _HEAD_DIM):
            k_slab_ref[:, pl.ds(s0, _HEAD_DIM)] = zero_slab
            v_slab_ref[:, pl.ds(s0, _HEAD_DIM)] = zero_slab


def ergo_fused_qkv_postproc_jax(
    qkv: jax.Array,
    q_norm_w: jax.Array,
    k_norm_w: jax.Array,
    cos_128: jax.Array | None = None,
    sin_128: jax.Array | None = None,
    *,
    num_q_heads: int = 4,
    page_size: int = 512,
    eps: float = 1e-6,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    kv_dtype: jnp.dtype = jnp.float8_e4m3fn,
    interpret: bool | pltpu.InterpretParams = False,
) -> tuple[jax.Array, jax.Array]:
    """Run fused QK-RMSNorm + l^1 interleaved RoPE + batched_rpa SEQ_ALONG_LANE prep.

    Args:
        qkv: ``[T, (num_q_heads + 2) * 128]`` BF16 tensor (``[Q | K | V]``,
            ``num_kv_heads == 1``, ``head_dim == 128``).
        q_norm_w: ``[128]`` FP32 Q-norm scale weight.
        k_norm_w: ``[128]`` FP32 K-norm scale weight.
        cos_128: Optional ``[T, 128]`` FP32 pre-expanded cosines
            ``[c0, c0, c1, c1, ...]`` (SWA layers only; ``None`` for Global NoPE).
        sin_128: Optional ``[T, 128]`` FP32 pre-expanded signed sines
            ``[-s0, +s0, -s1, +s1, ...]`` (SWA layers only; ``None`` for Global NoPE).

    Returns:
        ``(q_hbm, new_kv_hbm)`` matching ``batched_rpa.prepare_inputs`` verbatim:
        - ``q_hbm``: ``(1, T, num_q_heads // 2, 2, 128)`` BF16
        - ``new_kv_hbm``: ``(2, 32, 4, align(T, max(128, page_size)))`` ``kv_dtype``
    """
    use_rope = cos_128 is not None
    if use_rope:
        assert sin_128 is not None, "sin_128 must be provided when cos_128 is set"
    if num_q_heads < 2 or num_q_heads % 2 != 0:
        raise ValueError(f"num_q_heads must be even and >= 2, got {num_q_heads}")
    width = (num_q_heads + 2) * _HEAD_DIM
    if qkv.ndim != 2 or qkv.shape[1] != width:
        raise ValueError(f"Expected qkv shape (T, {width}), got {qkv.shape}")
    if qkv.dtype != jnp.bfloat16:
        raise ValueError(f"Expected BF16 qkv, got {qkv.dtype}")

    t_orig = int(qkv.shape[0])
    num_q_groups = num_q_heads // 2
    align_tokens = max(_HEAD_DIM, int(page_size))
    padded_total_tokens = _align_to(t_orig, align_tokens)

    # Select tile schedule covering EVERY T >= 1 with zero fallback gaps:
    # - Multi-tile streaming (bt=256) for aligned prefill/large buckets
    #   (512, 1024, 2048, 9216, 17408, 25600, 33792) -> 0 padding, 0 slicing.
    # - Single-tile (grid=1) for short/decode buckets (T <= 640: 1, 8, 9, 144,
    #   256, 320, 384, 576) -> trailing pad lanes zeroed directly in VMEM.
    # - Multi-tile padded for any other unaligned T > 640.
    if t_orig >= align_tokens and t_orig % 256 == 0 and padded_total_tokens == t_orig:
        t_in = t_orig
        bt = 256
        num_tiles = t_in // bt
        kv_write_lanes = bt
        kv_block_lanes = bt
    elif t_orig <= 640:
        t_in = _align_to(t_orig, _SUBLANE_BF16)
        bt = t_in
        num_tiles = 1
        kv_write_lanes = _align_to(bt, _HEAD_DIM)
        kv_block_lanes = padded_total_tokens
    else:
        t_in = padded_total_tokens
        bt = 256 if t_in % 256 == 0 else _HEAD_DIM
        num_tiles = t_in // bt
        kv_write_lanes = bt
        kv_block_lanes = bt

    qkv_in = qkv
    cos_in = None if not use_rope else cos_128.astype(jnp.float32)
    sin_in = None if not use_rope else cast(jax.Array, sin_128).astype(jnp.float32)
    if t_in > t_orig:
        pad_t = t_in - t_orig
        qkv_in = jnp.pad(qkv_in, ((0, pad_t), (0, 0)))
        if use_rope:
            assert cos_in is not None and sin_in is not None
            cos_in = jnp.pad(cos_in, ((0, pad_t), (0, 0)))
            sin_in = jnp.pad(sin_in, ((0, pad_t), (0, 0)))

    qw_2d = q_norm_w.astype(jnp.float32).reshape(1, _HEAD_DIM)
    kw_2d = k_norm_w.astype(jnp.float32).reshape(1, _HEAD_DIM)

    in_specs: list[pl.BlockSpec] = [
        pl.BlockSpec((bt, width), lambda i: (i, 0)),
        pl.BlockSpec((1, _HEAD_DIM), lambda i: (0, 0)),
        pl.BlockSpec((1, _HEAD_DIM), lambda i: (0, 0)),
    ]
    call_args: list[jax.Array] = [qkv_in, qw_2d, kw_2d]
    if use_rope:
        assert cos_in is not None and sin_in is not None
        in_specs.extend(
            [
                pl.BlockSpec((bt, _HEAD_DIM), lambda i: (i, 0)),
                pl.BlockSpec((bt, _HEAD_DIM), lambda i: (i, 0)),
            ]
        )
        call_args.extend([cos_in, sin_in])

    out_shapes = (
        jax.ShapeDtypeStruct((1, t_in, num_q_groups, 2, _HEAD_DIM), jnp.bfloat16),
        jax.ShapeDtypeStruct(
            (2, _HEAD_DIM // _KV_PACKING_FP8, _KV_PACKING_FP8, padded_total_tokens),
            kv_dtype,
        ),
    )
    out_specs = (
        pl.BlockSpec((1, bt, num_q_groups, 2, _HEAD_DIM), lambda i: (0, i, 0, 0, 0)),
        pl.BlockSpec(
            (2, _HEAD_DIM // _KV_PACKING_FP8, _KV_PACKING_FP8, kv_block_lanes),
            lambda i: (0, 0, 0, i),
        ),
    )

    kernel_fn = functools.partial(
        _qkv_postproc_kernel,
        num_q_heads=num_q_heads,
        eps=float(eps),
        use_rope=use_rope,
        k_scale=float(k_scale),
        v_scale=float(v_scale),
        kv_dtype=jnp.dtype(kv_dtype),
        kv_write_lanes=kv_write_lanes,
    )
    k_name = f"ergo_qkv_postproc_{'swa' if use_rope else 'glb'}_t{t_orig}_bt{bt}"
    q_hbm, new_kv_hbm = pl.pallas_call(
        kernel_fn,
        out_shape=out_shapes,
        in_specs=in_specs,
        out_specs=out_specs,
        grid=(num_tiles,),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        name=k_name,
        interpret=interpret,
    )(*call_args)

    if t_in > t_orig:
        q_hbm = q_hbm[:, :t_orig, :, :, :]
    return q_hbm, new_kv_hbm


def ergo_fused_qkv_postproc_and_rpa_jax(
    kv_cache: jax.Array,
    qkv: jax.Array,
    q_norm_w: jax.Array,
    k_norm_w: jax.Array,
    cos_128: jax.Array | None,
    sin_128: jax.Array | None,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    *,
    num_q_heads: int,
    eps: float,
    sm_scale: float,
    sliding_window: int | None,
    soft_cap: float | None,
    k_scale: float | None,
    v_scale: float | None,
    decode_query_size: int,
    use_causal_mask: bool = True,
    block_major: bool = False,
    subpage_split: int = 1,
    return_raw_4d: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Run fused QKV postproc + batched_rpa in one JAX trace (0 intermediate copies)."""
    pool_shape = kv_cache.shape
    packed_pool_shape = None
    _reshape_packed_kv_cache = None
    if block_major or kv_cache.ndim == 4:
        from vllm_torchtpu.layers.adapter.attention import (
            _reshape_packed_kv_cache as _reshape_kv,
            get_chip_version,
            kernel_view,
        )

        _reshape_packed_kv_cache = _reshape_kv
        if block_major:
            kv_cache = kernel_view(kv_cache)
        if kv_cache.ndim == 4:
            native_shape = batched_rpa_wrapper.get_kv_cache_shape(
                total_num_pages=1,
                page_size=pool_shape[3],
                actual_num_kv_heads=1,
                actual_head_dim=_HEAD_DIM,
                kv_dtype=kv_cache.dtype,
                kv_layout=batched_rpa_configs.KVLayout.SEQ_ALONG_LANE,
                chip_version=get_chip_version(),
            )
            native_page_elements = math.prod(native_shape[1:])
            pages_per_pool_page = math.prod(pool_shape[1:]) // native_page_elements
            packing = native_shape[3]
            packed_pool_shape = (pool_shape[0], pool_shape[1], 1, packing, pool_shape[3])
            kv_cache = _reshape_packed_kv_cache(
                kv_cache.reshape(packed_pool_shape),
                (pool_shape[0] * pages_per_pool_page, *native_shape[1:]),
            )
            assert pages_per_pool_page % subpage_split == 0
            table_scale = pages_per_pool_page // subpage_split
            if table_scale > 1:
                block_tables = block_tables * table_scale

    page_size = int(kv_cache.shape[4])
    t_tokens = int(qkv.shape[0])
    k_scale_f = 1.0 if k_scale is None else float(k_scale)
    v_scale_f = 1.0 if v_scale is None else float(v_scale)

    q_hbm, new_kv_hbm = ergo_fused_qkv_postproc_jax(
        qkv,
        q_norm_w,
        k_norm_w,
        cos_128,
        sin_128,
        num_q_heads=num_q_heads,
        page_size=page_size,
        eps=eps,
        k_scale=k_scale_f,
        v_scale=v_scale_f,
        kv_dtype=kv_cache.dtype,
    )

    # Stubs are inspected ONLY for (.shape, .dtype) by batched_rpa when
    # prepared_inputs is supplied (XLA DCEs the zero constants completely).
    q_stub = jnp.zeros((t_tokens, num_q_heads, _HEAD_DIM), dtype=qkv.dtype)
    kv_stub = jnp.zeros((t_tokens, 1, _HEAD_DIM), dtype=kv_cache.dtype)
    outputs, new_kv_cache = batched_rpa_wrapper.ragged_paged_attention(
        q_stub,
        kv_stub,
        kv_stub,
        kv_cache,
        seq_lens,
        block_tables,
        query_start_loc,
        request_distribution,
        sm_scale=sm_scale,
        sliding_window=sliding_window,
        soft_cap=soft_cap,
        k_scale=k_scale,
        v_scale=v_scale,
        skip_kv_update=False,
        use_causal_mask=use_causal_mask,
        kv_layout=batched_rpa_configs.KVLayout.SEQ_ALONG_LANE,
        decode_query_size=decode_query_size,
        prepared_inputs=(q_hbm, new_kv_hbm),
        return_raw_output=return_raw_4d,
    )

    if len(pool_shape) == 4:
        assert packed_pool_shape is not None
        new_kv_cache = _reshape_packed_kv_cache(
            new_kv_cache, packed_pool_shape
        ).reshape(pool_shape)
    if block_major:
        new_kv_cache = new_kv_cache.reshape(pool_shape)
    if return_raw_4d:
        # 0-byte XLA bitcast dropping leading size-1 num_kv_heads dim ->
        # bf16[T, num_q_heads // 2, 2, 128] with native T(2, 128)(2, 1) tiling.
        return new_kv_cache, outputs[0]
    return new_kv_cache, outputs.reshape(t_tokens, num_q_heads * _HEAD_DIM)


def _fused_swa_entry(
    kv_cache: jax.Array,
    qkv: jax.Array,
    q_norm_w: jax.Array,
    k_norm_w: jax.Array,
    cos_128: jax.Array,
    sin_128: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    *,
    num_q_heads: int,
    eps: float,
    sm_scale: float,
    sliding_window: int | None,
    soft_cap: float | None,
    k_scale: float | None,
    v_scale: float | None,
    decode_query_size: int,
    use_causal_mask: bool = True,
    block_major: bool = False,
    subpage_split: int = 1,
    return_raw_4d: bool = False,
) -> tuple[jax.Array, jax.Array]:
    return ergo_fused_qkv_postproc_and_rpa_jax(
        kv_cache,
        qkv,
        q_norm_w,
        k_norm_w,
        cos_128,
        sin_128,
        seq_lens,
        block_tables,
        query_start_loc,
        request_distribution,
        num_q_heads=num_q_heads,
        eps=eps,
        sm_scale=sm_scale,
        sliding_window=sliding_window,
        soft_cap=soft_cap,
        k_scale=k_scale,
        v_scale=v_scale,
        decode_query_size=decode_query_size,
        use_causal_mask=use_causal_mask,
        block_major=block_major,
        subpage_split=subpage_split,
        return_raw_4d=return_raw_4d,
    )


def _fused_glb_entry(
    kv_cache: jax.Array,
    qkv: jax.Array,
    q_norm_w: jax.Array,
    k_norm_w: jax.Array,
    seq_lens: jax.Array,
    block_tables: jax.Array,
    query_start_loc: jax.Array,
    request_distribution: jax.Array,
    *,
    num_q_heads: int,
    eps: float,
    sm_scale: float,
    sliding_window: int | None,
    soft_cap: float | None,
    k_scale: float | None,
    v_scale: float | None,
    decode_query_size: int,
    use_causal_mask: bool = True,
    block_major: bool = False,
    subpage_split: int = 1,
    return_raw_4d: bool = False,
) -> tuple[jax.Array, jax.Array]:
    return ergo_fused_qkv_postproc_and_rpa_jax(
        kv_cache,
        qkv,
        q_norm_w,
        k_norm_w,
        None,
        None,
        seq_lens,
        block_tables,
        query_start_loc,
        request_distribution,
        num_q_heads=num_q_heads,
        eps=eps,
        sm_scale=sm_scale,
        sliding_window=sliding_window,
        soft_cap=soft_cap,
        k_scale=k_scale,
        v_scale=v_scale,
        decode_query_size=decode_query_size,
        use_causal_mask=use_causal_mask,
        block_major=block_major,
        subpage_split=subpage_split,
        return_raw_4d=return_raw_4d,
    )


# Registry shared across all Ergo layers so SWA (48L) and Global (16L) compile
# as only 2 distinct pallas.jax_op symbols (matching PallasBatchedRPAAttentionBackendImpl).
_FUSED_OP_REGISTRY: dict[tuple[Any, ...], Any] = {}
_FUSED_OP_COUNTER = 0


def _get_or_build_fused_op(
    *,
    use_rope: bool,
    num_q_heads: int,
    eps: float,
    sm_scale: float,
    sliding_window: int | None,
    soft_cap: float | None,
    k_scale: float | None,
    v_scale: float | None,
    decode_query_size: int,
    use_causal_mask: bool,
    block_major: bool,
    subpage_split: int,
    return_raw_4d: bool = False,
):
    """Build (or reuse) the torch_tpu pallas.jax_op symbol OUTSIDE torch.compile."""
    global _FUSED_OP_COUNTER
    key = (
        use_rope,
        num_q_heads,
        eps,
        sm_scale,
        sliding_window,
        soft_cap,
        k_scale,
        v_scale,
        decode_query_size,
        use_causal_mask,
        block_major,
        subpage_split,
        return_raw_4d,
    )
    existing = _FUSED_OP_REGISTRY.get(key)
    if existing is not None:
        return existing

    import torch
    from torch_tpu._internal import pallas
    from vllm_torchtpu import envs

    _FUSED_OP_COUNTER += 1
    tag = "swa" if use_rope else "glb"
    r_tag = "_raw4d" if return_raw_4d else ""
    op_name = f"pallas::ergo_fused_qkv_rpa{r_tag}_{tag}_{_FUSED_OP_COUNTER}"
    entry = _fused_swa_entry if use_rope else _fused_glb_entry
    wrapped = functools.partial(
        entry,
        num_q_heads=num_q_heads,
        eps=eps,
        sm_scale=sm_scale,
        sliding_window=sliding_window,
        soft_cap=soft_cap,
        k_scale=k_scale,
        v_scale=v_scale,
        decode_query_size=decode_query_size,
        use_causal_mask=use_causal_mask,
        block_major=block_major,
        subpage_split=subpage_split,
        return_raw_4d=return_raw_4d,
    )
    donate_argnums = None if envs.TPU_KERNEL_ITER_MODE else (0,)
    op = pallas.jax_op(op_name, wrapped, donate_argnums=donate_argnums)
    q_out_width = num_q_heads * _HEAD_DIM

    def _fake(kv_cache: torch.Tensor, qkv: torch.Tensor, *args: Any, **kwargs: Any):
        out_shape = (
            (qkv.shape[0], num_q_heads // 2, 2, _HEAD_DIM)
            if return_raw_4d
            else (qkv.shape[0], q_out_width)
        )
        return (
            torch.empty_like(kv_cache),
            qkv.new_empty(out_shape),
        )

    op.register_fake(_fake)
    _FUSED_OP_REGISTRY[key] = op
    return op


@dataclass(frozen=True)
class FusedQkvRpaHandle:
    """Pre-registered op handle built once outside ``torch.compile``.

    Carries pre-resolved Python helpers so ``run_ergo_fused_qkv_rpa`` performs
    zero inline imports, zero ``os.environ`` reads, and zero custom-op
    registrations inside TorchDynamo tracing.
    """

    op: Any
    use_rope: bool
    num_heads: int
    num_kv_heads: int
    head_dim: int
    k_scale: float
    v_scale: float
    decode_query_size: int
    block_major: bool
    subpage_split: int
    # Pre-resolved runtime helpers (captured outside torch.compile).
    torch_mod: Any
    get_forward_context: Callable[[], Any]
    is_forward_context_available: Callable[[], bool]
    get_vllm_model_wrapper_context: Callable[[], Any]
    is_pcp_streaming_attention_metadata: Callable[[Any], bool]
    get_kv_cache_shape: Callable[..., tuple[int, ...]]
    kv_page_head_padding: Callable[..., int]
    flat_kernel_ids: Callable[..., Any]
    synchronize_tensors: Callable[..., Any]
    eval_spec_cos_sin: Callable[..., Any]
    op_raw4d: Any = None


def precompute_interleaved_rope_cos_sin_128(
    rotary_emb: Any,
    positions: Any,
    *,
    torch_mod: Any | None = None,
    eval_spec_cos_sin: Callable[..., Any] | None = None,
) -> tuple[Any, Any]:
    """Build FP32 pre-expanded ``(cos_128, sin_128)`` matching Ergo's interleaved RoPE.

    Supports both ``InGraphCosSinCache`` (``_in_graph_spec``) and table-backed
    ``cos_sin_cache``.
    """
    if torch_mod is None:
        import torch as torch_mod  # pragma: no cover - direct non-handle helper call

    pos_1d = positions.flatten()
    in_graph_spec = getattr(rotary_emb, "_in_graph_spec", None)
    if in_graph_spec is not None:
        if eval_spec_cos_sin is None:
            from vllm_torchtpu import rope_in_graph

            eval_spec_cos_sin = rope_in_graph.eval_spec_cos_sin
        cos_sin = eval_spec_cos_sin(in_graph_spec, pos_1d, torch_mod.float32)
    else:
        cos_sin_cache = rotary_emb.cos_sin_cache.to(torch_mod.float32)
        cos_sin = cos_sin_cache.index_select(0, pos_1d)
    cos_half, sin_half = cos_sin.chunk(2, dim=-1)
    num_tokens = pos_1d.shape[0]
    cos_128 = (
        torch_mod.stack((cos_half, cos_half), dim=-1)
        .reshape(num_tokens, -1)
        .contiguous()
    )
    sin_128 = (
        torch_mod.stack((-sin_half, sin_half), dim=-1)
        .reshape(num_tokens, -1)
        .contiguous()
    )
    return cos_128, sin_128


def register_ergo_fused_qkv_rpa_op(
    attn_layer: Any,
    q_norm: Any,
    k_norm: Any,
    rotary_emb: Any | None,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> FusedQkvRpaHandle | None:
    """Pre-register the fused QKV+RPA custom op OUTSIDE ``torch.compile``.

    Invoked by ``tpu_runner._prebuild_module_ops`` (via ``ErgoAttention.attn_op``)
    after ``impl.initialize_kernel()`` has finalized ``decode_query_size``,
    ``_bm_kernel``, ``_subpage_split``, and checkpoint KV scales, and strictly
    before ``profile_run`` / ``torch.compile`` tracing begins.

    Returns ``None`` when ``ERGO_FUSED_QKV_POSTPROC`` is off or any static
    backend/layout invariant does not match.
    """
    if not ergo_fused_qkv_postproc_enabled():
        return None
    if head_dim != _HEAD_DIM or num_kv_heads != 1 or num_heads < 2 or num_heads % 2 != 0:
        return None

    import torch
    from vllm.forward_context import get_forward_context, is_forward_context_available
    from vllm_torchtpu import rope_in_graph
    from vllm_torchtpu.layers.adapter.attention import (
        PallasAttentionBackend,
        PallasBatchedRPAAttentionBackendImpl,
        flat_kernel_ids,
        get_vllm_model_wrapper_context,
        is_pcp_streaming_attention_metadata,
        kv_page_head_padding,
        synchronize_tensors,
    )

    impl = getattr(attn_layer, "impl", None)
    if not isinstance(impl, PallasBatchedRPAAttentionBackendImpl):
        return None
    if (
        impl.kv_layout is not batched_rpa_configs.KVLayout.SEQ_ALONG_LANE
        or impl.kv_cache_quantized_dtype != torch.float8_e4m3fn
        or impl.dcp_world_size != 1
        or impl.sinks is not None
        or impl.kv_sharing_target_layer_name is not None
    ):
        return None

    ctx = get_vllm_model_wrapper_context()
    vllm_config = ctx.vllm_config
    if (
        vllm_config is not None
        and vllm_config.parallel_config.prefill_context_parallel_size > 1
    ):
        return None
    mesh = ctx.mesh
    if mesh is not None and mesh.size != 1:
        return None

    use_rope = rotary_emb is not None
    if use_rope and getattr(rotary_emb, "is_neox_style", False):
        return None

    eps = float(q_norm.variance_epsilon)
    if float(k_norm.variance_epsilon) != eps:
        return None

    k_scale_val = float(getattr(attn_layer, "_k_scale_float", 1.0))
    v_scale_val = float(getattr(attn_layer, "_v_scale_float", 1.0))
    if k_scale_val == 0.0 or v_scale_val == 0.0:
        return None

    decode_query_size = int(impl.decode_query_size)
    block_major = bool(impl._bm_kernel)
    subpage_split = int(impl._subpage_split)

    op = _get_or_build_fused_op(
        use_rope=use_rope,
        num_q_heads=num_heads,
        eps=eps,
        sm_scale=float(impl.scale),
        sliding_window=impl.sliding_window,
        soft_cap=impl.logits_soft_cap,
        k_scale=k_scale_val,
        v_scale=v_scale_val,
        decode_query_size=decode_query_size,
        use_causal_mask=bool(impl.use_causal_mask),
        block_major=block_major,
        subpage_split=subpage_split,
    )
    from vllm_torchtpu.kernels.collectives.ulysses_cube3d_16 import (
        ulysses_wo_fp8_out_enabled,
        ulysses_wo_raw_5d_enabled,
    )

    op_raw4d = (
        _get_or_build_fused_op(
            use_rope=use_rope,
            num_q_heads=num_heads,
            eps=eps,
            sm_scale=float(impl.scale),
            sliding_window=impl.sliding_window,
            soft_cap=impl.logits_soft_cap,
            k_scale=k_scale_val,
            v_scale=v_scale_val,
            decode_query_size=decode_query_size,
            use_causal_mask=bool(impl.use_causal_mask),
            block_major=block_major,
            subpage_split=subpage_split,
            return_raw_4d=True,
        )
        if (ulysses_wo_fp8_out_enabled() and ulysses_wo_raw_5d_enabled())
        else None
    )
    return FusedQkvRpaHandle(
        op=op,
        op_raw4d=op_raw4d,
        use_rope=use_rope,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        k_scale=k_scale_val,
        v_scale=v_scale_val,
        decode_query_size=decode_query_size,
        block_major=block_major,
        subpage_split=subpage_split,
        torch_mod=torch,
        get_forward_context=get_forward_context,
        is_forward_context_available=is_forward_context_available,
        get_vllm_model_wrapper_context=get_vllm_model_wrapper_context,
        is_pcp_streaming_attention_metadata=is_pcp_streaming_attention_metadata,
        get_kv_cache_shape=PallasAttentionBackend.get_kv_cache_shape,
        kv_page_head_padding=kv_page_head_padding,
        flat_kernel_ids=flat_kernel_ids,
        synchronize_tensors=synchronize_tensors,
        eval_spec_cos_sin=rope_in_graph.eval_spec_cos_sin,
    )


def run_ergo_fused_qkv_rpa(
    handle: FusedQkvRpaHandle | None,
    qkv: Any,
    positions: Any,
    q_norm: Any,
    k_norm: Any,
    rotary_emb: Any | None,
    attn_layer: Any,
    rope_cos_sin: tuple[Any, Any] | None = None,
    *,
    raw_4d: bool = False,
) -> Any | None:
    """Traced inside ``@support_torch_compile`` ``ErgoAttention.forward``.

    Reads no environment variables, imports nothing, and constructs no custom
    ops — invokes the pre-registered ``FusedQkvRpaHandle`` built outside
    ``torch.compile`` by ``register_ergo_fused_qkv_rpa_op``.
    """
    if handle is None:
        return None
    torch_mod = handle.torch_mod
    if qkv.dtype != torch_mod.bfloat16 or not handle.is_forward_context_available():
        return None

    impl = attn_layer.impl
    if (
        float(attn_layer._k_scale_float) != handle.k_scale
        or float(attn_layer._v_scale_float) != handle.v_scale
        or int(impl.decode_query_size) != handle.decode_query_size
        or bool(impl._bm_kernel) != handle.block_major
        or int(impl._subpage_split) != handle.subpage_split
    ):
        return None

    fc = handle.get_forward_context()
    attn_meta_map = fc.attn_metadata
    if not isinstance(attn_meta_map, dict):
        return None
    attn_metadata = attn_meta_map.get(attn_layer.layer_name)
    if attn_metadata is None or handle.is_pcp_streaming_attention_metadata(
        attn_metadata
    ):
        return None

    raw_kv = getattr(attn_layer, "kv_cache", None)
    if raw_kv is None:
        return None
    kv_cache = (
        raw_kv[getattr(fc, "virtual_engine", 0)]
        if isinstance(raw_kv, list)
        else raw_kv
    )
    if kv_cache is None or kv_cache.numel() == 0:
        return None

    ctx = handle.get_vllm_model_wrapper_context()
    if ctx.kv_cache_bundle is not None:
        return None

    # Require zero head-dim padding (native Ergo head_dim=128 pool).
    if kv_cache.ndim == 4:
        pool_head_dim = handle.head_dim
    else:
        pool_head_dim = kv_cache.shape[-3] * kv_cache.shape[-2]
    native_page = handle.get_kv_cache_shape(
        1, 1, handle.num_kv_heads, handle.head_dim, kv_cache.dtype
    )[2:]
    if (
        handle.kv_page_head_padding(
            tuple(kv_cache.shape[-3:]), native_page, pool_head_dim, handle.head_dim
        )
        != 0
    ):
        return None

    block_tables = attn_metadata.block_tables
    if handle.block_major:
        assert impl._bm_region is not None
        pool_index, layout = impl._bm_region
        block_tables = handle.flat_kernel_ids(
            block_tables, pool_index, layout.num_pools, layout.split
        )

    q_w = q_norm.weight.float()
    k_w = k_norm.weight.float()
    target_op = (
        handle.op_raw4d
        if (raw_4d and handle.op_raw4d is not None)
        else handle.op
    )
    if handle.use_rope:
        if rope_cos_sin is not None:
            cos_128, sin_128 = rope_cos_sin
        else:
            cos_128, sin_128 = precompute_interleaved_rope_cos_sin_128(
                rotary_emb,
                positions,
                torch_mod=torch_mod,
                eval_spec_cos_sin=handle.eval_spec_cos_sin,
            )
        new_kv_cache, outputs = target_op(
            kv_cache,
            qkv.contiguous(),
            q_w,
            k_w,
            cos_128,
            sin_128,
            attn_metadata.seq_lens,
            block_tables,
            attn_metadata.query_start_loc,
            attn_metadata.request_distribution,
        )
    else:
        new_kv_cache, outputs = target_op(
            kv_cache,
            qkv.contiguous(),
            q_w,
            k_w,
            attn_metadata.seq_lens,
            block_tables,
            attn_metadata.query_start_loc,
            attn_metadata.request_distribution,
        )

    if new_kv_cache.shape != kv_cache.shape:
        raise RuntimeError(
            "Ergo fused QKV+RPA kernel returned incompatible KV cache shape: "
            f"expected {tuple(kv_cache.shape)}, got {tuple(new_kv_cache.shape)}."
        )
    kv_cache.copy_(new_kv_cache)
    if not torch_mod.compiler.is_compiling():
        handle.synchronize_tensors(kv_cache, wait=False)
    return outputs
