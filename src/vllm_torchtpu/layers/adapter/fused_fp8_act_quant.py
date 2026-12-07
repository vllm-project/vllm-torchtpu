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
"""Opt-in 1-pass Pallas VMEM fusion for RMSNorm/SiLU*mul + FP8 activation quant.

Stock per-channel FP8 linear layers route through ``xla_quantized_matmul``,
which materializes the intermediate BF16 activation and runs a two-pass dynamic
per-token quantization (``abs_reduce_fusion`` + ``clamp_convert_fusion``). For
token buckets ``M >= TPU_FUSED_FP8_MLP_MIN_ROWS`` (default ``128``, multiples
of ``8``) on TPU v7x, fusing activation + per-row ``abs_max`` + FP8 quantization
inside a single double-buffered VMEM tile avoids the extra HBM round-trips while
keeping true FP32 reduction accuracy.

Controlled via ``TPU_FUSED_FP8_MLP``:
- ``"off"`` (default): disabled, zero behavior change.
- ``"silu"``: fuse ``SiluAndMul`` + FP8 quant into per-channel FP8 ``down_proj``.
- ``"mlp"``: ``"silu"`` plus fuse ``post_attention_layernorm`` (Add+RMSNorm) +
  FP8 quant into ``gate_up_proj`` on dense ``Qwen3NextDecoderLayer`` blocks.
- ``"all"``: ``"mlp"`` plus fuse ``input_layernorm`` (when ``residual`` is not
  ``None``) into ``Qwen3NextAttention.qkv_proj`` (no BF16 norm write) and GDN
  ``in_proj_qkvz`` (or split ``in_proj_qkv`` + ``in_proj_z``), emitting BF16
  for ``in_proj_ba`` (``in_proj_a``/``in_proj_b``).
- ``"outproj"``: fuse GDN ``RMSNormGated`` + FP8 quant into ``out_proj`` and
  GQA ``attn * sigmoid(gate)`` + FP8 quant into ``o_proj``.
- ``"full"``: ``"all"`` plus ``"outproj"`` (all dynamic FP8 linear inputs).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from threading import Lock
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import torch
import torch.nn.functional as F
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from torch import _check as torch_check
from torch.tpu import pallas
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.layernorm import (
    GemmaRMSNorm,
    RMSNorm,
    RMSNormGated,
)
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.rotary_embedding.mrope import apply_interleaved_rope
from vllm.model_executor.utils import replace_parameter

from vllm_torchtpu import envs, rope_in_graph
from vllm_torchtpu.layers.adapter.custom_ops.optimization_barrier_op import (
    optimization_barrier_pair_op,
)
from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR
from vllm_torchtpu.layers.adapter.quantization.fp8 import (
    ATTN_OUT_FENCE_OP_ATTR,
    KEEP_VLLM_LAYOUT_ATTR,
    VllmFp8LinearMethodTPU,
)
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import fresh_buffer, synchronize_tensors

logger = init_logger(__name__)

VALID_MODES = frozenset({"off", "silu", "mlp", "all", "outproj", "full"})
_ROW_ALIGN = 8
_COL_ALIGN = 128
_SILU_DECODE_MAX_ROWS = 4 * _COL_ALIGN
_SILU_SUBROW_MIN_BM = 2 * _COL_ALIGN
_BA_ORIG_OUT_DIM_ATTR = "_tpu_ba_orig_out_dim"
_BA_PADDED_FWD_ATTR = "_tpu_ba_padded_fwd_wrapped"
# Keep double-buffered tile footprints comfortably below the 32 MiB default
# scoped VMEM limit (and 64 MiB hardware scoped VMEM on TPU v7x).
_VMEM_BUDGET_BYTES = 24 * 1024 * 1024
_FP8_E4M3_MAX = float(jnp.finfo(jnp.float8_e4m3fn).max)
_INV_FP8_E4M3_MAX = 1.0 / _FP8_E4M3_MAX


def get_fused_fp8_mlp_mode() -> str:
    mode = envs.TPU_FUSED_FP8_MLP.strip().lower()
    if mode not in VALID_MODES:
        raise ValueError(
            f"TPU_FUSED_FP8_MLP must be one of {sorted(VALID_MODES)}, got {mode!r}."
        )
    return mode


def get_fused_fp8_mlp_min_rows() -> int:
    return max(1, int(envs.TPU_FUSED_FP8_MLP_MIN_ROWS))


def _split_m_first_rows(num_tokens: int) -> int:
    """Return wave-0 row count for split-M async AllReduce overlap."""
    pct = int(envs.TPU_PREFILL_SPLIT_M_FIRST_PCT)
    if pct <= 0 or pct >= 100:
        raise ValueError(f"TPU_PREFILL_SPLIT_M_FIRST_PCT must be in 1..99, got {pct}.")
    if pct == 50:
        return _split_half_rows(num_tokens)[0]
    # Align wave 0 to 1024 when num_tokens % 1024 == 0 (avoiding the odd-512
    # FP8 MXU tiling penalty on gate_up_proj / in_proj_qkvz while preserving
    # bm <= 512 Pallas row_offset alignment for both waves), else 512.
    align = 1024 if num_tokens % 1024 == 0 else 512
    if num_tokens < 2 * align:
        return num_tokens // 2
    h0 = ((num_tokens * pct) // 100 // align) * align
    return max(align, min(num_tokens - align, h0))


def _pick_bm(num_rows: int, width: int, bytes_per_elem: int) -> int:
    for bm in (512, 256, 128, 64, 32, 16, 8):
        if num_rows % bm == 0 and bm * width * bytes_per_elem <= _VMEM_BUDGET_BYTES:
            return bm
    return 0


def _use_1d_scale(bm: int) -> bool:
    return bm > 0 and bm % _COL_ALIGN == 0


def _split_half_rows(num_rows: int) -> tuple[int, int]:
    """Split a 256-aligned row count into near-equal 256-aligned halves.

    For num_rows % 512 == 0 (e.g. 16384), returns equal halves (M/2, M/2).
    For num_rows % 512 == 256 (e.g. 16640, 19200), naive M/2 is an odd multiple
    of 128 that forces _pick_bm down to 128; shifting by 128 puts the
    512-aligned half first so both halves keep bm >= 256 and h0 % bm(h1) == 0.
    """
    half = num_rows // 2
    if num_rows >= 512 and half % 256 == 128:
        lo, hi = half - 128, half + 128
        h0 = lo if lo % 512 == 0 else hi
        return h0, num_rows - h0
    return half, num_rows - half


def _scale_shape(num_rows: int, bm: int) -> tuple[int, ...]:
    return (num_rows,) if _use_1d_scale(bm) else (num_rows, 1)


def _scale_spec(bm: int) -> pl.BlockSpec:
    if _use_1d_scale(bm):
        return pl.BlockSpec((bm,), lambda i: (i,))
    return pl.BlockSpec((bm, 1), lambda i: (i, 0))


def _pick_silu_mul_bm(num_rows: int, inter: int) -> int:
    if (
        num_rows <= _SILU_DECODE_MAX_ROWS
        and num_rows % _COL_ALIGN == 0
        and _COL_ALIGN * inter * 10 <= _VMEM_BUDGET_BYTES
    ):
        return _COL_ALIGN
    return _pick_bm(num_rows, inter, 10)


def _silu_mul_fp8_quant_jax(gate_up: jax.Array) -> tuple[jax.Array, jax.Array]:
    num_rows, twice_inter = gate_up.shape
    inter = twice_inter // 2
    # Double-buffered: gate(2B) + up(2B) + xq(1B) = 5B * 2 = 10B per elem.
    bm = _pick_silu_mul_bm(num_rows, inter)
    if bm == 0:
        raise ValueError(
            f"Unsupported shape {gate_up.shape} for fused_silu_mul_fp8_quant."
        )
    scale_1d = _use_1d_scale(bm)
    use_subrow = bm >= _SILU_SUBROW_MIN_BM and bm % _COL_ALIGN == 0

    def _quant_block(g_bf: jax.Array, u_bf: jax.Array) -> tuple[jax.Array, jax.Array]:
        g = g_bf.astype(jnp.float32)
        u = u_bf.astype(jnp.float32)
        act = (g * jax.nn.sigmoid(g) * u).astype(jnp.bfloat16).astype(jnp.float32)
        amax = jnp.max(jnp.abs(act), axis=-1, keepdims=True)
        sc = amax * _INV_FP8_E4M3_MAX
        sc = jnp.where(sc == 0.0, 1.0, sc)
        xq = jnp.clip(act * (1.0 / sc), -_FP8_E4M3_MAX, _FP8_E4M3_MAX).astype(
            jnp.float8_e4m3fn
        )
        return xq, sc

    def _kernel(g_ref, u_ref, xq_ref, sc_ref):
        if use_subrow:
            sc_parts = []
            for row_start in range(0, bm, _COL_ALIGN):
                row_end = row_start + _COL_ALIGN
                xq_s, sc_s = _quant_block(
                    g_ref[row_start:row_end], u_ref[row_start:row_end]
                )
                xq_ref[row_start:row_end] = xq_s
                sc_parts.append(sc_s)
            sc = jnp.concatenate(sc_parts, axis=0)
        else:
            xq_ref[...], sc = _quant_block(g_ref[...], u_ref[...])
        sc_ref[...] = sc[:, 0] if scale_1d else sc

    return pl.pallas_call(
        _kernel,
        out_shape=(
            jax.ShapeDtypeStruct((num_rows, inter), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct(_scale_shape(num_rows, bm), jnp.float32),
        ),
        grid=(num_rows // bm,),
        in_specs=[
            pl.BlockSpec((bm, inter), lambda i: (i, 0)),
            pl.BlockSpec((bm, inter), lambda i: (i, 1)),
        ],
        out_specs=[
            pl.BlockSpec((bm, inter), lambda i: (i, 0)),
            _scale_spec(bm),
        ],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
    )(gate_up, gate_up)


def _add_rmsnorm_fp8_quant_jax(
    x: jax.Array,
    residual: jax.Array,
    weight: jax.Array,
    eps: float,
    is_gemma: bool,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    num_rows, hidden = x.shape
    # Double-buffered: x(2B) + res(2B) + res_out(2B) + xq(1B) = 7B * 2 = 14B.
    bm = _pick_bm(num_rows, hidden, 14)
    if bm == 0:
        raise ValueError(
            f"Unsupported shape {x.shape} for fused_add_rmsnorm_fp8_quant."
        )
    inv_hidden = 1.0 / float(hidden)
    scale_1d = _use_1d_scale(bm)

    def _kernel(x_ref, r_ref, w_ref, ro_ref, xq_ref, sc_ref):
        res_new = (
            x_ref[...].astype(jnp.float32) + r_ref[...].astype(jnp.float32)
        ).astype(jnp.bfloat16)
        ro_ref[...] = res_new
        rf = res_new.astype(jnp.float32)
        mean_sq = jnp.sum(rf * rf, axis=-1, keepdims=True) * inv_hidden
        inv_rms = jax.lax.rsqrt(mean_sq + eps)
        wf = w_ref[...].astype(jnp.float32)
        if is_gemma:
            wf = wf + 1.0
        y = (rf * inv_rms * wf[None, :]).astype(jnp.bfloat16).astype(jnp.float32)
        amax = jnp.max(jnp.abs(y), axis=-1, keepdims=True)
        sc = amax * _INV_FP8_E4M3_MAX
        sc = jnp.where(sc == 0.0, 1.0, sc)
        xq_ref[...] = jnp.clip(y * (1.0 / sc), -_FP8_E4M3_MAX, _FP8_E4M3_MAX).astype(
            jnp.float8_e4m3fn
        )
        sc_ref[...] = sc[:, 0] if scale_1d else sc

    return pl.pallas_call(
        _kernel,
        out_shape=(
            jax.ShapeDtypeStruct((num_rows, hidden), jnp.bfloat16),
            jax.ShapeDtypeStruct((num_rows, hidden), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct(_scale_shape(num_rows, bm), jnp.float32),
        ),
        grid=(num_rows // bm,),
        in_specs=[
            pl.BlockSpec((bm, hidden), lambda i: (i, 0)),
            pl.BlockSpec((bm, hidden), lambda i: (i, 0)),
            pl.BlockSpec((hidden,), lambda i: (0,)),
        ],
        out_specs=[
            pl.BlockSpec((bm, hidden), lambda i: (i, 0)),
            pl.BlockSpec((bm, hidden), lambda i: (i, 0)),
            _scale_spec(bm),
        ],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
    )(x, residual, weight)


def _add_rmsnorm_bf16_and_fp8_quant_jax(
    x: jax.Array,
    residual: jax.Array,
    weight: jax.Array,
    eps: float,
    is_gemma: bool,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    num_rows, hidden = x.shape
    # Double-buffered: x(2B) + res(2B) + res_out(2B) + y_bf16(2B) + xq(1B) = 18B.
    bm = _pick_bm(num_rows, hidden, 18)
    if bm == 0:
        raise ValueError(
            f"Unsupported shape {x.shape} for fused_add_rmsnorm_bf16_and_fp8_quant."
        )
    inv_hidden = 1.0 / float(hidden)
    scale_1d = _use_1d_scale(bm)

    def _kernel(x_ref, r_ref, w_ref, ro_ref, y_ref, xq_ref, sc_ref):
        res_new = (
            x_ref[...].astype(jnp.float32) + r_ref[...].astype(jnp.float32)
        ).astype(jnp.bfloat16)
        ro_ref[...] = res_new
        rf = res_new.astype(jnp.float32)
        mean_sq = jnp.sum(rf * rf, axis=-1, keepdims=True) * inv_hidden
        inv_rms = jax.lax.rsqrt(mean_sq + eps)
        wf = w_ref[...].astype(jnp.float32)
        if is_gemma:
            wf = wf + 1.0
        y_bf = (rf * inv_rms * wf[None, :]).astype(jnp.bfloat16)
        y_ref[...] = y_bf
        y = y_bf.astype(jnp.float32)
        amax = jnp.max(jnp.abs(y), axis=-1, keepdims=True)
        sc = amax * _INV_FP8_E4M3_MAX
        sc = jnp.where(sc == 0.0, 1.0, sc)
        xq_ref[...] = jnp.clip(y * (1.0 / sc), -_FP8_E4M3_MAX, _FP8_E4M3_MAX).astype(
            jnp.float8_e4m3fn
        )
        sc_ref[...] = sc[:, 0] if scale_1d else sc

    return pl.pallas_call(
        _kernel,
        out_shape=(
            jax.ShapeDtypeStruct((num_rows, hidden), jnp.bfloat16),
            jax.ShapeDtypeStruct((num_rows, hidden), jnp.bfloat16),
            jax.ShapeDtypeStruct((num_rows, hidden), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct(_scale_shape(num_rows, bm), jnp.float32),
        ),
        grid=(num_rows // bm,),
        in_specs=[
            pl.BlockSpec((bm, hidden), lambda i: (i, 0)),
            pl.BlockSpec((bm, hidden), lambda i: (i, 0)),
            pl.BlockSpec((hidden,), lambda i: (0,)),
        ],
        out_specs=[
            pl.BlockSpec((bm, hidden), lambda i: (i, 0)),
            pl.BlockSpec((bm, hidden), lambda i: (i, 0)),
            pl.BlockSpec((bm, hidden), lambda i: (i, 0)),
            _scale_spec(bm),
        ],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
    )(x, residual, weight)


def _add_rmsnorm_ba_and_fp8_quant_jax(
    x: jax.Array,
    residual: jax.Array,
    weight: jax.Array,
    w_ba: jax.Array,
    eps: float,
    is_gemma: bool,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Fuse residual add + RMSNorm + FP8 quant + small BF16 in_proj_ba in VMEM."""
    num_rows, hidden = x.shape
    out_dim = w_ba.shape[1]
    if out_dim <= 0 or out_dim > _COL_ALIGN or w_ba.shape[0] != hidden:
        raise ValueError(
            f"Unsupported w_ba shape {w_ba.shape} for x shape {x.shape} in "
            "fused_add_rmsnorm_ba_and_fp8_quant."
        )
    # Dropping y_bf16 saves 4B/elem double-buffered (18B -> 14B/elem = 17.5 MiB
    # at bm=256, H=5120); w_ba_pad [H, 128] bf16 adds 1.25 MiB (1x invariant).
    bm = _pick_bm(num_rows, hidden, 14)
    if bm == 0:
        raise ValueError(
            f"Unsupported shape {x.shape} for fused_add_rmsnorm_ba_and_fp8_quant."
        )
    w_ba_pad = (
        jnp.pad(w_ba, ((0, 0), (0, _COL_ALIGN - out_dim)))
        if out_dim < _COL_ALIGN
        else w_ba
    )
    inv_hidden = 1.0 / float(hidden)
    scale_1d = _use_1d_scale(bm)

    def _kernel(x_ref, r_ref, w_ref, wba_ref, ro_ref, xq_ref, sc_ref, ba_ref):
        res_new = (
            x_ref[...].astype(jnp.float32) + r_ref[...].astype(jnp.float32)
        ).astype(jnp.bfloat16)
        ro_ref[...] = res_new
        rf = res_new.astype(jnp.float32)
        mean_sq = jnp.sum(rf * rf, axis=-1, keepdims=True) * inv_hidden
        inv_rms = jax.lax.rsqrt(mean_sq + eps)
        wf = w_ref[...].astype(jnp.float32)
        if is_gemma:
            wf = wf + 1.0
        y_bf = (rf * inv_rms * wf[None, :]).astype(jnp.bfloat16)
        ba_ref[...] = jax.lax.dot_general(
            y_bf,
            wba_ref[...],
            dimension_numbers=(((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).astype(jnp.bfloat16)
        y = y_bf.astype(jnp.float32)
        amax = jnp.max(jnp.abs(y), axis=-1, keepdims=True)
        sc = amax * _INV_FP8_E4M3_MAX
        sc = jnp.where(sc == 0.0, 1.0, sc)
        xq_ref[...] = jnp.clip(y * (1.0 / sc), -_FP8_E4M3_MAX, _FP8_E4M3_MAX).astype(
            jnp.float8_e4m3fn
        )
        sc_ref[...] = sc[:, 0] if scale_1d else sc

    res_out, xq, sc, ba_pad = pl.pallas_call(
        _kernel,
        out_shape=(
            jax.ShapeDtypeStruct((num_rows, hidden), jnp.bfloat16),
            jax.ShapeDtypeStruct((num_rows, hidden), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct(_scale_shape(num_rows, bm), jnp.float32),
            jax.ShapeDtypeStruct((num_rows, _COL_ALIGN), jnp.bfloat16),
        ),
        grid=(num_rows // bm,),
        in_specs=[
            pl.BlockSpec((bm, hidden), lambda i: (i, 0)),
            pl.BlockSpec((bm, hidden), lambda i: (i, 0)),
            pl.BlockSpec((hidden,), lambda i: (0,)),
            pl.BlockSpec((hidden, _COL_ALIGN), lambda i: (0, 0)),
        ],
        out_specs=[
            pl.BlockSpec((bm, hidden), lambda i: (i, 0)),
            pl.BlockSpec((bm, hidden), lambda i: (i, 0)),
            _scale_spec(bm),
            pl.BlockSpec((bm, _COL_ALIGN), lambda i: (i, 0)),
        ],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
    )(x, residual, weight, w_ba_pad)
    ba = ba_pad[:, :out_dim] if out_dim < _COL_ALIGN else ba_pad
    return res_out, xq, sc, ba


def _add_rmsnorm_pure_bf16_jax(
    x: jax.Array,
    residual: jax.Array,
    weight: jax.Array,
    eps: float,
    is_gemma: bool,
) -> tuple[jax.Array, jax.Array]:
    """Fuse residual add + FP32 RMSNorm -> (y_bf16, res_new) in 1 VMEM pass."""
    num_rows, hidden = x.shape
    # Double-buffered: x(2B) + res(2B) + y_out(2B) + res_out(2B) = 8B * 2 = 16B.
    bm = _pick_bm(num_rows, hidden, 16)
    if bm == 0:
        raise ValueError(
            f"Unsupported shape {x.shape} for fused_add_rmsnorm_bf16."
        )
    inv_hidden = 1.0 / float(hidden)

    def _kernel(x_ref, r_ref, w_ref, yo_ref, ro_ref):
        res_new = (
            x_ref[...].astype(jnp.float32) + r_ref[...].astype(jnp.float32)
        ).astype(jnp.bfloat16)
        ro_ref[...] = res_new
        rf = res_new.astype(jnp.float32)
        mean_sq = jnp.sum(rf * rf, axis=-1, keepdims=True) * inv_hidden
        inv_rms = jax.lax.rsqrt(mean_sq + eps)
        wf = w_ref[...].astype(jnp.float32)
        if is_gemma:
            wf = wf + 1.0
        yo_ref[...] = (rf * inv_rms * wf[None, :]).astype(jnp.bfloat16)

    return pl.pallas_call(
        _kernel,
        out_shape=(
            jax.ShapeDtypeStruct((num_rows, hidden), jnp.bfloat16),
            jax.ShapeDtypeStruct((num_rows, hidden), jnp.bfloat16),
        ),
        grid=(num_rows // bm,),
        in_specs=[
            pl.BlockSpec((bm, hidden), lambda i: (i, 0)),
            pl.BlockSpec((bm, hidden), lambda i: (i, 0)),
            pl.BlockSpec((hidden,), lambda i: (0,)),
        ],
        out_specs=[
            pl.BlockSpec((bm, hidden), lambda i: (i, 0)),
            pl.BlockSpec((bm, hidden), lambda i: (i, 0)),
        ],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
    )(x, residual, weight)


def _add_rmsnorm_ba_pure_bf16_jax(
    x: jax.Array,
    residual: jax.Array,
    weight: jax.Array,
    w_ba: jax.Array,
    eps: float,
    is_gemma: bool,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Fuse residual add + RMSNorm + small BF16 in_proj_ba -> (y_bf16, res_new, ba)."""
    num_rows, hidden = x.shape
    out_dim = w_ba.shape[1]
    if out_dim <= 0 or out_dim > _COL_ALIGN or w_ba.shape[0] != hidden:
        raise ValueError(
            f"Unsupported w_ba shape {w_ba.shape} for x shape {x.shape} in "
            "fused_add_rmsnorm_ba_bf16."
        )
    # 16B/elem = 20.0 MiB at bm=256, H=5120; w_ba_pad [H, 128] adds 1.25 MiB
    # (1x invariant) and double-buffered ba_ref [256, 128] adds 0.125 MiB.
    bm = _pick_bm(num_rows, hidden, 16)
    if bm == 0:
        raise ValueError(
            f"Unsupported shape {x.shape} for fused_add_rmsnorm_ba_bf16."
        )
    w_ba_pad = (
        jnp.pad(w_ba, ((0, 0), (0, _COL_ALIGN - out_dim)))
        if out_dim < _COL_ALIGN
        else w_ba
    )
    inv_hidden = 1.0 / float(hidden)

    def _kernel(x_ref, r_ref, w_ref, wba_ref, yo_ref, ro_ref, ba_ref):
        res_new = (
            x_ref[...].astype(jnp.float32) + r_ref[...].astype(jnp.float32)
        ).astype(jnp.bfloat16)
        ro_ref[...] = res_new
        rf = res_new.astype(jnp.float32)
        mean_sq = jnp.sum(rf * rf, axis=-1, keepdims=True) * inv_hidden
        inv_rms = jax.lax.rsqrt(mean_sq + eps)
        wf = w_ref[...].astype(jnp.float32)
        if is_gemma:
            wf = wf + 1.0
        y_bf = (rf * inv_rms * wf[None, :]).astype(jnp.bfloat16)
        yo_ref[...] = y_bf
        ba_ref[...] = jax.lax.dot_general(
            y_bf,
            wba_ref[...],
            dimension_numbers=(((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).astype(jnp.bfloat16)

    y_out, res_out, ba_pad = pl.pallas_call(
        _kernel,
        out_shape=(
            jax.ShapeDtypeStruct((num_rows, hidden), jnp.bfloat16),
            jax.ShapeDtypeStruct((num_rows, hidden), jnp.bfloat16),
            jax.ShapeDtypeStruct((num_rows, _COL_ALIGN), jnp.bfloat16),
        ),
        grid=(num_rows // bm,),
        in_specs=[
            pl.BlockSpec((bm, hidden), lambda i: (i, 0)),
            pl.BlockSpec((bm, hidden), lambda i: (i, 0)),
            pl.BlockSpec((hidden,), lambda i: (0,)),
            pl.BlockSpec((hidden, _COL_ALIGN), lambda i: (0, 0)),
        ],
        out_specs=[
            pl.BlockSpec((bm, hidden), lambda i: (i, 0)),
            pl.BlockSpec((bm, hidden), lambda i: (i, 0)),
            pl.BlockSpec((bm, _COL_ALIGN), lambda i: (i, 0)),
        ],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
    )(x, residual, weight, w_ba_pad)
    ba = ba_pad[:, :out_dim] if out_dim < _COL_ALIGN else ba_pad
    return y_out, res_out, ba


def _rmsnorm_gated_fp8_quant_jax(
    x: jax.Array,
    z: jax.Array,
    weight: jax.Array,
    eps: float,
) -> tuple[jax.Array, jax.Array]:
    num_rows, width = x.shape
    head_dim = weight.shape[0]
    if head_dim % _COL_ALIGN != 0 or width % head_dim != 0:
        raise ValueError(
            f"Unsupported shape x={x.shape}, weight={weight.shape} "
            "for fused_rmsnorm_gated_fp8_quant."
        )
    num_heads = width // head_dim
    # Double-buffered: x(2B) + z(2B) + xq(1B) = 5B * 2 = 10B per elem.
    bm = _pick_bm(num_rows, width, 10)
    if bm == 0:
        raise ValueError(
            f"Unsupported shape {x.shape} for fused_rmsnorm_gated_fp8_quant."
        )
    inv_d = 1.0 / float(head_dim)
    scale_1d = _use_1d_scale(bm)

    def _kernel(x_ref, z_ref, w_ref, xq_ref, sc_ref):
        xf = x_ref[...].astype(jnp.float32)
        zf = z_ref[...].astype(jnp.float32)
        wh = w_ref[...].astype(jnp.float32)[None, :]
        sz = zf * jax.nn.sigmoid(zf)
        xsq = xf * xf
        parts = []
        for h in range(num_heads):
            s = h * head_dim
            msq = jnp.sum(xsq[:, s : s + head_dim], axis=-1, keepdims=True) * inv_d
            parts.append(
                (
                    xf[:, s : s + head_dim]
                    * jax.lax.rsqrt(msq + eps)
                    * wh
                    * sz[:, s : s + head_dim]
                )
                .astype(jnp.bfloat16)
                .astype(jnp.float32)
            )
        y = jnp.concatenate(parts, axis=-1)
        amax = jnp.max(jnp.abs(y), axis=-1, keepdims=True)
        sc = amax * _INV_FP8_E4M3_MAX
        sc = jnp.where(sc == 0.0, 1.0, sc)
        xq_ref[...] = jnp.clip(y / sc, -_FP8_E4M3_MAX, _FP8_E4M3_MAX).astype(
            jnp.float8_e4m3fn
        )
        sc_ref[...] = sc[:, 0] if scale_1d else sc

    return pl.pallas_call(
        _kernel,
        out_shape=(
            jax.ShapeDtypeStruct((num_rows, width), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct(_scale_shape(num_rows, bm), jnp.float32),
        ),
        grid=(num_rows // bm,),
        in_specs=[
            pl.BlockSpec((bm, width), lambda i: (i, 0)),
            pl.BlockSpec((bm, width), lambda i: (i, 0)),
            pl.BlockSpec((head_dim,), lambda i: (0,)),
        ],
        out_specs=[
            pl.BlockSpec((bm, width), lambda i: (i, 0)),
            _scale_spec(bm),
        ],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
    )(x, z, weight)


def _rmsnorm_gated_3d_raw_z_jax(
    x: jax.Array,
    z_src: jax.Array,
    weight: jax.Array,
    eps: float,
    z_offset: int,
    row_offset: int = 0,
    out_rows: int = 0,
) -> tuple[jax.Array, jax.Array]:
    """Fuse GDN 3-D [M, H, D] output + optional raw qkvz tail slice + FP8 quant.

    Reshaping ``x`` back to ``(num_rows, num_heads, head_dim)`` lets XLA cancel
    the inverse against GDN v3's output flatten, eliminating the HBM
    ``{3,2,1,0}->{3,1,2,0}`` sublane transpose copy, while reading ``z`` from
    ``z_src[:, z_offset : z_offset + width]`` via tiled ``BlockSpec``s lets XLA
    DCE the ``mixed_qkvz`` tail slice copy (bit-exact vs the 2-D kernel).
    """
    num_rows, width = x.shape
    eff_rows = num_rows if out_rows <= 0 else out_rows
    head_dim = weight.shape[0]
    if (
        head_dim % _COL_ALIGN != 0
        or width % head_dim != 0
        or eff_rows < _COL_ALIGN
        or eff_rows % _COL_ALIGN != 0
        or row_offset < 0
        or row_offset + eff_rows > num_rows
    ):
        raise ValueError(
            f"Unsupported shape x={x.shape}, weight={weight.shape}, "
            f"row_offset={row_offset}, out_rows={eff_rows} "
            "for fused_rmsnorm_gated_fp8_quant_3d."
        )
    num_heads = width // head_dim
    if num_heads < _ROW_ALIGN or num_heads % _ROW_ALIGN != 0:
        raise ValueError(
            f"Unsupported num_heads={num_heads} for fused_rmsnorm_gated_fp8_quant_3d."
        )
    if (
        z_offset < 0
        or z_src.ndim != 2
        or z_src.shape[0] != num_rows
        or z_src.shape[1] < z_offset + width
    ):
        raise ValueError(
            f"Unsupported z_src={z_src.shape} with z_offset={z_offset}, width={width}."
        )
    g = math.gcd(z_offset, width) if z_offset > 0 else width
    n_z = width // g
    if g % _COL_ALIGN != 0 or n_z > 8:
        raise ValueError(
            f"Unaligned z_offset={z_offset} for width={width} (gcd={g}, n_z={n_z})."
        )
    z_start = z_offset // g
    if eff_rows <= 512 and _COL_ALIGN * width * 10 <= _VMEM_BUDGET_BYTES:
        bm = _COL_ALIGN
    else:
        bm = _pick_bm(eff_rows, width, 10)
    if bm == 0 or not _use_1d_scale(bm) or row_offset % bm != 0:
        raise ValueError(
            f"Unsupported shape {x.shape}, row_offset={row_offset}, bm={bm} "
            "for fused_rmsnorm_gated_fp8_quant_3d."
        )
    row_tile_start = row_offset // bm
    x_3d = x.reshape(num_rows, num_heads, head_dim)
    inv_d = 1.0 / float(head_dim)

    def _kernel(*refs):
        xt = jnp.swapaxes(refs[0][...], 0, 1)
        z_parts = [r[...].astype(jnp.float32) for r in refs[1 : 1 + n_z]]
        zf = jnp.concatenate(z_parts, axis=-1) if n_z > 1 else z_parts[0]
        wh = refs[1 + n_z][...].astype(jnp.float32)[None, :]
        xq_ref, sc_ref = refs[2 + n_z], refs[3 + n_z]
        sz = zf * jax.nn.sigmoid(zf)
        parts = []
        for h in range(num_heads):
            xf = xt[h].astype(jnp.float32)
            msq = jnp.sum(xf * xf, axis=-1, keepdims=True) * inv_d
            s = h * head_dim
            parts.append(
                (xf * jax.lax.rsqrt(msq + eps) * wh * sz[:, s : s + head_dim])
                .astype(jnp.bfloat16)
                .astype(jnp.float32)
            )
        y = jnp.concatenate(parts, axis=-1)
        amax = jnp.max(jnp.abs(y), axis=-1, keepdims=True)
        sc = amax * _INV_FP8_E4M3_MAX
        sc = jnp.where(sc == 0.0, 1.0, sc)
        xq_ref[...] = jnp.clip(y / sc, -_FP8_E4M3_MAX, _FP8_E4M3_MAX).astype(
            jnp.float8_e4m3fn
        )
        sc_ref[...] = sc[:, 0]

    in_specs = (
        [pl.BlockSpec((bm, num_heads, head_dim), lambda i: (row_tile_start + i, 0, 0))]
        + [
            pl.BlockSpec((bm, g), lambda i, k=k: (row_tile_start + i, z_start + k))
            for k in range(n_z)
        ]
        + [pl.BlockSpec((head_dim,), lambda i: (0,))]
    )
    return pl.pallas_call(
        _kernel,
        out_shape=(
            jax.ShapeDtypeStruct((eff_rows, width), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((eff_rows,), jnp.float32),
        ),
        grid=(eff_rows // bm,),
        in_specs=in_specs,
        out_specs=[
            pl.BlockSpec((bm, width), lambda i: (i, 0)),
            pl.BlockSpec((bm,), lambda i: (i,)),
        ],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
    )(x_3d, *([z_src] * n_z), weight)


def _sigmoid_gate_fp8_quant_jax(
    attn_out: jax.Array,
    gate: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    num_rows, width = attn_out.shape
    # Double-buffered: attn_out(2B) + gate(2B) + xq(1B) = 5B * 2 = 10B per elem.
    bm = _pick_bm(num_rows, width, 10)
    if bm == 0:
        raise ValueError(
            f"Unsupported shape {attn_out.shape} for fused_sigmoid_gate_fp8_quant."
        )
    scale_1d = _use_1d_scale(bm)

    def _kernel(a_ref, g_ref, xq_ref, sc_ref):
        af = a_ref[...].astype(jnp.float32)
        gf = g_ref[...].astype(jnp.float32)
        # Match PyTorch bf16 `attn_output * torch.sigmoid(gate)` rounding.
        sig_bf = jax.nn.sigmoid(gf).astype(jnp.bfloat16).astype(jnp.float32)
        y = (af * sig_bf).astype(jnp.bfloat16).astype(jnp.float32)
        amax = jnp.max(jnp.abs(y), axis=-1, keepdims=True)
        sc = amax * _INV_FP8_E4M3_MAX
        sc = jnp.where(sc == 0.0, 1.0, sc)
        xq_ref[...] = jnp.clip(y / sc, -_FP8_E4M3_MAX, _FP8_E4M3_MAX).astype(
            jnp.float8_e4m3fn
        )
        sc_ref[...] = sc[:, 0] if scale_1d else sc

    return pl.pallas_call(
        _kernel,
        out_shape=(
            jax.ShapeDtypeStruct((num_rows, width), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct(_scale_shape(num_rows, bm), jnp.float32),
        ),
        grid=(num_rows // bm,),
        in_specs=[
            pl.BlockSpec((bm, width), lambda i: (i, 0)),
            pl.BlockSpec((bm, width), lambda i: (i, 0)),
        ],
        out_specs=[
            pl.BlockSpec((bm, width), lambda i: (i, 0)),
            _scale_spec(bm),
        ],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
    )(attn_out, gate)


def _sigmoid_gate_fp8_quant_5d_jax(
    attn_out: jax.Array,
    qkv: jax.Array,
    num_kv_heads: int,
    q_per_kv: int,
    head_dim: int,
    row_offset: int = 0,
    out_rows: int = 0,
    gate_contiguous: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Fuse RPAv3 5-D [kv, M, g, 2, hd] output + raw qkv gate slice + FP8 quant.

    Reshaping ``attn_out`` back to ``[num_kv_heads, M, q_per_kv // 2, 2, hd]``
    lets XLA cancel the inverse against RPAv3's ``prepare_outputs`` reshape,
    eliminating both the 5-D T(2,128)->2-D T(8,128) layout copy and the gate
    slice transpose copy with zero changes to RPAv3. When ``gate_contiguous``
    is True, ``qkv`` has load-time de-interleaved layout ``[Q, G, K, V]`` and
    only the contiguous gate columns ``[out_w : 2 * out_w]`` are read.
    """
    num_rows, out_w = attn_out.shape
    eff_rows = num_rows if out_rows <= 0 else out_rows
    pack = 2
    g_cnt = q_per_kv // pack
    q_and_gate_w = 2 * out_w
    bytes_per_elem = 10 if gate_contiguous else 14
    # Double-buffered: rpa_5d(2B) + gate(2B contig / 4B interleaved) + xq(1B).
    if (
        eff_rows <= 512
        and eff_rows % _COL_ALIGN == 0
        and 128 * out_w * bytes_per_elem <= _VMEM_BUDGET_BYTES
    ):
        bm = 128
    else:
        bm = _pick_bm(eff_rows, out_w, bytes_per_elem)
    if (
        bm == 0
        or not _use_1d_scale(bm)
        or row_offset < 0
        or row_offset % bm != 0
        or row_offset + eff_rows > num_rows
    ):
        raise ValueError(
            f"Unsupported shape {attn_out.shape}, row_offset={row_offset}, "
            f"out_rows={eff_rows} for fused_sigmoid_gate_fp8_quant_5d."
        )
    if gate_contiguous:
        g_blk_w = math.gcd(out_w, int(qkv.shape[1]))
        n_g_blks = out_w // g_blk_w
        if g_blk_w < _COL_ALIGN or g_blk_w % head_dim != 0 or n_g_blks > 8:
            raise ValueError(
                f"Unaligned contiguous gate layout qkv={qkv.shape}, out_w={out_w}, "
                f"head_dim={head_dim} (gcd={g_blk_w}, n_blks={n_g_blks})."
            )
        g_start = n_g_blks
        heads_per_blk = g_blk_w // head_dim
    else:
        g_blk_w = q_and_gate_w
        n_g_blks = 1
        g_start = 0
        heads_per_blk = 0
    row_tile_start = row_offset // bm
    rpa_5d = attn_out.reshape(num_rows, num_kv_heads, g_cnt, pack, head_dim).swapaxes(
        0, 1
    )
    stride = 2 * head_dim

    def _kernel(*refs):
        akvs = [r[...] for r in refs[:num_kv_heads]]
        g_refs = [r[...] for r in refs[num_kv_heads : num_kv_heads + n_g_blks]]
        xq_ref = refs[num_kv_heads + n_g_blks]
        sc_ref = refs[num_kv_heads + n_g_blks + 1]
        if gate_contiguous:
            kv_w = q_per_kv * head_dim
            af_parts = [a.reshape(bm, kv_w).astype(jnp.float32) for a in akvs]
            af = (
                jnp.concatenate(af_parts, axis=-1) if len(af_parts) > 1 else af_parts[0]
            )
            gf_parts = [g_blk.astype(jnp.float32) for g_blk in g_refs]
            gf = (
                jnp.concatenate(gf_parts, axis=-1) if len(gf_parts) > 1 else gf_parts[0]
            )
            sig_bf = jax.nn.sigmoid(gf).astype(jnp.bfloat16).astype(jnp.float32)
            y = (af * sig_bf).astype(jnp.bfloat16).astype(jnp.float32)
            sc = jnp.max(jnp.abs(y), axis=-1, keepdims=True) * _INV_FP8_E4M3_MAX
            sc = jnp.where(sc == 0.0, 1.0, sc)
            xq_ref[...] = jnp.clip(
                y * (1.0 / sc), -_FP8_E4M3_MAX, _FP8_E4M3_MAX
            ).astype(jnp.float8_e4m3fn)
            sc_ref[...] = sc[:, 0]
            return
        cols = []
        amax = jnp.zeros((bm, 1), jnp.float32)
        for kv_idx, akv in enumerate(akvs):
            for g in range(g_cnt):
                for p in range(pack):
                    h = kv_idx * q_per_kv + g * pack + p
                    af = akv[:, g, p, :].astype(jnp.float32)
                    if gate_contiguous:
                        gb = g_refs[h // heads_per_blk]
                        ho = (h % heads_per_blk) * head_dim
                        gf = gb[:, ho : ho + head_dim].astype(jnp.float32)
                    else:
                        gf = g_refs[0][
                            :, h * stride + head_dim : (h + 1) * stride
                        ].astype(jnp.float32)
                    sig_bf = jax.nn.sigmoid(gf).astype(jnp.bfloat16).astype(jnp.float32)
                    yh = (af * sig_bf).astype(jnp.bfloat16).astype(jnp.float32)
                    amax = jnp.maximum(
                        amax, jnp.max(jnp.abs(yh), axis=-1, keepdims=True)
                    )
                    cols.append(yh)
        sc = amax * _INV_FP8_E4M3_MAX
        sc = jnp.where(sc == 0.0, 1.0, sc)
        xq_ref[...] = jnp.concatenate(
            [
                jnp.clip(yh / sc, -_FP8_E4M3_MAX, _FP8_E4M3_MAX).astype(
                    jnp.float8_e4m3fn
                )
                for yh in cols
            ],
            axis=-1,
        )
        sc_ref[...] = sc[:, 0]

    rpa_specs = [
        pl.BlockSpec(
            (None, bm, g_cnt, pack, head_dim),
            lambda i, k=k: (k, row_tile_start + i, 0, 0, 0),
        )
        for k in range(num_kv_heads)
    ]
    if gate_contiguous:
        gate_specs = [
            pl.BlockSpec(
                (bm, g_blk_w), lambda i, b=b: (row_tile_start + i, g_start + b)
            )
            for b in range(n_g_blks)
        ]
    else:
        gate_specs = [
            pl.BlockSpec((bm, q_and_gate_w), lambda i: (row_tile_start + i, 0))
        ]
    return pl.pallas_call(
        _kernel,
        out_shape=(
            jax.ShapeDtypeStruct((eff_rows, out_w), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((eff_rows,), jnp.float32),
        ),
        grid=(eff_rows // bm,),
        in_specs=rpa_specs + gate_specs,
        out_specs=[
            pl.BlockSpec((bm, out_w), lambda i: (i, 0)),
            pl.BlockSpec((bm,), lambda i: (i,)),
        ],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
    )(*([rpa_5d] * num_kv_heads), *([qkv] * n_g_blks))


def _sigmoid_gate_bf16_5d_jax(
    attn_out: jax.Array,
    qkv: jax.Array,
    num_kv_heads: int,
    q_per_kv: int,
    head_dim: int,
    row_offset: int = 0,
    out_rows: int = 0,
) -> jax.Array:
    """Fuse RPAv3 5-D [kv, M, g, 2, hd] output + contiguous qkv gate -> BF16.

    Pure-BF16 sibling of ``_sigmoid_gate_fp8_quant_5d_jax`` for load-time
    de-interleaved ``qkv`` (``[Q, G, K, V]``). Reshaping ``attn_out`` back to
    ``[num_kv_heads, M, q_per_kv // 2, 2, hd]`` lets XLA cancel the inverse
    against RPAv3's ``prepare_outputs`` reshape, eliminating the 5-D transpose
    copy, slice, and 5-D->2-D reshape with zero changes to RPAv3.
    """
    num_rows, out_w = attn_out.shape
    eff_rows = num_rows if out_rows <= 0 else out_rows
    pack = 2
    g_cnt = q_per_kv // pack
    # Double-buffered: rpa_5d(2B) + contiguous gate(2B) + y_bf16(2B) = 6B * 2 = 12B.
    align_rows = math.gcd(eff_rows, row_offset) if row_offset > 0 else eff_rows
    bm = _pick_bm(align_rows, out_w, 12)
    if (
        bm == 0
        or row_offset < 0
        or row_offset % bm != 0
        or row_offset + eff_rows > num_rows
    ):
        raise ValueError(
            f"Unsupported shape {attn_out.shape}, row_offset={row_offset}, "
            f"out_rows={eff_rows} for fused_sigmoid_gate_bf16_5d_contig_slice."
        )
    g_blk_w = math.gcd(out_w, int(qkv.shape[1]))
    n_g_blks = out_w // g_blk_w
    if g_blk_w < _COL_ALIGN or g_blk_w % head_dim != 0 or n_g_blks > 8:
        raise ValueError(
            f"Unaligned contiguous gate layout qkv={qkv.shape}, out_w={out_w}, "
            f"head_dim={head_dim} (gcd={g_blk_w}, n_blks={n_g_blks})."
        )
    g_start = n_g_blks
    heads_per_blk = g_blk_w // head_dim
    row_tile_start = row_offset // bm
    rpa_5d = attn_out.reshape(num_rows, num_kv_heads, g_cnt, pack, head_dim).swapaxes(
        0, 1
    )

    def _kernel(*refs):
        akvs = [r[...] for r in refs[:num_kv_heads]]
        g_refs = [r[...] for r in refs[num_kv_heads : num_kv_heads + n_g_blks]]
        y_ref = refs[num_kv_heads + n_g_blks]
        cols = []
        for kv_idx, akv in enumerate(akvs):
            for g in range(g_cnt):
                for p in range(pack):
                    h = kv_idx * q_per_kv + g * pack + p
                    af = akv[:, g, p, :].astype(jnp.float32)
                    gb = g_refs[h // heads_per_blk]
                    ho = (h % heads_per_blk) * head_dim
                    gf = gb[:, ho : ho + head_dim].astype(jnp.float32)
                    # Match PyTorch bf16 `attn_output * torch.sigmoid(gate)` rounding.
                    sig_bf = jax.nn.sigmoid(gf).astype(jnp.bfloat16).astype(jnp.float32)
                    cols.append((af * sig_bf).astype(jnp.bfloat16))
        y_ref[...] = jnp.concatenate(cols, axis=-1)

    rpa_specs = [
        pl.BlockSpec(
            (None, bm, g_cnt, pack, head_dim),
            lambda i, k=k: (k, row_tile_start + i, 0, 0, 0),
        )
        for k in range(num_kv_heads)
    ]
    gate_specs = [
        pl.BlockSpec((bm, g_blk_w), lambda i, b=b: (row_tile_start + i, g_start + b))
        for b in range(n_g_blks)
    ]
    return pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct((eff_rows, out_w), jnp.bfloat16),
        grid=(eff_rows // bm,),
        in_specs=rpa_specs + gate_specs,
        out_specs=pl.BlockSpec((bm, out_w), lambda i: (i, 0)),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
    )(*([rpa_5d] * num_kv_heads), *([qkv] * n_g_blks))


def _make_neox_swap_128(rotary_dim: int) -> np.ndarray:
    """Exact {0, 1} (128, 128) matrix swapping [0:half] <-> [half:rotary_dim]."""
    half = rotary_dim // 2
    p = np.zeros((_COL_ALIGN, _COL_ALIGN), dtype=np.float32)
    for j in range(half):
        p[half + j, j] = 1.0
        p[j, half + j] = 1.0
    return p


def _gqa_qk_norm_rope_5d_impl(
    qkv: jax.Array,
    cos_128: jax.Array,
    sin_128: jax.Array,
    q_weight: jax.Array,
    k_weight: jax.Array,
    eps: float,
    num_kv_heads: int,
    q_per_kv: int,
    head_dim: int,
    rotary_dim: int,
    is_gemma: bool,
    *,
    pack_kv: bool,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """1-pass 128-lane Pallas GQA Q/K RMSNorm + partial NeoX RoPE -> 5-D Q.

    Reads de-interleaved ``qkv`` of layout ``[Q, G, K, V]`` directly in ``{1,0}``
    without triggering a ``sparse-core-data-format-call`` transpose. Uses an
    exact ``{0, 1}`` BF16 MXU permutation dot to swap the two NeoX halves within
    128-lane VREGs (zero sub-128 lane slicing, 0-ULP RoPE), and writes Q in
    RPAv3 5-D layout ``[num_kv_heads, M, q_per_kv // 2, 2, head_dim]`` returned
    via ``swapaxes(0, 1).reshape(M, q_size)`` so XLA cancels the inverse against
    RPAv3 ``prepare_inputs``.
    """
    num_rows, total_cols = qkv.shape
    num_heads = num_kv_heads * q_per_kv
    q_size = num_heads * head_dim
    kv_size = num_kv_heads * head_dim
    kv_total = 2 * kv_size
    pack = 2
    g_cnt = q_per_kv // pack
    if (
        total_cols != 2 * q_size + kv_total
        or head_dim < _COL_ALIGN
        or head_dim % _COL_ALIGN != 0
        or q_per_kv % pack != 0
        or rotary_dim <= 0
        or rotary_dim > _COL_ALIGN
        or rotary_dim % 2 != 0
        or kv_total % _COL_ALIGN != 0
        or (2 * q_size) % kv_total != 0
    ):
        raise ValueError(
            f"Unsupported shape qkv={qkv.shape}, nkv={num_kv_heads}, "
            f"q_per_kv={q_per_kv}, hd={head_dim}, rotary_dim={rotary_dim} "
            "for fused_gqa_qk_norm_rope_5d."
        )
    g_q = math.gcd(q_size, total_cols)
    n_q = q_size // g_q
    if g_q < _COL_ALIGN or g_q % head_dim != 0 or n_q > 8:
        raise ValueError(
            f"Unaligned Q blocks qkv={qkv.shape}, q_size={q_size}, "
            f"head_dim={head_dim} (gcd={g_q}, n_q={n_q})."
        )
    heads_per_blk = g_q // head_dim
    kv_blk_idx = (2 * q_size) // kv_total
    # Double-buffered tile footprint: (q_in + q_out + kv_in + k_out + v_out)*2B
    # + (cos_128 + sin_128)*4B, capped at bm=256 (empirically optimal on v7x).
    bm = 0
    for cand in (256, 128, 64, 32, 16, 8):
        tile_bytes = cand * ((2 * q_size + 2 * kv_total) * 2 + 2 * _COL_ALIGN * 4) * 2
        if num_rows % cand == 0 and tile_bytes <= _VMEM_BUDGET_BYTES:
            bm = cand
            break
    if bm == 0:
        raise ValueError(
            f"Unsupported num_rows={num_rows} for fused_gqa_qk_norm_rope_5d."
        )

    inv_d = 1.0 / float(head_dim)
    p_swap = jnp.asarray(_make_neox_swap_128(rotary_dim), dtype=jnp.bfloat16)

    def _norm_rope_head(xb, wf, c128, s128, ps, rot_mask):
        xf = xb.astype(jnp.float32)
        msq = jnp.sum(xf * xf, axis=-1, keepdims=True) * inv_d
        yn = (xf * jax.lax.rsqrt(msq + eps) * wf).astype(jnp.bfloat16)
        lo_bf = yn[:, :_COL_ALIGN]
        swap_f = jax.lax.dot(lo_bf, ps, preferred_element_type=jnp.float32)
        rot_bf = (lo_bf.astype(jnp.float32) * c128 + swap_f * s128).astype(jnp.bfloat16)
        if rotary_dim < _COL_ALIGN:
            rot_bf = jnp.where(rot_mask, rot_bf, lo_bf)
        if head_dim > _COL_ALIGN:
            return jnp.concatenate([rot_bf, yn[:, _COL_ALIGN:]], axis=-1)
        return rot_bf

    def _kernel(*refs):
        q_blks = [r[...] for r in refs[:n_q]]
        kv_v = refs[n_q][...]
        c128 = refs[n_q + 1][...].astype(jnp.float32)
        s128 = refs[n_q + 2][...].astype(jnp.float32)
        qwf = refs[n_q + 3][...].astype(jnp.float32)[None, :]
        kwf = refs[n_q + 4][...].astype(jnp.float32)[None, :]
        ps = refs[n_q + 5][...]
        q_out = refs[n_q + 6]
        if is_gemma:
            qwf = qwf + 1.0
            kwf = kwf + 1.0
        rot_mask = (
            jax.lax.broadcasted_iota(jnp.int32, (bm, _COL_ALIGN), 1) < rotary_dim
            if rotary_dim < _COL_ALIGN
            else None
        )
        for bi in range(n_q):
            b = q_blks[bi]
            for hi in range(heads_per_blk):
                h = bi * heads_per_blk + hi
                kv_i = h // q_per_kv
                rem = h % q_per_kv
                q_out[kv_i, :, rem // pack, rem % pack, :] = _norm_rope_head(
                    b[:, hi * head_dim : (hi + 1) * head_dim],
                    qwf,
                    c128,
                    s128,
                    ps,
                    rot_mask,
                )
        if pack_kv:
            kv_out = refs[n_q + 7]
            for ki in range(num_kv_heads):
                kv_out[:, ki, 0, :] = _norm_rope_head(
                    kv_v[:, ki * head_dim : (ki + 1) * head_dim],
                    kwf,
                    c128,
                    s128,
                    ps,
                    rot_mask,
                )
                kv_out[:, ki, 1, :] = kv_v[
                    :, kv_size + ki * head_dim : kv_size + (ki + 1) * head_dim
                ]
        else:
            k_out, v_out = refs[n_q + 7], refs[n_q + 8]
            k_heads = [
                _norm_rope_head(
                    kv_v[:, ki * head_dim : (ki + 1) * head_dim],
                    kwf,
                    c128,
                    s128,
                    ps,
                    rot_mask,
                )
                for ki in range(num_kv_heads)
            ]
            k_out[...] = (
                jnp.concatenate(k_heads, axis=-1) if num_kv_heads > 1 else k_heads[0]
            )
            v_out[...] = kv_v[:, kv_size:kv_total]

    in_specs = [pl.BlockSpec((bm, g_q), lambda i, b=b: (i, b)) for b in range(n_q)] + [
        pl.BlockSpec((bm, kv_total), lambda i: (i, kv_blk_idx)),
        pl.BlockSpec((bm, _COL_ALIGN), lambda i: (i, 0)),
        pl.BlockSpec((bm, _COL_ALIGN), lambda i: (i, 0)),
        pl.BlockSpec((head_dim,), lambda i: (0,)),
        pl.BlockSpec((head_dim,), lambda i: (0,)),
        pl.BlockSpec((_COL_ALIGN, _COL_ALIGN), lambda i: (0, 0)),
    ]
    q_shape = jax.ShapeDtypeStruct(
        (num_kv_heads, num_rows, g_cnt, pack, head_dim), jnp.bfloat16
    )
    q_spec = pl.BlockSpec(
        (num_kv_heads, bm, g_cnt, pack, head_dim), lambda i: (0, i, 0, 0, 0)
    )
    if pack_kv:
        # Emit RPAv3-native packed [M, nkv, 2, head_dim] (T(2,128)(2,1)) so XLA
        # cancels merge_kv(k, v) and eliminates both 2D->4D copies and the
        # interleave fusion without changing attention APIs (0-ULP bit-exact).
        q_5d, kv_4d = pl.pallas_call(
            _kernel,
            out_shape=(
                q_shape,
                jax.ShapeDtypeStruct(
                    (num_rows, num_kv_heads, pack, head_dim), jnp.bfloat16
                ),
            ),
            grid=(num_rows // bm,),
            in_specs=in_specs,
            out_specs=[
                q_spec,
                pl.BlockSpec(
                    (bm, num_kv_heads, pack, head_dim), lambda i: (i, 0, 0, 0)
                ),
            ],
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        )(*([qkv] * n_q), qkv, cos_128, sin_128, q_weight, k_weight, p_swap)
        return (
            q_5d.swapaxes(0, 1).reshape(num_rows, q_size),
            kv_4d[:, :, 0, :].reshape(num_rows, kv_size),
            kv_4d[:, :, 1, :].reshape(num_rows, kv_size),
        )
    q_5d, k_out, v_out = pl.pallas_call(
        _kernel,
        out_shape=(
            q_shape,
            jax.ShapeDtypeStruct((num_rows, kv_size), jnp.bfloat16),
            jax.ShapeDtypeStruct((num_rows, kv_size), jnp.bfloat16),
        ),
        grid=(num_rows // bm,),
        in_specs=in_specs,
        out_specs=[
            q_spec,
            pl.BlockSpec((bm, kv_size), lambda i: (i, 0)),
            pl.BlockSpec((bm, kv_size), lambda i: (i, 0)),
        ],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
    )(*([qkv] * n_q), qkv, cos_128, sin_128, q_weight, k_weight, p_swap)
    return q_5d.swapaxes(0, 1).reshape(num_rows, q_size), k_out, v_out


def _gqa_qk_norm_rope_5d_jax(
    qkv: jax.Array,
    cos_128: jax.Array,
    sin_128: jax.Array,
    q_weight: jax.Array,
    k_weight: jax.Array,
    eps: float,
    num_kv_heads: int,
    q_per_kv: int,
    head_dim: int,
    rotary_dim: int,
    is_gemma: bool,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    return _gqa_qk_norm_rope_5d_impl(
        qkv,
        cos_128,
        sin_128,
        q_weight,
        k_weight,
        eps,
        num_kv_heads,
        q_per_kv,
        head_dim,
        rotary_dim,
        is_gemma,
        pack_kv=False,
    )


def _gqa_qk_norm_rope_5d_kv_packed_jax(
    qkv: jax.Array,
    cos_128: jax.Array,
    sin_128: jax.Array,
    q_weight: jax.Array,
    k_weight: jax.Array,
    eps: float,
    num_kv_heads: int,
    q_per_kv: int,
    head_dim: int,
    rotary_dim: int,
    is_gemma: bool,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    return _gqa_qk_norm_rope_5d_impl(
        qkv,
        cos_128,
        sin_128,
        q_weight,
        k_weight,
        eps,
        num_kv_heads,
        q_per_kv,
        head_dim,
        rotary_dim,
        is_gemma,
        pack_kv=True,
    )


def _fp8_dot_prequant_jax(
    x_q: jax.Array,
    x_scale: jax.Array,
    w_q: jax.Array,
    w_scale: jax.Array,
) -> jax.Array:
    out = jax.lax.dot_general(
        x_q,
        w_q,
        dimension_numbers=(((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    if x_scale.ndim == 1:
        x_scale = jnp.expand_dims(x_scale, 1)
    out = out * x_scale * jnp.expand_dims(w_scale, 0)
    return out.astype(jnp.bfloat16)


_op_lock = Lock()


def _concat_rows_inplace_jax(a: jax.Array, b: jax.Array) -> jax.Array:
    """Join two equal-width 2-D tensors via lax.empty + dynamic_update_slice.

    Avoids XLA TPU lowering concatenate to a materialized pad_maximum_fusion
    copy by letting BufferAssignment alias both half-wave producer dots
    directly into the contiguous row halves (bit-exact vs jnp.concatenate).
    """
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1] or a.dtype != b.dtype:
        raise ValueError(
            f"Unsupported shapes/dtypes a={a.shape}/{a.dtype}, "
            f"b={b.shape}/{b.dtype} for concat_rows_inplace."
        )
    m0, cols = a.shape
    buf = jax.lax.empty((m0 + b.shape[0], cols), a.dtype)
    buf = jax.lax.dynamic_update_slice(buf, a, (0, 0))
    return jax.lax.dynamic_update_slice(buf, b, (m0, 0))


_silu_mul_op: Callable[..., Any] | None = None
_add_rmsnorm_op: Callable[..., Any] | None = None
_add_rmsnorm_bf16_op: Callable[..., Any] | None = None
_add_rmsnorm_ba_op: Callable[..., Any] | None = None
_rmsnorm_gated_op: Callable[..., Any] | None = None
_rmsnorm_gated_3d_op: Callable[..., Any] | None = None
_rmsnorm_gated_3d_slice_op: Callable[..., Any] | None = None
_sigmoid_gate_op: Callable[..., Any] | None = None
_sigmoid_gate_5d_op: Callable[..., Any] | None = None
_sigmoid_gate_5d_slice_op: Callable[..., Any] | None = None
_sigmoid_gate_5d_contig_op: Callable[..., Any] | None = None
_sigmoid_gate_5d_contig_slice_op: Callable[..., Any] | None = None
_gqa_qk_norm_rope_5d_op: Callable[..., Any] | None = None
_gqa_qk_norm_rope_5d_kv_packed_op: Callable[..., Any] | None = None
_fp8_dot_op: Callable[..., Any] | None = None
_concat_rows_inplace_op: Callable[..., Any] | None = None
_add_rmsnorm_pure_bf16_op: Callable[..., Any] | None = None
_add_rmsnorm_ba_pure_bf16_op: Callable[..., Any] | None = None
_sigmoid_gate_bf16_5d_contig_slice_op: Callable[..., Any] | None = None


def _get_silu_mul_op() -> Callable[..., Any]:
    global _silu_mul_op
    if _silu_mul_op is not None:
        return _silu_mul_op
    with _op_lock:
        if _silu_mul_op is not None:
            return _silu_mul_op
        op = pallas.jax_op("pallas::fused_silu_mul_fp8_quant", _silu_mul_fp8_quant_jax)

        def _fake(gate_up: torch.Tensor):
            m, twice_i = gate_up.shape
            inter = twice_i // 2
            bm = _pick_silu_mul_bm(m, inter)
            return (
                torch.empty(
                    (m, inter),
                    dtype=torch.float8_e4m3fn,
                    device=gate_up.device,
                ),
                torch.empty(
                    _scale_shape(m, bm), dtype=torch.float32, device=gate_up.device
                ),
            )

        op.register_fake(_fake)
        _silu_mul_op = op
        return op


def _get_add_rmsnorm_op() -> Callable[..., Any]:
    global _add_rmsnorm_op
    if _add_rmsnorm_op is not None:
        return _add_rmsnorm_op
    with _op_lock:
        if _add_rmsnorm_op is not None:
            return _add_rmsnorm_op
        op = pallas.jax_op(
            "pallas::fused_add_rmsnorm_fp8_quant", _add_rmsnorm_fp8_quant_jax
        )

        def _fake(
            x: torch.Tensor,
            residual: torch.Tensor,
            weight: torch.Tensor,
            eps: float,
            is_gemma: bool,
        ):
            del residual, weight, eps, is_gemma
            m, h = x.shape
            bm = _pick_bm(m, h, 14)
            return (
                torch.empty((m, h), dtype=torch.bfloat16, device=x.device),
                torch.empty((m, h), dtype=torch.float8_e4m3fn, device=x.device),
                torch.empty(_scale_shape(m, bm), dtype=torch.float32, device=x.device),
            )

        op.register_fake(_fake)
        _add_rmsnorm_op = op
        return op


def _get_add_rmsnorm_bf16_op() -> Callable[..., Any]:
    global _add_rmsnorm_bf16_op
    if _add_rmsnorm_bf16_op is not None:
        return _add_rmsnorm_bf16_op
    with _op_lock:
        if _add_rmsnorm_bf16_op is not None:
            return _add_rmsnorm_bf16_op
        op = pallas.jax_op(
            "pallas::fused_add_rmsnorm_bf16_and_fp8_quant",
            _add_rmsnorm_bf16_and_fp8_quant_jax,
        )

        def _fake(
            x: torch.Tensor,
            residual: torch.Tensor,
            weight: torch.Tensor,
            eps: float,
            is_gemma: bool,
        ):
            del residual, weight, eps, is_gemma
            m, h = x.shape
            bm = _pick_bm(m, h, 18)
            return (
                torch.empty((m, h), dtype=torch.bfloat16, device=x.device),
                torch.empty((m, h), dtype=torch.bfloat16, device=x.device),
                torch.empty((m, h), dtype=torch.float8_e4m3fn, device=x.device),
                torch.empty(_scale_shape(m, bm), dtype=torch.float32, device=x.device),
            )

        op.register_fake(_fake)
        _add_rmsnorm_bf16_op = op
        return op


def _get_add_rmsnorm_ba_op() -> Callable[..., Any]:
    global _add_rmsnorm_ba_op
    if _add_rmsnorm_ba_op is not None:
        return _add_rmsnorm_ba_op
    with _op_lock:
        if _add_rmsnorm_ba_op is not None:
            return _add_rmsnorm_ba_op
        op = pallas.jax_op(
            "pallas::fused_add_rmsnorm_ba_and_fp8_quant",
            _add_rmsnorm_ba_and_fp8_quant_jax,
        )

        def _fake(
            x: torch.Tensor,
            residual: torch.Tensor,
            weight: torch.Tensor,
            w_ba: torch.Tensor,
            eps: float,
            is_gemma: bool,
        ):
            del residual, weight, eps, is_gemma
            m, h = x.shape
            out_dim = w_ba.shape[1]
            bm = _pick_bm(m, h, 14)
            return (
                torch.empty((m, h), dtype=torch.bfloat16, device=x.device),
                torch.empty((m, h), dtype=torch.float8_e4m3fn, device=x.device),
                torch.empty(_scale_shape(m, bm), dtype=torch.float32, device=x.device),
                torch.empty((m, out_dim), dtype=torch.bfloat16, device=x.device),
            )

        op.register_fake(_fake)
        _add_rmsnorm_ba_op = op
        return op


def _get_rmsnorm_gated_op() -> Callable[..., Any]:
    global _rmsnorm_gated_op
    if _rmsnorm_gated_op is not None:
        return _rmsnorm_gated_op
    with _op_lock:
        if _rmsnorm_gated_op is not None:
            return _rmsnorm_gated_op
        op = pallas.jax_op(
            "pallas::fused_rmsnorm_gated_fp8_quant", _rmsnorm_gated_fp8_quant_jax
        )

        def _fake(
            x: torch.Tensor,
            z: torch.Tensor,
            weight: torch.Tensor,
            eps: float,
        ):
            del z, weight, eps
            m, k = x.shape
            bm = _pick_bm(m, k, 10)
            return (
                torch.empty((m, k), dtype=torch.float8_e4m3fn, device=x.device),
                torch.empty(_scale_shape(m, bm), dtype=torch.float32, device=x.device),
            )

        op.register_fake(_fake)
        _rmsnorm_gated_op = op
        return op


def _get_rmsnorm_gated_3d_op() -> Callable[..., Any]:
    global _rmsnorm_gated_3d_op
    if _rmsnorm_gated_3d_op is not None:
        return _rmsnorm_gated_3d_op
    with _op_lock:
        if _rmsnorm_gated_3d_op is not None:
            return _rmsnorm_gated_3d_op

        def _impl(
            x: jax.Array,
            z_src: jax.Array,
            weight: jax.Array,
            eps: float,
            z_offset: int,
        ) -> tuple[jax.Array, jax.Array]:
            return _rmsnorm_gated_3d_raw_z_jax(x, z_src, weight, eps, z_offset)

        op = pallas.jax_op("pallas::fused_rmsnorm_gated_fp8_quant_3d", _impl)

        def _fake(
            x: torch.Tensor,
            z_src: torch.Tensor,
            weight: torch.Tensor,
            eps: float,
            z_offset: int,
        ):
            del z_src, weight, eps, z_offset
            m, k = x.shape
            return (
                torch.empty((m, k), dtype=torch.float8_e4m3fn, device=x.device),
                torch.empty((m,), dtype=torch.float32, device=x.device),
            )

        op.register_fake(_fake)
        _rmsnorm_gated_3d_op = op
        return op


def _get_rmsnorm_gated_3d_slice_op() -> Callable[..., Any]:
    global _rmsnorm_gated_3d_slice_op
    if _rmsnorm_gated_3d_slice_op is not None:
        return _rmsnorm_gated_3d_slice_op
    with _op_lock:
        if _rmsnorm_gated_3d_slice_op is not None:
            return _rmsnorm_gated_3d_slice_op

        def _impl(
            x: jax.Array,
            z_src: jax.Array,
            weight: jax.Array,
            eps: float,
            z_offset: int,
            row_offset: int,
            out_rows: int,
        ) -> tuple[jax.Array, jax.Array]:
            return _rmsnorm_gated_3d_raw_z_jax(
                x, z_src, weight, eps, z_offset, row_offset, out_rows
            )

        op = pallas.jax_op("pallas::fused_rmsnorm_gated_fp8_quant_3d_slice", _impl)

        def _fake(
            x: torch.Tensor,
            z_src: torch.Tensor,
            weight: torch.Tensor,
            eps: float,
            z_offset: int,
            row_offset: int,
            out_rows: int,
        ):
            del z_src, weight, eps, z_offset, row_offset
            _, k = x.shape
            return (
                torch.empty((out_rows, k), dtype=torch.float8_e4m3fn, device=x.device),
                torch.empty((out_rows,), dtype=torch.float32, device=x.device),
            )

        op.register_fake(_fake)
        _rmsnorm_gated_3d_slice_op = op
        return op


def _get_sigmoid_gate_op() -> Callable[..., Any]:
    global _sigmoid_gate_op
    if _sigmoid_gate_op is not None:
        return _sigmoid_gate_op
    with _op_lock:
        if _sigmoid_gate_op is not None:
            return _sigmoid_gate_op
        op = pallas.jax_op(
            "pallas::fused_sigmoid_gate_fp8_quant", _sigmoid_gate_fp8_quant_jax
        )

        def _fake(attn_out: torch.Tensor, gate: torch.Tensor):
            del gate
            m, k = attn_out.shape
            bm = _pick_bm(m, k, 10)
            return (
                torch.empty((m, k), dtype=torch.float8_e4m3fn, device=attn_out.device),
                torch.empty(
                    _scale_shape(m, bm), dtype=torch.float32, device=attn_out.device
                ),
            )

        op.register_fake(_fake)
        _sigmoid_gate_op = op
        return op


def _get_sigmoid_gate_5d_op() -> Callable[..., Any]:
    global _sigmoid_gate_5d_op
    if _sigmoid_gate_5d_op is not None:
        return _sigmoid_gate_5d_op
    with _op_lock:
        if _sigmoid_gate_5d_op is not None:
            return _sigmoid_gate_5d_op

        def _impl(
            attn_out: jax.Array,
            qkv: jax.Array,
            num_kv_heads: int,
            q_per_kv: int,
            head_dim: int,
        ) -> tuple[jax.Array, jax.Array]:
            return _sigmoid_gate_fp8_quant_5d_jax(
                attn_out, qkv, num_kv_heads, q_per_kv, head_dim
            )

        op = pallas.jax_op("pallas::fused_sigmoid_gate_fp8_quant_5d", _impl)

        def _fake(
            attn_out: torch.Tensor,
            qkv: torch.Tensor,
            num_kv_heads: int,
            q_per_kv: int,
            head_dim: int,
        ):
            del qkv, num_kv_heads, q_per_kv, head_dim
            m, k = attn_out.shape
            return (
                torch.empty((m, k), dtype=torch.float8_e4m3fn, device=attn_out.device),
                torch.empty((m,), dtype=torch.float32, device=attn_out.device),
            )

        op.register_fake(_fake)
        _sigmoid_gate_5d_op = op
        return op


def _get_sigmoid_gate_5d_slice_op() -> Callable[..., Any]:
    global _sigmoid_gate_5d_slice_op
    if _sigmoid_gate_5d_slice_op is not None:
        return _sigmoid_gate_5d_slice_op
    with _op_lock:
        if _sigmoid_gate_5d_slice_op is not None:
            return _sigmoid_gate_5d_slice_op

        def _impl(
            attn_out: jax.Array,
            qkv: jax.Array,
            num_kv_heads: int,
            q_per_kv: int,
            head_dim: int,
            row_offset: int,
            out_rows: int,
        ) -> tuple[jax.Array, jax.Array]:
            return _sigmoid_gate_fp8_quant_5d_jax(
                attn_out, qkv, num_kv_heads, q_per_kv, head_dim, row_offset, out_rows
            )

        op = pallas.jax_op("pallas::fused_sigmoid_gate_fp8_quant_5d_slice", _impl)

        def _fake(
            attn_out: torch.Tensor,
            qkv: torch.Tensor,
            num_kv_heads: int,
            q_per_kv: int,
            head_dim: int,
            row_offset: int,
            out_rows: int,
        ):
            del qkv, num_kv_heads, q_per_kv, head_dim, row_offset
            _, k = attn_out.shape
            return (
                torch.empty(
                    (out_rows, k), dtype=torch.float8_e4m3fn, device=attn_out.device
                ),
                torch.empty((out_rows,), dtype=torch.float32, device=attn_out.device),
            )

        op.register_fake(_fake)
        _sigmoid_gate_5d_slice_op = op
        return op


def _get_sigmoid_gate_5d_contig_op() -> Callable[..., Any]:
    global _sigmoid_gate_5d_contig_op
    if _sigmoid_gate_5d_contig_op is not None:
        return _sigmoid_gate_5d_contig_op
    with _op_lock:
        if _sigmoid_gate_5d_contig_op is not None:
            return _sigmoid_gate_5d_contig_op

        def _impl(
            attn_out: jax.Array,
            qkv: jax.Array,
            num_kv_heads: int,
            q_per_kv: int,
            head_dim: int,
        ) -> tuple[jax.Array, jax.Array]:
            return _sigmoid_gate_fp8_quant_5d_jax(
                attn_out,
                qkv,
                num_kv_heads,
                q_per_kv,
                head_dim,
                gate_contiguous=True,
            )

        op = pallas.jax_op("pallas::fused_sigmoid_gate_fp8_quant_5d_contig", _impl)

        def _fake(
            attn_out: torch.Tensor,
            qkv: torch.Tensor,
            num_kv_heads: int,
            q_per_kv: int,
            head_dim: int,
        ):
            del qkv, num_kv_heads, q_per_kv, head_dim
            m, k = attn_out.shape
            return (
                torch.empty((m, k), dtype=torch.float8_e4m3fn, device=attn_out.device),
                torch.empty((m,), dtype=torch.float32, device=attn_out.device),
            )

        op.register_fake(_fake)
        _sigmoid_gate_5d_contig_op = op
        return op


def _get_sigmoid_gate_5d_contig_slice_op() -> Callable[..., Any]:
    global _sigmoid_gate_5d_contig_slice_op
    if _sigmoid_gate_5d_contig_slice_op is not None:
        return _sigmoid_gate_5d_contig_slice_op
    with _op_lock:
        if _sigmoid_gate_5d_contig_slice_op is not None:
            return _sigmoid_gate_5d_contig_slice_op

        def _impl(
            attn_out: jax.Array,
            qkv: jax.Array,
            num_kv_heads: int,
            q_per_kv: int,
            head_dim: int,
            row_offset: int,
            out_rows: int,
        ) -> tuple[jax.Array, jax.Array]:
            return _sigmoid_gate_fp8_quant_5d_jax(
                attn_out,
                qkv,
                num_kv_heads,
                q_per_kv,
                head_dim,
                row_offset,
                out_rows,
                gate_contiguous=True,
            )

        op = pallas.jax_op(
            "pallas::fused_sigmoid_gate_fp8_quant_5d_contig_slice", _impl
        )

        def _fake(
            attn_out: torch.Tensor,
            qkv: torch.Tensor,
            num_kv_heads: int,
            q_per_kv: int,
            head_dim: int,
            row_offset: int,
            out_rows: int,
        ):
            del qkv, num_kv_heads, q_per_kv, head_dim, row_offset
            k = attn_out.shape[1]
            return (
                torch.empty(
                    (out_rows, k), dtype=torch.float8_e4m3fn, device=attn_out.device
                ),
                torch.empty((out_rows,), dtype=torch.float32, device=attn_out.device),
            )

        op.register_fake(_fake)
        _sigmoid_gate_5d_contig_slice_op = op
        return op


def _get_gqa_qk_norm_rope_5d_op() -> Callable[..., Any]:
    global _gqa_qk_norm_rope_5d_op
    if _gqa_qk_norm_rope_5d_op is not None:
        return _gqa_qk_norm_rope_5d_op
    with _op_lock:
        if _gqa_qk_norm_rope_5d_op is not None:
            return _gqa_qk_norm_rope_5d_op

        op = pallas.jax_op(
            "pallas::fused_gqa_qk_norm_rope_5d", _gqa_qk_norm_rope_5d_jax
        )

        def _fake(
            qkv: torch.Tensor,
            cos_128: torch.Tensor,
            sin_128: torch.Tensor,
            q_weight: torch.Tensor,
            k_weight: torch.Tensor,
            eps: float,
            num_kv_heads: int,
            q_per_kv: int,
            head_dim: int,
            rotary_dim: int,
            is_gemma: bool,
        ):
            del cos_128, sin_128, q_weight, k_weight, eps, rotary_dim, is_gemma
            m = qkv.shape[0]
            q_size = num_kv_heads * q_per_kv * head_dim
            kv_size = num_kv_heads * head_dim
            return (
                torch.empty((m, q_size), dtype=torch.bfloat16, device=qkv.device),
                torch.empty((m, kv_size), dtype=torch.bfloat16, device=qkv.device),
                torch.empty((m, kv_size), dtype=torch.bfloat16, device=qkv.device),
            )

        op.register_fake(_fake)
        _gqa_qk_norm_rope_5d_op = op
        return op


def _get_gqa_qk_norm_rope_5d_kv_packed_op() -> Callable[..., Any]:
    global _gqa_qk_norm_rope_5d_kv_packed_op
    if _gqa_qk_norm_rope_5d_kv_packed_op is not None:
        return _gqa_qk_norm_rope_5d_kv_packed_op
    with _op_lock:
        if _gqa_qk_norm_rope_5d_kv_packed_op is not None:
            return _gqa_qk_norm_rope_5d_kv_packed_op

        op = pallas.jax_op(
            "pallas::fused_gqa_qk_norm_rope_5d_kv_packed",
            _gqa_qk_norm_rope_5d_kv_packed_jax,
        )

        def _fake(
            qkv: torch.Tensor,
            cos_128: torch.Tensor,
            sin_128: torch.Tensor,
            q_weight: torch.Tensor,
            k_weight: torch.Tensor,
            eps: float,
            num_kv_heads: int,
            q_per_kv: int,
            head_dim: int,
            rotary_dim: int,
            is_gemma: bool,
        ):
            del cos_128, sin_128, q_weight, k_weight, eps, rotary_dim, is_gemma
            m = qkv.shape[0]
            q_size = num_kv_heads * q_per_kv * head_dim
            kv_size = num_kv_heads * head_dim
            return (
                torch.empty((m, q_size), dtype=torch.bfloat16, device=qkv.device),
                torch.empty((m, kv_size), dtype=torch.bfloat16, device=qkv.device),
                torch.empty((m, kv_size), dtype=torch.bfloat16, device=qkv.device),
            )

        op.register_fake(_fake)
        _gqa_qk_norm_rope_5d_kv_packed_op = op
        return op


def _get_fp8_dot_op() -> Callable[..., Any]:
    global _fp8_dot_op
    if _fp8_dot_op is not None:
        return _fp8_dot_op
    with _op_lock:
        if _fp8_dot_op is not None:
            return _fp8_dot_op
        op = pallas.jax_op("pallas::fp8_dot_prequant", _fp8_dot_prequant_jax)

        def _fake(
            x_q: torch.Tensor,
            x_scale: torch.Tensor,
            w_q: torch.Tensor,
            w_scale: torch.Tensor,
        ):
            del x_scale, w_scale
            return torch.empty(
                (x_q.shape[0], w_q.shape[1]),
                dtype=torch.bfloat16,
                device=x_q.device,
            )

        op.register_fake(_fake)
        _fp8_dot_op = op
        return op


def _get_concat_rows_inplace_op() -> Callable[..., Any]:
    global _concat_rows_inplace_op
    if _concat_rows_inplace_op is not None:
        return _concat_rows_inplace_op
    with _op_lock:
        if _concat_rows_inplace_op is not None:
            return _concat_rows_inplace_op
        op = pallas.jax_op("pallas::concat_rows_inplace", _concat_rows_inplace_jax)

        def _fake(a: torch.Tensor, b: torch.Tensor):
            return torch.empty(
                (a.shape[0] + b.shape[0], a.shape[1]),
                dtype=a.dtype,
                device=a.device,
            )

        op.register_fake(_fake)
        _concat_rows_inplace_op = op
        return op


def _get_add_rmsnorm_pure_bf16_op() -> Callable[..., Any]:
    global _add_rmsnorm_pure_bf16_op
    if _add_rmsnorm_pure_bf16_op is not None:
        return _add_rmsnorm_pure_bf16_op
    with _op_lock:
        if _add_rmsnorm_pure_bf16_op is not None:
            return _add_rmsnorm_pure_bf16_op
        op = pallas.jax_op(
            "pallas::fused_add_rmsnorm_bf16",
            _add_rmsnorm_pure_bf16_jax,
        )

        def _fake(
            x: torch.Tensor,
            residual: torch.Tensor,
            weight: torch.Tensor,
            eps: float,
            is_gemma: bool,
        ):
            del residual, weight, eps, is_gemma
            return (
                torch.empty_like(x),
                torch.empty_like(x),
            )

        op.register_fake(_fake)
        _add_rmsnorm_pure_bf16_op = op
        return op


def _get_add_rmsnorm_ba_pure_bf16_op() -> Callable[..., Any]:
    global _add_rmsnorm_ba_pure_bf16_op
    if _add_rmsnorm_ba_pure_bf16_op is not None:
        return _add_rmsnorm_ba_pure_bf16_op
    with _op_lock:
        if _add_rmsnorm_ba_pure_bf16_op is not None:
            return _add_rmsnorm_ba_pure_bf16_op
        op = pallas.jax_op(
            "pallas::fused_add_rmsnorm_ba_bf16",
            _add_rmsnorm_ba_pure_bf16_jax,
        )

        def _fake(
            x: torch.Tensor,
            residual: torch.Tensor,
            weight: torch.Tensor,
            w_ba: torch.Tensor,
            eps: float,
            is_gemma: bool,
        ):
            del residual, weight, eps, is_gemma
            return (
                torch.empty_like(x),
                torch.empty_like(x),
                torch.empty(
                    (x.shape[0], w_ba.shape[1]), dtype=torch.bfloat16, device=x.device
                ),
            )

        op.register_fake(_fake)
        _add_rmsnorm_ba_pure_bf16_op = op
        return op


def _get_sigmoid_gate_bf16_5d_contig_slice_op() -> Callable[..., Any]:
    global _sigmoid_gate_bf16_5d_contig_slice_op
    if _sigmoid_gate_bf16_5d_contig_slice_op is not None:
        return _sigmoid_gate_bf16_5d_contig_slice_op
    with _op_lock:
        if _sigmoid_gate_bf16_5d_contig_slice_op is not None:
            return _sigmoid_gate_bf16_5d_contig_slice_op
        op = pallas.jax_op(
            "pallas::fused_sigmoid_gate_bf16_5d_contig_slice",
            _sigmoid_gate_bf16_5d_jax,
        )

        def _fake(
            attn_out: torch.Tensor,
            qkv: torch.Tensor,
            num_kv_heads: int,
            q_per_kv: int,
            head_dim: int,
            row_offset: int,
            out_rows: int,
        ):
            del qkv, num_kv_heads, q_per_kv, head_dim, row_offset
            return torch.empty(
                (out_rows, attn_out.shape[1]),
                dtype=torch.bfloat16,
                device=attn_out.device,
            )

        op.register_fake(_fake)
        _sigmoid_gate_bf16_5d_contig_slice_op = op
        return op


def _linear_in_dim(layer: object) -> int:
    w = cast(torch.Tensor, cast(Any, layer).weight)
    if getattr(layer, KEEP_VLLM_LAYOUT_ATTR, False):
        return int(w.shape[1])
    return int(w.shape[0])


def _is_eligible_fp8_linear(
    layer: object, bytes_per_elem: int, *, allow_vllm_layout: bool = False
) -> bool:
    if not isinstance(
        layer,
        (
            ColumnParallelLinear,
            MergedColumnParallelLinear,
            QKVParallelLinear,
            RowParallelLinear,
        ),
    ):
        return False
    qm = getattr(layer, "quant_method", None)
    if not isinstance(qm, VllmFp8LinearMethodTPU):
        return False
    if getattr(qm, "w8a16_max_rows", 0) > 0:
        return False
    if getattr(layer, "bias", None) is not None:
        return False
    if getattr(layer, "skip_bias_add", False):
        return False
    if getattr(layer, "gather_output", False):
        return False
    if getattr(layer, ATTN_OUT_FENCE_OP_ATTR, None) is not None:
        return False
    keep_layout = bool(getattr(layer, KEEP_VLLM_LAYOUT_ATTR, False))
    if keep_layout and not allow_vllm_layout:
        return False
    if isinstance(layer, RowParallelLinear) and not getattr(
        layer, "input_is_parallel", True
    ):
        return False
    w: Any = getattr(layer, "weight", None)
    ws: Any = getattr(layer, "weight_scale", None)
    if not isinstance(w, torch.Tensor) or not isinstance(ws, torch.Tensor):
        return False
    if w.ndim != 2 or w.dtype != torch.float8_e4m3fn or ws.ndim != 1:
        return False
    in_dim, out_dim = (
        (w.shape[1], w.shape[0]) if keep_layout else (w.shape[0], w.shape[1])
    )
    if in_dim % _COL_ALIGN != 0 or ws.shape[0] != out_dim:
        return False
    return _pick_bm(_ROW_ALIGN, in_dim, bytes_per_elem) > 0


def _is_eligible_norm(norm: object) -> tuple[bool, bool]:
    if isinstance(norm, GemmaRMSNorm):
        is_gemma = not bool(getattr(norm, "_tpu_gemma_unit_offset_baked", False))
    elif isinstance(norm, RMSNorm):
        is_gemma = False
    else:
        return False, False
    if getattr(norm, "variance_size_override", None) is not None:
        return False, False
    w: Any = getattr(norm, "weight", None)
    if not isinstance(w, torch.Tensor) or w.ndim != 1 or w.shape[0] % _COL_ALIGN != 0:
        return False, False
    return True, is_gemma


def _is_eligible_mlp(mlp: object, require_gate_up: bool) -> bool:
    if getattr(mlp, "expert_gate", None) is not None:
        return False
    if not isinstance(getattr(mlp, "act_fn", None), SiluAndMul):
        return False
    gate_up: Any = getattr(mlp, "gate_up_proj", None)
    down: Any = getattr(mlp, "down_proj", None)
    if not isinstance(gate_up, MergedColumnParallelLinear) or not isinstance(
        down, RowParallelLinear
    ):
        return False
    if not _is_eligible_fp8_linear(down, bytes_per_elem=10):
        return False
    if require_gate_up and not _is_eligible_fp8_linear(gate_up, bytes_per_elem=14):
        return False
    down_w = cast(torch.Tensor, down.weight)
    gu_w = cast(torch.Tensor, gate_up.weight)
    return gu_w.shape[1] == 2 * down_w.shape[0]


def _can_run_fused_rows(x: torch.Tensor, min_rows: int) -> bool:
    if x.ndim != 2 or x.dtype != torch.bfloat16:
        return False
    m = x.shape[0]
    return isinstance(m, int) and m >= min_rows and m % _ROW_ALIGN == 0


def _wrap_mlp_silu(mlp: torch.nn.Module, min_rows: int) -> bool:
    if getattr(mlp, "_tpu_fused_fp8_wrapped", False):
        return False
    orig_forward = mlp.forward
    gate_up_proj = cast(Any, mlp.gate_up_proj)
    down_proj = cast(Any, mlp.down_proj)
    reduce_results = bool(down_proj.reduce_results and down_proj.tp_size > 1)
    silu_mul_op = _get_silu_mul_op()
    fp8_dot_op = _get_fp8_dot_op()

    def _fused_forward(x: torch.Tensor) -> torch.Tensor:
        if _can_run_fused_rows(x, min_rows):
            gate_up, _ = gate_up_proj(x)
            xq, xs = silu_mul_op(gate_up)
            out = fp8_dot_op(xq, xs, down_proj.weight, down_proj.weight_scale)
            if reduce_results:
                out = tensor_model_parallel_all_reduce(out)
            return out
        return orig_forward(x)

    cast(Any, mlp).forward = _fused_forward
    cast(Any, mlp)._tpu_fused_fp8_wrapped = True
    return True


def _wrap_prequant_col_linear(
    linear: torch.nn.Module,
    slot: list[tuple[torch.Tensor, ...] | None],
) -> None:
    orig_forward = linear.forward
    lin = cast(Any, linear)
    keep_layout = bool(getattr(lin, KEEP_VLLM_LAYOUT_ATTR, False))
    fp8_dot_op = _get_fp8_dot_op()

    def _forward(x: torch.Tensor) -> tuple[torch.Tensor, None]:
        cached = slot[0]
        if cached is not None and x is cached[0]:
            if len(cached) == 5:
                weight, weight_scale = cached[3], cached[4]
            else:
                weight = lin.weight.transpose(0, 1) if keep_layout else lin.weight
                weight_scale = lin.weight_scale
            out = fp8_dot_op(cached[1], cached[2], weight, weight_scale)
            return out, None
        return orig_forward(x)

    lin.forward = _forward


def _is_eligible_bf16_ba_linear(layer: object, in_width: int) -> tuple[bool, bool]:
    """Return (eligible, weight_is_flipped) for a small unquantized BF16 in_proj_ba."""
    if not isinstance(layer, (ColumnParallelLinear, MergedColumnParallelLinear)):
        return False, False
    qm = getattr(layer, "quant_method", None)
    if type(qm).__name__ not in (
        "VllmUnquantizedLinearMethod",
        "UnquantizedLinearMethod",
    ):
        return False, False
    if getattr(layer, "bias", None) is not None:
        return False, False
    if getattr(layer, "skip_bias_add", False) or getattr(layer, "gather_output", False):
        return False, False
    if getattr(layer, ATTN_OUT_FENCE_OP_ATTR, None) is not None:
        return False, False
    # Keep pinned [in_width, 128] bf16 weight <= 2 MiB inside the 24 MiB VMEM budget.
    if in_width * _COL_ALIGN * 2 > 2 * 1024 * 1024:
        return False, False
    w: Any = getattr(layer, "weight", None)
    if not isinstance(w, torch.Tensor) or w.ndim != 2 or w.dtype != torch.bfloat16:
        return False, False
    flipped = bool(getattr(layer, WEIGHT_FLIPPED_ATTR, False)) and not bool(
        getattr(layer, KEEP_VLLM_LAYOUT_ATTR, False)
    )
    in_dim, out_dim = (w.shape[0], w.shape[1]) if flipped else (w.shape[1], w.shape[0])
    if in_dim != in_width or out_dim <= 0 or out_dim > _COL_ALIGN:
        return False, False
    orig_out = int(getattr(layer, _BA_ORIG_OUT_DIM_ATTR, out_dim) or out_dim)
    if getattr(layer, "output_size_per_partition", orig_out) != orig_out:
        return False, False
    return True, flipped


def _prepad_ba_linear_weight(
    linear: Any, in_width: int, flipped: bool
) -> tuple[bool, int]:
    """Pre-transpose and zero-pad BF16 in_proj_ba weight to [in_width, _COL_ALIGN]."""
    w: Any = getattr(linear, "weight", None)
    if not isinstance(w, torch.Tensor) or w.ndim != 2 or w.is_meta:
        return flipped, 0
    existing = int(getattr(linear, _BA_ORIG_OUT_DIM_ATTR, 0) or 0)
    if existing > 0 and flipped and tuple(w.shape) == (in_width, _COL_ALIGN):
        return True, existing
    in_dim, out_dim = (w.shape[0], w.shape[1]) if flipped else (w.shape[1], w.shape[0])
    if in_dim != in_width or out_dim <= 0 or out_dim > _COL_ALIGN:
        return flipped, 0
    if flipped and out_dim == _COL_ALIGN:
        return True, 0
    with torch.no_grad():
        w_2d = w.detach() if flipped else w.detach().transpose(0, 1)
        if out_dim < _COL_ALIGN:
            w_2d = torch.nn.functional.pad(w_2d, (0, _COL_ALIGN - out_dim))
        w_new = fresh_buffer(w_2d.contiguous())
        replace_parameter(
            linear, "weight", torch.nn.Parameter(w_new, requires_grad=False)
        )
        if linear.weight.device.type == "tpu":
            synchronize_tensors([linear.weight], wait=True)
    setattr(linear, WEIGHT_FLIPPED_ATTR, True)
    setattr(linear, KEEP_VLLM_LAYOUT_ATTR, False)
    setattr(linear, _BA_ORIG_OUT_DIM_ATTR, out_dim)
    if not getattr(linear, _BA_PADDED_FWD_ATTR, False):

        def _padded_forward(x: torch.Tensor) -> tuple[torch.Tensor, None]:
            valid_out = int(getattr(linear, _BA_ORIG_OUT_DIM_ATTR))
            return torch.matmul(x, linear.weight)[..., :valid_out], None

        linear.forward = _padded_forward
        setattr(linear, _BA_PADDED_FWD_ATTR, True)
    return True, out_dim


def _wrap_precomputed_col_linear(
    linear: torch.nn.Module,
    slot: list[tuple[torch.Tensor, torch.Tensor] | None],
) -> None:
    orig_forward = linear.forward
    lin = cast(Any, linear)

    def _forward(x: torch.Tensor) -> tuple[torch.Tensor, None]:
        cached = slot[0]
        if cached is not None and x is cached[0]:
            return cached[1], None
        return orig_forward(x)

    lin.forward = _forward


def _wrap_decoder_layer(
    layer: torch.nn.Module, fuse_input_norm: bool, min_rows: int
) -> tuple[bool, str]:
    if getattr(layer, "_tpu_fused_fp8_wrapped", False):
        return False, "none"
    if getattr(layer, "layer_scale", False):
        return False, "none"
    if getattr(layer, "use_attn_reduce_scatter_for_moe", False):
        return False, "none"
    layer_type = getattr(layer, "layer_type", None)
    if layer_type not in ("full_attention", "linear_attention"):
        return False, "none"
    post_norm = getattr(layer, "post_attention_layernorm", None)
    ok_post, post_is_gemma = _is_eligible_norm(post_norm)
    mlp = getattr(layer, "mlp", None)
    if not ok_post or mlp is None or not _is_eligible_mlp(mlp, require_gate_up=True):
        return False, "none"
    if (
        cast(torch.Tensor, cast(Any, post_norm).weight).shape[0]
        != cast(torch.Tensor, cast(Any, mlp).gate_up_proj.weight).shape[0]
    ):
        return False, "none"

    post_norm_m = cast(Any, post_norm)
    post_eps = float(post_norm_m.variance_epsilon)
    mlp_m = cast(Any, mlp)
    gate_up_proj = cast(Any, mlp_m.gate_up_proj)
    down_proj = cast(Any, mlp_m.down_proj)
    reduce_results = bool(down_proj.reduce_results and down_proj.tp_size > 1)
    orig_mlp_forward = mlp_m.forward

    in_norm_m = cast(Any, getattr(layer, "input_layernorm", None))
    ok_in, in_is_gemma = _is_eligible_norm(in_norm_m)
    in_eps = float(in_norm_m.variance_epsilon) if ok_in else 0.0
    in_slot: list[tuple[torch.Tensor, ...] | None] = [None]
    ba_slot: list[tuple[torch.Tensor, torch.Tensor] | None] = [None]
    in_mode = "none"
    add_rmsnorm_op = _get_add_rmsnorm_op()
    add_rmsnorm_bf16_op: Callable[..., Any] | None = None
    add_rmsnorm_ba_op: Callable[..., Any] | None = None
    qkvz_linear_m: Any = None
    qkvz_keep_layout = False
    ba_linear_m: Any = None
    ba_weight_flipped = False
    ba_orig_out = 0
    silu_mul_op = _get_silu_mul_op()
    fp8_dot_op = _get_fp8_dot_op()
    if fuse_input_norm and ok_in:
        in_width = cast(torch.Tensor, in_norm_m.weight).shape[0]
        if layer_type == "full_attention":
            attn = getattr(layer, "self_attn", None)
            qkv = getattr(attn, "qkv_proj", None)
            if (
                attn is not None
                and type(attn).__name__ == "Qwen3NextAttention"
                and _is_eligible_fp8_linear(qkv, bytes_per_elem=14)
                and cast(torch.Tensor, cast(Any, qkv).weight).shape[0] == in_width
            ):
                _wrap_prequant_col_linear(cast(torch.nn.Module, qkv), in_slot)
                in_mode = "gqa"
        elif layer_type == "linear_attention":
            attn = getattr(layer, "linear_attn", None)
            qkvz = getattr(attn, "in_proj_qkvz", None)
            qkv = getattr(attn, "in_proj_qkv", None)
            z = getattr(attn, "in_proj_z", None)
            if (
                attn is not None
                and qkv is None
                and _is_eligible_fp8_linear(
                    qkvz, bytes_per_elem=18, allow_vllm_layout=True
                )
                and _linear_in_dim(qkvz) == in_width
            ):
                _wrap_prequant_col_linear(cast(torch.nn.Module, qkvz), in_slot)
                add_rmsnorm_bf16_op = _get_add_rmsnorm_bf16_op()
                in_proj_ba = getattr(attn, "in_proj_ba", None)
                ok_ba, ba_weight_flipped = _is_eligible_bf16_ba_linear(
                    in_proj_ba, in_width
                )
                if ok_ba and in_proj_ba is not None:
                    ba_weight_flipped, ba_orig_out = _prepad_ba_linear_weight(
                        in_proj_ba, in_width, ba_weight_flipped
                    )
                    _wrap_precomputed_col_linear(
                        cast(torch.nn.Module, in_proj_ba), ba_slot
                    )
                    add_rmsnorm_ba_op = _get_add_rmsnorm_ba_op()
                    qkvz_linear_m = cast(Any, qkvz)
                    qkvz_keep_layout = bool(
                        getattr(qkvz_linear_m, KEEP_VLLM_LAYOUT_ATTR, False)
                    )
                    ba_linear_m = cast(Any, in_proj_ba)
                in_mode = "gdn"
            elif (
                attn is not None
                and _is_eligible_fp8_linear(qkv, bytes_per_elem=18)
                and _is_eligible_fp8_linear(z, bytes_per_elem=18)
                and _linear_in_dim(qkv) == in_width
                and _linear_in_dim(z) == in_width
            ):
                _wrap_prequant_col_linear(cast(torch.nn.Module, qkv), in_slot)
                _wrap_prequant_col_linear(cast(torch.nn.Module, z), in_slot)
                add_rmsnorm_bf16_op = _get_add_rmsnorm_bf16_op()
                in_mode = "gdn"

    layer_m = cast(Any, layer)

    def _fused_layer_forward(
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        positions: torch.Tensor,
        **kwargs: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del kwargs
        can_fuse = _can_run_fused_rows(hidden_states, min_rows)
        if residual is None:
            residual = hidden_states
            hidden_states = in_norm_m(hidden_states)
            used_in_slot = False
        elif can_fuse and in_mode == "gqa":
            residual, xq, xs = add_rmsnorm_op(
                hidden_states, residual, in_norm_m.weight, in_eps, in_is_gemma
            )
            # Qwen3NextAttention.forward passes hidden_states directly into
            # qkv_proj without reading it; residual serves as identity sentinel.
            in_slot[0] = (residual, xq, xs)
            hidden_states = residual
            used_in_slot = True
        elif (
            can_fuse
            and in_mode == "gdn"
            and add_rmsnorm_ba_op is not None
            and not (
                callable(
                    getattr(layer_m.linear_attn, "_has_active_pooled_pcp_state", None)
                )
                and layer_m.linear_attn._has_active_pooled_pcp_state(
                    getattr(layer_m.linear_attn, "kv_cache", None)
                )
            )
        ):
            # Preserve FX placeholder lift order (in_norm, qkvz.weight,
            # qkvz.weight_scale, ba.weight) to match the unfused trace checked
            # by shape_variants._signature across token-bucket retraces.
            in_w = in_norm_m.weight.view(-1)
            w_qkvz = (
                qkvz_linear_m.weight.transpose(0, 1)
                if qkvz_keep_layout
                else qkvz_linear_m.weight.view(qkvz_linear_m.weight.shape)
            )
            ws_qkvz = qkvz_linear_m.weight_scale.view(-1)
            w_ba = (
                ba_linear_m.weight
                if ba_weight_flipped
                else ba_linear_m.weight.transpose(0, 1)
            )
            residual, xq, xs, ba_out = add_rmsnorm_ba_op(
                hidden_states,
                residual,
                in_w,
                w_ba,
                in_eps,
                in_is_gemma,
            )
            if ba_orig_out > 0:
                ba_out = ba_out[:, :ba_orig_out]
            in_slot[0] = (residual, xq, xs, w_qkvz, ws_qkvz)
            ba_slot[0] = (residual, ba_out)
            hidden_states = residual
            used_in_slot = True
        elif can_fuse and in_mode == "gdn" and add_rmsnorm_bf16_op is not None:
            residual, hidden_states, xq, xs = add_rmsnorm_bf16_op(
                hidden_states, residual, in_norm_m.weight, in_eps, in_is_gemma
            )
            in_slot[0] = (hidden_states, xq, xs)
            used_in_slot = True
        else:
            hidden_states, residual = in_norm_m(hidden_states, residual)
            used_in_slot = False

        try:
            if layer_type == "linear_attention":
                hidden_states = layer_m.linear_attn(hidden_states=hidden_states)
            else:
                hidden_states = layer_m.self_attn(
                    hidden_states=hidden_states,
                    positions=positions,
                )
        finally:
            if used_in_slot:
                in_slot[0] = None
                ba_slot[0] = None

        if _can_run_fused_rows(hidden_states, min_rows):
            residual, yq, ys = add_rmsnorm_op(
                hidden_states, residual, post_norm_m.weight, post_eps, post_is_gemma
            )
            gate_up = fp8_dot_op(yq, ys, gate_up_proj.weight, gate_up_proj.weight_scale)
            aq, as_ = silu_mul_op(gate_up)
            out = fp8_dot_op(aq, as_, down_proj.weight, down_proj.weight_scale)
            if reduce_results:
                out = tensor_model_parallel_all_reduce(out)
            return out, residual

        hidden_states, residual = post_norm_m(hidden_states, residual)
        hidden_states = orig_mlp_forward(hidden_states)
        return hidden_states, residual

    layer_m.forward = _fused_layer_forward
    layer_m._tpu_fused_fp8_wrapped = True
    layer_m._tpu_fused_gdn_ba_wrapped = add_rmsnorm_ba_op is not None
    return True, in_mode


def _wrap_gdn_output_proj(attn: torch.nn.Module, min_rows: int) -> bool:
    if getattr(attn, "_tpu_fused_fp8_out_wrapped", False):
        return False
    orig_apply = getattr(attn, "_apply_output_projection", None)
    if not callable(orig_apply):
        return False
    norm = getattr(attn, "norm", None)
    if not isinstance(norm, RMSNormGated):
        return False
    if (
        getattr(norm, "group_size", None) is not None
        or not bool(getattr(norm, "norm_before_gate", False))
        or getattr(norm, "activation", None) not in ("silu", "swish")
        or getattr(norm, "bias", None) is not None
    ):
        return False
    nw: Any = getattr(norm, "weight", None)
    if (
        not isinstance(nw, torch.Tensor)
        or nw.ndim != 1
        or nw.shape[0] % _COL_ALIGN != 0
    ):
        return False
    num_v_heads = getattr(attn, "num_v_heads", None)
    tp_size = getattr(attn, "tp_size", None)
    head_v_dim = getattr(attn, "head_v_dim", None)
    if (
        type(num_v_heads) is not int
        or type(tp_size) is not int
        or type(head_v_dim) is not int
        or num_v_heads <= 0
        or tp_size <= 0
        or num_v_heads % tp_size != 0
        or head_v_dim != nw.shape[0]
    ):
        return False
    local_num_v_heads = num_v_heads // tp_size
    out_in_dim = local_num_v_heads * head_v_dim
    out_proj = getattr(attn, "out_proj", None)
    if not isinstance(out_proj, RowParallelLinear):
        return False
    if not _is_eligible_fp8_linear(out_proj, bytes_per_elem=10):
        return False
    out_proj_m = cast(Any, out_proj)
    if cast(torch.Tensor, out_proj_m.weight).shape[0] != out_in_dim:
        return False

    attn_m = cast(Any, attn)
    norm_m = cast(Any, norm)
    eps = float(norm_m.eps)
    reduce_results = bool(out_proj_m.reduce_results and out_proj_m.tp_size > 1)
    can_3d_out = (
        local_num_v_heads >= _ROW_ALIGN
        and local_num_v_heads % _ROW_ALIGN == 0
        and _COL_ALIGN * out_in_dim * 10 <= _VMEM_BUDGET_BYTES
    )
    qkv_size = 0
    can_raw_qkvz = False
    if (
        can_3d_out
        and not hasattr(attn_m, "in_proj_qkv")
        and getattr(attn_m, "in_proj_qkvz", None) is not None
        and getattr(attn_m, "in_proj_ba", None) is not None
        and hasattr(attn_m, "kv_cache")
        and callable(getattr(attn_m, "_has_active_pooled_pcp_state", None))
        and not bool(getattr(attn_m, "_pcp_streaming_configured", False))
        and callable(getattr(attn_m, "forward_projected", None))
    ):
        geom = getattr(attn_m, "tp_head_geometry", None)
        head_k_dim = getattr(attn_m, "head_k_dim", None)
        value_dim = getattr(attn_m, "value_dim", None)
        if (
            geom is not None
            and callable(getattr(geom, "local_conv_dim", None))
            and type(head_k_dim) is int
            and head_k_dim > 0
            and type(value_dim) is int
            and value_dim == out_in_dim * tp_size
        ):
            cand_qkv = int(geom.local_conv_dim(head_k_dim, head_v_dim))
            if cand_qkv > 0 and cand_qkv % _COL_ALIGN == 0:
                g = math.gcd(cand_qkv, out_in_dim)
                if g % _COL_ALIGN == 0 and (out_in_dim // g) <= 8:
                    qkv_size = cand_qkv
                    can_raw_qkvz = True
    expected_qkvz_dim = qkv_size + out_in_dim
    raw_min_rows = max(min_rows, _COL_ALIGN)

    rmsnorm_gated_op = _get_rmsnorm_gated_op()
    rmsnorm_gated_3d_op = _get_rmsnorm_gated_3d_op() if can_3d_out else None
    rmsnorm_gated_3d_slice_op = _get_rmsnorm_gated_3d_slice_op() if can_3d_out else None
    fp8_dot_op = _get_fp8_dot_op()
    split_out_slot: list[Any] = [None]
    split_in_slot: list[Any] = [None]
    fp8_epi_slot: list[Any] | None = None
    if envs.TPU_GDN_FUSED_FP8_EPILOGUE and not envs.TPU_GDN_SCHUR_TRI_INV:
        logger.warning_once(
            "Ignoring TPU_GDN_FUSED_FP8_EPILOGUE=1 because "
            "TPU_GDN_SCHUR_TRI_INV is not enabled."
        )
    elif (
        envs.TPU_GDN_FUSED_FP8_EPILOGUE
        and can_raw_qkvz
        and rmsnorm_gated_3d_op is not None
        and getattr(attn_m, "conv_kernel_size", None) == 4
        and getattr(attn_m, "_gdn_pooled_fp8_op", None) is not None
        and nw.dtype in (torch.bfloat16, torch.float32)
    ):
        fp8_epi_slot = [None]

    def _fused_apply_output_projection(
        core_attn_out: torch.Tensor,
        z: torch.Tensor,
        num_tokens: int,
    ) -> torch.Tensor:
        pre_fp8 = fp8_epi_slot[0] if fp8_epi_slot is not None else None
        if pre_fp8 is not None and core_attn_out is pre_fp8[0]:
            xq, xs = pre_fp8
            if (
                split_out_slot[0] is not None
                and reduce_results
                and num_tokens % 256 == 0
            ):
                half = _split_m_first_rows(num_tokens)
                o0 = fp8_dot_op(
                    xq[:half], xs[:half], out_proj_m.weight, out_proj_m.weight_scale
                )
                a0 = tensor_model_parallel_all_reduce(o0)
                o1 = fp8_dot_op(
                    xq[half:], xs[half:], out_proj_m.weight, out_proj_m.weight_scale
                )
                split_out_slot[0] = (a0, o1)
                return a0
            out = fp8_dot_op(xq, xs, out_proj_m.weight, out_proj_m.weight_scale)
            if reduce_results:
                out = tensor_model_parallel_all_reduce(out)
            return out
        is_raw_qkvz = (
            can_raw_qkvz
            and isinstance(num_tokens, int)
            and isinstance(z, torch.Tensor)
            and z.shape == (num_tokens, expected_qkvz_dim)
        )
        if (
            isinstance(num_tokens, int)
            and num_tokens >= min_rows
            and num_tokens % _ROW_ALIGN == 0
            and core_attn_out.dtype == torch.bfloat16
            and isinstance(z, torch.Tensor)
            and z.dtype == torch.bfloat16
        ):
            shape_3d = (num_tokens, local_num_v_heads, head_v_dim)
            shape_2d = (num_tokens, out_in_dim)
            if core_attn_out.shape in (shape_3d, shape_2d):
                if (
                    is_raw_qkvz
                    and rmsnorm_gated_3d_op is not None
                    and num_tokens >= raw_min_rows
                    and num_tokens % _COL_ALIGN == 0
                ):
                    if (
                        split_out_slot[0] is not None
                        and rmsnorm_gated_3d_slice_op is not None
                        and reduce_results
                        and num_tokens % 256 == 0
                    ):
                        h0 = _split_m_first_rows(num_tokens)
                        h1 = num_tokens - h0
                        core_2d = core_attn_out.reshape(num_tokens, out_in_dim)
                        xq0, xs0 = rmsnorm_gated_3d_slice_op(
                            core_2d, z, norm_m.weight, eps, qkv_size, 0, h0
                        )
                        o0 = fp8_dot_op(
                            xq0, xs0, out_proj_m.weight, out_proj_m.weight_scale
                        )
                        a0 = tensor_model_parallel_all_reduce(o0)
                        xq1, xs1 = rmsnorm_gated_3d_slice_op(
                            core_2d, z, norm_m.weight, eps, qkv_size, h0, h1
                        )
                        o1 = fp8_dot_op(
                            xq1, xs1, out_proj_m.weight, out_proj_m.weight_scale
                        )
                        split_out_slot[0] = (a0, o1)
                        return a0
                    xq, xs = rmsnorm_gated_3d_op(
                        core_attn_out.reshape(num_tokens, out_in_dim),
                        z,
                        norm_m.weight,
                        eps,
                        qkv_size,
                    )
                elif z.shape in (shape_3d, shape_2d):
                    if (
                        rmsnorm_gated_3d_op is not None
                        and num_tokens >= _COL_ALIGN
                        and num_tokens % _COL_ALIGN == 0
                    ):
                        xq, xs = rmsnorm_gated_3d_op(
                            core_attn_out.reshape(num_tokens, out_in_dim),
                            z.reshape(num_tokens, out_in_dim),
                            norm_m.weight,
                            eps,
                            0,
                        )
                    else:
                        xq, xs = rmsnorm_gated_op(
                            core_attn_out.reshape(num_tokens, out_in_dim),
                            z.reshape(num_tokens, out_in_dim),
                            norm_m.weight,
                            eps,
                        )
                else:
                    xq = xs = None
                if xq is not None:
                    out = fp8_dot_op(xq, xs, out_proj_m.weight, out_proj_m.weight_scale)
                    if reduce_results:
                        out = tensor_model_parallel_all_reduce(out)
                    return out
        if is_raw_qkvz:
            z = z[:, qkv_size:].reshape(num_tokens, local_num_v_heads, head_v_dim)
        return orig_apply(core_attn_out, z, num_tokens)

    if can_raw_qkvz:
        orig_forward = attn_m.forward

        def _fused_gdn_forward(hidden_states: torch.Tensor) -> torch.Tensor:
            if attn_m._has_active_pooled_pcp_state(attn_m.kv_cache):
                return orig_forward(hidden_states)
            pre = split_in_slot[0]
            if pre is not None and hidden_states is pre[0]:
                mixed_qkvz, ba = pre[1], pre[2]
                b, a = ba.chunk(2, dim=-1)
                return attn_m.forward_projected(
                    mixed_qkvz, mixed_qkvz, b.contiguous(), a.contiguous()
                )
            num_tokens = hidden_states.size(0)
            if (
                isinstance(num_tokens, int)
                and num_tokens >= raw_min_rows
                and num_tokens % _COL_ALIGN == 0
                and hidden_states.dtype == torch.bfloat16
            ):
                mixed_qkvz, _ = attn_m.in_proj_qkvz(hidden_states)
                ba, _ = attn_m.in_proj_ba(hidden_states)
                b, a = ba.chunk(2, dim=-1)
                b = b.contiguous()
                a = a.contiguous()
                if (
                    mixed_qkvz.ndim == 2
                    and mixed_qkvz.dtype == torch.bfloat16
                    and mixed_qkvz.shape == (num_tokens, expected_qkvz_dim)
                ):
                    return attn_m.forward_projected(mixed_qkvz, mixed_qkvz, b, a)
                mixed_qkv, z = mixed_qkvz.split([qkv_size, out_in_dim], dim=-1)
                z = z.reshape(num_tokens, local_num_v_heads, head_v_dim)
                return attn_m.forward_projected(mixed_qkv, z, b, a)
            return orig_forward(hidden_states)

        attn_m.forward = _fused_gdn_forward

    attn_m._apply_output_projection = _fused_apply_output_projection
    attn_m._tpu_fused_fp8_out_wrapped = True
    attn_m._tpu_fused_gdn_qkvz_3d_enabled = can_raw_qkvz
    attn_m._tpu_split_m_out_slot = split_out_slot
    attn_m._tpu_split_m_in_slot = split_in_slot
    attn_m._tpu_gdn_fp8_epi_slot = fp8_epi_slot
    attn_m._tpu_gdn_fp8_epi_qkvz_dim = (
        expected_qkvz_dim if fp8_epi_slot is not None else 0
    )
    attn_m._tpu_split_m_out_ready = bool(
        can_raw_qkvz and rmsnorm_gated_3d_op is not None and reduce_results
    )
    return True


def _permute_tensor_axis(
    t: torch.Tensor, axis: int, perm: torch.Tensor
) -> torch.Tensor:
    """Permute ``t`` along ``axis`` into a fresh device buffer (FP8-safe on TPU)."""
    if t.dtype == torch.float8_e4m3fn and t.device.type == "tpu":
        return fresh_buffer(
            t.detach().to(torch.bfloat16).index_select(axis, perm).to(t.dtype)
        )
    return fresh_buffer(t.detach().index_select(axis, perm))


def _deinterleave_qkv_proj_weights(
    attn: Any,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> bool:
    """De-interleave GQA ``qkv_proj`` columns to contiguous ``[Q, G, K, V]``.

    Replaces ``attn._project_qkv_gate`` with the matching contiguous split path
    so decode, fallback, and unaligned batches stay bit-exact (0 ULP).
    """
    if getattr(attn, "_tpu_qkv_deinterleaved", False):
        return True
    qkv_proj = getattr(attn, "qkv_proj", None)
    if not isinstance(
        qkv_proj,
        (ColumnParallelLinear, MergedColumnParallelLinear, QKVParallelLinear),
    ):
        return False
    q_size = num_heads * head_dim
    kv_size = num_kv_heads * head_dim
    total_out = 2 * q_size + 2 * kv_size
    w: Any = getattr(qkv_proj, "weight", None)
    if not isinstance(w, torch.Tensor) or w.ndim != 2 or w.is_meta:
        return False
    qm = getattr(qkv_proj, "quant_method", None)
    keep_layout = bool(getattr(qkv_proj, KEEP_VLLM_LAYOUT_ATTR, False))
    if isinstance(qm, VllmFp8LinearMethodTPU):
        out_axis = 0 if keep_layout else 1
    else:
        flipped = (
            bool(getattr(qkv_proj, WEIGHT_FLIPPED_ATTR, False)) and not keep_layout
        )
        out_axis = 1 if flipped else 0
    if int(w.shape[out_axis]) != total_out:
        return False
    ws: Any = getattr(qkv_proj, "weight_scale", None)
    if ws is not None:
        if (
            not isinstance(ws, torch.Tensor)
            or ws.is_meta
            or ws.ndim != 1
            or int(ws.shape[0]) != total_out
        ):
            return False
    elif getattr(qkv_proj, "weight_scale_inv", None) is not None:
        return False
    bias: Any = getattr(qkv_proj, "bias", None)
    if bias is not None and (
        not isinstance(bias, torch.Tensor)
        or bias.is_meta
        or bias.ndim != 1
        or int(bias.shape[0]) != total_out
    ):
        return False

    perm_list: list[int] = []
    for h in range(num_heads):
        perm_list.extend(range(2 * h * head_dim, (2 * h + 1) * head_dim))
    for h in range(num_heads):
        perm_list.extend(range((2 * h + 1) * head_dim, (2 * h + 2) * head_dim))
    perm_list.extend(range(2 * q_size, total_out))

    tpu_bufs: list[torch.Tensor] = []
    with torch.no_grad():
        perm = torch.tensor(perm_list, dtype=torch.long, device=w.device)
        w_new = _permute_tensor_axis(w, out_axis, perm)
        w.data = w_new
        if w_new.device.type == "tpu":
            tpu_bufs.append(w_new)
        if ws is not None:
            ws_perm = perm if ws.device == w.device else perm.to(ws.device)
            ws_new = _permute_tensor_axis(ws, 0, ws_perm)
            ws.data = ws_new
            if ws_new.device.type == "tpu":
                tpu_bufs.append(ws_new)
        if bias is not None:
            b_perm = perm if bias.device == w.device else perm.to(bias.device)
            b_new = _permute_tensor_axis(bias, 0, b_perm)
            bias.data = b_new
            if b_new.device.type == "tpu":
                tpu_bufs.append(b_new)
    if tpu_bufs:
        synchronize_tensors(tpu_bufs, wait=True)

    def _project_qkv_gate_contig(
        qkv: torch.Tensor,
        positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        q, gate, k, v = qkv.split([q_size, q_size, kv_size, kv_size], dim=-1)
        q = attn.q_norm(q.view(-1, num_heads, head_dim)).view(-1, q_size)
        k = attn.k_norm(k.view(-1, num_kv_heads, head_dim)).view(-1, kv_size)
        q, k = attn.rotary_emb(positions, q, k)
        return q, k, v, gate

    attn._project_qkv_gate = _project_qkv_gate_contig
    attn._tpu_qkv_deinterleaved = True
    return True


def _eval_gqa_rope_cos_sin_128(
    rotary_emb: Any,
    positions: torch.Tensor,
    query: torch.Tensor,
    num_tokens: int,
    rotary_dim: int,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Compute 128-lane padded ``(cos_128, sin_128)`` matching ``rotary_emb``."""
    spec = getattr(rotary_emb, "_in_graph_spec", None)
    if spec is not None:
        pos_for_freq, pos_tokens = rope_in_graph._prepare_in_graph_positions(
            positions, spec.dim_modalities, is_mrope=spec.is_mrope
        )
        if pos_tokens != num_tokens:
            return None
        target_dtype = query.dtype if spec.match_query_dtype else spec.cache_dtype
        cos_sin = rope_in_graph.eval_spec_cos_sin(spec, pos_for_freq, target_dtype)
        if cos_sin.shape[-1] != rotary_dim:
            return None
        cos, sin = cos_sin.chunk(2, dim=-1)
    else:
        match_fn = getattr(rotary_emb, "_match_cos_sin_cache_dtype", None)
        cache = (
            match_fn(query)
            if callable(match_fn)
            else getattr(rotary_emb, "cos_sin_cache", None)
        )
        if (
            not isinstance(cache, torch.Tensor)
            or cache.ndim != 2
            or cache.shape[0] == 0
            or cache.shape[1] != rotary_dim
        ):
            return None
        if positions.ndim == 1:
            if positions.shape[0] != num_tokens:
                return None
            cos_sin = cache[positions]
            cos, sin = cos_sin.chunk(2, dim=-1)
        elif positions.ndim == 2:
            mrope_section = getattr(rotary_emb, "mrope_section", None)
            if (
                not mrope_section
                or positions.shape[0] != 3
                or positions.shape[1] != num_tokens
            ):
                return None
            cos_sin = cache[positions]
            cos, sin = cos_sin.chunk(2, dim=-1)
            if getattr(rotary_emb, "mrope_interleaved", False):
                cos = apply_interleaved_rope(cos, mrope_section)
                sin = apply_interleaved_rope(sin, mrope_section)
            else:
                cos = torch.cat(
                    [m[i] for i, m in enumerate(cos.split(mrope_section, dim=-1))],
                    dim=-1,
                )
                sin = torch.cat(
                    [m[i] for i, m in enumerate(sin.split(mrope_section, dim=-1))],
                    dim=-1,
                )
        else:
            return None
    cos_pair = torch.cat((cos, cos), dim=-1)
    sin_pair = torch.cat((-sin, sin), dim=-1)
    pad = _COL_ALIGN - rotary_dim
    if pad > 0:
        cos_128 = F.pad(cos_pair, (0, pad), value=1.0)
        sin_128 = F.pad(sin_pair, (0, pad), value=0.0)
    else:
        cos_128 = cos_pair
        sin_128 = sin_pair
    return cos_128, sin_128


def _wrap_gqa_output_proj(attn: torch.nn.Module, min_rows: int) -> bool:
    if getattr(attn, "_tpu_fused_fp8_out_wrapped", False):
        return False
    if type(attn).__name__ != "Qwen3NextAttention":
        return False
    if not bool(getattr(attn, "attn_output_gate", False)):
        return False
    if (
        not callable(getattr(attn, "_project_qkv_gate", None))
        or getattr(attn, "qkv_proj", None) is None
        or getattr(attn, "attn", None) is None
    ):
        return False
    o_proj = getattr(attn, "o_proj", None)
    if not isinstance(o_proj, RowParallelLinear) or not _is_eligible_fp8_linear(
        o_proj, bytes_per_elem=10
    ):
        return False

    attn_m = cast(Any, attn)
    o_proj_m = cast(Any, o_proj)
    o_in_dim = int(cast(torch.Tensor, o_proj_m.weight).shape[0])
    reduce_results = bool(o_proj_m.reduce_results and o_proj_m.tp_size > 1)
    num_heads = int(getattr(attn_m, "num_heads", 0) or 0)
    num_kv_heads = int(getattr(attn_m, "num_kv_heads", 0) or 0)
    head_dim = int(getattr(attn_m, "head_dim", 0) or 0)
    q_size = int(getattr(attn_m, "q_size", 0) or 0)
    kv_size = int(getattr(attn_m, "kv_size", 0) or (num_kv_heads * head_dim))
    total_out = 2 * q_size + 2 * kv_size
    q_per_kv = (num_heads // num_kv_heads) if num_kv_heads > 0 else 0
    can_5d_gate = (
        num_kv_heads >= 1
        and num_heads >= 2
        and head_dim >= _COL_ALIGN
        and head_dim % _COL_ALIGN == 0
        and num_heads % num_kv_heads == 0
        and q_per_kv >= 2
        and q_per_kv % 2 == 0
        and num_heads * head_dim == o_in_dim
        and q_size == o_in_dim
        and 128 * o_in_dim * 14 <= _VMEM_BUDGET_BYTES
        and not bool(getattr(attn_m, "use_fused_qk_norm_rope_gate", False))
    )
    g_blk_w = math.gcd(q_size, total_out) if (q_size > 0 and total_out > 0) else 0
    deinterleaved = False
    if (
        envs.TPU_GQA_FUSED_PRE_ATTN
        and can_5d_gate
        and kv_size == num_kv_heads * head_dim
        and g_blk_w >= _COL_ALIGN
        and g_blk_w % head_dim == 0
        and q_size // g_blk_w <= 8
    ):
        deinterleaved = _deinterleave_qkv_proj_weights(
            attn_m, num_heads, num_kv_heads, head_dim
        )

    gqa_pre_attn_op: Callable[..., Any] | None = None
    qk_eps = 0.0
    qk_is_gemma = False
    rotary_dim = 0
    if deinterleaved:
        q_norm = getattr(attn_m, "q_norm", None)
        k_norm = getattr(attn_m, "k_norm", None)
        rotary_emb = getattr(attn_m, "rotary_emb", None)
        ok_qn, q_is_gemma = _is_eligible_norm(q_norm)
        ok_kn, k_is_gemma = _is_eligible_norm(k_norm)
        q_eps = float(getattr(q_norm, "variance_epsilon", -1.0)) if ok_qn else -1.0
        k_eps = float(getattr(k_norm, "variance_epsilon", -2.0)) if ok_kn else -2.0
        spec = getattr(rotary_emb, "_in_graph_spec", None)
        r_dim = int(
            getattr(spec, "rotary_dim", getattr(rotary_emb, "rotary_dim", 0)) or 0
        )
        r_neox = bool(
            getattr(spec, "is_neox_style", getattr(rotary_emb, "is_neox_style", False))
        )
        r_hsz = int(getattr(rotary_emb, "head_size", 0) or 0)
        kv_total = 2 * kv_size
        if (
            ok_qn
            and ok_kn
            and q_is_gemma == k_is_gemma
            and q_eps == k_eps
            and q_eps >= 0.0
            and int(cast(torch.Tensor, cast(Any, q_norm).weight).shape[0]) == head_dim
            and int(cast(torch.Tensor, cast(Any, k_norm).weight).shape[0]) == head_dim
            and r_neox
            and r_hsz == head_dim
            and 0 < r_dim <= _COL_ALIGN
            and r_dim % 2 == 0
            and kv_total >= _COL_ALIGN
            and kv_total % _COL_ALIGN == 0
            and (2 * q_size) % kv_total == 0
        ):
            qk_eps = q_eps
            qk_is_gemma = q_is_gemma
            rotary_dim = r_dim
            gqa_pre_attn_op = _get_gqa_qk_norm_rope_5d_op()

    sigmoid_gate_op = _get_sigmoid_gate_op()
    if can_5d_gate and deinterleaved:
        sigmoid_gate_5d_op = _get_sigmoid_gate_5d_contig_op()
        sigmoid_gate_5d_slice_op = _get_sigmoid_gate_5d_contig_slice_op()
    elif can_5d_gate:
        sigmoid_gate_5d_op = _get_sigmoid_gate_5d_op()
        sigmoid_gate_5d_slice_op = _get_sigmoid_gate_5d_slice_op()
    else:
        sigmoid_gate_5d_op = None
        sigmoid_gate_5d_slice_op = None
    fp8_dot_op = _get_fp8_dot_op()

    split_out_slot: list[Any] = [None]
    split_in_slot: list[Any] = [None]

    def _fused_attn_forward(
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        pre = split_in_slot[0]
        if pre is not None and hidden_states is pre[0]:
            qkv = pre[1]
        else:
            qkv, _ = attn_m.qkv_proj(hidden_states)
        used_fused_pre = False
        if (
            gqa_pre_attn_op is not None
            and _can_run_fused_rows(qkv, min_rows)
            and qkv.shape[1] == total_out
        ):
            # Emit FX placeholder uses for q_norm/k_norm before evaluating
            # cos_sin_cache so placeholder lift order matches _project_qkv_gate
            # across shape_variants retraces.
            qw = attn_m.q_norm.weight.view(-1)
            kw = attn_m.k_norm.weight.view(-1)
            cs_pair = _eval_gqa_rope_cos_sin_128(
                attn_m.rotary_emb, positions, qkv, qkv.shape[0], rotary_dim
            )
            if cs_pair is not None:
                q, k, v = gqa_pre_attn_op(
                    qkv,
                    cs_pair[0],
                    cs_pair[1],
                    qw,
                    kw,
                    qk_eps,
                    num_kv_heads,
                    q_per_kv,
                    head_dim,
                    rotary_dim,
                    qk_is_gemma,
                )
                gate = qkv[:, q_size : 2 * q_size]
                used_fused_pre = True
        if not used_fused_pre:
            q, k, v, gate = attn_m._project_qkv_gate(qkv, positions)
        attn_output = attn_m.attn(q, k, v)
        if (
            gate is not None
            and _can_run_fused_rows(attn_output, min_rows)
            and attn_output.shape[1] == o_in_dim
            and gate.shape == attn_output.shape
            and gate.dtype == torch.bfloat16
        ):
            if (
                sigmoid_gate_5d_op is not None
                and attn_output.shape[0] >= _COL_ALIGN
                and attn_output.shape[0] % _COL_ALIGN == 0
                and qkv.ndim == 2
                and qkv.shape[0] == attn_output.shape[0]
                and qkv.shape[1] >= 2 * o_in_dim
                and qkv.shape[1] % _COL_ALIGN == 0
                and qkv.dtype == torch.bfloat16
            ):
                if (
                    split_out_slot[0] is not None
                    and sigmoid_gate_5d_slice_op is not None
                    and reduce_results
                    and attn_output.shape[0] % 256 == 0
                ):
                    num_rows = attn_output.shape[0]
                    h0 = _split_m_first_rows(num_rows)
                    h1 = num_rows - h0
                    xq0, xs0 = sigmoid_gate_5d_slice_op(
                        attn_output, qkv, num_kv_heads, q_per_kv, head_dim, 0, h0
                    )
                    o0 = fp8_dot_op(xq0, xs0, o_proj_m.weight, o_proj_m.weight_scale)
                    a0 = tensor_model_parallel_all_reduce(o0)
                    xq1, xs1 = sigmoid_gate_5d_slice_op(
                        attn_output, qkv, num_kv_heads, q_per_kv, head_dim, h0, h1
                    )
                    o1 = fp8_dot_op(xq1, xs1, o_proj_m.weight, o_proj_m.weight_scale)
                    split_out_slot[0] = (a0, o1)
                    return a0
                xq, xs = sigmoid_gate_5d_op(
                    attn_output, qkv, num_kv_heads, q_per_kv, head_dim
                )
            else:
                xq, xs = sigmoid_gate_op(attn_output, gate)
            out = fp8_dot_op(xq, xs, o_proj_m.weight, o_proj_m.weight_scale)
            if reduce_results:
                out = tensor_model_parallel_all_reduce(out)
            return out
        if gate is not None:
            attn_output = attn_output * torch.sigmoid(gate)
        output, _ = o_proj_m(attn_output)
        return output

    attn_m.forward = _fused_attn_forward
    attn_m._tpu_fused_fp8_out_wrapped = True
    attn_m._tpu_split_m_out_slot = split_out_slot
    attn_m._tpu_split_m_in_slot = split_in_slot
    attn_m._tpu_split_m_out_ready = bool(
        sigmoid_gate_5d_op is not None and reduce_results
    )
    attn_m._tpu_gqa_fused_pre_attn_enabled = bool(gqa_pre_attn_op is not None)
    return True


def _patch_split_m_ar_overlap(model: torch.nn.Module, min_rows: int) -> tuple[int, int]:
    """Wrap eligible decoder stack for 2-wave split-M async SparseCore AR overlap.

    Splits the token axis M into two equal halves (M/2) across each layer's
    attention out_proj -> post_norm+MLP -> next-layer input_norm+QKV(Z) chain
    so each half-size AllReduce overlaps the opposite half's FP8 compute.
    Active only for 2-D bf16 batches with M >= split_min_rows and M % 256 == 0.
    Rejoins to full-M only at layers requested by container.aux_hidden_state_layers
    (checked dynamically so late setters such as Eagle3/DFlash work) and the
    final layer, then re-enters split-M on the following layer.
    """
    split_min_rows = max(min_rows, int(envs.TPU_PREFILL_SPLIT_M_MIN_ROWS))

    candidates: list[tuple[torch.nn.Module, torch.nn.ModuleList]] = []
    seen_ids: set[int] = set()
    for module in model.modules():
        layers_attr = getattr(module, "layers", None)
        if (
            isinstance(layers_attr, torch.nn.ModuleList)
            and id(layers_attr) not in seen_ids
            and len(layers_attr) >= 2
            and all(
                getattr(lyr, "_tpu_fused_fp8_wrapped", False) for lyr in layers_attr
            )
        ):
            seen_ids.add(id(layers_attr))
            candidates.append((module, layers_attr))
    if len(candidates) != 1:
        return 0, split_min_rows

    container, layers = candidates[0]
    if getattr(container, "use_sequence_parallel", False):
        return 0, split_min_rows
    if getattr(container, "start_layer", 0) != 0 or getattr(
        container, "end_layer", len(layers)
    ) != len(layers):
        return 0, split_min_rows
    layer_specs: list[dict[str, Any]] = []
    for lyr in layers:
        if getattr(lyr, "_tpu_split_m_ar_wrapped", False):
            return 0, split_min_rows
        layer_type = getattr(lyr, "layer_type", None)
        if layer_type not in ("linear_attention", "full_attention"):
            return 0, split_min_rows
        attn = getattr(
            lyr,
            "linear_attn" if layer_type == "linear_attention" else "self_attn",
            None,
        )
        if attn is None or not getattr(attn, "_tpu_split_m_out_ready", False):
            return 0, split_min_rows
        out_slot = getattr(attn, "_tpu_split_m_out_slot", None)
        in_slot = getattr(attn, "_tpu_split_m_in_slot", None)
        if not isinstance(out_slot, list) or not isinstance(in_slot, list):
            return 0, split_min_rows
        in_norm = getattr(lyr, "input_layernorm", None)
        post_norm = getattr(lyr, "post_attention_layernorm", None)
        ok_in, in_is_gemma = _is_eligible_norm(in_norm)
        ok_post, post_is_gemma = _is_eligible_norm(post_norm)
        if not ok_in or not ok_post:
            return 0, split_min_rows
        in_width = int(cast(torch.Tensor, cast(Any, in_norm).weight).shape[0])
        mlp = cast(Any, getattr(lyr, "mlp", None))
        if mlp is None or not _is_eligible_mlp(mlp, require_gate_up=True):
            return 0, split_min_rows
        down_proj = cast(Any, mlp.down_proj)
        if not (down_proj.reduce_results and down_proj.tp_size > 1):
            return 0, split_min_rows

        in_proj_m: Any
        in_keep_layout = False
        in_proj_ba_m: Any = None
        ba_flipped = False
        ok_ba = False
        if layer_type == "linear_attention":
            qkvz = getattr(attn, "in_proj_qkvz", None)
            in_proj_ba = getattr(attn, "in_proj_ba", None)
            if (
                getattr(attn, "in_proj_qkv", None) is not None
                or in_proj_ba is None
                or not _is_eligible_fp8_linear(
                    qkvz, bytes_per_elem=18, allow_vllm_layout=True
                )
                or _linear_in_dim(qkvz) != in_width
            ):
                return 0, split_min_rows
            in_proj_m = cast(Any, qkvz)
            in_keep_layout = bool(getattr(in_proj_m, KEEP_VLLM_LAYOUT_ATTR, False))
            in_proj_ba_m = cast(Any, in_proj_ba)
            ok_ba, ba_flipped = _is_eligible_bf16_ba_linear(in_proj_ba, in_width)
        else:
            qkv = getattr(attn, "qkv_proj", None)
            if (
                not _is_eligible_fp8_linear(qkv, bytes_per_elem=14)
                or _linear_in_dim(qkv) != in_width
            ):
                return 0, split_min_rows
            in_proj_m = cast(Any, qkv)

        layer_specs.append(
            {
                "layer": cast(Any, lyr),
                "layer_type": layer_type,
                "attn": cast(Any, attn),
                "out_slot": out_slot,
                "in_slot": in_slot,
                "in_norm": cast(Any, in_norm),
                "in_eps": float(cast(Any, in_norm).variance_epsilon),
                "in_is_gemma": in_is_gemma,
                "post_norm": cast(Any, post_norm),
                "post_eps": float(cast(Any, post_norm).variance_epsilon),
                "post_is_gemma": post_is_gemma,
                "gate_up_proj": cast(Any, mlp.gate_up_proj),
                "down_proj": down_proj,
                "in_proj": in_proj_m,
                "in_keep_layout": in_keep_layout,
                "in_proj_ba": in_proj_ba_m,
                "in_width": in_width,
                "ok_ba": ok_ba,
                "ba_flipped": ba_flipped,
            }
        )

    add_rmsnorm_op = _get_add_rmsnorm_op()
    add_rmsnorm_bf16_op = _get_add_rmsnorm_bf16_op()
    add_rmsnorm_ba_op = (
        _get_add_rmsnorm_ba_op() if any(s["ok_ba"] for s in layer_specs) else None
    )
    silu_mul_op = _get_silu_mul_op()
    fp8_dot_op = _get_fp8_dot_op()
    barrier_pair_op = optimization_barrier_pair_op()
    concat_rows_op = _get_concat_rows_inplace_op()
    n_layers = len(layer_specs)
    carry: list[
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None
    ] = [None]

    for idx, spec in enumerate(layer_specs):
        layer_m = spec["layer"]
        orig_fwd = layer_m.forward
        layer_type = spec["layer_type"]
        attn_m = spec["attn"]
        out_slot = spec["out_slot"]
        in_slot = spec["in_slot"]
        in_norm_m = spec["in_norm"]
        in_eps = spec["in_eps"]
        in_is_gemma = spec["in_is_gemma"]
        post_norm_m = spec["post_norm"]
        post_eps = spec["post_eps"]
        post_is_gemma = spec["post_is_gemma"]
        gate_up_proj = spec["gate_up_proj"]
        down_proj = spec["down_proj"]
        in_proj_m = spec["in_proj"]
        in_keep_layout = spec["in_keep_layout"]
        in_proj_ba_m = spec["in_proj_ba"]
        ok_ba = spec["ok_ba"]
        ba_flipped = spec["ba_flipped"]
        ba_orig_out = 0
        if ok_ba and in_proj_ba_m is not None:
            ba_flipped, ba_orig_out = _prepad_ba_linear_weight(
                in_proj_ba_m, spec["in_width"], ba_flipped
            )
        is_last = idx == n_layers - 1

        def _make_forward(
            _idx: int = idx,
            _is_last: bool = is_last,
            _orig_fwd: Callable[..., Any] = orig_fwd,
            _layer_type: str = layer_type,
            _attn_m: Any = attn_m,
            _out_slot: list[Any] = out_slot,
            _in_slot: list[Any] = in_slot,
            _in_norm_m: Any = in_norm_m,
            _in_eps: float = in_eps,
            _in_is_gemma: bool = in_is_gemma,
            _post_norm_m: Any = post_norm_m,
            _post_eps: float = post_eps,
            _post_is_gemma: bool = post_is_gemma,
            _gate_up_proj: Any = gate_up_proj,
            _down_proj: Any = down_proj,
            _in_proj_m: Any = in_proj_m,
            _in_keep_layout: bool = in_keep_layout,
            _in_proj_ba_m: Any = in_proj_ba_m,
            _ok_ba: bool = ok_ba,
            _ba_flipped: bool = ba_flipped,
            _ba_orig_out: int = ba_orig_out,
        ) -> Callable[..., tuple[torch.Tensor, torch.Tensor]]:
            def _has_pcp() -> bool:
                fn = getattr(_attn_m, "_has_active_pooled_pcp_state", None)
                return bool(callable(fn) and fn(getattr(_attn_m, "kv_cache", None)))

            def _mlp_full_fallback(
                attn_out: torch.Tensor, res_full: torch.Tensor
            ) -> tuple[torch.Tensor, torch.Tensor]:
                res_out, yq, ys = add_rmsnorm_op(
                    attn_out, res_full, _post_norm_m.weight, _post_eps, _post_is_gemma
                )
                gu = fp8_dot_op(
                    yq, ys, _gate_up_proj.weight, _gate_up_proj.weight_scale
                )
                mq, ms = silu_mul_op(gu)
                out = fp8_dot_op(mq, ms, _down_proj.weight, _down_proj.weight_scale)
                out = tensor_model_parallel_all_reduce(out)
                return out, res_out

            def _mlp_two_wave(
                a0: torch.Tensor,
                o1: torch.Tensor,
                res_h0: torch.Tensor,
                res_h1: torch.Tensor,
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                post_w = _post_norm_m.weight
                gu_w, gu_ws = _gate_up_proj.weight, _gate_up_proj.weight_scale
                dn_w, dn_ws = _down_proj.weight, _down_proj.weight_scale
                # Stage 2: consume a0, fence (yq0, o1), overlap AR #2 with MLP(h0).
                res_h0, yq0, ys0 = add_rmsnorm_op(
                    a0, res_h0, post_w, _post_eps, _post_is_gemma
                )
                yq0, o1 = barrier_pair_op(yq0, o1)
                a1 = tensor_model_parallel_all_reduce(o1)
                gu0 = fp8_dot_op(yq0, ys0, gu_w, gu_ws)
                mq0, ms0 = silu_mul_op(gu0)
                d0 = fp8_dot_op(mq0, ms0, dn_w, dn_ws)
                # Stage 3: consume a1, fence (yq1, d0), overlap AR #3 with MLP(h1).
                res_h1, yq1, ys1 = add_rmsnorm_op(
                    a1, res_h1, post_w, _post_eps, _post_is_gemma
                )
                yq1, d0 = barrier_pair_op(yq1, d0)
                m0 = tensor_model_parallel_all_reduce(d0)
                gu1 = fp8_dot_op(yq1, ys1, gu_w, gu_ws)
                mq1, ms1 = silu_mul_op(gu1)
                d1 = fp8_dot_op(mq1, ms1, dn_w, dn_ws)
                return m0, d1, res_h0, res_h1

            def _can_enter_split(hidden_states: torch.Tensor) -> bool:
                return (
                    hidden_states.ndim == 2
                    and hidden_states.dtype == torch.bfloat16
                    and isinstance(hidden_states.size(0), int)
                    and hidden_states.size(0) >= split_min_rows
                    and hidden_states.size(0) % 256 == 0
                    and not _has_pcp()
                )

            def _finish_or_carry(
                m0: torch.Tensor,
                d1: torch.Tensor,
                res_h0: torch.Tensor,
                res_h1: torch.Tensor,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                # Qwen3NextModel.forward records aux_hidden_states at idx + 1
                # right after layer idx; read dynamically for late setters.
                aux_layers = getattr(container, "aux_hidden_state_layers", None) or ()
                if _is_last or (_idx + 1) in aux_layers:
                    m0, d1 = barrier_pair_op(m0, d1)
                    m1 = tensor_model_parallel_all_reduce(d1)
                    return concat_rows_op(m0, m1), concat_rows_op(res_h0, res_h1)
                carry[0] = (m0, d1, res_h0, res_h1)
                return res_h0, res_h1

            def _split_layer_forward(
                hidden_states: torch.Tensor,
                residual: torch.Tensor | None,
                positions: torch.Tensor,
                **kwargs: object,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                if _idx == 0:
                    carry[0] = None
                    if (
                        residual is None
                        and hidden_states.ndim == 2
                        and isinstance(positions, torch.Tensor)
                        and positions.ndim >= 1
                    ):
                        # Unify input_ids and positions token-count SymInts at
                        # layer 0 across all shape_variants traces (matches
                        # qwen3_5_patch.py) so FX placeholder order stays fixed.
                        torch_check(
                            hidden_states.shape[0] == positions.shape[-1],
                            lambda: (
                                "hidden_states and positions token counts must match"
                            ),
                        )
                    if residual is None and _can_enter_split(hidden_states):
                        res_full = hidden_states
                        h_norm = _in_norm_m(hidden_states)
                        h0 = _split_m_first_rows(res_full.size(0))
                        _out_slot[0] = True
                        try:
                            if _layer_type == "linear_attention":
                                attn_out = _attn_m(hidden_states=h_norm)
                            else:
                                attn_out = _attn_m(
                                    hidden_states=h_norm, positions=positions
                                )
                            out_pair = _out_slot[0]
                        finally:
                            _out_slot[0] = None
                        if not isinstance(out_pair, tuple):
                            return _mlp_full_fallback(attn_out, res_full)
                        m0, d1, res_h0, res_h1 = _mlp_two_wave(
                            out_pair[0], out_pair[1], res_full[:h0], res_full[h0:]
                        )
                        return _finish_or_carry(m0, d1, res_h0, res_h1)
                    return _orig_fwd(hidden_states, residual, positions, **kwargs)

                st = carry[0]
                if st is None:
                    aux_layers = (
                        getattr(container, "aux_hidden_state_layers", None) or ()
                    )
                    if (
                        _idx in aux_layers
                        and residual is not None
                        and _can_enter_split(hidden_states)
                    ):
                        # Re-enter split-M after an aux_hidden_state_layers rejoin,
                        # preserving canonical FX placeholder lift order.
                        in_w = _in_norm_m.weight.view(-1)
                        w_in = (
                            _in_proj_m.weight.transpose(0, 1)
                            if _in_keep_layout
                            else _in_proj_m.weight.view(_in_proj_m.weight.shape)
                        )
                        ws_in = _in_proj_m.weight_scale.view(-1)
                        if _layer_type == "linear_attention":
                            if _ok_ba and add_rmsnorm_ba_op is not None:
                                w_ba = (
                                    _in_proj_ba_m.weight
                                    if _ba_flipped
                                    else _in_proj_ba_m.weight.transpose(0, 1)
                                )
                                res_full, iq, is_, ba_full = add_rmsnorm_ba_op(
                                    hidden_states,
                                    residual,
                                    in_w,
                                    w_ba,
                                    _in_eps,
                                    _in_is_gemma,
                                )
                                if _ba_orig_out > 0:
                                    ba_full = ba_full[:, :_ba_orig_out]
                                p_full = fp8_dot_op(iq, is_, w_in, ws_in)
                            else:
                                res_full, h_bf, iq, is_ = add_rmsnorm_bf16_op(
                                    hidden_states,
                                    residual,
                                    in_w,
                                    _in_eps,
                                    _in_is_gemma,
                                )
                                p_full = fp8_dot_op(iq, is_, w_in, ws_in)
                                ba_full, _ = _in_proj_ba_m(h_bf)
                            _in_slot[0] = (res_full, p_full, ba_full)
                        else:
                            res_full, iq, is_ = add_rmsnorm_op(
                                hidden_states,
                                residual,
                                in_w,
                                _in_eps,
                                _in_is_gemma,
                            )
                            p_full = fp8_dot_op(iq, is_, w_in, ws_in)
                            _in_slot[0] = (res_full, p_full)
                        h0 = _split_m_first_rows(res_full.size(0))
                        _out_slot[0] = True
                        try:
                            if _layer_type == "linear_attention":
                                attn_out = _attn_m(hidden_states=res_full)
                            else:
                                attn_out = _attn_m(
                                    hidden_states=res_full, positions=positions
                                )
                            out_pair = _out_slot[0]
                        finally:
                            _in_slot[0] = None
                            _out_slot[0] = None
                        if not isinstance(out_pair, tuple):
                            return _mlp_full_fallback(attn_out, res_full)
                        m0, d1, res_h0, res_h1 = _mlp_two_wave(
                            out_pair[0], out_pair[1], res_full[:h0], res_full[h0:]
                        )
                        return _finish_or_carry(m0, d1, res_h0, res_h1)
                    return _orig_fwd(hidden_states, residual, positions, **kwargs)
                if hidden_states is not st[2]:
                    return _orig_fwd(hidden_states, residual, positions, **kwargs)
                carry[0] = None
                m0, d1, res_h0, res_h1 = st
                if _has_pcp():
                    m0, d1 = barrier_pair_op(m0, d1)
                    m1 = tensor_model_parallel_all_reduce(d1)
                    return _orig_fwd(
                        concat_rows_op(m0, m1),
                        concat_rows_op(res_h0, res_h1),
                        positions,
                        **kwargs,
                    )

                # Stage 4: consume m0, fence (iq0, d1), overlap AR #4 with proj(h0).
                # Preserve FX placeholder lift order (in_norm, in_proj.{weight,
                # weight_scale}, ba.weight) across shape_variants retraces.
                in_w = _in_norm_m.weight.view(-1)
                w_in = (
                    _in_proj_m.weight.transpose(0, 1)
                    if _in_keep_layout
                    else _in_proj_m.weight.view(_in_proj_m.weight.shape)
                )
                ws_in = _in_proj_m.weight_scale.view(-1)
                if _layer_type == "linear_attention":
                    if _ok_ba and add_rmsnorm_ba_op is not None:
                        w_ba = (
                            _in_proj_ba_m.weight
                            if _ba_flipped
                            else _in_proj_ba_m.weight.transpose(0, 1)
                        )
                        res_h0, iq0, is0, ba0 = add_rmsnorm_ba_op(
                            m0, res_h0, in_w, w_ba, _in_eps, _in_is_gemma
                        )
                        iq0, d1 = barrier_pair_op(iq0, d1)
                        m1 = tensor_model_parallel_all_reduce(d1)
                        p0 = fp8_dot_op(iq0, is0, w_in, ws_in)
                        res_h1, iq1, is1, ba1 = add_rmsnorm_ba_op(
                            m1, res_h1, in_w, w_ba, _in_eps, _in_is_gemma
                        )
                        p1 = fp8_dot_op(iq1, is1, w_in, ws_in)
                    else:
                        res_h0, h_bf0, iq0, is0 = add_rmsnorm_bf16_op(
                            m0, res_h0, in_w, _in_eps, _in_is_gemma
                        )
                        iq0, d1 = barrier_pair_op(iq0, d1)
                        m1 = tensor_model_parallel_all_reduce(d1)
                        p0 = fp8_dot_op(iq0, is0, w_in, ws_in)
                        ba0, _ = _in_proj_ba_m(h_bf0)
                        res_h1, h_bf1, iq1, is1 = add_rmsnorm_bf16_op(
                            m1, res_h1, in_w, _in_eps, _in_is_gemma
                        )
                        p1 = fp8_dot_op(iq1, is1, w_in, ws_in)
                        ba1, _ = _in_proj_ba_m(h_bf1)
                    ba_cat = concat_rows_op(ba0, ba1)
                    if _ok_ba and _ba_orig_out > 0:
                        ba_cat = ba_cat[:, :_ba_orig_out]
                    _in_slot[0] = (
                        res_h0,
                        concat_rows_op(p0, p1),
                        ba_cat,
                    )
                else:
                    res_h0, iq0, is0 = add_rmsnorm_op(
                        m0, res_h0, in_w, _in_eps, _in_is_gemma
                    )
                    iq0, d1 = barrier_pair_op(iq0, d1)
                    m1 = tensor_model_parallel_all_reduce(d1)
                    p0 = fp8_dot_op(iq0, is0, w_in, ws_in)
                    res_h1, iq1, is1 = add_rmsnorm_op(
                        m1, res_h1, in_w, _in_eps, _in_is_gemma
                    )
                    p1 = fp8_dot_op(iq1, is1, w_in, ws_in)
                    _in_slot[0] = (res_h0, concat_rows_op(p0, p1))

                _out_slot[0] = True
                try:
                    if _layer_type == "linear_attention":
                        attn_out = _attn_m(hidden_states=res_h0)
                    else:
                        attn_out = _attn_m(hidden_states=res_h0, positions=positions)
                    out_pair = _out_slot[0]
                finally:
                    _in_slot[0] = None
                    _out_slot[0] = None

                if not isinstance(out_pair, tuple):
                    return _mlp_full_fallback(attn_out, concat_rows_op(res_h0, res_h1))
                m0, d1, res_h0, res_h1 = _mlp_two_wave(
                    out_pair[0], out_pair[1], res_h0, res_h1
                )
                return _finish_or_carry(m0, d1, res_h0, res_h1)

            return _split_layer_forward

        layer_m.forward = _make_forward()
        layer_m._tpu_split_m_ar_wrapped = True

    return n_layers, split_min_rows


def _bf16_linear_dims(layer: object) -> tuple[int, int]:
    w = cast(torch.Tensor, cast(Any, layer).weight)
    flipped = bool(getattr(layer, WEIGHT_FLIPPED_ATTR, False)) and not bool(
        getattr(layer, KEEP_VLLM_LAYOUT_ATTR, False)
    )
    return (
        (int(w.shape[0]), int(w.shape[1]))
        if flipped
        else (int(w.shape[1]), int(w.shape[0]))
    )


def _is_eligible_bf16_linear(layer: object) -> bool:
    if not isinstance(
        layer,
        (
            ColumnParallelLinear,
            MergedColumnParallelLinear,
            QKVParallelLinear,
            RowParallelLinear,
        ),
    ):
        return False
    qm = getattr(layer, "quant_method", None)
    if type(qm).__name__ not in (
        "VllmUnquantizedLinearMethod",
        "UnquantizedLinearMethod",
    ):
        return False
    if getattr(layer, "bias", None) is not None:
        return False
    if getattr(layer, "skip_bias_add", False) or getattr(layer, "gather_output", False):
        return False
    if getattr(layer, ATTN_OUT_FENCE_OP_ATTR, None) is not None:
        return False
    if isinstance(layer, RowParallelLinear) and not getattr(
        layer, "input_is_parallel", True
    ):
        return False
    w: Any = getattr(layer, "weight", None)
    return (
        isinstance(w, torch.Tensor)
        and w.ndim == 2
        and w.dtype == torch.bfloat16
        and not w.is_meta
    )


def _is_eligible_bf16_mlp(mlp: object) -> bool:
    if getattr(mlp, "expert_gate", None) is not None:
        return False
    if not isinstance(getattr(mlp, "act_fn", None), SiluAndMul):
        return False
    gate_up: Any = getattr(mlp, "gate_up_proj", None)
    down: Any = getattr(mlp, "down_proj", None)
    if not isinstance(gate_up, MergedColumnParallelLinear) or not isinstance(
        down, RowParallelLinear
    ):
        return False
    if not _is_eligible_bf16_linear(gate_up) or not _is_eligible_bf16_linear(down):
        return False
    _, gu_out = _bf16_linear_dims(gate_up)
    down_in, _ = _bf16_linear_dims(down)
    return gu_out == 2 * down_in


def _is_eligible_bf16_gqa_base(attn: object) -> bool:
    if getattr(attn, "_tpu_fused_fp8_out_wrapped", False) or getattr(
        attn, "_tpu_bf16_attn_wrapped", False
    ):
        return False
    if type(attn).__name__ != "Qwen3NextAttention":
        return False
    if not bool(getattr(attn, "attn_output_gate", False)):
        return False
    if (
        not callable(getattr(attn, "_project_qkv_gate", None))
        or getattr(attn, "attn", None) is None
    ):
        return False
    qkv_proj = getattr(attn, "qkv_proj", None)
    o_proj = getattr(attn, "o_proj", None)
    return (
        isinstance(o_proj, RowParallelLinear)
        and _is_eligible_bf16_linear(o_proj)
        and _is_eligible_bf16_linear(qkv_proj)
    )


def _wrap_bf16_gqa_attention(
    attn: torch.nn.Module,
    min_rows: int,
    *,
    enable_pre_attn: bool,
    enable_split_m: bool,
) -> bool:
    """Wrap unquantized BF16 Qwen3NextAttention for G3a pre-attn and/or split-M."""
    if not _is_eligible_bf16_gqa_base(attn):
        return False
    attn_m = cast(Any, attn)
    o_proj_m = cast(Any, attn_m.o_proj)
    o_in_dim, _ = _bf16_linear_dims(o_proj_m)
    reduce_results = bool(o_proj_m.reduce_results and o_proj_m.tp_size > 1)
    num_heads = int(getattr(attn_m, "num_heads", 0) or 0)
    num_kv_heads = int(getattr(attn_m, "num_kv_heads", 0) or 0)
    head_dim = int(getattr(attn_m, "head_dim", 0) or 0)
    q_size = int(getattr(attn_m, "q_size", 0) or 0)
    kv_size = int(getattr(attn_m, "kv_size", 0) or (num_kv_heads * head_dim))
    total_out = 2 * q_size + 2 * kv_size
    q_per_kv = (num_heads // num_kv_heads) if num_kv_heads > 0 else 0
    g_blk_w = math.gcd(q_size, total_out) if (q_size > 0 and total_out > 0) else 0

    gqa_pre_attn_op: Callable[..., Any] | None = None
    sigmoid_gate_5d_op: Callable[..., Any] | None = None
    qk_eps = 0.0
    qk_is_gemma = False
    rotary_dim = 0
    if (
        enable_pre_attn
        and num_kv_heads >= 1
        and num_heads >= 2
        and head_dim >= _COL_ALIGN
        and head_dim % _COL_ALIGN == 0
        and num_heads % num_kv_heads == 0
        and q_per_kv >= 2
        and q_per_kv % 2 == 0
        and num_heads * head_dim == o_in_dim
        and q_size == o_in_dim
        and kv_size == num_kv_heads * head_dim
        and not bool(getattr(attn_m, "use_fused_qk_norm_rope_gate", False))
        and g_blk_w >= _COL_ALIGN
        and g_blk_w % head_dim == 0
        and q_size // g_blk_w <= 8
    ):
        q_norm = getattr(attn_m, "q_norm", None)
        k_norm = getattr(attn_m, "k_norm", None)
        rotary_emb = getattr(attn_m, "rotary_emb", None)
        ok_qn, q_is_gemma = _is_eligible_norm(q_norm)
        ok_kn, k_is_gemma = _is_eligible_norm(k_norm)
        q_eps = float(getattr(q_norm, "variance_epsilon", -1.0)) if ok_qn else -1.0
        k_eps = float(getattr(k_norm, "variance_epsilon", -2.0)) if ok_kn else -2.0
        spec = getattr(rotary_emb, "_in_graph_spec", None)
        r_dim = int(
            getattr(spec, "rotary_dim", getattr(rotary_emb, "rotary_dim", 0)) or 0
        )
        r_neox = bool(
            getattr(spec, "is_neox_style", getattr(rotary_emb, "is_neox_style", False))
        )
        r_hsz = int(getattr(rotary_emb, "head_size", 0) or 0)
        kv_total = 2 * kv_size
        if (
            ok_qn
            and ok_kn
            and q_is_gemma == k_is_gemma
            and q_eps == k_eps
            and q_eps >= 0.0
            and int(cast(torch.Tensor, cast(Any, q_norm).weight).shape[0]) == head_dim
            and int(cast(torch.Tensor, cast(Any, k_norm).weight).shape[0]) == head_dim
            and r_neox
            and r_hsz == head_dim
            and 0 < r_dim <= _COL_ALIGN
            and r_dim % 2 == 0
            and kv_total >= _COL_ALIGN
            and kv_total % _COL_ALIGN == 0
            and (2 * q_size) % kv_total == 0
            and _deinterleave_qkv_proj_weights(attn_m, num_heads, num_kv_heads, head_dim)
        ):
            qk_eps = q_eps
            qk_is_gemma = q_is_gemma
            rotary_dim = r_dim
            gqa_pre_attn_op = _get_gqa_qk_norm_rope_5d_kv_packed_op()
            if _pick_bm(_ROW_ALIGN, o_in_dim, 12) > 0:
                sigmoid_gate_5d_op = _get_sigmoid_gate_bf16_5d_contig_slice_op()

    if gqa_pre_attn_op is None and not (enable_split_m and reduce_results):
        return False

    split_out_slot: list[Any] = [None]
    split_in_slot: list[Any] = [None]

    def _bf16_attn_forward(
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        pre = split_in_slot[0]
        if pre is not None and hidden_states is pre[0]:
            qkv = pre[1]
        else:
            qkv, _ = attn_m.qkv_proj(hidden_states)
        used_fused_pre = False
        if (
            gqa_pre_attn_op is not None
            and _can_run_fused_rows(qkv, min_rows)
            and qkv.shape[1] == total_out
        ):
            # Emit FX placeholder uses for q_norm/k_norm before evaluating
            # cos_sin_cache so placeholder lift order matches _project_qkv_gate
            # across shape_variants retraces.
            qw = attn_m.q_norm.weight.view(-1)
            kw = attn_m.k_norm.weight.view(-1)
            cs_pair = _eval_gqa_rope_cos_sin_128(
                attn_m.rotary_emb, positions, qkv, qkv.shape[0], rotary_dim
            )
            if cs_pair is not None:
                q, k, v = gqa_pre_attn_op(
                    qkv,
                    cs_pair[0],
                    cs_pair[1],
                    qw,
                    kw,
                    qk_eps,
                    num_kv_heads,
                    q_per_kv,
                    head_dim,
                    rotary_dim,
                    qk_is_gemma,
                )
                gate = qkv[:, q_size : 2 * q_size]
                used_fused_pre = True
        if not used_fused_pre:
            q, k, v, gate = attn_m._project_qkv_gate(qkv, positions)
        attn_output = attn_m.attn(q, k, v)
        can_5d_post = (
            sigmoid_gate_5d_op is not None
            and gate is not None
            and _can_run_fused_rows(attn_output, max(min_rows, _COL_ALIGN))
            and attn_output.shape[0] % _COL_ALIGN == 0
            and attn_output.shape[1] == o_in_dim
            and attn_output.dtype == torch.bfloat16
            and qkv.ndim == 2
            and qkv.shape[0] == attn_output.shape[0]
            and qkv.shape[1] == total_out
            and qkv.dtype == torch.bfloat16
        )
        if (
            split_out_slot[0] is not None
            and reduce_results
            and attn_output.ndim == 2
            and isinstance(attn_output.shape[0], int)
            and attn_output.shape[0] % (2 * _COL_ALIGN) == 0
        ):
            num_rows = attn_output.shape[0]
            h0 = _split_m_first_rows(num_rows)
            h1 = num_rows - h0
            if can_5d_post and h0 % _COL_ALIGN == 0 and h1 % _COL_ALIGN == 0:
                a0_in = sigmoid_gate_5d_op(
                    attn_output, qkv, num_kv_heads, q_per_kv, head_dim, 0, h0
                )
                o0 = o_proj_m.quant_method.apply(o_proj_m, a0_in)
                a0 = tensor_model_parallel_all_reduce(o0)
                a1_in = sigmoid_gate_5d_op(
                    attn_output, qkv, num_kv_heads, q_per_kv, head_dim, h0, h1
                )
                o1 = o_proj_m.quant_method.apply(o_proj_m, a1_in)
                split_out_slot[0] = (a0, o1)
                return a0
            a0_in = (
                attn_output[:h0] * torch.sigmoid(gate[:h0])
                if gate is not None
                else attn_output[:h0]
            )
            o0 = o_proj_m.quant_method.apply(o_proj_m, a0_in)
            a0 = tensor_model_parallel_all_reduce(o0)
            a1_in = (
                attn_output[h0:] * torch.sigmoid(gate[h0:])
                if gate is not None
                else attn_output[h0:]
            )
            o1 = o_proj_m.quant_method.apply(o_proj_m, a1_in)
            split_out_slot[0] = (a0, o1)
            return a0
        if can_5d_post:
            attn_output = sigmoid_gate_5d_op(
                attn_output,
                qkv,
                num_kv_heads,
                q_per_kv,
                head_dim,
                0,
                attn_output.shape[0],
            )
        elif gate is not None:
            attn_output = attn_output * torch.sigmoid(gate)
        output, _ = o_proj_m(attn_output)
        return output

    attn_m.forward = _bf16_attn_forward
    attn_m._tpu_bf16_attn_wrapped = True
    attn_m._tpu_split_m_out_slot = split_out_slot
    attn_m._tpu_split_m_in_slot = split_in_slot
    attn_m._tpu_split_m_out_ready = reduce_results
    attn_m._tpu_gqa_fused_pre_attn_enabled = bool(gqa_pre_attn_op is not None)
    attn_m._tpu_bf16_gqa_kv_packed_enabled = bool(gqa_pre_attn_op is not None)
    attn_m._tpu_bf16_gqa_fused_post_attn_enabled = bool(sigmoid_gate_5d_op is not None)
    return True


def _validate_bf16_gdn_split_m(attn: object) -> tuple[int, int, int] | None:
    if getattr(attn, "_tpu_fused_fp8_out_wrapped", False) or getattr(
        attn, "_tpu_bf16_attn_wrapped", False
    ):
        return None
    if not callable(getattr(attn, "_apply_output_projection", None)):
        return None
    if not isinstance(getattr(attn, "norm", None), RMSNormGated):
        return None
    num_v_heads = getattr(attn, "num_v_heads", None)
    tp_size = getattr(attn, "tp_size", None)
    head_v_dim = getattr(attn, "head_v_dim", None)
    head_k_dim = getattr(attn, "head_k_dim", None)
    value_dim = getattr(attn, "value_dim", None)
    if (
        type(num_v_heads) is not int
        or type(tp_size) is not int
        or type(head_v_dim) is not int
        or type(head_k_dim) is not int
        or type(value_dim) is not int
        or num_v_heads <= 0
        or tp_size <= 0
        or head_v_dim <= 0
        or head_k_dim <= 0
        or num_v_heads % tp_size != 0
    ):
        return None
    local_num_v_heads = num_v_heads // tp_size
    out_in_dim = local_num_v_heads * head_v_dim
    if value_dim != out_in_dim * tp_size:
        return None
    if (
        hasattr(attn, "in_proj_qkv")
        or not hasattr(attn, "kv_cache")
        or not callable(getattr(attn, "_has_active_pooled_pcp_state", None))
        or bool(getattr(attn, "_pcp_streaming_configured", False))
        or not callable(getattr(attn, "forward_projected", None))
    ):
        return None
    geom = getattr(attn, "tp_head_geometry", None)
    if geom is None or not callable(getattr(geom, "local_conv_dim", None)):
        return None
    qkv_size = int(geom.local_conv_dim(head_k_dim, head_v_dim))
    if qkv_size <= 0:
        return None
    out_proj = getattr(attn, "out_proj", None)
    if not isinstance(out_proj, RowParallelLinear) or not _is_eligible_bf16_linear(
        out_proj
    ):
        return None
    out_proj_m = cast(Any, out_proj)
    if not (out_proj_m.reduce_results and out_proj_m.tp_size > 1):
        return None
    if _bf16_linear_dims(out_proj_m)[0] != out_in_dim:
        return None
    return local_num_v_heads, head_v_dim, qkv_size


def _wrap_bf16_gdn_split_m(
    attn: torch.nn.Module,
    local_num_v_heads: int,
    head_v_dim: int,
    qkv_size: int,
) -> tuple[list[Any], list[Any]]:
    attn_m = cast(Any, attn)
    orig_apply = attn_m._apply_output_projection
    orig_forward = attn_m.forward
    norm_m = cast(Any, attn_m.norm)
    out_proj_m = cast(Any, attn_m.out_proj)
    out_in_dim = local_num_v_heads * head_v_dim
    split_out_slot: list[Any] = [None]
    split_in_slot: list[Any] = [None]

    def _bf16_apply_output_projection(
        core_attn_out: torch.Tensor,
        z: torch.Tensor,
        num_tokens: int,
    ) -> torch.Tensor:
        bf16_slot = getattr(attn_m, "_tpu_gdn_bf16_epi_slot", None)
        if bf16_slot is not None and core_attn_out is bf16_slot[0]:
            if (
                split_out_slot[0] is not None
                and isinstance(num_tokens, int)
                and num_tokens % (2 * _COL_ALIGN) == 0
            ):
                h0 = _split_m_first_rows(num_tokens)
                y_2d = core_attn_out.reshape(num_tokens, out_in_dim)
                o0 = out_proj_m.quant_method.apply(out_proj_m, y_2d[:h0])
                a0 = tensor_model_parallel_all_reduce(o0)
                o1 = out_proj_m.quant_method.apply(out_proj_m, y_2d[h0:])
                split_out_slot[0] = (a0, o1)
                return a0
            return orig_apply(core_attn_out, z, num_tokens)
        if (
            split_out_slot[0] is not None
            and isinstance(num_tokens, int)
            and num_tokens % (2 * _COL_ALIGN) == 0
            and isinstance(z, torch.Tensor)
            and getattr(attn_m, "_tpu_gdn_bf16_epi_qkvz_dim", 0)
            == qkv_size + out_in_dim
            and z.shape == (num_tokens, qkv_size + out_in_dim)
        ):
            z = z[:, qkv_size:].reshape(num_tokens, local_num_v_heads, head_v_dim)
        if (
            split_out_slot[0] is not None
            and isinstance(num_tokens, int)
            and num_tokens % 256 == 0
            and isinstance(z, torch.Tensor)
            and z.shape
            in ((num_tokens, local_num_v_heads, head_v_dim), (num_tokens, out_in_dim))
        ):
            h0 = _split_m_first_rows(num_tokens)
            core_3d = core_attn_out.view(num_tokens, local_num_v_heads, head_v_dim)
            y0 = norm_m(core_3d[:h0], z[:h0]).reshape(h0, out_in_dim)
            o0 = out_proj_m.quant_method.apply(out_proj_m, y0)
            a0 = tensor_model_parallel_all_reduce(o0)
            y1 = norm_m(core_3d[h0:], z[h0:]).reshape(num_tokens - h0, out_in_dim)
            o1 = out_proj_m.quant_method.apply(out_proj_m, y1)
            split_out_slot[0] = (a0, o1)
            return a0
        return orig_apply(core_attn_out, z, num_tokens)

    def _bf16_gdn_forward(hidden_states: torch.Tensor) -> torch.Tensor:
        if attn_m._has_active_pooled_pcp_state(attn_m.kv_cache):
            return orig_forward(hidden_states)
        pre = split_in_slot[0]
        if pre is not None and hidden_states is pre[0]:
            mixed_qkvz, ba = pre[1], pre[2]
            b, a = ba.chunk(2, dim=-1)
            b, a = b.contiguous(), a.contiguous()
            num_tokens = mixed_qkvz.size(0)
            bf16_qkvz_dim = getattr(attn_m, "_tpu_gdn_bf16_epi_qkvz_dim", 0)
            if (
                getattr(attn_m, "_tpu_gdn_bf16_epi_slot", None) is not None
                and getattr(attn_m, "_gdn_pooled_bf16_op", None) is not None
                and bf16_qkvz_dim == qkv_size + out_in_dim
                and isinstance(num_tokens, int)
                and num_tokens >= 8 * _COL_ALIGN
                and num_tokens % (2 * _COL_ALIGN) == 0
                and mixed_qkvz.shape == (num_tokens, bf16_qkvz_dim)
                and mixed_qkvz.dtype == torch.bfloat16
                and b.dtype == torch.bfloat16
                and a.dtype == torch.bfloat16
            ):
                mixed_qkvz = mixed_qkvz.reshape(num_tokens, bf16_qkvz_dim)
                return attn_m.forward_projected(mixed_qkvz, mixed_qkvz, b, a)
            mixed_qkv, z = mixed_qkvz.split([qkv_size, out_in_dim], dim=-1)
            z = z.reshape(z.size(0), local_num_v_heads, head_v_dim)
            return attn_m.forward_projected(mixed_qkv, z, b, a)
        return orig_forward(hidden_states)

    attn_m._apply_output_projection = _bf16_apply_output_projection
    attn_m.forward = _bf16_gdn_forward
    attn_m._tpu_bf16_attn_wrapped = True
    attn_m._tpu_split_m_out_slot = split_out_slot
    attn_m._tpu_split_m_in_slot = split_in_slot
    attn_m._tpu_split_m_out_ready = True
    return split_out_slot, split_in_slot


def _wrap_bf16_post_attention_layernorm(
    layer: torch.nn.Module, min_rows: int
) -> bool:
    """Wrap post_attention_layernorm with 1-pass Pallas BF16 Add+RMSNorm.

    Standalone input_layernorm is intentionally left unwrapped outside split-M
    because XLA already fuses its rsqrt*w into qkvz/qkv/ba projections; inside
    split-M Stage 4, optimization_barrier forces materialization so both norms
    (plus K4a in_proj_ba on GDN layers) are fused directly.
    """
    if getattr(layer, "_tpu_fused_fp8_wrapped", False):
        return False
    if getattr(layer, "layer_type", None) not in ("linear_attention", "full_attention"):
        return False
    if not _is_eligible_bf16_mlp(getattr(layer, "mlp", None)):
        return False
    post_norm = getattr(layer, "post_attention_layernorm", None)
    if post_norm is None or getattr(post_norm, "_tpu_bf16_addnorm_wrapped", False):
        return False
    ok_post, post_is_gemma = _is_eligible_norm(post_norm)
    if not ok_post:
        return False
    post_norm_m = cast(Any, post_norm)
    width = int(cast(torch.Tensor, post_norm_m.weight).shape[0])
    if _pick_bm(_ROW_ALIGN, width, 16) == 0:
        return False
    post_eps = float(post_norm_m.variance_epsilon)
    orig_forward = post_norm_m.forward
    add_rmsnorm_op = _get_add_rmsnorm_pure_bf16_op()

    def _fused_post_norm_forward(
        x: torch.Tensor, residual: torch.Tensor | None = None
    ):
        if (
            residual is not None
            and _can_run_fused_rows(x, min_rows)
            and residual.shape == x.shape
            and residual.dtype == torch.bfloat16
        ):
            return add_rmsnorm_op(
                x, residual, post_norm_m.weight.view(-1), post_eps, post_is_gemma
            )
        return orig_forward(x, residual) if residual is not None else orig_forward(x)

    post_norm_m.forward = _fused_post_norm_forward
    post_norm_m._tpu_bf16_addnorm_wrapped = True
    return True


def _patch_bf16_split_m_ar_overlap(
    model: torch.nn.Module,
    min_rows: int,
    *,
    fuse_input_norm: bool = False,
) -> tuple[int, int, int]:
    """Wrap unquantized BF16 decoder stack for 2-wave split-M async SC AR overlap.

    Bit-exact (0 ULP) sibling of ``_patch_split_m_ar_overlap`` for BF16 linear
    layers (``TPU_FUSED_FP8_MLP=off``). Validates the entire stack before
    mutating any module, preserves FX placeholder lift order across
    ``shape_variants`` retraces, and rejoins dynamically at
    ``container.aux_hidden_state_layers`` and the final layer.
    """
    split_min_rows = max(min_rows, int(envs.TPU_PREFILL_SPLIT_M_MIN_ROWS))

    candidates: list[tuple[torch.nn.Module, torch.nn.ModuleList]] = []
    seen_ids: set[int] = set()
    for module in model.modules():
        layers_attr = getattr(module, "layers", None)
        if (
            isinstance(layers_attr, torch.nn.ModuleList)
            and id(layers_attr) not in seen_ids
            and len(layers_attr) >= 2
            and not any(
                getattr(lyr, "_tpu_fused_fp8_wrapped", False)
                or getattr(lyr, "_tpu_split_m_ar_wrapped", False)
                for lyr in layers_attr
            )
            and all(
                getattr(lyr, "layer_type", None)
                in ("linear_attention", "full_attention")
                for lyr in layers_attr
            )
        ):
            seen_ids.add(id(layers_attr))
            candidates.append((module, layers_attr))
    if len(candidates) != 1:
        return 0, split_min_rows, 0

    container, layers = candidates[0]
    if getattr(container, "use_sequence_parallel", False):
        return 0, split_min_rows, 0
    if getattr(container, "start_layer", 0) != 0 or getattr(
        container, "end_layer", len(layers)
    ) != len(layers):
        return 0, split_min_rows, 0

    layer_specs: list[dict[str, Any]] = []
    for lyr in layers:
        if getattr(lyr, "layer_scale", False) or getattr(
            lyr, "use_attn_reduce_scatter_for_moe", False
        ):
            return 0, split_min_rows, 0
        layer_type = getattr(lyr, "layer_type", None)
        attn = getattr(
            lyr,
            "linear_attn" if layer_type == "linear_attention" else "self_attn",
            None,
        )
        if attn is None or getattr(attn, "_tpu_fused_fp8_out_wrapped", False):
            return 0, split_min_rows, 0
        in_norm = getattr(lyr, "input_layernorm", None)
        post_norm = getattr(lyr, "post_attention_layernorm", None)
        ok_in, in_is_gemma = _is_eligible_norm(in_norm)
        if not ok_in or not _is_eligible_norm(post_norm)[0]:
            return 0, split_min_rows, 0
        in_width = int(cast(torch.Tensor, cast(Any, in_norm).weight).shape[0])
        mlp = cast(Any, getattr(lyr, "mlp", None))
        if mlp is None or not _is_eligible_bf16_mlp(mlp):
            return 0, split_min_rows, 0
        if _bf16_linear_dims(mlp.gate_up_proj)[0] != in_width:
            return 0, split_min_rows, 0
        down_proj = cast(Any, mlp.down_proj)
        if not (down_proj.reduce_results and down_proj.tp_size > 1):
            return 0, split_min_rows, 0

        gdn_geom: tuple[int, int, int] | None = None
        in_proj_ba_m: Any = None
        ok_ba = False
        ba_flipped = False
        if layer_type == "linear_attention":
            gdn_geom = _validate_bf16_gdn_split_m(attn)
            if gdn_geom is None:
                return 0, split_min_rows, 0
            qkvz = getattr(attn, "in_proj_qkvz", None)
            in_proj_ba = getattr(attn, "in_proj_ba", None)
            if not _is_eligible_bf16_linear(qkvz) or not _is_eligible_bf16_linear(
                in_proj_ba
            ):
                return 0, split_min_rows, 0
            qkvz_in, qkvz_out = _bf16_linear_dims(qkvz)
            ba_in, _ = _bf16_linear_dims(in_proj_ba)
            local_nv, hvd, qkv_size = gdn_geom
            if (
                qkvz_in != in_width
                or qkvz_out != qkv_size + local_nv * hvd
                or ba_in != in_width
            ):
                return 0, split_min_rows, 0
            in_proj_m = cast(Any, qkvz)
            in_proj_ba_m = cast(Any, in_proj_ba)
            if fuse_input_norm and _pick_bm(_ROW_ALIGN, in_width, 16) > 0:
                ok_ba, ba_flipped = _is_eligible_bf16_ba_linear(in_proj_ba, in_width)
        else:
            if getattr(attn, "_tpu_bf16_attn_wrapped", False):
                if not getattr(attn, "_tpu_split_m_out_ready", False):
                    return 0, split_min_rows, 0
            else:
                if not _is_eligible_bf16_gqa_base(attn):
                    return 0, split_min_rows, 0
                o_proj_m = cast(Any, getattr(attn, "o_proj"))
                if not (o_proj_m.reduce_results and o_proj_m.tp_size > 1):
                    return 0, split_min_rows, 0
            qkv = getattr(attn, "qkv_proj", None)
            if (
                not _is_eligible_bf16_linear(qkv)
                or _bf16_linear_dims(qkv)[0] != in_width
            ):
                return 0, split_min_rows, 0
            in_proj_m = cast(Any, qkv)

        in_use_linear = bool(getattr(in_proj_m, KEEP_VLLM_LAYOUT_ATTR, False)) or not (
            bool(getattr(in_proj_m, WEIGHT_FLIPPED_ATTR, False))
        )
        layer_specs.append(
            {
                "layer": cast(Any, lyr),
                "layer_type": layer_type,
                "attn": attn,
                "gdn_geom": gdn_geom,
                "in_norm": cast(Any, in_norm),
                "in_eps": float(cast(Any, in_norm).variance_epsilon),
                "in_is_gemma": in_is_gemma,
                "in_fuse": bool(
                    fuse_input_norm and _pick_bm(_ROW_ALIGN, in_width, 16) > 0
                ),
                "in_use_linear": in_use_linear,
                "ok_ba": ok_ba,
                "ba_flipped": ba_flipped,
                "post_norm": cast(Any, post_norm),
                "mlp": mlp,
                "gate_up_proj": cast(Any, mlp.gate_up_proj),
                "act_fn": cast(Any, mlp.act_fn),
                "down_proj": down_proj,
                "in_proj": in_proj_m,
                "in_proj_ba": in_proj_ba_m,
            }
        )

    # All layers validated; now attach attention split-M slots.
    for spec in layer_specs:
        attn = spec["attn"]
        if spec["layer_type"] == "linear_attention":
            local_nv, hvd, qkv_size = spec["gdn_geom"]
            out_slot, in_slot = _wrap_bf16_gdn_split_m(attn, local_nv, hvd, qkv_size)
        else:
            if not getattr(attn, "_tpu_bf16_attn_wrapped", False):
                _wrap_bf16_gqa_attention(
                    attn,
                    min_rows=min_rows,
                    enable_pre_attn=False,
                    enable_split_m=True,
                )
            out_slot = cast(Any, attn)._tpu_split_m_out_slot
            in_slot = cast(Any, attn)._tpu_split_m_in_slot
        spec["out_slot"] = out_slot
        spec["in_slot"] = in_slot

    add_rmsnorm_pure_op = (
        _get_add_rmsnorm_pure_bf16_op()
        if any(s["in_fuse"] for s in layer_specs)
        else None
    )
    add_rmsnorm_ba_pure_op = (
        _get_add_rmsnorm_ba_pure_bf16_op()
        if any(s["ok_ba"] for s in layer_specs)
        else None
    )
    barrier_pair_op = optimization_barrier_pair_op()
    concat_rows_op = _get_concat_rows_inplace_op()
    n_layers = len(layer_specs)
    ba_fused_count = sum(1 for i, s in enumerate(layer_specs) if i > 0 and s["ok_ba"])
    carry: list[
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None
    ] = [None]

    for idx, spec in enumerate(layer_specs):
        layer_m = spec["layer"]
        orig_fwd = layer_m.forward
        is_last = idx == n_layers - 1

        def _make_forward(
            _idx: int = idx,
            _is_last: bool = is_last,
            _orig_fwd: Callable[..., Any] = orig_fwd,
            _layer_type: str = spec["layer_type"],
            _attn_m: Any = spec["attn"],
            _out_slot: list[Any] = spec["out_slot"],
            _in_slot: list[Any] = spec["in_slot"],
            _in_norm_m: Any = spec["in_norm"],
            _in_eps: float = spec["in_eps"],
            _in_is_gemma: bool = spec["in_is_gemma"],
            _in_fuse: bool = spec["in_fuse"],
            _in_use_linear: bool = spec["in_use_linear"],
            _ok_ba: bool = spec["ok_ba"],
            _ba_flipped: bool = spec["ba_flipped"],
            _post_norm_m: Any = spec["post_norm"],
            _mlp: Any = spec["mlp"],
            _gate_up_proj: Any = spec["gate_up_proj"],
            _act_fn: Any = spec["act_fn"],
            _down_proj: Any = spec["down_proj"],
            _in_proj_m: Any = spec["in_proj"],
            _in_proj_ba_m: Any = spec["in_proj_ba"],
        ) -> Callable[..., tuple[torch.Tensor, torch.Tensor]]:
            def _has_pcp() -> bool:
                fn = getattr(_attn_m, "_has_active_pooled_pcp_state", None)
                return bool(callable(fn) and fn(getattr(_attn_m, "kv_cache", None)))

            def _mlp_full_fallback(
                attn_out: torch.Tensor, res_full: torch.Tensor
            ) -> tuple[torch.Tensor, torch.Tensor]:
                y, res_out = _post_norm_m(attn_out, res_full)
                return _mlp(y), res_out

            def _mlp_two_wave(
                a0: torch.Tensor,
                o1: torch.Tensor,
                res_h0: torch.Tensor,
                res_h1: torch.Tensor,
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                # Stage 2: consume a0, fence (y0, o1), overlap AR #2 with MLP(h0).
                y0, res_h0 = _post_norm_m(a0, res_h0)
                y0, o1 = barrier_pair_op(y0, o1)
                a1 = tensor_model_parallel_all_reduce(o1)
                gu0, _ = _gate_up_proj(y0)
                d0 = _down_proj.quant_method.apply(_down_proj, _act_fn(gu0))
                # Stage 3: consume a1, fence (y1, d0), overlap AR #3 with MLP(h1).
                y1, res_h1 = _post_norm_m(a1, res_h1)
                y1, d0 = barrier_pair_op(y1, d0)
                m0 = tensor_model_parallel_all_reduce(d0)
                gu1, _ = _gate_up_proj(y1)
                d1 = _down_proj.quant_method.apply(_down_proj, _act_fn(gu1))
                return m0, d1, res_h0, res_h1

            def _can_enter_split(hidden_states: torch.Tensor) -> bool:
                return (
                    hidden_states.ndim == 2
                    and hidden_states.dtype == torch.bfloat16
                    and isinstance(hidden_states.size(0), int)
                    and hidden_states.size(0) >= split_min_rows
                    and hidden_states.size(0) % 256 == 0
                    and not _has_pcp()
                )

            def _finish_or_carry(
                m0: torch.Tensor,
                d1: torch.Tensor,
                res_h0: torch.Tensor,
                res_h1: torch.Tensor,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                aux_layers = getattr(container, "aux_hidden_state_layers", None) or ()
                if _is_last or (_idx + 1) in aux_layers:
                    m0, d1 = barrier_pair_op(m0, d1)
                    m1 = tensor_model_parallel_all_reduce(d1)
                    return concat_rows_op(m0, m1), concat_rows_op(res_h0, res_h1)
                carry[0] = (m0, d1, res_h0, res_h1)
                return res_h0, res_h1

            def _run_attn_and_mlp(
                attn_in: torch.Tensor,
                res_h0: torch.Tensor,
                res_h1: torch.Tensor,
                res_full: torch.Tensor | None,
                positions: torch.Tensor,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                _out_slot[0] = True
                try:
                    if _layer_type == "linear_attention":
                        attn_out = _attn_m(hidden_states=attn_in)
                    else:
                        attn_out = _attn_m(hidden_states=attn_in, positions=positions)
                    out_pair = _out_slot[0]
                finally:
                    _in_slot[0] = None
                    _out_slot[0] = None
                if not isinstance(out_pair, tuple):
                    rf = (
                        res_full
                        if res_full is not None
                        else concat_rows_op(res_h0, res_h1)
                    )
                    return _mlp_full_fallback(attn_out, rf)
                m0, d1, res_h0, res_h1 = _mlp_two_wave(
                    out_pair[0], out_pair[1], res_h0, res_h1
                )
                return _finish_or_carry(m0, d1, res_h0, res_h1)

            def _split_layer_forward(
                hidden_states: torch.Tensor,
                residual: torch.Tensor | None,
                positions: torch.Tensor,
                **kwargs: object,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                if _idx == 0:
                    carry[0] = None
                    if (
                        residual is None
                        and hidden_states.ndim == 2
                        and isinstance(positions, torch.Tensor)
                        and positions.ndim >= 1
                    ):
                        torch_check(
                            hidden_states.shape[0] == positions.shape[-1],
                            lambda: (
                                "hidden_states and positions token counts must match"
                            ),
                        )
                    if residual is None and _can_enter_split(hidden_states):
                        res_full = hidden_states
                        h_norm = _in_norm_m(hidden_states)
                        h0 = _split_m_first_rows(res_full.size(0))
                        return _run_attn_and_mlp(
                            h_norm, res_full[:h0], res_full[h0:], res_full, positions
                        )
                    return _orig_fwd(hidden_states, residual, positions, **kwargs)

                st = carry[0]
                if st is None:
                    aux_layers = (
                        getattr(container, "aux_hidden_state_layers", None) or ()
                    )
                    if (
                        _idx in aux_layers
                        and residual is not None
                        and _can_enter_split(hidden_states)
                    ):
                        h_norm, res_full = _in_norm_m(hidden_states, residual)
                        h0 = _split_m_first_rows(res_full.size(0))
                        return _run_attn_and_mlp(
                            h_norm, res_full[:h0], res_full[h0:], res_full, positions
                        )
                    return _orig_fwd(hidden_states, residual, positions, **kwargs)
                if hidden_states is not st[2]:
                    return _orig_fwd(hidden_states, residual, positions, **kwargs)
                carry[0] = None
                m0, d1, res_h0, res_h1 = st
                if _has_pcp():
                    m0, d1 = barrier_pair_op(m0, d1)
                    m1 = tensor_model_parallel_all_reduce(d1)
                    return _orig_fwd(
                        concat_rows_op(m0, m1),
                        concat_rows_op(res_h0, res_h1),
                        positions,
                        **kwargs,
                    )

                # Stage 4: consume m0, fence (h0_norm, d1), overlap AR #4 with proj(h0).
                if (
                    _layer_type == "linear_attention"
                    and _ok_ba
                    and add_rmsnorm_ba_pure_op is not None
                ):
                    # Preserve canonical FX placeholder lift order:
                    # (input_layernorm.weight, in_proj_qkvz.weight, in_proj_ba.weight).
                    in_w = _in_norm_m.weight.view(-1)
                    w_in = _in_proj_m.weight.view(_in_proj_m.weight.shape)
                    w_ba = (
                        _in_proj_ba_m.weight
                        if _ba_flipped
                        else _in_proj_ba_m.weight.transpose(0, 1)
                    )
                    h0_norm, res_h0, ba0 = add_rmsnorm_ba_pure_op(
                        m0, res_h0, in_w, w_ba, _in_eps, _in_is_gemma
                    )
                    h0_norm, d1 = barrier_pair_op(h0_norm, d1)
                    m1 = tensor_model_parallel_all_reduce(d1)
                    p0 = (
                        F.linear(h0_norm, w_in)
                        if _in_use_linear
                        else torch.matmul(h0_norm, w_in)
                    )
                    h1_norm, res_h1, ba1 = add_rmsnorm_ba_pure_op(
                        m1, res_h1, in_w, w_ba, _in_eps, _in_is_gemma
                    )
                    p1 = (
                        F.linear(h1_norm, w_in)
                        if _in_use_linear
                        else torch.matmul(h1_norm, w_in)
                    )
                    _in_slot[0] = (
                        res_h0,
                        concat_rows_op(p0, p1),
                        concat_rows_op(ba0, ba1),
                    )
                elif _in_fuse and add_rmsnorm_pure_op is not None:
                    in_w = _in_norm_m.weight.view(-1)
                    h0_norm, res_h0 = add_rmsnorm_pure_op(
                        m0, res_h0, in_w, _in_eps, _in_is_gemma
                    )
                    h0_norm, d1 = barrier_pair_op(h0_norm, d1)
                    m1 = tensor_model_parallel_all_reduce(d1)
                    if _layer_type == "linear_attention":
                        p0, _ = _in_proj_m(h0_norm)
                        ba0, _ = _in_proj_ba_m(h0_norm)
                        h1_norm, res_h1 = add_rmsnorm_pure_op(
                            m1, res_h1, in_w, _in_eps, _in_is_gemma
                        )
                        p1, _ = _in_proj_m(h1_norm)
                        ba1, _ = _in_proj_ba_m(h1_norm)
                        _in_slot[0] = (
                            res_h0,
                            concat_rows_op(p0, p1),
                            concat_rows_op(ba0, ba1),
                        )
                    else:
                        p0, _ = _in_proj_m(h0_norm)
                        h1_norm, res_h1 = add_rmsnorm_pure_op(
                            m1, res_h1, in_w, _in_eps, _in_is_gemma
                        )
                        p1, _ = _in_proj_m(h1_norm)
                        _in_slot[0] = (res_h0, concat_rows_op(p0, p1))
                else:
                    h0_norm, res_h0 = _in_norm_m(m0, res_h0)
                    h0_norm, d1 = barrier_pair_op(h0_norm, d1)
                    m1 = tensor_model_parallel_all_reduce(d1)
                    if _layer_type == "linear_attention":
                        p0, _ = _in_proj_m(h0_norm)
                        ba0, _ = _in_proj_ba_m(h0_norm)
                        h1_norm, res_h1 = _in_norm_m(m1, res_h1)
                        p1, _ = _in_proj_m(h1_norm)
                        ba1, _ = _in_proj_ba_m(h1_norm)
                        _in_slot[0] = (
                            res_h0,
                            concat_rows_op(p0, p1),
                            concat_rows_op(ba0, ba1),
                        )
                    else:
                        p0, _ = _in_proj_m(h0_norm)
                        h1_norm, res_h1 = _in_norm_m(m1, res_h1)
                        p1, _ = _in_proj_m(h1_norm)
                        _in_slot[0] = (res_h0, concat_rows_op(p0, p1))

                return _run_attn_and_mlp(res_h0, res_h0, res_h1, None, positions)

            return _split_layer_forward

        layer_m.forward = _make_forward()
        layer_m._tpu_split_m_ar_wrapped = True

    return n_layers, split_min_rows, ba_fused_count


def patch_fused_fp8_mlp(model: torch.nn.Module) -> int:
    """Apply opt-in 1-pass Pallas FP8 activation quantization fusions in place."""
    mode = get_fused_fp8_mlp_mode()
    want_gqa_pre = bool(envs.TPU_GQA_FUSED_PRE_ATTN)
    want_split_m = bool(envs.TPU_PREFILL_SPLIT_M_AR_OVERLAP)
    want_bf16_addnorm = bool(envs.TPU_BF16_FUSED_ADD_RMSNORM)
    if (
        mode == "off"
        and not want_gqa_pre
        and not want_split_m
        and not want_bf16_addnorm
    ):
        return 0
    # Draft heads (MTP / Eagle) are not re-traced per bucket group by
    # shape_variants (_precompile_backbone only), so branching on token count
    # M >= min_rows inside a draft model triggers ShapeSpecializationError.
    model_name = type(model).__name__.lower()
    if "mtp" in model_name or "eagle" in model_name:
        return 0

    min_rows = get_fused_fp8_mlp_min_rows()
    patched_layers = 0
    gqa_in_patched = 0
    gdn_in_patched = 0
    gdn_ba_patched = 0
    patched_mlps: set[int] = set()
    if mode in ("mlp", "all", "full"):
        fuse_input = mode in ("all", "full")
        for module in model.modules():
            wrapped, in_mode = _wrap_decoder_layer(
                module, fuse_input_norm=fuse_input, min_rows=min_rows
            )
            if wrapped:
                patched_layers += 1
                if in_mode == "gqa":
                    gqa_in_patched += 1
                elif in_mode == "gdn":
                    gdn_in_patched += 1
                    if getattr(module, "_tpu_fused_gdn_ba_wrapped", False):
                        gdn_ba_patched += 1
                patched_mlps.add(id(module.mlp))

    patched_silu_only = 0
    if mode in ("silu", "mlp", "all", "full"):
        for module in model.modules():
            if id(module) in patched_mlps:
                continue
            if _is_eligible_mlp(module, require_gate_up=False) and _wrap_mlp_silu(
                module, min_rows=min_rows
            ):
                patched_silu_only += 1

    gdn_out_patched = 0
    gdn_qkvz_3d_patched = 0
    gqa_out_patched = 0
    gqa_pre_patched = 0
    if mode in ("outproj", "full"):
        for module in model.modules():
            if _wrap_gdn_output_proj(module, min_rows=min_rows):
                gdn_out_patched += 1
                if getattr(module, "_tpu_fused_gdn_qkvz_3d_enabled", False):
                    gdn_qkvz_3d_patched += 1
            elif _wrap_gqa_output_proj(module, min_rows=min_rows):
                gqa_out_patched += 1
                if getattr(module, "_tpu_gqa_fused_pre_attn_enabled", False):
                    gqa_pre_patched += 1

    split_m_patched = 0
    split_m_min_rows = 0
    if mode == "full" and want_split_m:
        split_m_patched, split_m_min_rows = _patch_split_m_ar_overlap(
            model, min_rows=min_rows
        )

    bf16_gqa_pre_patched = 0
    bf16_gqa_kv_packed = 0
    if want_gqa_pre:
        for module in model.modules():
            if _wrap_bf16_gqa_attention(
                module,
                min_rows=min_rows,
                enable_pre_attn=True,
                enable_split_m=False,
            ):
                bf16_gqa_pre_patched += 1
                if getattr(module, "_tpu_bf16_gqa_kv_packed_enabled", False):
                    bf16_gqa_kv_packed += 1

    bf16_post_norm_patched = 0
    if want_bf16_addnorm:
        for module in model.modules():
            if _wrap_bf16_post_attention_layernorm(module, min_rows=min_rows):
                bf16_post_norm_patched += 1

    bf16_split_m_patched = 0
    bf16_split_m_min_rows = 0
    bf16_split_m_ba_patched = 0
    if want_split_m and split_m_patched == 0:
        (
            bf16_split_m_patched,
            bf16_split_m_min_rows,
            bf16_split_m_ba_patched,
        ) = _patch_bf16_split_m_ar_overlap(
            model, min_rows=min_rows, fuse_input_norm=want_bf16_addnorm
        )

    total = patched_layers + patched_silu_only + gdn_out_patched + gqa_out_patched
    if total > 0:
        logger.info(
            "TPU_FUSED_FP8_MLP=%s: patched %d decoder layer(s) "
            "(gqa_in=%d, gdn_in=%d, gdn_ba=%d), %d standalone MLP(s), and "
            "output proj (gdn_out=%d, gdn_qkvz_3d=%d, gqa_out=%d, gqa_pre=%d) "
            "(active for 2-D bf16 batches M >= %d, M %% %d == 0; "
            "split_m_ar_overlap=%d, split_min_rows=%d, split_first_pct=%d).",
            mode,
            patched_layers,
            gqa_in_patched,
            gdn_in_patched,
            gdn_ba_patched,
            patched_silu_only,
            gdn_out_patched,
            gdn_qkvz_3d_patched,
            gqa_out_patched,
            gqa_pre_patched,
            min_rows,
            _ROW_ALIGN,
            split_m_patched,
            split_m_min_rows,
            int(envs.TPU_PREFILL_SPLIT_M_FIRST_PCT),
        )
    if (
        bf16_gqa_pre_patched > 0
        or bf16_post_norm_patched > 0
        or bf16_split_m_patched > 0
    ):
        logger.info(
            "BF16 prefill opts: patched gqa_pre=%d (kv_packed=%d), post_norm=%d "
            "(M >= %d, M %% %d == 0), split_m_ar_overlap=%d "
            "(split_min_rows=%d, split_first_pct=%d, split_in_ba=%d).",
            bf16_gqa_pre_patched,
            bf16_gqa_kv_packed,
            bf16_post_norm_patched,
            min_rows,
            _ROW_ALIGN,
            bf16_split_m_patched,
            bf16_split_m_min_rows,
            int(envs.TPU_PREFILL_SPLIT_M_FIRST_PCT),
            bf16_split_m_ba_patched,
        )
        total += bf16_gqa_pre_patched + bf16_post_norm_patched + bf16_split_m_patched
    return total
