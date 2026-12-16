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
"""0-GB Permanent-HBM Transient FSDP Weight-AG Ulysses Attention.

Replaces permanent replicated FP8 attention weights (``wqkv_rep`` = 5.08 GiB/core)
with an opt-in 2-phase transient weight all-gather + rank-local compute pipeline
on 16-core TPU7x SP:

**``ERGO_PREFILL_ULYSSES_QKV_FSDP_AG=1`` (default OFF):**
Each rank locally slices ``[Q_512 | K_128]`` (even TP rank) or
``[Q_512 | V_128]`` (odd TP rank) from its existing TP-sharded
``self.wqkv.weight`` ``(H, q + 2*kv)`` + ``weight_scale`` ``(q + 2*kv,)``
using a pre-allocated 1-element sharded ``int32`` ``own_is_k_1d`` flag
(``0`` ``stablehlo.partition_id``), then all-gathers ``(H, N*(q+kv)) u8``
(80 MiB transient) + ``(N*(q+kv),) f32`` in exact mesh order ``order``.
Overlapped inside Layer ``L-1`` MoE ``gmm1 + gmm2`` (joined at Barrier 3
before ``routed_RS``) -> 0-ULP bit-exact match with ``wqkv_rep`` and 0.00 ms
exposed ICI on L2..63.
"""

from __future__ import annotations

import os
from typing import Callable

import jax
import jax.numpy as jnp

from vllm_torchtpu.kernels.collectives import shared_fsdp_mlp
from vllm_torchtpu.kernels.quantized_matmul import util as qm_util


def wqkv_fsdp_single_ag_dma_slice_enabled() -> bool:
    """Opt-in (default OFF) single-AG + zero-copy DMA prefix-slice for Wqkv FSDP.

    Keeps the single 80.3 MiB SC-offloaded async ``all_gather([H//4+8, N*(q+kv)])``
    (avoiding ``CLEAN_SCALE_AG=1``'s second scale AG, which XLA folds via ``[0,:]``
    into a 40 KiB synchronous TC0 ``all-gather`` and breaks gmm1+gmm2 overlap), while
    returning ``ws_full`` unsliced so ``ulysses_wqkv_compute_*`` unpacks only the
    leading ``H//4`` rows via ``pallas_rowpacked_i32_to_u8_dma(..., rows_i32=H//4)``
    with zero 80 MiB XLA HBM slice copy.
    """
    return os.environ.get(
        "ERGO_WQKV_FSDP_SINGLE_AG_DMA_SLICE", "0"
    ).strip().lower() in ("1", "true", "yes", "on")


def make_ulysses_wqkv_fsdp_ag(
    axis_name: str,
    q_per_rank: int = 512,
    kv_per_rank: int = 128,
    *,
    use_s32: bool = False,
    single_ag_dma_slice: bool | None = None,
    interpret: bool = False,
) -> Callable[[jax.Array, jax.Array, jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
    """Build Phase-1 ``shard_map`` body for transient FSDP Weight-AG Ulysses ``Wqkv``.

    Inside ``shard_map`` over ``axis_name``:
      - ``ag_gate``: ``(1,) int32`` zero tensor pinning AG after barrier.
      - ``w_qkv``: ``(H, q_per_rank + 2*kv_per_rank) float8_e4m3fn`` local TP shard.
      - ``s_qkv``: ``(q_per_rank + 2*kv_per_rank,) float32`` per-output-channel scale.
      - ``own_is_k_1d``: ``(1,) int32`` (or ``bool``) flag, nonzero iff ``tp_rank % 2 == 0``
        (placed LAST so Layer 0 lifts ``(wqkv.weight, wqkv.weight_scale, _own_is_k)``
        in the exact same FX placeholder order as decode).

    Returns replicated mesh-ordered ``(w_full, s_full (N*(q+kv),) f32)`` bit-identical
    to ``wqkv_rep``. When ``use_s32=True`` (``ERGO_FSDP_WEIGHT_AG_S32=1``), row-packs ``w_own`` to ``int32`` and appends 8-row-padded ``s_own`` into
    a single ``(H//4 + 8, N*(q+kv)) int32`` (80.3 MiB) async SparseCore all-gather,
    returning ``w_full`` as row-packed ``(H//4, N*(q+kv)) int32``. Emits zero
    ``stablehlo.partition_id`` ops.
    """
    q_w = int(q_per_rank)
    kv_w = int(kv_per_rank)
    q_plus_kv = q_w + kv_w
    expected_local_cols = q_w + 2 * kv_w

    def _local_ag(
        ag_gate: jax.Array,
        w_qkv: jax.Array,
        s_qkv: jax.Array,
        own_is_k_1d: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        if int(w_qkv.shape[1]) != expected_local_cols:
            raise ValueError(
                f"Expected w_qkv local cols {expected_local_cols} "
                f"({q_w} + 2*{kv_w}), got {w_qkv.shape}"
            )
        if int(s_qkv.shape[0]) != expected_local_cols:
            raise ValueError(
                f"Expected s_qkv local len {expected_local_cols}, got {s_qkv.shape}"
            )
        w_u8 = jax.lax.bitcast_convert_type(w_qkv, jnp.uint8)
        is_k = own_is_k_1d[0] != 0
        kv_w_slice = jnp.where(
            is_k,
            w_u8[:, q_w:q_plus_kv],
            w_u8[:, q_plus_kv:expected_local_cols],
        )
        kv_s_slice = jnp.where(
            is_k,
            s_qkv[q_w:q_plus_kv],
            s_qkv[q_plus_kv:expected_local_cols],
        )
        w_own = jnp.concatenate([w_u8[:, :q_w], kv_w_slice], axis=1)
        s_own = jnp.concatenate([s_qkv[:q_w], kv_s_slice], axis=0)

        if use_s32:
            w_own_i32 = shared_fsdp_mlp.pallas_u8_to_rowpacked_i32(
                w_own, interpret=interpret
            )
            ag_gate, w_own_i32, s_own = jax.lax.optimization_barrier(
                (ag_gate, w_own_i32, s_own)
            )
            s_own_bits = jnp.bitwise_xor(
                jax.lax.bitcast_convert_type(s_own, jnp.int32),
                ag_gate.astype(jnp.int32).reshape((1,)),
            )
            use_single_dma = (
                wqkv_fsdp_single_ag_dma_slice_enabled()
                if single_ag_dma_slice is None
                else bool(single_ag_dma_slice)
            )
            if use_single_dma:
                # Single 80.3 MiB SC-offloaded async AG returned unsliced
                # [H//4+8, N*(q+kv)]; Phase-2 compute unpacks only rows [0:H//4]
                # via pure-DMA rows_i32=H//4 (zero 80 MiB XLA slice copy, zero
                # sync TC0 scale AG).
                s_pad = jnp.zeros((8, q_plus_kv), dtype=jnp.int32).at[0].set(s_own_bits)
                ws_own = jnp.concatenate([w_own_i32, s_pad], axis=0)
                ws_full = jax.lax.all_gather(ws_own, axis_name, axis=1, tiled=True)
                h_div4 = int(w_own_i32.shape[0])
                s_full = jax.lax.bitcast_convert_type(ws_full[h_div4, :], s_own.dtype)
                return ws_full, s_full
            # Pad 1 scale row to 8 rows so (H//4 + 8) stays 8-row aligned for T(8,128).
            s_pad = jnp.zeros((8, q_plus_kv), dtype=jnp.int32).at[0].set(s_own_bits)
            ws_own = jnp.concatenate([w_own_i32, s_pad], axis=0)
            ws_full = jax.lax.all_gather(ws_own, axis_name, axis=1, tiled=True)
            h_div4 = int(w_own_i32.shape[0])
            w_full_i32 = ws_full[:h_div4, :]
            s_full = jax.lax.bitcast_convert_type(ws_full[h_div4, :], s_own.dtype)
            return w_full_i32, s_full

        ag_gate, w_own, s_own = jax.lax.optimization_barrier(
            (ag_gate, w_own, s_own)
        )
        # Bit-exact 0-cost XOR tie (ag_gate is always 0) so XLA DCE cannot
        # hoist all_gather above the optimization_barrier.
        s_own_bits = jax.lax.bitcast_convert_type(s_own, jnp.int32)
        s_own = jax.lax.bitcast_convert_type(
            jnp.bitwise_xor(s_own_bits, ag_gate.astype(jnp.int32).reshape((1,))),
            s_own.dtype,
        )
        w_full_u8 = jax.lax.all_gather(w_own, axis_name, axis=1, tiled=True)
        s_full = jax.lax.all_gather(s_own, axis_name, axis=0, tiled=True)
        return w_full_u8, s_full

    return _local_ag


def ulysses_wqkv_compute_prequant(
    x_q_sp: jax.Array,
    x_scale_sp: jax.Array,
    w_full_u8: jax.Array,
    s_full: jax.Array,
    *,
    interpret: bool = False,
) -> jax.Array:
    """Phase-2 rank-local FP8 ``Wqkv`` GEMM on pre-quantized ``(x_q_sp, x_scale_sp)``."""
    from vllm_torchtpu.kernels.collectives import wqkv_fsdp_zero_unpack as _wzu

    if _wzu.wqkv_fsdp_zero_unpack_mode() != "off" and _wzu.supports_wqkv_zero_unpack(
        int(x_q_sp.shape[0]), int(x_q_sp.shape[1]), int(w_full_u8.shape[1])
    ):
        x_q_sp, x_scale_sp, w_full_u8, s_full = jax.lax.optimization_barrier(
            (x_q_sp, x_scale_sp, w_full_u8, s_full)
        )
        return _wzu.pallas_wqkv_zero_unpack_prequant(
            x_q_sp,
            x_scale_sp,
            w_full_u8,
            s_full,
            out_dtype=jnp.bfloat16,
            interpret=interpret,
        )
    x_q_sp, x_scale_sp, w_full_u8, s_full = jax.lax.optimization_barrier(
        (x_q_sp, x_scale_sp, w_full_u8, s_full)
    )
    x_q_fp8 = (
        jax.lax.bitcast_convert_type(x_q_sp, jnp.float8_e4m3fn)
        if x_q_sp.dtype == jnp.uint8
        else x_q_sp
    )
    k_rows_i32 = int(x_q_sp.shape[-1]) // 4
    w_u8 = (
        shared_fsdp_mlp.pallas_rowpacked_i32_to_u8(
            w_full_u8,
            rows_i32=k_rows_i32 if int(w_full_u8.shape[0]) > k_rows_i32 else None,
            interpret=interpret,
        )
        if w_full_u8.dtype == jnp.int32
        else w_full_u8
    )
    w_fp8 = jax.lax.bitcast_convert_type(w_u8, jnp.float8_e4m3fn)
    return qm_util.xla_prequantized_matmul(
        x_q_fp8, x_scale_sp, w_fp8, s_full, out_dtype=jnp.bfloat16
    )


def ulysses_wqkv_compute_bf16(
    x_sp: jax.Array,
    w_full_u8: jax.Array,
    s_full: jax.Array,
    *,
    quantize_activation: bool = False,
    interpret: bool = False,
) -> jax.Array:
    """Phase-2 rank-local ``Wqkv`` GEMM on BF16 ``x_sp`` (W8A16 or W8A8 FP8)."""
    from vllm_torchtpu.kernels.collectives import wqkv_fsdp_zero_unpack as _wzu

    zu_mode = _wzu.wqkv_fsdp_zero_unpack_mode()
    if zu_mode != "off" and _wzu.supports_wqkv_zero_unpack(
        int(x_sp.shape[0]), int(x_sp.shape[1]), int(w_full_u8.shape[1])
    ):
        x_sp, w_full_u8, s_full = jax.lax.optimization_barrier(
            (x_sp, w_full_u8, s_full)
        )
        if quantize_activation or zu_mode == "fp8":
            x_q_u8, x_sc = _wzu.quantize_rows_e4m3fn(x_sp)
            return _wzu.pallas_wqkv_zero_unpack_prequant(
                x_q_u8,
                x_sc,
                w_full_u8,
                s_full,
                out_dtype=x_sp.dtype,
                interpret=interpret,
            )
        return _wzu.pallas_wqkv_zero_unpack_w8a16(
            x_sp,
            w_full_u8,
            s_full,
            out_dtype=x_sp.dtype,
            interpret=interpret,
        )
    x_sp, w_full_u8, s_full = jax.lax.optimization_barrier(
        (x_sp, w_full_u8, s_full)
    )
    k_rows_i32 = int(x_sp.shape[-1]) // 4
    w_u8 = (
        shared_fsdp_mlp.pallas_rowpacked_i32_to_u8(
            w_full_u8,
            rows_i32=k_rows_i32 if int(w_full_u8.shape[0]) > k_rows_i32 else None,
            interpret=interpret,
        )
        if w_full_u8.dtype == jnp.int32
        else w_full_u8
    )
    w_fp8 = jax.lax.bitcast_convert_type(w_u8, jnp.float8_e4m3fn)
    return qm_util.xla_quantized_matmul(
        x_sp, w_fp8, s_full, quantize_activation=quantize_activation
    )


def ulysses_fsdp_barrier_quad(
    a: jax.Array, b: jax.Array, c: jax.Array, d: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Atomic 4-tensor ``lax.optimization_barrier`` (Barrier 3 + prefetched Wqkv)."""
    return jax.lax.optimization_barrier((a, b, c, d))
