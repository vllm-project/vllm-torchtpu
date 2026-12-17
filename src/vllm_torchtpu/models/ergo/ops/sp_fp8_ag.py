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
"""FP8-on-the-wire sequence-parallel all-gather for Ergo.

Each token shard is packed with ``fp8_wire.b32_pack_s32_2d`` into the native
int32 wire ``(T, cols // 4 + 128)``: four FP8 E4M3 bytes per int32 word plus 128
per-lane f32 scales (one per 128-lane column group, so each scale covers
``cols // 128`` strided elements). The packed rows are all-gathered over the TP
group and unpacked to BF16. For ``cols = 8192`` this moves 8,704 B per row
instead of 16,384 B.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import torch
from vllm.distributed import tensor_model_parallel_all_gather

from vllm_torchtpu.kernels import fp8_wire

_LANE_ALIGN = 128
_PACK_OP: Any = None
_UNPACK_OP: Any = None


def _ensure_ops() -> tuple[Any, Any]:
    global _PACK_OP, _UNPACK_OP
    if _PACK_OP is not None and _UNPACK_OP is not None:
        return _PACK_OP, _UNPACK_OP

    from torch_tpu._internal import pallas as tpu_pallas

    def _pack_jax(x: jax.Array) -> jax.Array:
        return fp8_wire.b32_pack_s32_2d(x, lane_align=_LANE_ALIGN)

    def _unpack_jax(packed_i32: jax.Array) -> jax.Array:
        return fp8_wire.b32_unpack_s32_2d(
            packed_i32, lane_align=_LANE_ALIGN, out_dtype=jnp.bfloat16
        )

    def _pack_fake(x: torch.Tensor) -> torch.Tensor:
        out_cols = x.shape[-1] // 4 + _LANE_ALIGN
        return x.new_empty((*x.shape[:-1], out_cols), dtype=torch.int32)

    def _unpack_fake(packed_i32: torch.Tensor) -> torch.Tensor:
        out_cols = (packed_i32.shape[-1] - _LANE_ALIGN) * 4
        return packed_i32.new_empty(
            (*packed_i32.shape[:-1], out_cols), dtype=torch.bfloat16
        )

    _PACK_OP = tpu_pallas.jax_op(
        "pallas::ergo_sp_b32_pack_s32",
        _pack_jax,
    )
    _PACK_OP.register_fake(_pack_fake)
    _UNPACK_OP = tpu_pallas.jax_op(
        "pallas::ergo_sp_b32_unpack_s32",
        _unpack_jax,
    )
    _UNPACK_OP.register_fake(_unpack_fake)
    return _PACK_OP, _UNPACK_OP


def prebuild_sp_fp8_ag_ops() -> None:
    """Pre-register pack/unpack custom ops outside torch.compile tracing."""
    _ensure_ops()


def all_gather_tokens_fp8_wire(
    x_shard: torch.Tensor,
    num_tokens: int | torch.SymInt,
) -> torch.Tensor:
    """All-gather token shards across TP ranks over the int32 FP8 wire.

    Falls back to the BF16 all-gather off TPU, for non-BF16 or non-2D inputs, and
    when the width is not a multiple of 512 (four 128-lane column groups).
    """
    if (
        x_shard.device.type != "tpu"
        or x_shard.dtype != torch.bfloat16
        or x_shard.ndim != 2
        or x_shard.shape[-1] % (4 * _LANE_ALIGN) != 0
    ):
        return tensor_model_parallel_all_gather(x_shard, 0).narrow(0, 0, num_tokens)
    pack_op, unpack_op = _ensure_ops()
    packed = pack_op(x_shard.contiguous())
    gathered = tensor_model_parallel_all_gather(packed, 0).narrow(0, 0, num_tokens)
    return unpack_op(gathered)
