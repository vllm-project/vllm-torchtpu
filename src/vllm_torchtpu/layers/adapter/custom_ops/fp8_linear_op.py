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
"""Custom-op bridges for dynamic per-row FP8 quantization and pre-quantized matmul.

Splitting `xla_quantized_matmul` at the quantized activation lets each TP rank
quantize only its own token shard and all-gather 1-byte FP8 activations plus
per-row f32 scales instead of 2-byte bf16 activations.

Unlike `pipelined_fused_moe._quantized_all_gather` (which dequantizes gathered
rows back to bf16 on arrival), these two ops keep `(x_q, x_scale)` quantized
into the linear contraction via `util.quantize_tensor`, avoiding a redundant
dequantize + requantize round-trip and matching `xla_quantized_matmul` bit for
bit.

An all-gather of 1-byte elements runs on the TensorCore, synchronously; one of
16-bit elements above libtpu's SparseCore all-gather size threshold runs on
the SparseCore beside other work. So the quantize op can also return the FP8
bytes packed in pairs as bfloat16 (`[m, k // 2]`, see `_pack_fp8_pairs`),
which the matmul unpacks to the same bytes.
"""

from typing import Any

import jax
import jax.numpy as jnp
import torch
from torch.tpu import pallas

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.quantized_matmul import fp8_pair_prequant
from vllm_torchtpu.kernels.quantized_matmul.util import (
    quantize_tensor,
    xla_prequantized_matmul,
)


def _quantize_fp8_activations_jax(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """`[m, k]` bf16 -> (`[m, k]` FP8 bits as uint8, `[m, 1]` f32 row scales).

    Returned as uint8 because torch collectives support uint8 rather than FP8.
    """
    x_q, x_scale = quantize_tensor(x, jnp.float8_e4m3fn)
    return jax.lax.bitcast_convert_type(x_q, jnp.uint8), x_scale


# Added to each byte pair so its bf16 exponent field (high byte's low 7 bits,
# low byte's top bit) moves from [0, 253] to [1, 254]: an e4m3fn byte is never
# 0x7F or 0xFF, so the field is at most 253, and every pair becomes a finite
# normal bf16. A TPU round trip flushes bf16 subnormals to zero.
_PAIR_EXPONENT_OFFSET = 1 << 7


def _pack_fp8_pairs(x_q: jax.Array) -> jax.Array:
    """`[m, k]` uint8 e4m3fn bytes -> `[m, k // 2]` bfloat16: element j holds
    byte j low and byte j + k // 2 high (both halves stay lane-aligned), plus
    `_PAIR_EXPONENT_OFFSET`."""
    u = x_q.astype(jnp.uint16)
    half = u.shape[1] // 2
    pairs = (u[:, :half] | (u[:, half:] << 8)) + _PAIR_EXPONENT_OFFSET
    return jax.lax.bitcast_convert_type(pairs, jnp.bfloat16)


def _unpack_fp8_pairs(x_p: jax.Array) -> jax.Array:
    """Inverse of `_pack_fp8_pairs`."""
    u = jax.lax.bitcast_convert_type(x_p, jnp.uint16) - _PAIR_EXPONENT_OFFSET
    lo = (u & 0xFF).astype(jnp.uint8)
    hi = (u >> 8).astype(jnp.uint8)
    return jnp.concatenate([lo, hi], axis=1)


def _quantize_fp8_activations_packed_jax(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """`_quantize_fp8_activations_jax` with the FP8 bytes as `_pack_fp8_pairs`."""
    x_q, x_scale = _quantize_fp8_activations_jax(x)
    return _pack_fp8_pairs(x_q), x_scale


def _prequantized_fp8_matmul_jax(
    x_q: jax.Array, x_scale: jax.Array, w_q: jax.Array, w_scale: jax.Array
) -> jax.Array:
    x_q_fp8 = jax.lax.bitcast_convert_type(x_q, jnp.float8_e4m3fn)
    return xla_prequantized_matmul(
        x_q_fp8, x_scale, w_q, w_scale, out_dtype=jnp.bfloat16
    )


def _prequantized_fp8_matmul_packed_jax(
    x_p: jax.Array, x_scale: jax.Array, w_q: jax.Array, w_scale: jax.Array
) -> jax.Array:
    return _prequantized_fp8_matmul_jax(_unpack_fp8_pairs(x_p), x_scale, w_q, w_scale)


def _prequantized_fp8_matmul_pairs_jax(
    x_p: jax.Array, x_scale: jax.Array, w_q: jax.Array, w_scale: jax.Array
) -> jax.Array:
    """`_prequantized_fp8_matmul_packed_jax`, with the unpack inside a Pallas
    matmul on the shapes `fp8_pair_prequant` takes."""
    m, k, n = x_p.shape[0], *w_q.shape
    if w_q.dtype == jnp.float8_e4m3fn and fp8_pair_prequant.supports(m, k, n):
        return fp8_pair_prequant.pair_prequantized_matmul(x_p, x_scale, w_q, w_scale)
    return _prequantized_fp8_matmul_packed_jax(x_p, x_scale, w_q, w_scale)


# The ops, built once by `register_fp8_linear_ops` outside torch.compile tracing.
_ops: dict[str, Any] = {}


def register_fp8_linear_ops() -> None:
    """Builds and caches the FP8 activation-quantization and matmul ops.

    Call at layer init, before any compiled forward uses `quantize_fp8_activations`
    or `prequantized_fp8_matmul`.
    """
    if _ops:
        return

    quantize_op = pallas.jax_op(
        "pallas::fp8_quantize_activations", _quantize_fp8_activations_jax
    )

    def _fake_quantize(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            x.new_empty(x.shape, dtype=torch.uint8),
            x.new_empty((x.shape[0], 1), dtype=torch.float32),
        )

    quantize_op.register_fake(_fake_quantize)

    quantize_packed_op = pallas.jax_op(
        "pallas::fp8_quantize_activations_packed",
        _quantize_fp8_activations_packed_jax,
    )

    def _fake_quantize_packed(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            x.new_empty((x.shape[0], x.shape[1] // 2), dtype=torch.bfloat16),
            x.new_empty((x.shape[0], 1), dtype=torch.float32),
        )

    quantize_packed_op.register_fake(_fake_quantize_packed)

    matmul_op = pallas.jax_op(
        "pallas::fp8_prequantized_matmul", _prequantized_fp8_matmul_jax
    )

    def _fake_matmul(
        x_q: torch.Tensor,
        x_scale: torch.Tensor,
        w_q: torch.Tensor,
        w_scale: torch.Tensor,
    ) -> torch.Tensor:
        del x_scale, w_scale
        return x_q.new_empty((x_q.shape[0], w_q.shape[-1]), dtype=torch.bfloat16)

    matmul_op.register_fake(_fake_matmul)
    matmul_packed_op = pallas.jax_op(
        "pallas::fp8_prequantized_matmul_packed",
        _prequantized_fp8_matmul_pairs_jax
        if envs.TPU_FP8_PAIR_MATMUL_KERNEL
        else _prequantized_fp8_matmul_packed_jax,
    )
    matmul_packed_op.register_fake(_fake_matmul)
    _ops.update(
        quantize=quantize_op,
        quantize_packed=quantize_packed_op,
        matmul=matmul_op,
        matmul_packed=matmul_packed_op,
    )


def quantize_fp8_activations(
    x: torch.Tensor, *, packed: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantizes `[m, k]` bf16 activations to (`[m, k]` uint8, `[m, 1]` f32 scales),
    or with `packed` to (`[m, k // 2]` bfloat16 byte pairs, scales); `k` must
    then be a multiple of 256."""
    if x.ndim != 2 or x.dtype != torch.bfloat16:
        raise ValueError(
            f"quantize_fp8_activations expects 2-D bfloat16 activations, got "
            f"{x.dtype} {tuple(x.shape)}"
        )
    if not packed:
        return _ops["quantize"](x)
    if x.shape[1] % 256:
        raise ValueError(
            f"packed quantize_fp8_activations expects k % 256 == 0, got {x.shape[1]}"
        )
    return _ops["quantize_packed"](x)


def prequantized_fp8_matmul(
    x_q: torch.Tensor,
    x_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
) -> torch.Tensor:
    """Contracts pre-quantized `uint8[m, k]` rows, or their `bfloat16[m, k // 2]`
    byte pairs from `quantize_fp8_activations(packed=True)`, with `(k, n)` FP8
    weights."""
    packed = x_q.dtype == torch.bfloat16
    if x_q.ndim != 2 or not (packed or x_q.dtype == torch.uint8):
        raise ValueError(
            f"prequantized_fp8_matmul expects 2-D uint8 or packed bfloat16 x_q, "
            f"got {x_q.dtype} {tuple(x_q.shape)}"
        )
    k = x_q.shape[1] * 2 if packed else x_q.shape[1]
    if (
        x_scale.ndim != 2
        or x_scale.dtype != torch.float32
        or x_scale.shape[0] != x_q.shape[0]
        or x_scale.shape[1] != 1
    ):
        raise ValueError(
            f"prequantized_fp8_matmul expects float32 x_scale of shape "
            f"({x_q.shape[0]}, 1), got {x_scale.dtype} {tuple(x_scale.shape)}"
        )
    if weight.ndim != 2 or k != weight.shape[0]:
        raise ValueError(
            f"prequantized_fp8_matmul expects 2-D weight with shape[0] == "
            f"the activations' k ({k}), got {tuple(weight.shape)}"
        )
    return _ops["matmul_packed" if packed else "matmul"](
        x_q, x_scale, weight, weight_scale
    )
