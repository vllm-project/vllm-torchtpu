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
"""

from typing import Any

import jax
import jax.numpy as jnp
import torch
from torch.tpu import pallas

from vllm_torchtpu.kernels import rmsnorm_fp8 as _rmsnorm_fp8
from vllm_torchtpu.kernels.quantized_matmul.util import (
    quantize_tensor,
    xla_prequantized_matmul,
    xla_quantized_matmul,
)


def _quantize_fp8_activations_jax(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """`[m, k]` bf16 -> (`[m, k]` FP8 bits as uint8, `[m, 1]` f32 row scales).

    Returned as uint8 because torch collectives support uint8 rather than FP8.
    """
    x_q, x_scale = quantize_tensor(x, jnp.float8_e4m3fn)
    return jax.lax.bitcast_convert_type(x_q, jnp.uint8), x_scale


def _prequantized_fp8_matmul_jax(
    x_q: jax.Array, x_scale: jax.Array, w_q: jax.Array, w_scale: jax.Array
) -> jax.Array:
    x_q_fp8 = jax.lax.bitcast_convert_type(x_q, jnp.float8_e4m3fn)
    return xla_prequantized_matmul(
        x_q_fp8, x_scale, w_q, w_scale, out_dtype=jnp.bfloat16
    )


def _fused_rmsnorm_fp8_linear_jax(
    x: jax.Array,
    gamma: jax.Array,
    w_q: jax.Array,
    w_s: jax.Array,
    eps: float = 1e-6,
    w8a16_max_rows: int = 0,
) -> jax.Array:
    return _rmsnorm_fp8.fused_rmsnorm_fp8_linear(
        x, gamma, w_q, w_s, eps=eps, w8a16_max_rows=w8a16_max_rows
    )


def _fused_rmsnorm_fp8_dual_linear_jax(
    x: jax.Array,
    gamma: jax.Array,
    w1_q: jax.Array,
    w1_s: jax.Array,
    w2_q: jax.Array,
    w2_s: jax.Array,
    eps: float = 1e-6,
    w8a16_max_rows: int = 0,
) -> tuple[jax.Array, jax.Array]:
    return _rmsnorm_fp8.fused_rmsnorm_fp8_dual_linear(
        x, gamma, w1_q, w1_s, w2_q, w2_s, eps=eps, w8a16_max_rows=w8a16_max_rows
    )


def _fused_add_rmsnorm_fp8_linear_jax(
    x: jax.Array,
    residual: jax.Array,
    gamma: jax.Array,
    w_q: jax.Array,
    w_s: jax.Array,
    eps: float = 1e-6,
    w8a16_max_rows: int = 0,
) -> tuple[jax.Array, jax.Array]:
    return _rmsnorm_fp8.fused_add_rmsnorm_fp8_linear(
        x, residual, gamma, w_q, w_s, eps=eps, w8a16_max_rows=w8a16_max_rows
    )


def _fused_add_rmsnorm_fp8_dual_linear_jax(
    x: jax.Array,
    residual: jax.Array,
    gamma: jax.Array,
    w1_q: jax.Array,
    w1_s: jax.Array,
    w2_q: jax.Array,
    w2_s: jax.Array,
    eps: float = 1e-6,
    w8a16_max_rows: int = 0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    return _rmsnorm_fp8.fused_add_rmsnorm_fp8_dual_linear(
        x,
        residual,
        gamma,
        w1_q,
        w1_s,
        w2_q,
        w2_s,
        eps=eps,
        w8a16_max_rows=w8a16_max_rows,
    )


def _fused_rmsnorm_bf16_and_fp8_quant_jax(
    x: jax.Array,
    gamma: jax.Array,
    eps: float = 1e-6,
    w8a16_max_rows: int = 0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    return _rmsnorm_fp8.fused_rmsnorm_bf16_and_fp8_quant(
        x, gamma, eps=eps, w8a16_max_rows=w8a16_max_rows
    )


def _prequantized_or_w8a16_fp8_matmul_jax(
    x_bf16: jax.Array,
    x_q_u8: jax.Array,
    x_s: jax.Array,
    w_q: jax.Array,
    w_s: jax.Array,
    w8a16_max_rows: int = 0,
) -> jax.Array:
    return _rmsnorm_fp8.prequantized_or_w8a16_fp8_matmul(
        x_bf16, x_q_u8, x_s, w_q, w_s, w8a16_max_rows=w8a16_max_rows
    )


def _fused_add_rmsnorm_bf16_and_fp8_quant_jax(
    x: jax.Array,
    residual: jax.Array,
    gamma: jax.Array,
    eps: float = 1e-6,
    w8a16_max_rows: int = 0,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    return _rmsnorm_fp8.fused_add_rmsnorm_bf16_and_fp8_quant(
        x, residual, gamma, eps=eps, w8a16_max_rows=w8a16_max_rows
    )


def _fused_fp8_gated_mlp_jax(
    x: jax.Array,
    w13_q: jax.Array,
    w13_s: jax.Array,
    w2_q: jax.Array,
    w2_s: jax.Array,
    w8a16_max_rows: int = 0,
) -> jax.Array:
    return _rmsnorm_fp8.fused_fp8_gated_mlp(
        x, w13_q, w13_s, w2_q, w2_s, w8a16_max_rows=w8a16_max_rows
    )


def _fused_prequantized_fp8_gated_mlp_jax(
    x_bf16: jax.Array,
    x_q_u8: jax.Array,
    x_s: jax.Array,
    w13_q: jax.Array,
    w13_s: jax.Array,
    w2_q: jax.Array,
    w2_s: jax.Array,
    w8a16_max_rows: int = 0,
) -> jax.Array:
    return _rmsnorm_fp8.fused_prequantized_fp8_gated_mlp(
        x_bf16,
        x_q_u8,
        x_s,
        w13_q,
        w13_s,
        w2_q,
        w2_s,
        w8a16_max_rows=w8a16_max_rows,
    )


def _fused_add_rmsnorm_fp8_gated_mlp_jax(
    x: jax.Array,
    residual: jax.Array,
    gamma: jax.Array,
    w13_q: jax.Array,
    w13_s: jax.Array,
    w2_q: jax.Array,
    w2_s: jax.Array,
    eps: float = 1e-6,
    w8a16_max_rows: int = 0,
) -> tuple[jax.Array, jax.Array]:
    return _rmsnorm_fp8.fused_add_rmsnorm_fp8_gated_mlp(
        x,
        residual,
        gamma,
        w13_q,
        w13_s,
        w2_q,
        w2_s,
        eps=eps,
        w8a16_max_rows=w8a16_max_rows,
    )


def _mla_batched_token_major_dot_jax(
    x: jax.Array,
    w: jax.Array,
) -> jax.Array:
    """Token-major `[T, H, D] @ [H, D, K] -> [T, H, K]` via single `dot_general`."""
    w_cast = w.astype(x.dtype) if w.dtype != x.dtype else w
    if jax.default_backend() != "tpu" and x.dtype == jnp.bfloat16:
        out = jax.lax.dot_general(
            x.astype(jnp.float32),
            w_cast.astype(jnp.float32),
            dimension_numbers=(((2,), (1,)), ((1,), (0,))),
            preferred_element_type=jnp.float32,
        )
    else:
        out = jax.lax.dot_general(
            x,
            w_cast,
            dimension_numbers=(((2,), (1,)), ((1,), (0,))),
            preferred_element_type=jnp.float32,
        )
    return jnp.transpose(out, (1, 0, 2)).astype(x.dtype)


def _mla_batched_token_major_dot_scaled_jax(
    x: jax.Array,
    w: jax.Array,
    w_scale: jax.Array,
) -> jax.Array:
    w_cast = w.astype(x.dtype) if w.dtype != x.dtype else w
    if jax.default_backend() != "tpu" and x.dtype == jnp.bfloat16:
        out = jax.lax.dot_general(
            x.astype(jnp.float32),
            w_cast.astype(jnp.float32),
            dimension_numbers=(((2,), (1,)), ((1,), (0,))),
            preferred_element_type=jnp.float32,
        )
    else:
        out = jax.lax.dot_general(
            x,
            w_cast,
            dimension_numbers=(((2,), (1,)), ((1,), (0,))),
            preferred_element_type=jnp.float32,
        )
    out = jnp.transpose(out, (1, 0, 2))
    out = out * jnp.transpose(w_scale, (1, 0, 2)).astype(jnp.float32)
    return out.astype(x.dtype)


def _mla_w_uv_and_o_proj_jax(
    outputs_3d: jax.Array,
    w_uv: jax.Array,
    o_w_q: jax.Array,
    o_w_s: jax.Array,
    w8a16_max_rows: int = 0,
) -> jax.Array:
    """Fuse MLA `W_UV` BMM (`[T, H, K] @ [H, K, V]`) + reshape + FP8 `o_proj`."""
    attn_out = _mla_batched_token_major_dot_jax(outputs_3d, w_uv)
    attn_flat = attn_out.reshape(outputs_3d.shape[0], -1)
    use_w8a16 = 0 < attn_flat.shape[0] <= w8a16_max_rows
    return xla_quantized_matmul(
        attn_flat, o_w_q, o_w_s, quantize_activation=not use_w8a16
    )


def _mla_w_uv_and_o_proj_scaled_jax(
    outputs_3d: jax.Array,
    w_uv: jax.Array,
    w_uv_scale: jax.Array,
    o_w_q: jax.Array,
    o_w_s: jax.Array,
    w8a16_max_rows: int = 0,
) -> jax.Array:
    attn_out = _mla_batched_token_major_dot_scaled_jax(outputs_3d, w_uv, w_uv_scale)
    attn_flat = attn_out.reshape(outputs_3d.shape[0], -1)
    use_w8a16 = 0 < attn_flat.shape[0] <= w8a16_max_rows
    return xla_quantized_matmul(
        attn_flat, o_w_q, o_w_s, quantize_activation=not use_w8a16
    )


def _fused_sparse_q_split_jax(
    q_flat: jax.Array,
    c: jax.Array,
    s: jax.Array,
    w_uk_t: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Fused Pallas `q_b` -> `(ql_nope [T, H, lkv], q_pe [T, H, rope])`."""
    from vllm_torchtpu.kernels.mla.sparse.fused_q import (
        LANES,
        can_use_fused_sparse_q_split,
        fused_sparse_q_split,
    )

    t = q_flat.shape[0]
    h_total, nope, lkv = w_uk_t.shape
    head_in = q_flat.shape[1] // h_total
    rope = head_in - nope
    if (
        jax.default_backend() == "tpu"
        and q_flat.dtype == jnp.bfloat16
        and w_uk_t.dtype == jnp.bfloat16
        and can_use_fused_sparse_q_split(t, h_total, nope, rope, lkv)
    ):
        pad = ((0, 0), (0, LANES - rope))
        return fused_sparse_q_split(
            q_flat, jnp.pad(c, pad), jnp.pad(s, pad), w_uk_t, interpret=False
        )

    # Pure JAX reference fallback for non-TPU backends or unaligned token counts.
    q3 = q_flat.reshape(t, h_total, head_in)
    q_nope = q3[..., :nope]
    q_pe = q3[..., nope:]
    ql_nope = _mla_batched_token_major_dot_jax(q_nope, w_uk_t)
    even = (jnp.arange(rope) % 2) == 0
    q_pe_swap = jnp.where(even, jnp.roll(q_pe, -1, axis=-1), jnp.roll(q_pe, 1, axis=-1))
    q_pe_rot = (
        q_pe.astype(jnp.float32) * c.astype(jnp.float32)[:, None, :]
        + q_pe_swap.astype(jnp.float32) * s.astype(jnp.float32)[:, None, :]
    ).astype(q_flat.dtype)
    return ql_nope, q_pe_rot


# The ops, built once by `register_fp8_linear_ops` outside torch.compile tracing.
_ops: dict[str, Any] = {}


def is_registered() -> bool:
    """Whether `register_fp8_linear_ops` has registered the custom-op bridges."""
    return bool(_ops)


def register_fp8_linear_ops() -> None:
    """Builds and caches the FP8 activation-quantization, norm-quant, and MLA ops.

    Call at layer/model init or weight post-processing, before any compiled forward.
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

    rmsnorm_linear_op = pallas.jax_op(
        "pallas::fused_rmsnorm_fp8_linear", _fused_rmsnorm_fp8_linear_jax
    )

    def _fake_rmsnorm_linear(
        x: torch.Tensor,
        gamma: torch.Tensor,
        w_q: torch.Tensor,
        w_s: torch.Tensor,
        eps: float = 1e-6,
        w8a16_max_rows: int = 0,
    ) -> torch.Tensor:
        del gamma, w_s, eps, w8a16_max_rows
        return x.new_empty((x.shape[0], w_q.shape[-1]), dtype=x.dtype)

    rmsnorm_linear_op.register_fake(_fake_rmsnorm_linear)

    rmsnorm_dual_linear_op = pallas.jax_op(
        "pallas::fused_rmsnorm_fp8_dual_linear", _fused_rmsnorm_fp8_dual_linear_jax
    )

    def _fake_rmsnorm_dual_linear(
        x: torch.Tensor,
        gamma: torch.Tensor,
        w1_q: torch.Tensor,
        w1_s: torch.Tensor,
        w2_q: torch.Tensor,
        w2_s: torch.Tensor,
        eps: float = 1e-6,
        w8a16_max_rows: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del gamma, w1_s, w2_s, eps, w8a16_max_rows
        return (
            x.new_empty((x.shape[0], w1_q.shape[-1]), dtype=x.dtype),
            x.new_empty((x.shape[0], w2_q.shape[-1]), dtype=x.dtype),
        )

    rmsnorm_dual_linear_op.register_fake(_fake_rmsnorm_dual_linear)

    add_rmsnorm_linear_op = pallas.jax_op(
        "pallas::fused_add_rmsnorm_fp8_linear", _fused_add_rmsnorm_fp8_linear_jax
    )

    def _fake_add_rmsnorm_linear(
        x: torch.Tensor,
        residual: torch.Tensor,
        gamma: torch.Tensor,
        w_q: torch.Tensor,
        w_s: torch.Tensor,
        eps: float = 1e-6,
        w8a16_max_rows: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del residual, gamma, w_s, eps, w8a16_max_rows
        return (
            x.new_empty((x.shape[0], w_q.shape[-1]), dtype=x.dtype),
            torch.empty_like(x),
        )

    add_rmsnorm_linear_op.register_fake(_fake_add_rmsnorm_linear)

    add_rmsnorm_dual_linear_op = pallas.jax_op(
        "pallas::fused_add_rmsnorm_fp8_dual_linear",
        _fused_add_rmsnorm_fp8_dual_linear_jax,
    )

    def _fake_add_rmsnorm_dual_linear(
        x: torch.Tensor,
        residual: torch.Tensor,
        gamma: torch.Tensor,
        w1_q: torch.Tensor,
        w1_s: torch.Tensor,
        w2_q: torch.Tensor,
        w2_s: torch.Tensor,
        eps: float = 1e-6,
        w8a16_max_rows: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        del residual, gamma, w1_s, w2_s, eps, w8a16_max_rows
        return (
            x.new_empty((x.shape[0], w1_q.shape[-1]), dtype=x.dtype),
            x.new_empty((x.shape[0], w2_q.shape[-1]), dtype=x.dtype),
            torch.empty_like(x),
        )

    add_rmsnorm_dual_linear_op.register_fake(_fake_add_rmsnorm_dual_linear)

    rmsnorm_bf16_fp8_op = pallas.jax_op(
        "pallas::fused_rmsnorm_bf16_and_fp8_quant",
        _fused_rmsnorm_bf16_and_fp8_quant_jax,
    )

    def _fake_rmsnorm_bf16_fp8(
        x: torch.Tensor,
        gamma: torch.Tensor,
        eps: float = 1e-6,
        w8a16_max_rows: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        del gamma, eps, w8a16_max_rows
        return (
            torch.empty_like(x),
            x.new_empty(x.shape, dtype=torch.uint8),
            x.new_empty((x.shape[0], 1), dtype=torch.float32),
        )

    rmsnorm_bf16_fp8_op.register_fake(_fake_rmsnorm_bf16_fp8)

    prequant_or_w8a16_op = pallas.jax_op(
        "pallas::prequantized_or_w8a16_fp8_matmul",
        _prequantized_or_w8a16_fp8_matmul_jax,
    )

    def _fake_prequant_or_w8a16(
        x_bf16: torch.Tensor,
        x_q_u8: torch.Tensor,
        x_s: torch.Tensor,
        w_q: torch.Tensor,
        w_s: torch.Tensor,
        w8a16_max_rows: int = 0,
    ) -> torch.Tensor:
        del x_q_u8, x_s, w_s, w8a16_max_rows
        return x_bf16.new_empty((x_bf16.shape[0], w_q.shape[-1]), dtype=x_bf16.dtype)

    prequant_or_w8a16_op.register_fake(_fake_prequant_or_w8a16)

    fused_sparse_q_split_op = pallas.jax_op(
        "pallas::fused_sparse_q_split",
        _fused_sparse_q_split_jax,
    )

    def _fake_fused_sparse_q_split(
        q_flat: torch.Tensor,
        c: torch.Tensor,
        s: torch.Tensor,
        w_uk_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del s
        num_tokens = q_flat.shape[0]
        num_heads = w_uk_t.shape[0]
        lkv = w_uk_t.shape[2]
        rope = c.shape[-1]
        return (
            q_flat.new_empty((num_tokens, num_heads, lkv), dtype=q_flat.dtype),
            q_flat.new_empty((num_tokens, num_heads, rope), dtype=q_flat.dtype),
        )

    fused_sparse_q_split_op.register_fake(_fake_fused_sparse_q_split)

    add_rmsnorm_bf16_fp8_op = pallas.jax_op(
        "pallas::fused_add_rmsnorm_bf16_and_fp8_quant",
        _fused_add_rmsnorm_bf16_and_fp8_quant_jax,
    )

    def _fake_add_rmsnorm_bf16_fp8(
        x: torch.Tensor,
        residual: torch.Tensor,
        gamma: torch.Tensor,
        eps: float = 1e-6,
        w8a16_max_rows: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        del residual, gamma, eps, w8a16_max_rows
        return (
            torch.empty_like(x),
            x.new_empty(x.shape, dtype=torch.uint8),
            x.new_empty((x.shape[0], 1), dtype=torch.float32),
            torch.empty_like(x),
        )

    add_rmsnorm_bf16_fp8_op.register_fake(_fake_add_rmsnorm_bf16_fp8)

    gated_mlp_op = pallas.jax_op(
        "pallas::fused_fp8_gated_mlp", _fused_fp8_gated_mlp_jax
    )

    def _fake_gated_mlp(
        x: torch.Tensor,
        w13_q: torch.Tensor,
        w13_s: torch.Tensor,
        w2_q: torch.Tensor,
        w2_s: torch.Tensor,
        w8a16_max_rows: int = 0,
    ) -> torch.Tensor:
        del w13_q, w13_s, w2_s, w8a16_max_rows
        return x.new_empty((x.shape[0], w2_q.shape[-1]), dtype=x.dtype)

    gated_mlp_op.register_fake(_fake_gated_mlp)

    prequant_gated_mlp_op = pallas.jax_op(
        "pallas::fused_prequantized_fp8_gated_mlp",
        _fused_prequantized_fp8_gated_mlp_jax,
    )

    def _fake_prequant_gated_mlp(
        x_bf16: torch.Tensor,
        x_q_u8: torch.Tensor,
        x_s: torch.Tensor,
        w13_q: torch.Tensor,
        w13_s: torch.Tensor,
        w2_q: torch.Tensor,
        w2_s: torch.Tensor,
        w8a16_max_rows: int = 0,
    ) -> torch.Tensor:
        del x_q_u8, x_s, w13_q, w13_s, w2_s, w8a16_max_rows
        return x_bf16.new_empty((x_bf16.shape[0], w2_q.shape[-1]), dtype=x_bf16.dtype)

    prequant_gated_mlp_op.register_fake(_fake_prequant_gated_mlp)

    add_rmsnorm_gated_mlp_op = pallas.jax_op(
        "pallas::fused_add_rmsnorm_fp8_gated_mlp",
        _fused_add_rmsnorm_fp8_gated_mlp_jax,
    )

    def _fake_add_rmsnorm_gated_mlp(
        x: torch.Tensor,
        residual: torch.Tensor,
        gamma: torch.Tensor,
        w13_q: torch.Tensor,
        w13_s: torch.Tensor,
        w2_q: torch.Tensor,
        w2_s: torch.Tensor,
        eps: float = 1e-6,
        w8a16_max_rows: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del residual, gamma, w13_q, w13_s, w2_s, eps, w8a16_max_rows
        return (
            x.new_empty((x.shape[0], w2_q.shape[-1]), dtype=x.dtype),
            torch.empty_like(x),
        )

    add_rmsnorm_gated_mlp_op.register_fake(_fake_add_rmsnorm_gated_mlp)

    mla_dot_op = pallas.jax_op(
        "pallas::mla_token_major_bmm", _mla_batched_token_major_dot_jax
    )

    def _fake_mla_dot(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return x.new_empty((x.shape[0], x.shape[1], w.shape[-1]), dtype=x.dtype)

    mla_dot_op.register_fake(_fake_mla_dot)

    mla_dot_scaled_op = pallas.jax_op(
        "pallas::mla_token_major_bmm_scaled", _mla_batched_token_major_dot_scaled_jax
    )

    def _fake_mla_dot_scaled(
        x: torch.Tensor, w: torch.Tensor, w_scale: torch.Tensor
    ) -> torch.Tensor:
        del w_scale
        return x.new_empty((x.shape[0], x.shape[1], w.shape[-1]), dtype=x.dtype)

    mla_dot_scaled_op.register_fake(_fake_mla_dot_scaled)

    mla_w_uv_o_proj_op = pallas.jax_op(
        "pallas::mla_w_uv_and_o_proj", _mla_w_uv_and_o_proj_jax
    )

    def _fake_mla_w_uv_o_proj(
        outputs_3d: torch.Tensor,
        w_uv: torch.Tensor,
        o_w_q: torch.Tensor,
        o_w_s: torch.Tensor,
        w8a16_max_rows: int = 0,
    ) -> torch.Tensor:
        del w_uv, o_w_s, w8a16_max_rows
        return outputs_3d.new_empty(
            (outputs_3d.shape[0], o_w_q.shape[-1]), dtype=outputs_3d.dtype
        )

    mla_w_uv_o_proj_op.register_fake(_fake_mla_w_uv_o_proj)

    mla_w_uv_o_proj_scaled_op = pallas.jax_op(
        "pallas::mla_w_uv_and_o_proj_scaled", _mla_w_uv_and_o_proj_scaled_jax
    )

    def _fake_mla_w_uv_o_proj_scaled(
        outputs_3d: torch.Tensor,
        w_uv: torch.Tensor,
        w_uv_scale: torch.Tensor,
        o_w_q: torch.Tensor,
        o_w_s: torch.Tensor,
        w8a16_max_rows: int = 0,
    ) -> torch.Tensor:
        del w_uv, w_uv_scale, o_w_s, w8a16_max_rows
        return outputs_3d.new_empty(
            (outputs_3d.shape[0], o_w_q.shape[-1]), dtype=outputs_3d.dtype
        )

    mla_w_uv_o_proj_scaled_op.register_fake(_fake_mla_w_uv_o_proj_scaled)

    _ops.update(
        quantize=quantize_op,
        matmul=matmul_op,
        rmsnorm_linear=rmsnorm_linear_op,
        rmsnorm_dual_linear=rmsnorm_dual_linear_op,
        add_rmsnorm_linear=add_rmsnorm_linear_op,
        add_rmsnorm_dual_linear=add_rmsnorm_dual_linear_op,
        rmsnorm_bf16_fp8=rmsnorm_bf16_fp8_op,
        prequant_or_w8a16=prequant_or_w8a16_op,
        fused_sparse_q_split=fused_sparse_q_split_op,
        add_rmsnorm_bf16_fp8=add_rmsnorm_bf16_fp8_op,
        gated_mlp=gated_mlp_op,
        prequant_gated_mlp=prequant_gated_mlp_op,
        add_rmsnorm_gated_mlp=add_rmsnorm_gated_mlp_op,
        mla_dot=mla_dot_op,
        mla_dot_scaled=mla_dot_scaled_op,
        mla_w_uv_o_proj=mla_w_uv_o_proj_op,
        mla_w_uv_o_proj_scaled=mla_w_uv_o_proj_scaled_op,
    )


def quantize_fp8_activations(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantizes `[m, k]` bf16 activations to (`[m, k]` uint8, `[m, 1]` f32 scales)."""
    if x.ndim != 2 or x.dtype != torch.bfloat16:
        raise ValueError(
            f"quantize_fp8_activations expects 2-D bfloat16 activations, got "
            f"{x.dtype} {tuple(x.shape)}"
        )
    return _ops["quantize"](x)


def prequantized_fp8_matmul(
    x_q: torch.Tensor,
    x_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
) -> torch.Tensor:
    """Contracts pre-quantized `uint8[m, k]` rows with `(k, n)` FP8 weights."""
    if x_q.ndim != 2 or x_q.dtype != torch.uint8:
        raise ValueError(
            f"prequantized_fp8_matmul expects 2-D uint8 x_q, got "
            f"{x_q.dtype} {tuple(x_q.shape)}"
        )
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
    if weight.ndim != 2 or x_q.shape[1] != weight.shape[0]:
        raise ValueError(
            f"prequantized_fp8_matmul expects 2-D weight with shape[0] == "
            f"x_q.shape[1] ({x_q.shape[1]}), got {tuple(weight.shape)}"
        )
    return _ops["matmul"](x_q, x_scale, weight, weight_scale)


def fused_rmsnorm_fp8_linear(
    x: torch.Tensor,
    gamma: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    eps: float = 1e-6,
    w8a16_max_rows: int = 0,
) -> torch.Tensor:
    return _ops["rmsnorm_linear"](x, gamma, weight, weight_scale, eps, w8a16_max_rows)


def fused_rmsnorm_fp8_dual_linear(
    x: torch.Tensor,
    gamma: torch.Tensor,
    weight1: torch.Tensor,
    weight1_scale: torch.Tensor,
    weight2: torch.Tensor,
    weight2_scale: torch.Tensor,
    eps: float = 1e-6,
    w8a16_max_rows: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _ops["rmsnorm_dual_linear"](
        x, gamma, weight1, weight1_scale, weight2, weight2_scale, eps, w8a16_max_rows
    )


def fused_add_rmsnorm_fp8_linear(
    x: torch.Tensor,
    residual: torch.Tensor,
    gamma: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    eps: float = 1e-6,
    w8a16_max_rows: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _ops["add_rmsnorm_linear"](
        x, residual, gamma, weight, weight_scale, eps, w8a16_max_rows
    )


def fused_add_rmsnorm_fp8_dual_linear(
    x: torch.Tensor,
    residual: torch.Tensor,
    gamma: torch.Tensor,
    weight1: torch.Tensor,
    weight1_scale: torch.Tensor,
    weight2: torch.Tensor,
    weight2_scale: torch.Tensor,
    eps: float = 1e-6,
    w8a16_max_rows: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _ops["add_rmsnorm_dual_linear"](
        x,
        residual,
        gamma,
        weight1,
        weight1_scale,
        weight2,
        weight2_scale,
        eps,
        w8a16_max_rows,
    )


def fused_rmsnorm_bf16_and_fp8_quant(
    x: torch.Tensor,
    gamma: torch.Tensor,
    eps: float = 1e-6,
    w8a16_max_rows: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _ops["rmsnorm_bf16_fp8"](x, gamma, eps, w8a16_max_rows)


def prequantized_or_w8a16_fp8_matmul(
    x_bf16: torch.Tensor,
    x_q: torch.Tensor,
    x_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    w8a16_max_rows: int = 0,
) -> torch.Tensor:
    return _ops["prequant_or_w8a16"](
        x_bf16, x_q, x_scale, weight, weight_scale, w8a16_max_rows
    )


def fused_sparse_q_split(
    q_flat: torch.Tensor,
    c: torch.Tensor,
    s: torch.Tensor,
    w_uk_t: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused `q_b` -> `(ql_nope [T, H, lkv], q_pe [T, H, rope])`."""
    return _ops["fused_sparse_q_split"](q_flat, c, s, w_uk_t)


def fused_add_rmsnorm_bf16_and_fp8_quant(
    x: torch.Tensor,
    residual: torch.Tensor,
    gamma: torch.Tensor,
    eps: float = 1e-6,
    w8a16_max_rows: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _ops["add_rmsnorm_bf16_fp8"](x, residual, gamma, eps, w8a16_max_rows)


def fused_fp8_gated_mlp(
    x: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    w8a16_max_rows: int = 0,
) -> torch.Tensor:
    return _ops["gated_mlp"](x, w13, w13_scale, w2, w2_scale, w8a16_max_rows)


def fused_prequantized_fp8_gated_mlp(
    x_bf16: torch.Tensor,
    x_q: torch.Tensor,
    x_scale: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    w8a16_max_rows: int = 0,
) -> torch.Tensor:
    return _ops["prequant_gated_mlp"](
        x_bf16, x_q, x_scale, w13, w13_scale, w2, w2_scale, w8a16_max_rows
    )


def fused_add_rmsnorm_fp8_gated_mlp(
    x: torch.Tensor,
    residual: torch.Tensor,
    gamma: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    eps: float = 1e-6,
    w8a16_max_rows: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _ops["add_rmsnorm_gated_mlp"](
        x, residual, gamma, w13, w13_scale, w2, w2_scale, eps, w8a16_max_rows
    )


def mla_token_major_bmm(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """`[T, H, D] @ [H, D, K] -> [T, H, K]` via single JAX `dot_general`."""
    if weight_scale is not None:
        return _ops["mla_dot_scaled"](x, weight, weight_scale)
    return _ops["mla_dot"](x, weight)


def mla_w_uv_and_o_proj(
    outputs_3d: torch.Tensor,
    w_uv: torch.Tensor,
    w_uv_scale: torch.Tensor | None,
    o_w_q: torch.Tensor,
    o_w_s: torch.Tensor,
    w8a16_max_rows: int = 0,
) -> torch.Tensor:
    """Fuse MLA `W_UV` BMM + reshape + per-channel FP8 `o_proj` contraction."""
    if w_uv_scale is not None:
        return _ops["mla_w_uv_o_proj_scaled"](
            outputs_3d, w_uv, w_uv_scale, o_w_q, o_w_s, w8a16_max_rows
        )
    return _ops["mla_w_uv_o_proj"](outputs_3d, w_uv, o_w_q, o_w_s, w8a16_max_rows)
