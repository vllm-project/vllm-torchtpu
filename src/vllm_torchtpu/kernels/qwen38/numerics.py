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
"""Rounding-exact jnp primitives of the fast path: bf16 / fp8 casts, Gemma RMSNorm,
L2 norm, f32-accumulating matmul, the hyper-connection combine and NeoX RoPE."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from vllm_torchtpu.kernels.qwen38 import config as C
from vllm_torchtpu.kernels.qwen38.config import BF16, F32, FP8


def bf16(x: jax.Array) -> jax.Array:
    return x.astype(BF16)


def to_fp8(x: jax.Array) -> jax.Array:
    """e4m3 with unit scale, saturating: a plain cast turns |x| > FP8_MAX into NaN.
    Calibrated k_scale / v_scale (real FP8 KV checkpoints) are not plumbed yet."""
    return jnp.clip(x, -C.FP8_MAX, C.FP8_MAX).astype(FP8)


def gemma_rms(x: jax.Array, w: jax.Array) -> jax.Array:
    """y = x * rsqrt(mean x^2 + eps) * (1 + w), fp32, over the last dim."""
    xf = x.astype(F32)
    return (
        xf
        * jax.lax.rsqrt(jnp.mean(xf * xf, -1, keepdims=True) + C.EPS)
        * (1.0 + w.astype(F32))
    )


def l2n(x: jax.Array) -> jax.Array:
    xf = x.astype(F32)
    return bf16(xf * jax.lax.rsqrt(jnp.sum(xf * xf, -1, keepdims=True) + 1e-6))


def mm(x: jax.Array, w: jax.Array) -> jax.Array:
    return jnp.dot(x, w, preferred_element_type=F32)


def hc_combine(x: jax.Array, out: jax.Array, inj: jax.Array) -> jax.Array:
    t = x.shape[0]
    alpha = 2.0 * jax.nn.sigmoid(inj.astype(F32) / C.S)  # [T, S]
    xs = (
        x.reshape(t, C.S, C.H).astype(F32)
        + out.astype(F32)[:, None, :] * alpha[:, :, None]
    )
    return bf16(xs).reshape(t, C.HS)


def rope(x: jax.Array, pos: jax.Array) -> jax.Array:
    """x [T, ..., D] (D >= 64), pos [T] int32."""
    inv = 1.0 / (C.ROPE_THETA ** (jnp.arange(0, C.ROT, 2, dtype=F32) / C.ROT))
    ang = pos.astype(F32)[:, None] * inv[None, :]
    cos, sin = bf16(jnp.cos(ang)).astype(F32), bf16(jnp.sin(ang)).astype(F32)
    shape = (x.shape[0],) + (1,) * (x.ndim - 2) + (C.ROT // 2,)
    cos, sin = cos.reshape(shape), sin.reshape(shape)
    xf = x.astype(F32)
    x1, x2 = xf[..., : C.ROT // 2], xf[..., C.ROT // 2 : C.ROT]
    out = jnp.concatenate(
        [x1 * cos - x2 * sin, x2 * cos + x1 * sin, xf[..., C.ROT :]], -1
    )
    return out.astype(x.dtype)
