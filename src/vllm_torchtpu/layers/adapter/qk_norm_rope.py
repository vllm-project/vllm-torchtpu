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
"""The torch op of the fused q/k RMSNorm + RoPE kernel
(`kernels/fused_attn_proj/gqa/qk_norm_rope.py`)."""

import hashlib
from collections.abc import Callable

import jax
import torch
from torch.tpu import pallas

from vllm_torchtpu.kernels.fused_attn_proj.gqa import qk_norm_rope as kernel

QkNormRopeOp = Callable[..., tuple[torch.Tensor, ...]]

_OPS: dict[tuple, QkNormRopeOp] = {}


def build_qk_norm_rope_op(
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
    kv_dtype: torch.dtype | None = None,
) -> QkNormRopeOp:
    """`op(qkv, q_norm_w, k_norm_w, cos_sin) -> (q, k, gate)` for a gated
    attention layer's per-rank shapes, as `kernel.qk_norm_rope(..., gate=True)`
    documents; with `kv_dtype` (the KV cache's quantized dtype),
    `op(qkv, q_norm_w, k_norm_w, cos_sin, kv_scales) -> (q, k, v, gate)` with k
    and v quantized. Call it at model construction: a jax_op cannot be built
    while torch.compile traces. The op name derives from the shapes, so every
    rank registers the same one."""
    key = (num_q_heads, num_kv_heads, head_dim, eps, kv_dtype)
    if key in _OPS:
        return _OPS[key]
    jax_kv_dtype = None if kv_dtype is None else str(kv_dtype).removeprefix("torch.")

    def fn(
        qkv: jax.Array,
        q_norm_w: jax.Array,
        k_norm_w: jax.Array,
        cos_sin: jax.Array,
        kv_scales: jax.Array | None = None,
    ) -> tuple[jax.Array, ...]:
        return kernel.qk_norm_rope(
            qkv,
            q_norm_w,
            k_norm_w,
            cos_sin,
            kv_scales,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            gate=True,
            eps=eps,
            kv_dtype=jax_kv_dtype,
        )

    eps_tag = hashlib.sha256(repr(eps).encode()).hexdigest()[:8]
    name = (
        f"pallas::qk_norm_rope_h{num_q_heads}_kv{num_kv_heads}_d{head_dim}_eps{eps_tag}"
    )
    if jax_kv_dtype is not None:
        name += f"_{jax_kv_dtype}"
    op = pallas.jax_op(name, fn, mesh=None, input_partition_specs=None)

    def fake(qkv, q_norm_w, k_norm_w, cos_sin, kv_scales=None):
        # One cos/sin row per token. When a bucket compiles, the backend traces
        # again with the activations' token count a fresh symbol and the
        # rows' (gathered at concrete positions) a number: this check binds the
        # symbol to the number, as upstream's RoPE does by broadcasting cos/sin
        # against q. Left free, the symbol reaches a collective's buffer shape.
        torch._check(cos_sin.shape[0] == qkv.shape[0])
        num_tokens = qkv.shape[0]
        q = qkv.new_empty(num_tokens, num_q_heads, head_dim)
        gate = qkv.new_empty(num_tokens, num_q_heads * head_dim)
        if kv_dtype is None:
            return q, qkv.new_empty(num_tokens, num_kv_heads * head_dim), gate
        kv = [
            qkv.new_empty(num_tokens, num_kv_heads * head_dim, dtype=kv_dtype)
            for _ in range(2)
        ]
        return q, *kv, gate

    op.register_fake(fake)
    _OPS[key] = op
    return op
