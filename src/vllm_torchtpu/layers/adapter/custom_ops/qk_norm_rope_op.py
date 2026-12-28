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
"""Torch op for kernels/qk_norm_rope.py (TPU_QK_NORM_ROPE_MAX_ROWS).

The op takes every step; inside it, the jax function picks the Pallas call or
the XLA math from the step's static row count, so the traced torch graph is
the same for every token bucket.
"""

from typing import Any

import jax
import torch
from torch.tpu import pallas

from vllm_torchtpu.kernels.qk_norm_rope import qk_norm_rope

# One op per configuration, built outside torch.compile tracing.
_ops: dict[tuple, Any] = {}


def build_qk_norm_rope_op(
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rotary_dim: int,
    eps: float,
    max_rows: int,
) -> Any:
    """Builds (once per key) the op `(qkv [T, N], q_w [D] f32, k_w [D] f32,
    cos_sin [T, rotary_dim]) -> (q [T, H*D], k [T, Hkv*D], gate [T, H*D])`.
    Call at module init."""
    key = (num_heads, num_kv_heads, head_dim, rotary_dim, float(eps), max_rows)
    if key in _ops:
        return _ops[key]

    def _qk_norm_rope(
        qkv: jax.Array, q_w: jax.Array, k_w: jax.Array, cos_sin: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        return qk_norm_rope(
            qkv,
            q_w,
            k_w,
            cos_sin,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            rotary_dim=rotary_dim,
            eps=eps,
            max_rows=max_rows,
        )

    op = pallas.jax_op(f"pallas::qk_norm_rope_{len(_ops)}", _qk_norm_rope)

    def _fake(
        qkv: torch.Tensor, q_w: torch.Tensor, k_w: torch.Tensor, cos_sin: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        del q_w, k_w, cos_sin
        t = qkv.shape[0]
        return (
            qkv.new_empty((t, num_heads * head_dim)),
            qkv.new_empty((t, num_kv_heads * head_dim)),
            qkv.new_empty((t, num_heads * head_dim)),
        )

    op.register_fake(_fake)
    _ops[key] = op
    return op
