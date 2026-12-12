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
"""`rope_qkv_rows` fills RPA v3's inputs block by block with the bits XLA's
rotation (`rope_in_graph._rotate_neox_full_fp32`) and `prepare_inputs` give."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.ragged_paged_attention.v3 import kernel as K
from vllm_torchtpu.kernels.ragged_paged_attention.v3 import rope_inputs

D = rope_inputs.HEAD_DIM


def _rotate(x, cos, sin):
    """`_rotate_neox_full_fp32` on x [tokens, heads, D]."""
    xf = x.astype(jnp.float32)
    cos2 = jnp.concatenate([cos, cos], -1).astype(jnp.float32)[:, None, :]
    sin2 = jnp.concatenate([-sin, sin], -1).astype(jnp.float32)[:, None, :]
    swapped = jnp.concatenate([xf[..., D // 2 :], xf[..., : D // 2]], -1)
    return (xf * cos2 + swapped * sin2).astype(x.dtype)


@jax.jit
def _reference(qkv, cos_sin):
    num_q_heads = qkv.shape[1] // D - 2
    n = qkv.shape[0]
    cos, sin = cos_sin[:, : D // 2], cos_sin[:, D // 2 :]
    q = _rotate(qkv[:, : num_q_heads * D].reshape(n, num_q_heads, D), cos, sin)
    k = _rotate(qkv[:, num_q_heads * D : -D].reshape(n, 1, D), cos, sin)
    v = qkv[:, -D:].reshape(n, 1, D)
    return K.prepare_inputs(q, k, v, fuse_non_tiling_axis_swap=False)


@pytest.mark.tpu_test
@pytest.mark.parametrize("num_q_heads, num_blocks", [(12, 4), (12, 1), (4, 2)])
def test_rope_qkv_rows_is_bitexact(num_q_heads, num_blocks):
    if jax.default_backend() != "tpu":
        pytest.skip("Requires TPU backend.")
    rng = np.random.default_rng(num_q_heads * 10 + num_blocks)
    rows = 1024
    num_tokens = rows * num_blocks
    qkv = jnp.asarray(
        2 * rng.standard_normal((num_tokens, (num_q_heads + 2) * D), np.float32),
        jnp.bfloat16,
    )
    angles = rng.integers(0, 8192, (num_tokens, 1)) / (
        1e4 ** (np.arange(D // 2) / (D // 2))
    )
    cos_sin = jnp.asarray(
        1.4 * np.concatenate([np.cos(angles), np.sin(angles)], -1), jnp.bfloat16
    )

    @jax.jit
    def run(qkv, cos_sin):
        bufs = None
        for i in range(num_blocks):
            bufs = rope_inputs.rope_qkv_rows(
                qkv[i * rows : (i + 1) * rows],
                cos_sin[i * rows : (i + 1) * rows],
                *(bufs or ()),
                block=i,
                num_tokens=num_tokens,
            )
        return bufs

    q, kv = run(qkv, cos_sin)
    want_q, want_kv = _reference(qkv, cos_sin)
    assert q.shape == want_q.shape and kv.shape == want_kv.shape
    np.testing.assert_array_equal(
        jax.lax.bitcast_convert_type(q, jnp.uint16),
        jax.lax.bitcast_convert_type(want_q, jnp.uint16),
    )
    np.testing.assert_array_equal(
        jax.lax.bitcast_convert_type(kv, jnp.uint16),
        jax.lax.bitcast_convert_type(want_kv, jnp.uint16),
    )


@pytest.mark.parametrize(
    "rows, num_q_heads, num_kv_heads, head_dim, want",
    [
        (2048, 12, 1, 128, True),
        (512, 4, 1, 128, True),
        (256, 12, 1, 128, False),  # under one row block
        (2048, 12, 2, 128, False),  # q packs per kv head, kv_heads leads
        (2048, 11, 1, 128, False),  # bf16 q heads go in pairs
        (2048, 12, 1, 64, False),
    ],
)
def test_supports(rows, num_q_heads, num_kv_heads, head_dim, want):
    assert rope_inputs.supports(rows, num_q_heads, num_kv_heads, head_dim) is want
