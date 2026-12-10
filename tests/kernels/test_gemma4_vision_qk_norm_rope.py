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
"""Correctness of the fused Gemma-4 vision Q/K norm + RoPE kernel.

The golden is ``qk_norm_rope.reference``: unfused XLA with HF's structure
(per-head RMSNorm, split into RoPE chunks, rotate_half, concat, then the
``[batch, heads, seq, head_dim]`` transpose).
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.gemma4_vision import qk_norm_rope as lib

pytestmark = pytest.mark.tpu_test

NUM_HEADS = 16
HEAD_DIM = 72
# Gemma-4 vision encoder batch in serving: 8 images x 2520 patches.
SERVING_SHAPE = (8, 2520)


def _inputs(batch: int, seq: int, seed: int = 0):
    keys = jax.random.split(jax.random.PRNGKey(seed), 3)
    x = jax.random.normal(keys[0], (batch, seq, NUM_HEADS * HEAD_DIM), jnp.bfloat16)
    angle = jax.random.uniform(keys[1], (batch, seq, HEAD_DIM), jnp.float32, 0.0, 6.3)
    cos = jnp.cos(angle).astype(jnp.bfloat16)
    sin = jnp.sin(angle).astype(jnp.bfloat16)
    scale = (1.0 + 0.1 * jax.random.normal(keys[2], (HEAD_DIM,))).astype(jnp.float32)
    return x, cos, sin, scale


def _run_both(x, cos, sin, scale):
    kwargs = dict(num_heads=NUM_HEADS, head_dim=HEAD_DIM)
    got = lib.qk_norm_rope(
        x,
        lib.tile_cos_sin(cos, NUM_HEADS),
        lib.tile_cos_sin(sin, NUM_HEADS),
        scale,
        **kwargs,
    )
    want = jax.jit(functools.partial(lib.reference, **kwargs))(x, cos, sin, scale)
    return np.asarray(got, np.float32), np.asarray(want, np.float32)


@pytest.mark.parametrize(
    ("batch", "seq"), [(1, 8), (2, 256), (1, 1000), (3, 520), SERVING_SHAPE]
)
def test_matches_reference(batch, seq):
    got, want = _run_both(*_inputs(batch, seq))
    assert got.shape == (batch, NUM_HEADS, seq, HEAD_DIM)
    # Both compute in float32 and round once to bf16; allow one bf16 ulp of
    # rounding difference from a different summation order.
    np.testing.assert_allclose(got, want, rtol=2**-7, atol=2**-7)


def test_rotation_direction_is_hf_rotate_half():
    # cos = 0, sin = 1 isolates rotate_half: out = rotate_half(norm(x)).
    x, cos, _, scale = _inputs(1, 16)
    zeros = jnp.zeros_like(cos)
    ones = jnp.ones_like(cos)
    got, want = _run_both(x, zeros, ones, scale)
    np.testing.assert_allclose(got, want, rtol=2**-7, atol=2**-7)


def test_rejects_untiled_cos_sin():
    x, cos, sin, scale = _inputs(1, 16)
    with pytest.raises(ValueError, match="tile_cos_sin"):
        lib.qk_norm_rope(x, cos, sin, scale, num_heads=NUM_HEADS, head_dim=HEAD_DIM)


@pytest.mark.parametrize(("batch", "seq"), [(2, 200), SERVING_SHAPE])
def test_pad_seq_to_appends_zero_rows(batch, seq):
    x, cos, sin, scale = _inputs(batch, seq)
    kwargs = dict(num_heads=NUM_HEADS, head_dim=HEAD_DIM)
    got = lib.qk_norm_rope(
        x,
        lib.tile_cos_sin(cos, NUM_HEADS),
        lib.tile_cos_sin(sin, NUM_HEADS),
        scale,
        pad_seq_to=128,
        **kwargs,
    )
    seq_pad = (seq + 127) // 128 * 128
    assert got.shape == (batch, NUM_HEADS, seq_pad, HEAD_DIM)
    got = np.asarray(got, np.float32)
    want = np.asarray(lib.reference(x, cos, sin, scale, **kwargs), np.float32)
    np.testing.assert_allclose(got[:, :, :seq], want, rtol=2**-7, atol=2**-7)
    assert not np.any(got[:, :, seq:])
