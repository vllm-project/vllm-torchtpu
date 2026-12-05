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
"""The fused FP8 query projection with RoPE and the fused output projection."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.deepseek_v4.rope import rope
from vllm_torchtpu.kernels.quantized_matmul.util import xla_quantized_matmul
from vllm_torchtpu.models.deepseek_v41.kernels import output_projection, projection_rope
from vllm_torchtpu.models.deepseek_v41.kernels.chip import is_tpu7x


def _query_inputs(tokens=288):
    return {
        "x": jax.ShapeDtypeStruct((tokens, 1280), jnp.bfloat16),
        "w": jax.ShapeDtypeStruct((1280, 32768), jnp.float8_e4m3fn),
        "scale": jax.ShapeDtypeStruct((32768,), jnp.float32),
        "pos": jax.ShapeDtypeStruct((tokens,), jnp.int32),
        "cache": jax.ShapeDtypeStruct((98816, 64), jnp.float32),
    }


@pytest.mark.parametrize(
    "field,shape,dtype",
    [
        (None, None, None),
        ("x", (240, 1280), jnp.bfloat16),
        ("x", (288, 1280), jnp.float32),
        ("w", (1280, 16384), jnp.float8_e4m3fn),
        ("w", (1280, 32768), jnp.bfloat16),
        ("scale", (1, 32768), jnp.float32),
        ("pos", (288,), jnp.int16),
        ("cache", (98304, 64), jnp.float32),
    ],
)
def test_query_projection_accepts_only_its_decode_shape(
    monkeypatch, field, shape, dtype
):
    monkeypatch.setattr(projection_rope, "is_tpu7x", lambda: True)
    inputs = _query_inputs()
    if field is not None:
        inputs[field] = jax.ShapeDtypeStruct(shape, dtype)
    assert projection_rope.is_supported(**inputs) is (field is None)
    monkeypatch.setattr(projection_rope, "is_tpu7x", lambda: False)
    assert not projection_rope.is_supported(**_query_inputs())


@pytest.mark.tpu_test
@pytest.mark.parametrize("case", ["random", "zero", "mixed_scales"])
def test_query_projection_is_bitwise_the_xla_chain(case):
    if not is_tpu7x():
        pytest.skip("The fused projection/RoPE specialization requires TPU v7")
    keys = jax.random.split(jax.random.PRNGKey(10037), 4)
    w = jax.random.normal(keys[0], (1280, 32768)).astype(jnp.float8_e4m3fn)
    scale = jax.random.uniform(keys[1], (32768,)) * 0.025 + 0.005
    frequencies = jnp.arange(98816, dtype=jnp.float32)[:, None] * jnp.exp(
        -jnp.arange(32, dtype=jnp.float32)[None, :] / 4
    )
    cache = jnp.concatenate([jnp.cos(frequencies), jnp.sin(frequencies)], axis=1)
    x = jax.random.normal(keys[2], (288, 1280)).astype(jnp.bfloat16)
    if case == "zero":
        x = jnp.zeros_like(x)
    elif case == "mixed_scales":
        x = x.at[:96].multiply(0.0001).at[96:192].multiply(100)
    pos = jax.random.randint(keys[3], (288,), 0, 98816, dtype=jnp.int32)
    pos = pos.at[:8].set(jnp.array([0, 0, 1, 98303, 98815, 42, 42, 98815]))

    @jax.jit
    def reference(x, w, scale, pos, cache):
        return rope(xla_quantized_matmul(x, w, scale).reshape(288, 64, 512), pos, cache)

    want = reference(x, w, scale, pos, cache)
    got = jax.jit(projection_rope.chain)(x, w, scale, pos, cache)
    np.testing.assert_array_equal(
        np.asarray(got).view(np.uint16), np.asarray(want).view(np.uint16)
    )


def _output_inputs(tokens):
    return (
        jax.ShapeDtypeStruct((tokens, 64, 512), jnp.bfloat16),
        jax.ShapeDtypeStruct((4096, 8192), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((8192,), jnp.float32),
        jax.ShapeDtypeStruct((8192, 5120), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((5120,), jnp.float32),
    )


@pytest.mark.parametrize(
    "tokens,supported", [(1, True), (320, True), (330, False), (416, True)]
)
def test_output_projection_envelope(monkeypatch, tokens, supported):
    monkeypatch.setattr(output_projection, "is_tpu7x", lambda: True)
    assert output_projection.is_supported(*_output_inputs(tokens)) is supported
    monkeypatch.setattr(output_projection, "is_tpu7x", lambda: False)
    assert not output_projection.is_supported(*_output_inputs(tokens))


@pytest.mark.parametrize(
    "total,count,tokens,rest",
    [
        (1, 0, 0, 1),
        (320, 0, 0, 320),
        (416, 1, 224, 192),
        (512, 2, 256, 0),
        (2048, 6, 320, 128),
    ],
)
def test_output_projection_token_tiles(total, count, tokens, rest):
    assert output_projection.token_tiles(total) == (count, tokens, rest)
    assert count * tokens + rest == total
    assert tokens <= output_projection.MAX_TILE and rest <= output_projection.MAX_TILE
    assert tokens % output_projection.QUANT_ROWS == 0


@pytest.mark.tpu_test
@pytest.mark.parametrize("tokens", [240, 288, 416, 2048])
def test_fused_output_projection_matches_the_two_projections(tokens):
    """``wo_b(wo_a(x))``: eight grouped FP8 projections, then one FP8 matmul."""
    if not is_tpu7x():
        pytest.skip("The fused output projection is qualified on TPU v7")
    keys = jax.random.split(jax.random.PRNGKey(4919), 5)
    wa = jax.random.normal(keys[0], (4096, 8192)).astype(jnp.float8_e4m3fn)
    wb = jax.random.normal(keys[1], (8192, 5120)).astype(jnp.float8_e4m3fn)
    sa = jax.random.uniform(keys[2], (8192,)) * 0.025 + 0.005
    sb = jax.random.uniform(keys[3], (5120,)) * 0.025 + 0.005
    x = jax.random.normal(keys[4], (tokens, 64, 512)).astype(jnp.bfloat16)

    @jax.jit
    def reference(x, wa, sa, wb, sb):
        groups = [
            xla_quantized_matmul(
                x[:, 8 * g : 8 * (g + 1)].reshape(tokens, 4096),
                wa[:, 1024 * g : 1024 * (g + 1)],
                sa[1024 * g : 1024 * (g + 1)],
            )
            for g in range(8)
        ]
        return xla_quantized_matmul(jnp.concatenate(groups, axis=1), wb, sb)

    want = np.asarray(reference(x, wa, sa, wb, sb), np.float32)
    got = np.asarray(
        output_projection.fused_output_projection(x, wa, sa, wb, sb), np.float32
    )
    assert got.shape == want.shape == (tokens, 5120) and np.isfinite(got).all()
    # Both quantize the activations to FP8 per row, with different scales, so
    # single values round to different FP8 steps: about 3% of the norm. A
    # wrong head group or column block is off by the whole norm.
    error = np.linalg.norm(got - want) / np.linalg.norm(want)
    assert error < 5e-2
