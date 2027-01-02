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
"""Hy4-Flash Engram kernels against the model's per-op PyTorch math."""

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from tests.utils.cost_estimates import kernel_cost_estimates
from tests.utils.interpret import v6e_off_tpu
from vllm_torchtpu.models.hy_v4_flash.kernels import engram


@pytest.fixture(autouse=True)
def _v6e_off_tpu():
    """Off a TPU, the kernels' `row_spec` asks `pltpu.get_tpu_info()` for a
    v6e's tiling."""
    with v6e_off_tpu():
        yield


HC, DIM, HEADS, HEAD_DIM, TOKENS = 4, 256, 2, 96, 40
EPS = float(np.finfo(np.float32).eps)
NORM_EPS = 1e-6
# Stack sizes and the layer's entries: 18 is in the partial second tile of
# a bf16 row stack of 21 (16 rows a tile).
LAYERS, LOOKUP_AT, BIAS_AT = 21, 18, 2
OUT_AT, KEY_AT, QUERY_AT, SCALE_AT, GAMMA_AT = 18, 1, 0, 2, 3


def _interpret():
    """The Pallas interpreter off a TPU (called in tests, not at import)."""
    return jax.default_backend() != "tpu"


def _bf16(x):
    return np.asarray(x, np.float32).astype(ml_dtypes.bfloat16).astype(np.float32)


def _rms(x, eps=EPS):
    x = np.asarray(x, np.float64)
    return x / np.sqrt((x**2).mean(-1, keepdims=True) + eps)


def _stack(rng, value, layers, at):
    """`value` as entry `at` of a stack of `layers` random copies."""
    stack = _bf16(rng.uniform(-2.0, 2.0, (layers, *value.shape)))
    stack[at] = value
    return jnp.asarray(stack, jnp.bfloat16)


def _reference_project(rows, lookup_norm, weight, bias):
    rows = rows.reshape(TOKENS, HEADS, HEAD_DIM)
    rows = _bf16(_rms(rows) * lookup_norm).reshape(TOKENS, -1)
    return _bf16(rows.astype(np.float64) @ weight + bias)


def _reference_update(
    hidden, out, post, out_norm, proj, live, key_w, query_w, scale_w, gamma
):
    """`HCLayer.add`, then `FlashEngram.forward` after its all-reduce."""
    streams = hidden.reshape(TOKENS, HC, DIM)
    out = _bf16(_rms(out, NORM_EPS) * out_norm)
    streams = _bf16(post[:, :, None] * out[:, None, :] + streams)
    proj = proj.reshape(TOKENS, HC + 1, DIM)
    key = _bf16(_rms(proj[:, :HC]) * key_w)
    query = _bf16(_rms(streams) * query_w)
    dot = _bf16(_bf16(key * query).sum(-1))
    dot = _bf16(dot * DIM**-0.5)
    magnitude = _bf16(np.sqrt(np.maximum(np.abs(dot), 1e-6)))
    gate = _bf16(1.0 / (1.0 + np.exp(-np.sign(dot) * magnitude)))
    signal = gamma * _rms(proj[:, HC])
    update = _bf16((gate[..., None] + scale_w) * signal[:, None, :])
    return _bf16(streams + update * live[:, :, None]).reshape(TOKENS, -1)


def test_engram_project_matches_reference():
    rng = np.random.default_rng(0)
    rows = _bf16(rng.standard_normal((TOKENS, HEADS * HEAD_DIM)))
    lookup_norm = _bf16(rng.uniform(0.5, 1.5, (HEADS, HEAD_DIM)))
    weight = _bf16(rng.standard_normal((HEADS * HEAD_DIM, (HC + 1) * DIM)) * 0.1)
    bias = _bf16(rng.standard_normal((HC + 1) * DIM) * 0.1)

    got = engram.engram_project(
        jnp.asarray(rows, jnp.bfloat16),
        _stack(rng, lookup_norm.reshape(-1), LAYERS, LOOKUP_AT),
        jnp.asarray(weight, jnp.bfloat16),
        _stack(rng, bias.reshape(HC + 1, DIM), 3, BIAS_AT),
        jnp.asarray([LOOKUP_AT, BIAS_AT], jnp.int32),
        head_dim=HEAD_DIM,
        eps=EPS,
        block_tokens=16,
        interpret=_interpret(),
    )
    want = _reference_project(rows, lookup_norm, weight, bias)
    # The matmul sums in another order: one bf16 step apart at most.
    np.testing.assert_allclose(
        np.asarray(got, np.float32), want, rtol=1 / 128, atol=1e-2
    )


@pytest.mark.parametrize("live_all", [True, False], ids=["live", "partly_live"])
def test_engram_update_matches_reference(live_all):
    rng = np.random.default_rng(1)
    hidden = _bf16(rng.standard_normal((TOKENS, HC * DIM)))
    out = _bf16(rng.standard_normal((TOKENS, DIM)) * 3)
    post = rng.uniform(0.0, 2.0, (TOKENS, HC)).astype(np.float32)
    out_norm = _bf16(rng.uniform(0.5, 1.5, DIM))
    proj = _bf16(rng.standard_normal((TOKENS, (HC + 1) * DIM)))
    live = np.ones((TOKENS, 1), np.float32)
    if not live_all:
        live[::3] = 0.0
    key_w, query_w = (_bf16(rng.uniform(0.5, 1.5, (HC, DIM))) for _ in range(2))
    scale_w = _bf16(rng.standard_normal((HC, DIM)) * 0.1)
    gamma = _bf16(rng.uniform(0.5, 1.5, DIM))

    bf16 = jnp.bfloat16
    got = engram.engram_update(
        jnp.asarray(hidden, bf16),
        jnp.asarray(out, bf16),
        jnp.asarray(post),
        _stack(rng, out_norm, LAYERS, OUT_AT),
        jnp.asarray(proj, bf16),
        jnp.asarray(live, bf16),
        _stack(rng, key_w, 3, KEY_AT),
        _stack(rng, query_w, 3, QUERY_AT),
        _stack(rng, scale_w, 3, SCALE_AT),
        _stack(rng, gamma, 5, GAMMA_AT),
        jnp.asarray([OUT_AT, KEY_AT, QUERY_AT, SCALE_AT, GAMMA_AT], jnp.int32),
        eps=EPS,
        out_norm_eps=NORM_EPS,
        block_tokens=16,
        interpret=_interpret(),
    )
    want = _reference_update(
        hidden, out, post, out_norm, proj, live, key_w, query_w, scale_w, gamma
    )
    got = np.asarray(got, np.float32)
    # Sums rounded the other way move a gate by a bf16 step.
    np.testing.assert_allclose(got, want, rtol=2 / 128, atol=2e-2)
    if not live_all:
        # Tokens without buckets only get the previous block's output.
        dead = want.reshape(TOKENS, HC, DIM)[::3]
        np.testing.assert_array_equal(got.reshape(TOKENS, HC, DIM)[::3], dead)


@pytest.mark.tpu_test
def test_engram_estimates_the_projection_and_the_update():
    bf16, width, out_width = jnp.bfloat16, HEADS * HEAD_DIM, (HC + 1) * DIM
    got = kernel_cost_estimates(
        lambda *a: engram.engram_project(*a, head_dim=HEAD_DIM, eps=EPS),
        jnp.zeros((TOKENS, width), bf16),
        jnp.zeros((LAYERS, width), bf16),
        jnp.zeros((width, out_width), bf16),
        jnp.zeros((3, HC + 1, DIM), bf16),
        jnp.zeros((2,), jnp.int32),
    )["hy4_flash_engram_project"]
    assert got["flops"] == 2 * TOKENS * width * out_width
    assert got["transcendentals"] == TOKENS * HEADS
    # Rows, weight and output; the lookup norm's tile (the chip's sublane
    # tiling of rows) and one bias entry.
    tile = pltpu.get_tpu_info().get_sublane_tiling(bf16)
    assert (
        got["bytes_accessed"]
        == 8
        + 2 * (TOKENS * width + width * out_width + TOKENS * out_width + tile * width)
        + 2 * out_width
    )

    stack = jnp.zeros((LAYERS, HC, DIM), bf16)
    got = kernel_cost_estimates(
        lambda *a: engram.engram_update(*a, eps=EPS, out_norm_eps=NORM_EPS),
        jnp.zeros((TOKENS, HC * DIM), bf16),
        jnp.zeros((TOKENS, DIM), bf16),
        jnp.zeros((TOKENS, HC), jnp.float32),
        jnp.zeros((LAYERS, DIM), bf16),
        jnp.zeros((TOKENS, out_width), bf16),
        jnp.zeros((TOKENS,), bf16),
        stack,
        stack,
        stack,
        jnp.zeros((LAYERS, DIM), bf16),
        jnp.zeros((5,), jnp.int32),
    )["hy4_flash_engram_update"]
    assert got["flops"] == 12 * TOKENS * HC * DIM
    assert got["transcendentals"] == TOKENS * (4 * HC + 2)
    # The streams in and out, out, post, proj and live; the gamma and out
    # norm tiles; the layer's three [hc, d] entries.
    streams = 2 * TOKENS * (2 * HC * DIM + DIM + out_width + 1) + 4 * TOKENS * HC
    weights = 2 * 2 * tile * DIM + 3 * 2 * HC * DIM
    assert got["bytes_accessed"] == 20 + streams + weights
