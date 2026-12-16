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
"""`e4m3_dot.split_dot_streamed`: the split dot of a weight too wide to stage
whole in VMEM (a TPU_MINIMAX_M3_DCP_GROUP_KV_PROJ qkv_proj, 2688 columns at
TP8 / DCP8), streamed in column blocks, equals the whole-weight kernel bit for
bit (CPU, interpret mode)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.models.minimax_m3.kernels import e4m3_dot


@pytest.mark.parametrize(
    "n,want", [(2688, 896), (1536, 768), (1024, 512), (1920, 640), (128, None)]
)
def test_stream_cols(n, want):
    assert e4m3_dot.stream_cols(n) == want


@pytest.mark.parametrize(
    "rows,n,want",
    [(64, 2688, True), (96, 2688, True), (1024, 2688, False), (64, 128, False)],
)
def test_split_dot_streamed_applies(rows, n, want):
    assert e4m3_dot.split_dot_streamed_applies(rows, 6144, n) is want


def test_split_dot_streamed_matches_whole_weight(monkeypatch):
    rows, k, n = 64, 256, 1408 + 1280
    rng = np.random.default_rng(3)
    x = jnp.asarray(rng.standard_normal((rows, k)) * 3, jnp.bfloat16)
    s = jnp.asarray(2.0 ** rng.integers(-2, 3, (rows, 1)), jnp.float32)
    w = jnp.asarray(rng.standard_normal((k, n)) * 0.5, jnp.float8_e4m3fn)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    whole = pl.pallas_call(
        e4m3_dot._kernel,
        in_specs=[vmem] * 3,
        out_specs=vmem,
        out_shape=jax.ShapeDtypeStruct((2 * rows, n), jnp.float32),
        interpret=True,
    )(x, s.reshape(rows), w)
    real_call = pl.pallas_call
    monkeypatch.setattr(
        e4m3_dot.pl,
        "pallas_call",
        lambda *a, **kw: real_call(*a, **{**kw, "interpret": True}),
    )
    got = e4m3_dot.split_dot_streamed(x, s, w)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(whole))
