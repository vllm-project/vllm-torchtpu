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
"""Where `fp8_dot` leaves XLA's dot_general for the single-block kernel.

Host-only: the gate is shape, dtype, generation and environment, none of
which needs a chip. What the kernel computes is checked on v6e against the
XLA dot (benchmarks/dsv41_tpu7x/results/v6e/single_host/linfix_*.out).
"""

import jax.numpy as jnp
import pytest

from vllm_torchtpu.kernels.quantized_matmul import util

FP8 = jnp.float8_e4m3fn


def _operands(rows=64, k=5120, n=4608, x_dtype=FP8, w_dtype=FP8):
    return jnp.zeros((rows, k), x_dtype), jnp.zeros((k, n), w_dtype)


@pytest.fixture
def generation(monkeypatch):
    def set_generation(value):
        monkeypatch.setattr(util, "_tpu_generation", lambda: value)

    monkeypatch.delenv(util.FP8_PALLAS_DOT_ENV, raising=False)
    return set_generation


def test_kernel_is_used_below_generation_seven_only(generation):
    generation(6)
    assert util.fp8_dot_uses_pallas(*_operands())
    for other in (7, 8, None):
        generation(other)
        assert not util.fp8_dot_uses_pallas(*_operands())


def test_env_switch_turns_the_kernel_off(generation, monkeypatch):
    generation(6)
    monkeypatch.setenv(util.FP8_PALLAS_DOT_ENV, "0")
    assert not util.fp8_dot_uses_pallas(*_operands())
    monkeypatch.setenv(util.FP8_PALLAS_DOT_ENV, "1")
    assert util.fp8_dot_uses_pallas(*_operands())


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(rows=13),  # not a whole number of 8 rows
        dict(k=5000),  # contraction axis not whole lane blocks
        dict(n=1000),  # output axis not whole lane blocks
        dict(k=16384, n=8192),  # operands past the VMEM bound
        dict(x_dtype=jnp.bfloat16),  # W8A16
        dict(x_dtype=jnp.int8, w_dtype=jnp.int8),  # W8A8 integer
    ],
)
def test_shapes_and_dtypes_outside_the_checked_set_keep_xla(generation, kwargs):
    generation(6)
    assert not util.fp8_dot_uses_pallas(*_operands(**kwargs))


@pytest.mark.parametrize("rows", [8, 16, 48, 64, 96, 192, 256, 384])
@pytest.mark.parametrize("k,n", [(5120, 4608), (2304, 5120), (5120, 1792)])
def test_engine_shapes_take_the_kernel(generation, rows, k, n):
    generation(6)
    assert util.fp8_dot_uses_pallas(*_operands(rows=rows, k=k, n=n))


def test_xla_path_is_the_plain_dot_general(generation):
    """Off the kernel, `fp8_dot` is the dot it replaced, value for value."""
    generation(7)
    x = jnp.arange(8 * 128, dtype=jnp.float32).reshape(8, 128) / 64
    w = jnp.arange(128 * 128, dtype=jnp.float32).reshape(128, 128) / 4096
    x_q, w_q = x.astype(FP8), w.astype(FP8)
    want = x_q.astype(jnp.float32) @ w_q.astype(jnp.float32)
    got = util.fp8_dot(x_q, w_q)
    assert got.dtype == jnp.float32
    assert jnp.allclose(got, want, rtol=1e-6)
