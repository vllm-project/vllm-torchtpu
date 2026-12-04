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
"""Where `fp8_dot` leaves XLA's dot_general for the Pallas kernels.

Host-only: the gate is shape, dtype, generation and environment, none of
which needs a chip; the tiled kernel's grid is also run once by the Pallas
interpreter. What the kernel computes is checked on v6e against the
XLA dot (benchmarks/dsv41_tpu7x/results/v6e/single_host/linfix_*.out, and
fp8_tile/ for the tiled kernel).
"""

import jax
import jax.numpy as jnp
import pytest

from vllm_torchtpu.kernels.quantized_matmul import util

FP8 = jnp.float8_e4m3fn


def _operands(rows=64, k=5120, n=4608, x_dtype=FP8, w_dtype=FP8):
    # The gate reads only shape and dtype; no need to allocate the weights.
    return (
        jax.ShapeDtypeStruct((rows, k), x_dtype),
        jax.ShapeDtypeStruct((k, n), w_dtype),
    )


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
    # Unchanged by the tiled path: these fit the single block.
    assert util.fp8_dot_plan(*_operands(rows=rows, k=k, n=n)) == ("single", n)


# The two DeepSeek-V4.1 linears past the single-block bound (Launch 5 trace:
# the main-module [6144, 25600] projection, twice per step, and the DSpark
# [15360, 5120] one) and the block_n the tiled kernel picks for them.
_TILED = {
    (6144, 25600): {64: 1280, 192: 1280, 384: 1280, 768: 1280},
    (15360, 5120): {64: 512, 192: 512, 384: 512, 768: 512},
}


@pytest.mark.parametrize("rows", [64, 192, 384, 768])
@pytest.mark.parametrize("k,n", list(_TILED))
def test_large_engine_shapes_take_the_tiled_kernel(generation, rows, k, n):
    generation(6)
    x_q, w_q = _operands(rows=rows, k=k, n=n)
    assert k * n > util.FP8_PALLAS_DOT_MAX_OPERAND_BYTES
    assert util.fp8_dot_uses_pallas(x_q, w_q)
    kind, block_n = util.fp8_dot_plan(x_q, w_q)
    assert (kind, block_n) == ("tiled", _TILED[(k, n)][rows])
    assert n % block_n == 0 and block_n % 128 == 0
    assert k * block_n <= util.FP8_PALLAS_DOT_TILED_MAX_W_BLOCK_BYTES
    footprint = 2 * (rows * k + k * block_n + 4 * rows * block_n)
    assert footprint <= util.FP8_PALLAS_DOT_TILED_MAX_VMEM_BYTES
    assert footprint < util.FP8_PALLAS_DOT_VMEM_LIMIT_BYTES


@pytest.mark.parametrize("k,n", list(_TILED))
def test_large_shapes_keep_xla_on_generation_seven_and_with_the_switch_off(
    generation, monkeypatch, k, n
):
    for other in (7, 8, None):
        generation(other)
        assert util.fp8_dot_plan(*_operands(rows=192, k=k, n=n)) is None
    generation(6)
    monkeypatch.setenv(util.FP8_PALLAS_DOT_ENV, "0")
    assert util.fp8_dot_plan(*_operands(rows=192, k=k, n=n)) is None


def test_single_block_bound_is_inclusive_and_the_tiled_kernel_takes_over(generation):
    generation(6)
    k, n = 4096, 15360
    # 64 * 4096 + 4096 * 15360 + 4 * 64 * 15360 == 64 MiB exactly.
    assert 64 * k + k * n + 4 * 64 * n == util.FP8_PALLAS_DOT_MAX_OPERAND_BYTES
    assert util.fp8_dot_plan(*_operands(rows=64, k=k, n=n)) == ("single", n)
    # Eight more rows: past the bound, so 1920-column blocks (15 lane blocks,
    # the widest divisor of 120 whose 4096-row slice is at most 8 MiB).
    assert util.fp8_dot_plan(*_operands(rows=72, k=k, n=n)) == ("tiled", 1920)


def test_tiled_block_n_is_the_widest_lane_divisor_that_fits(generation):
    generation(6)
    # 8 MiB weight slice: 1024 columns at k = 8192 exactly.
    assert util._fp8_dot_tiled_block_n(8, 8192, 16384) == 1024
    # n = 3 * 128 * 61: the only lane divisors are 128, 384, 7808, ...
    assert util._fp8_dot_tiled_block_n(8, 16384, 3 * 128 * 61) == 384
    # The VMEM bound, not the weight bound, limits wide activations.
    assert util._fp8_dot_tiled_block_n(1024, 15360, 5120) == 256


@pytest.mark.parametrize(
    "rows,k,n",
    [
        (4096, 15360, 5120),  # activation alone past the VMEM bound
        (8, 131072, 1024),  # one 128-column weight slice is 16 MiB
    ],
)
def test_shapes_no_tile_fits_keep_xla(generation, rows, k, n):
    generation(6)
    assert util.fp8_dot_plan(*_operands(rows=rows, k=k, n=n)) is None


def test_tiled_kernel_matches_the_dot_in_interpret_mode(generation, monkeypatch):
    """The grid and block specs, run by the Pallas interpreter on the host.

    The bounds are shrunk so a small shape takes the tiled kernel with
    several output blocks; the values must match the f32 dot exactly (small
    integers, so every partial sum is exact).
    """
    from jax.experimental import pallas as pl

    generation(6)
    monkeypatch.setattr(util, "FP8_PALLAS_DOT_MAX_OPERAND_BYTES", 1)
    monkeypatch.setattr(util, "FP8_PALLAS_DOT_TILED_MAX_W_BLOCK_BYTES", 256 * 128)
    real = pl.pallas_call
    calls = []

    def interpret(*args, **kwargs):
        calls.append(kwargs)
        kwargs.pop("compiler_params", None)
        return real(*args, interpret=True, **kwargs)

    monkeypatch.setattr(pl, "pallas_call", interpret)
    rows, k, n = 16, 256, 512
    x = (jnp.arange(rows * k, dtype=jnp.float32).reshape(rows, k) % 7) - 3
    w = (jnp.arange(k * n, dtype=jnp.float32).reshape(k, n) % 5) - 2
    x_q, w_q = x.astype(FP8), w.astype(FP8)
    assert util.fp8_dot_plan(x_q, w_q) == ("tiled", 128)
    got = util.fp8_dot(x_q, w_q)
    assert calls and calls[0]["grid"] == (4,)
    assert got.dtype == jnp.float32 and got.shape == (rows, n)
    want = x_q.astype(jnp.float32) @ w_q.astype(jnp.float32)
    assert jnp.array_equal(got, want)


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
