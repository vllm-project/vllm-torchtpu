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
"""Tests of fp8_skinny, the FP8 matmul for at most 16 rows with the weight streamed
from HBM.

The reference is the float64 product of the same quantized operands: x_q and
x_scale from `util.quantize_tensor`, and the per-channel weight and scale. The
tolerance comes from the error of the XLA path (`util.xla_quantized_matmul`) on
the same inputs. XLA's fp8 x fp8 dot accumulates with less precision than
float32 and this kernel does not, so the kernel must be at most 10% less
accurate than XLA, and within 2**-7 of the reference.

Tests that run the kernel are marked `tpu_test`: the compiled Mosaic kernel runs
only on a TPU. `test_supports` and the input checks run before any kernel is
built, so they stay unmarked and run in the CPU lane.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.quantized_matmul import fp8_skinny, util

F8 = jnp.float8_e4m3fn
BF16 = jnp.bfloat16
F32 = jnp.float32
S = jax.ShapeDtypeStruct


def _x(m, k, real, seed=0):
    rng = np.random.default_rng(seed)
    gain = np.exp(rng.normal(0, 0.5, k)).astype(np.float32)
    gain[rng.choice(k, 8, replace=False)] *= 20.0
    x = rng.standard_normal((m, k), dtype=np.float32) * gain[None]
    x[real:] = 0.0
    return jnp.asarray(x, jnp.bfloat16)


def _w(k, n, seed=1):
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((k, n), dtype=np.float32) * 0.02
    ws = np.abs(w).max(axis=0) / 448.0
    wq = np.clip(w / ws[None], -448, 448)
    return jnp.asarray(wq, F8), jnp.asarray(ws, jnp.float32)


def _oracle(x, wq, ws):
    xq, xs = util.quantize_tensor(x, F8)
    a = np.asarray(xq).astype(np.float64)
    a = a * np.asarray(xs).astype(np.float64).reshape(-1, 1)
    b = np.asarray(wq).astype(np.float64) * np.asarray(ws).astype(np.float64)[None]
    return a @ b


def _row_err(y, ref):
    y = np.asarray(y).astype(np.float64)
    m = np.abs(ref).max(axis=1)
    d = np.abs(y - ref).max(axis=1)
    return float(np.where(m > 0, d / np.where(m > 0, m, 1), d).max())


# (m, real): m activation rows, of which the first `real` are random and the rest
# zero. m = 1 is a decode step with one token.
ROWS = [(16, 4), (16, 16), (8, 8), (1, 1)]

# (k, n, config, (m, real)). The row variants run on one TUNED shape per split:
# (2048, 16384) is an 'n' split and (6144, 2688) a 'k' split. The other cases run
# once each: the two other TUNED shapes at their table settings (config None),
# TUNED shapes at other tilings, and one shape outside the table that takes the
# default of `_pick_config`.
CASES = (
    [(2048, 16384, None, rows) for rows in ROWS]
    + [(6144, 2688, None, rows) for rows in ROWS]
    + [
        (k, n, config, (16, 16))
        for k, n, config in [
            (1024, 6144, None),
            (6144, 1536, None),
            (1024, 6144, ("n", 512, 2)),
            (6144, 1536, ("k", 768, 4)),
            (6144, 2688, ("n", 896, 3)),
            (512, 640, None),
        ]
    ]
)


@pytest.mark.tpu_test
@pytest.mark.parametrize("k,n,config,rows", CASES)
def test_matches_f64_of_quantized_operands(k, n, config, rows):
    m, real = rows
    x = _x(m, k, real)
    wq, ws = _w(k, n)

    def f(a, b, c):
        return fp8_skinny.fp8_skinny_matmul(a, b, c, config=config)

    y = jax.jit(f)(x, wq, ws)
    y_xla = jax.jit(util.xla_quantized_matmul)(x, wq, ws)
    assert y.shape == (m, n) and y.dtype == x.dtype
    y32 = np.asarray(y, np.float32)
    assert np.isfinite(y32).all()
    assert np.all(y32[real:] == 0), "pad rows must stay exactly zero"

    # On tpu7x, at three TUNED shapes and 1 to 16 rows, the kernel measured
    # 2.2e-3 to 3.7e-3 from the float64 reference and XLA 6.6e-3 to 1.1e-2
    # (about equal at 1 row). The 2**-7 bound catches a bf16 accumulation,
    # which the bound relative to XLA is too loose to catch.
    ref = _oracle(x, wq, ws)
    err_k, err_x = _row_err(y, ref), _row_err(y_xla, ref)
    assert err_k <= 1.1 * err_x + 2.0**-14, (err_k, err_x)
    assert err_k <= 2.0**-7, err_k
    diff = _row_err(y, np.asarray(y_xla, np.float64))
    assert diff <= 0.025, diff


@pytest.mark.tpu_test
@pytest.mark.parametrize("config", [("n", 512, 2), ("k", 256, 3)])
def test_quantize_bit_identical_to_quantize_tensor(config):
    """Through W = I the output is bf16(x_q * x_scale): the in-kernel quantize must
    equal util.quantize_tensor bit for bit. Quantization is per row, so each edge
    case is one row: an outlier, an all-negative row, a tiny row and a zero row."""
    k = 1024
    x = np.asarray(_x(16, k, 16), np.float32)
    x[0, 5] = 3.0e4
    x[1] = -np.abs(x[1])
    x[2] *= 1e-30
    x[3] = 0.0
    x = jnp.asarray(x, jnp.bfloat16)
    eye = jnp.asarray(np.eye(k, dtype=np.float32), F8)
    ones = jnp.ones((k,), jnp.float32)
    y = jax.jit(lambda a: fp8_skinny.fp8_skinny_matmul(a, eye, ones, config=config))(x)
    xq, xs = util.quantize_tensor(x, F8)
    ref = (xq.astype(jnp.float32) * xs.reshape(-1, 1)).astype(jnp.bfloat16)
    np.testing.assert_array_equal(
        np.asarray(y, np.float32), np.asarray(ref, np.float32)
    )


def _set_device_kind(monkeypatch, kind):
    """Makes `_on_tuned_generation` see `kind` as the local device kind."""
    monkeypatch.setattr(fp8_skinny, "local_device_kind", lambda: kind)
    fp8_skinny._on_tuned_generation.cache_clear()


def test_supports(monkeypatch):
    _set_device_kind(monkeypatch, "TPU7x")
    wq, ws = S((1024, 6144), F8), S((6144,), F32)
    x = S((16, 1024), BF16)
    assert fp8_skinny.supports(x, wq, ws)
    assert not fp8_skinny.supports(S((17, 1024), BF16), wq, ws)
    assert not fp8_skinny.supports(S((0, 1024), BF16), wq, ws)  # at least 1 row
    assert not fp8_skinny.supports(S((16, 2048), BF16), wq, ws)  # k mismatch
    assert not fp8_skinny.supports(S((16, 1024), F32), wq, ws)  # bf16 only
    assert not fp8_skinny.supports(S((16, 1024, 1), BF16), wq, ws)  # 2-D x only
    # correct, but untuned: stays on XLA
    assert not fp8_skinny.supports(
        S((16, 512), BF16), S((512, 640), F8), S((640,), F32)
    )
    # pad N at load first
    assert not fp8_skinny.supports(
        S((16, 6144), BF16), S((6144, 2624), F8), S((2624,), F32)
    )
    assert not fp8_skinny.supports(x, wq, S((1, 1, 1, 6144), F32))  # blockwise scale
    assert not fp8_skinny.supports(x, S((1024, 6144), BF16), ws)
    assert fp8_skinny.supports_weight(1024, 6144)
    assert not fp8_skinny.supports_weight(512, 640)
    assert fp8_skinny.padded_n(2624) == 2688 and fp8_skinny.padded_n(6144) == 6144
    _set_device_kind(monkeypatch, "TPU v6 lite")
    assert not fp8_skinny.supports(x, wq, ws)  # TUNED is measured on v7x only
    assert not fp8_skinny.supports_weight(1024, 6144)
    # The cached result must not reach later tests, which see the real device.
    fp8_skinny._on_tuned_generation.cache_clear()


# (x, weight, scale, part of the error message, keyword arguments): inputs outside
# the kernel's contract. Each one is refused before a kernel is built.
BAD_INPUTS = [
    (S((17, 1024), BF16), S((1024, 6144), F8), S((6144,), F32), "rows", {}),
    (S((0, 1024), BF16), S((1024, 6144), F8), S((6144,), F32), "rows", {}),
    (S((4, 1024), F32), S((1024, 6144), F8), S((6144,), F32), "bfloat16", {}),
    (S((4, 1024), BF16), S((1024, 6144), jnp.float8_e5m2), S((6144,), F32), "e4m3", {}),
    (S((4, 1024), BF16), S((1024, 6144), BF16), S((6144,), F32), "e4m3", {}),
    (S((4, 2048), BF16), S((1024, 6144), F8), S((6144,), F32), "k = 2048", {}),
    (S((4, 6144), BF16), S((6144, 2624), F8), S((2624,), F32), "multiple of 128", {}),
    # A block-wise scale with n values reshapes to [1, n] without an error.
    (S((4, 1024), BF16), S((1024, 6144), F8), S((8, 768), F32), "scale", {}),
    (S((4, 1024), BF16), S((1024, 6144), F8), S((1, 1, 1, 6144), F32), "scale", {}),
    (
        S((4, 1024), BF16),
        S((1024, 6144), F8),
        S((6144,), F32),
        "split must be 'n' or 'k'",
        {"config": ("N", 1024, 3)},
    ),
    (
        S((4, 1024), BF16),
        S((1024, 6144), F8),
        S((6144,), F32),
        "split must be 'n' or 'k'",
        {"config": ("x", 1024, 3)},
    ),
    (
        S((4, 1024), BF16),
        S((1024, 6144), F8),
        S((6144,), F32),
        "tile 0",
        {"config": ("n", 0, 3)},
    ),
    (
        S((4, 1024), BF16),
        S((1024, 6144), F8),
        S((6144,), F32),
        "tile -1024",
        {"config": ("n", -1024, 3)},
    ),
    # A tile that does not divide n = 6144, and one that is not a multiple of 128.
    (
        S((4, 1024), BF16),
        S((1024, 6144), F8),
        S((6144,), F32),
        "tile 1000",
        {"config": ("n", 1000, 3)},
    ),
    (
        S((4, 1024), BF16),
        S((1024, 6144), F8),
        S((6144,), F32),
        "tile 64",
        {"config": ("n", 64, 3)},
    ),
]


@pytest.mark.parametrize("x,w,s,match,kwargs", BAD_INPUTS)
def test_unsupported_inputs_raise(x, w, s, match, kwargs):
    with pytest.raises(ValueError, match=match):
        jax.eval_shape(
            lambda a, b, c: fp8_skinny.fp8_skinny_matmul(a, b, c, **kwargs), x, w, s
        )
