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
"""The quantized-matmul quantize helpers in both of their modes, for FP8 and
int8.

By default they keep main's arithmetic (divide by the scale); in the
reciprocal mode they multiply by its reciprocal, and quantize_array also
guards an all-zero row's scale and clips FP8 before the cast. quantize_block
reads the mode from RECIPROCAL_SCALE; the Pallas kernel and its
quantize_array take it as their `reciprocal_scale` argument. Both modes are
checked bit for bit against the formulas written out here, on rows that
include an all-zero row and values near the FP8 maximum. For int8,
quantize_block rounds to the nearest integer and quantize_array's cast
truncates, in both modes.

XLA compiles a division by a per-row scale as a multiply by the scale's
reciprocal, so on CPU the two forms of the division give the same bits; only
quantize_array's zero guard shows in them. Its FP8 clip changes no bit here:
each row's scale comes from the row's own abs max, as in the kernel, so no
value passes the FP8 maximum by more than a rounding. The traced program is
what a Pallas kernel lowers, so the tests also check that each mode traces its
own form there, that the kernel's jit traces each mode as its own program,
and that the kernel lowers for TPU in each mode. The kernel's numbers in each
mode are checked on TPU, in test_quantized_matmul_kernel.py.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.quantized_matmul import kernel, util
from vllm_torchtpu.kernels.quantized_matmul.tuned_block_sizes import TunedValue

pytestmark = pytest.mark.cpu_test

FP8 = jnp.float8_e4m3fn
INT8 = jnp.int8

# Each mode, for FP8 and for int8.
MODES = pytest.mark.parametrize(
    "reciprocal,dtype",
    [
        pytest.param(False, FP8, id="main"),
        pytest.param(True, FP8, id="reciprocal"),
        pytest.param(False, INT8, id="main-int8"),
        pytest.param(True, INT8, id="reciprocal-int8"),
    ],
)


@pytest.fixture
def mode(monkeypatch):
    def set_mode(reciprocal):
        monkeypatch.setattr(util, "RECIPROCAL_SCALE", reciprocal)

    return set_mode


def _rows(seed=0):
    """Random rows, an all-zero row, values at and past the FP8 maximum, and
    rows of FP8 rounding midpoints times the row's scale, where an IEEE
    division by the scale and a multiply by its reciprocal round to different
    FP8 values (XLA compiles both as the multiply; see the module docstring)."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((8, 256)).astype(np.float32) * 3.0
    x[1] = 0.0  # an all-zero row
    x[2, :4] = [447.9, -447.9, 1e-3, 3e3]  # near and far past the FP8 maximum
    codes = jnp.arange(1, 127, dtype=jnp.uint8)  # positive finite FP8 values
    values = np.asarray(codes.view(FP8).astype(jnp.float32))
    midpoints = (values[:-1] + values[1:]) / 2
    rows = []
    for r in range(56):
        scale = np.float32(1.0 + r / 97.0)
        row = np.zeros(256, np.float32)
        row[0] = np.float32(448.0) * scale  # the row's abs max: scale * 448
        row[1 : 1 + midpoints.size] = midpoints * scale
        rows.append(row)
    return jnp.asarray(np.concatenate([x, np.stack(rows)]))


def _bits(a):
    a = np.asarray(a)
    return a.view(f"u{a.dtype.itemsize}")


def _dtype_max(dtype):
    floating = jnp.issubdtype(dtype, jnp.floating)
    return float((jnp.finfo if floating else jnp.iinfo)(dtype).max)


# ---- quantize_array (per row, inside the quantized-matmul kernel) ----


def _array_main(x, x_abs_max, dtype):
    scale = jnp.transpose(x_abs_max / _dtype_max(dtype))
    return (x / scale).astype(dtype), scale.astype(jnp.float32)


def _array_reciprocal(x, x_abs_max, dtype):
    dtype_max = _dtype_max(dtype)
    scale = jnp.transpose(x_abs_max * (1.0 / dtype_max))
    scale = jnp.where(scale == 0, 1.0, scale)
    x_s = x * (jnp.float32(1.0) / scale)
    if jnp.issubdtype(dtype, jnp.floating):
        x_s = jnp.clip(x_s, -dtype_max, dtype_max)
    return x_s.astype(dtype), scale.astype(jnp.float32)


@MODES
def test_quantize_array_matches_its_mode(mode, reciprocal, dtype):
    # The argument decides, not the module flag, which is set the other way.
    mode(not reciprocal)
    x = _rows()
    x_abs_max = jnp.transpose(jnp.max(jnp.abs(x), axis=1, keepdims=True))
    want = (_array_reciprocal if reciprocal else _array_main)(x, x_abs_max, dtype)
    got = kernel.quantize_array(x, x_abs_max, dtype, reciprocal_scale=reciprocal)
    for g, w in zip(got, want, strict=True):
        np.testing.assert_array_equal(_bits(g), _bits(w))


def test_the_array_modes_differ_on_these_rows():
    """Without rows where the formulas disagree, the bit test of each mode
    could not tell which branch ran (here: the all-zero row, whose scale is 0
    in main's arithmetic and 1 with the guard, and which main's FP8 cast turns
    into NaN)."""
    x = _rows()
    x_abs_max = jnp.transpose(jnp.max(jnp.abs(x), axis=1, keepdims=True))
    for dtype in (FP8, INT8):
        a = _array_main(x, x_abs_max, dtype)
        b = _array_reciprocal(x, x_abs_max, dtype)
        differ = [
            not np.array_equal(_bits(u), _bits(v)) for u, v in zip(a, b, strict=True)
        ]
        assert any(differ), dtype


def _full_shape_ops(fn, x):
    """The primitives of fn's traced program whose output has x's shape.

    A fresh function each time: JAX caches a trace per function, and the mode
    is read while tracing."""
    jaxpr = jax.make_jaxpr(lambda v: fn(v))(x).jaxpr
    return {
        eqn.primitive.name
        for eqn in jaxpr.eqns
        for out in eqn.outvars
        if out.aval.shape == x.shape
    }


def _quantize_array(x, dtype, reciprocal):
    x_abs_max = jnp.transpose(jnp.max(jnp.abs(x), axis=1, keepdims=True))
    return kernel.quantize_array(x, x_abs_max, dtype, reciprocal_scale=reciprocal)


def _quantize_block(x, dtype, reciprocal):
    del reciprocal  # quantize_block reads the module flag the test sets
    return util.quantize_block(x, axis=1, target_dtype=dtype)


@pytest.mark.parametrize(
    "fn", [_quantize_array, _quantize_block], ids=["array", "block"]
)
@MODES
def test_each_mode_traces_its_own_division(mode, fn, reciprocal, dtype):
    """Main's arithmetic divides the data by the scale; the reciprocal form
    divides only the per-row scale and multiplies the data by it."""
    mode(reciprocal)
    ops = _full_shape_ops(
        functools.partial(fn, dtype=dtype, reciprocal=reciprocal), _rows()
    )
    if reciprocal:
        assert "mul" in ops and "div" not in ops, ops
    else:
        assert "div" in ops and "mul" not in ops, ops


def _eqns(jaxpr):
    """Every equation of ``jaxpr``, those of its inner programs (the Pallas
    kernel's body, a conditional's branches) included."""
    for eqn in jaxpr.eqns:
        yield eqn
        for param in eqn.params.values():
            for sub in param if isinstance(param, tuple | list) else (param,):
                inner = getattr(sub, "jaxpr", sub)
                if hasattr(inner, "eqns"):
                    yield from _eqns(inner)


def _kernel_ops(reciprocal):
    """The primitives of the Pallas kernel's traced program whose output has
    the shape of one input block, for the given mode, at fixed shapes."""
    rows, n_in, n_out = 16, 256, 256
    tuned = TunedValue(batch_block_size=rows, out_block_size=128, in_block_size=n_in)
    x = jnp.zeros((rows, n_in), jnp.bfloat16)
    w_q = jnp.zeros((n_out, n_in), FP8)
    w_scale = jnp.ones((n_out,), jnp.float32)
    jaxpr = jax.make_jaxpr(
        functools.partial(
            kernel.quantized_matmul_kernel,
            x_q_dtype=FP8,
            tuned_value=tuned,
            reciprocal_scale=reciprocal,
        )
    )(x, w_q, w_scale).jaxpr
    return {
        eqn.primitive.name
        for eqn in _eqns(jaxpr)
        for out in eqn.outvars
        if getattr(out.aval, "shape", None) == (rows, n_in)
    }


def test_the_kernel_traces_each_mode_as_its_own_program(mode):
    """The mode is a static argument of the jitted kernel, so a trace in one
    mode is not reused for the other at the same shapes, and the module flag
    (set the other way) does not reach the kernel."""
    for reciprocal in (False, True, False):
        mode(not reciprocal)
        ops = _kernel_ops(reciprocal)
        if reciprocal:
            assert "mul" in ops and "div" not in ops, ops
        else:
            assert "div" in ops and "mul" not in ops, ops


# (rows, n_in, n_out, blocks): two batch blocks with the quantized rows cached
# across two output blocks, and two input blocks accumulated (the tilings the
# TPU test in test_quantized_matmul_kernel.py runs).
_TILINGS = [
    pytest.param(256, 256, 512, TunedValue(128, 256, 256, 1), id="cached_x_q"),
    pytest.param(128, 512, 256, TunedValue(128, 256, 256, 1), id="accumulated"),
]


@pytest.mark.parametrize("rows,n_in,n_out,tuned", _TILINGS)
@pytest.mark.parametrize("x_dtype", [jnp.float32, jnp.bfloat16], ids=["f32", "bf16"])
@pytest.mark.parametrize("dtype", [FP8, INT8], ids=["fp8", "int8"])
@pytest.mark.parametrize("reciprocal", [False, True], ids=["main", "reciprocal"])
def test_the_kernel_lowers_for_tpu_in_each_mode(
    reciprocal, dtype, x_dtype, rows, n_in, n_out, tuned
):
    """Lowering for TPU runs Pallas's Mosaic lowering and its checks on any
    host, so a lowering or type error in either mode's kernel fails here, not
    first in the TPU step. It does not compile or run the kernel: VMEM fit
    and the numbers are the TPU tests' (test_quantized_matmul_kernel.py)."""
    fn = functools.partial(
        kernel.quantized_matmul_kernel,
        x_q_dtype=dtype,
        tuned_value=tuned,
        reciprocal_scale=reciprocal,
    )
    args = (
        jax.ShapeDtypeStruct((rows, n_in), x_dtype),
        jax.ShapeDtypeStruct((n_out, n_in), dtype),
        jax.ShapeDtypeStruct((n_out,), jnp.float32),
    )
    lowered = jax.jit(fn).trace(*args).lower(lowering_platforms=("tpu",))
    assert "tpu_custom_call" in lowered.as_text()


def test_the_default_is_mains_arithmetic():
    assert util.RECIPROCAL_SCALE is False


# ---- quantize_block (per block, the activation and weight quantizer) ----


def _block_main(x, dtype):
    dtype_max, dtype_min = util.get_max_min(dtype)
    scale = jnp.max(jnp.abs(x), axis=1, keepdims=True) / dtype_max
    scale = jnp.where(scale == 0, 1.0, scale)
    if jnp.issubdtype(dtype, jnp.floating):
        return (x / scale).clip(dtype_min, dtype_max).astype(dtype), scale
    return jnp.round(x / scale).astype(dtype), scale


def _block_reciprocal(x, dtype):
    dtype_max, dtype_min = util.get_max_min(dtype)
    scale = jnp.max(jnp.abs(x), axis=1, keepdims=True) / dtype_max
    scale = jnp.where(scale == 0, 1.0, scale)
    x_s = x * (jnp.float32(1.0) / scale)
    if jnp.issubdtype(dtype, jnp.floating):
        return jnp.clip(x_s, dtype_min, dtype_max).astype(dtype), scale
    return jnp.round(x_s).astype(dtype), scale


@MODES
def test_quantize_block_matches_its_mode(mode, reciprocal, dtype):
    mode(reciprocal)
    x = _rows(seed=1)
    want = (_block_reciprocal if reciprocal else _block_main)(x, dtype)
    got = util.quantize_block(x, axis=1, target_dtype=dtype)
    for g, w in zip(got, want, strict=True):
        np.testing.assert_array_equal(_bits(g), _bits(w))


def test_set_reciprocal_scale_switches_the_mode(monkeypatch):
    monkeypatch.setattr(util, "RECIPROCAL_SCALE", False)
    util.set_reciprocal_scale(True)
    assert util.RECIPROCAL_SCALE is True
    util.set_reciprocal_scale(False)
    assert util.RECIPROCAL_SCALE is False
