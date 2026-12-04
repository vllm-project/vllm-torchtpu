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
"""The fused gated norm + fp8 quantization against the two-step path: in the
Pallas interpreter on the host (bit for bit), and compiled on a TPU at the
Qwen3.5-397B GDN widths and step sizes (within one rounding step)."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.quantized_matmul import util as quantized_matmul_util
from vllm_torchtpu.layers.adapter import linear_common
from vllm_torchtpu.models.qwen3_5.kernels import gated_norm_quant as gnq
from vllm_torchtpu.models.qwen3_5.kernels.gated_norm_quant import kernel


@pytest.fixture(autouse=True)
def _on_the_host(request):
    # The interpreter tests' reference must round as the interpreter does,
    # even in a session that has brought up the TPU backend. The compiled
    # kernel test runs on the TPU.
    if request.node.get_closest_marker("tpu_test"):
        yield
        return
    with jax.default_device(jax.devices("cpu")[0]):
        yield


def _inputs(tokens=64, heads=4, dim=128, seed=0):
    k = jax.random.split(jax.random.PRNGKey(seed), 3)
    o = (jax.random.normal(k[0], (tokens, heads, dim)) * 3).astype(jnp.bfloat16)
    z = jax.random.normal(k[1], (tokens, heads, dim)).astype(jnp.bfloat16)
    w = (1.0 + 0.1 * jax.random.normal(k[2], (dim,))).astype(jnp.bfloat16)
    return o, z, w


def _kernels_traced(monkeypatch):
    """The names of the kernel bodies the calls that follow trace: ``_kernel``
    (3D gate) or ``_kernel_2dz`` (2D gate). A 2D gate whose blocks the 2D
    kernel cannot take is reshaped and runs ``_kernel``, with the same
    values, so only this tells the two paths apart."""
    traced = []
    for name in ("_kernel", "_kernel_2dz"):
        body = getattr(kernel, name)

        def spy(*args, _name=name, _body=body, **kwargs):
            traced.append(_name)
            return _body(*args, **kwargs)

        monkeypatch.setattr(kernel, name, functools.wraps(body)(spy))
    return traced


def _assert_matches_reference(o, z, w, tile):
    q, s = gnq.gated_norm_quant(o, z, w, 1e-6, tile=tile, interpret=True)
    q_ref, s_ref = gnq.reference(o, z, w, 1e-6)
    np.testing.assert_array_equal(np.asarray(s), np.asarray(s_ref))
    np.testing.assert_array_equal(
        np.asarray(q, np.float32), np.asarray(q_ref, np.float32)
    )


@pytest.mark.cpu_test
def test_kernel_matches_the_two_step_path():
    _assert_matches_reference(*_inputs(), tile=16)


@pytest.mark.cpu_test
def test_kernel_2d_z_matches_the_two_step_path(monkeypatch):
    traced = _kernels_traced(monkeypatch)
    o, z, w = _inputs(tokens=128, heads=4, dim=128)
    _assert_matches_reference(o, z.reshape(128, -1), w, tile=64)
    assert set(traced) == {"_kernel_2dz"}


# 12, 20, 36, 44, 52 and 60 are not multiples of 8: they are padded to the
# next multiple of 8 (row_tile) and the padding is dropped from the outputs.
# The 2D gate runs the 2D kernel when its block is a multiple of 32 rows, or
# the whole padded step and a multiple of 8 rows (12, 20 and 60 rows here: one
# 16- or 24-row block, or two 32-row blocks over 64 padded rows); otherwise it
# is reshaped and runs the 3D kernel.
@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "tokens, kernel_2d",
    [
        (4, "_kernel"),
        (12, "_kernel_2dz"),
        (20, "_kernel_2dz"),
        (36, "_kernel"),
        (40, "_kernel"),
        (44, "_kernel"),
        (48, "_kernel"),
        (52, "_kernel"),
        (60, "_kernel_2dz"),
        (80, "_kernel"),
    ],
)
def test_row_counts_the_tile_does_not_divide(monkeypatch, tokens, kernel_2d):
    traced = _kernels_traced(monkeypatch)
    o, z, w = _inputs(tokens=tokens, heads=2)
    _assert_matches_reference(o, z, w, tile=32)
    assert set(traced) == {"_kernel"}
    traced.clear()
    _assert_matches_reference(o, z.reshape(tokens, -1), w, tile=32)
    assert set(traced) == {kernel_2d}


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "tokens, cols, cap",
    [
        # TP8 GDN width: the 512-row prefill cap and the grid >= 6 decode caps.
        (2048, 1024, 512),
        (8192, 1024, 512),
        (96, 1024, 16),
        # TP1 width (a pipeline stage): 16 MiB over 10 bytes per element.
        (2048, 8192, 200),
        (8192, 8192, 200),
        (96, 8192, 16),
    ],
)
def test_default_tile_cap_stays_under_the_vmem_budget(tokens, cols, cap):
    assert kernel.default_tile_cap(tokens, cols) == cap
    assert cap * cols * kernel.TILE_BYTES_PER_ELEMENT <= kernel.TILE_VMEM_BUDGET_BYTES


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "tokens, kernel_2d", [(16, "_kernel_2dz"), (12, "_kernel_2dz"), (32, "_kernel")]
)
def test_full_width_2d_z_matches_the_two_step_path(monkeypatch, tokens, kernel_2d):
    """64 heads, the width of an unsharded GDN layer, at a 16-row tile. At 16
    rows (and 12, padded to 16) the block is the whole step and the 2D-gate
    kernel runs, gathering one strided slice per head out of its scratch. At
    32 rows the two 16-row blocks are neither a multiple of 32 rows nor the
    whole step, so the gate is reshaped and the 3D kernel runs."""
    traced = _kernels_traced(monkeypatch)
    o, z, w = _inputs(tokens=tokens, heads=64, dim=128)
    _assert_matches_reference(o, z.reshape(tokens, -1), w, tile=16)
    assert set(traced) == {kernel_2d}


@pytest.mark.cpu_test
def test_zero_rows_get_unit_scale():
    o, z, w = _inputs(tokens=16, heads=2)
    o = o.at[3].set(0)
    q, s = gnq.gated_norm_quant(o, z, w, 1e-6, tile=16, interpret=True)
    assert float(s[3, 0]) == 1.0
    assert float(jnp.abs(q[3].astype(jnp.float32)).max()) == 0.0


@pytest.mark.cpu_test
@pytest.mark.parametrize("reciprocal", [False, True], ids=["divide", "reciprocal"])
@pytest.mark.parametrize("z_2d", [False, True], ids=["3d_z", "2d_z"])
def test_kernel_quantizes_as_the_fp8_linear(monkeypatch, reciprocal, z_2d):
    """The kernel's fp8 rows and scales are the fp8 linear's own: RMSNormGated
    in jnp, then the linear's row quantization (linear_common's
    _quantize_rows_jax, i.e. quantize_tensor), bit for bit, both when
    quantize_block divides by the scale (main's default) and when a model sets
    RECIPROCAL_SCALE."""
    monkeypatch.setattr(quantized_matmul_util, "RECIPROCAL_SCALE", reciprocal)
    traced = _kernels_traced(monkeypatch)
    o, z, w = _inputs(tokens=64, heads=4, dim=128, seed=5)
    x = o.astype(jnp.float32)
    var = jnp.mean(x * x, axis=-1, keepdims=True)
    zz = z.astype(jnp.float32)
    y = x * jax.lax.rsqrt(var + 1e-6) * w.astype(jnp.float32)
    y = (y * (zz * jax.nn.sigmoid(zz))).astype(jnp.bfloat16).reshape(64, -1)
    q_want, s_want = linear_common._quantize_rows_jax(y)
    z_in = z.reshape(64, -1) if z_2d else z
    q, s = gnq.gated_norm_quant(o, z_in, w, 1e-6, tile=32, interpret=True)
    assert set(traced) == {"_kernel_2dz" if z_2d else "_kernel"}
    np.testing.assert_array_equal(np.asarray(s), np.asarray(s_want))
    np.testing.assert_array_equal(
        np.asarray(q, np.float32).reshape(64, -1), np.asarray(q_want, np.float32)
    )


@pytest.mark.cpu_test
@pytest.mark.parametrize("z_2d", [False, True], ids=["3d_z", "2d_z"])
def test_kernel_and_reference_quantize_with_the_linears_functions(monkeypatch, z_2d):
    """One copy of the per-token FP8 quantization: both kernels (3D and 2D z)
    quantize each step with quantize_block, the function the fp8 linear's
    quantize_tensor calls, and the reference calls quantize_tensor. (On the
    host, XLA rewrites the division by the constant 448 as a multiplication
    by its reciprocal, so a copy with its own arithmetic can still give the
    same values there; this pins the shared functions instead.)"""
    calls = []

    def spy(name, fn):
        def wrapped(*args, **kwargs):
            calls.append(name)
            return fn(*args, **kwargs)

        return wrapped

    monkeypatch.setattr(kernel, "quantize_block", spy("block", kernel.quantize_block))
    monkeypatch.setattr(
        kernel, "quantize_tensor", spy("tensor", kernel.quantize_tensor)
    )
    traced = _kernels_traced(monkeypatch)
    o, z, w = _inputs(tokens=64, heads=4, dim=128, seed=6)
    z_in = z.reshape(64, -1) if z_2d else z
    gnq.gated_norm_quant(o, z_in, w, 1e-6, tile=32, interpret=True)
    assert set(traced) == {"_kernel_2dz" if z_2d else "_kernel"}
    # The kernel body is traced once; each of its steps calls quantize_block.
    assert calls and set(calls) == {"block"}
    calls.clear()
    gnq.reference(o, z_in, w, 1e-6)
    assert calls == ["tensor"]


def _e4m3_steps(got, want):
    """|got - want| in units of the float8_e4m3fn spacing at that magnitude
    (2**(e - 3) for normal values in [2**e, 2**(e + 1)), 2**-9 below 2**-6)."""
    got = np.asarray(got, np.float32)
    want = np.asarray(want, np.float32)
    mag = np.maximum(np.abs(got), np.abs(want))
    spacing = np.where(
        mag >= 2.0**-6,
        2.0 ** (np.floor(np.log2(np.maximum(mag, 2.0**-6))) - 3),
        2.0**-9,
    )
    return np.abs(got - want) / spacing


@pytest.mark.tpu_test
# The 397B GDN widths per device: 8 value heads of 128 at TP8 (decode legs) and
# 64 at TP1 (pipeline-parallel prefill legs). 96 rows is a decode step (16-row
# blocks, grid of 6), 8192 a prefill step (512- and 128-row blocks).
@pytest.mark.parametrize("heads", [8, 64])
@pytest.mark.parametrize("tokens", [96, 8192])
@pytest.mark.parametrize("z_2d", [False, True], ids=["3d_z", "2d_z"])
@pytest.mark.parametrize("reciprocal", [False, True], ids=["divide", "reciprocal"])
def test_compiled_kernel_matches_the_two_step_path_on_tpu(
    monkeypatch, heads, tokens, z_2d, reciprocal
):
    """The Mosaic-compiled kernel at its default tiles: the 3D-z kernel, the
    2D-z kernel with its strided scratch, the 512-row VMEM blocks and the 16 MiB
    budget (the 2D-z kernel serves the 8192-row TP8 step; the other 2D-z cases
    take the 3D kernel on the reshaped gate), quantizing by division (main's
    default) and with RECIPROCAL_SCALE (as the validation entries' legs run).
    The TPU may round one scale a bf16 step away from the reference (an f32
    reduction order), and the fp8 values then move by at most one
    float8_e4m3fn step."""
    if jax.default_backend() != "tpu":
        pytest.skip("requires TPU")
    monkeypatch.setattr(quantized_matmul_util, "RECIPROCAL_SCALE", reciprocal)
    o, z, w = _inputs(tokens=tokens, heads=heads, dim=128, seed=tokens + heads)
    if z_2d:
        z = z.reshape(tokens, -1)
    q, s = jax.block_until_ready(gnq.gated_norm_quant(o, z, w, 1e-6))
    # The reference runs on the host, so it shares no TPU lowering with the
    # kernel.
    cpu = jax.devices("cpu")[0]
    with jax.default_device(cpu):
        q_ref, s_ref = jax.block_until_ready(
            gnq.reference(*jax.device_put((o, z, w), cpu), 1e-6)
        )
    # The fp8 rows take the gate's shape, 3D or 2D.
    assert q.shape == q_ref.shape == z.shape
    assert q.dtype == q_ref.dtype == jnp.float8_e4m3fn
    assert s.shape == s_ref.shape == (tokens, 1)
    np.testing.assert_allclose(
        np.asarray(s, np.float32), np.asarray(s_ref, np.float32), rtol=2.0**-7, atol=0
    )
    assert float(_e4m3_steps(q, q_ref).max()) <= 1.0
