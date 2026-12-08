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
"""Tile-selection, gating, and TPU parity tests for `kernels.rmsnorm_fp8`."""

from unittest import mock

import jax
import jax.experimental.pallas.tpu as pltpu
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels import rmsnorm_fp8 as kernel
from vllm_torchtpu.kernels.quantized_matmul.util import (
    quantize_tensor,
    xla_prequantized_matmul,
    xla_quantized_matmul,
)

_EPS = 1e-6
_FP8 = jnp.float8_e4m3fn


@pytest.fixture(scope="module")
def v7x_vmem() -> int:
    """VMEM capacity of a TPU v7x core, looked up without a TPU attached."""
    return int(
        pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1).vmem_capacity_bytes
    )


def _tpu_vmem() -> int:
    """VMEM capacity of the attached TPU; skips the calling test off TPU."""
    if jax.default_backend() != "tpu":
        pytest.skip("requires TPU")
    return int(pltpu.get_tpu_info().vmem_capacity_bytes)


def _make_inputs(
    seed: int,
    m: int,
    k: int,
    n: int,
    *,
    gamma_offset: float,
    gamma_dtype: jnp.dtype,
    per_tensor_scale: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Random ``(x, gamma, w_q, w_s)`` with ``gamma + gamma_offset`` around 1."""
    k1, k2, k3 = jax.random.split(jax.random.key(seed), 3)
    x = jax.random.normal(k1, (m, k), jnp.float32).astype(jnp.bfloat16)
    gamma = (1.0 - gamma_offset) + 0.3 * jax.random.normal(k2, (k,), jnp.float32)
    w = 0.02 * jax.random.normal(k3, (k, n), jnp.float32)
    if per_tensor_scale:
        w_q, w_s = quantize_tensor(w.reshape(1, -1), _FP8)
        w_q = w_q.reshape(k, n)
    else:
        w_q, w_s = quantize_tensor(w.T, _FP8)
        w_q = w_q.T
    return x, gamma.astype(gamma_dtype), w_q, w_s.reshape(-1)


def _reference_rmsnorm_fp8_matmul(
    x: jax.Array,
    gamma: jax.Array,
    w_q: jax.Array,
    w_s: jax.Array,
    eps: float = _EPS,
    gamma_offset: float = 0.0,
    *,
    quantize_activation: bool = True,
) -> tuple[jax.Array, jax.Array]:
    """Unfused RMSNorm then XLA quantized matmul; returns ``(out, norm_bf16)``."""
    xf = x.astype(jnp.float32)
    var = jnp.mean(jnp.square(xf), axis=-1, keepdims=True)
    gf = gamma.astype(jnp.float32) + gamma_offset
    norm_bf16 = (xf * jax.lax.rsqrt(var + eps) * gf).astype(x.dtype)
    return (
        xla_quantized_matmul(
            norm_bf16, w_q, w_s, quantize_activation=quantize_activation
        ),
        norm_bf16,
    )


def test_select_block_m_fits_scoped_vmem_budget_cpu(v7x_vmem):
    """`select_block_m` picks the largest 32-aligned tile within 7/8 of VMEM."""
    assert kernel._vmem_limit_bytes(v7x_vmem) == 56 * 1024 * 1024

    # k=5376 (Gemma 4 31B): bm=512 fits within 56 MiB (42.5 MiB with f32 scratch).
    assert kernel.select_block_m(512, 5376, v7x_vmem) == 512
    assert kernel.select_block_m(16384, 5376, v7x_vmem) == 512

    # k=8192 (70B hidden size): bm=512 fits a single tile (13 B/elem) but exceeds
    # 56 MiB on multi-tile (16 B/elem), which steps down to 256.
    assert kernel.select_block_m(512, 8192, v7x_vmem) == 512
    assert kernel.select_block_m(16384, 8192, v7x_vmem) == 256

    # One rejected case per condition.
    assert kernel.select_block_m(0, 5376, v7x_vmem) is None  # m <= 0
    assert kernel.select_block_m(216, 5376, v7x_vmem) is None  # m % 32 != 0
    assert kernel.select_block_m(128, 0, v7x_vmem) is None  # k < 128
    assert kernel.select_block_m(128, 130, v7x_vmem) is None  # k % 128 != 0
    assert kernel.select_block_m(256, 5376, 0) is None  # vmem <= 0


@pytest.mark.parametrize(
    "n,m,w8a16_max_rows,expected",
    [
        (8192, 256, 0, False),  # below FP8_RMSNORM_MIN_TOKENS=512
        (8192, 512, 0, True),
        (8192, 512, 512, False),  # W8A16 bucket stays on native XLA W8A16
        (21504, 16384, 0, True),  # wide N at full 16K prefill
        (5376, 8192, 0, True),  # narrow N (< 6144) up to 8K prefill
        (5376, 16384, 0, False),  # narrow N (< 6144) above 8K prefill
    ],
)
def test_should_use_pallas_gates_padded_bucket_cpu(
    v7x_vmem, n, m, w8a16_max_rows, expected
):
    """Gating of padded ``(m, k=5376, n)`` buckets between Pallas and XLA."""
    admitted = kernel.should_use_pallas_rmsnorm_fp8(
        m, 5376, n, v7x_vmem, w8a16_max_rows=w8a16_max_rows
    )
    assert admitted is expected


def test_xla_fallback_matches_unfused_reference_cpu(v7x_vmem):
    """Buckets the gate rejects match the unfused XLA reference bit for bit."""
    # m=64 is below FP8_RMSNORM_MIN_TOKENS, so it takes the W8A8 fallback.
    x, gamma, w_q, w_s = _make_inputs(
        42, 64, 128, 256, gamma_offset=0.0, gamma_dtype=jnp.bfloat16
    )
    out_m64 = kernel.fused_rmsnorm_fp8_matmul(
        x, gamma, w_q, w_s, eps=_EPS, gamma_offset=0.0, vmem_capacity_bytes=v7x_vmem
    )
    ref_m64, _ = _reference_rmsnorm_fp8_matmul(x, gamma, w_q, w_s, gamma_offset=0.0)
    np.testing.assert_array_equal(np.asarray(out_m64), np.asarray(ref_m64))

    # m=512 is >= FP8_RMSNORM_MIN_TOKENS, so this specifically verifies that
    # fused_rmsnorm_fp8_matmul forwards w8a16_max_rows to the Pallas gate.
    x, gamma, w_q, w_s = _make_inputs(
        42, 512, 128, 256, gamma_offset=1.0, gamma_dtype=jnp.bfloat16
    )
    out_w8a16 = kernel.fused_rmsnorm_fp8_matmul(
        x,
        gamma,
        w_q,
        w_s,
        eps=_EPS,
        gamma_offset=1.0,
        w8a16_max_rows=512,
        vmem_capacity_bytes=v7x_vmem,
    )
    ref_w8a16, _ = _reference_rmsnorm_fp8_matmul(
        x, gamma, w_q, w_s, gamma_offset=1.0, quantize_activation=False
    )
    ref_w8a8, _ = _reference_rmsnorm_fp8_matmul(
        x, gamma, w_q, w_s, gamma_offset=1.0, quantize_activation=True
    )
    np.testing.assert_array_equal(np.asarray(out_w8a16), np.asarray(ref_w8a16))
    # Must-fail control: W8A16 skips activation quantization and differs from W8A8.
    assert not np.array_equal(np.asarray(out_w8a16), np.asarray(ref_w8a8))


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "m,k,n,gamma_offset,gamma_dtype,per_tensor_scale,multi_tile",
    [
        pytest.param(512, 5376, 8192, 1.0, jnp.bfloat16, True, False, id="single_tile"),
        pytest.param(4096, 5376, 8192, 0.0, jnp.float32, False, True, id="multi_tile"),
    ],
)
def test_pallas_rmsnorm_fp8_parity_tpu(
    m, k, n, gamma_offset, gamma_dtype, per_tensor_scale, multi_tile
):
    """Admitted buckets run the Pallas kernel and match the unfused XLA path.

    The two cases also cover both `gamma_offset` values, both gamma dtypes, and
    per-tensor `(1,)` versus per-channel `(n,)` weight scales.
    """
    vmem = _tpu_vmem()
    bm = kernel.select_block_m(m, k, vmem)
    assert kernel.should_use_pallas_rmsnorm_fp8(m, k, n, vmem)
    assert bm is not None and (m > bm) is multi_tile, f"bm={bm}"

    x, gamma, w_q, w_s = _make_inputs(
        m + k + int(gamma_offset * 10),
        m,
        k,
        n,
        gamma_offset=gamma_offset,
        gamma_dtype=gamma_dtype,
        per_tensor_scale=per_tensor_scale,
    )
    assert w_s.shape == ((1,) if per_tensor_scale else (n,))
    # The spy catches a silent fallback to XLA, which would leave it uncalled.
    with mock.patch.object(
        kernel, "_fused_rmsnorm_fp8_quant", wraps=kernel._fused_rmsnorm_fp8_quant
    ) as quant_spy:
        fused = jax.jit(
            lambda xi, gi, wq, ws: kernel.fused_rmsnorm_fp8_matmul(
                xi, gi, wq, ws, eps=_EPS, gamma_offset=gamma_offset
            )
        )(x, gamma, w_q, w_s)
    assert quant_spy.call_count == 1
    # Keep the bf16 norm as a jit output: that makes XLA materialize it, as the
    # unfused serving path does. Without it XLA fuses the norm into the
    # quantization and the reference itself moves by a few FP8 steps.
    ref, _ = jax.jit(
        lambda xi, gi, wq, ws: _reference_rmsnorm_fp8_matmul(
            xi, gi, wq, ws, gamma_offset=gamma_offset
        )
    )(x, gamma, w_q, w_s)

    # The kernel sums squares in a different order than XLA, so a few values
    # move by one FP8 step; the matmul output stays within these bounds.
    assert fused.shape == ref.shape and fused.dtype == ref.dtype
    f = np.asarray(fused.astype(jnp.float32))
    r = np.asarray(ref.astype(jnp.float32))
    cos = float(np.sum(f * r) / (np.linalg.norm(f) * np.linalg.norm(r)))
    rms_rel = float(np.linalg.norm(f - r) / np.linalg.norm(r))
    assert cos > 0.9999, f"fused vs ref cosine too low: {cos:.6f}"
    assert rms_rel < 0.005, f"fused vs ref RMS rel diff too high: {rms_rel:.6f}"


@pytest.mark.tpu_test
def test_pallas_rmsnorm_fp8_zero_row_tpu():
    """An all-zero row quantizes to zeros with scale 1.0 instead of NaN."""
    m, k, zero_row = 512, 1024, 3
    vmem = _tpu_vmem()
    bm = kernel.select_block_m(m, k, vmem)
    assert bm is not None

    x, gamma, _, _ = _make_inputs(
        11, m, k, 128, gamma_offset=0.0, gamma_dtype=jnp.bfloat16
    )
    x_q, x_s = jax.jit(
        lambda xi, gi: kernel._fused_rmsnorm_fp8_quant(
            xi, gi, _FP8, _EPS, 0.0, bm=bm, vmem_capacity_bytes=vmem
        )
    )(x.at[zero_row].set(0), gamma)
    assert float(x_s[zero_row, 0]) == 1.0
    assert not bool(jnp.any(jnp.isnan(x_q.astype(jnp.float32))))
    assert bool(jnp.all(x_q[zero_row].astype(jnp.float32) == 0.0))


def test_select_standalone_bm_override_validation(v7x_vmem: int):
    """Explicit block_m overrides must be 32-aligned and fit VMEM."""
    assert (
        kernel._select_standalone_bm(
            64,
            1024,
            has_residual=True,
            return_normed=True,
            bm=32,
            vmem_capacity_bytes=v7x_vmem,
        )
        == 32
    )
    with pytest.raises(ValueError, match="48"):
        kernel._select_standalone_bm(
            64,
            1024,
            has_residual=True,
            return_normed=True,
            bm=48,
            vmem_capacity_bytes=v7x_vmem,
        )
    with pytest.raises(ValueError, match="4096"):
        kernel._select_standalone_bm(
            4096,
            8192,
            has_residual=True,
            return_normed=True,
            bm=4096,
            vmem_capacity_bytes=v7x_vmem,
        )
    x = jnp.zeros((16, 1024), dtype=jnp.bfloat16)
    g = jnp.ones((1024,), dtype=jnp.bfloat16)
    with pytest.raises(ValueError, match="vmem_capacity_bytes"):
        kernel.fused_add_rmsnorm_fp8_quant(x, g, vmem_capacity_bytes=-1)


@pytest.mark.tpu_test
@pytest.mark.parametrize("gamma_offset", [0.0, 1.0])
@pytest.mark.parametrize("has_residual", [False, True])
@pytest.mark.parametrize("m", [17, 64, 512])
def test_fused_add_rmsnorm_fp8_quant_parity(
    gamma_offset: float, has_residual: bool, m: int
):
    """TPU parity for Pallas `fused_add_rmsnorm_fp8_quant` vs NumPy ref."""
    _tpu_vmem()
    k = 1024
    k1, k2, k3 = jax.random.split(jax.random.key(42 + m), 3)
    x = jax.random.normal(k1, (m, k), dtype=jnp.bfloat16)
    gamma = (1.0 - gamma_offset) + 0.1 * jax.random.normal(
        k2, (k,), dtype=jnp.bfloat16
    )
    res = (
        jax.random.normal(k3, (m, k), dtype=jnp.bfloat16)
        if has_residual
        else None
    )

    with mock.patch.object(
        kernel.pl, "pallas_call", wraps=kernel.pl.pallas_call
    ) as spy_pallas:
        x_q, x_s, res_out, normed = jax.jit(
            lambda xi, gi, ri: kernel.fused_add_rmsnorm_fp8_quant(
                xi,
                gi,
                ri,
                eps=_EPS,
                gamma_offset=gamma_offset,
                return_normed=True,
            )
        )(x, gamma, res)
        assert spy_pallas.call_count == 1

    # Independent reference (mirrors rounded-residual ir_ops.fused_add_rms_norm).
    if res is not None:
        ref_res = (
            x.astype(jnp.float32) + res.astype(jnp.float32)
        ).astype(jnp.bfloat16)
        h_ref = np.asarray(ref_res.astype(jnp.float32))
    else:
        ref_res = None
        h_ref = np.asarray(x.astype(jnp.float32))
    w_ref = np.asarray(gamma.astype(jnp.float32)) + gamma_offset
    rms = np.sqrt(np.mean(h_ref * h_ref, axis=-1, keepdims=True) + _EPS)
    ref_normed_f32 = (h_ref / rms) * w_ref
    ref_normed_bf16 = np.asarray(jnp.asarray(ref_normed_f32, dtype=jnp.bfloat16))

    assert x_q.shape == (m, k) and x_q.dtype == _FP8
    assert x_s.shape == (m, 1) and x_s.dtype == jnp.float32
    if has_residual:
        assert res_out is not None and ref_res is not None
        np.testing.assert_allclose(
            np.asarray(res_out.astype(jnp.float32)),
            np.asarray(ref_res.astype(jnp.float32)),
            rtol=1e-2,
            atol=1e-2,
        )
    else:
        assert res_out is None

    assert normed is not None
    np.testing.assert_allclose(
        np.asarray(normed.astype(jnp.float32)),
        np.asarray(ref_normed_bf16.astype(np.float32)),
        rtol=2e-2,
        atol=2e-2,
    )

    deq = np.asarray(x_q.astype(jnp.float32) * x_s)
    cos = float(
        np.sum(deq * ref_normed_f32)
        / (np.linalg.norm(deq) * np.linalg.norm(ref_normed_f32) + 1e-12)
    )
    assert cos > 0.999, f"dequantized cosine too low: {cos:.6f}"


@pytest.mark.tpu_test
@pytest.mark.parametrize("gamma_offset", [0.0, 1.0])
@pytest.mark.parametrize("has_residual", [False, True])
def test_fused_add_rmsnorm_fp8_matmul_parity_tpu(
    gamma_offset: float, has_residual: bool
):
    """End-to-end parity: fused norm+FP8 -> prequant matmul vs unfused bf16."""
    _tpu_vmem()
    m, k, n = 256, 1024, 512
    k1, k2, k3, k4 = jax.random.split(jax.random.key(151), 4)
    x = jax.random.normal(k1, (m, k), dtype=jnp.bfloat16)
    gamma = (1.0 - gamma_offset) + 0.1 * jax.random.normal(
        k2, (k,), dtype=jnp.bfloat16
    )
    res = (
        jax.random.normal(k3, (m, k), dtype=jnp.bfloat16)
        if has_residual
        else None
    )
    w_bf16 = jax.random.normal(k4, (k, n), dtype=jnp.bfloat16) * (k**-0.5)
    w_q, w_s = quantize_tensor(w_bf16, _FP8, dim=0)
    w_s = w_s.reshape((n,))

    def _fused(xi, gi, ri, wq, ws):
        x_q, x_s, _, _ = kernel.fused_add_rmsnorm_fp8_quant(
            xi, gi, ri, eps=_EPS, gamma_offset=gamma_offset, return_normed=True
        )
        return xla_prequantized_matmul(
            x_q, x_s, wq, ws, out_dtype=jnp.bfloat16
        )

    def _unfused(xi, gi, ri, wq, ws):
        h = (
            (xi.astype(jnp.float32) + ri.astype(jnp.float32)).astype(xi.dtype)
            if ri is not None
            else xi
        )
        normed = kernel._rmsnorm(h, gi, _EPS, gamma_offset)
        return xla_quantized_matmul(normed, wq, ws, quantize_activation=True)

    fused = jax.jit(_fused)(x, gamma, res, w_q, w_s)
    ref = jax.jit(_unfused)(x, gamma, res, w_q, w_s)
    f = np.asarray(fused.astype(jnp.float32))
    r = np.asarray(ref.astype(jnp.float32))
    cos = float(np.sum(f * r) / (np.linalg.norm(f) * np.linalg.norm(r) + 1e-12))
    rms_rel = float(np.linalg.norm(f - r) / (np.linalg.norm(r) + 1e-12))
    assert cos > 0.9999, f"fused vs unfused matmul cosine too low: {cos:.6f}"
    assert rms_rel < 0.005, (
        f"fused vs unfused matmul RMS rel diff too high: {rms_rel:.6f}"
    )


@pytest.mark.tpu_test
def test_fused_add_rmsnorm_fp8_zero_row_tpu():
    """All-zero input row quantizes to finite zeros with no NaN/Inf."""
    _tpu_vmem()
    m, k = 64, 1024
    x = jax.random.normal(jax.random.key(155), (m, k), dtype=jnp.bfloat16).at[5].set(0)
    gamma = jnp.ones((k,), dtype=jnp.bfloat16)
    x_q, x_s, _, normed = jax.jit(
        lambda xi, gi: kernel.fused_add_rmsnorm_fp8_quant(
            xi, gi, None, eps=_EPS, gamma_offset=0.0, return_normed=True
        )
    )(x, gamma)
    xq_f32 = x_q.astype(jnp.float32)
    assert bool(jnp.all(jnp.isfinite(xq_f32)))
    assert bool(jnp.all(jnp.isfinite(x_s)))
    assert bool(jnp.all(xq_f32[5] == 0.0))
    assert float(x_s[0, 0]) > 0.0
    assert normed is not None and bool(
        jnp.all(normed[5].astype(jnp.float32) == 0.0)
    )


@pytest.mark.tpu_test
@pytest.mark.parametrize("activation", ["swish", "sigmoid"])
@pytest.mark.parametrize("norm_before_gate", [True, False])
@pytest.mark.parametrize("m", [17, 32, 256])
def test_fused_rmsnorm_gated_fp8_quant_parity(
    activation: str, norm_before_gate: bool, m: int
):
    """TPU parity for Pallas `fused_rmsnorm_gated_fp8_quant` vs NumPy ref."""
    _tpu_vmem()
    h, d = 8, 128
    k1, k2, k3 = jax.random.split(jax.random.key(100 + m), 3)
    x = jax.random.normal(k1, (m, h, d), dtype=jnp.bfloat16)
    z = jax.random.normal(k2, (m, h, d), dtype=jnp.bfloat16)
    w = 1.0 + 0.1 * jax.random.normal(k3, (d,), dtype=jnp.bfloat16)

    with mock.patch.object(
        kernel.pl, "pallas_call", wraps=kernel.pl.pallas_call
    ) as spy_pallas:
        x_q, x_s = jax.jit(
            lambda xi, zi, wi: kernel.fused_rmsnorm_gated_fp8_quant(
                xi,
                zi,
                wi,
                eps=_EPS,
                norm_before_gate=norm_before_gate,
                activation=activation,
            )
        )(x, z, w)
        assert spy_pallas.call_count == 1

    # Independent NumPy reference.
    xf = np.asarray(x.astype(jnp.float32))
    zf = np.asarray(z.astype(jnp.float32))
    wf = np.asarray(w.astype(jnp.float32)).reshape(1, 1, d)
    sig = 1.0 / (1.0 + np.exp(-zf))
    act_z = sig if activation == "sigmoid" else zf * sig
    if not norm_before_gate:
        xf = xf * act_z
    rms = np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + _EPS)
    ref_out = (xf / rms) * wf
    if norm_before_gate:
        ref_out = ref_out * act_z
    ref_flat = ref_out.reshape(m, h * d)

    assert x_q.shape == (m, h * d) and x_q.dtype == _FP8
    assert x_s.shape == (m, 1) and x_s.dtype == jnp.float32
    deq = np.asarray(x_q.astype(jnp.float32) * x_s)
    cos = float(
        np.sum(deq * ref_flat)
        / (np.linalg.norm(deq) * np.linalg.norm(ref_flat) + 1e-12)
    )
    assert cos > 0.999, f"dequantized cosine too low: {cos:.6f}"


@pytest.mark.tpu_test
@pytest.mark.parametrize("activation", ["swish", "sigmoid"])
@pytest.mark.parametrize("norm_before_gate", [True, False])
def test_fused_rmsnorm_gated_fp8_matmul_parity_tpu(
    activation: str, norm_before_gate: bool
):
    """End-to-end parity: fused RMSNormGated+FP8 -> prequant matmul vs unfused bf16."""
    _tpu_vmem()
    m, h, d, n = 256, 8, 128, 512
    k = h * d
    k1, k2, k3, k4 = jax.random.split(jax.random.key(201), 4)
    x = jax.random.normal(k1, (m, h, d), dtype=jnp.bfloat16)
    z = jax.random.normal(k2, (m, h, d), dtype=jnp.bfloat16)
    w_norm = 1.0 + 0.1 * jax.random.normal(k3, (d,), dtype=jnp.bfloat16)
    w_bf16 = jax.random.normal(k4, (k, n), dtype=jnp.bfloat16) * (k**-0.5)
    w_q, w_s = quantize_tensor(w_bf16, _FP8, dim=0)
    w_s = w_s.reshape((n,))

    def _fused(xi, zi, wn, wq, ws):
        x_q, x_s = kernel.fused_rmsnorm_gated_fp8_quant(
            xi,
            zi,
            wn,
            eps=_EPS,
            norm_before_gate=norm_before_gate,
            activation=activation,
        )
        return xla_prequantized_matmul(
            x_q, x_s, wq, ws, out_dtype=jnp.bfloat16
        )

    def _unfused(xi, zi, wn, wq, ws):
        xf = xi.astype(jnp.float32)
        zf = zi.astype(jnp.float32)
        wf = wn.astype(jnp.float32).reshape(1, 1, d)
        act_z = (
            jax.nn.sigmoid(zf)
            if activation == "sigmoid"
            else zf * jax.nn.sigmoid(zf)
        )
        if not norm_before_gate:
            xf = xf * act_z
        out = xf * jax.lax.rsqrt(
            jnp.mean(jnp.square(xf), axis=-1, keepdims=True) + _EPS
        ) * wf
        if norm_before_gate:
            out = out * act_z
        return xla_quantized_matmul(
            out.reshape(m, k).astype(jnp.bfloat16),
            wq,
            ws,
            quantize_activation=True,
        )

    fused = jax.jit(_fused)(x, z, w_norm, w_q, w_s)
    ref = jax.jit(_unfused)(x, z, w_norm, w_q, w_s)

    f = np.asarray(fused.astype(jnp.float32))
    r = np.asarray(ref.astype(jnp.float32))
    cos = float(np.sum(f * r) / (np.linalg.norm(f) * np.linalg.norm(r) + 1e-12))
    rms_rel = float(np.linalg.norm(f - r) / (np.linalg.norm(r) + 1e-12))
    assert cos > 0.9999, f"fused vs unfused matmul cosine too low: {cos:.6f}"
    assert rms_rel < 0.005, (
        f"fused vs unfused matmul RMS rel diff too high: {rms_rel:.6f}"
    )


@pytest.mark.tpu_test
def test_fused_rmsnorm_gated_fp8_zero_row_tpu():
    """All-zero x or z rows quantize to finite zeros with no NaN/Inf."""
    _tpu_vmem()
    m, h, d = 64, 8, 128
    k1, k2 = jax.random.split(jax.random.key(303), 2)
    x = jax.random.normal(k1, (m, h, d), dtype=jnp.bfloat16).at[3].set(0)
    z = jax.random.normal(k2, (m, h, d), dtype=jnp.bfloat16).at[7].set(0)
    w = jnp.ones((d,), dtype=jnp.bfloat16)

    x_q, x_s = jax.jit(
        lambda xi, zi, wi: kernel.fused_rmsnorm_gated_fp8_quant(
            xi, zi, wi, eps=_EPS, norm_before_gate=True, activation="swish"
        )
    )(x, z, w)
    xq_f32 = x_q.astype(jnp.float32)
    assert bool(jnp.all(jnp.isfinite(xq_f32)))
    assert bool(jnp.all(jnp.isfinite(x_s)))
    assert bool(jnp.all(xq_f32[3] == 0.0))
    assert bool(jnp.all(xq_f32[7] == 0.0))
    assert float(x_s[0, 0]) > 0.0
