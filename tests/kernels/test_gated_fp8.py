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
"""CPU interpret parity, fallback, lowering, tile, and TPU tests for `gated_fp8`."""

from unittest import mock

import jax
import jax.experimental.pallas.tpu as pltpu
import jax.numpy as jnp
import numpy as np
import pytest
from jax import export
from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh

from vllm_torchtpu.kernels import gated_fp8 as kernel

_FP8 = jnp.float8_e4m3fn


@pytest.fixture(scope="module")
def tpu_vmem() -> int:
    return int(
        pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1).vmem_capacity_bytes
    )


def _np_row_quant_fp8(y_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Independent NumPy float32 per-row FP8 quantizer."""
    q_max = float(np.asarray(jnp.finfo(_FP8).max))
    q_min = float(np.asarray(jnp.finfo(_FP8).min))
    abs_max = np.max(np.abs(y_f32), axis=1, keepdims=True)
    scale = abs_max / np.float32(q_max)
    scale = np.where(scale == 0, np.float32(1.0), scale).astype(np.float32)
    q_f32 = np.clip(y_f32 / scale, q_min, q_max)
    q_fp8 = jnp.asarray(q_f32).astype(_FP8)
    return np.asarray(q_fp8.view(jnp.uint8)), scale


def _np_rmsnorm_gated_fp8_quant(
    x: jax.Array,
    z: jax.Array,
    gamma: jax.Array,
    *,
    eps: float,
    use_sigmoid: bool,
) -> tuple[np.ndarray, np.ndarray]:
    xf = np.asarray(x.astype(jnp.float32))
    zf = np.asarray(z.astype(jnp.float32))
    gf = np.asarray(gamma.astype(jnp.float32))
    rms = np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + np.float32(eps))
    normed = (xf / rms) * gf
    if use_sigmoid:
        gate = np.float32(1.0) / (np.float32(1.0) + np.exp(-zf))
    else:
        gate = zf / (np.float32(1.0) + np.exp(-zf))
    y_2d = (normed * gate).reshape(xf.shape[0], -1)
    return _np_row_quant_fp8(y_2d)


def _np_attn_gate_fp8_quant(
    attn_out: jax.Array, gate: jax.Array
) -> tuple[np.ndarray, np.ndarray]:
    af = np.asarray(attn_out.astype(jnp.float32))
    gf = np.asarray(gate.astype(jnp.float32))
    sig = np.float32(1.0) / (np.float32(1.0) + np.exp(-gf))
    return _np_row_quant_fp8(af * sig)


def test_select_block_m_megacore_cpu(tpu_vmem: int) -> None:
    assert kernel.select_block_m(8192, 2048, tpu_vmem) == 512
    assert kernel.select_block_m(8192, 6144, tpu_vmem) == 256
    assert kernel.select_block_m(512, 2048, tpu_vmem) == 256
    assert kernel.select_block_m(256, 2048, tpu_vmem) == 256
    assert kernel.select_block_m(256, 2048, tpu_vmem, min_tokens=256) == 128
    # gamma_bytes shifts the tile budget right at the boundary.
    tight_vmem = int(
        (256 * (kernel._MULTI_TILE_BPE * 2048 + 2 * 128 * 4) + 1024) * 8 / 7
    )
    assert kernel.select_block_m(512, 2048, tight_vmem, gamma_bytes=0) == 256
    assert kernel.select_block_m(512, 2048, tight_vmem, gamma_bytes=4096) == 128
    assert kernel.select_block_m(0, 2048, tpu_vmem) is None
    assert kernel.select_block_m(512, 64, tpu_vmem) is None
    assert kernel.select_block_m(512, 192, tpu_vmem) is None
    assert kernel.select_block_m(512, 2048, 0) is None
    assert kernel.select_block_m(512, 2048, 1024) is None


@pytest.mark.parametrize("use_sigmoid", [False, True])
@pytest.mark.parametrize("gamma_dtype", [jnp.bfloat16, jnp.float32])
def test_rmsnorm_gated_fp8_quant_interpret_parity_cpu(
    tpu_vmem: int, use_sigmoid: bool, gamma_dtype: jnp.dtype
) -> None:
    m, h, d, zero_row = 512, 16, 128, 9
    k1, k2, k3 = jax.random.split(jax.random.key(29), 3)
    x = jax.random.normal(k1, (m, h, d), jnp.float32).astype(jnp.bfloat16)
    z = jax.random.normal(k2, (m, h, d), jnp.float32).astype(jnp.bfloat16)
    x = x.at[zero_row].set(0.0)
    gamma = (0.7 + 0.2 * jax.random.normal(k3, (d,), jnp.float32)).astype(gamma_dtype)

    orig_pallas = kernel.pl.pallas_call

    def _interp(*args, **kwargs):
        kwargs["interpret"] = True
        return orig_pallas(*args, **kwargs)

    with mock.patch.object(kernel.pl, "pallas_call", side_effect=_interp) as spy:
        q, s = kernel.fused_rmsnorm_gated_fp8_quant(
            x,
            z,
            gamma,
            _FP8,
            eps=1e-6,
            use_sigmoid=use_sigmoid,
            vmem_capacity_bytes=tpu_vmem,
        )
    assert spy.call_count == 1
    ref_q_u8, ref_s = _np_rmsnorm_gated_fp8_quant(
        x, z, gamma, eps=1e-6, use_sigmoid=use_sigmoid
    )
    assert q.dtype == _FP8 and q.shape == (m, h * d)
    assert s.dtype == jnp.float32 and s.shape == (m, 1)
    assert float(s[zero_row, 0]) == 1.0
    assert bool(jnp.all(q[zero_row].astype(jnp.float32) == 0.0))
    exact = float(np.mean(np.asarray(q.view(jnp.uint8)) == ref_q_u8))
    assert exact >= 0.999, f"exact bit match {exact:.6f} < 0.999"
    np.testing.assert_allclose(np.asarray(s), ref_s, rtol=1e-6, atol=0.0)

    # Same quantize_block helper matches XLA fallback within 1-ULP reduction order.
    xla_q, xla_s = kernel._xla_rmsnorm_gated_fp8_quant(
        x, z, gamma, _FP8, 1e-6, use_sigmoid
    )
    xla_exact = float(
        np.mean(np.asarray(q.view(jnp.uint8)) == np.asarray(xla_q.view(jnp.uint8)))
    )
    assert xla_exact >= 0.9999, f"XLA bit match {xla_exact:.6f} < 0.9999"
    np.testing.assert_allclose(np.asarray(s), np.asarray(xla_s), rtol=1e-6, atol=0.0)


def test_attn_gate_fp8_quant_interpret_parity_cpu(tpu_vmem: int) -> None:
    m, k, zero_row = 512, 2048, 5
    k1, k2 = jax.random.split(jax.random.key(31), 2)
    attn_out = jax.random.normal(k1, (m, k), jnp.float32).astype(jnp.bfloat16)
    gate = jax.random.normal(k2, (m, k), jnp.float32).astype(jnp.bfloat16)
    attn_out = attn_out.at[zero_row].set(0.0)

    orig_pallas = kernel.pl.pallas_call

    def _interp(*args, **kwargs):
        kwargs["interpret"] = True
        return orig_pallas(*args, **kwargs)

    with mock.patch.object(kernel.pl, "pallas_call", side_effect=_interp) as spy:
        q, s = kernel.fused_attn_gate_fp8_quant(
            attn_out, gate, _FP8, vmem_capacity_bytes=tpu_vmem
        )
    assert spy.call_count == 1
    ref_q_u8, ref_s = _np_attn_gate_fp8_quant(attn_out, gate)
    assert q.dtype == _FP8 and q.shape == (m, k)
    assert s.dtype == jnp.float32 and s.shape == (m, 1)
    assert float(s[zero_row, 0]) == 1.0
    assert bool(jnp.all(q[zero_row].astype(jnp.float32) == 0.0))
    exact = float(np.mean(np.asarray(q.view(jnp.uint8)) == ref_q_u8))
    assert exact >= 0.999, f"exact bit match {exact:.6f} < 0.999"
    np.testing.assert_allclose(np.asarray(s), ref_s, rtol=1e-6, atol=0.0)

    xla_q, xla_s = kernel._xla_attn_gate_fp8_quant(attn_out, gate, _FP8)
    np.testing.assert_array_equal(
        np.asarray(q.view(jnp.uint8)), np.asarray(xla_q.view(jnp.uint8))
    )
    np.testing.assert_array_equal(np.asarray(s), np.asarray(xla_s))


def test_gated_fp8_decode_and_unaligned_fallback_cpu(tpu_vmem: int) -> None:
    x = jax.random.normal(jax.random.key(7), (64, 16, 128), jnp.float32).astype(
        jnp.bfloat16
    )
    z = jax.random.normal(jax.random.key(8), (64, 16, 128), jnp.float32).astype(
        jnp.bfloat16
    )
    g = jax.random.normal(jax.random.key(9), (128,), jnp.float32)
    with mock.patch.object(
        kernel.pl, "pallas_call", side_effect=AssertionError("must not call Pallas")
    ):
        q1, s1 = kernel.fused_rmsnorm_gated_fp8_quant(
            x, z, g, _FP8, vmem_capacity_bytes=tpu_vmem
        )
        q2, s2 = kernel.fused_attn_gate_fp8_quant(
            x.reshape(64, 2048), z.reshape(64, 2048), _FP8, vmem_capacity_bytes=tpu_vmem
        )
        # Unaligned head_dim (d=64) at M >= min_tokens also stays on XLA fallback.
        x_small_d = jnp.ones((512, 8, 64), dtype=jnp.bfloat16)
        g_small_d = jnp.ones((64,), dtype=jnp.float32)
        q3, s3 = kernel.fused_rmsnorm_gated_fp8_quant(
            x_small_d, x_small_d, g_small_d, _FP8, vmem_capacity_bytes=tpu_vmem
        )
        # VMEM capacity too small for any tile falls back to XLA cleanly.
        q4, s4 = kernel.fused_attn_gate_fp8_quant(
            jnp.ones((512, 2048), dtype=jnp.bfloat16),
            jnp.ones((512, 2048), dtype=jnp.bfloat16),
            _FP8,
            vmem_capacity_bytes=1024,
        )
    assert q1.shape == (64, 2048) and s1.shape == (64, 1)
    assert q2.shape == (64, 2048) and s2.shape == (64, 1)
    assert q3.shape == (512, 512) and s3.shape == (512, 1)
    assert q4.shape == (512, 2048) and s4.shape == (512, 1)


def test_gated_fp8_input_validation_cpu(tpu_vmem: int) -> None:
    x3 = jnp.zeros((512, 16, 128), dtype=jnp.bfloat16)
    g = jnp.ones((128,), dtype=jnp.float32)
    with pytest.raises(ValueError, match="3D bf16"):
        kernel.fused_rmsnorm_gated_fp8_quant(
            x3.astype(jnp.float32),
            x3.astype(jnp.float32),
            g,
            vmem_capacity_bytes=tpu_vmem,
        )
    with pytest.raises(ValueError, match="gamma"):
        kernel.fused_rmsnorm_gated_fp8_quant(
            x3, x3, jnp.ones((64,), dtype=jnp.float32), vmem_capacity_bytes=tpu_vmem
        )
    with pytest.raises(ValueError, match="vmem_capacity_bytes"):
        kernel.fused_rmsnorm_gated_fp8_quant(x3, x3, g, vmem_capacity_bytes=-1)

    x2 = jnp.zeros((512, 2048), dtype=jnp.bfloat16)
    with pytest.raises(ValueError, match="2D bf16"):
        kernel.fused_attn_gate_fp8_quant(
            x2, x2.astype(jnp.float32), vmem_capacity_bytes=tpu_vmem
        )
    with pytest.raises(ValueError, match="vmem_capacity_bytes"):
        kernel.fused_attn_gate_fp8_quant(x2, x2, vmem_capacity_bytes=-1)


def test_gated_fp8_jax_export_lowering_cpu() -> None:
    m, h, d = 512, 16, 128
    x_struct = jax.ShapeDtypeStruct((m, h, d), jnp.bfloat16)
    z_struct = jax.ShapeDtypeStruct((m, h, d), jnp.bfloat16)
    g_struct = jax.ShapeDtypeStruct((d,), jnp.bfloat16)

    mesh = AbstractMesh((), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu"))
    with use_abstract_mesh(mesh):
        gdn_mlir = export.export(
            jax.jit(
                lambda x, z, g: kernel.fused_rmsnorm_gated_fp8_quant(x, z, g, _FP8)
            ),
            platforms=("tpu",),
        )(x_struct, z_struct, g_struct).mlir_module()
    assert "tpu_custom_call" in gdn_mlir

    attn_struct = jax.ShapeDtypeStruct((m, h * d), jnp.bfloat16)
    with use_abstract_mesh(mesh):
        attn_mlir = export.export(
            jax.jit(lambda a, gate: kernel.fused_attn_gate_fp8_quant(a, gate, _FP8)),
            platforms=("tpu",),
        )(attn_struct, attn_struct).mlir_module()
    assert "tpu_custom_call" in attn_mlir


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    ("use_sigmoid", "gamma_dtype"),
    [(False, jnp.bfloat16), (True, jnp.float32)],
)
def test_pallas_rmsnorm_gated_fp8_parity_tpu(
    use_sigmoid: bool, gamma_dtype: jnp.dtype
) -> None:
    """Multi-tile bucket runs Pallas on TPU and matches NumPy f32 + zero row."""
    if jax.default_backend() != "tpu":
        pytest.skip("requires TPU")
    vmem = int(pltpu.get_tpu_info().vmem_capacity_bytes)
    m, h, d, zero_row = 1024, 16, 128, 7
    bm = kernel.select_block_m(m, h * d, vmem, gamma_bytes=4 * d)
    assert bm is not None and m > bm

    k1, k2, k3 = jax.random.split(jax.random.key(41 + int(use_sigmoid)), 3)
    x = jax.random.normal(k1, (m, h, d), jnp.float32).astype(jnp.bfloat16)
    x = x.at[zero_row].set(0.0)
    z = jax.random.normal(k2, (m, h, d), jnp.float32).astype(jnp.bfloat16)
    gamma = (0.8 + 0.2 * jax.random.normal(k3, (d,), jnp.float32)).astype(gamma_dtype)

    with mock.patch.object(
        kernel.pl, "pallas_call", wraps=kernel.pl.pallas_call
    ) as spy:
        q, s = jax.jit(
            lambda xi, zi, gi: kernel.fused_rmsnorm_gated_fp8_quant(
                xi,
                zi,
                gi,
                _FP8,
                eps=1e-6,
                use_sigmoid=use_sigmoid,
                vmem_capacity_bytes=vmem,
            )
        )(x, z, gamma)
    assert spy.call_count == 1
    ref_q_u8, ref_s = _np_rmsnorm_gated_fp8_quant(
        x, z, gamma, eps=1e-6, use_sigmoid=use_sigmoid
    )
    assert float(s[zero_row, 0]) == 1.0
    assert bool(jnp.all(q[zero_row].astype(jnp.float32) == 0.0))
    assert not bool(jnp.any(jnp.isnan(q.astype(jnp.float32))))
    q_deq = np.asarray(q.astype(jnp.float32)) * np.asarray(s)
    ref_deq = np.asarray(jnp.asarray(ref_q_u8).view(_FP8).astype(jnp.float32)) * ref_s
    cos = float(
        np.sum(q_deq * ref_deq) / (np.linalg.norm(q_deq) * np.linalg.norm(ref_deq))
    )
    rms_rel = float(np.linalg.norm(q_deq - ref_deq) / np.linalg.norm(ref_deq))
    assert cos > 0.9999, f"cos={cos:.6f}"
    assert rms_rel < 0.005, f"rms_rel={rms_rel:.6f}"
    np.testing.assert_allclose(np.asarray(s), ref_s, rtol=1e-3, atol=1e-6)


@pytest.mark.tpu_test
def test_pallas_attn_gate_fp8_parity_tpu() -> None:
    """Admitted multi-tile bucket runs attn-gate Pallas on TPU and handles zero row."""
    if jax.default_backend() != "tpu":
        pytest.skip("requires TPU")
    vmem = int(pltpu.get_tpu_info().vmem_capacity_bytes)
    m, k, zero_row = 1024, 2048, 11
    bm = kernel.select_block_m(m, k, vmem, gamma_bytes=0)
    assert bm is not None and m > bm

    k1, k2 = jax.random.split(jax.random.key(53), 2)
    attn_out = jax.random.normal(k1, (m, k), jnp.float32).astype(jnp.bfloat16)
    attn_out = attn_out.at[zero_row].set(0.0)
    gate = jax.random.normal(k2, (m, k), jnp.float32).astype(jnp.bfloat16)

    with mock.patch.object(
        kernel.pl, "pallas_call", wraps=kernel.pl.pallas_call
    ) as spy:
        q, s = jax.jit(
            lambda ai, gi: kernel.fused_attn_gate_fp8_quant(
                ai, gi, _FP8, vmem_capacity_bytes=vmem
            )
        )(attn_out, gate)
    assert spy.call_count == 1
    ref_q_u8, ref_s = _np_attn_gate_fp8_quant(attn_out, gate)
    assert float(s[zero_row, 0]) == 1.0
    assert bool(jnp.all(q[zero_row].astype(jnp.float32) == 0.0))
    assert not bool(jnp.any(jnp.isnan(q.astype(jnp.float32))))
    q_deq = np.asarray(q.astype(jnp.float32)) * np.asarray(s)
    ref_deq = np.asarray(jnp.asarray(ref_q_u8).view(_FP8).astype(jnp.float32)) * ref_s
    cos = float(
        np.sum(q_deq * ref_deq) / (np.linalg.norm(q_deq) * np.linalg.norm(ref_deq))
    )
    rms_rel = float(np.linalg.norm(q_deq - ref_deq) / np.linalg.norm(ref_deq))
    assert cos > 0.9999, f"cos={cos:.6f}"
    assert rms_rel < 0.005, f"rms_rel={rms_rel:.6f}"
    np.testing.assert_allclose(np.asarray(s), ref_s, rtol=1e-3, atol=1e-6)
