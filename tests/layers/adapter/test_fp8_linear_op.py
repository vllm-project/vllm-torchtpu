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
"""Tests for `fp8_linear_op` custom ops on CPU and TPU."""

import jax
import jax.experimental.pallas.tpu as pltpu
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from jax import export
from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh
from torch._subclasses.fake_tensor import FakeTensorMode

from vllm_torchtpu.kernels import gated_fp8
from vllm_torchtpu.layers.adapter import linear_common
from vllm_torchtpu.layers.adapter.custom_ops import fp8_linear_op


@pytest.mark.parametrize(
    "x",
    [
        torch.zeros((2, 4, 8), dtype=torch.bfloat16),
        torch.zeros((4, 8), dtype=torch.float32),
    ],
    ids=["non_2d", "non_bf16"],
)
def test_quantize_fp8_activations_rejects_non_2d_or_non_bf16(x: torch.Tensor) -> None:
    with pytest.raises(ValueError, match="2-D bfloat16"):
        fp8_linear_op.quantize_fp8_activations(x)


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"x_q": torch.zeros((1, 4, 8), dtype=torch.uint8)}, "2-D uint8 x_q"),
        ({"x_q": torch.zeros((4, 8), dtype=torch.bfloat16)}, "2-D uint8 x_q"),
        # 1-D x_scale of length m would otherwise broadcast across columns when
        # m == n.
        (
            {"x_scale": torch.ones((4,), dtype=torch.float32)},
            r"float32 x_scale of shape \(4, 1\)",
        ),
        (
            {"x_scale": torch.ones((4, 1), dtype=torch.bfloat16)},
            r"float32 x_scale of shape \(4, 1\)",
        ),
        (
            {"x_scale": torch.ones((3, 1), dtype=torch.float32)},
            r"float32 x_scale of shape \(4, 1\)",
        ),
        (
            {"x_scale": torch.ones((4, 2), dtype=torch.float32)},
            r"float32 x_scale of shape \(4, 1\)",
        ),
        (
            {"weight": torch.zeros((6, 4), dtype=torch.float8_e4m3fn)},
            r"shape\[0\] == x_q\.shape\[1\]",
        ),
        ({"weight": torch.zeros((8,), dtype=torch.float8_e4m3fn)}, "2-D weight"),
    ],
    ids=[
        "x_q_ndim",
        "x_q_dtype",
        "x_scale_1d",
        "x_scale_dtype",
        "x_scale_rows",
        "x_scale_cols",
        "weight_k",
        "weight_ndim",
    ],
)
def test_prequantized_fp8_matmul_validates_inputs(
    overrides: dict[str, torch.Tensor], match: str
) -> None:
    args = {
        "x_q": torch.zeros((4, 8), dtype=torch.uint8),
        "x_scale": torch.ones((4, 1), dtype=torch.float32),
        "weight": torch.zeros((8, 4), dtype=torch.float8_e4m3fn),
        "weight_scale": torch.ones((4,), dtype=torch.float32),
    } | overrides
    with pytest.raises(ValueError, match=match):
        fp8_linear_op.prequantized_fp8_matmul(**args)


@pytest.mark.tpu_test
def test_fp8_linear_custom_ops_match_quantized_matmul() -> None:
    """Sharded FP8 quantize + pre-quantized matmul match the fused FP8 matmul."""
    fp8_linear_op.register_fp8_linear_ops()
    gen = torch.Generator().manual_seed(7)
    x_cpu = (torch.randn((32, 64), generator=gen) * 3.0).to(torch.bfloat16)
    x_cpu[5] = 0
    w_cpu = torch.randn((64, 48), generator=gen).to(torch.float8_e4m3fn)
    ws_cpu = torch.rand((48,), generator=gen, dtype=torch.float32) * 0.09 + 0.01

    x_tpu = x_cpu.to("tpu")
    w_tpu = w_cpu.to("tpu")
    ws_tpu = ws_cpu.to("tpu")

    shards = [
        fp8_linear_op.quantize_fp8_activations(s) for s in torch.chunk(x_tpu, 4, dim=0)
    ]
    x_q = torch.cat([q for q, _ in shards], dim=0)
    x_scale = torch.cat([s for _, s in shards], dim=0)
    assert x_q.dtype == torch.uint8 and x_q.shape == (32, 64)
    assert x_scale.dtype == torch.float32 and x_scale.shape == (32, 1)

    out = fp8_linear_op.prequantized_fp8_matmul(x_q, x_scale, w_tpu, ws_tpu)
    fused = linear_common.quantized_matmul(x_tpu, w_tpu, ws_tpu, w8a16_max_rows=0)
    assert torch.equal(out.cpu(), fused.cpu())


@pytest.mark.parametrize(
    ("x", "z", "gamma", "match"),
    [
        (
            torch.zeros((4, 128), dtype=torch.bfloat16),
            torch.zeros((4, 128), dtype=torch.bfloat16),
            torch.ones((128,), dtype=torch.bfloat16),
            "3-D bfloat16",
        ),
        (
            torch.zeros((4, 2, 128), dtype=torch.float32),
            torch.zeros((4, 2, 128), dtype=torch.float32),
            torch.ones((128,), dtype=torch.float32),
            "3-D bfloat16",
        ),
        (
            torch.zeros((4, 2, 128), dtype=torch.bfloat16),
            torch.zeros((4, 3, 128), dtype=torch.bfloat16),
            torch.ones((128,), dtype=torch.bfloat16),
            "3-D bfloat16",
        ),
        (
            torch.zeros((4, 2, 128), dtype=torch.bfloat16),
            torch.zeros((4, 2, 128), dtype=torch.bfloat16),
            torch.ones((64,), dtype=torch.bfloat16),
            r"shape \(128,\)",
        ),
        (
            torch.zeros((4, 2, 128), dtype=torch.bfloat16),
            torch.zeros((4, 2, 128), dtype=torch.bfloat16),
            torch.ones((128,), dtype=torch.float16),
            r"bfloat16/float32 gamma",
        ),
    ],
    ids=["x_non_3d", "x_non_bf16", "z_mismatch", "gamma_shape", "gamma_dtype"],
)
def test_rmsnorm_gated_fp8_quant_validates_inputs(
    x: torch.Tensor,
    z: torch.Tensor,
    gamma: torch.Tensor,
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        fp8_linear_op.rmsnorm_gated_fp8_quant(x, z, gamma)


@pytest.mark.parametrize(
    ("attn_out", "gate", "match"),
    [
        (
            torch.zeros((2, 4, 128), dtype=torch.bfloat16),
            torch.zeros((2, 4, 128), dtype=torch.bfloat16),
            "2-D bfloat16",
        ),
        (
            torch.zeros((4, 128), dtype=torch.float32),
            torch.zeros((4, 128), dtype=torch.float32),
            "2-D bfloat16",
        ),
        (
            torch.zeros((4, 128), dtype=torch.bfloat16),
            torch.zeros((4, 64), dtype=torch.bfloat16),
            "2-D bfloat16",
        ),
        (
            torch.zeros((4, 128), dtype=torch.bfloat16),
            torch.zeros((2, 128), dtype=torch.bfloat16),
            "2-D bfloat16",
        ),
        (
            torch.zeros((4, 128), dtype=torch.bfloat16),
            torch.zeros((4, 128), dtype=torch.float32),
            "2-D bfloat16",
        ),
    ],
    ids=["non_2d", "non_bf16", "k_mismatch", "m_mismatch", "gate_dtype"],
)
def test_attn_gate_fp8_quant_validates_inputs(
    attn_out: torch.Tensor,
    gate: torch.Tensor,
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        fp8_linear_op.attn_gate_fp8_quant(attn_out, gate)


def test_register_gated_fp8_ops_fake_and_idempotent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registered: list[tuple[str, object]] = []

    class _FakeOp:
        def __init__(self, name: str, fn: object) -> None:
            self.name = name
            self.fn = fn
            self.fake_fn = None
            self.calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

        def register_fake(self, fn: object) -> None:
            self.fake_fn = fn

        def __call__(self, *args, **kwargs):
            self.calls.append((args, kwargs))
            assert self.fake_fn is not None
            return self.fake_fn(*args, **kwargs)

    def _fake_jax_op(name: str, fn: object) -> _FakeOp:
        op = _FakeOp(name, fn)
        registered.append((name, op))
        return op

    monkeypatch.setattr(fp8_linear_op, "_gated_ops", {})
    monkeypatch.setattr(fp8_linear_op.pallas, "jax_op", _fake_jax_op)

    fp8_linear_op.register_gated_fp8_ops()
    assert [name for name, _ in registered] == [
        "pallas::fp8_rmsnorm_gated_quant",
        "pallas::fp8_attn_gate_quant",
    ]
    # Second call is a no-op.
    fp8_linear_op.register_gated_fp8_ops()
    assert len(registered) == 2

    with FakeTensorMode():
        x = torch.empty((16, 8, 128), dtype=torch.bfloat16)
        z = torch.empty((16, 8, 128), dtype=torch.bfloat16)
        gamma = torch.empty((128,), dtype=torch.bfloat16)
        q1, s1 = fp8_linear_op.rmsnorm_gated_fp8_quant(x, z, gamma)
        assert q1.shape == (16, 1024) and q1.dtype == torch.uint8
        assert s1.shape == (16, 1) and s1.dtype == torch.float32
        rmsnorm_args, rmsnorm_kwargs = registered[0][1].calls[-1]
        assert rmsnorm_kwargs == {}
        assert (
            rmsnorm_args[0] is x
            and rmsnorm_args[1] is z
            and rmsnorm_args[2] is gamma
            and rmsnorm_args[3] == 1e-6
            and rmsnorm_args[4] is False
        )

        a = torch.empty((16, 1024), dtype=torch.bfloat16)
        g = torch.empty((16, 1024), dtype=torch.bfloat16)
        q2, s2 = fp8_linear_op.attn_gate_fp8_quant(a, g)
        assert q2.shape == (16, 1024) and q2.dtype == torch.uint8
        assert s2.shape == (16, 1) and s2.dtype == torch.float32
        attn_args, attn_kwargs = registered[1][1].calls[-1]
        assert attn_kwargs == {}
        assert attn_args[0] is a and attn_args[1] is g


def test_gated_fp8_custom_op_fake_registrations() -> None:
    """Real custom ops register cleanly and trace on meta tensors."""
    fp8_linear_op.register_gated_fp8_ops()
    x = torch.empty((16, 8, 128), dtype=torch.bfloat16, device="meta")
    z = torch.empty((16, 8, 128), dtype=torch.bfloat16, device="meta")
    gamma = torch.empty((128,), dtype=torch.bfloat16, device="meta")
    q1, s1 = fp8_linear_op.rmsnorm_gated_fp8_quant(x, z, gamma)
    assert (q1.shape, q1.dtype, q1.device.type) == ((16, 1024), torch.uint8, "meta")
    assert (s1.shape, s1.dtype, s1.device.type) == ((16, 1), torch.float32, "meta")

    a = torch.empty((16, 1024), dtype=torch.bfloat16, device="meta")
    g = torch.empty((16, 1024), dtype=torch.bfloat16, device="meta")
    q2, s2 = fp8_linear_op.attn_gate_fp8_quant(a, g)
    assert (q2.shape, q2.dtype, q2.device.type) == ((16, 1024), torch.uint8, "meta")
    assert (s2.shape, s2.dtype, s2.device.type) == ((16, 1), torch.float32, "meta")


def test_gated_fp8_jax_bridges_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    v7x_info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(gated_fp8.pltpu, "get_tpu_info", lambda: v7x_info)

    m, h, d = 64, 4, 128
    x = jax.random.normal(jax.random.key(1), (m, h, d), jnp.float32).astype(
        jnp.bfloat16
    )
    z = jax.random.normal(jax.random.key(2), (m, h, d), jnp.float32).astype(
        jnp.bfloat16
    )
    gamma = jnp.ones((d,), dtype=jnp.float32)

    q_u8, s = fp8_linear_op._rmsnorm_gated_fp8_quant_jax(
        x, z, gamma, eps=1e-6, use_sigmoid=True
    )
    ref_q, ref_s = gated_fp8.fused_rmsnorm_gated_fp8_quant(
        x, z, gamma, jnp.float8_e4m3fn, eps=1e-6, use_sigmoid=True
    )
    assert q_u8.dtype == jnp.uint8 and q_u8.shape == (m, h * d)
    np.testing.assert_array_equal(
        np.asarray(q_u8), np.asarray(jax.lax.bitcast_convert_type(ref_q, jnp.uint8))
    )
    np.testing.assert_array_equal(np.asarray(s), np.asarray(ref_s))

    attn_out = x.reshape(m, h * d)
    gate = z.reshape(m, h * d)
    aq_u8, as_ = fp8_linear_op._attn_gate_fp8_quant_jax(attn_out, gate)
    ref_aq, ref_as = gated_fp8.fused_attn_gate_fp8_quant(
        attn_out, gate, jnp.float8_e4m3fn
    )
    assert aq_u8.dtype == jnp.uint8 and aq_u8.shape == (m, h * d)
    np.testing.assert_array_equal(
        np.asarray(aq_u8), np.asarray(jax.lax.bitcast_convert_type(ref_aq, jnp.uint8))
    )
    np.testing.assert_array_equal(np.asarray(as_), np.asarray(ref_as))

    # Also verify StableHLO export of the JAX bridge functions targeting TPU7x.
    mesh = AbstractMesh((), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu"))
    with use_abstract_mesh(mesh):
        hlo_gdn = export.export(
            jax.jit(fp8_linear_op._rmsnorm_gated_fp8_quant_jax, static_argnums=(3, 4)),
            platforms=("tpu",),
        )(
            jax.ShapeDtypeStruct((512, h, d), jnp.bfloat16),
            jax.ShapeDtypeStruct((512, h, d), jnp.bfloat16),
            jax.ShapeDtypeStruct((d,), jnp.float32),
            1e-6,
            False,
        ).mlir_module()
    assert "tpu_custom_call" in hlo_gdn

    with use_abstract_mesh(mesh):
        hlo_attn = export.export(
            jax.jit(fp8_linear_op._attn_gate_fp8_quant_jax),
            platforms=("tpu",),
        )(
            jax.ShapeDtypeStruct((512, h * d), jnp.bfloat16),
            jax.ShapeDtypeStruct((512, h * d), jnp.bfloat16),
        ).mlir_module()
    assert "tpu_custom_call" in hlo_attn
