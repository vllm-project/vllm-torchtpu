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
"""Unit tests for `fused_norm_quant_op` (VllmRMSNorm, Gemma, prequant ring)."""

from unittest import mock

import pytest
import torch

from vllm_torchtpu.layers.adapter import linear_common, prequant_registry
from vllm_torchtpu.layers.adapter.custom_ops import fused_norm_quant_op as op
from vllm_torchtpu.weight_sync import manifest_generator


@pytest.fixture(autouse=True)
def _clean_prequant_ring():
    prequant_registry.clear_prequantized()
    yield
    prequant_registry.clear_prequantized()


def test_prequant_ring_lookup_and_eviction():
    keys = [torch.zeros((4, 8), dtype=torch.bfloat16) for _ in range(5)]
    for i, k in enumerate(keys):
        x_q = torch.zeros((4, 8), dtype=torch.float8_e4m3fn)
        x_s = torch.full((4, 1), float(i + 1), dtype=torch.float32)
        op.register_prequantized(k, x_q, x_s, torch.bfloat16)

    # Ring capacity is 4, so keys[0] was evicted while keys[1..4] remain.
    assert op.lookup_prequantized(keys[0], torch.float8_e4m3fn) is None
    for i in range(1, 5):
        hit = op.lookup_prequantized(keys[i], torch.float8_e4m3fn)
        assert hit is not None
        assert float(hit[1][0, 0]) == float(i + 1)
        assert hit[2] == torch.bfloat16
        # Mismatched target dtype must miss.
        assert op.lookup_prequantized(keys[i], torch.int8) is None


def test_manifest_generator_whitelists_oot_norms():
    assert "VllmRMSNorm" in manifest_generator._NORM_CLASSES
    assert "VllmGemmaRMSNorm" in manifest_generator._NORM_CLASSES


def test_can_fuse_norm_tensor_gating():
    t_ok = torch.zeros((16, 1024), dtype=torch.bfloat16)
    t_small_k = torch.zeros((16, 512), dtype=torch.bfloat16)
    t_unaligned_k = torch.zeros((16, 1088), dtype=torch.bfloat16)
    t_f32 = torch.zeros((16, 1024), dtype=torch.float32)
    t_3d = torch.zeros((2, 8, 1024), dtype=torch.bfloat16)

    with mock.patch.object(
        prequant_registry.envs, "VLLM_TPU_FUSE_NORM_QUANT", False
    ):
        assert not op._can_fuse_norm_tensor(t_ok)

    with mock.patch.object(
        prequant_registry.envs, "VLLM_TPU_FUSE_NORM_QUANT", True
    ):
        assert op._can_fuse_norm_tensor(t_ok)
        assert not op._can_fuse_norm_tensor(t_small_k)
        assert not op._can_fuse_norm_tensor(t_unaligned_k)
        assert not op._can_fuse_norm_tensor(t_f32)
        assert not op._can_fuse_norm_tensor(t_3d)


@pytest.mark.parametrize(
    "gamma_offset,cls",
    [(0.0, op.VllmRMSNorm), (1.0, op.VllmGemmaRMSNorm)],
)
def test_oot_norm_dispatches_to_fused_op_when_enabled(gamma_offset, cls):
    norm = cls(1024, eps=1e-6)
    x = torch.randn((16, 1024), dtype=torch.bfloat16)
    res = torch.randn((16, 1024), dtype=torch.bfloat16)
    fake_q = torch.zeros((16, 1024), dtype=torch.float8_e4m3fn)
    fake_s = torch.ones((16, 1), dtype=torch.float32)
    fake_res_out = x + res
    fake_normed = torch.randn((16, 1024), dtype=torch.bfloat16)

    with (
        mock.patch.object(
            prequant_registry.envs, "VLLM_TPU_FUSE_NORM_QUANT", True
        ),
        mock.patch.object(
            op,
            "fused_add_rms_norm_rowquant_fp8_tpu",
            return_value=(fake_q, fake_s, fake_res_out, fake_normed),
        ) as mock_fused,
    ):
        out, out_res = norm(x, res)
        assert out is fake_normed
        assert out_res is fake_res_out
        mock_fused.assert_called_once()
        assert mock_fused.call_args.kwargs["gamma_offset"] == gamma_offset
        hit = op.lookup_prequantized(out, torch.float8_e4m3fn)
        assert hit is not None
        assert hit[0] is fake_q and hit[1] is fake_s
def test_quantized_matmul_prequant_dispatch_and_gating():
    """Covers hit, flag-off, w8a16 exclusion, dtype miss, and non-bf16."""
    m, k, n = 16, 1024, 64
    x = torch.randn((m, k), dtype=torch.bfloat16)
    x_q = torch.zeros((m, k), dtype=torch.float8_e4m3fn)
    x_s = torch.ones((m, 1), dtype=torch.float32)
    w_q = torch.zeros((k, n), dtype=torch.float8_e4m3fn)
    w_s = torch.ones((n,), dtype=torch.float32)
    prequant_out = torch.full((m, n), 7.0, dtype=torch.bfloat16)
    fallback_out = torch.full((m, n), 3.0, dtype=torch.bfloat16)

    prequant_registry.register_prequantized(x, x_q, x_s, torch.bfloat16)

    with (
        mock.patch.object(
            prequant_registry.envs, "VLLM_TPU_FUSE_NORM_QUANT", True
        ),
        mock.patch.object(
            linear_common,
            "_quantized_matmul_prequant_op",
            return_value=prequant_out,
        ) as mock_pq,
        mock.patch.object(
            linear_common,
            "_get_quantized_matmul_op",
            return_value=mock.MagicMock(return_value=fallback_out),
        ) as mock_fb,
    ):
        # 1. Hit path.
        out = linear_common.quantized_matmul(x, w_q, w_s, w8a16_max_rows=0)
        assert out is prequant_out
        mock_pq.assert_called_once_with(x_q, x_s, w_q, w_s)
        mock_fb.assert_not_called()

        # 2. w8a16 exclusion (0 < m <= w8a16_max_rows) falls back.
        mock_pq.reset_mock()
        out = linear_common.quantized_matmul(x, w_q, w_s, w8a16_max_rows=32)
        assert out is fallback_out
        mock_pq.assert_not_called()

        # 3. Weight dtype mismatch (int8 vs fp8) misses ring and falls back.
        out = linear_common.quantized_matmul(
            x, torch.zeros((k, n), dtype=torch.int8), w_s, w8a16_max_rows=0
        )
        assert out is fallback_out
        mock_pq.assert_not_called()

    # 4. Flag off falls back even with ring populated.
    with (
        mock.patch.object(
            prequant_registry.envs, "VLLM_TPU_FUSE_NORM_QUANT", False
        ),
        mock.patch.object(
            linear_common,
            "_quantized_matmul_prequant_op",
            return_value=prequant_out,
        ) as mock_pq,
        mock.patch.object(
            linear_common,
            "_get_quantized_matmul_op",
            return_value=mock.MagicMock(return_value=fallback_out),
        ),
    ):
        out = linear_common.quantized_matmul(x, w_q, w_s, w8a16_max_rows=0)
        assert out is fallback_out
        mock_pq.assert_not_called()

    # 5. Non-bf16 out_dtype in ring falls back.
    prequant_registry.clear_prequantized()
    prequant_registry.register_prequantized(x, x_q, x_s, torch.float16)
    with (
        mock.patch.object(
            prequant_registry.envs, "VLLM_TPU_FUSE_NORM_QUANT", True
        ),
        mock.patch.object(
            linear_common,
            "_quantized_matmul_prequant_op",
            return_value=prequant_out,
        ) as mock_pq,
        mock.patch.object(
            linear_common,
            "_get_quantized_matmul_op",
            return_value=mock.MagicMock(return_value=fallback_out),
        ),
    ):
        out = linear_common.quantized_matmul(x, w_q, w_s, w8a16_max_rows=0)
        assert out is fallback_out
        mock_pq.assert_not_called()


def test_prequant_ring_traces_fullgraph_under_torch_compile():
    """Identity-keyed ring lookup traces under `torch.compile(fullgraph=True)`."""
    x = torch.randn((8, 16), dtype=torch.bfloat16)
    w = torch.randn((16, 8), dtype=torch.bfloat16)

    def _fn(inp: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        normed = inp * 0.5
        prequant_registry.register_prequantized(
            normed, normed, torch.ones((8, 1)), torch.bfloat16
        )
        hit = prequant_registry.lookup_prequantized(normed, torch.bfloat16)
        assert hit is not None
        return hit[0] @ weight

    compiled = torch.compile(_fn, backend="eager", fullgraph=True)
    out = compiled(x, w)
    torch.testing.assert_close(out, (x * 0.5) @ w)


def test_gdn_output_projection_dispatch_and_fallback():
    """GDN `_apply_output_projection` fuses only for per-channel FP8 weights."""
    from types import SimpleNamespace

    from vllm_torchtpu.layers.adapter.custom_ops.gdn_attention_op import (
        VllmGatedDeltaNetAttention,
    )

    m, h, d = 16, 4, 128
    core_out = torch.randn((m, h * d), dtype=torch.bfloat16)
    z = torch.randn((m, h, d), dtype=torch.bfloat16)
    fake_q = torch.zeros((m, h * d), dtype=torch.float8_e4m3fn)
    fake_s = torch.ones((m, 1), dtype=torch.float32)
    proj_out = torch.randn((m, h * d), dtype=torch.bfloat16)

    def _make_dummy_gdn(scale_ndim: int):
        out_proj = mock.MagicMock(return_value=(proj_out, None))
        out_proj.weight = torch.zeros((h * d, h * d), dtype=torch.float8_e4m3fn)
        out_proj.weight_scale = (
            torch.ones((h * d,), dtype=torch.float32)
            if scale_ndim == 1
            else torch.ones((1, 1, 1, h * d), dtype=torch.float32)
        )
        norm = mock.MagicMock(
            side_effect=lambda x_in, _z: x_in,
            weight=torch.ones((d,), dtype=torch.bfloat16),
            eps=1e-6,
            group_size=None,
            norm_before_gate=True,
            activation="swish",
        )
        return SimpleNamespace(
            num_v_heads=h,
            tp_size=1,
            head_v_dim=d,
            norm=norm,
            out_proj=out_proj,
        )

    # 1. Per-channel FP8 + flag ON -> fused RMSNormGated+FP8 fires.
    gdn_pc = _make_dummy_gdn(scale_ndim=1)
    with (
        mock.patch.object(
            prequant_registry.envs, "VLLM_TPU_FUSE_NORM_QUANT", True
        ),
        mock.patch.object(
            op,
            "fused_rms_norm_gated_rowquant_fp8_tpu",
            return_value=(fake_q, fake_s),
        ) as mock_gated,
    ):
        res = VllmGatedDeltaNetAttention._apply_output_projection(
            gdn_pc, core_out, z, m
        )
        assert res is proj_out
        mock_gated.assert_called_once()
        gdn_pc.norm.assert_not_called()
        assert gdn_pc.out_proj.call_args.args[0] is fake_q

    # 2. Blockwise FP8 (scale_ndim == 4) + flag ON -> safe fallback to self.norm.
    gdn_bw = _make_dummy_gdn(scale_ndim=4)
    with (
        mock.patch.object(
            prequant_registry.envs, "VLLM_TPU_FUSE_NORM_QUANT", True
        ),
        mock.patch.object(
            op, "fused_rms_norm_gated_rowquant_fp8_tpu"
        ) as mock_gated,
    ):
        res = VllmGatedDeltaNetAttention._apply_output_projection(
            gdn_bw, core_out, z, m
        )
        assert res is proj_out
        mock_gated.assert_not_called()
        gdn_bw.norm.assert_called_once()
