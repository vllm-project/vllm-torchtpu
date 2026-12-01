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
"""Unit tests for W4A8 INT4/FP4 MoE requantization and MTP FP8 preservation."""

from unittest.mock import patch

import jax.numpy as jnp
import numpy as np
import pytest
import torch
from jax import lax

import vllm_torchtpu.envs as envs
from vllm_torchtpu.layers.adapter.quantization import fp8 as fp8_mod


def _unpack_s32_int4(w_packed: torch.Tensor) -> np.ndarray:
    """Unpack int32-packed K-major int4 [E, K // 8, N] -> signed int8 [E, K, N]."""
    arr = w_packed.cpu().numpy().astype(np.uint32)
    nibbles = (
        (arr[:, :, None, :] >> (np.arange(8, dtype=np.uint32)[None, None, :, None] * 4))
        & 0xF
    ).astype(np.int8)
    signed = np.where(nibbles >= 8, nibbles - 16, nibbles)
    e, k8, _, n = signed.shape
    return signed.reshape(e, k8 * 8, n)


def test_int4_symmetric_quantization_math_and_s32_pack(monkeypatch):
    torch.manual_seed(0)
    experts, out_dim, in_dim, block_size = 2, 256, 256, 128
    w_fp32 = torch.randn(experts, out_dim, in_dim, dtype=torch.float32) * 3.5
    # Include an exact zero block to check division-by-zero protection.
    w_fp32[0, 0, :block_size] = 0.0

    monkeypatch.setattr(envs, "USE_ROUTING_MOE", False, raising=False)
    w_packed, w_scale = fp8_mod._quantize_and_format_single_moe_weight(
        w_fp32,
        name="w2",
        quant_dtype=torch.int8,
        block_size=block_size,
        desired_quant_dtype="int4",
    )

    assert w_packed.dtype == torch.int32
    assert w_packed.shape == (experts, in_dim // 8, out_dim)
    assert w_scale.dtype == torch.float32
    assert w_scale.shape == (experts, in_dim // block_size, 1, out_dim)

    q_s4 = _unpack_s32_int4(w_packed)
    assert q_s4.min() >= -8 and q_s4.max() <= 7
    np.testing.assert_array_equal(q_s4[0, :block_size, 0], 0)
    assert float(w_scale[0, 0, 0, 0]) == 0.0

    # Reconstructed dequantized weight closely matches the input.
    scale_np = w_scale.cpu().numpy()[:, :, 0, :]  # [E, num_blocks, N]
    deq = (
        q_s4.reshape(experts, in_dim // block_size, block_size, out_dim)
        * scale_np[:, :, None, :]
    ).reshape(experts, in_dim, out_dim)
    want_kmajor = w_fp32.transpose(1, 2).numpy()
    rel_err = np.linalg.norm(deq - want_kmajor) / np.linalg.norm(want_kmajor)
    assert rel_err < 0.12


def test_int4_zero_copy_fp4_carrier_roundtrip():
    if not hasattr(torch, "float4_e2m1fn_x2"):
        pytest.skip("torch.float4_e2m1fn_x2 not available in this torch build")

    vals = np.arange(-8, 8, dtype=np.int8)
    # Shape [2, 16, 128]: even last dim for x2 byte packing.
    grid = np.resize(vals, (2, 16, 128))
    q_i8 = torch.from_numpy(grid)
    carrier = fp8_mod._load_kmajor_int4_as_fp4_carrier(q_i8)
    assert carrier.dtype == torch.float4_e2m1fn_x2
    assert carrier.shape == (2, 16, 64)

    # Verify both CPU carrier packing and JAX _to_f4_carrier bitcast agree.
    raw_u8 = carrier.view(torch.uint8).cpu().numpy()
    jax_f4 = lax.bitcast_convert_type(
        jnp.asarray(grid, dtype=jnp.int4), jnp.float4_e2m1fn
    )
    jax_u8 = np.asarray(
        lax.bitcast_convert_type(jax_f4.reshape(2, 16, 64, 2), jnp.uint8)
    )
    np.testing.assert_array_equal(raw_u8, jax_u8)

    low = (raw_u8 & 0xF).astype(np.int8)
    high = ((raw_u8 >> 4) & 0xF).astype(np.int8)
    low = np.where(low >= 8, low - 16, low)
    high = np.where(high >= 8, high - 16, high)
    unpacked = np.stack([low, high], axis=-1).reshape(2, 16, 128)
    np.testing.assert_array_equal(unpacked, grid)


def test_int4_rejects_unaligned_contracting_dim():
    w_bad = torch.randn(1, 256, 12, dtype=torch.float32)
    with pytest.raises(ValueError, match="divisible by 8"):
        fp8_mod._quantize_and_format_single_moe_weight(
            w_bad,
            name="w13",
            quant_dtype=torch.int8,
            block_size=12,
            desired_quant_dtype="int4",
        )


@pytest.mark.parametrize(
    "prefix, is_mtp",
    [
        ("mtp.layers.0.mlp.experts", True),
        ("language_model.mtp.layers.0.mlp.experts", True),
        ("model.layers.0.mlp.experts", False),
        ("model.layers.47.mlp.experts", False),
        ("", False),
    ],
)
def test_is_mtp_prefix(prefix: str, is_mtp: bool):
    assert fp8_mod._is_mtp_prefix(prefix) is is_mtp


def test_mtp_moe_stays_fp8_by_default_and_honors_override():
    with (
        patch.object(envs, "MOE_REQUANTIZE_WEIGHT_DTYPE", "int4"),
        patch.object(envs, "MOE_REQUANTIZE_BLOCK_SIZE", 128),
        patch.object(envs, "VLLM_TPU_MOE_REQUANT_MTP", False),
    ):
        main_cfg = fp8_mod._get_moe_quant_config(
            "test", layer_prefix="model.layers.0.mlp.experts"
        )
        mtp_cfg = fp8_mod._get_moe_quant_config(
            "test", layer_prefix="mtp.layers.0.mlp.experts"
        )
        assert main_cfg == ("int4", torch.int8, 128)
        assert mtp_cfg == ("float8_e4m3fn", torch.float8_e4m3fn, None)

    with (
        patch.object(envs, "MOE_REQUANTIZE_WEIGHT_DTYPE", "int4"),
        patch.object(envs, "MOE_REQUANTIZE_BLOCK_SIZE", 128),
        patch.object(envs, "VLLM_TPU_MOE_REQUANT_MTP", True),
    ):
        mtp_override_cfg = fp8_mod._get_moe_quant_config(
            "test", layer_prefix="mtp.layers.0.mlp.experts"
        )
        assert mtp_override_cfg == ("int4", torch.int8, 128)


def test_int4_w2_whole_width_block_fallback(monkeypatch):
    monkeypatch.setattr(envs, "USE_ROUTING_MOE", False, raising=False)
    monkeypatch.setenv("MOE_REQUANTIZE_INT4_CLIP_SEARCH", "0")
    torch.manual_seed(0)
    # w2 contracting dim K=384 is not divisible by block_size=512; falls back to 1.
    w = torch.randn(4, 256, 384, dtype=torch.bfloat16)
    q, s = fp8_mod._quantize_and_format_single_moe_weight(
        w,
        quant_dtype=torch.int8,
        desired_quant_dtype="int4",
        block_size=512,
        name="w2",
    )
    assert s.shape == (4, 1, 1, 256)
    assert q.dtype == torch.int32 and q.shape == (4, 384 // 8, 256)


def test_int4_mse_clip_search_reduces_outlier_error(monkeypatch):
    monkeypatch.setattr(envs, "USE_ROUTING_MOE", False, raising=False)
    torch.manual_seed(7)
    w = torch.randn(4, 16, 512, dtype=torch.bfloat16) * 0.1
    # Inject a single large outlier per row to trigger abs-max scale bloat.
    w[:, :, 0] = 3.5

    monkeypatch.setenv("MOE_REQUANTIZE_INT4_CLIP_SEARCH", "0")
    _, s_rtn = fp8_mod._quantize_and_format_single_moe_weight(
        w.clone(),
        quant_dtype=torch.int8,
        desired_quant_dtype="int4",
        block_size=512,
        name="w13",
    )
    monkeypatch.setenv("MOE_REQUANTIZE_INT4_CLIP_SEARCH", "1")
    _, s_clip = fp8_mod._quantize_and_format_single_moe_weight(
        w.clone(),
        quant_dtype=torch.int8,
        desired_quant_dtype="int4",
        block_size=512,
        name="w13",
    )
    # Clipped scales must be strictly smaller than naive abs-max scales on outlier rows.
    assert float(s_clip.mean()) < float(s_rtn.mean()) * 0.90
