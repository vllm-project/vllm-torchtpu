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
"""Unit and TPU parity tests for fused MoE SC permute/unpermute and GMM tiling."""

from __future__ import annotations

import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu.kernels.megablox.gmm_v2 import (
    Dimensions,
    InputConfigs,
    calculate_tiling,
)
from vllm_torchtpu.kernels.megablox.moe_onehot_unpermute import (
    compact_tc_permute_bf16,
)
from vllm_torchtpu.layers.core import fused_moe_gmm


def _fake_v7x_tpu_info():
    return types.SimpleNamespace(
        chip_version=pltpu.ChipVersion.TPU_7X,
        mxu_column_size=256,
        num_lanes=128,
        vmem_capacity_bytes=64 * 1024 * 1024,
        fp8_ops_per_second=1e15,
        int8_ops_per_second=1e15,
        sparse_core=types.SimpleNamespace(num_lanes=16, num_cores=2, num_subcores=16),
        get_sublane_tiling=lambda dtype: 8 * (32 // jax.dtypes.itemsize_bits(dtype)),
    )


def _require_tpu() -> None:
    if jax.default_backend() != "tpu":
        pytest.skip("Requires TPU backend")


@pytest.mark.parametrize(
    "num_rows,num_buckets,skewed",
    [
        (128, 9, False),
        (512, 9, True),
        (1536, 9, False),
        (1536, 33, True),
        (2048, 65, False),
        (4096, 129, True),
    ],
)
def test_counting_sort_positions_matches_stable_argsort(num_rows, num_buckets, skewed):
    rng = np.random.default_rng(42 + num_rows + num_buckets)
    if skewed:
        # Leave several experts with 0 routed tokens and concentrate on hot experts.
        keys = rng.choice([0, 2, num_buckets - 1], size=(num_rows,), p=[0.1, 0.2, 0.7])
    else:
        keys = rng.integers(0, num_buckets, size=(num_rows,), dtype=np.int32)
    keys = keys.astype(np.int32)

    pos, counts = fused_moe_gmm._counting_sort_positions(jnp.asarray(keys), num_buckets)
    assert pos is not None and counts is not None

    expected_order = np.argsort(keys, kind="stable")
    expected_pos = np.empty_like(expected_order)
    expected_pos[expected_order] = np.arange(num_rows, dtype=np.int32)
    expected_counts = np.bincount(keys, minlength=num_buckets).astype(np.int32)

    np.testing.assert_array_equal(np.asarray(pos), expected_pos)
    np.testing.assert_array_equal(np.asarray(counts), expected_counts)


def test_packed_u32_routing_metadata_roundtrip():
    rng = np.random.default_rng(7)
    num_tokens, topk = 768, 8
    tok_ids = jnp.asarray(
        np.repeat(np.arange(num_tokens, dtype=np.int32), topk), dtype=jnp.int32
    )
    wts = jnp.asarray(
        rng.uniform(-1.5, 2.5, size=(num_tokens * topk,)).astype(np.float32),
        dtype=jnp.bfloat16,
    )
    wts = wts.at[::7].set(jnp.bfloat16(0.0))

    weight_bits = jax.lax.bitcast_convert_type(wts, jnp.uint16).astype(jnp.uint32)
    packed = (tok_ids.astype(jnp.uint32) << 16) | weight_bits
    unpacked_ids = (packed >> 16).astype(jnp.int32)
    unpacked_wts = jax.lax.bitcast_convert_type(
        (packed & jnp.uint32(0xFFFF)).astype(jnp.uint16), jnp.bfloat16
    )
    np.testing.assert_array_equal(np.asarray(unpacked_ids), np.asarray(tok_ids))
    np.testing.assert_array_equal(
        np.asarray(unpacked_wts, dtype=np.float32), np.asarray(wts, dtype=np.float32)
    )


def test_decode_and_prefill_dispatch_gates(monkeypatch):
    monkeypatch.setattr(fused_moe_gmm.pltpu, "get_tpu_info", _fake_v7x_tpu_info)
    monkeypatch.setattr(fused_moe_gmm, "_SC_PERMUTE_FUSION", True)

    w1 = jax.ShapeDtypeStruct((8, 6144, 4096), jnp.float8_e4m3fn)
    w2 = jax.ShapeDtypeStruct((8, 2048, 6144), jnp.float8_e4m3fn)
    w1_s = jax.ShapeDtypeStruct((8, 1, 1, 4096), jnp.float32)
    w2_s = jax.ShapeDtypeStruct((8, 1, 1, 6144), jnp.float32)

    # Decode 4-chip EP8 (T=192) & 16-chip EP32 (T=768) -> fused decode GMM.
    for t_dec in (192, 768):
        x_dec = jax.ShapeDtypeStruct((t_dec, 6144), jnp.bfloat16)
        assert fused_moe_gmm._can_use_fused_decode_gmm(
            x_dec,
            w1,
            w2,
            w1_s,
            w2_s,
            num_tokens=t_dec,
            topk=8,
            use_ep=True,
            use_sparse_core=True,
            onehot_moe_permute_threshold=512,
            rhs_quant_dtype=None,
            return_rows=False,
            topk_weights_float32=False,
        )

    # Prefill 4-chip EP2 (T=2048) & 8-chip EP4 (T=4096) -> SC v3 combine.
    for t_pre in (2048, 4096):
        x_pre = jax.ShapeDtypeStruct((t_pre, 6144), jnp.bfloat16)
        assert not fused_moe_gmm._can_use_fused_decode_gmm(
            x_pre,
            w1,
            w2,
            w1_s,
            w2_s,
            num_tokens=t_pre,
            topk=8,
            use_ep=True,
            use_sparse_core=True,
            onehot_moe_permute_threshold=512,
            rhs_quant_dtype=None,
            return_rows=False,
            topk_weights_float32=False,
        )
        gmm2_out = jax.ShapeDtypeStruct((t_pre * 8, 6144), jnp.bfloat16)
        revert = jax.ShapeDtypeStruct((t_pre * 8,), jnp.int32)
        assert fused_moe_gmm._can_use_sc_v3_combine(
            gmm2_out,
            num_tokens=t_pre,
            topk=8,
            argsort_revert_indices=revert,
            onehot_moe_permute_threshold=512,
            use_ep=True,
            use_sparse_core=True,
        )


def test_decode_tiling_vmem_and_bucket_base(monkeypatch):
    monkeypatch.setattr(
        "vllm_torchtpu.kernels.megablox.gmm_v2.pltpu.get_tpu_info",
        _fake_v7x_tpu_info,
    )
    vmem_limit = int(64 * 1024 * 1024 * 0.9)

    # Decode gate_up (g=8, m=1536, k=6144, n=4096, fused silu, bb=32)
    dims_up = Dimensions(
        size_m=1536,
        size_k=6144,
        size_n=4096,
        size_group=8,
        size_lhs_group=8,
        size_lhs_sublane=16,
    )
    lhs_cfgs_up = InputConfigs(
        quant_dtype=jnp.float8_e4m3fn,
        quant_block_size=512,
        dtype=jnp.bfloat16,
        has_scale=False,
    )
    rhs_cfgs_up = InputConfigs(
        quant_dtype=jnp.float8_e4m3fn,
        quant_block_size=6144,
        dtype=jnp.float8_e4m3fn,
        has_scale=True,
    )
    t_up = calculate_tiling(
        dims_up,
        lhs_cfgs_up,
        rhs_cfgs_up,
        vmem_limit,
        fuse_act="silu",
        bucket_base_override=32,
        out_dtype=jnp.bfloat16,
    )
    assert t_up.bucket_base == 32
    assert t_up.tile_m == 128
    assert t_up.tile_k == 6144
    assert t_up.tile_n == 1024

    # Decode down (g=8, m=1536, k=2048, n=6144, fused unpermute T=256 & T=768)
    dims_dn = Dimensions(
        size_m=1536,
        size_k=2048,
        size_n=6144,
        size_group=8,
        size_lhs_group=8,
        size_lhs_sublane=16,
    )
    lhs_cfgs_dn = InputConfigs(
        quant_dtype=jnp.float8_e4m3fn,
        quant_block_size=512,
        dtype=jnp.bfloat16,
        has_scale=False,
    )
    rhs_cfgs_dn = InputConfigs(
        quant_dtype=jnp.float8_e4m3fn,
        quant_block_size=2048,
        dtype=jnp.float8_e4m3fn,
        has_scale=True,
    )
    t_dn_4c = calculate_tiling(
        dims_dn,
        lhs_cfgs_dn,
        rhs_cfgs_dn,
        vmem_limit,
        bucket_base_override=32,
        out_dtype=jnp.bfloat16,
        unpermute_padded_tokens=256,
    )
    assert t_dn_4c.bucket_base == 32
    assert t_dn_4c.tile_m == 128
    assert t_dn_4c.tile_k == 2048
    assert t_dn_4c.tile_n >= 2048

    t_dn_16c = calculate_tiling(
        dims_dn,
        lhs_cfgs_dn,
        rhs_cfgs_dn,
        vmem_limit,
        bucket_base_override=32,
        out_dtype=jnp.bfloat16,
        unpermute_padded_tokens=768,
    )
    assert t_dn_16c.bucket_base == 32
    assert t_dn_16c.tile_m == 128
    assert t_dn_16c.tile_k == 2048
    assert t_dn_16c.tile_n >= 1536


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "num_tokens,num_experts,ep_size,skewed",
    [
        (192, 8, 8, False),
        (192, 8, 8, True),
        (192, 32, 8, False),
        (768, 8, 32, False),
        (1024, 64, 4, False),
        (2048, 128, 2, True),
    ],
)
def test_fused_moe_sc_permute_parity_on_tpu(
    monkeypatch, num_tokens, num_experts, ep_size, skewed
):
    _require_tpu()
    rng = np.random.default_rng(100 + num_tokens + num_experts)
    hidden, inter, topk = 6144, 2048, 8
    global_experts = num_experts * ep_size

    x = jnp.asarray(
        rng.normal(0.0, 0.5, size=(num_tokens, hidden)).astype(np.float32),
        dtype=jnp.bfloat16,
    )
    w1 = jnp.asarray(
        rng.normal(0.0, 0.05, size=(num_experts, hidden, 2 * inter)),
        dtype=jnp.float8_e4m3fn,
    )
    w2 = jnp.asarray(
        rng.normal(0.0, 0.05, size=(num_experts, inter, hidden)),
        dtype=jnp.float8_e4m3fn,
    )
    w1_s = jnp.asarray(
        rng.uniform(0.5, 1.5, size=(num_experts, 1, 1, 2 * inter)),
        dtype=jnp.float32,
    )
    w2_s = jnp.asarray(
        rng.uniform(0.5, 1.5, size=(num_experts, 1, 1, hidden)),
        dtype=jnp.float32,
    )

    if skewed:
        # Half of local experts receive 0 tokens; remaining routes skewed.
        logits = rng.normal(0.0, 1.0, size=(num_tokens, global_experts)).astype(
            np.float32
        )
        logits[:, : num_experts // 2] = -1e4
    else:
        logits = rng.normal(0.0, 1.0, size=(num_tokens, global_experts)).astype(
            np.float32
        )
    ids_np = np.argpartition(-logits, topk, axis=-1)[:, :topk].astype(np.int32)
    wts_np = rng.uniform(0.05, 0.3, size=(num_tokens, topk)).astype(np.float32)
    wts_np /= wts_np.sum(axis=-1, keepdims=True)
    wts_np *= 2.5

    topk_ids = jnp.asarray(ids_np, dtype=jnp.int32)
    topk_weights = jnp.asarray(wts_np, dtype=jnp.bfloat16)
    experts_start = jnp.asarray(0, dtype=jnp.int32)

    monkeypatch.setattr(fused_moe_gmm, "_SC_PERMUTE_FUSION", False)
    fused_moe_gmm.fused_moe_func.clear_cache()
    ref = fused_moe_gmm.fused_moe_func(
        x,
        w1,
        w2,
        w1_s,
        w2_s,
        None,
        None,
        topk_weights,
        topk_ids,
        experts_start=experts_start,
        topk=topk,
        activation="silu",
        use_ep=True,
        use_sparse_core=True,
        onehot_moe_permute_threshold=512,
    )

    monkeypatch.setattr(fused_moe_gmm, "_SC_PERMUTE_FUSION", True)
    fused_moe_gmm.fused_moe_func.clear_cache()
    opt = fused_moe_gmm.fused_moe_func(
        x,
        w1,
        w2,
        w1_s,
        w2_s,
        None,
        None,
        topk_weights,
        topk_ids,
        experts_start=experts_start,
        topk=topk,
        activation="silu",
        use_ep=True,
        use_sparse_core=True,
        onehot_moe_permute_threshold=512,
    )

    ref_f = np.asarray(ref, dtype=np.float32)
    opt_f = np.asarray(opt, dtype=np.float32)
    assert np.isfinite(opt_f).all()
    cos = float(
        np.dot(ref_f.ravel(), opt_f.ravel())
        / (np.linalg.norm(ref_f) * np.linalg.norm(opt_f) + 1e-12)
    )
    assert cos >= 0.9999, f"Cosine similarity too low: {cos}"


@pytest.mark.tpu_test
def test_fused_decode_gmm_zero_active_experts():
    _require_tpu()
    num_tokens, num_experts, hidden, inter, topk = 192, 8, 6144, 2048, 8
    x = jnp.ones((num_tokens, hidden), dtype=jnp.bfloat16)
    w1 = jnp.ones((num_experts, hidden, 2 * inter), dtype=jnp.float8_e4m3fn)
    w2 = jnp.ones((num_experts, inter, hidden), dtype=jnp.float8_e4m3fn)
    w1_s = jnp.ones((num_experts, 1, 1, 2 * inter), dtype=jnp.float32)
    w2_s = jnp.ones((num_experts, 1, 1, hidden), dtype=jnp.float32)
    # Route all tokens to experts owned by another EP rank.
    topk_ids = jnp.full((num_tokens, topk), num_experts + 1, dtype=jnp.int32)
    topk_weights = jnp.full((num_tokens, topk), 0.125, dtype=jnp.bfloat16)
    out = fused_moe_gmm.fused_moe_func(
        x,
        w1,
        w2,
        w1_s,
        w2_s,
        None,
        None,
        topk_weights,
        topk_ids,
        experts_start=jnp.asarray(0, dtype=jnp.int32),
        topk=topk,
        activation="silu",
        use_ep=True,
        use_sparse_core=True,
        onehot_moe_permute_threshold=512,
    )
    np.testing.assert_array_equal(np.asarray(out), np.zeros((num_tokens, hidden)))


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "num_tokens,num_routes,valid_count",
    [
        (192, 1536, 0),
        (192, 1536, 192),
        (768, 6144, 192),
        (768, 6144, 300),
    ],
)
def test_compact_tc_permute_bf16_exact_on_tpu(num_tokens, num_routes, valid_count):
    _require_tpu()
    rng = np.random.default_rng(77 + num_tokens + valid_count)
    x = jnp.asarray(
        rng.normal(0.0, 1.0, size=(num_tokens, 6144)).astype(np.float32),
        dtype=jnp.bfloat16,
    )
    ids = jnp.asarray(
        rng.integers(0, num_tokens, size=(num_routes,), dtype=np.int32),
        dtype=jnp.int32,
    )
    out = compact_tc_permute_bf16(x, ids, jnp.asarray(valid_count, dtype=jnp.int32))
    assert out.shape == (num_routes, 6144)
    assert out.dtype == jnp.bfloat16
    if valid_count > 0:
        expected = x[ids[:valid_count]]
        np.testing.assert_array_equal(
            np.asarray(out[:valid_count]), np.asarray(expected)
        )
