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
"""Unit and deviceless TPU7x AOT tests for Wave 3C-3a compliant MoE upgrades."""

from __future__ import annotations

import functools
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

from vllm_torchtpu import envs
from vllm_torchtpu.kernels import moe_route_glue
from vllm_torchtpu.kernels.megablox import (
    gmm_decode_stream as gds,
)
from vllm_torchtpu.kernels.megablox import (
    moe_route_plan,
    moe_route_prep,
    scale_pairs,
)
from vllm_torchtpu.layers.adapter import moe_routing, router_topk, token_padding
from vllm_torchtpu.layers.core import fused_moe_gmm as F
from vllm_torchtpu.models.minimax_m3.moe import MiniMaxM3MoE


def _tpu7x_mesh(monkeypatch):
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh

    try:
        topo = topologies.get_topology_desc("tpu7x:2x2x1", "tpu")
    except Exception as e:
        pytest.skip(f"no deviceless tpu7x topology: {e}")
    monkeypatch.setattr(
        pltpu,
        "get_tpu_info",
        lambda: pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1),
    )
    return topo, Mesh(np.array(topo.devices), ("x",))


def test_fold_fast_plan_parsing_rcap_and_compact(monkeypatch):
    monkeypatch.setenv("TPU_MOE_DECODE_STREAM_FOLD_FAST_PLAN", "")
    assert F._fold_fast_plan_kwargs() == {}
    assert F._large_fold_rcap(640) == envs.TPU_MOE_DECODE_STREAM_FOLD_LARGE_RCAP

    spec = "fp128+1acc+rauto3+fw2+rc0+m256+hsc+fcb+w8a8f128"
    monkeypatch.setenv("TPU_MOE_DECODE_STREAM_FOLD_FAST_PLAN", spec)
    kw = F._fold_fast_plan_kwargs()
    assert kw == {
        "fast_plan": True,
        "bf16_from_override": 128,
        "bf16_k_block": 256,
        "single_acc": True,
        "fast_win2": True,
        "reg_cc0_acc": True,
        "mcap_256": True,
        "hoist_sc": True,
        "fast_comb_build": True,
        "w8a8_from": 128,
    }
    monkeypatch.setenv("TPU_MOE_DECODE_STREAM_FOLD_LARGE_RCAP", "512")
    assert F._large_fold_rcap(512) == 768
    assert F._large_fold_rcap(640) == 896
    assert F._large_fold_rcap(768) == 1024

    for bad in (
        "1acc",
        "fp128+bogus",
        "fp128+rauto2+rauto3",
        "fp128+w8a8f128+w8a8f256",
        "fp128+w8a8f256",
    ):
        with pytest.raises(ValueError, match="TPU_MOE_DECODE_STREAM_FOLD_FAST_PLAN"):
            F._parse_fold_fast_plan(bad)

    # Compact levels 1..5 supported; 0, 6, and overlapping ranges rejected.
    monkeypatch.setenv(
        "TPU_MOE_DECODE_STREAM_FOLD_COMPACT", "48-128:3;160-160:5;192-192:4;512-768:2"
    )
    assert F._fold_compact(64) == 3
    assert F._fold_compact(160) == 5
    assert F._fold_compact(192) == 4
    assert F._fold_compact(512) == 2
    assert F._fold_compact(256) == 0
    for bad_c in ("64-128:6", "64-128:0", "64-192:2;128-256:4"):
        monkeypatch.setenv("TPU_MOE_DECODE_STREAM_FOLD_COMPACT", bad_c)
        with pytest.raises(ValueError, match="TPU_MOE_DECODE_STREAM_FOLD_COMPACT"):
            F._fold_compact(64)


def test_fold_shared_supported_and_fold_parity_with_shared():
    assert gds.fold_shared_supported(384, 6144, 1536)
    assert not gds.fold_shared_supported(100, 6144, 1536)
    assert not gds.fold_shared_supported(0, 6144, 1536)

    # Traced 0/1 and Python int 0/1 `high` in scale_pairs.unpack_half must
    # match bool False/True bit-for-bit.
    raw = jnp.asarray(
        np.random.default_rng(7).uniform(-2.0, 2.0, (2, 1, 256)), jnp.bfloat16
    )
    packed = scale_pairs.pack(raw.astype(jnp.float32))
    traced_fn = jax.jit(lambda w, h: scale_pairs.unpack_half(w, h))
    for hv, b in ((0, False), (1, True)):
        ref_bits = np.asarray(scale_pairs.unpack_half(packed, b)).view(np.uint32)
        np.testing.assert_array_equal(
            np.asarray(scale_pairs.unpack_half(packed, hv)).view(np.uint32),
            ref_bits,
        )
        np.testing.assert_array_equal(
            np.asarray(traced_fn(packed, jnp.int32(hv))).view(np.uint32),
            ref_bits,
        )

    # Multi-window (t*k=256 > rcap=128) with packed scales, compact=4/5,
    # bf16_from_override <= mcap, fast_win2=True, and w8a8_from=64.
    # Use the full e2m1fn alphabet (including 1.5/3.0/6.0 which map exactly
    # under FP4_MAX/FP8_MAX) rather than only powers of 2.
    rng = np.random.default_rng(42)
    t, k, g, h, f, si = 64, 4, 4, 512, 256, 128
    fp4_vals = [-3.0, -1.5, -1.0, -0.5, 0.5, 1.0, 1.5, 3.0]
    hidden = jnp.asarray(rng.normal(0, 0.04, (t, h)), jnp.bfloat16)
    w1_fp4 = jnp.asarray(rng.choice(fp4_vals, (g, h, 2 * f)), jnp.float4_e2m1fn)
    w2_fp4 = jnp.asarray(rng.choice(fp4_vals, (g, f, h)), jnp.float4_e2m1fn)
    s1_f32 = jnp.asarray(rng.uniform(0.5, 1.5, (g, h // 128, 1, 2 * f)), jnp.float32)
    s2_f32 = jnp.asarray(rng.uniform(0.5, 1.5, (g, f // 128, 1, h)), jnp.float32)
    s1_pk = scale_pairs.pack(s1_f32)
    s2_pk = scale_pairs.pack(s2_f32)
    s1_bf = scale_pairs.unpack(s1_pk)
    s2_bf = scale_pairs.unpack(s2_pk)
    ids = jnp.asarray(rng.integers(0, g, (t, k)), jnp.int32)
    w = jnp.asarray(rng.uniform(0.05, 0.5, (t, k)), jnp.bfloat16)
    start = jnp.int32(0)
    sizes, rev_t, weights, valid_count = moe_route_plan.fold_plan(
        ids, w, start, num_experts=g, skip_padded=False, interpret=True
    )
    assert int(valid_count[0]) > 128  # forces multi-window fast_win2 combine
    sh_act = jnp.asarray(rng.normal(0, 0.25, (t, si)), jnp.bfloat16)
    sh_w = jnp.asarray(rng.normal(0, 0.25, (si, h)), jnp.float8_e4m3fn)
    sh_s = jnp.asarray(rng.uniform(0.5, 1.5, (h,)), jnp.bfloat16)

    ref_routed = gds.gmm_decode_stream_fold(
        hidden,
        rev_t,
        weights,
        valid_count,
        w1_fp4,
        w2_fp4,
        sizes,
        s1_bf,
        s2_bf,
        jnp.array([0], jnp.int32),
        fuse_act="silu",
        chunk_rows=256,
        slots=2,
        rcap=128,
        interpret=True,
        compact=0,
    )
    ref = F._with_shared(ref_routed, (sh_act, sh_w, sh_s, 1.0))

    for compact, w8_from in ((4, 0), (5, 0), (4, 64)):
        got = gds.gmm_decode_stream_fold(
            hidden,
            rev_t,
            weights,
            valid_count,
            w1_fp4,
            w2_fp4,
            sizes,
            s1_pk,
            s2_pk,
            jnp.array([0], jnp.int32),
            fuse_act="silu",
            chunk_rows=256,
            slots=2,
            rcap=128,
            interpret=True,
            compact=compact,
            fast_plan=True,
            bf16_from_override=64,
            bf16_k_block=256,
            single_acc=True,
            fast_win2=True,
            reg_cc0_acc=True,
            hoist_sc=True,
            fast_comb_build=True,
            w8a8_from=w8_from,
            shared_down=(sh_act, sh_w, sh_s),
        )
        got_f = np.asarray(got, jnp.float32)
        ref_f = np.asarray(ref, jnp.float32)
        cos = float(
            np.dot(got_f.ravel(), ref_f.ravel())
            / (np.linalg.norm(got_f) * np.linalg.norm(ref_f))
        )
        if w8_from:
            rel_l2 = float(np.linalg.norm(got_f - ref_f) / np.linalg.norm(ref_f))
            assert cos > 0.995 and rel_l2 < 0.08, f"cos={cos} rel_l2={rel_l2}"
        else:
            assert cos > 0.9998, f"cos={cos}"
            scale_atol = max(1e-1, 2e-2 * float(np.abs(ref_f).max()))
            np.testing.assert_allclose(got_f, ref_f, rtol=2e-2, atol=scale_atol)

    # empty_fast_exit=True with valid_count=0 and shared_down must still emit
    # the exact shared_down output (_fold_zero_out path).
    empty_sizes = jnp.zeros((g,), jnp.int32)
    empty_vc = jnp.array([0], jnp.int32)
    empty_rev = jnp.full((k, 128), -1, jnp.int32)
    empty_wt = jnp.zeros((t, k), jnp.bfloat16)
    got_empty = gds.gmm_decode_stream_fold(
        hidden,
        empty_rev,
        empty_wt,
        empty_vc,
        w1_fp4,
        w2_fp4,
        empty_sizes,
        s1_pk,
        s2_pk,
        jnp.array([0], jnp.int32),
        fuse_act="silu",
        chunk_rows=256,
        slots=2,
        rcap=128,
        interpret=True,
        empty_fast_exit=True,
        shared_down=(sh_act, sh_w, sh_s),
    )
    ref_shared_only = F._with_shared(
        jnp.zeros((t, h), jnp.bfloat16), (sh_act, sh_w, sh_s, 1.0)
    )
    np.testing.assert_allclose(
        np.asarray(got_empty, jnp.float32),
        np.asarray(ref_shared_only, jnp.float32),
        rtol=2e-2,
        atol=5e-2,
    )

    # gmm_decode_stream_mlp(zero_tail=True, row_mask=True) zeroes tail rows
    # past valid_count and emits an exact prefix mask.
    lhs_m = jnp.asarray(rng.normal(0, 0.25, (64, h)), jnp.bfloat16)
    gs_small = jnp.array([10, 0, 12, 0], jnp.int32)  # prefix = 22 < 64
    out_zt, rmask = gds.gmm_decode_stream_mlp(
        lhs_m,
        w1_fp4,
        w2_fp4,
        gs_small,
        s1_bf,
        s2_bf,
        jnp.array([0], jnp.int32),
        fuse_act="silu",
        out_dtype=jnp.bfloat16,
        chunk_rows=256,
        slots=2,
        interpret=True,
        zero_tail=True,
        row_mask=True,
    )
    assert np.all(np.asarray(out_zt[22:], jnp.float32) == 0.0)
    expected_mask = (np.arange(64) < 22).astype(np.int32)[:, None]
    np.testing.assert_array_equal(np.asarray(rmask), expected_mask)


@pytest.mark.parametrize("rows,form", [(32, "rows"), (64, "tdec"), (512, "flat")])
@pytest.mark.parametrize("has_pad", [False, True])
@pytest.mark.parametrize("out_dtype", [jnp.bfloat16, jnp.float32])
def test_moe_route_glue_matches_reference(rows, form, has_pad, out_dtype):
    rng = np.random.default_rng(700 + rows + int(has_pad))
    experts, topk = 128, 4
    scores = rng.uniform(0.01, 1.0, size=(rows, experts)).astype(np.float32)
    bias = rng.uniform(-0.2, 0.2, size=(experts,)).astype(np.float32)
    scores[0, 3] = 2.0
    scores[0, 7] = 2.0
    bias[3] = 0.0
    bias[7] = 0.0
    pad = (
        jnp.asarray((np.arange(rows) >= rows - 3).astype(np.int32)) if has_pad else None
    )
    got_w, got_i = moe_route_glue.route_glue(
        jnp.asarray(scores),
        jnp.asarray(bias),
        pad,
        topk=topk,
        renorm=True,
        scale=2.5,
        out_dtype=out_dtype,
        form=form,
        interpret=True,
    )
    ref_w, ref_i = moe_route_glue.reference(
        jnp.asarray(scores),
        jnp.asarray(bias),
        pad,
        topk=topk,
        renorm=True,
        scale=2.5,
        out_dtype=out_dtype,
    )
    np.testing.assert_array_equal(np.asarray(got_i), np.asarray(ref_i))
    assert int(got_i[0, 0]) == 3 and int(got_i[0, 1]) == 7
    np.testing.assert_allclose(
        np.asarray(got_w, dtype=np.float32),
        np.asarray(ref_w, dtype=np.float32),
        rtol=1e-6 if out_dtype == jnp.float32 else 0.0,
        atol=1e-6 if out_dtype == jnp.float32 else 0.0,
    )
    if has_pad:
        assert np.all(np.asarray(got_w[-3:], dtype=np.float32) == 0.0)


def test_route_glue_guards_and_padding_mask(monkeypatch):
    monkeypatch.setenv("TPU_MOE_ROUTE_GLUE_KERNEL", "0")
    assert not router_topk.route_glue_applies(64, 256, 4, torch.bfloat16)

    monkeypatch.setenv("TPU_MOE_ROUTE_GLUE_KERNEL", "1")
    assert router_topk.route_glue_applies(64, 256, 4, torch.bfloat16)
    assert not router_topk.route_glue_applies(64, 256, 8, torch.bfloat16)
    assert not router_topk.route_glue_applies(64, 256, 4, torch.float16)

    tpu_logits = SimpleNamespace(
        dim=lambda: 2, device=SimpleNamespace(type="tpu"), shape=(64, 256)
    )
    ok_layer = SimpleNamespace(
        custom_routing_function=None,
        use_grouped_topk=False,
        num_expert_group=1,
        topk_group=1,
        e_score_correction_bias=torch.zeros(256),
        moe_config=SimpleNamespace(experts_per_token=4),
    )
    assert moe_routing.route_glue_taken(ok_layer, tpu_logits, torch.bfloat16)

    # Rejects hash_indices_table on both SimpleNamespace and nn.Module buffer.
    ns_hash = SimpleNamespace(**vars(ok_layer), hash_indices_table=torch.zeros(4))
    assert not moe_routing.route_glue_taken(ns_hash, tpu_logits, torch.bfloat16)

    mod = torch.nn.Module()
    mod.custom_routing_function = None
    mod.use_grouped_topk = False
    mod.num_expert_group = 1
    mod.topk_group = 1
    mod.e_score_correction_bias = torch.zeros(256)
    mod.moe_config = SimpleNamespace(experts_per_token=4)
    mod.register_buffer("hash_indices_table", torch.zeros(4))
    assert not moe_routing.route_glue_taken(mod, tpu_logits, torch.bfloat16)

    # token_padding.routing_padding_mask behavior.
    monkeypatch.setattr(token_padding, "_padding_state", None)
    assert token_padding.routing_padding_mask(64) == (None, True)

    fake_mask = torch.zeros(64, dtype=torch.bool)
    monkeypatch.setattr(
        token_padding,
        "_padding_state",
        SimpleNamespace(get_local_padding_mask=lambda n: fake_mask[:n]),
    )
    monkeypatch.setattr(
        "vllm.distributed.parallel_state.get_dp_group",
        lambda: SimpleNamespace(world_size=2),
    )
    monkeypatch.setattr(
        "vllm_torchtpu.distributed.pcp.get_pcp_group",
        lambda: SimpleNamespace(world_size=1),
    )
    assert token_padding.routing_padding_mask(64) == (None, False)
    monkeypatch.setattr(
        "vllm.distributed.parallel_state.get_dp_group",
        lambda: SimpleNamespace(world_size=1),
    )
    mask, covered = token_padding.routing_padding_mask(64)
    assert covered and mask is not None and mask.shape == (64,)


def test_minimax_m3_shared_in_combine_admits_fold_aligned_buckets(monkeypatch):
    moe = object.__new__(MiniMaxM3MoE)
    routed = SimpleNamespace(
        moe_config=SimpleNamespace(experts_per_token=4),
        w13_weight=SimpleNamespace(shape=(32, 6144, 3072)),
    )
    moe.experts = SimpleNamespace(
        moe_config=SimpleNamespace(skip_final_all_reduce=True),
        routed_experts=routed,
    )
    monkeypatch.setattr(moe, "_shared_in_combine_layer", lambda: True)
    monkeypatch.setattr(F, "_ROUTE_PLAN_KERNEL", True)
    monkeypatch.setenv("TPU_MINIMAX_M3_SHARED_IN_COMBINE_MIN_TOKENS", "48")
    monkeypatch.setenv("TPU_MOE_DECODE_STREAM_FOLD_COMBINE", "512")
    monkeypatch.setenv("TPU_MOE_DECODE_STREAM_FOLD_MAX_TOKENS", "512")

    assert moe._shared_in_combine(48)
    assert moe._shared_in_combine(192)
    assert not moe._shared_in_combine(32)  # below min_tokens
    assert not moe._shared_in_combine(50)  # not 16-row or TOKEN_BLOCK aligned
    # Non-TOKEN_BLOCK fold-admitted bucket must keep output_col_blocks == 1.
    monkeypatch.setenv("TPU_MOE_COMBINE_COL_BLOCKS_SMALL", "2")
    assert moe.output_col_blocks(48, 6144) == 1
    # Minimal routed_experts stand-in (no moe_config / w13_weight) must not crash.
    from vllm_torchtpu.kernels.megablox import tc_combine

    moe.experts.routed_experts = SimpleNamespace()
    assert moe._shared_in_combine(tc_combine.TOKEN_BLOCK)
    assert not moe._shared_in_combine(48)


def test_fold_large_token_admission_and_margin_guards(monkeypatch):
    """P0-1/P1-6 regression: _stream_fold_plan admits T=640/768 (rows > 2048)
    when route_plan_fold=True, and fold_rcap threads fast_plan into bucket
    planning."""
    monkeypatch.setenv("TPU_MOE_DECODE_STREAM_FOLD_COMBINE", "1")
    monkeypatch.setenv("TPU_MOE_DECODE_STREAM_FOLD_MAX_TOKENS", "768")
    monkeypatch.setenv("TPU_GMM_V2_DECODE_STREAM", "1536:3@2048")
    monkeypatch.setenv(
        "TPU_MOE_DECODE_STREAM_FOLD_FAST_PLAN",
        "fp128+1acc+rauto3+fw2+rc0+m256+hsc+fcb+w8a8f128",
    )
    monkeypatch.setattr(gds, "eligible", lambda *a: None)
    monkeypatch.setattr(
        gds.pltpu,
        "get_tpu_info",
        lambda: SimpleNamespace(vmem_capacity_bytes=64 << 20),
    )
    for t_large, want_rcap in ((640, 896), (768, 1024)):
        h_s = jax.ShapeDtypeStruct((t_large, 6144), jnp.bfloat16)
        w1_s = jax.ShapeDtypeStruct((32, 6144, 6144), jnp.float4_e2m1fn)
        w2_s = jax.ShapeDtypeStruct((32, 3072, 6144), jnp.float4_e2m1fn)
        s1_s = jax.ShapeDtypeStruct((32, 48, 1, 3072), scale_pairs.PACKED_DTYPE)
        s2_s = jax.ShapeDtypeStruct((32, 24, 1, 3072), scale_pairs.PACKED_DTYPE)
        wt_s = jax.ShapeDtypeStruct((t_large, 4), jnp.bfloat16)
        plan = F._stream_fold_plan(
            h_s,
            w1_s,
            w2_s,
            s1_s,
            s2_s,
            wt_s,
            topk=4,
            activation="silu",
            rhs_quant_dtype=None,
            padded_hidden_size=6144,
            onehot_moe_permute_threshold=2048,
            route_plan_fold=True,
            tc_shared=False,
            shared_i=384,
        )
        assert plan is not None and plan[2] == want_rcap

    # fast_plan=True vs False must switch fold_rcap's bucket planner (plan_fast
    # caps mcap=128 vs plan()'s mcap=64 at T=64), changing VMEM budget.
    seen_fast = []
    orig_plan_fast = gds.plan_fast

    def spy_plan_fast(*a, **kw):
        seen_fast.append(a)
        return orig_plan_fast(*a, **kw)

    monkeypatch.setattr(gds, "plan_fast", spy_plan_fast)
    gds.fold_rcap(
        64,
        4,
        6144,
        3072,
        6144,
        1536,
        3,
        fast_plan=True,
        mcap_256=False,
    )
    assert len(seen_fast) == 1


def test_route_prep_row_mask_zeroes_nan_tail(monkeypatch):
    """TPU_MOE_DECODE_STREAM_ROW_MASK=1 applies kernel row_mask before
    combine_matrix @ gmm2_res so unwritten NaN tail rows cannot leak."""
    jax.clear_caches()
    t, k, g, h = 24, 4, 8, 256
    rng = np.random.default_rng(99)
    ids = jnp.asarray(rng.integers(0, g * 2, (t, k)), jnp.int32)
    w = jnp.asarray(rng.uniform(0.1, 0.5, (t, k)), jnp.bfloat16)
    hidden = jnp.asarray(rng.normal(0, 0.25, (t, h)), jnp.bfloat16)
    w1 = jnp.zeros((g, h, 2 * h), jnp.float4_e2m1fn)
    w2 = jnp.zeros((g, h, h), jnp.float4_e2m1fn)
    monkeypatch.setattr(envs, "TPU_MOE_ROUTE_PREP", True)
    monkeypatch.setattr(envs, "TPU_MOE_DECODE_STREAM_ROW_MASK", True)
    monkeypatch.setattr(envs, "TPU_MOE_DECODE_STREAM_ZERO_TAIL", False)
    monkeypatch.setattr(F, "decode_stream_applies", lambda *a, **kw: True)
    monkeypatch.setattr(F, "_DENSE_FP4_MAX_TOKENS", 0)
    monkeypatch.setattr(F, "_ROUTE_PLAN_KERNEL", False)
    orig_route_prep = moe_route_prep.route_prep
    monkeypatch.setattr(
        moe_route_prep,
        "route_prep",
        functools.partial(orig_route_prep, interpret=True),
    )

    # Emit NaN in tail rows and a custom row_mask that zeroes one extra row
    # beyond valid_count so bypassing `if row_mask is not None` leaks NaN.
    def fake_mlp(x, w1, w2, gs, **kw):
        assert kw.get("row_mask")
        rows = jnp.arange(x.shape[0])[:, None]
        tot = gs.sum()
        # Put NaN at row tot - 1 as well as tail; row_mask clears tot - 1 too.
        clean_mask = rows < jnp.maximum(tot - 1, 0)
        out = jnp.where(clean_mask, x, jnp.nan).astype(x.dtype)
        return out, clean_mask.astype(jnp.int32)

    monkeypatch.setattr(F, "gmm_v2_mlp", fake_mlp)
    out = F.fused_moe_func(
        hidden,
        w1,
        w2,
        None,
        None,
        None,
        None,
        w,
        ids,
        experts_start=jnp.int32(0),
        topk=k,
        activation="silu",
        use_ep=True,
        use_sparse_core=True,
        onehot_moe_permute_threshold=2048,
    )
    assert np.all(np.isfinite(np.asarray(out, jnp.float32)))


@pytest.mark.parametrize(
    "t,compact",
    [(64, 3), (128, 3), (160, 5), (192, 4), (256, 4), (384, 4), (512, 2)],
)
def test_tpu7x_aot_fold_fast_plan_and_shared_down(monkeypatch, t, compact):
    """Deviceless tpu7x:2x2x1 Mosaic AOT for MiniMax-M3.1 exact decode shapes
    with fp128+1acc+rauto3+fw2+rc0+m256+hsc+fcb+w8a8f128 + compact=2..5 +
    native FP8 shared_down."""
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P

    topo, mesh = _tpu7x_mesh(monkeypatch)
    n_dev = len(topo.devices)
    sh = NamedSharding(mesh, P("x"))
    g, k, h, f, si, chunk, slots = 32, 4, 6144, 3072, 384, 1536, 3
    monkeypatch.setenv(
        "TPU_MOE_DECODE_STREAM_FOLD_FAST_PLAN",
        "fp128+1acc+rauto3+fw2+rc0+m256+hsc+fcb+w8a8f128",
    )
    monkeypatch.setenv("TPU_MOE_DECODE_STREAM_FOLD_LARGE_RCAP", "512")
    fp_kw = F._fold_fast_plan_kwargs()
    max_rcap = F._large_fold_rcap(t) if t > 256 else 512
    rcap = gds.fold_rcap(
        t,
        k,
        h,
        f,
        h,
        chunk,
        slots,
        max_rcap,
        pad_rows=t < 128,
        packed_scales=True,
        shared_i=si,
        single_acc=True,
        fast_win2=True,
        mcap_256=True,
        w8a8_from=128,
    )
    assert rcap is not None
    tp = ((t + 127) // 128) * 128
    args = (
        jax.ShapeDtypeStruct((n_dev * t, h), jnp.bfloat16, sharding=sh),
        jax.ShapeDtypeStruct((n_dev * k, tp), jnp.int32, sharding=sh),
        jax.ShapeDtypeStruct((n_dev * t, k), jnp.bfloat16, sharding=sh),
        jax.ShapeDtypeStruct((n_dev, 1), jnp.int32, sharding=sh),
        jax.ShapeDtypeStruct((n_dev * g, h, 2 * f), jnp.float4_e2m1fn, sharding=sh),
        jax.ShapeDtypeStruct((n_dev * g, f, h), jnp.float4_e2m1fn, sharding=sh),
        jax.ShapeDtypeStruct((n_dev, g), jnp.int32, sharding=sh),
        jax.ShapeDtypeStruct(
            (n_dev * g, h // 128, 1, f), scale_pairs.PACKED_DTYPE, sharding=sh
        ),
        jax.ShapeDtypeStruct(
            (n_dev * g, f // 128, 1, h // 2), scale_pairs.PACKED_DTYPE, sharding=sh
        ),
        jax.ShapeDtypeStruct((n_dev * t, si), jnp.bfloat16, sharding=sh),
        jax.ShapeDtypeStruct((n_dev * si, h), jnp.float8_e4m3fn, sharding=sh),
        jax.ShapeDtypeStruct((n_dev, h), jnp.bfloat16, sharding=sh),
    )

    def body(hid, rev, wt, vc, w1, w2, gs, s1, s2, sha, shw, shs):
        return gds.gmm_decode_stream_fold(
            hid,
            rev,
            wt,
            vc[0],
            w1,
            w2,
            gs[0],
            s1,
            s2,
            jnp.array([0], jnp.int32),
            fuse_act="silu",
            chunk_rows=chunk,
            slots=slots,
            rcap=rcap,
            overlap="comb+hid+mask" if t >= 192 else "",
            compact=compact,
            shared_down=(sha, shw, shs[0]),
            **fp_kw,
        )

    fn = jax.jit(
        jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(P("x"),) * len(args),
            out_specs=P("x"),
            check_vma=False,
        )
    )
    with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
        lowered = fn.lower(*args)
    assert "tpu_custom_call" in lowered.as_text()
    with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
        lowered.compile()


@pytest.mark.parametrize("t", [64, 192, 256, 512, 768])
def test_tpu7x_aot_route_plan_fold_and_route_glue(monkeypatch, t):
    """Deviceless tpu7x:2x2x1 Mosaic AOT for moe_route_plan.fold_plan and
    moe_route_glue.route_glue at MiniMax-M3.1 shapes (E=256, G=32, topk=4)."""
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P

    topo, mesh = _tpu7x_mesh(monkeypatch)
    n_dev = len(topo.devices)
    sh = NamedSharding(mesh, P("x"))
    form = "flat" if t == 512 else "tdec"
    args = (
        jax.ShapeDtypeStruct((n_dev * t, 256), jnp.float32, sharding=sh),
        jax.ShapeDtypeStruct((n_dev, 256), jnp.float32, sharding=sh),
        jax.ShapeDtypeStruct((n_dev * t,), jnp.int32, sharding=sh),
        jax.ShapeDtypeStruct((n_dev,), jnp.int32, sharding=sh),
    )

    def body(scores, bias, pad, start):
        wt, ids = moe_route_glue.route_glue(
            scores,
            bias[0],
            pad,
            topk=4,
            renorm=True,
            scale=1.0,
            out_dtype=jnp.bfloat16,
            form=form,
            interpret=False,
        )
        sizes, rev_t, fw, vc = moe_route_plan.fold_plan(
            ids, wt, start[0], num_experts=32, skip_padded=True, interpret=False
        )
        return sizes, rev_t, fw, vc

    fn = jax.jit(
        jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(P("x"),) * 4,
            out_specs=(P("x"),) * 4,
            check_vma=False,
        )
    )
    with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
        lowered = fn.lower(*args)
    assert "tpu_custom_call" in lowered.as_text()
    with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
        lowered.compile()
