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
"""Non-EP routed MoE under TPU_MOE_TP_MATMUL_COMBINE and TPU_MOE_GMM_BUCKET_ROWS.

gmm_v2 runs in TPU interpret mode on CPU (see test_gmm_v2_interpret.py) at
Qwen3.8-2.4T's MoE TP32 shard: hidden 8192, 64 expert columns a rank. The
matmul combine is checked against the gather combine and a float32
reference; the small-group tiling against the default tiling.

The TP32 cases with all 512 experts and 16, 128 and 256 tokens at top-10 take
minutes and several GB on CPU; they run only with MOE_TP32_INTERPRET=1.
"""

import functools
import os

import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from tests.kernels import test_gmm_v2_interpret as gmm_interpret
from tests.kernels.test_gmm_v2_interpret import (
    SHARD,
    H,
    _f32,
    _rel_l2,
    _silu_mul,
    _weights,
)
from vllm_torchtpu.kernels.megablox import gmm_v2 as gmm
from vllm_torchtpu.layers.core import fused_moe_gmm

# The interpreter fixtures of the gmm_v2 interpret tests.
interpret_reshape = gmm_interpret.interpret_reshape
interpreted_chip = gmm_interpret.interpreted_chip


def _flags(monkeypatch, *, matmul_combine: bool, bucket_rows: int):
    monkeypatch.setattr(fused_moe_gmm, "_TP_MATMUL_COMBINE", matmul_combine)
    monkeypatch.setattr(fused_moe_gmm, "_GMM_BUCKET_ROWS", bucket_rows)
    fused_moe_gmm.fused_moe_func.clear_cache()
    gmm.gmm_v2.clear_cache()


def _routing(rng, tokens: int, experts: int, topk: int):
    ids = np.stack([rng.choice(experts, topk, replace=False) for _ in range(tokens)])
    weights = rng.dirichlet(np.ones(topk), size=tokens)
    return ids.astype(np.int32), weights


def _reference(x, ids, weights, w):
    """out[t] = sum_k weight * silu_mul(x[t] @ w13[e]) @ w2[e], in float32."""
    w13_f, w2_f = _f32(w)
    x_f = np.asarray(x, np.float32)
    ref = np.zeros((x_f.shape[0], H), np.float32)
    for t in range(x_f.shape[0]):
        for e, weight in zip(ids[t], weights[t]):
            ref[t] += weight * (_silu_mul(x_f[t] @ w13_f[e]) @ w2_f[e])
    return ref


def _run(x, ids, weights, w, *, topk, skip_padded_tokens=False):
    return fused_moe_gmm.fused_moe_func(
        x,
        w.w13,
        w.w2,
        w.s13,
        w.s2,
        None,
        None,
        jnp.asarray(weights, jnp.bfloat16),
        jnp.asarray(ids, jnp.int32),
        topk=topk,
        activation="silu",
        use_ep=False,
        use_sparse_core=False,
        skip_padded_tokens=skip_padded_tokens,
    )


@pytest.mark.parametrize("bucket_rows", [0, 16])
def test_matmul_combine_matches_gather_combine_and_reference(
    interpreted_chip, monkeypatch, bucket_rows
):
    rng = np.random.default_rng(11)
    experts, tokens, topk = 8, 16, 4
    w = _weights(rng, experts)
    x = jnp.asarray(rng.normal(size=(tokens, H)), jnp.bfloat16)
    ids, weights = _routing(rng, tokens, experts, topk)

    _flags(monkeypatch, matmul_combine=False, bucket_rows=0)
    gather = np.asarray(_run(x, ids, weights, w, topk=topk), np.float32)
    _flags(monkeypatch, matmul_combine=True, bucket_rows=bucket_rows)
    matmul = np.asarray(_run(x, ids, weights, w, topk=topk), np.float32)

    ref = _reference(x, ids, weights, w)
    assert _rel_l2(gather, ref) < 0.06
    assert _rel_l2(matmul, ref) < 0.06
    # Same expert outputs; the combines differ only in bf16 rounding (the
    # gather form rounds each weighted row, the matmul sums exact products).
    assert _rel_l2(matmul, gather) < 1e-2
    np.testing.assert_allclose(matmul, gather, rtol=2e-2, atol=2e-2)


def test_matmul_combine_keeps_bad_rows_with_their_token(interpreted_chip, monkeypatch):
    """Padded rows with NaN hidden states touch no other token's output."""
    rng = np.random.default_rng(12)
    experts, tokens, topk, valid = 8, 16, 4, 11
    w = _weights(rng, experts)
    x = np.asarray(rng.normal(size=(tokens, H)), np.float32)
    ids, weights = _routing(rng, tokens, experts, topk)
    x[valid:] = np.nan
    weights[valid:] = 0.0  # zero_routing_weights_for_padding
    x = jnp.asarray(x, jnp.bfloat16)
    ref = _reference(x[:valid], ids[:valid], weights[:valid], w)

    _flags(monkeypatch, matmul_combine=True, bucket_rows=0)
    for skip in (False, True):
        out = np.asarray(
            _run(x, ids, weights, w, topk=topk, skip_padded_tokens=skip), np.float32
        )
        assert np.isfinite(out).all()
        assert _rel_l2(out[:valid], ref) < 0.06
        np.testing.assert_array_equal(out[valid:], 0.0)


def test_small_group_tiling_matches_default(interpreted_chip, monkeypatch):
    """Both GMMs at 16- and 32-row buckets give the default tiling's rows,
    with groups longer than tile_m and empty groups."""
    # A grid step whose rows end exactly at tile_m reads the sublane row past
    # its output block for the partial-row carry, then selects zeros instead
    # (gmm_v2 runs with bounds checks off). Let the interpreter return
    # uninitialized values for that read, as the TPU does.
    pallas_call = gmm.pl.pallas_call.func
    monkeypatch.setattr(
        gmm.pl,
        "pallas_call",
        functools.partial(
            pallas_call,
            interpret=pltpu.InterpretParams(out_of_bounds_reads="uninitialized"),
        ),
    )
    gmm.gmm_v2.clear_cache()
    rng = np.random.default_rng(13)
    sizes = np.asarray([3, 0, 70, 1, 0, 5, 2, 129, 6, 0])
    tokens = int(sizes.sum())
    experts = len(sizes)
    w = _weights(rng, experts)
    x = jnp.asarray(rng.normal(size=(tokens, H)), jnp.bfloat16)
    group_sizes = jnp.asarray(sizes, jnp.int32)

    def both(tile_info):
        h = gmm.gmm_v2(
            x,
            w.w13,
            group_sizes,
            rhs_scale=w.s13,
            fuse_act="silu",
            zero_initialize=False,
            tile_info=tile_info,
        )
        y = gmm.gmm_v2(
            h,
            w.w2,
            group_sizes,
            rhs_scale=w.s2,
            zero_initialize=False,
            preferred_element_type=jnp.bfloat16,
            tile_info=tile_info,
        )
        return np.asarray(h, np.float32), np.asarray(y, np.float32)

    h_ref, y_ref = both(gmm.calculate_tiling)
    for rows in (16, 32):
        h, y = both(gmm.SmallGroupTiling(rows))
        np.testing.assert_allclose(h, h_ref, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(y, y_ref, rtol=1e-6, atol=1e-6)


def test_small_group_tiling_sizes(interpreted_chip):
    lhs = jnp.zeros((2560, H), jnp.bfloat16)
    sizes = jnp.zeros((512,), jnp.int32)
    offset = jnp.zeros((1,), jnp.int32)
    configs = functools.partial(
        gmm.make_gmm_configs,
        vmem_limit_bytes=int(interpreted_chip.vmem_capacity_bytes * 0.9),
        out_dtype=None,
        acc_dtype=None,
        maybe_quantize_lhs=True,
        zero_initialize=False,
    )
    w13 = jnp.zeros((512, H, 2 * SHARD), jnp.float8_e4m3fn)
    s13 = jnp.ones((512, 1, 1, 2 * SHARD), jnp.float32)
    default = configs(
        lhs,
        w13,
        s13,
        None,
        sizes,
        offset,
        tile_info=gmm.calculate_tiling,
        fuse_act="silu",
    ).tiles
    small = configs(
        lhs,
        w13,
        s13,
        None,
        sizes,
        offset,
        tile_info=gmm.SmallGroupTiling(20),
        fuse_act="silu",
    ).tiles
    # Rounded up to the bf16 sublane tiling; tile_k and tile_n unchanged.
    assert (small.bucket_base, small.tile_m) == (32, 128)
    assert (small.tile_k, small.tile_n) == (default.tile_k, default.tile_n)
    # Never above the default bucket.
    large = configs(
        lhs,
        w13,
        s13,
        None,
        sizes,
        offset,
        tile_info=gmm.SmallGroupTiling(1024),
        fuse_act="silu",
    ).tiles
    assert large == default


def test_tile_choice_follows_rows_per_expert(monkeypatch):
    monkeypatch.setattr(fused_moe_gmm, "_GMM_BUCKET_ROWS", 0)
    assert fused_moe_gmm.gmm_tile_info(2560, 512) is gmm.calculate_tiling
    monkeypatch.setattr(fused_moe_gmm, "_GMM_BUCKET_ROWS", 32)
    assert fused_moe_gmm.gmm_tile_info(2560, 512) == gmm.SmallGroupTiling(32)
    assert fused_moe_gmm.gmm_tile_info(32 * 512, 512) == gmm.SmallGroupTiling(32)
    # A prefill chunk averages more rows per expert: default tiling.
    assert fused_moe_gmm.gmm_tile_info(30720, 512) is gmm.calculate_tiling


@pytest.mark.skipif(
    os.environ.get("MOE_TP32_INTERPRET") != "1",
    reason="all 512 experts on CPU take minutes; set MOE_TP32_INTERPRET=1",
)
@pytest.mark.parametrize("tokens", [16, 128, 256])
def test_tp32_all_experts(interpreted_chip, monkeypatch, tokens):
    """TP32 decode shapes: 512 experts, top-10, flags off against flags on."""
    rng = np.random.default_rng(tokens)
    experts, topk = 512, 10
    w = _weights(rng, experts)
    x = jnp.asarray(rng.normal(size=(tokens, H)), jnp.bfloat16)
    # Router-like skew: a softmax over random logits picks the top 10.
    logits = rng.normal(size=(tokens, experts)) * 2.0
    ids = np.argsort(-logits, axis=1)[:, :topk].astype(np.int32)
    picked = np.take_along_axis(logits, ids, axis=1)
    weights = np.exp(picked - picked.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)

    _flags(monkeypatch, matmul_combine=False, bucket_rows=0)
    base = np.asarray(_run(x, ids, weights, w, topk=topk), np.float32)
    _flags(monkeypatch, matmul_combine=True, bucket_rows=32)
    new = np.asarray(_run(x, ids, weights, w, topk=topk), np.float32)
    ref = _reference(x, ids, weights, w)
    print(
        f"tokens={tokens} rel_l2 base/ref={_rel_l2(base, ref):.4g} "
        f"new/ref={_rel_l2(new, ref):.4g} new/base={_rel_l2(new, base):.4g} "
        f"max|new-base|={np.abs(new - base).max():.4g}"
    )
    assert _rel_l2(base, ref) < 0.06
    assert _rel_l2(new, ref) < 0.06
    assert _rel_l2(new, base) < 1e-2
    np.testing.assert_allclose(new, base, rtol=2e-2, atol=2e-2)
