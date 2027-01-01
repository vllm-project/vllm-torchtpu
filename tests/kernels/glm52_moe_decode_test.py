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
"""Check that a hot expert can feed several tiles before its bank rotates."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.experimental.glm52_moe.decode import decode
from vllm_torchtpu.kernels.experimental.glm52_moe.kernel import (
    FusedMoEBlockConfig,
    fused_ep_moe_v2,
)


def _reference(x, w13, w2, gate_scale, up_scale, down_scale, ids, weights):
    """Per-channel FP32 reference with an independent loop over routed tokens."""
    gate, up = jnp.split(w13.astype(jnp.float32), 2, axis=-1)
    gate = gate * gate_scale.squeeze(1)
    up = up * up_scale.squeeze(1)
    down = w2.astype(jnp.float32) * down_scale.squeeze(1)
    rows = x.astype(jnp.float32)
    output = jnp.zeros_like(rows)
    for i, experts in enumerate(ids):
        row = rows[i : i + 1]
        for j, expert in enumerate(experts):
            if expert < 0:
                continue
            act = jax.nn.silu(row @ gate[expert]) * (row @ up[expert])
            output = output.at[i].add((act @ down[expert])[0] * weights[i, j])
    return output.astype(x.dtype)


@pytest.mark.tpu_test
@pytest.mark.multichip
@pytest.mark.parametrize(
    ("rows", "tile", "block_k", "packed_w13_scale"),
    [
        (8, 32, None, False),
        (16, 64, None, True),
        (24, 64, None, True),
        (24, 40, None, False),
        (24, 40, 128, False),
    ],
)
def test_hot_expert_prefetch_matches_independent_loads(
    rows, tile, block_k, packed_w13_scale
):
    ep, experts, hidden, inter = 4, 16, 512, 2048
    devices = jax.devices()
    if devices[0].platform != "tpu" or len(devices) < ep:
        pytest.skip("requires four TPU logical devices")
    mesh = jax.sharding.Mesh(np.array(devices[:ep]), ("ep",))
    rng = np.random.default_rng(274)

    def values(shape, dtype):
        return jnp.asarray(rng.standard_normal(shape, dtype=np.float32), dtype=dtype)

    tokens = ep * rows
    x = values((tokens, hidden), jnp.bfloat16)
    w13 = values((experts, hidden, 2 * inter), jnp.float8_e4m3fn)
    w2 = values((experts, inter, hidden), jnp.float8_e4m3fn)
    # Skip the first local expert, mix full and partial tiles, and leave
    # the last rank with no active experts. Each valid token has eight distinct IDs.
    ids = np.tile(np.array([1, 2, 3, 4, 5, 6, 8, 9], np.int32), (tokens, 1))
    ids[tile - 1 :, 1] = 7
    ids[tile:, 4] = 10
    ids[tile + 1 :, 7] = 11
    # 23 valid rows at top-8 exercise a nonzero remainder in the gather wait.
    ids[-1] = -1
    weights = jax.nn.softmax(values(ids.shape, jnp.float32), axis=-1)
    weights = weights.at[-1].set(0)

    def scales(k, n):
        # The block-scaled path expands each 128x128 scale along N.
        groups = 1 if block_k is None else k // block_k
        width = 1 if block_k is None else 128
        raw = rng.uniform(0.01, 0.04, (experts, groups, 1, n // width))
        return jnp.asarray(raw.repeat(width, axis=-1), jnp.float32)

    gate_scale = scales(hidden, inter)
    up_scale = scales(hidden, inter)
    down_scale = scales(inter, hidden)
    config = FusedMoEBlockConfig(bt=rows, bf=1024, bts=tile, btc=tile)

    def run(mode, *, split_weights=False, packed_tokens=False):
        packed_scale = packed_w13_scale and not packed_tokens
        return fused_ep_moe_v2(
            mesh,
            x.reshape(-1, 2, hidden // 2) if packed_tokens else x,
            w13[:, :, :inter] if split_weights else w13,
            w2,
            w13[:, :, inter:] if split_weights else None,
            weights,
            jnp.asarray(ids),
            8,
            rank=jnp.arange(ep, dtype=jnp.int32)[:, None],
            quant_block_k=block_k,
            w1_scale=jnp.concatenate([gate_scale, up_scale], axis=-1)
            if packed_scale
            else gate_scale,
            w2_scale=down_scale,
            w3_scale=None if packed_scale else up_scale,
            dp_axis_name="ep",
            block_config=config,
            cross_expert_prefetch_mode=mode,
        )

    ref = np.asarray(run("none"))
    actual = np.asarray(run("full"))
    assert np.isfinite(actual).all() and np.any(actual)
    np.testing.assert_array_equal(actual[-1], 0)
    np.testing.assert_array_equal(actual, ref)

    if block_k is None:
        if packed_w13_scale:
            # Packed w13_scale (w3_scale=None) and 2-D tokens must match split
            # gate/up scales and 3-D packed tokens bit-for-bit.
            np.testing.assert_array_equal(
                actual, np.asarray(run("full", packed_tokens=True))
            )
        elif rows == 24:
            # Both gate/up DMA tiles must match separate checkpoint buffers.
            np.testing.assert_array_equal(
                actual, np.asarray(run("full", split_weights=True))
            )
        ref_fp32 = np.asarray(
            _reference(x, w13, w2, gate_scale, up_scale, down_scale, ids, weights),
            dtype=np.float32,
        )
        act_f32 = actual.astype(np.float32)
        cos = float(
            np.dot(act_f32.ravel(), ref_fp32.ravel())
            / (np.linalg.norm(act_f32) * np.linalg.norm(ref_fp32) + 1e-12)
        )
        # At H=512, prequantization embeds the per-token f32 scale into
        # the last 4 FP8 columns (~0.8% of H) plus FP8 rounding => cos ~ 0.991+.
        assert cos > 0.985, f"cosine vs FP32 reference too low: {cos}"


@pytest.mark.tpu_test
@pytest.mark.multichip
@pytest.mark.parametrize("tokens_per_rank", [16, 32, 48])
def test_decode_buckets_and_nan_padding_mask(tokens_per_rank):
    """Exercise decode() for T=16/32/48 with NaN-masked padded rows and empty ranks."""
    ep, experts, hidden, inter = 4, 16, 512, 2048
    devices = jax.devices()
    if devices[0].platform != "tpu" or len(devices) < ep:
        pytest.skip("requires four TPU logical devices")
    mesh = jax.sharding.Mesh(np.array(devices[:ep]), ("ep",))
    groups = ((0, 1), (2, 3))
    sh = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("ep"))
    rep = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    rng = np.random.default_rng(320 + tokens_per_rank)

    w13 = jax.device_put(
        jnp.asarray(
            rng.standard_normal((experts, hidden, 2 * inter)), jnp.float8_e4m3fn
        ),
        sh,
    )
    w2 = jax.device_put(
        jnp.asarray(rng.standard_normal((experts, inter, hidden)), jnp.float8_e4m3fn),
        sh,
    )
    s13 = jax.device_put(
        jnp.asarray(rng.uniform(0.01, 0.04, (experts, 2 * inter)), jnp.float32), sh
    )
    s2 = jax.device_put(
        jnp.asarray(rng.uniform(0.01, 0.04, (experts, hidden)), jnp.float32), sh
    )
    bias = jax.device_put(
        jnp.asarray(rng.uniform(-0.1, 0.1, (experts,)), jnp.float32), rep
    )
    rank = jax.device_put(jnp.arange(ep, dtype=jnp.int32)[:, None], sh)

    # TP2 replicated inputs across 2 DP groups; Zipf skew stresses multi-tile hot paths.
    ranks_e = np.arange(1, experts + 1, dtype=np.float32)
    x_dp = rng.standard_normal((ep // 2, tokens_per_rank, hidden)).astype(np.float32)
    g_dp = (
        rng.standard_normal((ep // 2, tokens_per_rank, experts)) * 0.5
        + (2.0 * ranks_e ** (-1.15))[None, None, :]
    ).astype(np.float32)

    def run(x_dp_arr, g_dp_arr, mesh_ep_ranks=None):
        x_in = jax.device_put(
            jnp.asarray(
                np.repeat(x_dp_arr, 2, axis=0).reshape(ep * tokens_per_rank, hidden),
                jnp.bfloat16,
            ),
            sh,
        )
        g_in = jax.device_put(
            jnp.asarray(
                np.repeat(g_dp_arr, 2, axis=0).reshape(ep * tokens_per_rank, experts),
                jnp.bfloat16,
            ),
            sh,
        )
        out = decode(
            x_in,
            w13,
            w2,
            s13,
            s2,
            g_in,
            rank,
            bias,
            mesh=mesh,
            groups=groups,
            scale=2.5,
            renormalize=True,
            mesh_ep_ranks=mesh_ep_ranks,
        )
        return np.asarray(out).reshape(ep, tokens_per_rank, hidden)

    full = run(x_dp, g_dp)
    assert np.isfinite(full.astype(np.float32)).all() and np.any(full != 0)
    for dp_idx in range(ep // 2):
        np.testing.assert_array_equal(full[2 * dp_idx], full[2 * dp_idx + 1])

    # Half-full NaN mask (second TP rank owns 0 valid rows), single row, and all-empty.
    for valid_rows in (tokens_per_rank // 2, 1, 0):
        g_masked = g_dp.copy()
        g_masked[:, valid_rows:, :] = np.nan
        masked = run(x_dp, g_masked)
        assert np.isfinite(masked.astype(np.float32)).all()
        if valid_rows > 0:
            np.testing.assert_array_equal(
                masked[:, :valid_rows].view(np.uint16),
                full[:, :valid_rows].view(np.uint16),
            )
        if valid_rows < tokens_per_rank:
            np.testing.assert_array_equal(masked[:, valid_rows:], 0)

    # Non-identity mesh_ep_ranks with one empty DP group.
    g_perm = g_dp.copy()
    g_perm[1, :, :] = np.nan
    perm_out = run(x_dp, g_perm, mesh_ep_ranks=(0, 2, 3, 1))
    assert np.isfinite(perm_out.astype(np.float32)).all()
    np.testing.assert_array_equal(perm_out[2:], 0)

    # Fused shared-expert partial in-kernel TP2 peer-DMA matches external TP2
    # all-reduce + routed_output_scale + post-add bit-for-bit, and HLO emits
    # zero standalone reduce-scatter / all-gather / multiply_add / topk pads.
    sp_arr = jax.device_put(
        jnp.asarray(rng.standard_normal((ep * tokens_per_rank, hidden)), jnp.bfloat16),
        sh,
    )
    x_in = jax.device_put(
        jnp.asarray(
            np.repeat(x_dp, 2, axis=0).reshape(ep * tokens_per_rank, hidden),
            jnp.bfloat16,
        ),
        sh,
    )
    g_in = jax.device_put(
        jnp.asarray(
            np.repeat(g_dp, 2, axis=0).reshape(ep * tokens_per_rank, experts),
            jnp.bfloat16,
        ),
        sh,
    )
    fused_fn = jax.jit(
        lambda x_a, g_a, sp_a: decode(
            x_a,
            w13,
            w2,
            s13,
            s2,
            g_a,
            rank,
            bias,
            mesh=mesh,
            groups=groups,
            scale=2.5,
            renormalize=True,
            shared_partial=sp_a,
            routed_output_scale=2.5,
        )
    )
    compiled = fused_fn.lower(x_in, g_in, sp_arr).compile()
    hlo_text = compiled.as_text()
    assert "reduce-scatter(" not in hlo_text
    assert "all-gather(" not in hlo_text
    assert "multiply_add_fusion" not in hlo_text
    assert "tp2_shared-tp2_out" in hlo_text
    assert "pad.topk_weights_hbm" not in hlo_text
    assert "pad.topk_ids_hbm" not in hlo_text

    got_fused = np.asarray(compiled(x_in, g_in, sp_arr)).reshape(
        ep, tokens_per_rank, hidden
    )
    sp_np = np.asarray(sp_arr).reshape(ep, tokens_per_rank, hidden)
    se_sum = np.empty_like(sp_np)
    for g0, g1 in groups:
        s = (sp_np[g0].astype(np.float32) + sp_np[g1].astype(np.float32)).astype(
            sp_np.dtype
        )
        se_sum[g0] = s
        se_sum[g1] = s
    scaled_routed = (full.astype(np.float32) * 2.5).astype(full.dtype)
    ref_fused = (scaled_routed.astype(np.float32) + se_sum.astype(np.float32)).astype(
        full.dtype
    )
    np.testing.assert_array_equal(got_fused.view(np.uint16), ref_fused.view(np.uint16))

    # Verify compatibility with a downstream (16, 128)-tiled residual+norm
    # consumer (mirrors the full decode backbone where bt=24 is not divisible
    # by 16 on dim 0 if output_hbm were left 2-D).
    def fused_with_norm(x_a, g_a, sp_a, res_a):
        y = decode(
            x_a,
            w13,
            w2,
            s13,
            s2,
            g_a,
            rank,
            bias,
            mesh=mesh,
            groups=groups,
            scale=2.5,
            renormalize=True,
            shared_partial=sp_a,
            routed_output_scale=2.5,
        )
        summed = (y.astype(jnp.float32) + res_a.astype(jnp.float32)).astype(y.dtype)
        var = jnp.mean(summed.astype(jnp.float32) ** 2, axis=-1, keepdims=True)
        return (summed.astype(jnp.float32) * jax.lax.rsqrt(var + 1e-6)).astype(y.dtype)

    res_np = rng.standard_normal(x_in.shape).astype(np.float32)
    res_arr = jax.device_put(jnp.asarray(res_np, dtype=jnp.bfloat16), sh)
    norm_out = np.asarray(jax.jit(fused_with_norm)(x_in, g_in, sp_arr, res_arr))
    res_bf16 = np.asarray(res_arr).reshape(ep, tokens_per_rank, hidden)
    ref_sum = (ref_fused.astype(np.float32) + res_bf16.astype(np.float32)).astype(
        ref_fused.dtype
    )
    ref_var = np.mean(ref_sum.astype(np.float32) ** 2, axis=-1, keepdims=True)
    ref_norm = (ref_sum.astype(np.float32) / np.sqrt(ref_var + 1e-6)).astype(
        ref_fused.dtype
    )
    assert np.isfinite(norm_out).all()
    np.testing.assert_allclose(
        norm_out.reshape(ep, tokens_per_rank, hidden).astype(np.float32),
        ref_norm.astype(np.float32),
        rtol=2e-2,
        atol=2e-2,
    )

    with pytest.raises(NotImplementedError, match="TP2 token-replica pairs"):
        decode(
            x_in,
            w13,
            w2,
            s13,
            s2,
            g_in,
            rank,
            bias,
            mesh=mesh,
            groups=(tuple(range(ep)),),
            scale=2.5,
            renormalize=True,
        )

    # Generic fused_ep_moe_v2 shared_partial path + stage/shape guards.
    from vllm_torchtpu.kernels.fused_moe.v2 import WeightFormat, fused_ep_moe_v2

    v2_base = np.asarray(
        fused_ep_moe_v2(
            x_in,
            w13,
            w2,
            s13,
            s2,
            g_in.astype(jnp.float32),
            rank=rank,
            topk=8,
            renormalize=True,
            mesh=mesh,
            weight_format=WeightFormat.FP8,
            act_fn="silu",
            scoring_fn="sigmoid",
            score_bias=bias,
            routed_scaling_factor=2.5,
            token_replica_groups=groups,
        )
    ).reshape(ep, tokens_per_rank, hidden)
    v2_shared = np.asarray(
        fused_ep_moe_v2(
            x_in,
            w13,
            w2,
            s13,
            s2,
            g_in.astype(jnp.float32),
            rank=rank,
            topk=8,
            renormalize=True,
            mesh=mesh,
            weight_format=WeightFormat.FP8,
            act_fn="silu",
            scoring_fn="sigmoid",
            score_bias=bias,
            routed_scaling_factor=2.5,
            token_replica_groups=groups,
            shared_partial=sp_arr,
            routed_output_scale=1.5,
        )
    ).reshape(ep, tokens_per_rank, hidden)
    v2_scaled = (v2_base.astype(np.float32) * 1.5).astype(v2_base.dtype)
    v2_ref = (v2_scaled.astype(np.float32) + se_sum.astype(np.float32)).astype(
        v2_base.dtype
    )
    np.testing.assert_array_equal(v2_shared.view(np.uint16), v2_ref.view(np.uint16))

    with pytest.raises(ValueError, match="stage='fused'"):
        fused_ep_moe_v2(
            x_in,
            w13,
            w2,
            s13,
            s2,
            g_in.astype(jnp.float32),
            rank=rank,
            topk=8,
            renormalize=True,
            mesh=mesh,
            weight_format=WeightFormat.FP8,
            act_fn="silu",
            scoring_fn="sigmoid",
            score_bias=bias,
            token_replica_groups=groups,
            stage="route",
            shared_partial=sp_arr,
        )

    with pytest.raises(ValueError, match="shared_partial must match x shape"):
        fused_ep_moe_v2(
            x_in,
            w13,
            w2,
            s13,
            s2,
            g_in.astype(jnp.float32),
            rank=rank,
            topk=8,
            renormalize=True,
            mesh=mesh,
            weight_format=WeightFormat.FP8,
            act_fn="silu",
            scoring_fn="sigmoid",
            score_bias=bias,
            token_replica_groups=groups,
            shared_partial=sp_arr[:, : hidden // 2],
        )
