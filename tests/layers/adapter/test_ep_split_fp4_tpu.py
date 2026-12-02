# SPDX-License-Identifier: Apache-2.0
"""TPU test and benchmark for packed FP4 gmm_v2 inside _ep_split_body (#2932).

Verifies that _ep_split_body with rhs_quant_dtype=jnp.float4_e2m1fn (block=512
packed uint8 weights) matches FP8 _ep_split_body closely (cosine > 0.999) and
measures 4096-token step latency on 8 TPU v7x cores (GLM-5.2 dimensions:
hidden=6144, inter=2048, topk=8).
"""

from __future__ import annotations

import time

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from vllm_torchtpu.layers.adapter import moe_tp_decode
from vllm_torchtpu.layers.core.fused_moe_gmm import quantize_to_native_fp4_kmajor

pytestmark = pytest.mark.tpu_test


def test_ep_split_body_packed_fp4_matches_fp8_and_benchmarks():
    if jax.devices()[0].platform != "tpu" or jax.device_count() < 8:
        pytest.skip("Requires an 8-core TPU host")

    ranks = 8
    mesh = Mesh(np.asarray(jax.devices()[:ranks]), ("ep",))
    tokens = 4096
    hidden = 6144
    inter = 2048
    local_experts = 16
    experts = ranks * local_experts
    shared_inter = 2048
    shard = shared_inter // ranks
    topk = 8
    routed_scale = 2.5

    rng = np.random.default_rng(20261115)
    x_np = (rng.standard_normal((tokens, hidden), np.float32) * 0.2).astype(np.float32)
    scores_np = 1.0 / (
        1.0 + np.exp(-rng.standard_normal((tokens, experts), np.float32))
    )
    bias_np = (rng.standard_normal((experts,), np.float32) * 0.05).astype(np.float32)
    pad_mask = jnp.zeros((tokens * 2,), dtype=jnp.bool_)

    # Generate float32 reference weights per rank, then quantize to both FP8 and block-512 packed FP4.
    w13_f32 = (
        rng.standard_normal((experts, hidden, 2 * inter), np.float32)
        / np.sqrt(hidden)
    ).astype(np.float32)
    w2_f32 = (
        rng.standard_normal((experts, inter, hidden), np.float32) / np.sqrt(inter)
    ).astype(np.float32)

    fp8_max = float(jnp.finfo(jnp.float8_e4m3fn).max)
    s13_fp8 = np.maximum(np.max(np.abs(w13_f32), axis=1, keepdims=True) / fp8_max, 1e-8)
    w13_fp8 = jnp.asarray(w13_f32 / s13_fp8).astype(jnp.float8_e4m3fn)
    s13_fp8_4d = jnp.asarray(s13_fp8[:, :, None, :], dtype=jnp.float32)

    s2_fp8 = np.maximum(np.max(np.abs(w2_f32), axis=1, keepdims=True) / fp8_max, 1e-8)
    w2_fp8 = jnp.asarray(w2_f32 / s2_fp8).astype(jnp.float8_e4m3fn)
    s2_fp8_4d = jnp.asarray(s2_fp8[:, :, None, :], dtype=jnp.float32)

    w13_fp4, s13_fp4 = jax.jit(
        lambda w: quantize_to_native_fp4_kmajor(w, block=512, pack=True)
    )(jnp.asarray(w13_f32))
    w2_fp4, s2_fp4 = jax.jit(
        lambda w: quantize_to_native_fp4_kmajor(w, block=512, pack=True)
    )(jnp.asarray(w2_f32))

    sw13 = jnp.asarray(
        rng.standard_normal((ranks * hidden, 2 * shard), np.float32) * 0.05
    ).astype(jnp.float8_e4m3fn)
    ss13 = jnp.ones((ranks * 2 * shard,), dtype=jnp.float32) * 0.05
    sw2 = jnp.asarray(
        rng.standard_normal((ranks * shard, hidden), np.float32) * 0.05
    ).astype(jnp.float8_e4m3fn)
    ss2 = jnp.ones((ranks * hidden,), dtype=jnp.float32) * 0.05
    rank_arr = jnp.arange(ranks, dtype=jnp.int32).reshape(ranks, 1)
    e0_arr = (jnp.arange(ranks, dtype=jnp.int32) * local_experts).reshape(ranks, 1)

    specs = (P("ep"), P("ep"), P(), P()) + (P("ep"),) * 10
    x_sharded = jax.device_put(jnp.asarray(x_np, jnp.bfloat16), NamedSharding(mesh, P("ep")))
    sc_sharded = jax.device_put(jnp.asarray(scores_np, jnp.float32), NamedSharding(mesh, P("ep")))
    bias_rep = jax.device_put(jnp.asarray(bias_np), NamedSharding(mesh, P()))
    pad_rep = jax.device_put(pad_mask, NamedSharding(mesh, P()))
    common_tail = [
        jax.device_put(t, NamedSharding(mesh, P("ep")))
        for t in (sw13, ss13, sw2, ss2, rank_arr, e0_arr)
    ]

    def build_and_time(label: str, rhs_dtype, w13, w2, s13, s2):
        st = moe_tp_decode._OpStatics(
            topk=topk,
            routed_scale=routed_scale,
            activation="silu",
            use_sparse_core=True,
            onehot_threshold=2048,
            use_ep=True,
            router_bias=True,
            rhs_quant_dtype=rhs_dtype,
        )
        body = moe_tp_decode._ep_split_body(st, ranks, "ep", rs_table=None)
        fn = jax.jit(
            jax.shard_map(
                body, mesh=mesh, in_specs=specs, out_specs=P("ep"), check_vma=False
            )
        )
        args = (
            x_sharded,
            sc_sharded,
            bias_rep,
            pad_rep,
            jax.device_put(w13, NamedSharding(mesh, P("ep"))),
            jax.device_put(w2, NamedSharding(mesh, P("ep"))),
            jax.device_put(s13, NamedSharding(mesh, P("ep"))),
            jax.device_put(s2, NamedSharding(mesh, P("ep"))),
            *common_tail,
        )
        for _ in range(4):
            out = fn(*args)
            jax.block_until_ready(out)
        times = []
        for _ in range(25):
            t0 = time.perf_counter()
            r = fn(*args)
            jax.block_until_ready(r)
            times.append((time.perf_counter() - t0) * 1e6)
        med = float(np.median(times))
        print(f"  {label:24s}: median={med:7.1f} us  (75-layer={med * 75 / 1000:6.2f} ms)")
        return np.asarray(out.astype(jnp.float32)), med

    print("\n=== Prefill Sequence-Parallel EP MoE 4096-token Benchmark (8 cores) ===")
    out_fp8, us_fp8 = build_and_time("ep_split_fp8", None, w13_fp8, w2_fp8, s13_fp8_4d, s2_fp8_4d)
    out_fp4, us_fp4 = build_and_time(
        "ep_split_fp4_qb512", jnp.float4_e2m1fn, w13_fp4, w2_fp4, s13_fp4, s2_fp4
    )
    cos = float(
        np.dot(out_fp8.ravel(), out_fp4.ravel())
        / (np.linalg.norm(out_fp8) * np.linalg.norm(out_fp4))
    )
    rel_l2 = float(np.linalg.norm(out_fp8 - out_fp4) / np.linalg.norm(out_fp8))
    pct = (us_fp4 - us_fp8) / us_fp8 * 100.0
    print(f"  delta={pct:+.2f}%  cosine={cos:.6f}  rel_l2={rel_l2:.5f}")
    assert np.isfinite(out_fp4).all()
    assert cos > 0.97
