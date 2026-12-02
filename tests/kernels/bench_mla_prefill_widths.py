# SPDX-License-Identifier: Apache-2.0
"""1-host TPU microbenchmark and bit-exactness check for prefill MLA live widths.

Measures the served 4096-token DCP16 sparse MLA prefill call (64 heads, 512 NOPE +
128 raw-head PE with q_rope_table, SparseCore packed NOPE + packed ROPE caches,
packed gather, gather_window_cache, out_pieces=2 with edge ordering) across
realistic per-rank live-key count distributions at ~110K global context (~6.9K
local keys/rank, mean 128 live keys/token/rank).
"""

from __future__ import annotations

import time

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.mla.sparse import kernel as sparse_mla
from vllm_torchtpu.kernels.mla.sparse import native_sc_cache_layout

pytestmark = pytest.mark.tpu_test

QUERY_TOKENS = 4096
NUM_HEADS = 64
NOPE_DIM = 512
ROPE_DIM = 64
Q_PE_DIM = 128
TOPK = 2048
PAGE_SIZE = 256
NUM_SEQS = 2
PAGES_PER_SEQ = 28  # 7,168 local tokens/seq -> ~114.7K global context across DCP16
TOTAL_PAGES = NUM_SEQS * PAGES_PER_SEQ
SERVED_LEVERS = sparse_mla.MIXED_BODY_DEFAULT + sparse_mla.MIXED_KERNEL_V2_LEVERS


def _build_served_prefill_problem(seed: int = 20261115) -> dict:
    rng = np.random.default_rng(seed)
    k_scale = 0.75

    nope_vals = rng.uniform(-1.0, 1.0, (TOTAL_PAGES, PAGE_SIZE, NOPE_DIM)).astype(
        np.float32
    )
    nope_fp8 = jnp.asarray(nope_vals / k_scale).astype(jnp.float8_e4m3fn)
    nope_u8 = np.asarray(jax.lax.bitcast_convert_type(nope_fp8, jnp.uint8)).reshape(
        TOTAL_PAGES, PAGE_SIZE, 4, 128
    )
    sc_nope = jnp.asarray(native_sc_cache_layout.pack_nope(nope_u8))

    rope_vals = rng.uniform(-1.0, 1.0, (TOTAL_PAGES, PAGE_SIZE, ROPE_DIM)).astype(
        np.float32
    )
    rope_fp8 = jnp.asarray(rope_vals / k_scale).astype(jnp.float8_e4m3fn)
    rope_u8 = np.asarray(jax.lax.bitcast_convert_type(rope_fp8, jnp.uint8))
    sc_rope = jnp.asarray(native_sc_cache_layout.pack_rope_packed(rope_u8))

    q_nope = jnp.asarray(
        rng.standard_normal((QUERY_TOKENS, NUM_HEADS, NOPE_DIM), np.float32) * 0.5,
        dtype=jnp.bfloat16,
    )
    q_pe = jnp.asarray(
        rng.standard_normal((QUERY_TOKENS, NUM_HEADS, Q_PE_DIM), np.float32) * 0.5,
        dtype=jnp.bfloat16,
    )
    angle = rng.uniform(0.0, 2.0 * np.pi, (QUERY_TOKENS, 32)).astype(np.float32)
    cos, sin = np.cos(angle), np.sin(angle)
    q_rope_table = jnp.asarray(
        np.stack(
            [np.tile(cos, 4), np.concatenate([-sin, sin, -sin, sin], axis=1)], axis=1
        )
    )

    page_table = jnp.asarray(rng.permutation(TOTAL_PAGES).astype(np.int32))
    cu_q_lens = jnp.array([0, 2048, QUERY_TOKENS], dtype=jnp.int32)
    distribution = jnp.array([0, 0, NUM_SEQS], dtype=jnp.int32)
    return {
        "q_nope": q_nope,
        "q_pe": q_pe,
        "q_rope_table": q_rope_table,
        "sc_nope": sc_nope,
        "sc_rope": sc_rope,
        "page_table": page_table,
        "cu_q_lens": cu_q_lens,
        "distribution": distribution,
        "local_seq_len": PAGES_PER_SEQ * PAGE_SIZE,
    }


def _make_topk_for_counts(
    rng: np.random.Generator, counts: np.ndarray, local_seq_len: int
) -> tuple[jax.Array, np.ndarray]:
    counts = np.clip(counts, 0, TOPK).astype(np.int32)
    # Build prefix-packed logical positions < local_seq_len, -1 in tail.
    base = rng.integers(0, local_seq_len, size=(QUERY_TOKENS, TOPK), dtype=np.int32)
    live = np.arange(TOPK)[None, :] < counts[:, None]
    topk = np.where(live, base, -1).astype(np.int32)
    owns = counts > 0
    topk[:, 0] = np.where(owns, topk[:, 0], 0)
    # Compute step-max atom histogram (16 tokens/step, 64 keys/atom).
    step_max = counts.reshape(-1, 16).max(axis=1)
    atoms = np.minimum((step_max + 63) // 64, 8)
    return jnp.asarray(topk), atoms


def test_rejects_non_atom_multiple_mixed_live_widths():
    z = jnp.zeros((16, 8, 576), jnp.bfloat16)
    idx = jnp.zeros((16, 2048), jnp.int32)
    cu = jnp.array([0, 16], jnp.int32)
    dist = jnp.array([0, 0, 1], jnp.int32)
    with pytest.raises(ValueError, match="multiples of 64"):
        sparse_mla.sparse_ragged_paged_attention(
            z,
            jnp.zeros((4, 256, 128), jnp.uint32),
            jnp.zeros((4, 64, 128), jnp.uint32),
            idx,
            jnp.arange(4, dtype=jnp.int32),
            cu,
            dist,
            cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
            topk_cap=512,
            mixed_live_gather=True,
            mixed_live_widths=(96, 256),
        )


def test_bench_prefill_4096_live_widths():
    if jax.devices()[0].platform != "tpu":
        pytest.skip("Prefill MLA benchmark requires a TPU")

    prob = _build_served_prefill_problem(seed=20261115)
    rng = np.random.default_rng(42)
    local_len = prob["local_seq_len"]

    # Three realistic DCP16 ownership distributions (mean 128 = 2048 / 16):
    # D1: Independent uniform picks -> Binomial(2048, 1/16), sd ~11.
    # D2: 4-token clumped picks (--cp-kv-cache-interleave-size 4) -> 4 * Binomial(512, 1/16), sd ~22.
    # D3: Dispersed / non-uniform -> Normal(128, 30) with 2% overflow >256.
    dists = {
        "D1_binom_sd11": rng.binomial(TOPK, 1.0 / 16.0, size=QUERY_TOKENS),
        "D2_clump4_sd22": 4 * rng.binomial(TOPK // 4, 1.0 / 16.0, size=QUERY_TOKENS),
        "D3_norm_sd30": np.where(
            rng.random(QUERY_TOKENS) < 0.02,
            rng.integers(260, 420, size=QUERY_TOKENS),
            rng.normal(128.0, 30.0, size=QUERY_TOKENS),
        ),
        "D4_ragged_ramp_110k": np.concatenate(
            [
                # First seq: ramp from early prompt (mean 0..128) to full topk.
                rng.binomial(
                    np.minimum(np.arange(1, 2049) * 2, TOPK),
                    1.0 / 16.0,
                ),
                # Second seq: clumped full-context agent turn.
                4 * rng.binomial(TOPK // 4, 1.0 / 16.0, size=2048),
            ]
        ),
    }

    arms = {
        "A0_served_256_384": dict(
            mixed_live_widths=(256, 384),
            gather_and_attention_chunk_size=512,
            mixed_body_levers=SERVED_LEVERS,
        ),
        "A1_widths_128_256_384": dict(
            mixed_live_widths=(128, 256, 384),
            gather_and_attention_chunk_size=512,
            mixed_body_levers=SERVED_LEVERS,
        ),
        "A2_widths_192_256_384": dict(
            mixed_live_widths=(192, 256, 384),
            gather_and_attention_chunk_size=512,
            mixed_body_levers=SERVED_LEVERS,
        ),
        "A3_widths_128_192_256_384": dict(
            mixed_live_widths=(128, 192, 256, 384),
            gather_and_attention_chunk_size=512,
            mixed_body_levers=SERVED_LEVERS,
        ),
        "A4_widths_64_128_192_256_384": dict(
            mixed_live_widths=(64, 128, 192, 256, 384),
            gather_and_attention_chunk_size=512,
            mixed_body_levers=SERVED_LEVERS,
        ),
        "A5_nopair_192_256_384": dict(
            mixed_live_widths=(192, 256, 384),
            gather_and_attention_chunk_size=512,
            mixed_body_levers=sparse_mla.MIXED_BODY_DEFAULT + ("fxskip",),
        ),
    }

    compiled = {}
    for arm_name, arm_kw in arms.items():

        def _make_fn(kw):
            @jax.jit
            def _fn(q_nope, q_pe, q_rope_table, sc_nope, sc_rope, topk, pt, cu, dist):
                return sparse_mla.sparse_ragged_paged_attention(
                    q_nope,
                    sc_nope,
                    sc_rope,
                    topk,
                    pt,
                    cu,
                    dist,
                    sm_scale=0.0625,
                    k_scale=0.75,
                    return_lse=True,
                    cache_layout=sparse_mla.SPARSECORE_CACHE_LAYOUT,
                    topk_cap=512,
                    small_chunk_batch_size=4,
                    small_chunk_tokens=32,
                    is_dcp_mode=True,
                    q_pe=q_pe,
                    q_rope_table=q_rope_table,
                    lse_lane_dense=True,
                    lse_mask_empty=True,
                    mixed_live_gather=True,
                    mixed_fused_prep=True,
                    packed_rope=True,
                    packed_gather=True,
                    gather_window_cache=True,
                    out_pieces=2,
                    out_pieces_order="edge",
                    **kw,
                )

            return _fn

        compiled[arm_name] = _make_fn(arm_kw)

    print("\n=== MLA 4096-token DCP16 Prefill Benchmark ===")
    for dist_name, raw_counts in dists.items():
        topk, atoms = _make_topk_for_counts(rng, raw_counts, local_len)
        hist = {int(a) * 64: int((atoms == a).sum()) for a in sorted(set(atoms))}
        print(f"\n--- Distribution {dist_name}: 16-tok step atom*64 hist={hist} ---")
        ref_out_bits = None
        ref_lse_bits = None
        base_us = None
        for arm_name, fn in compiled.items():
            args = (
                prob["q_nope"],
                prob["q_pe"],
                prob["q_rope_table"],
                prob["sc_nope"],
                prob["sc_rope"],
                topk,
                prob["page_table"],
                prob["cu_q_lens"],
                prob["distribution"],
            )
            # Warmup & bit-exactness check against A0.
            for _ in range(4):
                res = fn(*args)
                jax.block_until_ready(res)
            # out_pieces=2 returns ((o0, lse0), (o1, lse1)) or (out, lse).
            flat = jax.tree.leaves(res)
            bits = [
                np.asarray(jax.lax.bitcast_convert_type(x, jnp.uint16))
                if x.dtype == jnp.bfloat16
                else np.asarray(x).view(np.uint32)
                for x in flat
            ]
            if ref_out_bits is None:
                ref_out_bits = bits
            else:
                for b_got, b_ref in zip(bits, ref_out_bits):
                    np.testing.assert_array_equal(
                        b_got, b_ref, err_msg=f"{dist_name} {arm_name}"
                    )

            times_us = []
            for _ in range(25):
                t0 = time.perf_counter()
                r = fn(*args)
                jax.block_until_ready(r)
                times_us.append((time.perf_counter() - t0) * 1e6)
            med_us = float(np.median(times_us))
            p10_us = float(np.percentile(times_us, 10))
            if base_us is None:
                base_us = med_us
            pct = (med_us - base_us) / base_us * 100.0
            step_78_ms = (med_us - base_us) * 78.0 / 1000.0
            print(
                f"  {arm_name:28s}: median={med_us:7.1f} us (p10={p10_us:7.1f} us)  "
                f"delta={pct:+6.2f}%  78-layer_delta={step_78_ms:+6.2f} ms"
            )
