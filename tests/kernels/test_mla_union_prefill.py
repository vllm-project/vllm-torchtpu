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
"""Unit and TPU parity tests for Token-Level 16Q/64Q Union Sparse MLA Prefill."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.mla.sparse import kernel as sparse_mla
from vllm_torchtpu.kernels.mla.sparse import native_sc_cache_layout as sc_layout
from vllm_torchtpu.kernels.mla.sparse import union_kernel


def _make_fp8_kv_caches(
    rng: np.random.Generator,
    num_pages: int,
    page_size: int,
) -> tuple[np.ndarray, np.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Builds FP8 NOPE/ROPE raw arrays plus unified and split native-SC caches."""
    total_tokens = num_pages * page_size
    # Small bounded Gaussian values to stay well within FP8 E4M3 range.
    nope_f32 = rng.normal(0.0, 0.35, size=(total_tokens, 512)).astype(np.float32)
    rope_f32 = rng.normal(0.0, 0.35, size=(total_tokens, 64)).astype(np.float32)
    nope_fp8 = jnp.asarray(nope_f32, dtype=jnp.float8_e4m3fn)
    rope_fp8 = jnp.asarray(rope_f32, dtype=jnp.float8_e4m3fn)
    nope_u8 = np.asarray(jax.lax.bitcast_convert_type(nope_fp8, jnp.uint8))
    rope_u8 = np.asarray(jax.lax.bitcast_convert_type(rope_fp8, jnp.uint8))

    unified_sc = jnp.asarray(
        sc_layout.pack_unified_cache(nope_u8, rope_u8, page_size=page_size)
    )
    split_nope_sc = jnp.asarray(
        sc_layout.pack_nope(nope_u8.reshape(num_pages, page_size, 4, 128))
    )
    split_rope_sc = jnp.asarray(
        sc_layout.pack_rope_packed(rope_u8.reshape(num_pages, page_size, 64))
    )
    return (
        np.asarray(nope_fp8.astype(jnp.float32)),
        np.asarray(rope_fp8.astype(jnp.float32)),
        unified_sc,
        split_nope_sc,
        split_rope_sc,
    )


def _reference_sparse_attention_numpy(
    q_nope: np.ndarray,  # [T, H, 512] f32
    q_pe: np.ndarray,  # [T, H, 64] f32
    kv_nope: np.ndarray,  # [total_kv, 512] f32
    kv_rope: np.ndarray,  # [total_kv, 64] f32
    topk_indices: np.ndarray,  # [T, K] i32
    page_indices: np.ndarray | None,
    cu_q_lens: np.ndarray,
    token_end: int,
    *,
    page_size: int,
    sm_scale: float,
    k_scale: float,
    dedup_per_query: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact float64 ground-truth sparse attention over physical KV rows."""
    t_len, num_heads, nope_dim = q_nope.shape
    out = np.zeros((t_len, num_heads, nope_dim), dtype=np.float32)
    lse = np.full((t_len, num_heads), -np.inf, dtype=np.float32)

    max_seqs = cu_q_lens.shape[0] - 1
    page_table = (
        page_indices.reshape(max_seqs, -1) if page_indices is not None else None
    )

    seq_of_tok = np.zeros(t_len, dtype=np.int32)
    for s in range(max_seqs):
        seq_of_tok[cu_q_lens[s] : cu_q_lens[s + 1]] = s

    for t in range(min(token_end, t_len)):
        row = topk_indices[t]
        valid = row[row >= 0]
        if valid.size == 0:
            continue
        if page_table is not None:
            s = seq_of_tok[t]
            phys = page_table[s, valid // page_size] * page_size + (valid % page_size)
        else:
            phys = valid
        if dedup_per_query:
            phys = np.unique(phys)

        kn = kv_nope[phys].astype(np.float64)  # [M, 512]
        kr = kv_rope[phys].astype(np.float64)  # [M, 64]
        qn = q_nope[t].astype(np.float64)  # [H, 512]
        qp = q_pe[t].astype(np.float64)  # [H, 64]

        scores = (qn @ kn.T + qp @ kr.T) * (sm_scale * k_scale)  # [H, M]
        m = np.max(scores, axis=-1, keepdims=True)
        p = np.exp(scores - m)
        l_sum = np.sum(p, axis=-1, keepdims=True)
        pv = (p @ kn) * k_scale
        out[t] = (pv / l_sum).astype(np.float32)
        lse[t] = (m[:, 0] + np.log(l_sum[:, 0])).astype(np.float32)

    return out, lse


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    if denom == 0.0:
        return 1.0 if np.allclose(af, bf) else 0.0
    return float(np.dot(af, bf) / denom)


@pytest.mark.parametrize("chunk_q", [16, 32, 64])
def test_prepare_union_plan_exact_dedup_and_masks(chunk_q: int):
    """Verifies token-level unique set, membership masks, paging, and -1 handling."""
    rng = np.random.default_rng(42 + chunk_q)
    num_tokens = 128
    topk = 128
    page_size = 32
    num_pages = 32
    max_seqs = 2
    pages_per_seq = 16

    # Two sequences sharing pages 0..3 (prefix cache hit) and disjoint pages 4..15.
    page_table = np.zeros((max_seqs, pages_per_seq), dtype=np.int32)
    page_table[0] = np.arange(0, 16, dtype=np.int32)
    page_table[1, :4] = np.arange(0, 4, dtype=np.int32)
    page_table[1, 4:] = np.arange(16, 28, dtype=np.int32)
    page_indices = page_table.reshape(-1)

    cu_q_lens = np.array([0, 70, 110], dtype=np.int32)
    token_end = 110  # tokens 110..127 are padding and must be ignored

    topk_idx = np.full((num_tokens, topk), -1, dtype=np.int32)
    for t in range(token_end):
        # Mix shared prefix tokens (0..127) and sequence-private tokens (128..511),
        # plus intentional intra-row duplicates and -1 tail slots.
        n_valid = int(rng.integers(10, topk))
        if t == 17:
            n_valid = 0  # Empty query row edge case
        if n_valid > 0:
            vals = rng.integers(0, 320, size=(n_valid,), dtype=np.int32)
            # Force a duplicate inside the same query row.
            if n_valid >= 4:
                vals[1] = vals[0]
            topk_idx[t, :n_valid] = vals
    # Put garbage in padding queries past token_end to ensure they are masked out.
    topk_idx[token_end:, :] = 500

    plan = union_kernel.prepare_union_plan(
        jnp.asarray(topk_idx),
        jnp.asarray(page_indices),
        jnp.asarray(cu_q_lens),
        jnp.int32(token_end),
        page_size=page_size,
        total_num_pages=num_pages,
        chunk_q=chunk_q,
    )
    u_phys = np.asarray(plan.u_phys)
    u_masks = np.asarray(plan.u_masks)
    u_lens = np.asarray(plan.u_lens)
    sg_starts = np.asarray(plan.sg_starts)
    sg_ends = np.asarray(plan.sg_ends)

    num_chunks = num_tokens // chunk_q
    num_subgroups = chunk_q // 16
    mask_words = 2 if chunk_q > 32 else 1
    assert u_lens.shape == (num_chunks,)
    assert u_masks.shape == (num_chunks, mask_words, chunk_q * topk)
    assert sg_starts.shape == (num_chunks, num_subgroups)
    assert sg_ends.shape == (num_chunks, num_subgroups)

    seq_of_tok = np.zeros(num_tokens, dtype=np.int32)
    seq_of_tok[70:110] = 1

    for c in range(num_chunks):
        expected: dict[int, int] = {}
        for q_off in range(chunk_q):
            t = c * chunk_q + q_off
            if t >= token_end:
                continue
            s = seq_of_tok[t]
            for val in topk_idx[t]:
                if val < 0:
                    continue
                phys = int(
                    page_table[s, val // page_size] * page_size + (val % page_size)
                )
                expected[phys] = expected.get(phys, 0) | (1 << q_off)

        u_len = int(u_lens[c])
        got_keys = u_phys[c, :u_len]
        # Accumulate per-physical-key membership across emitted rows and check
        # disjointness (no query bit may appear twice for the same physical key;
        # on multi-seq chunks with shared prefix pages, separate seq segments
        # emit disjoint query-bit masks for the shared physical page).
        got_map: dict[int, int] = {}
        for idx in range(u_len):
            phys = int(got_keys[idx])
            bitmask = int(u_masks[c, 0, idx])
            if mask_words == 2:
                bitmask |= int(u_masks[c, 1, idx]) << 32
            assert bitmask != 0
            # Verify subgroup active bounds [sg_starts, sg_ends) cover every
            # emitted token belonging to that subgroup.
            for sg in range(num_subgroups):
                if (bitmask >> (16 * sg)) & 0xFFFF:
                    assert sg_starts[c, sg] <= idx < sg_ends[c, sg], (
                        f"chunk {c} sg {sg} idx {idx} outside "
                        f"[{sg_starts[c, sg]}, {sg_ends[c, sg]})"
                    )
            assert (got_map.get(phys, 0) & bitmask) == 0, (
                f"duplicate query bit for phys={phys} in chunk {c}"
            )
            got_map[phys] = got_map.get(phys, 0) | bitmask
        assert got_map == expected
        # Single-sequence chunks must have zero duplicate physical keys.
        live_in_c = [
            int(seq_of_tok[c * chunk_q + q_off])
            for q_off in range(chunk_q)
            if c * chunk_q + q_off < token_end
        ]
        if len(set(live_in_c)) <= 1:
            assert u_len == len(expected)


def test_prepare_union_plan_trace_scoped_shared_indexer_reuse():
    """Shared-indexer layers in one compiled trace reuse one union plan SSA op."""
    num_tokens = 128
    topk = 128
    page_size = 32
    num_pages = 32

    topk_idx = jnp.zeros((num_tokens, topk), dtype=jnp.int32)
    page_indices = jnp.arange(num_pages, dtype=jnp.int32)
    cu_q_lens = jnp.array([0, num_tokens], dtype=jnp.int32)
    distribution = jnp.array([0, 1, 1], dtype=jnp.int32)

    @jax.jit
    def four_shared_layers(tk, pg, cu, dist):
        plans = [
            union_kernel.prepare_union_plan_for_step(
                tk,
                pg,
                cu,
                dist,
                page_size=page_size,
                total_num_pages=num_pages,
                chunk_q=32,
            )
            for _ in range(4)
        ]
        # Exact same tracer objects across all 4 shared layers!
        for p in plans[1:]:
            assert p.u_phys is plans[0].u_phys
            assert p.u_masks is plans[0].u_masks
            assert p.u_lens is plans[0].u_lens
        return sum(jnp.sum(p.u_lens) for p in plans)

    val = four_shared_layers(topk_idx, page_indices, cu_q_lens, distribution)
    assert int(val) == 4 * (num_tokens // 32)


@pytest.mark.parametrize(
    "case_name,u_target,u_tile,kv_block,k_scale,unified",
    [
        ("u_lt_128_unified", 73, 512, 128, 1.0, True),
        ("u_eq_u_tile_unified", 512, 512, 128, 0.42, True),
        ("multi_tile_overflow_unified", 1450, 512, 128, 0.75, True),
        ("multi_tile_overflow_split", 1100, 512, 128, 1.0, False),
    ],
)
def test_union_prefill_cpu_edge_cases_and_parity(
    case_name: str,
    u_target: int,
    u_tile: int,
    kv_block: int,
    k_scale: float,
    unified: bool,
):
    """Covers U < 128, U == U_tile, multi-tile U > U_tile, FP8 scale, causal, -1."""
    del case_name
    rng = np.random.default_rng(123 + u_target)
    num_tokens = 64
    num_heads = 16
    topk = 256
    page_size = 64
    num_pages = max(32, (u_target + 256) // page_size + 2)
    total_kv = num_pages * page_size

    kv_nope_f32, kv_rope_f32, unified_sc, split_nope_sc, split_rope_sc = (
        _make_fp8_kv_caches(rng, num_pages, page_size)
    )
    q_nope = jnp.asarray(
        rng.normal(0.0, 0.3, size=(num_tokens, num_heads, 512)), dtype=jnp.bfloat16
    )
    q_pe = jnp.asarray(
        rng.normal(0.0, 0.3, size=(num_tokens, num_heads, 64)), dtype=jnp.bfloat16
    )

    # Construct causal top-k with controlled union size ~u_target, shared prefix
    # overlap across queries, -1 padding, and an all-(-1) query row.
    topk_idx = np.full((num_tokens, topk), -1, dtype=np.int32)
    pool = np.arange(min(u_target, total_kv - 64), dtype=np.int32)
    token_end = 60  # Last 4 queries are padding past token_end.
    for t in range(token_end):
        if t == 5:
            continue  # All -1 invalid row -> must produce out=0, lse=-inf
        # Causal bound: query t attends only to keys <= max_pos(t)
        if pool.size > topk:
            # Spread across pool so union covers all of pool while keeping overlap.
            start = (t * (pool.size - topk)) // max(1, token_end - 1)
            chosen = pool[start : start + topk].copy()
            # Drop random tail to test variable kv_lens + -1 padding.
            keep = max(16, topk - (t % 37))
            chosen[keep:] = -1
        else:
            chosen = np.full((topk,), -1, dtype=np.int32)
            keep = max(8, min(pool.size, pool.size - (t % 7)))
            chosen[:keep] = pool[:keep]
        topk_idx[t] = chosen

    cu_q_lens = np.array([0, token_end], dtype=np.int32)
    distribution = np.array([0, 1, 1], dtype=np.int32)
    page_indices = np.arange(num_pages, dtype=np.int32)
    sm_scale = 1.0 / np.sqrt(192.0)

    # Verify plan reuse produces identical results to on-the-fly plan.
    plan = union_kernel.prepare_union_plan(
        jnp.asarray(topk_idx),
        jnp.asarray(page_indices),
        jnp.asarray(cu_q_lens),
        jnp.int32(token_end),
        page_size=page_size,
        total_num_pages=num_pages,
        chunk_q=64,
    )
    assert int(plan.u_lens[0]) > 0
    if u_target < 128:
        assert int(plan.u_lens[0]) < 128
    elif u_target > u_tile:
        assert int(plan.u_lens[0]) > u_tile

    cache_layout = (
        sparse_mla.SPARSECORE_UNIFIED_CACHE_LAYOUT
        if unified
        else sparse_mla.SPARSECORE_CACHE_LAYOUT
    )
    cache_n = unified_sc if unified else split_nope_sc
    cache_r = None if unified else split_rope_sc

    out_got, lse_got = union_kernel.sparse_mla_union_prefill(
        q_nope,
        q_pe,
        cache_n,
        cache_r,
        jnp.asarray(topk_idx),
        jnp.asarray(page_indices),
        jnp.asarray(cu_q_lens),
        jnp.asarray(distribution),
        union_plan=plan,
        sm_scale=sm_scale,
        k_scale=k_scale,
        return_lse=True,
        cache_layout=cache_layout,
        chunk_q=64,
        u_tile=u_tile,
        kv_block=kv_block,
        use_pallas=False,
    )
    out_auto = union_kernel.sparse_mla_union_prefill(
        q_nope,
        q_pe,
        cache_n,
        cache_r,
        jnp.asarray(topk_idx),
        jnp.asarray(page_indices),
        jnp.asarray(cu_q_lens),
        jnp.asarray(distribution),
        sm_scale=sm_scale,
        k_scale=k_scale,
        return_lse=False,
        cache_layout=cache_layout,
        chunk_q=64,
        u_tile=u_tile,
        kv_block=kv_block,
        use_pallas=False,
    )
    np.testing.assert_array_equal(np.asarray(out_got), np.asarray(out_auto))

    ref_out, ref_lse = _reference_sparse_attention_numpy(
        np.asarray(q_nope.astype(jnp.float32)),
        np.asarray(q_pe.astype(jnp.float32)),
        kv_nope_f32,
        kv_rope_f32,
        topk_idx,
        page_indices,
        cu_q_lens,
        token_end,
        page_size=page_size,
        sm_scale=sm_scale,
        k_scale=k_scale,
        dedup_per_query=True,
    )

    got_out_np = np.asarray(out_got.astype(jnp.float32))
    got_lse_np = np.asarray(lse_got)

    # Empty row t=5 and padding rows >= token_end must be exact 0 / -inf.
    assert np.all(got_out_np[5] == 0.0)
    assert np.all(np.isneginf(got_lse_np[5]))
    assert np.all(got_out_np[token_end:] == 0.0)
    assert np.all(np.isneginf(got_lse_np[token_end:]))

    active_rows = [t for t in range(token_end) if t != 5]
    max_abs = float(np.max(np.abs(got_out_np[active_rows] - ref_out[active_rows])))
    cos = _cosine_sim(got_out_np[active_rows], ref_out[active_rows])
    lse_max_abs = float(np.max(np.abs(got_lse_np[active_rows] - ref_lse[active_rows])))
    assert max_abs < 2e-2, f"max_abs={max_abs}"
    assert cos > 0.9999, f"cosine_sim={cos}"
    assert lse_max_abs < 5e-3, f"lse_max_abs={lse_max_abs}"


def test_union_prefill_exact_6144_and_over_10240_plan_boundaries():
    """Verifies U == 6,144 exact tile boundary and U > 10,240 multi-tile count."""
    num_tokens = 64
    topk = 512
    page_size = 256
    num_pages = 64  # 16,384 KV rows

    # Case 1: U == 6,144 exactly.
    topk_6144 = np.full((num_tokens, topk), -1, dtype=np.int32)
    for t in range(num_tokens):
        base = (t * 96) % (6144 - 256)
        topk_6144[t, :256] = np.arange(base, base + 256, dtype=np.int32)
    # Guarantee full coverage of [0, 6144)
    for t in range(24):
        topk_6144[t, 256:] = np.arange(t * 256, (t + 1) * 256, dtype=np.int32)

    plan_6144 = union_kernel.prepare_union_plan(
        jnp.asarray(topk_6144),
        None,
        jnp.array([0, num_tokens], dtype=jnp.int32),
        jnp.int32(num_tokens),
        page_size=page_size,
        total_num_pages=num_pages,
        chunk_q=64,
    )
    assert int(plan_6144.u_lens[0]) == 6144

    # Case 2: U > 10,240 (10,752 unique keys -> requires 2 tiles of U_tile=6,144).
    topk_10k = np.full((num_tokens, topk), -1, dtype=np.int32)
    for t in range(42):
        topk_10k[t, :256] = np.arange(t * 256, (t + 1) * 256, dtype=np.int32)
    for t in range(42, num_tokens):
        topk_10k[t, :256] = np.arange(0, 256, dtype=np.int32)

    plan_10k = union_kernel.prepare_union_plan(
        jnp.asarray(topk_10k),
        None,
        jnp.array([0, num_tokens], dtype=jnp.int32),
        jnp.int32(num_tokens),
        page_size=page_size,
        total_num_pages=num_pages,
        chunk_q=64,
    )
    assert int(plan_10k.u_lens[0]) == 42 * 256  # 10,752 > 10,240


def test_supports_union_prefill_gating():
    """Ensures decode buckets (T <= 48) and SWA-128 Bank B are excluded."""
    q_dec = jnp.zeros((48, 64, 512), jnp.bfloat16)
    pe_dec = jnp.zeros((48, 64, 64), jnp.bfloat16)
    tk_dec = jnp.zeros((48, 2048), jnp.int32)
    assert not union_kernel.supports_union_prefill(
        q_dec,
        pe_dec,
        tk_dec,
        cache_layout=sparse_mla.SPARSECORE_UNIFIED_CACHE_LAYOUT,
        window_size=None,
    )

    q_pre = jnp.zeros((1024, 64, 512), jnp.bfloat16)
    pe_pre = jnp.zeros((1024, 64, 64), jnp.bfloat16)
    tk_pre = jnp.zeros((1024, 2048), jnp.int32)
    assert union_kernel.supports_union_prefill(
        q_pre,
        pe_pre,
        tk_pre,
        cache_layout=sparse_mla.SPARSECORE_UNIFIED_CACHE_LAYOUT,
        window_size=None,
    )
    # Cycle 1 Bank B SWA-128 must stay off the union path.
    assert not union_kernel.supports_union_prefill(
        q_pre,
        pe_pre,
        tk_pre,
        cache_layout=sparse_mla.SPARSECORE_UNIFIED_CACHE_LAYOUT,
        window_size=128,
    )
    # TensorCore cache layout must stay off the union path.
    assert not union_kernel.supports_union_prefill(
        q_pre,
        pe_pre,
        tk_pre,
        cache_layout=sparse_mla.TENSORCORE_CACHE_LAYOUT,
        window_size=None,
    )


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "num_tokens,topk,u_spread,k_scale,return_lse",
    [
        # Realistic LongBench prefill (U ~ 4,500 <= 6,144 single tile)
        (1024, 2048, 4500, 1.0, False),
        # Cycle 1 Bank A (return_lse=True, non-unit k_scale)
        (512, 2048, 5200, 0.37, True),
        # High-entropy overflow (U > 10,240 -> 2 outer tiles of U_tile=6,144)
        (256, 2048, 11000, 0.65, True),
        # Tiny union edge case (U < 128 + -1 padding)
        (128, 512, 96, 1.0, True),
    ],
)
def test_tpu_union_prefill_parity_vs_unmodified_mla_sparsecore_unified(
    num_tokens: int,
    topk: int,
    u_spread: int,
    k_scale: float,
    return_lse: bool,
):
    """Real TPU v7x parity vs unmodified `MLA-sparsecore_unified-gcz_128`."""
    rng = np.random.default_rng(2026 + num_tokens + u_spread)
    num_heads = 64
    page_size = 256
    num_pages = max(64, (u_spread + 1024) // page_size + 2)
    total_kv = num_pages * page_size

    _, _, unified_sc, _, _ = _make_fp8_kv_caches(rng, num_pages, page_size)
    q_nope = jnp.asarray(
        rng.normal(0.0, 0.25, size=(num_tokens, num_heads, 512)), dtype=jnp.bfloat16
    )
    q_pe = jnp.asarray(
        rng.normal(0.0, 0.25, size=(num_tokens, num_heads, 64)), dtype=jnp.bfloat16
    )

    token_end = num_tokens - 8
    topk_idx = np.full((num_tokens, topk), -1, dtype=np.int32)
    for c in range(num_tokens // 64):
        base_pool = rng.choice(
            total_kv, size=min(u_spread, total_kv), replace=False
        ).astype(np.int32)
        for q_off in range(64):
            t = c * 64 + q_off
            if t >= token_end:
                continue
            if base_pool.size >= topk:
                # Sliding window over the chunk's shared pool gives realistic overlap.
                step = (base_pool.size - topk) // 64
                s0 = min(q_off * max(1, step), base_pool.size - topk)
                row = base_pool[s0 : s0 + topk].copy()
                if q_off % 19 == 0:
                    row[topk - 17 :] = -1
            else:
                row = np.full((topk,), -1, dtype=np.int32)
                keep = max(8, base_pool.size - (q_off % 5))
                row[:keep] = base_pool[:keep]
            topk_idx[t] = row

    page_indices = jnp.asarray(np.arange(num_pages, dtype=np.int32))
    cu_q_lens = jnp.asarray([0, token_end], dtype=jnp.int32)
    distribution = jnp.asarray([0, 1, 1], dtype=jnp.int32)
    sm_scale = 1.0 / np.sqrt(192.0)

    ref_res = sparse_mla.sparse_ragged_paged_attention(
        q_nope,
        unified_sc,
        None,
        jnp.asarray(topk_idx),
        page_indices,
        cu_q_lens,
        distribution,
        sm_scale=sm_scale,
        k_scale=k_scale,
        gather_and_attention_chunk_size=min(128, num_tokens),
        return_lse=return_lse,
        cache_layout=sparse_mla.SPARSECORE_UNIFIED_CACHE_LAYOUT,
        q_pe=q_pe,
        lse_lane_dense=return_lse,
    )
    got_res = union_kernel.sparse_mla_union_prefill(
        q_nope,
        q_pe,
        unified_sc,
        None,
        jnp.asarray(topk_idx),
        page_indices,
        cu_q_lens,
        distribution,
        sm_scale=sm_scale,
        k_scale=k_scale,
        return_lse=return_lse,
        cache_layout=sparse_mla.SPARSECORE_UNIFIED_CACHE_LAYOUT,
        chunk_q=32,
        u_tile=6144,
        kv_block=1024,
        use_pallas=True,
    )

    if return_lse:
        ref_out, ref_lse = ref_res
        got_out, got_lse = got_res
        lse_diff = float(jnp.max(jnp.abs(got_lse[:token_end] - ref_lse[:token_end])))
        assert lse_diff < 2e-2, f"lse_diff={lse_diff}"
    else:
        ref_out = ref_res
        got_out = got_res

    ref_np = np.asarray(ref_out[:token_end].astype(jnp.float32))
    got_np = np.asarray(got_out[:token_end].astype(jnp.float32))
    max_abs = float(np.max(np.abs(got_np - ref_np)))
    cos = _cosine_sim(got_np, ref_np)
    assert max_abs < 5e-2, f"max_abs={max_abs}, cos={cos}"
    assert cos > 0.9995, f"cos={cos}, max_abs={max_abs}"


@pytest.mark.tpu_test
def test_tpu_sc_union_plan_no_sort_overflow_and_decode_short_circuit():
    """Verifies no-sort cap overflow reporting and decode min_tokens skip."""
    num_tokens = 256
    topk = 2048
    page_size = 256
    num_pages = 128
    total_kv = num_pages * page_size

    # 1. Mixed decode+prefill chunk 0 overflowing u_cap=16,384 (20,480 unique).
    ov_topk = np.zeros((num_tokens, topk), dtype=np.int32)
    for t in range(10):
        ov_topk[t] = (t * topk + np.arange(topk, dtype=np.int32)) % total_kv
    for t in range(10, num_tokens):
        ov_topk[t] = np.arange(topk, dtype=np.int32)

    page_indices = jnp.asarray(np.arange(num_pages, dtype=np.int32))
    cu_q_prefill = jnp.asarray([0, num_tokens], dtype=jnp.int32)
    dist = jnp.asarray([0, 1, 1], dtype=jnp.int32)

    ov_plan = union_kernel.prepare_union_plan_for_step(
        jnp.asarray(ov_topk),
        page_indices,
        cu_q_prefill,
        dist,
        page_size=page_size,
        total_num_pages=num_pages,
        chunk_q=32,
        fallback_on_overflow=False,
        min_tokens=128,
    )
    assert int(ov_plan.u_lens[0]) == 10 * topk  # 20,480 > u_cap=16,384
    assert ov_plan.u_phys.shape[1] == union_kernel.UNION_SC_CAP_32

    # 2. Pure decode step inside T=256 bucket (token_end=16 < min_tokens=128)
    # must short-circuit with zero emitted tokens.
    cu_q_decode = jnp.asarray([0, 16], dtype=jnp.int32)
    dec_plan = union_kernel.prepare_union_plan_for_step(
        jnp.asarray(ov_topk),
        page_indices,
        cu_q_decode,
        dist,
        page_size=page_size,
        total_num_pages=num_pages,
        chunk_q=32,
        fallback_on_overflow=False,
        min_tokens=128,
    )
    assert int(jnp.max(dec_plan.u_lens)) == 0
