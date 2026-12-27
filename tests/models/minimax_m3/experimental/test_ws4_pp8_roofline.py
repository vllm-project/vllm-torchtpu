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
"""WS4 PP8 Prefill Roofline unit tests (CPU / Pallas interpret mode):

1. K27 page-major attention: pt32 18-bit key_bound (163,840), s2/f8/k<N> levers,
   automatic SMEM guard for t1 on pt32, multi-KV-head (G=4) routing via
   msa_dcp._attend_pairs with pairs_v2 overflow fallback.
2. msa_prefill_pairs_v3: pt32 (> 65,536 pages) guard and batched _v3_plan.
3. Fused 1-pass FP8 row quantization on TP=1 PP8:
   - sp_quant_rows.quantize_rows_fp8 + quant._w8a8_pallas_matmul_jax
   - gmm_v2.quantize_rows_fp8_pallas (TPU_MOE_NONEP_ROWS="e4m3")
   - MiniMaxM3DecoderLayer.forward() with local_e4m3_rows + sp_fused_norm
4. Profile `agentx-disagg-prefill-r25-pp8-roofline` resolution & compliance.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from torch import nn

from test_msa_prefill_k1 import D, make, oracle
from test_plan import _config
from vllm_torchtpu.kernels.megablox import gmm_v2
from vllm_torchtpu.kernels.quantized_matmul.util import (
    quantize_block,
    xla_quantized_matmul,
)
from vllm_torchtpu.models.minimax_m3.experimental import (
    model as mm3,
    norm_hoist,
    plan as model_plan,
    profiles,
    quant,
)
from vllm_torchtpu.models.minimax_m3.experimental.kernels import (
    msa_attention_k27 as k27,
    msa_attention_lse as L,
    msa_dcp,
    msa_fp4,
    msa_prefill_pairs,
    msa_prefill_pairs_v2,
    page_table as page_table_lib,
    sp_norm,
    sp_quant_rows,
)


def _cossim_sqnr(a: np.ndarray, ref: np.ndarray) -> tuple[float, float]:
    a64 = a.astype(np.float64).ravel()
    r64 = ref.astype(np.float64).ravel()
    cos = float(np.dot(a64, r64) / (np.linalg.norm(a64) * np.linalg.norm(r64)))
    err = np.sum((a64 - r64) ** 2)
    sig = np.sum(r64**2)
    sqnr = float("inf") if err == 0.0 else float(10.0 * np.log10(sig / err))
    return cos, sqnr


# ---------------------------------------------------------------------------
# 1. K27 pt32 (18-bit key_bound), s2/f8/k<N> levers, SMEM guard, multi-KV-head
# ---------------------------------------------------------------------------


def test_k27_levers_s2_f8_k_parse():
    spec = "w512+i4+u32+b1+g1+q3+h1+r1+t0+c2+s2+f8+k2048"
    lv = k27.levers(spec)
    assert lv["w"] == 512
    assert lv["s"] == 2
    assert lv["f"] == 8
    assert lv["k"] == 2048
    assert lv["t"] == 0
    with pytest.raises(ValueError):
        k27.levers("w512+s3")


def test_k27_pt32_18bit_key_bound_supported_and_plans():
    lv = k27.levers("w512+i4+u32+b1+g1+q3+h1+r1+t0+c2+s2+f8+k2048")
    # PP8 pt32 with page_table_smem_kib=640 has key_bound=163,840.
    assert k27.supported(2048, 16, 16, 2048, 163840, lv)
    # Even 1024 KiB pt32 (262,144 keys) fits 19-bit key budget (< 524,288).
    assert k27.supported(2048, 16, 16, 2048, 262144, lv)
    # Negative control: >= 524,288 overflows signed 31-bit packed sort key.
    assert not k27.supported(2048, 16, 16, 2048, 524288, lv)

    # Verify _plan, _plan2, and _plan_pallas on real 18-bit keys (> 100,000).
    rng = np.random.default_rng(42)
    T, K, W, cache, kb = 64, 16, 32, 128, 163840
    pool_keys = rng.choice(np.arange(100000, 163800, dtype=np.int32), size=96, replace=False)
    sel = np.full((T, K), -1, np.int32)
    for t in range(T):
        m = int(rng.integers(1, K + 1))
        sel[t, :m] = rng.choice(pool_keys, size=m, replace=False)
    lp = np.where(rng.random(T) < 0.5, sel[:, 0], -1).astype(np.int32)
    want_keys = np.unique(sel[sel >= 0])

    for fn in (k27._plan, k27._plan2):
        _, _, _, distinct, nd, fits = [
            np.asarray(x)
            for x in fn(jnp.asarray(sel), jnp.asarray(lp), W=W, I=4, cache_size=cache, key_bound=kb, G=1)
        ]
        assert int(nd) == len(want_keys) and bool(fits)
        np.testing.assert_array_equal(distinct[: len(want_keys)], want_keys)

    _, _, _, distinct_p, nd_p, fits_p, _ = [
        np.asarray(x)
        for x in k27._plan_pallas(
            jnp.asarray(sel)[None],
            jnp.asarray(lp)[None],
            W=W,
            I=4,
            cache_size=cache,
            key_bound=kb,
            G=1,
            R=1,
            interpret=True,
        )
    ]
    assert int(nd_p[0]) == len(want_keys) and bool(fits_p[0])
    np.testing.assert_array_equal(distinct_p[0, : len(want_keys)], want_keys)

    # Duplicate page detection still catches repeated keys with tok_bits packing.
    sel_dup = sel.copy()
    sel_dup[3, 1] = sel_dup[3, 0]
    for fn in (k27._plan, k27._plan2):
        fits_dup = fn(jnp.asarray(sel_dup), jnp.asarray(lp), W=W, I=4, cache_size=cache, key_bound=kb, G=1)[-1]
        assert not bool(fits_dup)
    fits_p_dup = k27._plan_pallas(
        jnp.asarray(sel_dup)[None],
        jnp.asarray(lp)[None],
        W=W,
        I=4,
        cache_size=cache,
        key_bound=kb,
        G=1,
        R=1,
        interpret=True,
    )[5]
    assert not bool(fits_p_dup[0])


def test_k27_s2_f4_k_and_smem_guard(monkeypatch):
    args, sc = make(64, 5)
    q, kv, sel, lp, ll, pt = args
    ora_o, ora_l = oracle(args, sc)
    dummy_fb = lambda: (
        jnp.zeros((16, 64, D), q.dtype),
        jnp.full((16, 64), -jnp.inf, jnp.float32),
    )

    # K27 with s2 + f4 + k128 + t0 overrides caller's cache_size=16 and matches f64 oracle.
    lv_s2 = k27.levers("w32+i4+u2+b1+g1+q3+h1+r1+t0+c2+s2+f4+k128")
    new_o, new_l = k27.call(
        q,
        kv,
        sc,
        sel,
        lp,
        ll,
        pt,
        head=0,
        k_row=0,
        v_row=1,
        sm_scale=1 / np.sqrt(D),
        cache_size=16,  # overridden by k128!
        lv=lv_s2,
        fallback=dummy_fb,
        interpret=True,
    )
    fin = np.isfinite(ora_l)
    assert np.array_equal(fin, np.isfinite(np.asarray(new_l)))
    new_f32 = np.asarray(new_o, np.float32)
    cos, _ = _cossim_sqnr(new_f32, ora_o)
    rel = np.sqrt(np.mean((new_f32 - ora_o) ** 2)) / np.sqrt(np.mean(ora_o**2))
    # qk8 quantizes Q to e4m3 (3-bit mantissa) vs the f64 bf16 oracle.
    assert cos > 0.999 and rel < 0.06
    # s2 (1-row dynamic scale load) is bit-exact against s1 (8-row roll).
    lv_s1 = k27.levers("w32+i4+u2+b1+g1+q3+h1+r1+t0+c2+s1+f4+k128")
    s1_o, s1_l = k27.call(
        q, kv, sc, sel, lp, ll, pt,
        head=0, k_row=0, v_row=1, sm_scale=1 / np.sqrt(D),
        cache_size=16, lv=lv_s1, fallback=dummy_fb, interpret=True,
    )
    np.testing.assert_array_equal(new_f32, np.asarray(s1_o, np.float32))
    np.testing.assert_array_equal(np.asarray(new_l), np.asarray(s1_l))

    # Verify automatic SMEM guard degrades t1 -> TBL=0 when pt32 table is large,
    # AND verify F=8 is wired to _kernel when interpret=False (TPU trace).
    big_pt = jnp.pad(pt, (0, 250000 - pt.shape[0]), constant_values=0)
    lv_t1 = k27.levers("w32+i4+u2+b1+g1+q3+h1+r1+t1+c2+s2+f8+k128")
    seen_tbl, seen_f = [], []
    orig_pallas_call = k27.tight_vmem.pallas_call

    def spy_pallas_call(fn, *a, **kw):
        seen_tbl.append(fn.keywords["TBL"])
        seen_f.append(fn.keywords["F"])
        return orig_pallas_call(fn, *a, **kw)

    monkeypatch.setattr(k27.tight_vmem, "pallas_call", spy_pallas_call)
    res_o, res_l = k27.call(
        q,
        kv,
        sc,
        sel,
        lp,
        ll,
        big_pt,
        head=0,
        k_row=0,
        v_row=1,
        sm_scale=1 / np.sqrt(D),
        cache_size=128,
        lv=lv_t1,
        fallback=dummy_fb,
        interpret=True,
    )
    assert seen_tbl == [0]
    assert seen_f == [0]  # CPU interpret uses individual waits
    np.testing.assert_array_equal(np.asarray(res_o, np.float32), np.asarray(new_o, np.float32))
    np.testing.assert_array_equal(np.asarray(res_l), np.asarray(new_l))

    # TPU trace (interpret=False via eval_shape): F=8 is active and TBL=0 under pt32 guard.
    seen_tbl.clear()
    seen_f.clear()
    jax.eval_shape(
        lambda: k27.call(
            q,
            kv,
            sc,
            sel,
            lp,
            ll,
            big_pt,
            head=0,
            k_row=0,
            v_row=1,
            sm_scale=1 / np.sqrt(D),
            cache_size=128,
            lv=lv_t1,
            fallback=dummy_fb,
            interpret=False,
        )
    )
    assert seen_tbl == [0]
    assert seen_f == [8]


def _make_multi_head(T: int, G: int = 4, pool: int = 96, seed: int = 9):
    rng = np.random.default_rng(seed)
    Hg, K, S = 16, 16, 128
    nkeys = pool - 8
    sel = np.full((T, G, K), -1, np.int32)
    for t0 in range(0, T, 8):
        for g in range(G):
            u = rng.choice(nkeys, size=min(36, nkeys), replace=False)
            for t in range(t0, t0 + 8):
                m = int(rng.integers(1, K + 1))
                sel[t, g, :m] = rng.choice(u, size=m, replace=False)
    sel[-4:] = -1
    lp = sel[:, 0, 0].copy()
    ll = rng.integers(1, S + 1, size=T).astype(np.int32)
    pt = rng.permutation(pool)[:nkeys].astype(np.int32)
    q = jnp.asarray(rng.standard_normal((T, G * Hg, D)) * 1.2, jnp.bfloat16)
    kv_raw = jnp.asarray(rng.integers(0, 16, size=(pool, S, G * 2 * D)), jnp.uint8)
    kv = msa_fp4.pack_rows(kv_raw)
    sc = jnp.asarray(
        rng.uniform(0.02, 0.35, size=(pool, msa_fp4.scale_rows(G), S)),
        jnp.float32,
    )
    return q, kv, jnp.asarray(sel), jnp.asarray(lp), jnp.asarray(ll), jnp.asarray(pt), sc


def _oracle_head(q_h, kv, sel_h, lp, ll, pt, sc, head: int, k_row: int, v_row: int):
    """Float64 reference of one KV head over a 4-bit cache."""
    args_h = (q_h, kv, sel_h, lp, ll, pt)
    # Reuse oracle() by extracting KV head `head` and scale rows (k_row, v_row).
    w = 2 * D
    kv_h = kv[:, :, :, head * w : (head + 1) * w]
    sc_h = sc[:, k_row : v_row + 1, :]
    return oracle((q_h, kv_h, sel_h, lp, ll, pt), sc_h)


def test_msa_dcp_multi_kv_head_k27_parity_and_overflow(monkeypatch):
    monkeypatch.setattr(L, "MAX_FREE", True)
    monkeypatch.setattr(L, "MAX_FREE_BF16_QUERIES", True)
    monkeypatch.setattr(L, "PREFILL_PAGE_CACHE_SLOTS", 512)
    monkeypatch.setattr(L, "PREFILL_PAGE_CACHE_BF16", False)
    monkeypatch.setattr(msa_prefill_pairs_v2, "CHUNK_TOKENS", 128)
    model_plan.pin_value("msa_prefill_precision", "qk8", monkeypatch)
    model_plan.pin_value("msa_prefill_pairs_v2", True, monkeypatch)
    model_plan.pin_value("msa_prefill_pairs_v3", False, monkeypatch)
    model_plan.pin_value("msa_max_free", True, monkeypatch)
    model_plan.pin_value("msa_max_free_bound", 77.0, monkeypatch)

    q, kv, sel, lp, ll, pt, sc = _make_multi_head(T=32, G=2, pool=64)
    args = (lp, ll, pt)
    sm_scale = 1.0 / np.sqrt(D)

    # First verify via jax.eval_shape that real pairs_v2 traces cleanly as K27's
    # multi-head overflow fallback with zero signature/shape mismatch.
    model_plan.pin_value(k27.SLOT, "w32+i4+u2+b1+g1+q3+h1+r1+t0+c2+s2+f8+k128", monkeypatch)
    out_s, lse_s = jax.eval_shape(
        lambda: msa_dcp._attend_pairs(
            q, kv, sel, sc, args, num_heads=2, sm_scale=sm_scale, q_head_major=False, interpret=False
        )
    )
    assert out_s.shape == (32, 32, D) and lse_s.shape == (32, 32)

    # Now compute per-head f64 oracle and stub pairs_v2 with the oracle so CPU
    # interpret tests both K27 multi-head accuracy AND overflow fallback fast.
    ora_outs, ora_lses = [], []
    for h in range(2):
        o_h, l_h = _oracle_head(
            q[:, h * 16 : (h + 1) * 16], kv, sel[:, h], lp, ll, pt, sc, h, 2 * h, 2 * h + 1
        )
        ora_outs.append(o_h)
        ora_lses.append(l_h)
    ora_o = np.concatenate(ora_outs, axis=0)
    ora_l = np.concatenate(ora_lses, axis=0)

    seen_fb_heads = []

    def _stub_pairs_v2(q_h, kv_, sel_h, lp_, ll_, pt_, *, head, k_scale_row, v_scale_row, **kw):
        seen_fb_heads.append((head, k_scale_row, v_scale_row))
        return (
            jnp.asarray(ora_outs[head], jnp.bfloat16),
            jnp.asarray(ora_lses[head], jnp.float32),
        )

    monkeypatch.setattr(msa_prefill_pairs_v2, "msa_sparse_attention_lse_pairs", _stub_pairs_v2)

    # K27 multi-KV-head (G=2: exercises head=0,k=0,v=1 and head=1,k=2,v=3)
    # with s2+f4+t0+k128 (fits in cache -> runs K27, matches f64 oracle).
    model_plan.pin_value(k27.SLOT, "w32+i4+u2+b1+g1+q3+h1+r1+t0+c2+s2+f4+k128", monkeypatch)
    k27_o, k27_l = msa_dcp._attend_pairs(
        q, kv, sel, sc, args, num_heads=2, sm_scale=sm_scale, q_head_major=False, interpret=True
    )
    assert k27_o.shape == (32, 32, D) and k27_l.shape == (32, 32)
    fin = np.isfinite(ora_l)
    assert np.array_equal(fin, np.isfinite(np.asarray(k27_l)))
    k27_f32 = np.asarray(k27_o, np.float32)
    cos, _ = _cossim_sqnr(k27_f32, ora_o)
    rel = np.sqrt(np.mean((k27_f32 - ora_o) ** 2)) / np.sqrt(np.mean(ora_o**2))
    assert cos > 0.999 and rel < 0.06
    assert seen_fb_heads == [(0, 0, 1), (1, 2, 3)]  # traced per head for cond

    # Cache overflow (k8 < distinct pages): cond selects fallback bit-exact!
    model_plan.pin_value(k27.SLOT, "w32+i4+u2+b1+g1+q3+h1+r1+t0+c2+s2+f4+k8", monkeypatch)
    ov_o, ov_l = msa_dcp._attend_pairs(
        q, kv, sel, sc, args, num_heads=2, sm_scale=sm_scale, q_head_major=False, interpret=True
    )
    np.testing.assert_array_equal(
        np.asarray(ov_o, np.float32),
        np.asarray(jnp.asarray(ora_o, jnp.bfloat16), np.float32),
    )
    np.testing.assert_array_equal(np.asarray(ov_l), ora_l.astype(np.float32))


# ---------------------------------------------------------------------------
# 2. msa_prefill_pairs_v3: pt32 guard + batched _v3_plan
# ---------------------------------------------------------------------------


def test_v3_plan_batched_bit_exact():
    rng = np.random.default_rng(17)
    n, c, k, kb, heads = 6, 128, 16, 163840, 8
    keys = rng.integers(0, 5000, size=(n, c, k), dtype=np.int32)
    keys[rng.random(keys.shape) < 0.1] = -1
    lp = keys[:, :, 0].copy()
    batched = msa_prefill_pairs._v3_plan(
        jnp.asarray(keys), jnp.asarray(lp), kb, heads, interpret=True
    )
    singles = [
        msa_prefill_pairs._v3_plan(
            jnp.asarray(keys[i : i + 1]), jnp.asarray(lp[i : i + 1]), kb, heads, interpret=True
        )
        for i in range(n)
    ]
    ref = tuple(jnp.concatenate(xs, axis=0) for xs in zip(*singles))
    for got_a, ref_a in zip(batched, ref):
        np.testing.assert_array_equal(np.asarray(got_a), np.asarray(ref_a))


def test_v3_pt32_allows_over_65536_pages_guard(monkeypatch):
    """pt16 packed table rejects kv_cache > 65536 pages; pt32 unpacked table does not."""
    monkeypatch.setattr(L, "MAX_FREE_BF16_QUERIES", True)
    # Create abstract/shaped check via jax.eval_shape so we don't allocate 66K pages.
    big_kv = jax.ShapeDtypeStruct((70000, 16, 4, 256), jnp.uint8)
    big_sc = jax.ShapeDtypeStruct((70000, 4, 128), jnp.float32)
    q = jax.ShapeDtypeStruct((128, 16, 128), jnp.bfloat16)
    sel = jax.ShapeDtypeStruct((128, 16), jnp.int32)
    lp = jax.ShapeDtypeStruct((128,), jnp.int32)
    ll = jax.ShapeDtypeStruct((128,), jnp.int32)
    # Packed pt16 table: 2-column or packed uint32 via pack_table.
    pt16_packed = page_table_lib.pack(jnp.zeros((256,), jnp.int32))
    assert page_table_lib.is_packed(pt16_packed)
    with pytest.raises(ValueError, match="want at most 2\\^16"):
        jax.eval_shape(
            lambda q_, kv_, sel_, lp_, ll_, pt_, sc_: msa_prefill_pairs._v3_msa_sparse_attention_lse_pairs(
                q_, kv_, sel_, lp_, ll_, pt_, sm_scale=0.1, scale_cache=sc_, interpret=True
            ),
            q, big_kv, sel, lp, ll, pt16_packed, big_sc,
        )
    # Unpacked pt32 table: passes the > 2^16 pages guard cleanly.
    pt32_unpacked = jax.ShapeDtypeStruct((163840,), jnp.int32)
    assert not page_table_lib.is_packed(pt32_unpacked)
    out_s, lse_s = jax.eval_shape(
        lambda q_, kv_, sel_, lp_, ll_, pt_, sc_: msa_prefill_pairs._v3_msa_sparse_attention_lse_pairs(
            q_, kv_, sel_, lp_, ll_, pt_, sm_scale=0.1, scale_cache=sc_, interpret=True
        ),
        q, big_kv, sel, lp, ll, pt32_unpacked, big_sc,
    )
    assert out_s.shape == (16, 128, 128) and lse_s.shape == (16, 128)


# ---------------------------------------------------------------------------
# 3. Fused 1-pass FP8 row quantization for TP=1 PP8
# ---------------------------------------------------------------------------


def test_sp_quant_rows_fp8_tiling_and_parity():
    # Production PP8 linear shapes tile cleanly inside <= 16 MiB VMEM.
    for rows, width in ((8192, 8192), (8192, 6144), (8192, 3072), (8192, 12288), (128, 6144)):
        tm = sp_quant_rows.fp8_block_rows(rows, width)
        assert tm is not None and rows % tm == 0
        assert tm * width <= sp_quant_rows._FP8_QUANT_MAX_TILE_ELEMS
    # Negative controls: untiled rows/width fall back cleanly.
    assert sp_quant_rows.fp8_block_rows(4, 6144) is None
    assert sp_quant_rows.fp8_block_rows(128, 100) is None

    rng = np.random.default_rng(7)
    x_np = rng.standard_normal((64, 512)).astype(np.float32) * 3.0
    x_np[0, :] = 0.0  # zero row
    x_np[1, 0] = 1200.0  # outlier row
    x_np[2, :] = 1e-5  # tiny row
    x = jnp.asarray(x_np, jnp.bfloat16)

    q_p, s_p = sp_quant_rows.quantize_rows_fp8(x, interpret=True)
    q_r, s_r = quantize_block(x, axis=-1, target_dtype=jnp.float8_e4m3fn)
    assert q_p.dtype == jnp.float8_e4m3fn and s_p.dtype == jnp.float32
    assert np.all(np.asarray(q_p, np.float32)[0] == 0.0)
    assert float(np.asarray(s_p)[0, 0]) == 1.0
    deq_p = np.asarray(q_p, np.float32) * np.asarray(s_p)
    deq_r = np.asarray(q_r, np.float32) * np.asarray(s_r, np.float32)
    cos, sqnr = _cossim_sqnr(deq_p, deq_r)
    assert cos >= 0.99999 and sqnr >= 45.0


def test_w8a8_pallas_matmul_parity():
    rng = np.random.default_rng(11)
    for rows in (64, 3):  # 64 uses Pallas 1-pass; 3 tests XLA fallback
        x = jnp.asarray(rng.standard_normal((rows, 256)) * 2.0, jnp.bfloat16)
        w = jnp.asarray(rng.standard_normal((256, 128)), jnp.float8_e4m3fn)
        ws = jnp.asarray(rng.uniform(0.01, 0.2, size=(128,)), jnp.float32)
        got = quant._w8a8_pallas_matmul_jax(x, w, ws, interpret=True)
        ref = xla_quantized_matmul(x, w, ws, quantize_activation=True)
        assert got.shape == ref.shape and got.dtype == jnp.bfloat16
        cos, sqnr = _cossim_sqnr(np.asarray(got, np.float32), np.asarray(ref, np.float32))
        assert cos >= 0.99999 and sqnr >= 45.0


def test_gmm_v2_quantize_rows_fp8_pallas_bit_exact():
    rng = np.random.default_rng(13)
    for rows in (64, 5):  # 64 uses Pallas; 5 tests untiled fallback
        x_np = rng.standard_normal((rows, 512)).astype(np.float32) * 4.0
        x_np[0, :] = 0.0
        x = jnp.asarray(x_np, jnp.bfloat16)
        q_p, s_p = gmm_v2.quantize_rows_fp8_pallas(x, interpret=True)
        q_r, s_r = gmm_v2.quantize_rows_fp8(x)
        np.testing.assert_array_equal(
            np.asarray(q_p.view(jnp.uint8)), np.asarray(q_r.view(jnp.uint8))
        )
        np.testing.assert_array_equal(np.asarray(s_p), np.asarray(s_r))


def test_model_tp1_local_e4m3_fused_norm(monkeypatch):
    """MiniMaxM3DecoderLayer.forward() on TP=1 fuses add+norm+e4m3 quant when
    sp_fused_norm=on & local_e4m3_rows=on, matching the unfused chain."""
    hidden = 256
    eps = 1e-6

    class _GemmaNorm(nn.Module):
        def __init__(self, w: torch.Tensor):
            super().__init__()
            self.weight = nn.Parameter(w.clone())
            self.variance_epsilon = eps

        def forward(self, x: torch.Tensor, residual: torch.Tensor | None = None):
            if residual is not None:
                x = (x.float() + residual.float()).to(x.dtype)
                residual = x
            xf = x.float()
            y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
            y = (y * (self.weight.float() + 1.0)).to(x.dtype)
            return y if residual is None else (y, residual)

    class _Capture(nn.Module):
        def __init__(self):
            super().__init__()
            self.seen = []
            self.qkv_proj = nn.Identity()

        def forward(self, *args):
            x = args[-1] if not isinstance(args[-1], dict) else args[-2]
            self.seen.append(x)
            return (x[0].float() * x[1]).to(torch.bfloat16)

    fused_calls = []

    def _cpu_add_norm_quant(shard: torch.Tensor, upd: torch.Tensor, weight: torch.Tensor):
        fused_calls.append(shard.shape[0])
        res, q, sc = sp_norm.add_norm_quant(
            jnp.asarray(shard.detach().float().numpy(), jnp.bfloat16),
            jnp.asarray(upd.detach().float().numpy(), jnp.bfloat16),
            jnp.asarray(weight.detach().float().numpy(), jnp.float32),
            eps=eps,
            interpret=True,
        )
        return (
            torch.from_numpy(np.asarray(res, np.float32).copy()).to(torch.bfloat16),
            torch.from_numpy(np.asarray(q.view(jnp.uint8)).copy()).view(torch.float8_e4m3fn),
            torch.from_numpy(np.asarray(sc, np.float32).copy()),
        )

    torch.manual_seed(0)
    w_in = 0.1 * torch.randn(hidden)
    w_post = 0.1 * torch.randn(hidden)

    def _make_layer(fused: bool):
        layer = mm3.MiniMaxM3DecoderLayer.__new__(mm3.MiniMaxM3DecoderLayer)
        nn.Module.__init__(layer)
        layer.tp_size = 1
        layer.is_moe_layer = True
        layer.input_layernorm = _GemmaNorm(w_in)
        layer.post_attention_layernorm = _GemmaNorm(w_post)
        layer.self_attn = _Capture()
        layer.block_sparse_moe = _Capture()
        if fused:
            layer._add_norm_quant = _cpu_add_norm_quant
        return layer

    monkeypatch.setattr(mm3.mega_moe, "applies", lambda *a, **k: False)
    model_plan.pin_value("local_e4m3_rows", True, monkeypatch)

    for rows, use_residual, want_calls in ((32, True, 2), (32, False, 1), (4, True, 0)):
        torch.manual_seed(rows + int(use_residual))
        x = (torch.randn(rows, hidden) * 2.5).to(torch.bfloat16)
        res_in = torch.randn(rows, hidden).to(torch.bfloat16) if use_residual else None

        model_plan.pin_value("sp_fused_norm", False, monkeypatch)
        ref_layer = _make_layer(fused=False)
        ref_out, ref_res = ref_layer.forward(
            torch.arange(rows), x.clone(), None if res_in is None else res_in.clone()
        )

        fused_calls.clear()
        model_plan.pin_value("sp_fused_norm", True, monkeypatch)
        fused_layer = _make_layer(fused=True)
        got_out, got_res = fused_layer.forward(
            torch.arange(rows), x.clone(), None if res_in is None else res_in.clone()
        )

        assert len(fused_calls) == want_calls
        cos_r, sqnr_r = _cossim_sqnr(
            got_res.detach().float().numpy(), ref_res.detach().float().numpy()
        )
        assert cos_r >= 0.99999 and sqnr_r >= 45.0
        # Check exact sp_norm 1-ULP contract on input_layernorm (identical inputs).
        (gq, gs), = fused_layer.self_attn.seen
        (rq, rs), = ref_layer.self_attn.seen
        np.testing.assert_allclose(
            gs.detach().float().numpy(), rs.detach().float().numpy(), rtol=1e-5
        )
        gqf = gq.detach().float().numpy()
        rqf = rq.detach().float().numpy()
        assert np.mean(gqf != rqf) < 2e-3
        np.testing.assert_allclose(gqf, rqf, rtol=0.13, atol=2**-9)
        cos, sqnr = _cossim_sqnr(
            got_out.detach().float().numpy(), ref_out.detach().float().numpy()
        )
        assert cos >= 0.99997 and sqnr >= 43.0


# ---------------------------------------------------------------------------
# 4. Profile `agentx-disagg-prefill-r25-pp8-roofline` resolution & compliance
# ---------------------------------------------------------------------------


def test_r25_pp8_roofline_profile_resolution_and_compliance():
    name = "agentx-disagg-prefill-r25-pp8-roofline"
    assert name in profiles.PROFILES
    cfg = _config(tp=1, dcp=1, ep=False, additional={"model_plan": {"profile": name}})
    knobs = model_plan.knob_values(cfg)

    # Hard compliance constraints: NO int8 wires, pt32 (640 KiB), AL=4.04 safe.
    assert knobs["sp_qrs"] is False
    assert knobs["pt16"] is False
    assert knobs["page_table_smem_kib"] == 640
    assert knobs["msa_index_reuse_decode"] == ""
    assert knobs["fp8_cast_min_rows"] == 0
    assert knobs["pp_layer_partition"] == "vllm"
    assert knobs["pp_draft_kv_window"] == 1024
    assert knobs["pp_stage3_register_workers"] == 8

    # WS4 roofline optimizations armed.
    assert knobs["local_e4m3_rows"] is True
    assert knobs["sp_fused_norm"] is True
    assert knobs["sp_quant_pallas"] == "2k"
    assert knobs["msa_local_heads_glue"] is True
    assert knobs["msa_prefill_precision"] == "qk8"
    assert knobs["msa_max_free"] is True

    lv = k27.levers(knobs["msa_prefill_k27"])
    assert lv is not None
    assert (lv["w"], lv["i"], lv["s"], lv["f"], lv["t"], lv["k"]) == (512, 4, 2, 8, 0, 2048)
    assert k27.supported(2048, 16, 16, 2048, 163840, lv)


def test_r25b_clean_profile_resolution_and_compliance():
    name = "agentx-disagg-prefill-r25b-clean"
    assert name in profiles.PROFILES
    cfg = _config(tp=1, dcp=1, ep=False, additional={"model_plan": {"profile": name}})
    knobs = model_plan.knob_values(cfg)

    # Hard compliance constraints: NO int8 wires, pt32 (640 KiB), AL=4.04 safe.
    assert knobs["sp_qrs"] is False
    assert knobs["pt16"] is False
    assert knobs["page_table_smem_kib"] == 640
    assert knobs["msa_index_reuse_decode"] == ""
    assert knobs["fp8_cast_min_rows"] == 0
    assert knobs["pp_layer_partition"] == "vllm"
    assert knobs["pp_draft_kv_window"] == 1024
    assert knobs["pp_stage3_register_workers"] == 8

    # K27 disabled so 4-head merged pairs_v2 bf16-Q + fused epilogue runs cleanly.
    assert knobs["msa_prefill_k27"] == "0"
    assert k27.levers(knobs["msa_prefill_k27"]) is None
    assert knobs["msa_prefill_pairs_v2"] is True
    assert knobs["msa_prefill_pairs_always"] is True
    assert knobs["msa_local_heads_pairs_merge"] is True
    assert knobs["msa_pairs_fused_epilogue"] is True

    # All 4 tpu7x bit-exact WS4 speedups stay armed.
    assert knobs["local_e4m3_rows"] is True
    assert knobs["sp_fused_norm"] is True
    assert knobs["sp_quant_pallas"] == "2k"
    assert knobs["msa_local_heads_glue"] is True


def test_k27_outlier_q_clipped_no_nan():
    """Outlier |q| > 448 must clip to e4m3fn max instead of converting to NaN."""
    args, sc = make(64, 5)
    q, kv, sel, lp, ll, pt = args
    # Inject |q| = 1000.0 (bf16 -> e4m3fn without clip produces NaN) with small
    # K/V scales so exp2(score) stays well inside f32 max-free range.
    q = q.at[0, 0, 0].set(jnp.bfloat16(1000.0)).at[1, 0, 0].set(jnp.bfloat16(-1000.0))
    sc_safe = sc * jnp.float32(0.05)
    # c0 forces K27 to execute directly (no fallback branch) so NaN would surface.
    lv = k27.levers("w32+i4+u2+b1+g1+q3+h1+r1+t0+c0+s2+f0+k128")
    dummy_fb = lambda: (
        jnp.zeros((16, 64, D), q.dtype),
        jnp.full((16, 64), -jnp.inf, jnp.float32),
    )

    res = k27.call(
        q,
        kv,
        sc_safe,
        sel,
        lp,
        ll,
        pt,
        head=0,
        k_row=0,
        v_row=1,
        sm_scale=1.0 / (D**0.5),
        cache_size=128,
        lv=lv,
        fallback=dummy_fb,
        interpret=True,
    )
    assert res is not None
    out, lse = res
    assert bool(jnp.all(jnp.isfinite(out))), "K27 produced NaN/Inf on |q|=1000"
    assert not bool(jnp.any(jnp.isnan(lse))), "K27 produced NaN lse on |q|=1000"
