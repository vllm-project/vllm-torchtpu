"""K15 page-major MSA prefill attention (TPU_MINIMAX_M3_MSA_PREFILL_K15) vs the
tile kernel (`msa_attention_lse`), interpret mode: max-free, qk8, 4-bit pages."""

import numpy as np
import pytest

import jax
import jax.numpy as jnp

from vllm_torchtpu.models.minimax_m3.kernels import msa_attention_lse as L
from vllm_torchtpu.models.minimax_m3.kernels import msa_attention_pm as PM
from vllm_torchtpu.models.minimax_m3.kernels import msa_fp4

H, D, S, K = 16, 128, 128, 16


def _data(T, pool, seed=0, dup=False, empty=4):
    rng = np.random.default_rng(seed)
    k0 = jax.random.PRNGKey(seed)
    kv = msa_fp4.pack_rows(
        jax.random.randint(jax.random.fold_in(k0, 1), (pool, S, 2 * D), 0, 16, jnp.int32).astype(jnp.uint8)
    )
    sc = jax.random.uniform(jax.random.fold_in(k0, 2), (pool, msa_fp4.SCALE_ROWS, S), jnp.float32, 0.01, 0.03)
    sc = sc.at[3, 0, 5].set(jnp.inf)  # a non-finite scale reads as 0
    q = (jax.random.normal(jax.random.fold_in(k0, 3), (T, H, D), jnp.float32) * 0.5).astype(jnp.bfloat16)
    sel = np.full((T, K), -1, np.int32)
    lp = np.full((T,), -1, np.int32)
    ll = np.zeros((T,), np.int32)
    for t in range(T - empty):
        n = rng.integers(1, K + 1)
        s = rng.choice(pool, n, replace=False)
        if dup and n > 1 and t % 7 == 0:
            s[-1] = s[0]
        sel[t, :n] = np.sort(s)[::-1]
        lp[t] = s[0]
        ll[t] = rng.integers(1, S + 1)
    pt = jnp.arange(pool, dtype=jnp.int32)[::-1]  # a non-identity page table
    return q, kv, jnp.asarray(sel), jnp.asarray(lp), jnp.asarray(ll), pt, sc


def _call(args, k15, monkeypatch, head_major=True):
    q, kv, sel, lp, ll, pt, sc = args
    monkeypatch.setenv(PM.K15_ENV, k15)
    monkeypatch.setenv("TPU_MINIMAX_M3_MSA_PREFILL_K1", "1")
    L.configure_max_free(10.0, enabled=True, mxu_mask=True)
    f = jax.jit(
        lambda *a: L.msa_sparse_attention_lse(
            *a[:6], sm_scale=D ** -0.5, head=0, scale_cache=a[6], k_scale_row=0, v_scale_row=1,
            head_major=head_major, prefill_precision="qk8", block_q=8, pages_per_step=64,
            step_widths=L.K1_HP_WIDTHS, page_cache_slots=256, page_cache_tile_pages=192, interpret=True,
        )
    )
    o, lse = f(q, kv, sel, lp, ll, pt, sc)
    return np.asarray(o.astype(jnp.float32)), np.asarray(lse)


def _cmp(base, new):
    (o0, l0), (o1, l1) = base, new
    assert o0.shape == o1.shape and l0.shape == l1.shape
    f0, f1 = np.isfinite(l0), np.isfinite(l1)
    assert np.array_equal(f0, f1)
    rel = np.sqrt(np.mean((o0 - o1) ** 2)) / np.sqrt(np.mean(o0 ** 2))
    assert rel < 1e-3, rel
    assert np.max(np.abs(l0[f0] - l1[f0])) < 1e-4
    return rel


@pytest.mark.parametrize("k15", ["w32+i8+c64", "w16+i16+c64+u2+p1", "w32+i8+c64+u2+k1"])
def test_k15_matches_tile_kernel(k15, monkeypatch):
    args = _data(64, 48)
    base = _call(args, "0", monkeypatch)
    new = _call(args, k15, monkeypatch)
    rel = _cmp(base, new)
    print("rel", rel)


def test_k15_duplicates_and_token_major(monkeypatch):
    args = _data(40, 32, seed=1, dup=True)
    base = _call(args, "0", monkeypatch, head_major=False)
    new = _call(args, "w16+i8+c32", monkeypatch, head_major=False)
    _cmp(base, new)


def test_k15_overflow_falls_back(monkeypatch):
    args = _data(32, 64, seed=2)
    base = _call(args, "0", monkeypatch)
    new = _call(args, "w32+i8+c8", monkeypatch)  # > 8 pages a window: tile kernel
    assert np.array_equal(base[0], new[0]) and np.array_equal(base[1], new[1])


def test_plan_items():
    sel = jnp.asarray([[3, 1, -1], [1, 1, 2], [-1, -1, -1], [2, 3, 1]], jnp.int32)
    lp = jnp.asarray([3, 2, -1, 1], jnp.int32)
    ll = jnp.asarray([5, 7, 0, 9], jnp.int32)
    keys, starts, npages, items, overflow = PM._plan(sel, lp, ll, window=4, item=2, cap=4, page_size=128)
    assert int(npages[0]) == 3 and not bool(overflow)
    assert keys[0].tolist() == [1, 2, 3, -1]
    # page 1: tokens 0, 1, 1 (dup), 3 -> 2 items; page 2: 1, 3 -> 1; page 3: 0, 3 -> 1
    assert starts[0].tolist() == [0, 2, 3, 4, 0]
    it = np.asarray(items[0]).reshape(-1, 2)
    tok, row, lim = it & 0x7FF, (it >> 11) & 0x7FF, it >> 22
    assert tok[:4].tolist() == [[0, 1], [1, 3], [1, 3], [0, 3]]
    assert lim[:4].tolist() == [[128, 128], [0, 9], [7, 128], [5, 128]]
    # zero-limit slots add into trash rows past the window
    assert row[:4].tolist() == [[0, 1], [4, 3], [1, 3], [0, 3]]
    assert row[4:6].tolist() == [[4, 5], [4, 5]]
