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
"""msa_prefill_k27 (page-major prefill attention) on the
head-parallel call shape of test_msa_prefill_k1 (K1=1, K16=1, K19 "pq",
K23 "srt64"), interpret mode.

- the plan: every valid (token, page) pair once in its window's items, items
  of one page and at most I tokens, local pages in their own items;
- outputs close to the served tile kernel and to a float64 oracle, same
  -inf pattern;
- a call whose distinct pages overflow the cache (or whose selections
  repeat a page) runs the tile kernel."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_msa_prefill_k1 import INTERPRET, D, make, oracle  # noqa: E402

from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan
from vllm_torchtpu.models.minimax_m3.experimental.kernels import (
    msa_attention_k27 as k27,
)
from vllm_torchtpu.models.minimax_m3.experimental.kernels import msa_attention_lse as L


@pytest.fixture
def served(monkeypatch):
    monkeypatch.setattr(L, "MAX_FREE", True)
    monkeypatch.setattr(L, "MXU_MASK", True)
    monkeypatch.setattr(L, "_DECODE_MAX_TOKENS", 0)
    model_plan.pin_value(L.K1_SLOT, "1", monkeypatch)
    model_plan.pin_value(L.K16_SLOT, "1", monkeypatch)
    model_plan.pin_value(L.K19_SLOT, "pq", monkeypatch)
    model_plan.pin_value(L.K23_SLOT, "srt16", monkeypatch)
    model_plan.pin_value(k27.SLOT, None, monkeypatch)
    jax.clear_caches()

    def set_k27(spec):
        if spec is None:
            model_plan.pin_value(k27.SLOT, None, monkeypatch)
        else:
            model_plan.pin_value(k27.SLOT, spec, monkeypatch)
        jax.clear_caches()

    yield set_k27
    jax.clear_caches()


def test_levers_parse(monkeypatch):
    model_plan.pin_value(k27.SLOT, None, monkeypatch)
    assert k27.levers() is None
    assert k27.levers("0") is None
    lv = k27.levers("1")
    assert (lv["w"], lv["i"], lv["u"], lv["b"], lv["g"], lv["q"], lv["h"], lv["r"], lv["t"], lv["c"]) == (
        256, 4, 32, 1, 1, 3, 1, 1, 1, 2)
    lv = k27.levers("w64+u2+n2+p1")
    assert (lv["w"], lv["u"], lv["n"], lv["p"]) == (64, 2, 2, 1)
    for bad in ("w60", "x3", "w2048"):
        with pytest.raises(ValueError):
            k27.levers(bad)


@pytest.mark.parametrize("W,I", [(64, 4), (32, 2), (512, 4)])
def test_plan(W, I):
    rng = np.random.default_rng(W + I)
    T, K, cache, kb = max(256, W), 16, 512, 400
    sel = np.full((T, K), -1, np.int32)
    for t in range(T):
        m = int(rng.integers(0, K + 1))
        sel[t, :m] = rng.choice(kb, size=m, replace=False)
    lp = np.where(rng.random(T) < 0.7, sel[:, 0], -1).astype(np.int32)
    ia, ib, starts, distinct, nd, fits = [
        np.asarray(x)
        for x in k27._plan(jnp.asarray(sel), jnp.asarray(lp), W=W, I=I, cache_size=cache, key_bound=kb)
    ]
    keys = np.unique(sel[sel >= 0])
    assert int(nd) == len(keys) and bool(fits)
    np.testing.assert_array_equal(distinct[: len(keys)], keys)
    tb, o4 = k27._tok_bits(W)
    m = (1 << tb) - 1
    got = []
    for c in range(2 * T // W):
        for k in range(starts[c], starts[c + 1]):
            a, b = int(ia[k]), int(ib[k])
            slot = b >> (o4 + tb)
            toks = [(a >> o4) & m, (a >> (o4 + tb)) & m, (a >> (o4 + 2 * tb)) & m, (b >> o4) & m][:I]
            real = [t for t in toks if t != W]
            assert real and real == sorted(real) and len(set(real)) == len(real)
            key = int(keys[slot])
            for t in real:
                tok = c // 2 * W + t
                assert (key == lp[tok]) == bool(c % 2)
                got.append((tok, key))
    want = sorted({(t, int(k)) for t in range(T) for k in sel[t] if k >= 0})
    assert sorted(got) == want
    sel[5, 1] = sel[5, 0]  # a repeated page: the call falls back
    fits = k27._plan(jnp.asarray(sel), jnp.asarray(lp), W=W, I=I, cache_size=cache, key_bound=kb)[-1]
    assert not bool(fits)


def run(args, sc, slots=128):
    o, l = L.msa_sparse_attention_lse(
        *args, sm_scale=1 / np.sqrt(D), block_q=4, pages_per_step=64, head=0,
        scale_cache=sc, k_scale_row=0, v_scale_row=1, head_major=True,
        page_cache_slots=slots, page_cache_tile_pages=192, prefill_precision="qk8",
        step_widths=L.K1_HP_WIDTHS, interpret=INTERPRET,
    )
    return np.asarray(o.astype(jnp.float32)), np.asarray(l)


@pytest.mark.parametrize("spec", ["w64+i4+u4+b2+n2", "w32+i2+u3+b1+n1", "w64+i4+u2+b2+p1", "w64+i4+u4+b2+g1+q2", "w64+i4+u2+b1+g1+q3+h1", "w64+i4+u4+b1+g1+q3+h1+r1+t1", "w64+i4+u4+b1+g1+q3+h1+r1+t1+s1+c2"])
def test_k27_close(served, spec):
    args, sc = make(128, 7)
    served(None)
    base = run(args, sc)
    served(spec)
    new = run(args, sc)
    fin = np.isfinite(base[1])
    assert np.array_equal(fin, np.isfinite(new[1]))
    assert np.isfinite(new[0]).all() and np.isfinite(base[0]).all()
    rel = np.sqrt(np.mean((new[0] - base[0]) ** 2)) / np.sqrt(np.mean(base[0] ** 2))
    assert rel < 1e-2, rel
    assert np.max(np.abs(new[1][fin] - base[1][fin])) < 1e-3
    ora = oracle(args, sc)

    def to_oracle(x):
        return np.sqrt(np.mean((x[0] - ora[0]) ** 2)) / np.sqrt(np.mean(ora[0] ** 2))

    assert to_oracle(new) < 1.2 * to_oracle(base) + 1e-3


def test_k27_pow2_pad(served):
    """A call of 96 tokens pads to 128 (the Pallas plan sorts 2^k pairs)."""
    args, sc = make(96, 11)
    served(None)
    base = run(args, sc)
    served("w64+i4+u4+b1+g1+q3+h1+r1+t1")
    new = run(args, sc)
    fin = np.isfinite(base[1])
    assert new[0].shape == base[0].shape and np.array_equal(fin, np.isfinite(new[1]))
    rel = np.sqrt(np.mean((new[0] - base[0]) ** 2)) / np.sqrt(np.mean(base[0] ** 2))
    assert rel < 1e-2, rel


@pytest.mark.parametrize("spec", ["w32+i4+u2", "w32+i4+u2+b1+g1+q3+h1+r1+t1+c2"])
def test_k27_overflow_falls_back(served, spec):
    args, sc = make(64, 3)
    served(None)
    base = run(args, sc, slots=16)
    served(spec)
    new = run(args, sc, slots=16)
    np.testing.assert_array_equal(new[0], base[0])
    np.testing.assert_array_equal(new[1], base[1])
