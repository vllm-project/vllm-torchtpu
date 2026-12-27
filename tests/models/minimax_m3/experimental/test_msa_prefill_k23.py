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
"""msa_prefill_k23 on the head-parallel prefill call shape of
test_msa_prefill_k1 (K1=1, K16=1, K19 "pq" at block_q 4), interpret mode.

- "srt<N>": grid steps of N tiles, groups in descending page-count order:
  the step's meta / count words are a permutation, unions untouched; the
  outputs keep the -inf pattern and stay close to K19 alone;
- "w4": the head-parallel widths of K16 "w4";
- "rot": the Pallas query rotation / head-major output unrotation match
  XLA's dots (layouts: token-major in and out, head-major in token-major out)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_msa_prefill_k1 import INTERPRET, D, make  # noqa: E402

from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan
from vllm_torchtpu.models.minimax_m3.experimental.kernels import (
    msa_attention,
    msa_dcp_heads,
    msa_fp4,
)
from vllm_torchtpu.models.minimax_m3.experimental.kernels import (
    msa_attention_lse as L,
)

SLOT = L.K23_SLOT


@pytest.fixture
def served(monkeypatch):
    monkeypatch.setattr(L, "MAX_FREE", True)
    monkeypatch.setattr(L, "MXU_MASK", True)
    model_plan.pin_value(L.K1_SLOT, "1", monkeypatch)
    model_plan.pin_value(L.K16_SLOT, "1", monkeypatch)
    model_plan.pin_value(L.K19_SLOT, "pq", monkeypatch)
    model_plan.pin_value(SLOT, None, monkeypatch)
    jax.clear_caches()

    def set_k23(spec):
        if spec is None:
            model_plan.pin_value(SLOT, None, monkeypatch)
        else:
            model_plan.pin_value(SLOT, spec, monkeypatch)
        jax.clear_caches()

    yield set_k23
    jax.clear_caches()


def test_levers_parse(monkeypatch):
    model_plan.pin_value(SLOT, None, monkeypatch)
    assert L.k23_levers() == frozenset()
    assert L.k23_levers("0") == frozenset()
    assert L.k23_levers("1") == {"k23", "k23:srt64", "k23:rot"}
    assert L.k23_levers("srt8") == {"k23", "k23:srt8"}
    for bad in ("srt6", "bogus", "srt2"):
        with pytest.raises(ValueError):
            L.k23_levers(bad)
    model_plan.pin_value(SLOT, "srt", monkeypatch)
    assert L._k23_sort_window() == 16
    model_plan.pin_value(SLOT, "srt32+w4", monkeypatch)
    assert L._k23_sort_window() == 32


def test_hp_widths(monkeypatch):
    model_plan.pin_value("dcp_hp_prefill_config", "8:64::1024", monkeypatch)
    model_plan.pin_value(L.K16_SLOT, "1", monkeypatch)
    model_plan.pin_value(SLOT, "w4", monkeypatch)
    assert msa_dcp_heads.hp_prefill_kernel_kwargs()["step_widths"] == L.K16_HP_WIDTHS
    model_plan.pin_value(SLOT, "srt16", monkeypatch)
    assert "step_widths" not in msa_dcp_heads.hp_prefill_kernel_kwargs()


def test_sort_step_groups():
    rng = np.random.default_rng(0)
    T, K, pps, bq, n = 256, 16, 64, 4, 16
    sel = np.full((2, T, K), -1, np.int32)
    for c in range(2):
        for t in range(T):
            m = int(rng.integers(0, K + 1))
            sel[c, t, :m] = rng.choice(400, size=m, replace=False)
    tiles = T // bq
    packed, _ = L._packed_work(jnp.asarray(sel), bq, pps, tiles_per_step=n)
    ul = tiles * pps
    got = np.asarray(L._sort_step_groups(packed, ul, ul + tiles, tiles, n))
    want = np.asarray(packed)
    np.testing.assert_array_equal(got[:, :ul], want[:, :ul])
    np.testing.assert_array_equal(got[:, ul + 2 * tiles :], want[:, ul + 2 * tiles :])
    for c in range(2):
        meta, cnt = got[c, ul : ul + tiles], got[c, ul + tiles : ul + 2 * tiles]
        meta0, cnt0 = want[c, ul : ul + tiles], want[c, ul + tiles : ul + 2 * tiles]
        for s in range(tiles // n):
            w = slice(s * n, (s + 1) * n)
            assert np.all(np.diff(cnt[w]) <= 0)
            # same (meta, count) pairs, each tile in its own step
            assert sorted(zip(meta[w], cnt[w])) == sorted(zip(meta0[w], cnt0[w]))
            tile = msa_attention._meta_tile(meta[w], 1)
            assert np.all(tile // n == s)
            first_last = meta[w] & 3
            assert np.all(first_last == 3)


def run(args, sc, slots=128):
    o, l = L.msa_sparse_attention_lse(
        *args, sm_scale=1 / np.sqrt(D), block_q=4, pages_per_step=64, head=0,
        scale_cache=sc, k_scale_row=0, v_scale_row=1, head_major=True,
        page_cache_slots=slots, page_cache_tile_pages=192, prefill_precision="qk8",
        step_widths=L.K1_HP_WIDTHS, interpret=INTERPRET,
    )
    return np.asarray(o.astype(jnp.float32)), np.asarray(l)


@pytest.mark.parametrize("spec,k19", [("srt16", "pq"), ("srt8", "pq")])
def test_srt_close(served, monkeypatch, spec, k19):
    args, sc = make(128, 5)
    served(None)
    base = run(args, sc)
    model_plan.pin_value(L.K19_SLOT, k19, monkeypatch)
    served(spec)
    new = run(args, sc)
    fin = np.isfinite(base[1])
    assert np.array_equal(fin, np.isfinite(new[1]))
    ok = np.isfinite(base[0])
    np.testing.assert_allclose(new[0][ok], base[0][ok], rtol=2e-2, atol=2e-2)
    np.testing.assert_allclose(new[1][fin], base[1][fin], rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("heads", [2, 8])
def test_rot_matches_xla(monkeypatch, heads):
    rng = np.random.default_rng(heads)
    q = jnp.asarray(rng.standard_normal((4096, heads, 128)) * 2, jnp.bfloat16)
    monkeypatch.setattr(msa_fp4, "ROT_INTERPRET", True)
    model_plan.pin_value(SLOT, None, monkeypatch)
    want_q = np.asarray(msa_fp4.rotate_queries(q).astype(jnp.float32))
    want_o = np.asarray(msa_fp4.unrotate_head_major(q.transpose(1, 0, 2)).astype(jnp.float32))
    model_plan.pin_value(SLOT, "rot+rotu", monkeypatch)
    assert msa_fp4._k23_rot() and msa_fp4._k23_rot("rotu")
    got_q = np.asarray(msa_fp4.rotate_queries(q).astype(jnp.float32))
    got_o = np.asarray(msa_fp4.unrotate_head_major(q.transpose(1, 0, 2)).astype(jnp.float32))
    assert got_q.shape == want_q.shape and got_o.shape == want_o.shape == (4096, heads, 128)
    np.testing.assert_allclose(got_q, want_q, rtol=1e-2, atol=1e-2)
    np.testing.assert_allclose(got_o, want_o, rtol=1e-2, atol=1e-2)
    assert np.mean(got_q == want_q) > 0.999 and np.mean(got_o == want_o) > 0.999
    # small (decode) steps keep the XLA dot
    small = q[:64]
    np.testing.assert_array_equal(
        np.asarray(msa_fp4.rotate_queries(small)), np.asarray(want_q[:64].astype(np.float32)).astype(jnp.bfloat16)
    )


@pytest.mark.parametrize("heads,lane_block", [(4, 2), (2, 0)])
def test_rot_head_major_fold_matches_rot(monkeypatch, heads, lane_block):
    """`rotate_head_major_queries` of head-major lanes = `rotate_queries` of
    the token-major view, bit for bit (K23 "rot"); None without k29_glue
    "iqrot", without "rot" or below the Pallas rotation's rows."""
    rng = np.random.default_rng(heads)
    x = jnp.asarray(rng.standard_normal((heads, 4096, 3 * 128)) * 2, jnp.bfloat16)
    monkeypatch.setattr(msa_fp4, "ROT_INTERPRET", True)
    model_plan.pin_value(SLOT, "rot", monkeypatch)
    model_plan.pin_value("k29_glue", None, monkeypatch)
    assert msa_fp4.rotate_head_major_queries(x, lane_block) is None
    model_plan.pin_value("k29_glue", "kvhm+iqrot", monkeypatch)
    model_plan.pin_value(SLOT, None, monkeypatch)
    assert msa_fp4.rotate_head_major_queries(x, lane_block) is None
    model_plan.pin_value(SLOT, "rot", monkeypatch)
    view = x.transpose(1, 0, 2)[:, :, lane_block * 128 : (lane_block + 1) * 128]
    want = np.asarray(msa_fp4.rotate_queries(view))
    got = msa_fp4.rotate_head_major_queries(x, lane_block)
    assert got.shape == (4096, heads, 128)
    np.testing.assert_array_equal(np.asarray(got), want)
    assert msa_fp4.rotate_head_major_queries(x[:, :2048], lane_block) is None


@pytest.mark.parametrize("heads,replicas", [(4, 2), (2, 4)])
def test_rotate_queries_send_layout(monkeypatch, heads, replicas):
    """`rotate_queries_send` = `rotate_queries` laid out as the row split
    sends it: ``[R, Hl, T / (R * run), run, 128]``, run k of rows to replica
    k % R, bit for bit (k29_glue "qsend" + K23 "rot")."""
    run = 8
    rng = np.random.default_rng(replicas)
    x = jnp.asarray(rng.standard_normal((4096, heads, 128)) * 2, jnp.bfloat16)
    monkeypatch.setattr(msa_fp4, "ROT_INTERPRET", True)
    model_plan.pin_value(SLOT, "rot", monkeypatch)
    model_plan.pin_value("k29_glue", "kvhm", monkeypatch)
    assert not msa_fp4.rotate_send_enabled()
    model_plan.pin_value("k29_glue", "kvhm+qsend", monkeypatch)
    assert msa_fp4.rotate_send_enabled()
    assert msa_fp4.rotate_send_rows_ok(4096, replicas, run)
    assert not msa_fp4.rotate_send_rows_ok(2048 + 8, replicas, run)
    rot = np.asarray(msa_fp4.rotate_queries(x))
    want = rot.reshape(-1, replicas, run, heads, 128).transpose(1, 3, 0, 2, 4)
    got = np.asarray(msa_fp4.rotate_queries_send(x, replicas, run))
    assert got.shape == (4096, heads, 128)
    np.testing.assert_array_equal(got.reshape(want.shape), want)
