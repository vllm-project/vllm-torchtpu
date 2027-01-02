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
"""TPU_MINIMAX_M3_MSA_PREFILL_K19 on the head-parallel prefill call shape of
test_msa_prefill_k1 (K1=1, K16=1 on), interpret mode.

- "pk": the plan kernel's work list and page cache table hold the XLA
  path's entries (cached and overflowing calls, packed and unpacked key
  sorts, 8- and 4-token tiles); the attention outputs bit for bit;
- block_q 4 (lever "bq4"): same -inf pattern, close to block_q 8."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.models.minimax_m3.experimental.test_msa_prefill_k1 import (  # noqa: E402
    INTERPRET,
    D,
    make,
)
from vllm_torchtpu.models.minimax_m3.experimental import settings
from vllm_torchtpu.models.minimax_m3.experimental.kernels import (
    msa_attention,
    msa_dcp_heads,
)
from vllm_torchtpu.models.minimax_m3.experimental.kernels import (
    msa_attention_lse as L,
)

ENV = L.K19_ENV


@pytest.fixture
def served(monkeypatch):
    monkeypatch.setattr(L, "MAX_FREE", True)
    monkeypatch.setattr(L, "MXU_MASK", True)
    monkeypatch.setitem(settings.ACTIVE, L.K1_ENV, "1")
    monkeypatch.setitem(settings.ACTIVE, L.K16_ENV, "1")
    monkeypatch.delitem(settings.ACTIVE, ENV, raising=False)
    jax.clear_caches()

    def set_k19(spec):
        if spec is None:
            monkeypatch.delitem(settings.ACTIVE, ENV, raising=False)
        else:
            monkeypatch.setitem(settings.ACTIVE, ENV, spec)
        jax.clear_caches()

    yield set_k19
    jax.clear_caches()


def test_levers_parse(monkeypatch):
    monkeypatch.delitem(settings.ACTIVE, ENV, raising=False)
    assert L.k19_levers() == frozenset()
    assert L.k19_levers("0") == frozenset()
    assert L.k19_levers("1") == {"k19", "k19:bq4", "k19:pq"}
    assert L.k19_levers("pk+bq4") == {"k19", "k19:pk", "k19:bq4"}
    with pytest.raises(ValueError):
        L.k19_levers("pk+bogus")


def test_hp_block_q(monkeypatch):
    monkeypatch.setitem(
        settings.ACTIVE, "TPU_MINIMAX_M3_DCP_HP_PREFILL_CONFIG", "8:64::1024"
    )
    monkeypatch.setitem(settings.ACTIVE, ENV, "pk+bq4")
    assert msa_dcp_heads.hp_prefill_kernel_kwargs()["block_q"] == 4
    monkeypatch.setitem(settings.ACTIVE, ENV, "pk")
    assert msa_dcp_heads.hp_prefill_kernel_kwargs()["block_q"] == 8


def _xla_rows(keys, block_q, pps, tps, cache, key_bound, tile_pages):
    packed, _ = L._packed_work(keys, block_q, pps, tiles_per_step=tps)
    tiles = keys.shape[1] // block_q
    union_len = (
        tiles * msa_attention._groups_per_tile(block_q, keys.shape[2], pps) * pps
    )
    table = L._page_cache_tables(
        packed[:, :union_len],
        num_tiles=tiles,
        cache_size=cache,
        key_bound=key_bound,
        tile_pages=tile_pages,
    )
    return np.asarray(
        jnp.concatenate(
            [table[:, :union_len], packed[:, union_len:], table[:, union_len:]], 1
        )
    )


@pytest.mark.parametrize("block_q", [8, 4])
@pytest.mark.parametrize(
    "nkeys,union,cache,key_bound",
    [
        (200, 40, 256, 4096),  # fits, packed key sort
        (900, 60, 128, 4096),  # overflows the cache: unions hold keys
        (300, 48, 256, 1 << 17),  # key / position pair sort
    ],
)
def test_plan_rows_match(block_q, nkeys, union, cache, key_bound):
    rng = np.random.default_rng(nkeys + block_q)
    calls, T, K, pps = 2, 512, 16, 64
    sel = np.full((calls, T, K), -1, np.int32)
    for c in range(calls):
        for t0 in range(0, T, 8):
            u = rng.choice(nkeys, size=union, replace=False)
            for t in range(t0, t0 + 8):
                m = int(rng.integers(0, K + 1))
                sel[c, t, :m] = rng.choice(u, size=m, replace=False)
                if m > 2:
                    sel[c, t, m - 1] = sel[c, t, 0]  # a duplicate in a token
    sel[0, -16:] = -1  # padding tiles
    keys = jnp.asarray(sel)
    tiles = T // block_q
    tps = L._tiles_per_step(
        tiles, block_q, L._merged_store_rows(block_q, 16, jnp.bfloat16)
    )
    assert L._plan_fits(tiles, block_q, K, pps, cache, 192)
    want = _xla_rows(keys, block_q, pps, tps, cache, key_bound, 192)
    got, off = L._packed_plan(
        keys, block_q, pps, tps, cache, key_bound, interpret=INTERPRET
    )
    got = np.asarray(got)
    gpt = msa_attention._groups_per_tile(block_q, K, pps)
    ul, mg, ns = tiles * gpt * pps, tiles * gpt, tiles // tps
    segs = [
        (0, off[0], ul),
        (ul, off[1], mg),
        (ul + mg, off[2], mg),
        (ul + 2 * mg, off[3], ns + 1),
        (ul + 2 * mg + ns + 1, off[4], cache + 2),
    ]
    for a, b, n in segs:
        np.testing.assert_array_equal(got[:, b : b + n], want[:, a : a + n])


def run(args, sc, block_q=8, slots=128):
    o, l = L.msa_sparse_attention_lse(
        *args,
        sm_scale=1 / np.sqrt(D),
        block_q=block_q,
        pages_per_step=64,
        head=0,
        scale_cache=sc,
        k_scale_row=0,
        v_scale_row=1,
        head_major=True,
        page_cache_slots=slots,
        page_cache_tile_pages=192,
        prefill_precision="qk8",
        step_widths=L.K1_HP_WIDTHS,
        interpret=INTERPRET,
    )
    return np.asarray(o.astype(jnp.float32)), np.asarray(l)


def _same(a, b):
    return a[0].tobytes() == b[0].tobytes() and a[1].tobytes() == b[1].tobytes()


@pytest.mark.nightly
@pytest.mark.parametrize("slots", [128, 256])  # 128: the 88-key pool still fits
def test_pk_bitwise(served, slots):
    args, sc = make(128, 3)
    served(None)
    base = run(args, sc, slots=slots)
    served("pk")
    assert _same(base, run(args, sc, slots=slots))


@pytest.mark.nightly
def test_bq4_close(served):
    args, sc = make(128, 4)
    served(None)
    base = run(args, sc)
    served("pk")
    new = run(args, sc, block_q=4)
    fin = np.isfinite(base[1])
    assert np.array_equal(fin, np.isfinite(new[1]))
    ok = np.isfinite(base[0])
    np.testing.assert_allclose(new[0][ok], base[0][ok], rtol=2e-2, atol=2e-2)
    np.testing.assert_allclose(new[1][fin], base[1][fin], rtol=1e-4, atol=1e-4)
    for spec in ("pk+pr", "pq"):  # tiles two / four at a time
        served(spec)
        pair = run(args, sc, block_q=4)
        assert np.array_equal(fin, np.isfinite(pair[1]))
        np.testing.assert_allclose(pair[0][ok], new[0][ok], rtol=2e-2, atol=2e-2)
        np.testing.assert_allclose(pair[1][fin], new[1][fin], rtol=1e-4, atol=1e-4)
