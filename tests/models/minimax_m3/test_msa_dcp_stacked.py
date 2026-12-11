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
"""MSA DCP wrappers on layer-stacked 4-bit caches (`layer=`, `scale_share=`),
interpret mode, DCP 1: the write and the attention over ``[L, ...]`` stacks
at layer ``l`` match the per-layer calls bit for bit, and the write leaves
the other layers' rows untouched. Scale pages are shared by 2 layers: a
stack of ``L / 2`` rows, layer ``l`` at row ``l // 2`` and K/V rows from
``row0 = 2 * G * (l % 2)`` (`msa_fp4.with_row0`)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.kernels import msa_attention_lse as lse_mod
from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp, msa_fp4, msa_prefill_pairs

PAGE, D, HG, TOPK = 128, 128, 16, 16
L, SHARE = 4, 2
WRITE_ENV = "TPU_MINIMAX_M3_MSA_WRITE_RUNS_IN_KERNEL_MAX_TOKENS"


def _row0(layer, heads):
    return 2 * heads * (layer % SHARE)


def _bytes(x):
    return np.asarray(msa_fp4.pages_of(x)).view(np.uint8)


# ---- write -------------------------------------------------------------------


def _write_case(rng, heads, q_lens, starts, pages_total=24):
    """Requests with `q_lens` new tokens from position `starts`, each in two
    pages of its own; ``L`` layers of random cache bytes."""
    free = list(rng.permutation(np.arange(1, pages_total)))
    tables = np.zeros((len(q_lens), 2), np.int32)
    for i in range(len(q_lens)):
        tables[i] = [free.pop(), free.pop()]
    kv = rng.integers(0, 256, (L, pages_total, PAGE // 8, 4, 2 * heads * D), np.uint8)
    idx = rng.integers(0, 256, (L, pages_total, PAGE // 8 + 1, 4, D), np.uint8)
    sc = rng.uniform(0.0, 1.0, (L // SHARE, pages_total, msa_fp4.SCALE_ROWS, PAGE))
    t = sum(q_lens)
    k = rng.standard_normal((t, heads, D)) * rng.uniform(0.1, 4.0, (t, heads, 1))
    v = rng.standard_normal((t, heads, D))
    ik = rng.standard_normal((t, D))
    bf16 = lambda x: jnp.asarray(x, jnp.bfloat16)  # noqa: E731
    seq_lens = np.asarray(starts) + np.asarray(q_lens)
    return dict(
        kv=jnp.asarray(kv),
        idx=jnp.asarray(idx),
        sc=jnp.asarray(sc, jnp.float32),
        k=bf16(k),
        v=bf16(v),
        ik=bf16(ik),
        seq_lens=jnp.asarray(seq_lens, jnp.int32),
        block_tables=jnp.asarray(tables.reshape(-1)),
        cu_q_lens=jnp.asarray(np.concatenate([[0], np.cumsum(q_lens)]), jnp.int32),
    )


def _write(x, kv, idx, sc, **kw):
    return msa_dcp.msa_write_dcp(
        x["k"], x["v"], x["ik"], kv, idx, x["seq_lens"], x["block_tables"],
        x["cu_q_lens"], rank=0, dcp=1, scale_cache=sc, interpret=True, **kw,
    )  # fmt: skip


@pytest.mark.parametrize("runs_in_kernel", ["0", "512"])
@pytest.mark.parametrize(
    "heads,q_lens,starts",
    [(1, [8, 8, 8], [3, 120, 64]), (2, [8, 8], [0, 125])],
)
def test_write_dcp_stacked(monkeypatch, runs_in_kernel, heads, q_lens, starts):
    monkeypatch.setenv(WRITE_ENV, runs_in_kernel)
    x = _write_case(np.random.default_rng(heads), heads, q_lens, starts)
    stacks = (x["kv"], x["idx"], x["sc"])
    traced = jax.jit(
        lambda l, kv, idx, sc, row0: _write(
            x, kv, idx, msa_fp4.with_row0(sc, row0), layer=l, scale_share=SHARE
        ),
        static_argnums=4,
    )
    for layer in range(L):
        row0 = _row0(layer, heads)
        ref = _write(
            x, x["kv"][layer], x["idx"][layer],
            msa_fp4.with_row0(x["sc"][layer // SHARE], row0),
        )  # fmt: skip
        assert not np.array_equal(_bytes(ref[0]), _bytes(x["kv"][layer]))
        for got in (
            _write(
                x, *stacks[:2], msa_fp4.with_row0(x["sc"], row0),
                layer=layer, scale_share=SHARE,
            ),  # fmt: skip
            traced(jnp.int32(layer), *stacks, row0),
        ):
            assert msa_fp4.split_scales(got[2])[1] == row0
            for g, r, orig, row in zip(
                got, ref, stacks, (layer, layer, layer // SHARE)
            ):
                g, r, orig = _bytes(g), _bytes(r), _bytes(orig)
                assert g.shape == orig.shape
                np.testing.assert_array_equal(g[row], r)
                others = [i for i in range(orig.shape[0]) if i != row]
                np.testing.assert_array_equal(g[others], orig[others])


# ---- attention -----------------------------------------------------------------

PAGES = 40  # pages per sequence (and in the cache)


def _attend_case(num_heads, num_tokens, seed):
    """`tests/kernels/test_minimax_m3_msa_prefill_pairs._inputs` with ``L``
    layers of cache bytes and ``L / 2`` scale pages."""
    rng = np.random.default_rng(seed)
    seq_len = PAGES * PAGE
    pos = np.arange(seq_len - num_tokens, seq_len)
    sel = np.full((num_tokens, num_heads, TOPK), -1, np.int32)
    for h in range(num_heads):
        blocks = rng.choice(PAGES - 3, size=PAGES - 3, replace=False)
        for i, p in enumerate(pos):
            own = p // PAGE
            others = [b for b in blocks if b < own]
            pick = rng.choice(others, size=min(TOPK - 1, len(others)), replace=False)
            row = np.concatenate([[own], pick])
            keep = TOPK - (i % 5) if i % 7 else 0
            sel[i, h, : min(keep, len(row))] = row[: min(keep, len(row))]
    q = rng.standard_normal((num_tokens, num_heads * HG, D)).astype(np.float32) * 0.5
    nib = rng.integers(0, 16, size=(L, PAGES, PAGE, num_heads * 2 * D)).astype(np.uint8)
    sc = rng.uniform(0.01, 0.03, size=(L // SHARE, PAGES, msa_fp4.SCALE_ROWS, PAGE))
    table = rng.permutation(PAGES).astype(np.int32)
    return dict(
        q=jnp.asarray(q, jnp.bfloat16),
        kv=jnp.stack([msa_fp4.pack_rows(jnp.asarray(n)) for n in nib]),
        sc=jnp.asarray(sc, jnp.float32),
        sel=jnp.asarray(sel),
        seq_lens=jnp.asarray([seq_len], jnp.int32),
        block_tables=jnp.asarray(table[None]),
        cu_q_lens=jnp.asarray([0, num_tokens], jnp.int32),
    )


def _attend(x, kv, sc, **kw):
    out, lse = msa_dcp.msa_attend_selected_dcp(
        x["q"], kv, x["sel"], x["seq_lens"], x["block_tables"], x["cu_q_lens"],
        sm_scale=D**-0.5, rank=0, dcp=1, scale_cache=sc, interpret=True, **kw,
    )  # fmt: skip
    return out, lse


def _prefill(monkeypatch, pairs):
    """`test_minimax_m3_msa_prefill_pairs.prefill_config` (prefill paths at
    test sizes), with the page-major pairs on or off."""
    monkeypatch.setattr(msa_dcp, "_MIN_CANDIDATE_TOKENS", 64)
    monkeypatch.setattr(msa_dcp, "DCP_SMALL_BATCH_TOKENS", 64)
    monkeypatch.setattr(lse_mod, "PREFILL_PAGE_CACHE_SLOTS", 512)
    monkeypatch.setattr(lse_mod, "PREFILL_PAGES_PER_STEP", 32)
    monkeypatch.setattr(lse_mod, "PREFILL_BLOCK_Q", 16)
    monkeypatch.setattr(lse_mod, "PAGE_CACHE_TILE_PAGES", 64)
    monkeypatch.setattr(lse_mod, "MAX_FREE", True)
    monkeypatch.setattr(lse_mod, "MAX_FREE_BF16_QUERIES", True)
    monkeypatch.delenv(lse_mod.ADAPTIVE_ENV, raising=False)
    monkeypatch.setattr(msa_prefill_pairs, "CHUNK_TOKENS", 128)
    if pairs:
        monkeypatch.setenv("TPU_MINIMAX_M3_MSA_PREFILL_PAIRS", "1")
    else:
        monkeypatch.delenv("TPU_MINIMAX_M3_MSA_PREFILL_PAIRS", raising=False)


@pytest.mark.parametrize(
    "path,num_heads,num_tokens",
    [
        ("decode", 1, 24),
        ("decode", 2, 16),
        ("tiles", 1, 128),
        ("pairs", 1, 128),
        ("pairs", 2, 96),
    ],
)
def test_attend_selected_dcp_stacked(monkeypatch, path, num_heads, num_tokens):
    if path != "decode":
        _prefill(monkeypatch, pairs=path == "pairs")
    jax.clear_caches()
    x = _attend_case(num_heads, num_tokens, seed=num_heads + num_tokens)
    traced = jax.jit(
        lambda l, kv, sc, row0: _attend(
            x, kv, msa_fp4.with_row0(sc, row0), layer=l, scale_share=SHARE
        ),
        static_argnums=3,
    )
    for layer in (1, 2):  # a shared page's second and first layer
        row0 = _row0(layer, num_heads)
        ref = _attend(
            x, x["kv"][layer], msa_fp4.with_row0(x["sc"][layer // SHARE], row0)
        )
        ref = [np.asarray(r.astype(jnp.float32)) for r in ref]
        assert np.isfinite(ref[1]).any()
        stat = _attend(
            x, x["kv"], msa_fp4.with_row0(x["sc"], row0),
            layer=layer, scale_share=SHARE,
        )  # fmt: skip
        for got in (stat, traced(jnp.int32(layer), x["kv"], x["sc"], row0)):
            for g, r in zip(got, ref):
                np.testing.assert_array_equal(np.asarray(g.astype(jnp.float32)), r)
