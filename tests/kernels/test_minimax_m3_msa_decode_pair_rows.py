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
"""TPU_MINIMAX_M3_MSA_DECODE_OPT=pair+rows (paired decode tiles with the page
table streamed into an SMEM row ring, `_pair_loop` ``rows``) gives the bits
of the unpaired decode call run with the paired calls' K16 levers (the
served 4-bit levers: max-free, MXU mask, K1, K16 defaults, plus
`_PAIR_FP4_LEVERS`), one call over both KV heads and the work-list kernel,
on tables large enough for the row windows and on small ones; and stays
within bf16 rounding of the served unpaired call without those levers."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.kernels import msa_attention_lse, msa_fp4

TOPK = 16
D = 128
PAGE = 128


def _inputs(rng, heads, hg, reqs, pages_per_seq, pool):
    """8-row requests; each request's rows pick from a pool of `pool` of its
    `pages_per_seq` page keys (as served: a request's rows share most
    blocks). The table maps key -> page and is ``reqs * pages_per_seq``
    long (>= one 16-row window of 2048 words when pages_per_seq is big)."""
    tokens = reqs * 8
    keys = reqs * pages_per_seq
    pages = min(keys, reqs * pool + 8)
    # Keys a request may select map to distinct pages; the rest to page 0.
    table = np.zeros(keys, np.int32)
    seq = np.arange(tokens) // 8
    sel = np.full((tokens, heads, TOPK), -1, np.int32)
    perm = rng.permutation(pages)
    at = 0
    pools = []
    for r in range(reqs):
        p = np.sort(rng.choice(pages_per_seq, pool, replace=False))
        table[r * pages_per_seq + p] = perm[at : at + pool] % pages
        at += pool
        pools.append(r * pages_per_seq + p)
    for t in range(tokens):
        for h in range(heads):
            n = rng.integers(1, min(pool, TOPK) + 1)
            sel[t, h, :n] = rng.choice(pools[seq[t]], n, replace=False)
    local = np.array([pools[s][-1] for s in seq], np.int32)
    limit = rng.integers(1, PAGE + 1, tokens).astype(np.int32)
    q = rng.standard_normal((tokens, heads * hg, D)).astype(np.float32)
    nib = rng.integers(0, 16, (pages, PAGE, heads * 2 * D), dtype=np.uint8)
    kv = msa_fp4.pack_rows(jnp.asarray(np.where(nib == 8, 0, nib).astype(np.uint8)))
    sc = jnp.asarray(
        rng.uniform(0.01, 0.05, (pages, msa_fp4.scale_rows(heads), PAGE)), jnp.float32
    )
    return (
        jnp.asarray(q, jnp.bfloat16),
        kv,
        jnp.asarray(sel),
        jnp.asarray(local),
        jnp.asarray(limit),
        jnp.asarray(table),
        sc,
    )


@pytest.fixture
def served(monkeypatch):
    """The served c48 / c64 4-bit decode levers."""
    monkeypatch.setattr(msa_attention_lse, "MAX_FREE", True)
    monkeypatch.setattr(msa_attention_lse, "MXU_MASK", True)
    for k, v in (
        (msa_attention_lse.K1_ENV, "split16+w56"),
        (msa_attention_lse.K16_ENV, "1"),
        (msa_attention_lse.ONE_CALL_ENV, "1"),
        (msa_attention_lse.WORK_LIST_KERNEL_ENV, "1"),
    ):
        monkeypatch.setenv(k, v)
    return monkeypatch


def _run(args, pps, monkeypatch, opt):
    if opt:
        monkeypatch.setenv(msa_attention_lse.DECODE_OPT_ENV, opt)
        monkeypatch.setenv(msa_attention_lse.K16_ENV, "1")
    else:
        monkeypatch.delenv(msa_attention_lse.DECODE_OPT_ENV, raising=False)
        # Paired 4-bit calls run `_PAIR_FP4_LEVERS` (K16 "pv1"); so does the
        # unpaired reference.
        levers = "+".join(
            [msa_attention_lse._K16_DEFAULT]
            + [x.split(":", 1)[1] for x in sorted(msa_attention_lse._PAIR_FP4_LEVERS)]
        )
        monkeypatch.setenv(msa_attention_lse.K16_ENV, levers)
    jax.clear_caches()
    q, kv, sel, local, limit, table, sc = args
    return msa_attention_lse.msa_sparse_attention_lse_heads(
        q, kv, sel, local, limit, table, sm_scale=D**-0.5, block_q=8,
        scale_cache=sc, interpret=True, head_major=True, pages_per_step=pps,
    )  # fmt: skip


def _same(ref, got):
    for a, b in zip(ref, got):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


@pytest.mark.parametrize(
    "heads,hg,reqs,pages_per_seq,pool,pps",
    [
        (2, 4, 8, 512, 12, 16),  # windows (table 4096 words), 2 x 4-tile steps
        (2, 4, 6, 8, 8, 16),  # table under one window: row copies only
        (2, 16, 4, 640, 40, 32),  # served geometry, wide pools: 2-group tiles
        (2, 4, 5, 300, 6, 32),  # odd tile count (singles path), pps 32
        (2, 4, 8, 512, 24, 16),  # mixed 1- and 2-group tiles: carried groups
        # run at the full width (`carry_full_width`, decode) in both calls
    ],
)
def test_pair_rows_same_bits(served, heads, hg, reqs, pages_per_seq, pool, pps):
    args = _inputs(
        np.random.default_rng(reqs * 100 + pool), heads, hg, reqs, pages_per_seq, pool
    )
    ref = _run(args, pps, served, "")
    got = _run(args, pps, served, "pair+rows")
    _same(ref, got)


def test_pair_rows_mutation_detected(served):
    """A wrong page from the row ring changes the output: the paired calls
    really read their pages through `rows` (``row_page``)."""
    args = _inputs(np.random.default_rng(3), 2, 4, 8, 512, 12)
    ref = _run(args, 16, served, "")
    orig = msa_attention_lse._pair_loop

    def mutated(*a, rows=None, **k):
        assert rows is not None, "pair+rows must stream the table rows"
        copy_rows, wait_rows, row_page, window_ref, row_slots = rows

        def wrong(*x):
            return jnp.maximum(row_page(*x) - 1, 0)

        return orig(*a, rows=(copy_rows, wait_rows, wrong, window_ref, row_slots), **k)

    served.setattr(msa_attention_lse, "_pair_loop", mutated)
    got = _run(args, 16, served, "pair+rows")
    assert any(
        not np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(ref, got)
    )


def test_pair_rows_parse(monkeypatch):
    monkeypatch.setenv(msa_attention_lse.DECODE_OPT_ENV, "pair+rows")
    assert msa_attention_lse.decode_pair() and msa_attention_lse.decode_pair_rows()
    assert msa_attention_lse.decode_opt() == {"pair": True, "rows": True}
    monkeypatch.setenv(msa_attention_lse.DECODE_OPT_ENV, "pair")
    assert msa_attention_lse.decode_pair() and not msa_attention_lse.decode_pair_rows()
    monkeypatch.setenv(msa_attention_lse.DECODE_OPT_ENV, "rows")
    assert not msa_attention_lse.decode_pair_rows()


def test_pair_rows_keeps_table_out_of_smem(served):
    """The paired call's scalar prefetch no longer holds the table (3
    scalar-prefetch operands, not 4)."""
    args = _inputs(np.random.default_rng(5), 2, 4, 8, 512, 12)
    seen = []
    orig = msa_attention_lse.pltpu.PrefetchScalarGridSpec

    def record(*a, **k):
        seen.append(k["num_scalar_prefetch"])
        return orig(*a, **k)

    served.setattr(msa_attention_lse.pltpu, "PrefetchScalarGridSpec", record)
    _run(args, 16, served, "pair")
    _run(args, 16, served, "pair+rows")
    assert seen == [4, 3], seen


@pytest.mark.parametrize("reqs", [8, 5])
def test_pair_rows_body_sizes_same_bits(served, reqs):
    """4-bit paired calls run four one-group tiles a body (`_PAIR_BODY`;
    pairs when a step's tiles do not divide by four): the bits of two a body."""
    args = _inputs(np.random.default_rng(reqs), 2, 4, reqs, 512, 12)
    served.setattr(msa_attention_lse, "_PAIR_BODY", 2)
    ref = _run(args, 16, served, "pair+rows")
    served.setattr(msa_attention_lse, "_PAIR_BODY", 4)
    got = _run(args, 16, served, "pair+rows")
    _same(ref, got)


def test_pair_rows_close_to_unpaired_without_pair_levers(served):
    """`_PAIR_FP4_LEVERS` ("pv1": p @ v one dot a page) only reorders f32 sums:
    the paired call stays within bf16 rounding of the served unpaired call
    without it, its lse within a few f32 ulps. Interpret mode may sum in the
    same order, so this guards the structure; the kernel bench's f64 oracle
    covers the TPU's sums."""
    args = _inputs(np.random.default_rng(11), 2, 16, 4, 640, 40)
    served.delenv(msa_attention_lse.DECODE_OPT_ENV, raising=False)
    served.setenv(msa_attention_lse.K16_ENV, "1")
    jax.clear_caches()
    q, kv, sel, local, limit, table, sc = args
    ref = msa_attention_lse.msa_sparse_attention_lse_heads(
        q, kv, sel, local, limit, table, sm_scale=D**-0.5, block_q=8,
        scale_cache=sc, interpret=True, head_major=True, pages_per_step=32,
    )  # fmt: skip
    got = _run(args, 32, served, "pair+rows")
    (out_r, lse_r), (out_g, lse_g) = ref, got
    out_r = np.asarray(out_r, np.float32)
    out_g = np.asarray(out_g, np.float32)
    np.testing.assert_allclose(out_g, out_r, rtol=2e-2, atol=2e-2 * np.abs(out_r).max())
    np.testing.assert_allclose(np.asarray(lse_g), np.asarray(lse_r), rtol=1e-5)


def test_sorted_step_groups_order_each_step_by_page_count():
    """The decode work list with ``sort_steps``: each grid step's one-group
    tiles in descending page count (ties in tile order), the same groups as
    the unsorted list; steps keep their first group."""
    rng = np.random.default_rng(7)
    tiles, tps, pps = 24, 12, 16
    sel = np.full((1, tiles * 8, TOPK), -1, np.int32)
    for t in range(tiles):
        n = rng.integers(1, pps + 1)
        sel[0, t * 8 : (t + 1) * 8, :] = -1
        sel[0, t * 8, : min(n, TOPK)] = rng.choice(4096, min(n, TOPK), replace=False)
    args = (jnp.asarray(sel), 8, pps)
    ref, _, off = msa_attention_lse._packed_work_kernel(
        *args, tiles_per_step=tps, interpret=True
    )
    got, _, off2 = msa_attention_lse._packed_work_kernel(
        *args, tiles_per_step=tps, interpret=True, sort_steps=True
    )
    assert off == off2
    ref, got = np.asarray(ref)[0], np.asarray(got)[0]
    meta = slice(off[1], off[1] + tiles)
    count = slice(off[2], off[2] + tiles)
    np.testing.assert_array_equal(ref[off[3] :], got[off[3] :])
    for b in range(tiles // tps):
        step = slice(b * tps, (b + 1) * tps)
        c = got[count][step]
        assert np.all(c[:-1] >= c[1:]), c
        assert sorted(zip(ref[meta][step], ref[count][step])) == sorted(
            zip(got[meta][step], got[count][step])
        )
