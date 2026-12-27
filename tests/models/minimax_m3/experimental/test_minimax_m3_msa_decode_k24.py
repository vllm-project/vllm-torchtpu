"""MiniMax M3 decode, K24.

* indexer_decode_k21 "cw": decode candidate picks over a wide
  table (transposed row blocks) scan only the columns their rows can see;
  same picks bit for bit (ties included), from the block scores of either
  kernel v3 table path (table runs in SMEM or the whole-table prefetch).
* No decode kernel call scalar-prefetches the whole block table at the
  served c64 shapes (64 requests x 2,048 pages): the MSA attention call
  streams its table rows (`msa_attention_lse` `table_rows`) and the indexer
  copies its table runs (`msa_indexer._kernel_v3_table_runs`).
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.experimental import plan as model_plan
from vllm_torchtpu.models.minimax_m3.experimental.kernels import (
    msa,
    msa_attention_lse,
    msa_dcp,
    msa_fp4,
    msa_indexer,
)

S, D = 128, 128
K21 = "indexer_decode_k21"


def test_decode_k21_parse(monkeypatch):
    model_plan.pin_value(K21, "cw", monkeypatch)
    assert msa_indexer.decode_k21() == {"cw"}
    model_plan.pin_value(K21, "", monkeypatch)
    assert msa_indexer.decode_k21() == frozenset()
    for bad in ("tw512", "ct", "bogus"):
        model_plan.pin_value(K21, bad, monkeypatch)
        with pytest.raises(ValueError):
            msa_indexer.decode_k21()


def _candidates(monkeypatch, k21, scores, pos, lower=False):
    model_plan.pin_value(K21, k21, monkeypatch)
    jax.clear_caches()
    f = functools.partial(
        msa_dcp.local_candidates,
        block_size=S,
        topk=16,
        init_blocks=1,
        local_blocks=1,
        rank=1,
        dcp=4,
        interpret=True,
    )
    if lower:
        return jax.jit(f).lower(scores, pos).as_text()
    s, b = f(scores, pos)
    return np.asarray(s), np.asarray(b)


@pytest.mark.parametrize(
    "T,P,acts",
    [
        (128, 2048, True),  # T64 x 2 heads: one transposed block
        (256, 2048, True),  # T128 x 2 heads
        (64, 2048, False),  # T32: row-major block, unchanged
        (192, 2048, False),  # T96: row-major block, unchanged
        (128, 1024, False),  # narrow table, unchanged
    ],
)
def test_cw_candidates_same_bits(monkeypatch, T, P, acts):
    rng = np.random.default_rng(T + P)
    # Coarse values: many ties (broken toward the lower block). Contexts from
    # one page to the whole table, one row at its last position.
    scores = jnp.asarray(rng.integers(0, 6, (T, 1, P)).astype(np.float32))
    pos = rng.integers(0, S * 4 * 300, T)
    pos[: T // 8] = rng.integers(0, S * 4 * P, T // 8)
    pos[-1] = S * 4 * P - 1
    pos = jnp.asarray(pos.astype(np.int32))
    base = _candidates(monkeypatch, "", scores, pos)
    got = _candidates(monkeypatch, "cw", scores, pos)
    np.testing.assert_array_equal(got[0].view(np.uint32), base[0].view(np.uint32))
    np.testing.assert_array_equal(got[1], base[1])
    same = _candidates(monkeypatch, "cw", scores, pos, lower=True) == _candidates(
        monkeypatch, "", scores, pos, lower=True
    )
    assert same != acts


def _decode_case(seed, ctx, max_num_seqs, pages_per_seq, rows=8, heads=2):
    rng = np.random.default_rng(seed)
    num = len(ctx)
    pool = sum(-(-c // S) for c in ctx) + 8
    bt = np.zeros((max_num_seqs, pages_per_seq), np.int32)
    perm = rng.permutation(pool)
    at = 0
    for i, c in enumerate(ctx):
        n = -(-c // S)
        bt[i, :n] = perm[at : at + n]
        at += n
    seq_lens = np.zeros(max_num_seqs, np.int32)
    seq_lens[:num] = ctx
    cu = np.full(max_num_seqs + 1, rows * num, np.int32)
    cu[: num + 1] = np.arange(num + 1) * rows
    nib = jnp.asarray(rng.integers(0, 16, (pool, S, D), np.uint8))
    scl = jnp.asarray(rng.uniform(0.01, 0.03, (pool, S)), jnp.float32)
    cache = msa_fp4.pack_rows(nib, scl)
    q = jnp.asarray(rng.standard_normal((rows * num, heads, D)), jnp.bfloat16)
    return (
        q,
        cache,
        jnp.asarray(seq_lens),
        jnp.asarray(bt.reshape(-1)),
        jnp.asarray(cu),
        jnp.asarray(num, jnp.int32),
    )


# 1152 = 9 x 128 table columns: kernel v3 copies its table runs; 1100: whole
# table prefetched. Both wider than 1024, so "cw" acts at 128 rows.
@pytest.mark.parametrize("pages_per_seq,runs", [(1152, True), (1100, False)])
def test_cw_decode_indexer_same_bits(monkeypatch, pages_per_seq, runs):
    model_plan.pin_value("indexer_decode_opt", "noclamp+lanes", monkeypatch)
    ctx = [S * 150, S * 33 + 1, S * 260 + 77, S * 9, S * 70, S * 2 + 5, S * 120, S]
    q, cache, seq_lens, bt, cu, num = _decode_case(3, ctx, 8, pages_per_seq)
    assert msa_indexer.table_runs_fit(bt, pages_per_seq, 128) == runs
    T, heads = q.shape[:2]
    _, pos, _ = msa.token_positions(T, seq_lens, cu)
    rank, dcp = 0, 1

    def run(k21):
        model_plan.pin_value(K21, k21, monkeypatch)
        jax.clear_caches()
        scores = msa.partial_block_scores(
            q, cache, seq_lens, bt, cu, num, shards=1, interpret=True
        ).reshape(heads * T, 1, -1)
        s, b = msa_dcp.local_candidates(
            scores,
            jnp.tile(pos, heads),
            block_size=S,
            topk=16,
            init_blocks=1,
            local_blocks=1,
            rank=rank,
            dcp=dcp,
            interpret=True,
        )
        return np.asarray(s), np.asarray(b)

    base, got = run(""), run("cw")
    assert (base[1] >= 0).any()
    np.testing.assert_array_equal(got[0].view(np.uint32), base[0].view(np.uint32))
    np.testing.assert_array_equal(got[1], base[1])


def _pallas_calls(jaxpr):
    for eqn in jaxpr.eqns:
        if eqn.primitive.name == "pallas_call":
            yield eqn
        for value in eqn.params.values():
            for sub in value if isinstance(value, (tuple, list)) else [value]:
                sub = getattr(sub, "jaxpr", sub)
                if hasattr(sub, "eqns"):
                    yield from _pallas_calls(sub)


def _prefetched_sizes(eqn):
    n = eqn.params["grid_mapping"].num_index_operands
    return [int(np.prod(v.aval.shape)) for v in eqn.invars[:n]]


@pytest.mark.parametrize("tokens", [32, 64, 128])
def test_decode_attention_streams_table(monkeypatch, tokens):
    """The c64 DCP4 decode attention (one call over both KV heads, work
    list kernel) leaves the 64 x 2,048-entry table out of its scalar
    prefetch."""
    model_plan.pin_value(msa_attention_lse.ONE_CALL_SLOT, "1", monkeypatch)
    model_plan.pin_value(msa_attention_lse.WORK_LIST_KERNEL_SLOT, "1", monkeypatch)
    model_plan.pin_value(msa_attention_lse.DECODE_OPT_SLOT, None, monkeypatch)
    jax.clear_caches()
    mns, pps, heads, hg, topk, dcp, pool = 64, 2048, 2, 16, 16, 4, 64
    rng = np.random.default_rng(tokens)
    reqs = tokens // 8
    seq_lens = np.zeros(mns, np.int32)
    seq_lens[:reqs] = 100_000
    cu = np.full(mns + 1, tokens, np.int32)
    cu[: reqs + 1] = np.arange(reqs + 1) * 8
    blocks = rng.integers(0, 100_000 // S, (tokens, heads, topk)).astype(np.float32)
    scores = -np.sort(-rng.standard_normal((tokens, heads, topk)), axis=-1)
    cand = np.concatenate([scores, blocks], axis=-1).reshape(1, tokens, -1)
    cand = jnp.asarray(np.repeat(cand, dcp, axis=0), jnp.float32)
    nib = jnp.zeros((pool, S, heads * 2 * D), jnp.uint8)
    kv = msa_fp4.pack_rows(nib)
    sc = jnp.zeros((pool, msa_fp4.scale_rows(heads), S), jnp.float32)
    q = jnp.zeros((tokens, heads * hg, D), jnp.bfloat16)
    table = jnp.zeros((mns * pps,), jnp.int32)
    jaxpr = jax.make_jaxpr(
        lambda q, kv, cand, sl, bt, cu, sc: msa_dcp.msa_attend_dcp(
            q, kv, cand, sl, bt, cu, sm_scale=1 / np.sqrt(D), topk=topk,
            rank=dcp - 1, dcp=dcp, scale_cache=sc,
        )  # fmt: skip
    )(q, kv, cand, jnp.asarray(seq_lens), table, jnp.asarray(cu), sc).jaxpr
    calls = [
        e for e in _pallas_calls(jaxpr)
        if "sparse_attention" in str(e.params.get("name", e.params.get("debug_info")))
    ]  # fmt: skip
    assert len(calls) == 1, [str(e.params.get("name")) for e in _pallas_calls(jaxpr)]
    sizes = _prefetched_sizes(calls[0])
    assert max(sizes) < mns * pps, sizes
    # The table is still an operand, outside SMEM.
    assert any(int(np.prod(v.aval.shape)) == mns * pps for v in calls[0].invars)
