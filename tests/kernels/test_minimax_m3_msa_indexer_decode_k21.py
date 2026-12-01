"""TPU_MINIMAX_M3_INDEXER_DECODE_K21: the decode (token-major, transposed,
lane-maxima) block_scores tiles give the same bits as the served kernel on a
folded 4-bit index cache (Pallas interpret mode)."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.kernels import msa, msa_fp4, msa_indexer

S, D = 128, 128


def _case(seed, ctx, max_num_seqs, pages_per_seq, rows):
    rng = np.random.default_rng(seed)
    num = len(ctx)
    pool = max_num_seqs * pages_per_seq + 8
    bt = rng.permutation(pool)[: max_num_seqs * pages_per_seq].astype(np.int32)
    seq_lens = np.zeros(max_num_seqs, np.int32)
    seq_lens[:num] = ctx
    cu = np.zeros(max_num_seqs + 1, np.int32)
    cu[1 : num + 1] = np.cumsum([rows] * num)
    cu[num + 1 :] = cu[num]
    key = jax.random.PRNGKey(seed)
    nib = jax.random.randint(key, (pool, S, D), 0, 16, jnp.int32).astype(jnp.uint8)
    scl = jax.random.uniform(
        jax.random.fold_in(key, 1), (pool, D), jnp.float32, 0.01, 0.03
    )
    cache = msa_fp4.pack_rows(nib, scl)
    q = jax.random.normal(
        jax.random.fold_in(key, 2), (rows * num, 1, D), jnp.float32
    )
    args = (
        q.astype(jnp.bfloat16),
        cache,
        jnp.asarray(seq_lens),
        jnp.asarray(bt),
        jnp.asarray(cu),
        jnp.asarray(num, jnp.int32),
    )
    return args, cu


def _run(monkeypatch, opt, k21, args, heads, lower=False):
    monkeypatch.setenv("TPU_MINIMAX_M3_INDEXER_DECODE_OPT", opt)
    monkeypatch.setenv("TPU_MINIMAX_M3_INDEXER_DECODE_K21", k21)
    jax.clear_caches()
    opts = msa.block_score_options(heads)
    f = jax.jit(
        functools.partial(
            msa_indexer.block_scores.__wrapped__, interpret=True, fp8_q=False, **opts
        )
    )
    if lower:
        return f.lower(*args).as_text()
    return np.asarray(f(*args), np.float32)


def _valid(out, cu, ctx):
    return [out[cu[i] : cu[i + 1], 0, : -(-int(c) // S)] for i, c in enumerate(ctx)]


# 1 to 3 page groups of 128 pages, partial last groups; pages_per_seq not a
# multiple of 128.
CTX = [128 * 150, 128 * 33 + 1, 128 * 260 + 77]


@pytest.mark.parametrize(
    "opt,k21,heads",
    [
        ("noclamp+defer+lanes", "one", 1),
        ("noclamp+lanes", "one", 2),
        ("noclamp+lanes", "tb", 2),
        ("noclamp+defer+lanes", "tb", 1),
    ],
)
def test_decode_k21_same_bits(monkeypatch, opt, k21, heads):
    # tb needs a table of whole 128-entry SMEM words.
    args, cu = _case(5, CTX, 4, 384 if "tb" in k21 else 300, 8 * heads)
    base = _valid(_run(monkeypatch, opt, "", args, heads), cu, CTX)
    got = _valid(_run(monkeypatch, opt, k21, args, heads), cu, CTX)
    for b, g in zip(base, got):
        assert np.isfinite(b).all()
        np.testing.assert_array_equal(g, b)
    assert _run(monkeypatch, opt, k21, args, heads, lower=True) != _run(
        monkeypatch, opt, "", args, heads, lower=True
    )


def test_decode_k21_parse(monkeypatch):
    monkeypatch.setenv("TPU_MINIMAX_M3_INDEXER_DECODE_K21", "one+probe_nodma")
    assert msa_indexer.decode_k21() == {"one", "probe_nodma"}
    monkeypatch.setenv("TPU_MINIMAX_M3_INDEXER_DECODE_K21", "bogus")
    with pytest.raises(ValueError):
        msa_indexer.decode_k21()


@pytest.mark.parametrize(
    "k21,T,P", [("cw", 128, 2048), ("ct", 24, 1024), ("ct", 96, 512), ("ct+cw", 64, 2048)]
)
def test_decode_k21_candidates_same(monkeypatch, k21, T, P):
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp

    rng = np.random.default_rng(0)
    # Coarse values: many ties (broken toward the lower block).
    scores = jnp.asarray(rng.integers(0, 6, (T, 1, P)).astype(np.float32))
    pos = jnp.asarray(rng.integers(0, 128 * 4 * 300, T).astype(np.int32))

    def run(k21):
        monkeypatch.setenv("TPU_MINIMAX_M3_INDEXER_DECODE_K21", k21)
        jax.clear_caches()
        s, b = msa_dcp.local_candidates(
            scores, pos, block_size=128, topk=16, init_blocks=1, local_blocks=1,
            rank=1, dcp=4, interpret=True,
        )  # fmt: skip
        return np.asarray(s), np.asarray(b)

    base, got = run(""), run(k21)
    np.testing.assert_array_equal(got[0].view(np.uint32), base[0].view(np.uint32))
    np.testing.assert_array_equal(got[1], base[1])


def test_decode_k21_tw_same_candidates(monkeypatch):
    from vllm_torchtpu.models.minimax_m3.kernels import msa_dcp

    ctx = [128 * 150, 128 * 33 + 1, 128 * 260 + 77]
    args, cu = _case(7, ctx, 4, 600, 8)
    _, cache, seq_lens, bt, cu_j, num = args
    T = 8 * len(ctx)
    q = jax.random.normal(jax.random.PRNGKey(3), (T, 2, D), jnp.float32).astype(
        jnp.bfloat16
    )
    _, pos, _ = msa.token_positions(T, seq_lens, cu_j)

    def run(k21):
        monkeypatch.setenv("TPU_MINIMAX_M3_INDEXER_DECODE_OPT", "noclamp+lanes")
        monkeypatch.setenv("TPU_MINIMAX_M3_INDEXER_DECODE_K21", k21)
        jax.clear_caches()
        cand = functools.partial(
            msa_dcp.local_candidates, block_size=S, topk=16, init_blocks=1,
            local_blocks=1, rank=0, dcp=4, interpret=True,
        )  # fmt: skip
        return np.asarray(
            msa_dcp.decode_candidates(
                q, cache, seq_lens, bt, cu_j, num, pos, cand, block_size=S,
                interpret=True,
            )  # fmt: skip
        )

    base, got = run(""), run("tw384+tw128")
    np.testing.assert_array_equal(got.view(np.uint32), base.view(np.uint32))
