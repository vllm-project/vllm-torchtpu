"""TPU_MINIMAX_M3_INDEX_FOLD_OPT gather / compose / lookup / heads:
`msa.partial_block_scores` folds the index heads by a gather and unfolds the
scores inside `block_scores`' own layout gather (or, ``heads``, scores a
uniform decode step without folding), with the same bits as the scatter and
the second row gather (Pallas interpret mode, 4-bit folded index cache)."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.kernels import msa, msa_fp4

S, D, H = 128, 128, 2


def _case(seed, ctx, q_lens, num_tokens, max_num_seqs, pages_per_seq):
    rng = np.random.default_rng(seed)
    num = len(ctx)
    pool = max_num_seqs * pages_per_seq + 8
    bt = rng.permutation(pool)[: max_num_seqs * pages_per_seq].astype(np.int32)
    seq_lens = np.zeros(max_num_seqs, np.int32)
    seq_lens[:num] = ctx
    cu = np.zeros(max_num_seqs + 1, np.int32)
    cu[1 : num + 1] = np.cumsum(q_lens)
    cu[num + 1 :] = cu[num]
    key = jax.random.PRNGKey(seed)
    nib = jax.random.randint(key, (pool, S, D), 0, 16, jnp.int32).astype(jnp.uint8)
    scl = jax.random.uniform(
        jax.random.fold_in(key, 1), (pool, D), jnp.float32, 0.01, 0.03
    )
    cache = msa_fp4.pack_rows(nib, scl)
    q = jax.random.normal(jax.random.fold_in(key, 2), (num_tokens, H, D), jnp.float32)
    args = (
        q.astype(jnp.bfloat16),
        cache,
        jnp.asarray(seq_lens),
        jnp.asarray(bt),
        jnp.asarray(cu),
        jnp.asarray(num, jnp.int32),
    )
    return args, cu


def _run(monkeypatch, opt, args):
    monkeypatch.setenv("TPU_MINIMAX_M3_INDEX_FOLD_OPT", opt)
    jax.clear_caches()
    f = jax.jit(functools.partial(msa.partial_block_scores, shards=1, interpret=True))
    return np.asarray(f(*args), np.float32)


CASES = [
    # decode: 4 requests of 8 rows, 8 padding tokens
    ([128 * 40 + 5, 128 * 15, 128 * 33 + 1, 128 * 13], [8, 8, 8, 8], 40),
    # mixed lengths incl. an empty request, no padding
    ([128 * 20 + 3, 128 * 7, 128 * 9, 128 * 11 + 9], [8, 3, 0, 13], 24),
]


@pytest.mark.parametrize(
    "opt", ["gather", "compose", "gather+compose", "gather+compose+lookup", "lookup"]
)
@pytest.mark.parametrize("case", range(len(CASES)))
def test_index_fold_opt_same_bits(monkeypatch, opt, case):
    ctx, q_lens, num_tokens = CASES[case]
    args, cu = _case(5 + case, ctx, q_lens, num_tokens, 6, 41)
    base = _run(monkeypatch, "", args)
    got = _run(monkeypatch, opt, args)
    assert got.shape == base.shape
    for i, c in enumerate(ctx):
        pages = -(-c // S)
        b = base[:, cu[i] : cu[i + 1], :pages]
        assert np.isfinite(b).all()
        np.testing.assert_array_equal(got[:, cu[i] : cu[i + 1], :pages], b)


@pytest.mark.parametrize("case", range(len(CASES)))
def test_fold_gather_same_rows(monkeypatch, case):
    ctx, q_lens, num_tokens = CASES[case]
    args, _ = _case(9, ctx, q_lens, num_tokens, 6, 41)
    q, _, seq_lens, _, cu, _ = args
    out = {}
    opts = ("", "gather", "lookup", "gather+lookup")
    for opt in opts:
        monkeypatch.setenv("TPU_MINIMAX_M3_INDEX_FOLD_OPT", opt)
        out[opt] = [np.asarray(x) for x in msa.fold_index_heads(q, seq_lens, cu)]
    for opt in opts[1:]:
        for a, b in zip(out[""], out[opt]):
            np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("base_opt", ["gather+compose+lookup", ""])
@pytest.mark.parametrize("case", range(len(CASES)))
def test_heads_layout_same_bits(monkeypatch, case, base_opt):
    """``heads``: a uniform decode step's scores straight from the kernel in
    (head, token) order; other steps fold as before. Same bits on every
    request's rows."""
    monkeypatch.setenv(
        "TPU_MINIMAX_M3_INDEXER_DECODE_OPT", "noclamp+lanes+ds+spread+pages256+even"
    )
    ctx, q_lens, num_tokens = CASES[case]
    args, cu = _case(5 + case, ctx, q_lens, num_tokens, 6, 512)
    base = _run(monkeypatch, base_opt, args)
    got = _run(monkeypatch, "+".join(filter(None, [base_opt, "heads"])), args)
    assert got.shape == base.shape
    for i, c in enumerate(ctx):
        pages = -(-c // S)
        b = base[:, cu[i] : cu[i + 1], :pages]
        assert np.isfinite(b).all()
        np.testing.assert_array_equal(got[:, cu[i] : cu[i + 1], :pages], b)


def _run_scaled(monkeypatch, opt, args, scales, flag):
    """`_run` as the DCP candidates call it on an int4 KV cache: a scale
    cache and the index scale row are passed, though the pages hold their
    own scales."""
    monkeypatch.setenv("TPU_MINIMAX_M3_INDEX_FOLD_OPT", opt)
    monkeypatch.setenv("TPU_MINIMAX_M3_INDEX_HEADS_FOLDED_SCALES", "1" if flag else "0")
    jax.clear_caches()
    f = jax.jit(
        functools.partial(
            msa.partial_block_scores,
            shards=1,
            interpret=True,
            scale_row=msa_fp4.index_scale_row(H),
        )
    )
    return np.asarray(f(*args, scale_cache=scales), np.float32)


def _scale_pages(args, shared):
    pool = args[1].shape[0]
    pages = jax.random.uniform(jax.random.PRNGKey(7), (pool, 8, 128), jnp.float32)
    return msa_fp4.with_row0(pages, 2) if shared else pages


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("case", range(len(CASES)))
def test_heads_folded_scales_same_bits(monkeypatch, case, shared):
    """TPU_MINIMAX_M3_INDEX_HEADS_FOLDED_SCALES: with a scale row given (the
    served int4 DCP call) the heads layout still applies and gives the
    folded path's bits on every request's rows."""
    monkeypatch.setenv(
        "TPU_MINIMAX_M3_INDEXER_DECODE_OPT", "noclamp+lanes+ds+spread+pages256+even"
    )
    ctx, q_lens, num_tokens = CASES[case]
    args, cu = _case(5 + case, ctx, q_lens, num_tokens, 6, 512)
    scales = _scale_pages(args, shared)
    base = _run_scaled(monkeypatch, "gather+compose+lookup", args, scales, False)
    got = _run_scaled(monkeypatch, "gather+compose+lookup+heads", args, scales, True)
    assert got.shape == base.shape
    for i, c in enumerate(ctx):
        pages = -(-c // S)
        b = base[:, cu[i] : cu[i + 1], :pages]
        assert np.isfinite(b).all()
        np.testing.assert_array_equal(got[:, cu[i] : cu[i + 1], :pages], b)


@pytest.mark.parametrize("flag", [False, True])
def test_heads_folded_scales_gate(monkeypatch, flag):
    """The flag is what lets a scale row through: off, a uniform decode step
    with a scale row never traces the heads layout (no `q_heads` call); on,
    it does. Negative control for the same-bits test above."""
    monkeypatch.setenv(
        "TPU_MINIMAX_M3_INDEXER_DECODE_OPT", "noclamp+lanes+ds+spread+pages256+even"
    )
    ctx, q_lens, num_tokens = CASES[0]
    args, _ = _case(5, ctx, q_lens, num_tokens, 6, 512)
    scales = _scale_pages(args, False)
    monkeypatch.setenv("TPU_MINIMAX_M3_INDEX_FOLD_OPT", "gather+compose+lookup+heads")
    monkeypatch.setenv("TPU_MINIMAX_M3_INDEX_HEADS_FOLDED_SCALES", "1" if flag else "0")
    seen = []
    real = msa._block_scores

    def spy(*a, **kw):
        seen.append(kw.get("q_heads") is not None)
        return real(*a, **kw)

    monkeypatch.setattr(msa, "_block_scores", spy)
    jax.clear_caches()
    jax.make_jaxpr(
        functools.partial(
            msa.partial_block_scores,
            shards=1,
            interpret=True,
            scale_row=msa_fp4.index_scale_row(H),
            scale_cache=scales,
        )
    )(*args)
    assert any(seen) == flag
    assert msa._heads_scales_in_page(args[1]) == flag
