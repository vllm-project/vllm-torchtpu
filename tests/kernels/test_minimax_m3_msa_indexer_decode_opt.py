"""TPU_MINIMAX_M3_INDEXER_DECODE_OPT items noclamp / full / counts / tail<N> /
defer / lanes / unpair / ds / pp<N>: the decode (token-major, transposed)
block_scores tiles give the same bits as the default kernel on a folded 4-bit
index cache (Pallas interpret mode)."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.models.minimax_m3.kernels import msa, msa_fp4, msa_indexer

S, D = 128, 128


def _case(seed, ctx, max_num_seqs, pages_per_seq):
    rng = np.random.default_rng(seed)
    num = len(ctx)
    pool = max_num_seqs * pages_per_seq + 8
    bt = rng.permutation(pool)[: max_num_seqs * pages_per_seq].astype(np.int32)
    seq_lens = np.zeros(max_num_seqs, np.int32)
    seq_lens[:num] = ctx
    cu = np.zeros(max_num_seqs + 1, np.int32)
    cu[1 : num + 1] = np.cumsum([8] * num)
    cu[num + 1 :] = cu[num]
    key = jax.random.PRNGKey(seed)
    nib = jax.random.randint(key, (pool, S, D), 0, 16, jnp.int32).astype(jnp.uint8)
    scl = jax.random.uniform(
        jax.random.fold_in(key, 1), (pool, D), jnp.float32, 0.01, 0.03
    )
    cache = msa_fp4.pack_rows(nib, scl)
    q = jax.random.normal(jax.random.fold_in(key, 2), (8 * num, 1, D), jnp.float32)
    args = (
        q.astype(jnp.bfloat16),
        cache,
        jnp.asarray(seq_lens),
        jnp.asarray(bt),
        jnp.asarray(cu),
        jnp.asarray(num, jnp.int32),
    )
    return args, cu


def _run(monkeypatch, spec, args, lower=False, index_heads=1, pages_per_step=None):
    monkeypatch.setenv("TPU_MINIMAX_M3_INDEXER_DECODE_OPT", spec)
    jax.clear_caches()
    opts = msa.block_score_options(index_heads)
    if pages_per_step:
        opts["small_pages_per_step"] = pages_per_step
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


# Requests: 1 to 4 page groups of 128 pages, last groups with 1..4 live
# chunks of 32 pages; pages_per_seq not a multiple of 128 (the clamp case).
CTX = [128 * 300 + 5, 128 * 150, 128 * 33 + 1, 128 * 130, 128 * 470 + 77]


@pytest.mark.parametrize(
    "spec",
    [
        "noclamp",
        "noclamp,full",
        "noclamp,full,counts",
        "full,counts,tail16",
        "noclamp,tail8",
        "noclamp,defer",
        "defer,counts",
        "noclamp,lanes",
        "noclamp,lanes,defer",
        "noclamp,lanes,full",
        "lanes,defer,counts",
        "noclamp,lanes,unpair",
        "noclamp,lanes,unpair,ds,pp3,counts",
        "noclamp,lanes,ds",
        "noclamp,lanes,pp2",
    ],
)
def test_decode_opt_same_bits(monkeypatch, spec):
    args, cu = _case(3, CTX, 6, 471)
    base = _valid(_run(monkeypatch, "", args), cu, CTX)
    got = _valid(_run(monkeypatch, spec, args), cu, CTX)
    for b, g in zip(base, got):
        assert np.isfinite(b).all()
        np.testing.assert_array_equal(g, b)
    # The item reaches the kernel: its lowering differs from the default's.
    assert _run(monkeypatch, spec, args, lower=True) != _run(
        monkeypatch, "", args, lower=True
    )


@pytest.mark.parametrize(
    "spec",
    ["noclamp,lanes,unpair,ds,pp3,counts", "256:noclamp,lanes,unpair,ds,pp3,counts"],
)
def test_decode_opt_same_bits_folded_heads(monkeypatch, spec):
    """32-row tiles: 4 index heads folded per request (DCP 8 decode); a
    ``256:`` prefix scores 256 pages per grid step (table runs: 512 per row)."""
    pages_per_step, _, spec = spec.rpartition(":")
    pages_per_step = int(pages_per_step or 0) or None
    ctx = CTX[:3]
    args, cu = _case(5, ctx, 6, 512 if pages_per_step else 471)
    q = jnp.repeat(args[0], 4, axis=0) * jnp.tile(
        jnp.array([1.0, -0.5, 0.25, 2.0], jnp.bfloat16), len(ctx) * 8
    )[:, None, None]
    cu4 = 4 * cu
    args = (q, *args[1:4], jnp.asarray(cu4), args[5])
    base = _valid(_run(monkeypatch, "noclamp,lanes", args, index_heads=4), cu4, ctx)
    got = _valid(
        _run(monkeypatch, spec, args, index_heads=4, pages_per_step=pages_per_step),
        cu4,
        ctx,
    )
    for b, g in zip(base, got):
        assert np.isfinite(b).all()
        np.testing.assert_array_equal(g, b)


def test_small_pages_min_rows_fallback(monkeypatch):
    """Below SMALL_PAGES_MIN_ROWS a 256-page call runs 128-page groups: the same
    bits, padded to the 256-page width (ops/msa.py's fake shape)."""
    ctx = [128 * 150, 128 * 33 + 1, 128 * 130]
    args, cu = _case(7, ctx, 6, 300)
    spec = "noclamp,lanes,unpair,ds,pp3,counts"
    base = _run(monkeypatch, "noclamp,lanes", args)
    monkeypatch.setattr(msa_indexer, "SMALL_PAGES_MIN_ROWS", 1 << 20)
    got = _run(monkeypatch, spec, args, pages_per_step=256)
    assert base.shape[-1] == 384 and got.shape[-1] == 512
    for b, g in zip(_valid(base, cu, ctx), _valid(got, cu, ctx)):
        np.testing.assert_array_equal(g, b)


def test_decode_opt_parse(monkeypatch):
    monkeypatch.setenv(
        "TPU_MINIMAX_M3_INDEXER_DECODE_OPT", "noclamp,full,counts,tail16"
    )
    o = msa_indexer.decode_opt()
    assert (o.noclamp, o.full, o.every_count, o.tail) == (True, True, True, 16)
    monkeypatch.setenv("TPU_MINIMAX_M3_INDEXER_DECODE_OPT", "lanes,unpair,ds,pp3")
    o = msa_indexer.decode_opt()
    assert (o.lanes, o.unpair, o.dyn_slot, o.per_pair) == (True, True, True, 3)
    monkeypatch.setenv("TPU_MINIMAX_M3_INDEXER_DECODE_OPT", "pp0")
    with pytest.raises(ValueError):
        msa_indexer.decode_opt()
    monkeypatch.setenv("TPU_MINIMAX_M3_INDEXER_DECODE_OPT", "tail5")
    with pytest.raises(ValueError):
        msa_indexer.decode_opt()
