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
"""The GQA DCP attention's remote-DMA collectives (`dcp_merge`) in interpret
mode over 8 CPU devices on the ``(lane, dcp)`` mesh (2 lanes x DCP 4):
`dcp_gather_heads` bit for bit `lax.all_gather`; `dcp_exchange_merge`, which
also attends the step's new tokens, against a float64 oracle and against the
path it replaces (NEW_TOKENS_ONLY pass, LSE all-gather, f32 weighting,
reduce-scatter, bf16 round, `merge_attn_results`), on rows where a rank owns no
cached tokens (NaN partial, -inf LSE), rows with no cached context, large LSEs,
padded rows and sequences of mixed lengths."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402
from jax.sharding import Mesh  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from vllm_torchtpu.kernels.collectives import dcp_merge  # noqa: E402

LANES, DCP = 2, 4
H, D = 2, 256
BF16 = jnp.bfloat16


@pytest.fixture
def mesh():
    if len(jax.devices()) < LANES * DCP:
        pytest.skip("needs XLA_FLAGS=--xla_force_host_platform_device_count=8")
    return Mesh(
        np.array(jax.devices()[: LANES * DCP]).reshape(LANES, DCP), ("lane", "dcp")
    )


FP8 = jnp.float8_e4m3fn
ATTN = dcp_merge.NewTokenAttention(sm_scale=0.0625, k_scale=0.75, v_scale=1.25)
MAX_SEQS = 40


def _seqs(t, q_lens):
    """cu_q_lens padded as the runner pads it (the last offset repeated) and
    the sequence count, for sequences of `q_lens` new tokens (sum <= t)."""
    cu = np.zeros(MAX_SEQS + 1, np.int32)
    cu[1 : len(q_lens) + 1] = np.cumsum(q_lens)
    cu[len(q_lens) + 1 :] = cu[len(q_lens)]
    assert cu[-1] <= t
    return cu, len(q_lens)


def _inputs(t, seed, q_lens=None):
    """Per-device [lanes, dcp, ...] inputs: the cache partial [T, DCP * H, D]
    and its LSEs as the RPA pass returns them (bf16), this rank's query heads
    [T, H, D], the step's new keys/values [T, 1, D] (fp8), cu_q_lens and the
    distribution. Default sequences: decode rows of 4 MTP tokens."""
    rng = np.random.default_rng(seed)
    ctx_out = rng.standard_normal((LANES, DCP, t, DCP * H, D)).astype(np.float32)
    ctx_lse = rng.uniform(-4, 12, (LANES, DCP, t, DCP * H)).astype(np.float32)
    query = rng.standard_normal((LANES, DCP, t, H, D)).astype(np.float32)
    # Every rank holds the same new tokens (they are not DCP-sharded).
    key = np.broadcast_to(
        rng.standard_normal((LANES, 1, t, 1, D)), (LANES, DCP, t, 1, D)
    )
    value = np.broadcast_to(
        rng.standard_normal((LANES, 1, t, 1, D)), (LANES, DCP, t, 1, D)
    )
    # Row 1: rank 1 owns none of the cached tokens (the kernel leaves a NaN
    # partial and a -inf LSE). Row 2: no rank owns any cached token.
    ctx_out[:, 1, 1] = np.nan
    ctx_lse[:, 1, 1] = -np.inf
    ctx_lse[:, :, 2] = -np.inf
    # Row 3: large LSEs (long contexts with peaked scores).
    ctx_lse[:, :, 3] += 70.0
    cu, num_seqs = _seqs(t, [4] * (t // 4) if q_lens is None else q_lens)
    rep = (LANES, DCP)
    return [
        jnp.asarray(ctx_out, BF16),
        jnp.asarray(ctx_lse, BF16),
        jnp.asarray(query, BF16),
        jnp.asarray(key, FP8),
        jnp.asarray(value, FP8),
        jnp.asarray(np.broadcast_to(cu, (*rep, cu.size))),
        jnp.asarray(np.broadcast_to(np.array([num_seqs] * 3, np.int32), (*rep, 3))),
    ]


def _run(mesh, xs, fn):
    spec = P("lane", "dcp")
    ranks = jnp.broadcast_to(jnp.arange(DCP, dtype=jnp.int32), (LANES, DCP))

    def body(rank, *xs):
        return fn(rank[0, 0], *[x[0, 0] for x in xs])[None, None]

    f = jax.shard_map(
        body,
        mesh=mesh,
        in_specs=(spec,) * (1 + len(xs)),
        out_specs=spec,
        check_vma=False,
    )
    return np.asarray(jax.jit(f)(ranks, *xs).astype(jnp.float32))


LANES_LSE = 128


def _lse_rows(ctx_lse):
    """[..., T, R * H] LSEs as the RPA pass writes its rows: a value on every
    lane."""
    return jnp.broadcast_to(ctx_lse[..., None], (*ctx_lse.shape, LANES_LSE))


def _pallas_merge(mesh, xs, n_valid=None, attn=ATTN, lse_rows=None, reached=None):
    """dcp_exchange_merge with each device's static rank, as the jax_op
    builds it per process: one program per rank, dispatched by rank. xs[1]
    holds the LSEs [.., T, R * H]; `lse_rows` / `reached` replace their rows
    form (default: every token reached)."""
    nv = [] if n_valid is None else [jnp.full((LANES, DCP, 1), n_valid, jnp.int32)]
    t = xs[0].shape[2]
    if lse_rows is None:
        lse_rows = _lse_rows(xs[1])
    if reached is None:
        reached = jnp.ones((LANES, DCP, t), jnp.int32)
    xs = [xs[0], lse_rows, reached, *xs[2:]]

    def fn(rank, *xs):
        branches = [
            lambda co, cl, re, q, k, v, cu, dist, *nv, r=r: (
                dcp_merge.dcp_exchange_merge(
                    co,
                    cl,
                    re,
                    q,
                    k,
                    v,
                    cu,
                    dist,
                    rank=r,
                    axis="dcp",
                    attn=attn,
                    n_valid=nv[0] if nv else None,
                    interpret=True,
                )
            )
            for r in range(DCP)
        ]
        return jax.lax.switch(rank, branches, *xs)

    return _run(mesh, [*xs, *nv], fn)


def _new_token_oracle(query, key, value, cu, num_seqs, attn):
    """float64 attention of [T, H, D] queries over their own sequence's new
    tokens up to themselves: (out [T, H, D], lse [T, H]); -inf/0 past the last
    sequence."""
    t = query.shape[0]
    out = np.zeros(query.shape)
    lse = np.full(query.shape[:2], -np.inf)
    for s in range(num_seqs):
        for i in range(cu[s], cu[s + 1]):
            lo = (
                cu[s]
                if attn.sliding_window is None
                else max(cu[s], i - attn.sliding_window + 1)
            )
            keys = key[lo : i + 1, 0] * attn.k_scale
            vals = value[lo : i + 1, 0] * attn.v_scale
            scores = query[i] @ keys.T * attn.sm_scale  # [H, n]
            if attn.soft_cap is not None:
                scores = attn.soft_cap * np.tanh(scores / attn.soft_cap)
            m = scores.max(-1, keepdims=True)
            p = np.exp(scores - m)
            out[i] = (p @ vals) / p.sum(-1, keepdims=True)
            lse[i] = (m + np.log(p.sum(-1, keepdims=True)))[:, 0]
    assert t >= cu[num_seqs]
    return out, lse


def _oracle(xs, n_valid=None, attn=ATTN):
    """float64 merge of the inputs as the kernel sees them: [lanes, dcp, T, H, D]."""
    ctx_out, ctx_lse, query, key, value = (
        np.asarray(x.astype(jnp.float32), np.float64) for x in xs[:5]
    )
    cu, num_seqs = np.asarray(xs[5]), np.asarray(xs[6])
    lanes, ranks, t = ctx_out.shape[:3]
    out = np.zeros((lanes, ranks, t, H, D))
    for lane in range(lanes):
        for d in range(ranks):
            new_out, new_lse = _new_token_oracle(
                query[lane, d],
                key[lane, d],
                value[lane, d],
                cu[lane, d],
                int(num_seqs[lane, d, 2]),
                attn,
            )
            heads = slice(d * H, (d + 1) * H)
            parts = [ctx_out[lane, r, :, heads] for r in range(ranks)] + [new_out]
            lses = [ctx_lse[lane, r, :, heads] for r in range(ranks)] + [new_lse]
            lses = np.stack(lses)  # [R + 1, T, H]
            m = np.max(lses, axis=0)
            m = np.where(np.isfinite(m), m, 0.0)
            w = np.exp(lses - m)  # exp(-inf) = 0
            norm = w.sum(0)
            norm = np.where(norm > 0, norm, 1.0)
            acc = sum(
                np.where(w[i][..., None] > 0, w[i][..., None] * np.nan_to_num(p), 0.0)
                for i, p in enumerate(parts)
            )
            out[lane, d] = acc / norm[..., None]
    if n_valid is not None:
        out[:, :, n_valid:] = 0.0
    return out


def _old_path(xs):
    """The path this replaces, in its dtypes: the NEW_TOKENS_ONLY pass (bf16
    scores and probabilities, bf16 output and LSE), the f32 cache merge
    rounded to bf16 (cp_lse_ag_out_rs), then merge_attn_results."""
    ctx_out, ctx_lse, query, key, value = (
        np.asarray(x.astype(jnp.float32), np.float64) for x in xs[:5]
    )
    cu, num_seqs = np.asarray(xs[5]), np.asarray(xs[6])

    def bf(x):
        return np.asarray(
            jnp.asarray(x, jnp.float32).astype(BF16).astype(jnp.float32), np.float64
        )

    lanes, ranks, t = ctx_out.shape[:3]
    out = np.zeros((lanes, ranks, t, H, D))
    for lane in range(lanes):
        for d in range(ranks):
            new_out, new_lse = np.zeros((t, H, D)), np.full((t, H), -np.inf)
            c = cu[lane, d]
            for s in range(int(num_seqs[lane, d, 2])):
                for i in range(c[s], c[s + 1]):
                    scores = bf(
                        query[lane, d, i]
                        @ key[lane, d, c[s] : i + 1, 0].T
                        * ATTN.sm_scale
                        * ATTN.k_scale
                    )
                    m = scores.max(-1, keepdims=True)
                    p = bf(np.exp(scores - m))
                    total = bf(p.sum(-1, keepdims=True))
                    new_out[i] = bf(
                        p @ value[lane, d, c[s] : i + 1, 0] * ATTN.v_scale / total
                    )
                    new_lse[i] = bf(m + np.log(total))[:, 0]
            heads = slice(d * H, (d + 1) * H)
            lses = np.stack([ctx_lse[lane, r, :, heads] for r in range(ranks)])
            mx = np.where(np.isfinite(lses.max(0)), lses.max(0), 0.0)
            w = np.exp(lses - mx)
            norm = np.where(w.sum(0) > 0, w.sum(0), 1.0)
            ctx = bf(
                sum(
                    np.where(
                        w[r][..., None] > 0,
                        w[r][..., None] * np.nan_to_num(ctx_out[lane, r, :, heads]),
                        0.0,
                    )
                    for r in range(ranks)
                )
                / norm[..., None]
            )
            ctx_l = np.where(w.sum(0) > 0, mx + np.log(norm), -np.inf)
            m = np.maximum(ctx_l, new_lse)
            m = np.where(np.isfinite(m), m, 0.0)
            ea, eb = np.exp(ctx_l - m), np.exp(new_lse - m)
            nrm = np.where(ea + eb > 0, ea + eb, 1.0)
            out[lane, d] = bf(
                (ea[..., None] * ctx + eb[..., None] * new_out) / nrm[..., None]
            )
    return out


def _row_err(got, want):
    """Max |got - want| per (token, head) row over that row's max |want|."""
    scale = np.maximum(np.abs(want).max(-1), 2.0**-100)
    return np.abs(got - want).max(-1) / scale


@pytest.mark.parametrize("t", [64, 128])
def test_exchange_merge_matches_oracle_and_old_path(mesh, t):
    xs = _inputs(t, t)
    got = _pallas_merge(mesh, xs)
    want = _oracle(xs)
    old = _old_path(xs)
    assert np.all(np.isfinite(got))
    # The old path rounds the new-token pass and the cache merge to bf16
    # before merging them; this rounds once, so it is no further from the
    # oracle than the old path is.
    assert _row_err(got, want).max() <= _row_err(old, want).max()
    assert _row_err(got, want).max() <= 2.0**-7


@pytest.mark.parametrize(
    "t,q_lens,n_valid",
    [
        (64, [4], 4),
        (64, [4] * 9, 36),
        (64, [], 0),
        (128, [4] * 17, 68),
        (64, [1, 7, 20, 4, 3], 35),  # a short prefill chunk among decodes
        (128, [128], 128),
    ],
)
def test_exchange_merge_valid_rows(mesh, t, q_lens, n_valid):
    """With the step's token count, the valid rows match the oracle and the
    padding rows are zero: partial 64- and 128-token buckets, sequences of
    mixed lengths, no valid row."""
    xs = _inputs(t, n_valid + t, q_lens)
    got = _pallas_merge(mesh, xs, n_valid)
    want = _oracle(xs, n_valid)
    assert np.all(np.isfinite(got))
    if n_valid:
        assert _row_err(got[:, :, :n_valid], want[:, :, :n_valid]).max() <= 2.0**-7
    np.testing.assert_array_equal(got[:, :, n_valid:], 0.0)


@pytest.mark.parametrize(
    "attn",
    [
        ATTN._replace(sliding_window=3),
        ATTN._replace(soft_cap=1.5),
    ],
)
def test_exchange_merge_window_and_soft_cap(mesh, attn):
    xs = _inputs(64, 5, [6, 4, 30, 4])
    got = _pallas_merge(mesh, xs, 44, attn)
    want = _oracle(xs, 44, attn)
    assert _row_err(got[:, :, :44], want[:, :, :44]).max() <= 2.0**-7
    # Positive control: the plain mask is caught.
    assert _row_err(got[:, :, :44], _oracle(xs, 44)[:, :, :44]).max() > 2.0**-5


def test_exchange_merge_lse_rows_bit_exact(mesh):
    """The merge reads the pass's LSE rows as written: rows of tokens the pass
    did not reach hold garbage (NaN, inf, finite) and count as -inf, and a
    reached non-finite LSE counts as no weight. Bit for bit the merge of the
    same LSEs taken lane 0 with those rows set to -inf."""
    t = 64
    xs = _inputs(t, 11, [4, 7, 20, 4, 3])
    rng = np.random.default_rng(5)
    reached = rng.integers(0, 2, (LANES, DCP, t)).astype(np.int32)
    lse = np.asarray(xs[1].astype(jnp.float32))
    garbage = rng.choice([np.nan, np.inf, -np.inf, 3.0], size=lse.shape)
    raw = np.where(reached[..., None] == 1, lse, garbage)
    raw[0, 2, 5, 3] = np.nan  # a reached row with a non-finite LSE
    raw_rows = np.repeat(raw[..., None], LANES_LSE, -1)
    raw_rows[..., 1:] = 7.0  # only lane 0 is read
    masked = np.where(reached[..., None] == 1, raw, -np.inf)
    masked[0, 2, 5, 3] = -np.inf
    got = _pallas_merge(
        mesh, xs, 35, lse_rows=jnp.asarray(raw_rows, BF16), reached=jnp.asarray(reached)
    )
    want = _pallas_merge(mesh, [xs[0], jnp.asarray(masked, BF16), *xs[2:]], 35)
    assert np.all(np.isfinite(got))
    assert np.array_equal(got.view(np.uint32), want.view(np.uint32))
    # Positive control: the same rows read as reached change the result.
    bad = _pallas_merge(
        mesh,
        [xs[0], jnp.asarray(np.where(np.isfinite(raw), raw, -np.inf), BF16), *xs[2:]],
        35,
    )
    assert not np.array_equal(bad, want)


def test_exchange_merge_rejects_unaligned_rows(mesh):
    """The merge's layout needs a multiple of 128 rows."""
    with pytest.raises(ValueError, match="multiple of 128"):
        _pallas_merge(mesh, _inputs(8, 2, [4, 4]))


def test_exchange_merge_catches_head_order(mesh):
    """Positive control: partials whose head axis is read rank-minor (heads
    [h0 of every rank, h1 of every rank]) instead of rank-major fail the
    oracle."""
    xs = _inputs(64, 1)
    ctx_out = xs[0]
    shape = ctx_out.shape
    swapped = ctx_out.reshape(*shape[:3], H, DCP, D).swapaxes(3, 4).reshape(shape)
    got = _pallas_merge(mesh, [swapped, *xs[1:]])
    assert _row_err(got, _oracle(xs)).max() > 0.1


def test_exchange_merge_catches_cross_sequence_attention(mesh):
    """Positive control: one sequence boundary dropped (tokens of two
    sequences attend each other) fails the oracle."""
    xs = _inputs(64, 2)
    cu = np.asarray(xs[5]).copy()
    cu[..., 3] = cu[..., 4]  # sequences 2 and 3 merged ...
    cu[..., 4:-1] = cu[..., 5:]
    dist = xs[6] - 1
    got = _pallas_merge(mesh, [*xs[:5], jnp.asarray(cu), dist])
    assert _row_err(got, _oracle(xs)).max() > 2.0**-5


def test_gather_heads_matches_xla(mesh):
    t = 64
    rng = np.random.default_rng(7)
    q = jnp.asarray(rng.standard_normal((LANES, DCP, t, H, D)), BF16)

    def pallas(rank, q):
        branches = [
            lambda q, r=r: dcp_merge.dcp_gather_heads(q, r, "dcp", interpret=True)
            for r in range(DCP)
        ]
        return jax.lax.switch(rank, branches, q)

    got = _run(mesh, [q], pallas)
    want = _run(
        mesh, [q], lambda rank, q: jax.lax.all_gather(q, "dcp", axis=1, tiled=True)
    )
    assert np.array_equal(got, want)


@pytest.mark.parametrize("n_valid", [3, 40])
def test_gather_heads_valid_rows(mesh, n_valid):
    """With the step's token count, the valid rows equal XLA's gather."""
    t = 64
    rng = np.random.default_rng(n_valid)
    q = jnp.asarray(rng.standard_normal((LANES, DCP, t, H, D)), BF16)
    nv = jnp.full((LANES, DCP, 1), n_valid, jnp.int32)

    def pallas(rank, q, nv):
        branches = [
            lambda q, nv, r=r: dcp_merge.dcp_gather_heads(
                q, r, "dcp", n_valid=nv, interpret=True
            )
            for r in range(DCP)
        ]
        return jax.lax.switch(rank, branches, q, nv)

    got = _run(mesh, [q, nv], pallas)
    want = _run(
        mesh, [q], lambda rank, q: jax.lax.all_gather(q, "dcp", axis=1, tiled=True)
    )
    assert np.array_equal(got[:, :, :n_valid], want[:, :, :n_valid])


def test_sharded_forms_run_as_jax_op_bodies():
    """The global-form functions the jax_ops wrap, called positionally with
    their annotated signature, on a mesh whose DCP axis has one rank (a
    static rank per process, as the ops build it): shapes, and with no cached
    context the merge is the new-token attention alone."""
    import inspect

    if len(jax.devices()) < 8:
        pytest.skip("needs XLA_FLAGS=--xla_force_host_platform_device_count=8")
    mesh = Mesh(np.array(jax.devices()[:8]).reshape(8, 1), ("lane", "dcp"))
    gather = dcp_merge.sharded_gather_heads(mesh, 0, "dcp", interpret=True)
    merge = dcp_merge.sharded_exchange_merge(mesh, 0, "dcp", ATTN, interpret=True)
    for fn in (gather, merge):
        sig = inspect.signature(fn)
        assert all(p.annotation is jax.Array for p in sig.parameters.values())
        assert sig.return_annotation is jax.Array
    t = 64
    rng = np.random.default_rng(3)
    q = jnp.asarray(rng.standard_normal((t, H, D)), BF16)
    nv = jnp.array([40], jnp.int32)
    got = jax.jit(gather)(q, nv)
    assert got.shape == (t, H, D)
    assert np.array_equal(np.asarray(got)[:40], np.asarray(q)[:40])
    ctx_out = jnp.full((t, H, D), jnp.nan, BF16)
    ctx_lse = _lse_rows(jnp.full((t, H), -jnp.inf, BF16))
    reached = jnp.ones((t,), jnp.int32)
    key = jnp.asarray(rng.standard_normal((t, 1, D)), FP8)
    value = jnp.asarray(rng.standard_normal((t, 1, D)), FP8)
    cu, num_seqs = _seqs(t, [4] * 10)
    dist = jnp.array([num_seqs, num_seqs, num_seqs], jnp.int32)
    out = np.asarray(
        jax.jit(merge)(
            ctx_out, ctx_lse, reached, q, key, value, nv, jnp.asarray(cu), dist
        )
    ).astype(np.float32)
    assert out.shape == (t, H, D)
    want, _ = _new_token_oracle(
        *(np.asarray(x.astype(jnp.float32), np.float64) for x in (q, key, value)),
        cu,
        num_seqs,
        ATTN,
    )
    assert _row_err(out[:40], want[:40]).max() <= 2.0**-7
    np.testing.assert_array_equal(out[40:], 0.0)


@pytest.mark.parametrize(
    "ranks,heads,t", [(8, 2, 64), (8, 2, 128), (4, 1, 128), (2, 4, 32)]
)
def test_compact_lses_takes_each_ranks_heads(ranks, heads, t):
    """`_compact_lses` against NumPy: each rank's [1, T * heads] block of the
    LSE rows' lane 0, -inf where not reached or not finite, for one, two
    (one word) and four (two words) heads per rank."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    rows = t * heads
    rng = np.random.default_rng(ranks * heads + t)
    lse = rng.uniform(-5, 80, (t, ranks * heads)).astype(np.float32)
    lse[rng.random(lse.shape) < 0.1] = np.nan
    reached = rng.integers(0, 2, t).astype(np.int32)
    raw = np.repeat(lse[..., None], LANES_LSE, -1)
    raw[..., 3] = 9.0  # lane 0 is the one read
    raw = jnp.asarray(raw, BF16).reshape(-1, 2, LANES_LSE)

    def kernel(raw_ref, reached_ref, out_ref):
        dcp_merge._compact_lses(raw_ref, reached_ref, out_ref, heads)

    got = pl.pallas_call(
        kernel,
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.VMEM),
            pl.BlockSpec(memory_space=pltpu.SMEM),
        ],
        out_shape=jax.ShapeDtypeStruct((ranks, 1, rows), jnp.float32),
        interpret=pltpu.InterpretParams(),
    )(raw, jnp.asarray(reached))
    want = np.asarray(jnp.asarray(lse, BF16).astype(jnp.float32))
    want = np.where((reached[:, None] == 1) & np.isfinite(want), want, -np.inf)
    want = want.reshape(t, ranks, heads).transpose(1, 0, 2).reshape(ranks, 1, rows)
    np.testing.assert_array_equal(np.asarray(got), want)
