# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Temperature sampling in the head: upstream's draws, the head's rule
against its reference (interpret mode), and the draws' distribution."""

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.megakernel.deepseek_v41.kernels import head, sampling

from .helpers import interpret_params, rank_mesh
from .references import sampling as sampling_ref

pytestmark = pytest.mark.cpu_test

BF16, F32, I32 = jnp.bfloat16, jnp.float32, jnp.int32
M = (1 << 32) - 1


# -- upstream's integer draws, in Python integers ----------------------------------


def _rotl(x, s):
    return ((x << s) | (x >> (32 - s))) & M


def _mix(h, k):
    k = (k * 0xCC9E2D51) & M
    k = (_rotl(k, 15) * 0x1B873593) & M
    h = _rotl(h ^ k, 13)
    return (h * 5 + 0xE6546B64) & M


def _murmur3_hash32(seed, pos, offset):
    """``gumbel.py``'s ``murmur3_hash32`` (domain 0)."""
    h = 0
    for word in (seed & M, (seed >> 32) & M, pos & M, offset & M):
        h = _mix(h, word)
    h ^= 16
    h ^= h >> 16
    h = (h * 0x85EBCA6B) & M
    h ^= h >> 13
    h = (h * 0xC2B2AE35) & M
    return h ^ (h >> 16)


def _tl_rand32(seed, offset):
    """Triton's ``tl.rand(seed, offset)`` (Philox 4x32-10), clamped > 0."""
    k0, k1 = seed & M, (seed >> 32) & M
    c0, c1, c2, c3 = offset & M, 0, 0, 0
    for _ in range(10):
        old_c0, old_c2 = c0, c2
        c0 = ((0xCD9E8D57 * old_c2) >> 32) ^ c1 ^ k0
        c2 = ((0xD2511F53 * old_c0) >> 32) ^ c3 ^ k1
        c1, c3 = (0xCD9E8D57 * old_c2) & M, (0xD2511F53 * old_c0) & M
        k0, k1 = (k0 + 0x9E3779B9) & M, (k1 + 0xBB67AE85) & M
    x = c0 - (1 << 32) if c0 >= 1 << 31 else c0
    x = -x - 1 if x < 0 else x
    return max(
        np.float32(x) * np.float32(4.6566127342e-10), np.float32(4.6566127342e-10)
    )


CASES = [
    (0, 0, 0),
    (1, 7, 129279),
    (2**32 - 1, 131072, 5),
    (2**40 + 12345, 2**31 - 1, 99999),
    (-3, 17, 2**20),
    (0xDEADBEEF, 1_048_575, 64000),
]


def _words(seed):
    bits = seed & ((1 << 64) - 1)
    lo, hi = np.uint32(bits & M).view(np.int32), np.uint32(bits >> 32).view(np.int32)
    return lo, hi


@pytest.mark.parametrize("seed,pos,token", CASES)
def test_uniform_is_upstream_murmur3(seed, pos, token):
    lo, hi = _words(seed)
    key = sampling.noise_key(jnp.int32(lo), jnp.int32(hi), jnp.int32(pos))
    got = np.float32(sampling.uniform(key, jnp.int32(token)))
    h = _murmur3_hash32(seed, pos, token)
    want = np.float32(h >> 16) * np.float32(2**-16) + (
        np.float32(h & 0xFFFF) + np.float32(0.5)
    ) * np.float32(2**-32)
    assert got == want


@pytest.mark.parametrize("seed,pos,_", CASES)
def test_acceptance_uniform_is_triton_rand(seed, pos, _):
    lo, hi = _words(seed)
    got = np.float32(sampling.philox_uniform(jnp.int32(lo), jnp.int32(hi), pos))
    assert got == _tl_rand32(seed, pos)


def test_request_lanes():
    lanes = sampling.request_lanes([(0.0, 5), (1.0, 2**33 + 7), (0.7, 3)], 4)
    assert lanes[0].tolist() == [0, 0, 0, 0]
    assert lanes[1, 0] == np.float32(1.0).view(np.int32)
    assert (lanes[1, 1], lanes[1, 2]) == (7, 2)
    assert lanes[2, 0] == np.float32(1 / 0.7).view(np.int32)
    assert lanes[3].tolist() == [0, 0, 0, 0]


# -- the draws' distribution (reference rule, CPU) ----------------------------------


def _chi2(counts, probs, draws, min_expected=20.0):
    """Pearson statistic over bins with expected count >= ``min_expected``
    (the rest pooled) and its degrees of freedom."""
    expected = probs * draws
    big = expected >= min_expected
    obs = np.append(counts[big], counts[~big].sum())
    exp = np.append(expected[big], expected[~big].sum())
    keep = exp > 0
    obs, exp = obs[keep], exp[keep]
    return float(((obs - exp) ** 2 / exp).sum()), int(keep.sum() - 1)


@pytest.mark.parametrize("temperature", [1.0, 0.7])
def test_gumbel_max_draws_follow_softmax(temperature):
    rng = np.random.default_rng(0)
    vocab, draws = 512, 40000
    logits = (rng.standard_normal(vocab) * 2.0).astype(np.float32)
    logits[:4] += 6.0
    inv_t = np.float32(1.0 / temperature)
    keys = sampling.noise_key(
        jnp.int32(1234), jnp.int32(0), jnp.arange(draws, dtype=I32)
    )[:, None]
    ids = jnp.arange(vocab, dtype=I32)[None, :]
    noisy = jnp.asarray(logits)[None, :] * inv_t + sampling.gumbel(keys, ids)
    picks = np.asarray(jnp.argmax(noisy, axis=1))
    counts = np.bincount(picks, minlength=vocab).astype(np.float64)
    scaled = logits.astype(np.float64) * inv_t
    probs = np.exp(scaled - scaled.max())
    probs /= probs.sum()
    stat, dof = _chi2(counts, probs, draws)
    # chi-square upper 1e-4 tail ~ dof + 3.7 sqrt(2 dof) + 8
    assert stat < dof + 3.7 * np.sqrt(2 * dof) + 8, (stat, dof)


def test_residual_draws_exclude_the_draft():
    rng = np.random.default_rng(1)
    vocab, draws = 64, 20000
    logits = rng.standard_normal(vocab).astype(np.float32) * 2.0
    removed = int(np.argmax(logits))
    keys = sampling.noise_key(jnp.int32(9), jnp.int32(0), jnp.arange(draws, dtype=I32))[
        :, None
    ]
    ids = jnp.arange(vocab, dtype=I32)[None, :]
    noisy = jnp.where(
        ids == removed, -jnp.inf, logits[None, :] + sampling.gumbel(keys, ids)
    )
    counts = np.bincount(np.asarray(jnp.argmax(noisy, axis=1)), minlength=vocab)
    assert counts[removed] == 0
    probs = np.exp(logits - logits.max()).astype(np.float64)
    probs[removed] = 0
    probs /= probs.sum()
    stat, dof = _chi2(counts.astype(np.float64), probs, draws)
    assert stat < dof + 3.7 * np.sqrt(2 * dof) + 8, (stat, dof)


# -- the head (interpret mode, 8 ranks) ----------------------------------------------


def _problem(rows, vocab, seed=0):
    rng = np.random.default_rng(seed)
    spec_rows = head.HeadSpec(rows, vocab=vocab).padded_rows
    hidden = np.asarray(
        jnp.asarray(rng.standard_normal((spec_rows, head.HIDDEN)), BF16)
    )
    weight = np.asarray(
        jnp.asarray(rng.standard_normal((vocab, head.HIDDEN)) * 0.02, BF16)
    )
    return hidden, weight


def _run(mesh, rows, vocab, hidden, weight, table=None, mode=0, tests=False):
    sampled = table is not None
    spec = head.HeadSpec(
        rows,
        vocab=vocab,
        tile_rows=256,
        depth=2,
        logits=True,
        sampling=sampled,
        tests=tests,
    )
    f = head.head_call(mesh, spec, interpret=interpret_params())
    args = [jnp.array([1], I32), jnp.asarray(hidden), jnp.asarray(weight)]
    if sampled:
        args += [jnp.asarray(table), jnp.array([mode], I32)]
    ids, logits = f(*args)
    shard = vocab // 8
    full = np.concatenate(list(np.asarray(logits)[:, :, :shard]), axis=1)
    return np.asarray(ids)[:, :rows, 0], full[:rows]


@pytest.mark.parametrize("rows", [6, 18])
def test_head_sampling_matches_reference(rows):
    mesh = rank_mesh()
    vocab = 8 * 600  # tiles 256, 256, 88 per rank
    hidden, weight = _problem(rows, vocab, rows)
    greedy_ids, logits = _run(mesh, rows, vocab, hidden, weight)
    p = head.HeadSpec(rows, vocab=vocab).padded_rows
    # Rows: greedy, T=1, T=0.7, T=1 with an excluded token, ...
    temps = np.array([[0.0, 1.0, 0.7, 1.0, 2.0, 1.0][r % 6] for r in range(rows)])
    inv_t = np.where(temps > 0, 1 / np.maximum(temps, 1e-9), 0).astype(np.float32)
    keys = np.asarray(
        sampling.noise_key(
            jnp.arange(rows, dtype=I32) * 7 + 1, jnp.int32(0), 100 + jnp.arange(rows)
        )
    )
    exclude = np.full(rows, -1, np.int32)
    exclude[3::6] = greedy_ids[0, 3::6]  # remove each such row's argmax
    table = sampling.row_table(
        jnp.asarray(inv_t.view(np.int32)),
        jnp.asarray(keys),
        jnp.asarray(exclude),
        jnp.zeros(rows, F32),
        p,
    )
    # Mode 0 on a sampling head: the greedy tokens, whatever the table says.
    ids0, _ = _run(mesh, rows, vocab, hidden, weight, table, 0)
    assert (ids0 == greedy_ids).all()
    ids1, logits1 = _run(mesh, rows, vocab, hidden, weight, table, 1)
    np.testing.assert_array_equal(logits1, logits)
    want = sampling_ref.reference_sample(logits, np.asarray(table))
    assert (ids1 == want[None]).all(), (ids1[0], want)
    assert (ids1[0, ::6] == greedy_ids[0, ::6]).all()
    assert (ids1[0, 3::6] != greedy_ids[0, 3::6]).all()


def test_head_acceptance_test_rows():
    mesh = rank_mesh()
    rows, vocab = 12, 8 * 600
    hidden, weight = _problem(rows, vocab, 3)
    greedy_ids, logits = _run(mesh, rows, vocab, hidden, weight)
    p = head.HeadSpec(rows, vocab=vocab).padded_rows
    temps = np.array([1.0, 0.7, 1.0, 1.5, 0.0, 1.0] * 2)
    inv_t = np.where(temps > 0, 1 / np.maximum(temps, 1e-9), 0).astype(np.float32)
    scaled = logits.astype(np.float64) * np.where(inv_t > 0, inv_t, 1.0)[:, None]
    probs = np.exp(scaled - scaled.max(1, keepdims=True))
    probs /= probs.sum(1, keepdims=True)
    # Each row tests one of its likelier tokens; u far below p accepts, far
    # above rejects (then the residual sample, never that token).
    draft = np.argsort(-probs, axis=1)[:, 1].astype(np.int32)
    p_d = probs[np.arange(rows), draft]
    accept_u = np.where(np.arange(rows) < 6, p_d / 4, np.minimum(1.0, p_d * 4 + 0.05))
    accept_u = accept_u.astype(np.float32)
    accept_u[5] = 0  # no test: a plain residual sample
    exclude = draft.copy()
    exclude[2] = -1  # an invalid draft: no test, a plain sample
    keys = np.asarray(
        sampling.noise_key(jnp.int32(5), jnp.int32(0), jnp.arange(rows, dtype=I32))
    )
    table = sampling.row_table(
        jnp.asarray(inv_t.view(np.int32)),
        jnp.asarray(keys),
        jnp.asarray(exclude),
        jnp.asarray(accept_u),
        p,
    )
    # Mode 0 on a testing head: the greedy tokens.
    ids0, _ = _run(mesh, rows, vocab, hidden, weight, table, 0, tests=True)
    assert (ids0 == greedy_ids).all()
    ids, _ = _run(mesh, rows, vocab, hidden, weight, table, 1, tests=True)
    want = sampling_ref.reference_sample(logits, np.asarray(table))
    assert (ids == want[None]).all(), (ids[0], want)
    sampled_tested = (inv_t > 0) & (accept_u > 0) & (exclude >= 0)
    accepted = sampled_tested & (np.arange(rows) < 6)
    assert (ids[0][accepted] == draft[accepted]).all()
    rejected = sampled_tested & (np.arange(rows) >= 6)
    assert (ids[0][rejected] != draft[rejected]).all()
    # The greedy row keeps its argmax.
    assert ids[0, 4] == np.argmax(logits[4])
