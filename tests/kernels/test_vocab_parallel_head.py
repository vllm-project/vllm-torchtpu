# SPDX-License-Identifier: Apache-2.0
"""Vocabulary-parallel heads give the replicated heads' logits and draft tokens."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels import vocab_parallel_head as vph
from vllm_torchtpu.kernels.logits_head import SLICE_TILE, logits_head
from vllm_torchtpu.kernels.markov_sampling import sample_slot, slot_rows

P = jax.sharding.PartitionSpec
VOCAB, WIDTH, RANK = 129280, 5120, 256
ROWS = P(vph.AXIS, None)


def test_shard_rows_cover_the_vocabulary_in_whole_tiles():
    shard = vph.shard_rows(VOCAB, 8)
    assert shard % SLICE_TILE == 0 and 7 * shard < VOCAB <= 8 * shard
    assert shard == 16640


def _mesh():
    if jax.default_backend() != "tpu" or len(jax.devices()) < 8:
        pytest.skip("needs 8 TPU devices")
    return jax.sharding.Mesh(np.array(jax.devices()[:8]), (vph.AXIS,))


def _slices(full, world, rows=None):
    """Every rank's slice of a [vocab, width] head, each zero-padded to
    ``rows`` rows (the slice rows by default), concatenated."""
    shard = vph.shard_rows(VOCAB, world)
    rows = rows or shard
    padded = jnp.concatenate(
        [full, jnp.zeros((world * shard - VOCAB, full.shape[1]), full.dtype)]
    ).reshape(world, shard, -1)
    return jnp.pad(padded, ((0, 0), (0, rows - shard), (0, 0))).reshape(
        world * rows, -1
    )


@pytest.mark.multichip
@pytest.mark.parametrize("rows", [8, 16])
def test_target_logits_are_the_replicated_logits(rows):
    mesh = _mesh()
    keys = jax.random.split(jax.random.PRNGKey(rows), 2)
    hidden = jax.random.normal(keys[0], (8 * rows, WIDTH)).astype(jnp.bfloat16)
    weight = (jax.random.normal(keys[1], (VOCAB, WIDTH)) * 0.02).astype(jnp.bfloat16)
    want = jax.jit(
        jax.shard_map(
            logits_head,
            mesh=mesh,
            in_specs=(ROWS, P()),
            out_specs=ROWS,
            check_vma=False,
        )
    )(hidden, weight)
    for chunks in (1, 2):
        got = jax.jit(
            jax.shard_map(
                functools.partial(
                    vph.target_logits, world=8, vocab_size=VOCAB, chunks=chunks
                ),
                mesh=mesh,
                in_specs=(ROWS, ROWS),
                out_specs=ROWS,
                check_vma=False,
            )
        )(hidden, _slices(weight, 8))
        np.testing.assert_array_equal(
            np.asarray(got).view(np.uint16), np.asarray(want).view(np.uint16)
        )


def _replicated_samples(hidden, anchors, embed, markov, weight):
    """The served path: slots padded to the Markov kernel's rows."""
    n = anchors.shape[0]
    m = slot_rows(n)
    padded = jnp.pad(hidden.reshape(5, n, WIDTH), ((0, 0), (0, m - n), (0, 0)))
    logits = logits_head(padded.reshape(5 * m, WIDTH), weight)
    prev, tokens = jnp.pad(anchors, (0, m - n)), []
    for slot in range(5):
        prev = sample_slot(embed[prev], markov, logits, slot=slot)
        tokens.append(prev.astype(jnp.int32))
    return jnp.stack(tokens, axis=1)[:n]


def _samples(mesh, hidden, anchors, embed, markov, weight):
    fn = jax.shard_map(
        lambda h, a, e, m, w, r: vph.dspark_samples(
            h, a, e, m, w, r, world=8, vocab_size=VOCAB
        ),
        mesh=mesh,
        in_specs=(ROWS, P(vph.AXIS), P(), ROWS, ROWS, ROWS),
        out_specs=ROWS,
        check_vma=False,
    )
    rank = jnp.arange(8, dtype=jnp.int32)[:, None]
    markov_rows = vph.markov_rows(vph.shard_rows(VOCAB, 8))
    return jax.jit(fn)(
        hidden,
        anchors,
        embed,
        _slices(markov, 8, markov_rows),
        _slices(weight, 8),
        rank,
    )


@pytest.mark.multichip
@pytest.mark.parametrize("n", [2, 4, 8, 16, 32])
def test_dspark_samples_are_the_replicated_tokens(n):
    mesh = _mesh()
    keys = jax.random.split(jax.random.PRNGKey(n), 5)
    hidden = jax.random.normal(keys[0], (8 * 5 * n, WIDTH)).astype(jnp.bfloat16)
    anchors = jax.random.randint(keys[1], (8 * n,), 0, VOCAB, jnp.int32)
    embed = jax.random.normal(keys[2], (VOCAB, RANK)).astype(jnp.bfloat16)
    markov = (jax.random.normal(keys[3], (VOCAB, RANK)) * 0.05).astype(jnp.bfloat16)
    weight = (jax.random.normal(keys[4], (VOCAB, WIDTH)) * 0.02).astype(jnp.bfloat16)
    want = jax.jit(
        jax.shard_map(
            _replicated_samples,
            mesh=mesh,
            in_specs=(ROWS, P(vph.AXIS), P(), P(), P()),
            out_specs=ROWS,
            check_vma=False,
        )
    )(hidden, anchors, embed, markov, weight)
    got = _samples(mesh, hidden, anchors, embed, markov, weight)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


@pytest.mark.multichip
def test_dspark_samples_resolve_ties_and_nans_across_ranks():
    """Zero hidden rows give zero base logits; one Markov dimension then sets
    every token's score: ties and NaNs straddle the rank 0 / rank 1 slices, the
    last token is the only maximum, and padded slice rows must never win."""
    mesh = _mesh()
    n = 8
    shard = vph.shard_rows(VOCAB, 8)
    embed = jnp.zeros((VOCAB, RANK), jnp.bfloat16).at[:, 0].set(1)
    weight = jnp.zeros((VOCAB, WIDTH), jnp.bfloat16)
    hidden = jnp.zeros((8 * 5 * n, WIDTH), jnp.bfloat16)
    anchors = jnp.zeros((8 * n,), jnp.int32)
    cases = {
        shard - 1: jnp.zeros((VOCAB,)).at[shard - 1 : shard + 1].set(10),
        shard: jnp.zeros((VOCAB,)).at[shard + 1].set(jnp.nan).at[shard].set(jnp.nan),
        VOCAB - 1: jnp.full((VOCAB,), -10.0).at[VOCAB - 1].set(-5),
    }
    for expected, scores in cases.items():
        markov = (
            jnp.zeros((VOCAB, RANK), jnp.bfloat16)
            .at[:, 0]
            .set(scores.astype(jnp.bfloat16))
        )
        got = _samples(mesh, hidden, anchors, embed, markov, weight)
        np.testing.assert_array_equal(np.asarray(got), expected)


def _sampled(mesh, hidden, anchors, embed, markov, weight, temperature, state):
    fn = jax.shard_map(
        lambda h, a, e, m, w, r, t, s: vph.dspark_samples(
            h,
            a,
            e,
            m,
            w,
            r,
            world=8,
            vocab_size=VOCAB,
            temperature=t,
            seed=s[0, 0] ^ s[0, 1],
        ),
        mesh=mesh,
        in_specs=(ROWS, P(vph.AXIS), P(), ROWS, ROWS, ROWS, P(vph.AXIS), ROWS),
        out_specs=ROWS,
        check_vma=False,
    )
    markov_rows = vph.markov_rows(vph.shard_rows(VOCAB, 8))
    return jax.jit(fn)(
        hidden,
        anchors,
        embed,
        _slices(markov, 8, markov_rows),
        _slices(weight, 8),
        jnp.arange(8, dtype=jnp.int32)[:, None],
        temperature,
        state,
    )


@pytest.mark.multichip
@pytest.mark.parametrize("n", [8, 32])
def test_sampled_dspark_samples_at_zero_temperature_are_the_greedy_tokens(n):
    mesh = _mesh()
    keys = jax.random.split(jax.random.PRNGKey(n + 1), 5)
    hidden = jax.random.normal(keys[0], (8 * 5 * n, WIDTH)).astype(jnp.bfloat16)
    anchors = jax.random.randint(keys[1], (8 * n,), 0, VOCAB, jnp.int32)
    embed = jax.random.normal(keys[2], (VOCAB, RANK)).astype(jnp.bfloat16)
    markov = (jax.random.normal(keys[3], (VOCAB, RANK)) * 0.05).astype(jnp.bfloat16)
    weight = (jax.random.normal(keys[4], (VOCAB, WIDTH)) * 0.02).astype(jnp.bfloat16)
    want = _samples(mesh, hidden, anchors, embed, markov, weight)
    state = jnp.stack(
        [jnp.arange(8, dtype=jnp.int32) * 7919, jnp.ones(8, jnp.int32)], 1
    )
    got = _sampled(
        mesh,
        hidden,
        anchors,
        embed,
        markov,
        weight,
        jnp.zeros((8 * n,), jnp.float32),
        state,
    )
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


@pytest.mark.multichip
def test_sampled_dspark_samples_follow_the_softmax_across_ranks():
    """Zero hidden rows give zero base logits and one Markov dimension sets
    every token's score: five tokens straddle the rank 0 / rank 1 slices and
    end the vocabulary, the rest score -30. Every slot of every request draws
    from softmax(score / T) at its request's temperature; T = 0 requests take
    the argmax; padded slice rows never come out."""
    mesh = _mesh()
    n, draws = 8, 40
    shard = vph.shard_rows(VOCAB, 8)
    tokens_at = np.array([3, shard - 1, shard, 5 * shard + 17, VOCAB - 1])
    scores = np.array([1.0, 0.5, 0.0, -0.5, 0.25], np.float32)
    full = np.full((VOCAB,), -30.0, np.float32)
    full[tokens_at] = scores
    embed = jnp.zeros((VOCAB, RANK), jnp.bfloat16).at[:, 0].set(1)
    markov = (
        jnp.zeros((VOCAB, RANK), jnp.bfloat16)
        .at[:, 0]
        .set(jnp.asarray(full, jnp.bfloat16))
    )
    weight = jnp.zeros((VOCAB, WIDTH), jnp.bfloat16)
    hidden = jnp.zeros((8 * 5 * n, WIDTH), jnp.bfloat16)
    anchors = jnp.zeros((8 * n,), jnp.int32)
    # Per rank: 4 requests at T = 1, 3 at T = 0.5, 1 greedy.
    per_rank = np.array([1.0] * 4 + [0.5] * 3 + [0.0], np.float32)
    temperature = jnp.asarray(np.tile(per_rank, 8))
    state = jnp.stack(
        [jnp.arange(8, dtype=jnp.int32) * 7919, jnp.zeros(8, jnp.int32)], 1
    )
    got = []
    for step in range(draws):
        got.append(
            np.asarray(
                _sampled(
                    mesh,
                    hidden,
                    anchors,
                    embed,
                    markov,
                    weight,
                    temperature,
                    state.at[:, 1].set(step),
                )
            ).reshape(8, n, 5)
        )
    got = np.stack(got)  # [draws, rank, request, slot]
    assert set(np.unique(got)) <= set(tokens_at.tolist())
    np.testing.assert_array_equal(got[:, :, 7], tokens_at[0])
    for t, requests in ((1.0, slice(0, 4)), (0.5, slice(4, 7))):
        sample = got[:, :, requests].reshape(-1)
        observed = np.array([(sample == c).sum() for c in tokens_at])
        probs = np.exp(scores / t - (scores / t).max())
        expected = probs / probs.sum() * sample.size
        chi2 = float(((observed - expected) ** 2 / expected).sum())
        # 4 degrees of freedom: chi2 < 23 fails a correct sampler ~1e-4 of runs.
        assert chi2 < 23, (t, chi2, observed, expected)


def _target_samples_fn(mesh, vocab):
    return jax.jit(
        jax.shard_map(
            functools.partial(vph.target_samples, world=8, vocab_size=vocab),
            mesh=mesh,
            in_specs=(ROWS, ROWS, P(vph.AXIS), P(vph.AXIS), ROWS, ROWS),
            out_specs=(P(vph.AXIS), ROWS),
            check_vma=False,
        )
    )


RANKS = np.arange(8, dtype=np.int32)[:, None]  # numpy: no device at import


@pytest.mark.multichip
@pytest.mark.parametrize("rows", [8, 32])
def test_target_samples_argmax_is_the_replicated_argmax(rows):
    mesh = _mesh()
    keys = jax.random.split(jax.random.PRNGKey(rows), 2)
    hidden = jax.random.normal(keys[0], (8 * rows, WIDTH)).astype(jnp.bfloat16)
    # Row 1 has only negative logits: the zero logits of the padded slice
    # rows must not win. Row 0 ties every token: the lowest id wins.
    hidden = hidden.at[0].set(0).at[1].set(jnp.abs(hidden[1]))
    weight = (jax.random.normal(keys[1], (VOCAB, WIDTH)) * 0.02).astype(jnp.bfloat16)
    weight = weight - jnp.abs(weight).max()
    logits = jax.jit(
        jax.shard_map(
            logits_head,
            mesh=mesh,
            in_specs=(ROWS, P()),
            out_specs=ROWS,
            check_vma=False,
        )
    )(hidden, weight)
    want = np.asarray(jnp.argmax(logits, axis=-1))
    n = 8 * rows
    # A greedy row takes its argmax even when that token is the excluded one.
    got, _ = _target_samples_fn(mesh, VOCAB)(
        hidden,
        _slices(weight, 8),
        jnp.zeros((n,), jnp.float32),
        jnp.asarray(np.where(np.arange(n) % 2 == 0, want, -1).astype(np.int32)),
        jnp.zeros((8, 2), jnp.int32),
        RANKS,
    )
    np.testing.assert_array_equal(np.asarray(got), want)


@pytest.mark.multichip
def test_target_samples_follow_the_softmax_and_skip_the_excluded_token():
    """A 2000-token vocabulary over 8 slices: the sampled tokens of a row at
    temperature 0.5 match its softmax, and the excluded token never comes out."""
    mesh = _mesh()
    vocab, rows, draws = 2000, 8, 400
    keys = jax.random.split(jax.random.PRNGKey(7), 2)
    hidden = jax.random.normal(keys[0], (8 * rows, WIDTH)).astype(jnp.bfloat16)
    weight = (jax.random.normal(keys[1], (vocab, WIDTH)) * 0.02).astype(jnp.bfloat16)
    full = np.asarray(
        jnp.dot(hidden, weight.T, preferred_element_type=jnp.float32).astype(
            jnp.bfloat16
        ),
        np.float32,
    )
    excluded_token = int(np.argmax(full[0]))
    shard = vph.shard_rows(vocab, 8)
    weight_slices = jnp.concatenate(
        [weight, jnp.zeros((8 * shard - vocab, WIDTH), weight.dtype)]
    )
    temperature = jnp.full((8 * rows,), 0.5, jnp.float32)
    excluded = jnp.full((8 * rows,), -1, jnp.int32).at[0].set(excluded_token)
    fn = _target_samples_fn(mesh, vocab)
    state = jnp.stack(
        [jnp.arange(8, dtype=jnp.int32) * 7919, jnp.zeros(8, jnp.int32)], 1
    )
    counts = np.zeros((2, vocab))
    for _ in range(draws):
        ids, state = fn(hidden, weight_slices, temperature, excluded, state, RANKS)
        ids = np.asarray(ids)
        counts[0, ids[0]] += 1
        counts[1, ids[1]] += 1
    assert counts[0, excluded_token] == 0
    for row, count in enumerate(counts):
        scores = full[row] / 0.5
        if row == 0:
            scores[excluded_token] = -np.inf
        probs = np.exp(scores - scores.max())
        probs /= probs.sum()
        top = np.argsort(-probs)[:6]
        observed = np.append(count[top], draws - count[top].sum())
        expected = np.append(probs[top], 1 - probs[top].sum()) * draws
        chi2 = float(((observed - expected) ** 2 / np.maximum(expected, 1e-9)).sum())
        assert chi2 < 30, (row, chi2, observed, expected)


def test_fp8_rows_round_trip_through_the_exchange_packing():
    x = jax.random.normal(jax.random.PRNGKey(3), (16, WIDTH)).astype(jnp.bfloat16)
    x = x.at[3].set(0)
    params = jnp.arange(32, dtype=jnp.int32).reshape(16, 2) - 5
    q, scale = vph.quantize_rows(x)
    got_q, got_scale, got_params = vph._unpack_fp8_rows(
        vph._pack_fp8_rows(x, params), WIDTH, 2
    )
    np.testing.assert_array_equal(
        np.asarray(got_q).view(np.uint8), np.asarray(q).view(np.uint8)
    )
    np.testing.assert_array_equal(np.asarray(got_scale), np.asarray(scale))
    np.testing.assert_array_equal(np.asarray(got_params), np.asarray(params))
    assert float(scale[3, 0]) == 1.0
    np.testing.assert_allclose(
        np.asarray(q.astype(jnp.float32) * scale),
        np.asarray(x, np.float32),
        rtol=0.07,
        atol=1e-3,
    )


def _fp8_slices(weight, world):
    """Every rank's FP8 slice (zero-padded rows) and its [1, S] scales."""
    q, scale = vph.quantize_rows(_slices(weight, world))
    return q, scale.reshape(world, -1)


@pytest.mark.multichip
def test_fp8_target_logits_are_the_dequantized_product():
    mesh = _mesh()
    rows = 8
    keys = jax.random.split(jax.random.PRNGKey(11), 2)
    hidden = jax.random.normal(keys[0], (8 * rows, WIDTH)).astype(jnp.bfloat16)
    weight = (jax.random.normal(keys[1], (VOCAB, WIDTH)) * 0.02).astype(jnp.bfloat16)
    weight_q, weight_scale = _fp8_slices(weight, 8)
    got = jax.jit(
        jax.shard_map(
            lambda h, w, s: vph.target_logits(
                h, w, world=8, vocab_size=VOCAB, chunks=2, weight_scale=s
            ),
            mesh=mesh,
            in_specs=(ROWS, ROWS, ROWS),
            out_specs=ROWS,
            check_vma=False,
        )
    )(hidden, weight_q, weight_scale)
    rows_q, rows_scale = vph.quantize_rows(hidden)
    want = jnp.dot(
        rows_q.astype(jnp.float32) * rows_scale,
        (weight_q.astype(jnp.float32) * weight_scale.reshape(-1, 1))[:VOCAB].T,
        precision=jax.lax.Precision.HIGHEST,
    )
    # BF16 output rounding plus the FP8 MXU's accumulation: measured max
    # error 0.047 on logits of std ~1.4; a wrong scale or row is off by far more.
    np.testing.assert_allclose(
        np.asarray(got, np.float32), np.asarray(want), rtol=2e-2, atol=0.08
    )


@pytest.mark.multichip
def test_fp8_target_samples_argmax_is_the_fp8_logits_argmax():
    mesh = _mesh()
    rows = 32
    keys = jax.random.split(jax.random.PRNGKey(12), 2)
    hidden = jax.random.normal(keys[0], (8 * rows, WIDTH)).astype(jnp.bfloat16)
    weight = (jax.random.normal(keys[1], (VOCAB, WIDTH)) * 0.02).astype(jnp.bfloat16)
    weight_q, weight_scale = _fp8_slices(weight, 8)
    logits = jax.jit(
        jax.shard_map(
            lambda h, w, s: vph.target_logits(
                h, w, world=8, vocab_size=VOCAB, weight_scale=s
            ),
            mesh=mesh,
            in_specs=(ROWS, ROWS, ROWS),
            out_specs=ROWS,
            check_vma=False,
        )
    )(hidden, weight_q, weight_scale)
    n = 8 * rows
    got, _ = jax.jit(
        jax.shard_map(
            lambda h, w, s, t, e, st, r: vph.target_samples(
                h, w, t, e, st, r, world=8, vocab_size=VOCAB, weight_scale=s
            ),
            mesh=mesh,
            in_specs=(ROWS, ROWS, ROWS, P(vph.AXIS), P(vph.AXIS), ROWS, ROWS),
            out_specs=(P(vph.AXIS), ROWS),
            check_vma=False,
        )
    )(
        hidden,
        weight_q,
        weight_scale,
        jnp.zeros((n,), jnp.float32),
        jnp.full((n,), -1, jnp.int32),
        jnp.zeros((8, 2), jnp.int32),
        RANKS,
    )
    np.testing.assert_array_equal(np.asarray(got), np.asarray(jnp.argmax(logits, -1)))


@pytest.mark.multichip
def test_fp8_dspark_samples_track_the_bf16_draft():
    """FP8 drafts on random weights: most tokens match the BF16 drafts (a
    wrong scale or row order would match ~none)."""
    mesh = _mesh()
    n = 8
    keys = jax.random.split(jax.random.PRNGKey(13), 5)
    hidden = jax.random.normal(keys[0], (8 * 5 * n, WIDTH)).astype(jnp.bfloat16)
    anchors = jax.random.randint(keys[1], (8 * n,), 0, VOCAB, jnp.int32)
    embed = jax.random.normal(keys[2], (VOCAB, RANK)).astype(jnp.bfloat16)
    markov = (jax.random.normal(keys[3], (VOCAB, RANK)) * 0.05).astype(jnp.bfloat16)
    weight = (jax.random.normal(keys[4], (VOCAB, WIDTH)) * 0.02).astype(jnp.bfloat16)
    want = _samples(mesh, hidden, anchors, embed, markov, weight)
    weight_q, weight_scale = _fp8_slices(weight, 8)
    markov_rows = vph.markov_rows(vph.shard_rows(VOCAB, 8))
    got = jax.jit(
        jax.shard_map(
            lambda h, a, e, m, w, s, r: vph.dspark_samples(
                h, a, e, m, w, r, world=8, vocab_size=VOCAB, weight_scale=s
            ),
            mesh=mesh,
            in_specs=(ROWS, P(vph.AXIS), P(), ROWS, ROWS, ROWS, ROWS),
            out_specs=ROWS,
            check_vma=False,
        )
    )(
        hidden,
        anchors,
        embed,
        _slices(markov, 8, markov_rows),
        weight_q,
        weight_scale,
        jnp.arange(8, dtype=jnp.int32)[:, None],
    )
    assert np.mean(np.asarray(got) == np.asarray(want)) > 0.5


def test_heads_take_the_rank_as_an_input():
    """torch_tpu lowers the ops' shard_map with SPMD partitioning, which
    rejects the partition id `axis_index` reads: the rank must be an input."""
    import inspect

    assert "axis_index" not in inspect.getsource(vph)
