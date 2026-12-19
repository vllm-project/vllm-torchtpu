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
"""Tests for the pure-JAX FlashNucleus sampling kernel.

Most tests give the kernel an LM head whose logits are known exactly (one-hot
hidden states selecting columns of the weight), draw many samples of one row
and compare them with a float64 reference.
"""

import dataclasses
import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.stats
import torch

from tests.kernels.flash_nucleus_reference import (
    GREEDY_TEMPERATURE,
    LANE_WIDTH,
    Reference,
    certificate_mass,
    dropped_bound,
    reference,
)
from vllm_torchtpu.kernels.flash_nucleus import (
    FlashNucleusConfig,
    Sample,
    SamplingParams,
    common,
    flash_nucleus_sample,
    num_candidates,
    sampler,
)

FP32 = FlashNucleusConfig(weight_transposed=False, logit_dtype=jnp.float32)

# Not a multiple of the lane width, and wide enough that lanes drop tokens.
VOCAB = 700
NUM_TOKENS = 663
# Padding columns carry a logit that would win every draw if it were sampled.
PADDING_LOGIT = 50.0
FLOOR_LOGIT = -40.0
DRAWS = 4096
# Below this probability a token is not expected to show up in the draws.
NEGLIGIBLE_PROB = 1e-9
# Chi-square p-value below which a distribution test fails. Seeds are fixed,
# so this is the chance that a correct kernel fails for a given seed.
MIN_P_VALUE = 1e-4

# Six tokens of one lane: two more than the kernel keeps per lane.
ONE_LANE = 3 + LANE_WIDTH * np.arange(6)


def peaked(tops: dict[int, float], *, floor: float = FLOOR_LOGIT) -> np.ndarray:
    """``NUM_TOKENS`` logits equal to ``floor`` except for ``tops``."""
    logits = np.full(NUM_TOKENS, floor, dtype=np.float32)
    logits[list(tops)] = list(tops.values())
    return logits


def half_mass_floor(tops: dict[int, float]) -> float:
    """Floor logit at which the non-top tokens hold half the mass at T = 1."""
    return float(np.log(np.exp(list(tops.values())).sum() / (NUM_TOKENS - len(tops))))


SPREAD = {7: 3.0, 150: 2.5, 299: 2.0, 420: 1.5, 421: 1.0, 135: 0.5}
TIED = {7: 3.0, 150: 2.0, 299: 2.0, 420: 2.0, 421: 1.0}
OVERFLOW = dict(zip(ONE_LANE, [3.0, 2.5, 2.0, 1.5, 1.0, 0.5]))
# Logits and probabilities that differ only in their low mantissa bits.
OVERFLOW_CLOSE = dict(zip(ONE_LANE, 8.0 - 0.0005 * np.arange(6)))
OVERFLOW_TIED = dict(zip(ONE_LANE, [8.0] * 6))
SMALL_VOCAB = np.append(np.linspace(0.0, 2.5, 11), 2.5).astype(np.float32)


class Case(NamedTuple):
    """One row of logits and its sampling parameters, drawn ``draws`` times."""

    logits: np.ndarray
    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0
    config: FlashNucleusConfig = FP32
    certified: bool = True
    draws: int = DRAWS

    def reference(self) -> Reference:
        return reference(
            self.logits, np.float32(self.temperature), self.top_k, self.top_p
        )


CASES = {
    "top_k": Case(peaked(SPREAD), top_k=4),
    "top_p": Case(peaked(SPREAD), temperature=0.7, top_p=0.8),
    "top_k_then_top_p_renormalized": Case(
        peaked(SPREAD, floor=half_mass_floor(SPREAD)), top_k=4, top_p=0.8
    ),
    "ties_at_kth_logit": Case(peaked(TIED), top_k=2),
    "ties_at_top_p_cutoff": Case(peaked(TIED), top_p=0.6),
    "top_k_equal_to_vocab_is_disabled": Case(
        peaked(SPREAD), temperature=0.7, top_k=NUM_TOKENS, top_p=0.8
    ),
    "top_k_above_vocab_is_disabled": Case(
        peaked(SPREAD), temperature=0.7, top_k=NUM_TOKENS + 10, top_p=0.8
    ),
    "negative_top_k_is_disabled": Case(
        peaked(SPREAD), temperature=0.7, top_k=-1, top_p=0.8
    ),
    "all_logits_negative": Case(
        peaked({7: -1.0, 150: -1.5, 299: -2.0, 420: -2.5}), top_k=3
    ),
    "full_lane_top_k": Case(peaked(dict(list(OVERFLOW.items())[:4])), top_k=4),
    "lane_overflow_top_k": Case(peaked(OVERFLOW_CLOSE), top_k=5, certified=False),
    "lane_overflow_top_p": Case(peaked(OVERFLOW_CLOSE), top_p=0.8, certified=False),
    "lane_overflow_top_k_then_top_p_renormalized": Case(
        peaked(OVERFLOW, floor=half_mass_floor(OVERFLOW)),
        top_k=5,
        top_p=0.8,
        certified=False,
    ),
    "lane_overflow_ties_at_kth_logit": Case(
        peaked(OVERFLOW_TIED), top_k=3, certified=False
    ),
    "flat_top_p": Case(
        -0.001 * np.arange(NUM_TOKENS, dtype=np.float32),
        top_p=0.9,
        certified=False,
        draws=4 * DRAWS,
    ),
    "temperature_fallback": Case(SMALL_VOCAB, temperature=1.3, certified=False),
    "greedy_lowest_id_wins_ties": Case(
        peaked({420: 3.0, 150: 3.0, 7: 2.0}), temperature=0.0
    ),
    "greedy_at_temperature_threshold": Case(
        peaked(SPREAD), temperature=GREEDY_TEMPERATURE
    ),
    "greedy_lane_overflow_ties": Case(peaked(OVERFLOW_TIED), temperature=0.0),
}
for _temperature in (0.01, 2e-5):
    for _name in (
        "ties_at_kth_logit",
        "lane_overflow_ties_at_kth_logit",
        "temperature_fallback",
    ):
        CASES[f"{_name}_T={_temperature}"] = CASES[_name]._replace(
            temperature=_temperature
        )


@functools.cache
def kernel(config: FlashNucleusConfig):
    return jax.jit(functools.partial(flash_nucleus_sample, config=config))


def sampling_params(
    rng: np.random.Generator, batch: int, temperature, top_k, top_p, need_rank
) -> SamplingParams:
    def per_row(value, dtype) -> np.ndarray:
        return np.broadcast_to(np.asarray(value, dtype=dtype), (batch,))

    return SamplingParams(
        temperatures=per_row(temperature, np.float32),
        top_k=per_row(top_k, np.int32),
        top_p=per_row(top_p, np.float32),
        seed0=rng.integers(0, 2**32, batch, dtype=np.uint32),
        seed1=rng.integers(0, 2**32, batch, dtype=np.uint32),
        need_rank=per_row(need_rank, np.bool_),
    )


def exact_head(logits: np.ndarray, row_of: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(x, weight)`` whose row ``b`` has real-token logits ``logits[row_of[b]]``.

    The weight is padded to ``VOCAB`` rows with ``PADDING_LOGIT``.
    """
    num_rows, num_tokens = logits.shape
    padding = np.full((VOCAB - num_tokens, num_rows), PADDING_LOGIT, dtype=np.float32)
    weight = np.concatenate([logits.T.astype(np.float32), padding])
    return np.eye(num_rows, dtype=np.float32)[row_of], weight


def run_kernel(
    x, weight, params, config, *, num_tokens, u_cand=None, vocab_start=0, seed=0
) -> Sample:
    if u_cand is None:
        u_cand = uniforms(seed, len(x), config)
    shard_vocab = weight.shape[1] if config.weight_transposed else weight.shape[0]
    sample = kernel(config)(
        x,
        weight,
        params,
        u_cand,
        np.int32(vocab_start),
        np.int32(shard_vocab - num_tokens),
    )
    return Sample(*(np.asarray(field) for field in sample))


def uniforms(seed: int, batch: int, config: FlashNucleusConfig) -> np.ndarray:
    width = num_candidates(config.k_lane)
    return np.random.default_rng(seed).random((batch, width), dtype=np.float32)


def enumerating_uniforms(seed: int, batch: int, config: FlashNucleusConfig):
    """Uniforms whose row ``j`` makes the ``j``-th largest candidate win if kept.

    Covers every candidate position, so the single pass shows its whole
    support. The remaining rows are random.
    """
    u_cand = uniforms(seed, batch, config)
    width = u_cand.shape[1]
    u_cand[:width] = 0.0
    u_cand[np.arange(width), np.arange(width)] = np.nextafter(
        np.float32(1.0), np.float32(0.0)
    )
    return u_cand


def draw(case: Case, *, seed=0, need_rank=True, enumerate_candidates=False, **kwargs):
    """Samples ``case.draws`` rows that all hold the case's logits."""
    x, weight = exact_head(case.logits[None, :], np.zeros(case.draws, dtype=np.int64))
    rng = np.random.default_rng(seed)
    params = sampling_params(
        rng, case.draws, case.temperature, case.top_k, case.top_p, need_rank
    )
    if enumerate_candidates:
        kwargs["u_cand"] = enumerating_uniforms(seed, case.draws, case.config)
    return run_kernel(
        x,
        weight,
        params,
        case.config,
        num_tokens=case.logits.size,
        seed=seed,
        **kwargs,
    )


def assert_log_probs_and_ranks(sample: Sample, ref: Reference, tokens: np.ndarray):
    np.testing.assert_allclose(
        sample.log_probs, ref.log_probs[tokens], rtol=2e-6, atol=2e-5
    )
    assert (sample.log_probs <= 0.0).all()
    np.testing.assert_array_equal(sample.ranks, ref.ranks[tokens])


def assert_sampled_set(tokens: np.ndarray, ref: Reference):
    """The tokens drawn are the reference support, up to negligible tokens."""
    sampled = set(tokens.tolist())
    assert sampled <= set(np.flatnonzero(ref.support).tolist())
    assert sampled >= set(np.flatnonzero(ref.probs > NEGLIGIBLE_PROB).tolist())


def assert_distribution(tokens: np.ndarray, ref: Reference):
    """Chi-square test of the token counts against the reference probabilities."""
    likely = ref.probs > NEGLIGIBLE_PROB
    assert likely[tokens].all()
    if likely.sum() == 1:
        return
    counts = np.bincount(tokens, minlength=ref.probs.size)[likely]
    expected = ref.probs[likely] / ref.probs[likely].sum() * tokens.size
    assert scipy.stats.chisquare(counts, expected).pvalue > MIN_P_VALUE


@pytest.mark.parametrize("name", CASES)
def test_sampled_set_log_probs_and_ranks_equal_reference(name):
    case = CASES[name]
    ref = case.reference()

    sample = draw(case, enumerate_candidates=True)

    assert_sampled_set(sample.tokens, ref)
    assert_log_probs_and_ranks(sample, ref, sample.tokens)
    np.testing.assert_array_equal(sample.certified, case.certified)


@pytest.mark.parametrize("name", CASES)
def test_token_frequencies_follow_reference_distribution(name):
    case = CASES[name]

    sample = draw(case, seed=1)

    assert_distribution(sample.tokens, case.reference())


@pytest.mark.parametrize(
    "name",
    [
        "top_k",
        "greedy_lowest_id_wins_ties",
        "temperature_fallback",
        "lane_overflow_top_k",
    ],
)
def test_tokens_are_offset_by_vocab_start(name):
    case = CASES[name]

    sample = draw(case, vocab_start=1000)

    assert_sampled_set(sample.tokens - 1000, case.reference())


def test_top_p_prefix_whose_float32_mass_equals_top_p_is_enough():
    """The nucleus ends at the first prefix with mass >= top_p, not > top_p.

    Two tokens with weights ``1`` and ``1 - 2**-23`` have float32 probabilities
    ``1 / s`` and ``(1 - 2**-23) / s``; ``top_p`` is set to the first one.
    """
    if jax.default_backend() != "cpu":
        pytest.skip("needs correctly rounded float32 exp and division")
    second_weight = np.float32(1.0 - 2.0**-23)
    assert float(jnp.exp(jnp.float32(-(2.0**-23)))) == second_weight
    top_p = np.float32(1.0) / (np.float32(1.0) + second_weight)
    case = Case(peaked({7: 0.0, 150: -(2.0**-23)}), top_p=float(top_p))

    sample = draw(case, enumerate_candidates=True)

    assert sample.certified.all()
    assert set(sample.tokens.tolist()) == {7}


@pytest.mark.parametrize("margins_below, certified", [(0.5, False), (2.0, True)])
def test_top_p_is_certified_only_with_a_margin_of_candidate_mass(
    margins_below, certified
):
    """float32 sums may overstate the candidate mass, so reaching ``top_p``
    exactly is not enough to certify."""
    logits = peaked(OVERFLOW)
    _, mass = certificate_mass(logits, 1.0, FP32.k_lane)
    case = Case(logits, top_p=mass - margins_below * sampler.CERT_PROB_MARGIN)

    sample = draw(case, enumerate_candidates=True)

    np.testing.assert_array_equal(sample.certified, certified)
    assert_sampled_set(sample.tokens, case.reference())


@pytest.mark.parametrize("shard_vocab", [100, 4 * LANE_WIDTH])
def test_shard_with_at_most_k_lane_tokens_per_lane_drops_nothing(shard_vocab):
    num_tokens = shard_vocab - 10
    logits = np.linspace(-3.0, 3.0, num_tokens, dtype=np.float32)
    weight = np.full((shard_vocab, 1), PADDING_LOGIT, dtype=np.float32)
    weight[:num_tokens, 0] = logits
    x = np.ones((DRAWS, 1), dtype=np.float32)
    params = sampling_params(np.random.default_rng(0), DRAWS, 0.7, 20, 0.9, True)
    ref = reference(logits, np.float32(0.7), 20, 0.9)

    sample = run_kernel(x, weight, params, FP32, num_tokens=num_tokens)

    assert sample.certified.all()
    assert_sampled_set(sample.tokens, ref)
    assert_log_probs_and_ranks(sample, ref, sample.tokens)


def test_fallback_top_k_treats_negative_zero_as_tied_with_zero():
    """A scale that underflows small negative logits yields ``-0.0`` logits."""
    config = dataclasses.replace(FP32, scale=1e-30)
    raw = peaked(dict(zip(ONE_LANE, [1.0, 0.0, -1e-20, 0.0, -1e-20, 0.0])), floor=-1.0)
    x, weight = exact_head(raw[None, :], np.zeros(DRAWS, dtype=np.int64))
    logits = np.asarray(common.project_logits(x[:1], weight, config))[0, :NUM_TOKENS]
    is_negative_zero = (logits == 0.0) & np.signbit(logits)
    assert ONE_LANE[is_negative_zero[ONE_LANE]].tolist() == [259, 515]
    assert (logits[ONE_LANE[1:]] == 0.0).all()
    params = sampling_params(np.random.default_rng(0), DRAWS, 1.0, 2, 1.0, True)

    sample = run_kernel(x, weight, params, config, num_tokens=NUM_TOKENS)

    assert not sample.certified.any()
    assert set(sample.tokens.tolist()) == set(ONE_LANE.tolist())


def test_rank_only_fallback_keeps_token_and_log_prob():
    """A greedy token tied with the dropped bound needs the fallback for its
    rank; the fallback must not resample it."""
    case = CASES["greedy_lane_overflow_ties"]
    ref = case.reference()

    without_rank = draw(case, need_rank=False)
    with_rank = draw(case, need_rank=True)

    bound = dropped_bound(case.logits, FP32.k_lane)
    assert (case.logits[with_rank.tokens] <= bound).all()
    assert with_rank.certified.all()
    np.testing.assert_array_equal(with_rank.tokens, without_rank.tokens)
    np.testing.assert_array_equal(with_rank.log_probs, without_rank.log_probs)
    assert_log_probs_and_ranks(with_rank, ref, with_rank.tokens)


NUM_FUZZ_ROWS = 256
HIDDEN = 32


def lane_heavy_row(rng: np.random.Generator) -> np.ndarray:
    logits = rng.normal(-5.0, 1.0, NUM_TOKENS)
    lane = np.arange(rng.integers(LANE_WIDTH), NUM_TOKENS, LANE_WIDTH)
    logits[lane] = rng.choice([8.0, 8.0, 7.5, 9.0], lane.size)
    return logits


ROW_KINDS = (
    lambda rng: rng.normal(0.0, 3.0, NUM_TOKENS),
    lambda rng: rng.normal(0.0, 0.05, NUM_TOKENS),
    lambda rng: np.round(rng.normal(0.0, 2.0, NUM_TOKENS) * 2.0) / 2.0,
    lane_heavy_row,
)


def structured_head(rng: np.random.Generator, dtype) -> tuple[np.ndarray, np.ndarray]:
    """Rows that are peaked, flat, full of ties, or concentrated in one lane."""
    logits = np.stack(
        [ROW_KINDS[row % len(ROW_KINDS)](rng) for row in range(NUM_FUZZ_ROWS)]
    )
    return exact_head(logits.astype(dtype), np.arange(NUM_FUZZ_ROWS))


def random_head(rng: np.random.Generator, x_dtype, weight_dtype):
    """Dense random hidden states and weights; half of the rows are flat."""
    x = rng.normal(0.0, 1.0, (NUM_FUZZ_ROWS, HIDDEN))
    x[::2] *= 0.02
    weight = rng.normal(0.0, 1.0, (VOCAB, HIDDEN))
    weight[NUM_TOKENS:] = PADDING_LOGIT
    return jnp.asarray(x, dtype=x_dtype), jnp.asarray(weight, dtype=weight_dtype)


BF16 = dataclasses.replace(FP32, logit_dtype=jnp.bfloat16)
HEADS = {
    "structured_fp32": (FP32, lambda rng: structured_head(rng, np.float32)),
    "structured_k_lane_2": (
        dataclasses.replace(FP32, k_lane=2),
        lambda rng: structured_head(rng, np.float32),
    ),
    "bf16": (BF16, lambda rng: random_head(rng, jnp.bfloat16, jnp.bfloat16)),
    "fp32": (FP32, lambda rng: random_head(rng, jnp.float32, jnp.float32)),
    "bf16_hidden_fp32_weight": (
        FP32,
        lambda rng: random_head(rng, jnp.bfloat16, jnp.float32),
    ),
    "bf16_soft_cap_and_scale": (
        dataclasses.replace(BF16, soft_cap=3.3, scale=1.7),
        lambda rng: random_head(rng, jnp.bfloat16, jnp.bfloat16),
    ),
}


def expected_certified(logits, temperature, top_k, top_p, config) -> bool | None:
    """Whether the single pass can sample the row exactly; None if borderline."""
    if temperature <= GREEDY_TEMPERATURE:
        return True
    count, mass = certificate_mass(logits, temperature, config.k_lane)
    if 0 < top_k < logits.size:
        return count >= top_k
    if top_p < 1.0:
        return None if top_p <= mass < top_p + 2e-5 else mass >= top_p
    return False


@pytest.mark.parametrize("name", HEADS)
def test_every_route_matches_reference_on_mixed_batches(name):
    """One draw per row over random heads and parameters: the token is in the
    reference support, log-prob and requested rank are exact, padding is never
    sampled, and a row is certified exactly when the tokens above the dropped
    bound suffice."""
    config, make_head = HEADS[name]
    rng = np.random.default_rng(0)
    x, weight = make_head(rng)
    params = sampling_params(
        rng,
        NUM_FUZZ_ROWS,
        rng.choice([0.0, GREEDY_TEMPERATURE, 2e-5, 0.01, 0.7, 1.3], NUM_FUZZ_ROWS),
        rng.choice([-1, 0, 1, 5, 50, 600, NUM_TOKENS, VOCAB, 5000], NUM_FUZZ_ROWS),
        rng.choice([1.0, 0.99, 0.9, 0.5], NUM_FUZZ_ROWS),
        rng.random(NUM_FUZZ_ROWS) < 0.5,
    )
    logits = np.asarray(common.project_logits(x, weight, config))[:, :NUM_TOKENS]

    sample = run_kernel(x, weight, params, config, num_tokens=NUM_TOKENS)

    assert (sample.tokens < NUM_TOKENS).all()
    certified_rows = 0
    for row in range(NUM_FUZZ_ROWS):
        temperature, top_k, top_p = (
            params.temperatures[row],
            int(params.top_k[row]),
            float(params.top_p[row]),
        )
        ref = reference(logits[row], temperature, top_k, top_p)
        token = sample.tokens[row]
        assert ref.support[token], row
        np.testing.assert_allclose(
            sample.log_probs[row], ref.log_probs[token], rtol=2e-6, atol=2e-5
        )
        assert sample.log_probs[row] <= 0.0
        if params.need_rank[row]:
            assert sample.ranks[row] == ref.ranks[token], row
        expected = expected_certified(logits[row], temperature, top_k, top_p, config)
        if expected is not None:
            assert sample.certified[row] == expected, row
        certified_rows += int(sample.certified[row])
    assert NUM_FUZZ_ROWS // 4 < certified_rows < NUM_FUZZ_ROWS


def test_fallback_rows_scattered_in_batch_leave_other_rows_untouched():
    """Uncertified rows spread over several chunks get their own exact results;
    certified rows keep what the single pass produced."""
    rows = np.arange(NUM_FUZZ_ROWS)
    needs_fallback = rows % 7 == 3

    def row_logits(row: int, overflow: bool) -> np.ndarray:
        if not overflow:
            return peaked({row: 3.0, row + 128: 2.5, row + 300: 2.0})
        # A lane and a logit order that differ from row to row.
        lane = ONE_LANE - 3 + row % 23
        return peaked(dict(zip(lane, np.roll(list(OVERFLOW.values()), row // 23))))

    # Only the single pass reads u_cand: these make its placeholder the largest
    # candidate of every row in one run and the second largest in the other.
    u_cand = np.zeros((2, NUM_FUZZ_ROWS, num_candidates(FP32.k_lane)), dtype=np.float32)
    u_cand[0, :, 0] = u_cand[1, :, 1] = np.nextafter(np.float32(1.0), np.float32(0.0))

    def run(
        overflow: np.ndarray, u: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, Sample]:
        logits = np.stack([row_logits(row, overflow[row]) for row in rows])
        top_k = np.where(overflow, 5, 2)
        x, weight = exact_head(logits, rows)
        params = sampling_params(
            np.random.default_rng(0), NUM_FUZZ_ROWS, 1.0, top_k, 1.0, True
        )
        sample = run_kernel(x, weight, params, FP32, num_tokens=NUM_TOKENS, u_cand=u)
        return logits, top_k, sample

    logits, top_k, mixed = run(needs_fallback, u_cand[0])
    _, _, other = run(needs_fallback, u_cand[1])
    _, _, all_certified = run(np.zeros_like(needs_fallback), u_cand[0])

    np.testing.assert_array_equal(mixed.certified, ~needs_fallback)
    assert all_certified.certified.all()
    for row in rows:
        ref = reference(logits[row], 1.0, top_k[row], 1.0)
        token = mixed.tokens[row]
        assert ref.support[token], row
        assert mixed.ranks[row] == ref.ranks[token], row
        np.testing.assert_allclose(
            mixed.log_probs[row], ref.log_probs[token], rtol=2e-6, atol=2e-5
        )
    for field in ("tokens", "log_probs", "ranks"):
        np.testing.assert_array_equal(
            getattr(mixed, field)[~needs_fallback],
            getattr(all_certified, field)[~needs_fallback],
        )
        np.testing.assert_array_equal(
            getattr(other, field)[needs_fallback],
            getattr(mixed, field)[needs_fallback],
        )


@pytest.mark.parametrize("batch", [1, 5, 13])
def test_fallback_handles_batches_that_do_not_fill_its_chunks(batch):
    """A batch smaller than a fallback chunk, or not a multiple of one, gets an
    exact result for each of its uncertified rows, not the single pass's
    placeholder."""
    rows = np.arange(batch)
    # More top-k tokens in one lane than a lane keeps, so no row certifies. The
    # lane and the logit order differ from row to row.
    logits = np.stack(
        [
            peaked(dict(zip(ONE_LANE - 3 + row, np.roll(list(OVERFLOW.values()), row))))
            for row in rows
        ]
    )
    x, weight = exact_head(logits, rows)
    params = sampling_params(np.random.default_rng(0), batch, 1.0, 5, 1.0, True)
    # Only the single pass reads u_cand: these make its placeholder the largest
    # candidate of every row in one run and the second largest in the other.
    u_cand = np.zeros((2, batch, num_candidates(FP32.k_lane)), dtype=np.float32)
    u_cand[0, :, 0] = u_cand[1, :, 1] = np.nextafter(np.float32(1.0), np.float32(0.0))

    sample, other = (
        run_kernel(x, weight, params, FP32, num_tokens=NUM_TOKENS, u_cand=u)
        for u in u_cand
    )

    assert sample.tokens.shape == (batch,)
    assert not sample.certified.any()
    for row in rows:
        ref = reference(logits[row], 1.0, 5, 1.0)
        token = sample.tokens[row]
        assert ref.support[token], row
        assert sample.ranks[row] == ref.ranks[token], row
        np.testing.assert_allclose(
            sample.log_probs[row], ref.log_probs[token], rtol=2e-6, atol=2e-5
        )
    np.testing.assert_array_equal(other.tokens, sample.tokens)
    np.testing.assert_array_equal(other.log_probs, sample.log_probs)


def test_weight_transposed_gives_identical_samples():
    config, make_head = HEADS["structured_fp32"]
    x, weight = make_head(np.random.default_rng(0))
    top_k = np.resize([0, 5, 0, 0], NUM_FUZZ_ROWS)
    top_p = np.resize([1.0, 1.0, 0.9], NUM_FUZZ_ROWS)
    params = sampling_params(
        np.random.default_rng(1), NUM_FUZZ_ROWS, 0.7, top_k, top_p, True
    )
    transposed = dataclasses.replace(config, weight_transposed=True)

    expected = run_kernel(x, weight, params, config, num_tokens=NUM_TOKENS)
    actual = run_kernel(x, weight.T, params, transposed, num_tokens=NUM_TOKENS)

    for field in Sample._fields:
        np.testing.assert_array_equal(getattr(actual, field), getattr(expected, field))


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float32])
def test_project_logits_is_the_matmul_rounded_to_logit_dtype(dtype):
    x, weight = random_head(np.random.default_rng(0), dtype, dtype)
    config = dataclasses.replace(FP32, logit_dtype=dtype)
    exact = np.asarray(x, dtype=np.float64) @ np.asarray(weight, dtype=np.float64).T

    logits = common.project_logits(x, weight, config)

    relative_ulp = float(jnp.finfo(dtype).eps)
    np.testing.assert_allclose(
        logits[:, :NUM_TOKENS], exact[:, :NUM_TOKENS], rtol=relative_ulp, atol=2e-5
    )
    np.testing.assert_array_equal(logits, logits.astype(dtype).astype(jnp.float32))


RAW_LOGITS = np.random.default_rng(0).normal(0.0, 20.0, 8192).astype(np.float32)


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float32])
@pytest.mark.parametrize(
    "soft_cap, scale", [(30.3, 1.7), (30.0, 0.9), (30.3, 1.0), (None, 1.7)]
)
def test_postprocess_logits_rounds_like_the_compiled_logits_processor(
    dtype, soft_cap, scale
):
    """Compiled for TPU, ``z / cap; tanh; * cap; * scale`` in the logits dtype
    multiplies by the rounded reciprocal of the cap, then by one rounded
    ``cap * scale`` constant; every constant and intermediate is rounded."""

    def rounded(value) -> np.ndarray:
        return np.asarray(value, dtype=np.float32).astype(dtype).astype(np.float32)

    expected = rounded(RAW_LOGITS)
    gain = rounded(scale)
    if soft_cap is not None:
        cap = float(rounded(soft_cap))
        expected = rounded(expected * rounded(1.0 / cap))
        expected = rounded(np.tanh(expected))
        gain = rounded(cap * float(gain))
    if gain != 1.0:
        expected = rounded(expected * gain)
    config = dataclasses.replace(
        FP32, logit_dtype=dtype, soft_cap=soft_cap, scale=scale
    )

    actual = np.asarray(common.postprocess_logits(jnp.asarray(RAW_LOGITS), config))

    if dtype == jnp.bfloat16:
        np.testing.assert_array_equal(actual, expected)
    else:
        # float32 tanh differs between XLA and numpy in the last bits.
        np.testing.assert_allclose(actual, expected, rtol=1e-6)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("soft_cap, scale", [(32.0, 1.0), (32.0, 0.5), (None, 1.7)])
def test_postprocess_logits_matches_torch_logits_processor_ops(dtype, soft_cap, scale):
    """vLLM's LogitsProcessor ops in eager torch, for constants where eager and
    compiled rounding agree: a power-of-two cap and scale, or a lone scale
    already rounded to the logits dtype. vLLM multiplies by the Python float;
    the test rounds the scale first because 1.7 is not a bfloat16 value."""
    expected = torch.from_numpy(RAW_LOGITS).to(dtype)
    if soft_cap is not None:
        expected = expected / soft_cap
        expected = torch.tanh(expected)
        expected = expected * soft_cap
    if scale != 1.0:
        expected = expected * torch.tensor(scale, dtype=dtype)
    config = dataclasses.replace(
        FP32,
        logit_dtype=jnp.bfloat16 if dtype == torch.bfloat16 else jnp.float32,
        soft_cap=soft_cap,
        scale=scale,
    )

    actual = np.asarray(common.postprocess_logits(jnp.asarray(RAW_LOGITS), config))

    if dtype == torch.bfloat16:
        np.testing.assert_array_equal(actual, expected.float().numpy())
    else:
        np.testing.assert_allclose(actual, expected.numpy(), rtol=1e-6)


def test_round_to_dtype_equals_bfloat16_cast_round_trip():
    # No subnormals: a TPU flushes them to zero.
    edge_values = [0.0, -0.0, 1.0, np.inf, -np.inf, np.nan, 3.4e38, -3.4e38]
    # Halfway between two bfloat16 values, and just beside the midpoint.
    edge_values += [1.0 + 2.0**-8, 1.0 + 3 * 2.0**-8, 1.0 + 2.0**-8 + 2.0**-23]
    random_values = np.random.default_rng(0).normal(0.0, 100.0, 4096)
    values = np.concatenate([edge_values, random_values]).astype(np.float32)
    expected = torch.from_numpy(values).to(torch.bfloat16).float().numpy()

    actual = np.asarray(common.round_to_dtype(jnp.asarray(values), jnp.bfloat16))

    np.testing.assert_array_equal(actual, expected)
    is_number = ~np.isnan(values)
    np.testing.assert_array_equal(
        np.signbit(actual[is_number]), np.signbit(expected[is_number])
    )
    assert (actual != values).sum() > 4000
    np.testing.assert_array_equal(
        common.round_to_dtype(jnp.asarray(values), jnp.float32), values
    )


@pytest.mark.parametrize(
    "key, counter, first_output_word",
    [
        ((0, 0), (0, 0), 0x6B200159),
        ((0xFFFFFFFF, 0xFFFFFFFF), (0xFFFFFFFF, 0xFFFFFFFF), 0x1CB996FC),
        ((0x13198A2E, 0x03707344), (0x243F6A88, 0x85A308D3), 0xC4923A9C),
    ],
)
def test_threefry_uniform_matches_random123_known_answers(
    key, counter, first_output_word
):
    """The uniform is the top 23 bits of the first Threefry-2x32-20 word."""
    words = [jnp.uint32(word) for word in (*key, *counter)]

    uniform = common.threefry_uniform(*words)

    assert float(uniform) == (first_output_word >> 9) / 2**23


@pytest.mark.parametrize("k_lane, expected", [(4, 512), (2, 256), (1, 128)])
def test_num_candidates_is_k_lane_per_lane(k_lane, expected):
    assert num_candidates(k_lane) == expected
