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
"""Tests for the Deepseek V4 SparseCore top-k kernel.

`sparsecore_topk` has two execution paths and, before this file, neither had a
test. `_pick_partition` returns P=1 for most shapes and the call takes the
single-stage fast path; only when `b < 32` or `n > 32K` does it split each row
into P slices, run a local top-k per slice, and merge the `P * k_p` candidates
in a second pass. Every GLM-5.2 configuration exercised in practice to date has
run at `--max-model-len=9216` (`n=10240`), where the batch sizes that matter
resolve to P=1 -- so the **two-stage path had never executed at all** until it
was checked deliberately.

It matters because the path is live, not dead code: `streamindex_topk` calls
this from `_common_path`, and `enable_early_exit` defaults to `False`, so there
is no `lax.cond` and no env flag standing between production and this kernel.
Raising the context is all it takes. At `--max-model-len=132096` the call
resolves to P=8 with 16640-word slices and 16384 candidates.

Two properties of the kernel shape these tests, and both rule out the obvious
assertion:

* **Compare selected SCORES as a multiset, never the indices.** The kernel
  returns indices *unsorted* and its own docstring concedes that equal boundary
  scores "may be broken differently". Real score rows carry hundreds of exact
  ties, so asserting on the index set asserts something the kernel never
  promised, and would fail on a correct implementation.
* **Use no relative tolerance.** This is exact selection, not approximation, so
  the bar is `max |score diff| == 0.0`. A relative tolerance would also be
  meaningless against rows whose maximum is exactly 0.0.

`test_comparison_detects_a_wrong_index` is the reason to believe the rest of the
file. A test whose assertion cannot fail reads as evidence while providing none,
so the comparison helper is run a second time against deliberately corrupted
output and is required to reject it.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.deepseek_v4 import sparsecore_topk as sc_module
from vllm_torchtpu.kernels.deepseek_v4.sparsecore_topk import (
    LANES,
    MAX_SLICE_WORDS,
    _align_to,
    _batch_partition,
    _pick_partition,
    sparsecore_topk,
)

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

# `n` for a given `--max-model-len`, mirroring `streamindex_topk.py:602-605`:
# `align_to(pages_per_seq, bkv_p) * page_size // 128 * 128` with page_size=1024
# and bkv_p=2 on the GLM path.
N_SHORT = 10240  # --max-model-len 9216
N_64K = 65536  # --max-model-len 1048576 over DCP 16, one rank's share
N_128K = 133120  # --max-model-len 132096
N_1M = 1048576  # --max-model-len 1048576, the GLM-5.2 DCP=16 shape

SEED = 20260904


def _topk_n(max_model_len: int, page_size: int = 1024, bkv_p: int = 2) -> int:
    pages_per_seq = -(-max_model_len // page_size)
    return _align_to(pages_per_seq, bkv_p) * page_size // 128 * 128


def _reference_scores(
    scores: np.ndarray, k: int, row_lengths: np.ndarray
) -> np.ndarray:
    """Exact top-k scores per row, descending, `-inf` suffix-padded.

    Positions at or beyond `row_lengths`, and `-inf` scores, are never
    eligible.
    """
    out = np.full((scores.shape[0], k), -np.inf, np.float32)
    for i in range(scores.shape[0]):
        row = scores[i, : int(row_lengths[i])]
        eligible = row[row > -np.inf]
        vals = np.sort(eligible)[::-1][:k]
        out[i, : vals.size] = vals
    return out


def _mismatch(
    scores: np.ndarray, idx: np.ndarray, k: int, row_lengths: np.ndarray
) -> str | None:
    """`None` if `idx` is a valid exact top-k, else why it is not.

    Returns a reason rather than asserting so that
    `test_comparison_detects_a_wrong_index` can require this to reject bad
    output. An assertion buried in here could not be tested for its ability to
    fire.
    """
    b, n = scores.shape
    ref = _reference_scores(scores, k, row_lengths)
    got = np.full((b, k), -np.inf, np.float32)

    for i in range(b):
        sel = idx[i]
        live = sel[sel >= 0]
        # `-1` padding must be a suffix, not interleaved.
        n_live = live.size
        if not (np.all(idx[i, n_live:] < 0) and np.all(idx[i, :n_live] >= 0)):
            return f"row {i}: -1 padding is not a suffix"
        if n_live and live.max() >= n:
            return f"row {i}: index {live.max()} out of range for n={n}"
        if np.unique(live).size != n_live:
            return f"row {i}: duplicate indices"
        if n_live and live.max() >= 0:
            beyond = live[live >= int(row_lengths[i])]
            if beyond.size:
                return (
                    f"row {i}: index {beyond[0]} at or beyond "
                    f"row_length {int(row_lengths[i])}"
                )
        vals = np.sort(scores[i, live])[::-1] if n_live else np.zeros(0)
        got[i, : vals.size] = vals

    n_ref = np.isfinite(ref).sum(axis=1)
    n_got = np.isfinite(got).sum(axis=1)
    if not (n_ref == n_got).all():
        bad = int(np.flatnonzero(n_ref != n_got)[0])
        return f"row {bad}: returned {n_got[bad]} valid entries, expected {n_ref[bad]}"

    finite = np.isfinite(ref) & np.isfinite(got)
    if finite.any():
        # Exact: this is a selection, so a correct kernel returns the same
        # score values bit for bit. No relative tolerance.
        diff = np.abs(ref[finite] - got[finite]).max()
        if diff != 0.0:
            return f"max score difference {diff!r}, expected exactly 0.0"
    return None


def _scores(kind: str, b: int, n: int, rng: np.random.Generator) -> np.ndarray:
    """Score rows, each probing a different way selection can go wrong."""
    if kind == "strict_desc":
        # Tie-free and monotone: the answer is known in closed form, so a
        # kernel that mishandles ordering has nowhere to hide.
        # This is also the only `kind` whose winners are negative, so it is
        # what covers `monotone_key` -- the involution is the identity on
        # non-negative floats, and `random`/`heavy_ties` are centred at or
        # above zero. Measured: dropping the involution at stage 2's emit site
        # fails this `kind` on all five two-stage shapes (and nothing on the
        # single-stage one, which has no emit site). The only other test that
        # catches it is `test_topk_concentrated_in_the_last_partition`, via its
        # negative `-1e30` padding fill.
        return np.repeat(-np.arange(n, dtype=np.float32)[None, :], b, axis=0)
    if kind == "random":
        return rng.standard_normal((b, n), dtype=np.float32)
    if kind == "heavy_ties":
        # 17 distinct values across the whole row, so the k-th and (k+1)-th
        # scores are equal in every row and every partition boundary lands in a
        # tie. This is the case that makes an index-based assertion wrong.
        # int8 first: `rng.integers` defaults to int64, which is 1 GiB at the
        # 128K shape.
        return rng.integers(0, 17, size=(b, n), dtype=np.int8).astype(np.float32)
    if kind == "all_neg_inf":
        return np.full((b, n), -np.inf, np.float32)
    raise ValueError(kind)


def _run(scores: np.ndarray, k: int, row_lengths: np.ndarray) -> np.ndarray:
    return np.asarray(
        jax.block_until_ready(
            sparsecore_topk(jnp.asarray(scores), k, jnp.asarray(row_lengths))
        )
    )


# Shapes covering the single-stage path and both two-stage partition factors
# production can reach. The expected `P` is asserted separately, not assumed --
# see
# `test_partition_factor_is_what_these_tests_assume`. `P` at the 128K shape is
# 4: rows are split by their own length into parts of up to two
# `MAX_SLICE_WORDS`, which a subcore holds single-buffered.
SHAPES = [
    pytest.param(64, N_SHORT, 2048, 1, id="p1-b64-n10240"),
    # GLM-5.2 at --max-model-len 1M over DCP 16: one subcore per row, whose
    # parts past MAX_SLICE_WORDS fill the whole slice buffer.
    pytest.param(64, N_64K, 2048, 1, id="p1-b64-n65536"),
    pytest.param(16, N_SHORT, 2048, 2, id="p2-b16-n10240"),
    pytest.param(16, N_128K, 2048, 4, id="p4-b16-n133120"),
    pytest.param(64, N_128K, 2048, 4, id="p4-b64-n133120"),
    pytest.param(16, N_128K, 512, 4, id="p4-b16-n133120-k512"),
    # The other end of the production bucket ladder. `_dp_coordinated_step`
    # all-reduce-MAXes the token count across the 16 DP ranks, so a step in
    # which any one rank prefills drags every rank to the top bucket -- 1024 at
    # `--max-num-batched-tokens=1024`. It is as much a production shape as 16
    # is, and it is the one that needs 64x as many stage-1 waves as `b=16`.
    pytest.param(1024, N_128K, 2048, 4, id="p4-b1024-n133120"),
]


def test_shape_derivation_matches_max_model_len():
    """The 128K shape is derived, not hardcoded, so a page-size change shows."""
    assert _topk_n(9216) == N_SHORT
    assert _topk_n(132096) == N_128K
    assert _topk_n(1048576, page_size=256) == N_1M


@pytest.mark.tpu_test
@pytest.mark.parametrize("b,k", [(16, 2048), (64, 2048), (128, 2048)])
def test_exact_topk_at_1m_with_single_buffered_slices(b, k):
    """1M rows must stay on one SparseCore by single-buffering 64K slices.

    At 1M context the double-buffered budget needs `p=32`, but a cooperative
    group shares its histogram in one SparseCore's VMEM_SHARED, so it holds at
    most 16 subcores. Past that the group spans two SparseCores and the core
    halts at runtime (E0200 RuntimeUnexpectedCoreHalt), poisoning every later
    test in the process. `_pick_partition` instead returns `p=16` with slices
    twice `MAX_SLICE_WORDS`, which only fit in tile memory single-buffered;
    double-buffered they fail to compile with E3000. `b=16` is a single wave,
    the others pipeline several.
    """
    p = _pick_partition(b, N_1M, k)
    assert p == 16 and N_1M // p > MAX_SLICE_WORDS, (
        f"{b=} {k=} no longer reaches the single-buffered path (p={p})"
    )
    rng = np.random.default_rng(SEED)
    scores = _scores("random", b, N_1M, rng)
    row_lengths = np.full(b, N_1M, np.int32)
    assert _mismatch(scores, _run(scores, k, row_lengths), k, row_lengths) is None


@pytest.mark.parametrize("b,n,k,expected_p", SHAPES)
def test_partition_factor_is_what_these_tests_assume(b, n, k, expected_p):
    """Pin `P` so a change to `_pick_partition` cannot silently retarget these.

    Without this, tuning `MAX_SLICE_WORDS` or the doubling loop could collapse
    every case below to the single-stage path, and the suite would keep passing
    while testing nothing about the two-stage merge.
    """
    assert _pick_partition(b, n, k) == expected_p


@pytest.mark.tpu_test
@pytest.mark.parametrize("b,n,k,expected_p", SHAPES)
@pytest.mark.parametrize("kind", ["strict_desc", "random", "heavy_ties"])
def test_exact_topk_full_rows(b, n, k, expected_p, kind):
    rng = np.random.default_rng(SEED)
    scores = _scores(kind, b, n, rng)
    row_lengths = np.full(b, n, np.int32)
    assert _mismatch(scores, _run(scores, k, row_lengths), k, row_lengths) is None


@pytest.mark.tpu_test
@pytest.mark.parametrize("b,n,k,expected_p", SHAPES)
def test_exact_topk_ragged_rows_straddle_partition_boundaries(b, n, k, expected_p):
    """Ragged lengths are the chunked-prefill case and the two-stage risk.

    `_effective_row_lengths` gives every row in a chunk a different amount of
    visible context, so partitions are routinely partly or wholly empty. Edges
    exactly at `n_p` are where a stage-1 slice contributes nothing and stage 2
    must cope with all-padding candidate blocks.
    """
    n_p = n // expected_p
    rng = np.random.default_rng(SEED)
    scores = _scores("random", b, n, rng)
    edges = sorted(
        {
            min(max(e, 0), n)
            for e in (
                0,
                1,
                LANES,
                k,
                n_p - 1,
                n_p,
                n_p + 1,
                2 * n_p,
                2 * n_p + 17,
                3 * n_p,
                n - 1,
                n,
            )
        }
    )
    row_lengths = np.array([edges[i % len(edges)] for i in range(b)], np.int32)
    assert _mismatch(scores, _run(scores, k, row_lengths), k, row_lengths) is None


@pytest.mark.tpu_test
def test_every_slice_buffer_handoff_between_waves():
    """Each subcore's parts move through its slice buffer by length.

    A subcore fetches only its row's first `row_length` words. While a wave
    is selected, the next wave's part lands in the other half of the buffer
    if both fit a half (MAX_SLICE_WORDS); otherwise the next part waits and
    starts at 0. Row `f + 32 * w` is subcore f's wave w, so the pattern below
    walks every handoff: short then exactly half (flip halves), half then
    long (wait), long then short, short then empty (flip with no fetch),
    empty then long (wait). A part read from the wrong half, or fetched over
    one still being selected, selects the wrong scores.
    """
    n, k = N_64K, 2048
    pattern = [
        lambda f: 5000 + 16 * f,
        lambda f: MAX_SLICE_WORDS,
        lambda f: 40000 + 16 * f,
        lambda f: 7 + f,
        lambda f: 0,
        lambda f: n - f,
    ]
    b = 32 * len(pattern)
    assert _pick_partition(b, n, k) == 1
    row_lengths = np.array(
        [pattern[w](f) for w in range(len(pattern)) for f in range(32)], np.int32
    )
    rng = np.random.default_rng(SEED)
    for kind in ("random", "heavy_ties"):
        scores = _scores(kind, b, n, rng)
        idx = _run(scores, k, row_lengths)
        assert _mismatch(scores, idx, k, row_lengths) is None, kind


@pytest.mark.tpu_test
@pytest.mark.parametrize("b,n,k,expected_p", SHAPES)
def test_all_neg_inf_rows_return_no_selection(b, n, k, expected_p):
    """`-inf` is never eligible, so every output slot must be `-1`."""
    rng = np.random.default_rng(SEED)
    scores = _scores("all_neg_inf", b, n, rng)
    row_lengths = np.full(b, n, np.int32)
    idx = _run(scores, k, row_lengths)
    assert (idx == -1).all(), f"expected all -1, got {np.unique(idx)[:8]}"
    assert _mismatch(scores, idx, k, row_lengths) is None


@pytest.mark.tpu_test
def test_topk_concentrated_in_the_last_partition():
    """The two-stage path's own failure mode.

    All the mass sits in the final slice, so all but one of the stage-1
    candidate blocks are pure padding and stage 2 has to discard them without
    letting a padded entry outrank a real one.
    """
    b, n, k, p = 16, N_128K, 2048, 4
    assert _pick_partition(b, n, k) == p
    rng = np.random.default_rng(SEED)
    scores = np.full((b, n), -1e30, np.float32)
    scores[:, -(k + 64) :] = rng.standard_normal((b, k + 64)).astype(np.float32)
    row_lengths = np.full(b, n, np.int32)
    assert _mismatch(scores, _run(scores, k, row_lengths), k, row_lengths) is None


# TPU_SC_TOPK_RUNTIME_P. (b, n, longest row, P the kernel should pick): rows
# far shorter than the width, in each band of the longest row.
# `_batch_partition` and `_pick_partition` bound the P the kernel picks; inside
# a range, P = 1 runs the lone-subcore body and anything larger a runtime
# cooperative P. The last rows are the bands of a PP prefill chunk at 1M
# (1,024 rows there; 64 here, which also start the range at 1).
SHORT_ROWS = [
    pytest.param(64, N_128K, 40000, 1, id="p1of1to4-b64-n133120"),
    pytest.param(64, N_128K, 2 * MAX_SLICE_WORDS, 1, id="p1of1to4-b64-longest64K"),
    pytest.param(64, N_128K, 2 * MAX_SLICE_WORDS + 16, 2, id="p2of1to4-b64"),
    pytest.param(256, N_128K, 9000, 1, id="p1of1to4-b256-8waves"),
    pytest.param(16, N_128K, 9000, 2, id="p2of2to4-b16"),
    pytest.param(16, N_1M, 300000, 8, id="p8of2to16-b16-n1M"),
    pytest.param(64, N_1M, 9000, 1, id="p1of1to16-b64-n1M"),
    pytest.param(64, N_1M, 100000, 2, id="p2of1to16-b64-n1M"),
    pytest.param(64, N_1M, 250000, 4, id="p4of1to16-b64-n1M"),
    pytest.param(64, N_1M, 400000, 8, id="p8of1to16-b64-n1M"),
]


def _short_rows_case(b, n, longest, p, kind, rng):
    """Lengths straddling P's part boundaries, the longest row first, and huge
    words past the longest row, so a part read past its row's length shows."""
    part = -(-longest // p)
    edges = sorted(
        {
            min(max(e, 0), longest)
            for e in (0, 1, LANES, 2048, part - 1, part, part + 1, longest - 1, longest)
        }
    )
    row_lengths = np.array([edges[i % len(edges)] for i in range(b)], np.int32)
    row_lengths[0] = longest
    scores = np.full((b, n), 1e30, np.float32)
    scores[:, :longest] = _scores(kind, b, longest, rng)
    return scores, row_lengths


@pytest.mark.tpu_test
@pytest.mark.parametrize("b,n,longest,p", SHORT_ROWS)
def test_short_rows_in_a_wide_score_matrix(b, n, longest, p):
    """P follows the longest row, not the width n.

    n follows max-model-len, but the rows are usually far shorter, so the
    kernel picks the smallest P whose parts of its longest row fit a subcore,
    within [`_batch_partition`, `_pick_partition`].
    """
    k = 2048
    assert _batch_partition(b, n, k) <= p <= _pick_partition(b, n, k)
    rng = np.random.default_rng(SEED)
    for kind in ("random", "heavy_ties"):
        scores, row_lengths = _short_rows_case(b, n, longest, p, kind, rng)
        idx = np.asarray(
            sparsecore_topk(
                jnp.asarray(scores), k, jnp.asarray(row_lengths), runtime_p=True
            )
        )
        assert _mismatch(scores, idx, k, row_lengths) is None, kind


@pytest.mark.parametrize("b,n,longest,p", SHORT_ROWS)
def test_kernel_picks_p_from_the_longest_row(b, n, longest, p):
    """The P each SHORT_ROWS case names is the one the kernel computes.

    `_runtime_log_p` is the kernel's own choice from its longest row, so this
    pins the band on CPU; the TPU tests check what that P selects.
    """
    k = 2048
    log_p = sc_module._runtime_log_p(
        jnp.int32(min(longest, n)),
        p=_batch_partition(b, n, k),
        p_max=_pick_partition(b, n, k),
    )
    assert 1 << int(log_p) == p


@pytest.mark.tpu_test
@pytest.mark.parametrize("b,n,longest,p", SHORT_ROWS)
def test_runtime_p_is_bitwise_the_width_p(b, n, longest, p):
    """P from the longest row returns exactly what P from the width returns:
    the same indices in the same order, and the same keys.

    Every P takes the boundary ties at the lowest columns and joins its parts
    in column order, so heavy ties must not change a bit.
    """
    k = 2048
    assert p < _pick_partition(b, n, k)
    scores, row_lengths = _short_rows_case(
        b, n, longest, p, "heavy_ties", np.random.default_rng(SEED)
    )
    s, lens = jnp.asarray(scores), jnp.asarray(row_lengths)

    def run(runtime_p):
        return sparsecore_topk(
            s, k, lens, return_scores=True, one_subcore_capacity=0, runtime_p=runtime_p
        )

    for got, want in zip(run(True), run(False)):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


# Range calls whose rows split over P > 1 subcores, where TPU_SC_TOPK_SAMPLED_BOUND
# applies: the GLM-5.2 PP8 prefill chunk (256 rows of ~100K keys at P = 2), and
# larger P with fewer rows.
SAMPLED_BOUND_ROWS = [
    pytest.param(256, N_1M, 100352, 2, id="p2-b256-n1M"),
    pytest.param(64, N_1M, 250000, 4, id="p4-b64-n1M"),
    pytest.param(16, N_1M, 300000, 8, id="p8-b16-n1M"),
    pytest.param(4, N_1M, 600000, 16, id="p16-b4-n1M"),
]


def _sampled_bound_case(b, n, longest, p, kind, rng):
    """`_short_rows_case` rows, plus two kinds aimed at the bound's sample (every
    FILTER_SAMPLE_STRIDE-th chunk of LANES keys): "sample_low" puts the sample far
    below the rest of a part that starts on a sample chunk; "constant" makes every
    key equal, so all of them pass the bound (more survivors than a subcore keeps);
    "sample_high" puts the first tenth of the sample far above everything, so
    fewer than k keys pass. The last two must take the fallback. "mixed" puts
    "constant" rows on every third wave of P = 2 groups and "sample_high" on every
    fifth row: waves that fall back sit between waves whose survivors are
    selected while the next part lands, and single groups fall back inside
    them."""
    base = (
        "random" if kind in ("sample_low", "sample_high", "constant", "mixed") else kind
    )
    scores, row_lengths = _short_rows_case(b, n, longest, p, base, rng)
    col = np.arange(longest)
    sampled = (col // LANES) % sc_module.FILTER_SAMPLE_STRIDE == 0
    if kind == "sample_low":
        scores[:, :longest][:, sampled] -= 100.0
    elif kind == "sample_high":
        scores[:, :longest][:, sampled & (col < longest // 10)] += 100.0
    elif kind == "constant":
        scores[:, :longest] = 1.0
    elif kind == "mixed":
        rows = np.arange(b)
        high = rows % 5 == 0
        scores[np.ix_(high, sampled & (col < longest // 10))] += 100.0
        scores[(rows // 16) % 3 == 1, :longest] = 1.0
    return scores, row_lengths


@pytest.mark.tpu_test
@pytest.mark.parametrize("b,n,longest,p", SAMPLED_BOUND_ROWS)
@pytest.mark.parametrize(
    "kind",
    [
        "random",
        "heavy_ties",
        "strict_desc",
        "sample_low",
        "sample_high",
        "constant",
        "mixed",
    ],
)
def test_sampled_bound_is_bitwise_the_whole_row(b, n, longest, p, kind):
    """Selecting on the keys at or above the sampled bound returns exactly what
    selecting on the whole row returns: the same indices in the same order and
    the same keys, through the fallback too.

    The survivors keep their column order and hold every boundary tie, so the
    lowest-column tie rule picks the same keys.
    """
    k = 2048
    assert _batch_partition(b, n, k) < p
    scores, row_lengths = _sampled_bound_case(
        b, n, longest, p, kind, np.random.default_rng(SEED)
    )
    s, lens = jnp.asarray(scores), jnp.asarray(row_lengths)

    def run(sampled_bound):
        return sparsecore_topk(
            s,
            k,
            lens,
            return_scores=True,
            one_subcore_capacity=0,
            runtime_p=True,
            sampled_bound=sampled_bound,
        )

    got, want = run(True), run(False)
    assert _mismatch(scores, np.asarray(got[0]), k, row_lengths) is None
    for g, w in zip(got, want):
        np.testing.assert_array_equal(np.asarray(g), np.asarray(w))


@pytest.mark.parametrize(
    "b,n,expected",
    [
        # The served PP prefill chunk and buckets at 1M: P ranges from 1 (from
        # 32 rows) or from the batch's own floor up to the width's 16.
        (1024, N_1M, (1, 16)),
        (256, N_1M, (1, 16)),
        (16, N_1M, (2, 16)),
        (4, N_1M, (8, 16)),
        # Two rows already fill 32 subcores at P = 16: no range, the width's P.
        (2, N_1M, None),
        # Widths that fit one subcore keep their static P.
        (64, N_64K, None),
        (64, N_SHORT, None),
        (16, N_SHORT, None),
    ],
)
def test_runtime_p_routing(monkeypatch, b, n, expected):
    """TPU_SC_TOPK_RUNTIME_P passes a P range only when P can vary; off (and on
    a call whose range is one P) the call is the width's static P."""
    k = 2048
    seen: list[dict] = []

    def _stub(scores, k_, row_lengths, **kwargs):
        del row_lengths
        seen.append(kwargs)
        return jnp.zeros((scores.shape[0], k_), jnp.int32)

    monkeypatch.setattr(sc_module, "_sc_topk_direct", _stub)
    scores = jax.ShapeDtypeStruct((b, n), jnp.float32)
    for runtime_p in (False, True):
        jax.eval_shape(
            lambda s, r=runtime_p: sc_module.sparsecore_topk.__wrapped__(
                s, k, runtime_p=r, one_subcore_capacity=0
            ),
            scores,
        )
    off, on = seen
    assert off["p"] == _pick_partition(b, n, k) and "p_max" not in off
    if expected is None:
        assert on == off
    else:
        assert (on["p"], on["p_max"]) == expected
        assert on["one_subcore_capacity"] == 0


def test_pick_partition_tops_the_batch_partition():
    """`_pick_partition` is `_batch_partition` raised until a part of an n-word
    row fits a subcore: the range's two ends agree once rows fit."""
    k = 2048
    for b in (1, 2, 3, 4, 8, 16, 17, 32, 64, 1024):
        for n in (N_SHORT, N_64K, N_128K, 4 * N_64K, N_1M):
            p_min = min(16, -(-n // (2 * MAX_SLICE_WORDS)))
            want = max(_batch_partition(b, n, k), 1 << (p_min - 1).bit_length())
            assert _pick_partition(b, n, k) == want, (b, n)


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "corruption", ["worst_index", "drop_one", "duplicate", "negative"]
)
def test_comparison_detects_a_wrong_index(corruption):
    """The meta-test: prove `_mismatch` can reject bad output.

    Every other assertion in this file is `_mismatch(...) is None`, which is
    worth exactly as much as this test. Four independent corruptions, each of
    which a correct kernel would never produce.

    `worst_index` swaps in the row's *minimum* eligible column rather than
    shifting an index by one. Under `heavy_ties` an adjacent column very often
    carries an identical score, so a one-off shift leaves the score multiset
    unchanged -- the comparison would rightly accept it, and the control would
    look broken when it was the perturbation that was too weak.
    """
    b, n, k = 16, N_128K, 2048
    rng = np.random.default_rng(SEED)
    scores = _scores("random", b, n, rng)
    row_lengths = np.full(b, n, np.int32)
    idx = _run(scores, k, row_lengths)
    assert _mismatch(scores, idx, k, row_lengths) is None, "baseline must pass"

    bad = idx.copy()
    if corruption == "worst_index":
        bad[0, 0] = int(np.argmin(scores[0, : int(row_lengths[0])]))
    elif corruption == "drop_one":
        bad[0, 0] = -1  # breaks the suffix-padding invariant and the count
    elif corruption == "duplicate":
        bad[0, 0] = int(bad[0, 1])
    elif corruption == "negative":
        bad[0, 0] = n + 5  # out of range

    assert _mismatch(scores, bad, k, row_lengths) is not None, (
        f"corruption {corruption!r} was NOT detected -- the comparison used by "
        f"every other test in this file cannot fail, so those tests prove "
        f"nothing"
    )


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "b,n,k",
    [
        (32, 2048, 256),  # single_stage
        (4, 8192, 256),  # two_stage
    ],
)
def test_return_scores(b: int, n: int, k: int):
    """Verifies that return_scores=True returns matching scores for winners and
    -inf for pad.
    """
    np.random.seed(800 + b + n + k)
    scores = np.random.randn(b, n).astype(np.float32)
    row_lengths = np.random.randint(k, n + 1, size=(b,), dtype=np.int32)

    actual_idxs, actual_scores_bits = sparsecore_topk(
        jnp.array(scores),
        k,
        row_lengths=jnp.array(row_lengths),
        return_scores=True,
    )
    assert _mismatch(scores, actual_idxs, k, row_lengths) is None

    actual_scores = np.asarray(
        jax.lax.bitcast_convert_type(actual_scores_bits, jnp.float32)
    )
    for r in range(b):
        for i in range(k):
            idx = int(actual_idxs[r, i])
            score_val = actual_scores[r, i]
            if idx >= 0:
                np.testing.assert_allclose(score_val, scores[r, idx], rtol=1e-5)
            else:
                assert score_val == -np.inf


# --------------------------------------------------------------------------- #
# Scheduling groups.
# --------------------------------------------------------------------------- #
# `scheduling_group_id` puts the SparseCore call in an XLA scheduling group, so a
# caller pipelining several chunks can overlap it with a different chunk's
# TensorCore work. Every partition factor is now one cooperative call, so there
# is no second stage and no stage-2 id.
#
# The id is a scheduling hint, so there are exactly two ways it can be wrong:
# the annotation is lost (or appears when not asked for), or it perturbs the
# selection. One test each. Which call gets the id is decided before any kernel
# is built, so that half runs on CPU and only the other two need a TPU.

# `b=64, n=N_SHORT` is P=1; `b=16, n=N_128K` is one cooperative call at P=8.
SINGLE_STAGE = (64, N_SHORT, 2048)
COOPERATIVE = (16, N_128K, 2048)


def _stage_group_ids(monkeypatch, b, n, k, **kwargs) -> list[int | None]:
    """The `scheduling_group_id` each `_sc_topk_direct` call receives, in order.

    Calls `sparsecore_topk.__wrapped__` rather than the jitted wrapper so the
    stub is guaranteed to be the function that runs: a cached trace from an
    earlier test would otherwise re-run the real kernel and record nothing.
    """
    seen: list[int | None] = []

    def _stub(scores, k_, row_lengths, *, scheduling_group_id=None, **_):
        seen.append(scheduling_group_id)
        out = jnp.zeros((scores.shape[0], k_), jnp.int32)
        return out, out

    monkeypatch.setattr(sc_module, "_sc_topk_direct", _stub)
    sc_module.sparsecore_topk.__wrapped__(jnp.zeros((b, n), jnp.float32), k, **kwargs)
    return seen


@pytest.mark.parametrize(
    "shape,expected_p,kwargs,expected",
    [
        (SINGLE_STAGE, 1, dict(scheduling_group_id=3), [3]),
        (SINGLE_STAGE, 1, {}, [None]),
        (COOPERATIVE, 4, dict(scheduling_group_id=3), [3]),
        (COOPERATIVE, 4, {}, [None]),
    ],
    ids=["p1", "p1_none", "p4", "p4_none"],
)
def test_each_stage_gets_the_group_id_it_was_given(
    monkeypatch, shape, expected_p, kwargs, expected
):
    b, n, k = shape
    assert _pick_partition(b, n, k) == expected_p
    assert _stage_group_ids(monkeypatch, b, n, k, **kwargs) == expected


@pytest.mark.tpu_test
def test_scheduling_group_ids_reach_the_lowered_hlo():
    """The stub test above proves the plumbing; this proves the plumbing does
    something. The id has to survive as a frontend attribute, or the call is
    annotated only in the source."""
    b, n, k = COOPERATIVE
    assert _pick_partition(b, n, k) == 4
    scores = jnp.zeros((b, n), jnp.float32)
    row_lengths = jnp.full((b,), n, jnp.int32)

    def _text(**kwargs):
        return sparsecore_topk.lower(scores, k, row_lengths, **kwargs).as_text()

    assert '_scheduling_group_id = "3"' in _text(scheduling_group_id=3)
    # Nothing is annotated unless it was asked for.
    assert "_scheduling_group_id" not in _text()


@pytest.mark.tpu_test
@pytest.mark.parametrize("kind", ["random", "heavy_ties"])
def test_scheduling_group_ids_do_not_change_the_selection(kind):
    """A scheduling hint that changed the answer would be a correctness bug."""
    b, n, k = COOPERATIVE
    rng = np.random.default_rng(SEED)
    scores = _scores(kind, b, n, rng)
    row_lengths = np.full(b, n, np.int32)

    plain = _run(scores, k, row_lengths)
    grouped = np.asarray(
        jax.block_until_ready(
            sparsecore_topk(
                jnp.asarray(scores),
                k,
                jnp.asarray(row_lengths),
                scheduling_group_id=3,
            )
        )
    )

    assert _mismatch(scores, grouped, k, row_lengths) is None
    # Indices may legitimately differ on ties, the selected scores may not.
    np.testing.assert_array_equal(
        np.sort(np.take_along_axis(scores, np.maximum(plain, 0), axis=1), axis=1),
        np.sort(np.take_along_axis(scores, np.maximum(grouped, 0), axis=1), axis=1),
    )


# --------------------------------------------------------------------------- #
# out_rows / row_offset / out: a chunked caller's rows written in place.
# --------------------------------------------------------------------------- #
IN_PLACE_SHAPES = [
    pytest.param(64, N_SHORT, 2048, id="p1-b64-n10240"),
    pytest.param(64, N_128K, 2048, id="p4-b64-n133120"),
]


def _chunked_inputs(chunks, b, n):
    rng = np.random.default_rng(SEED)
    scores = _scores("heavy_ties", chunks * b, n, rng)
    row_lengths = rng.integers(1, n + 1, chunks * b, dtype=np.int32)
    return jnp.asarray(scores), jnp.asarray(row_lengths)


@pytest.mark.tpu_test
@pytest.mark.parametrize("b,n,k", IN_PLACE_SHAPES)
def test_in_place_rows_are_the_separate_calls_rows(b, n, k):
    """Chunks written into one array hold the rows separate calls return,
    index for index: the same kernel selects them, only the row address
    changes. What a chunked caller concatenated before is the reference."""
    chunks = 3
    scores, row_lengths = _chunked_inputs(chunks, b, n)

    def rows(m):
        return slice(m * b, (m + 1) * b)

    @jax.jit
    def separate(scores, row_lengths):
        return jnp.concatenate(
            [
                sparsecore_topk(scores[rows(m)], k, row_lengths[rows(m)])
                for m in range(chunks)
            ]
        )

    @jax.jit
    def in_place(scores, row_lengths):
        out = None
        for m in range(chunks):
            out = sparsecore_topk(
                scores[rows(m)],
                k,
                row_lengths[rows(m)],
                out_rows=chunks * b,
                row_offset=m * b,
                out=out,
            )
        return out

    want = np.asarray(separate(scores, row_lengths))
    assert _mismatch(np.asarray(scores), want, k, np.asarray(row_lengths)) is None
    np.testing.assert_array_equal(np.asarray(in_place(scores, row_lengths)), want)


@pytest.mark.tpu_test
def test_in_place_keeps_the_rows_it_does_not_own():
    b, n, k = 64, N_SHORT, 2048
    scores, row_lengths = _chunked_inputs(1, b, n)
    out = jnp.full((3 * b, k), 7, jnp.int32)
    got = np.asarray(
        jax.jit(
            lambda s, r, o: sparsecore_topk(
                s, k, r, out_rows=3 * b, row_offset=b, out=o
            )
        )(scores, row_lengths, out)
    )
    assert (got[:b] == 7).all() and (got[2 * b :] == 7).all()
    np.testing.assert_array_equal(
        got[b : 2 * b], _run(np.asarray(scores), k, np.asarray(row_lengths))
    )


@pytest.mark.parametrize(
    "kwargs,out_shape,match",
    [
        (dict(return_scores=True, out_rows=128), None, "plain index rows"),
        (dict(return_scores=False, out_rows=128), (64, 2048), "is not"),
    ],
    ids=["with_scores", "wrong_out_shape"],
)
def test_in_place_rejects_what_it_cannot_write(kwargs, out_shape, match):
    if out_shape is not None:
        kwargs = dict(kwargs, out=jnp.zeros(out_shape, jnp.int32))
    with pytest.raises(ValueError, match=match):
        sc_module._sc_topk_direct(
            jnp.zeros((64, N_SHORT), jnp.float32),
            2048,
            jnp.full((64,), N_SHORT, jnp.int32),
            **kwargs,
        )
