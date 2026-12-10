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
"""Pallas router top-k kernel vs its torch reference.

``interpret=True`` runs the kernel body on the host, so block splitting, the
clamp and the tie rule are gated without a TPU. It does not gate Mosaic
lowering, so the tie test also runs the compiled kernel on TPU (``tpu_test``).
"""

import jax.numpy as jnp
import numpy as np
import pytest
import torch
from jax import lax

from vllm_torchtpu.kernels.router_topk import (
    MAX_BLOCK_ROWS,
    round_topk_weights,
    select,
)
from vllm_torchtpu.layers.core.rowmax_topk import rowmax_topk

EXPERTS = 512
TOPK = 10


def _both(scores_np):
    kw, ki = select(jnp.asarray(scores_np), TOPK, interpret=True)
    rw, ri = rowmax_topk(torch.from_numpy(scores_np), TOPK)
    return (np.asarray(kw), np.asarray(ki)), (rw.numpy(), ri.numpy())


@pytest.mark.parametrize("rows", [8, 64, 256, 512, 1024, 1536])
def test_kernel_matches_torch_reference(rows):
    rng = np.random.default_rng(rows)
    scores = rng.random((rows, EXPERTS), dtype=np.float32)
    (kw, ki), (rw, ri) = _both(scores)
    np.testing.assert_array_equal(kw, rw)
    np.testing.assert_array_equal(ki, ri)


@pytest.mark.parametrize("rows", [17, 33, 250, 1000, 1040, 4384])
def test_partial_last_block_does_not_leak(rows):
    """Row counts that are not a multiple of the block stay exact."""
    rng = np.random.default_rng(rows)
    scores = rng.random((rows, EXPERTS), dtype=np.float32)
    (kw, ki), (rw, ri) = _both(scores)
    assert kw.shape == ki.shape == (rows, TOPK)
    np.testing.assert_array_equal(kw, rw)
    np.testing.assert_array_equal(ki, ri)
    # A leak from the surplus region shows up as an impossible expert or a
    # sentinel weight first.
    assert ((ki >= 0) & (ki < EXPERTS)).all()
    assert np.isfinite(kw).all()


def test_kernel_matches_torch_topk_on_real_routing_distribution():
    rng = np.random.default_rng(99)
    logits = torch.from_numpy(
        rng.standard_normal((1024, EXPERTS), dtype=np.float32) * 2.0
    ).to(torch.bfloat16)
    scores = logits.float().softmax(dim=-1)
    kw, ki = select(jnp.asarray(scores.numpy()), TOPK, interpret=True)
    ref_v, _ = torch.topk(scores, TOPK, dim=-1)
    np.testing.assert_array_equal(np.asarray(kw), ref_v.numpy())
    gathered = torch.gather(scores, 1, torch.from_numpy(np.asarray(ki)).long())
    np.testing.assert_array_equal(gathered.numpy(), ref_v.numpy())


def test_all_nan_row_selects_k_distinct_experts():
    """The kernel half of the same property (see the torch reference test).

    An all-NaN row is the flush sentinel in every column; masking with that
    same sentinel keeps every column tied with the row max, so every pass
    returns column 0 and the row selects one expert ``TOPK`` times. Measured
    against the sort path at 512 experts / top-k 10, that is 1 distinct expert
    where ``lax.sort`` takes 10.
    """
    scores = np.full((3, EXPERTS), np.nan, dtype=np.float32)
    kw, ki = select(jnp.asarray(scores), TOPK, interpret=True)
    ki = np.asarray(ki)
    assert np.isnan(np.asarray(kw)).all()
    for row in ki:
        assert sorted(row.tolist()) == list(range(TOPK))
    iota = lax.broadcasted_iota(jnp.int32, scores.shape, 1)
    _, sort_i = lax.sort(
        (-jnp.asarray(scores), iota), dimension=1, is_stable=False, num_keys=1
    )
    for got, ref in zip(ki, np.asarray(sort_i)[:, :TOPK]):
        assert len(set(got.tolist())) == len(set(ref.tolist())) == TOPK


def test_partial_nan_row_selects_k_distinct_finite_experts():
    rng = np.random.default_rng(5)
    scores = rng.random((2, EXPERTS), dtype=np.float32)
    scores[:, :5] = np.nan
    kw, ki = select(jnp.asarray(scores), TOPK, interpret=True)
    assert np.isfinite(np.asarray(kw)).all()
    for row in np.asarray(ki):
        assert len(set(row.tolist())) == TOPK
        assert min(row.tolist()) >= 5


@pytest.mark.parametrize(
    "bad",
    [
        pytest.param(np.nan, id="nan"),
        pytest.param(-np.inf, id="neg_inf"),
        pytest.param(np.finfo(np.float32).min, id="neg_flt_max"),
    ],
)
def test_row_at_or_below_the_sentinel_selects_k_distinct_experts(bad):
    """Kernel half of the same property, for all three spellings.

    ``NEG`` is above ``-inf`` and above ``-FLT_MAX``, so before the clamp a
    masked column outranked a genuine one and the row collapsed onto expert 0
    ``TOPK`` times -- measured at 1 distinct expert where ``lax.sort`` takes
    10. The torch twin is asserted alongside, because fixing one and not the
    other leaves the two agreeing with each other and wrong together.
    """
    scores = np.full((3, EXPERTS), bad, dtype=np.float32)
    kw, ki = select(jnp.asarray(scores), TOPK, interpret=True)
    assert np.isnan(np.asarray(kw)).all()
    for row in np.asarray(ki):
        assert sorted(row.tolist()) == list(range(TOPK))
    tw, ti = rowmax_topk(torch.from_numpy(scores), TOPK)
    assert np.array_equal(np.asarray(ki), ti.numpy())
    assert np.isnan(tw.numpy()).all()


def test_kernel_ties_and_nan_match_the_reference():
    scores = np.zeros((4, EXPERTS), dtype=np.float32)
    scores[0] = 1.0 / EXPERTS  # padded token: all tied
    scores[1, 200:212] = 4.0  # tie across the boundary
    scores[2] = np.nan  # fully poisoned row
    scores[3, :3] = np.nan  # partially poisoned
    scores[3, 300:310] = np.linspace(1.0, 0.1, 10)
    (kw, ki), (rw, ri) = _both(scores)
    np.testing.assert_array_equal(ki, ri)
    assert np.isnan(kw[2]).all() and np.isnan(rw[2]).all()
    keep = [0, 1, 3]
    np.testing.assert_array_equal(kw[keep], rw[keep])


TIE_TOPK = 8


def _tied_scores(rows, experts, seed):
    """Routing scores in [0, 1) whose first four rows hold the tie shapes.

    Row 0 ties the top score between columns 7 and 3. Row 1 ties ranks
    ``TIE_TOPK`` and ``TIE_TOPK + 1`` between the last column and column 5, so
    the tie decides which expert is selected. Row 2 is a padded token, every
    score equal. Row 3 ties twelve columns at the top, across the boundary.
    The other rows are a float32 softmax of bf16 logits, where equal logits
    give exactly equal scores.
    """
    rng = np.random.default_rng(seed)
    logits = rng.standard_normal((rows, experts), dtype=np.float32) * 2.0
    scores = torch.from_numpy(logits).to(torch.bfloat16).float().softmax(-1)
    scores = scores.numpy().copy()
    scores[:4] = rng.random((4, experts), dtype=np.float32) * 0.5
    scores[0, [7, 3]] = 0.9
    scores[1, 10 : 10 + TIE_TOPK - 1] = np.linspace(0.99, 0.7, TIE_TOPK - 1)
    scores[1, [experts - 1, 5]] = 0.6
    scores[2] = 1.0 / experts
    scores[3, np.arange(12) * (experts // 12)] = 0.8
    return scores


def _lowest_column_topk(scores, k):
    """Main's tie rule, independently: a stable sort keeps lower columns first."""
    idx = np.argsort(-scores, axis=1, kind="stable")[:, :k].astype(np.int32)
    return np.take_along_axis(scores, idx, axis=1), idx


@pytest.mark.parametrize(
    "interpret",
    [
        pytest.param(True, id="interpret"),
        pytest.param(False, id="tpu", marks=pytest.mark.tpu_test),
    ],
)
@pytest.mark.parametrize("experts", [128, 256])
@pytest.mark.parametrize("rows", [16, 64])
def test_ties_go_to_the_lowest_column(rows, experts, interpret):
    """Tied scores select the lowest columns, compiled as well as interpreted.

    The tie rule depends on how the index reduction lowers, which interpret
    mode cannot show: one ``jnp.argmax`` per pass returned the lowest tied
    column in interpret mode and the highest on TPU7x. The rows and expert
    counts are decode-sized blocks of Qwen3-30B-A3B (128) and DeepSeek-V3
    (256), top-8.
    """
    scores = _tied_scores(rows, experts, seed=rows * 1000 + experts)
    rw, ri = _lowest_column_topk(scores, TIE_TOPK)
    assert ri[0, :2].tolist() == [3, 7]
    assert ri[1, TIE_TOPK - 1] == 5 and experts - 1 not in ri[1]
    assert ri[2].tolist() == list(range(TIE_TOPK))
    assert ri[3].tolist() == (np.arange(TIE_TOPK) * (experts // 12)).tolist()
    kw, ki = select(jnp.asarray(scores), TIE_TOPK, interpret=interpret)
    np.testing.assert_array_equal(np.asarray(ki), ri)
    np.testing.assert_array_equal(np.asarray(kw), rw)


@pytest.mark.parametrize(
    "rows,grid",
    [
        (4, 1),
        (250, 1),
        (512, 1),
        (1000, 2),
        (4384, 9),
        (8191, 16),
        (16384, 32),
    ],
)
def test_grid_rounds_up_over_the_tuned_block(rows, grid):
    block = min(MAX_BLOCK_ROWS, rows)
    assert -(-rows // block) == grid


def test_round_topk_weights_rounds_only_bf16_weights():
    """bf16 top-k weights go through bf16; float32 ones are kept as they are;
    no other dtype is a top-k weight dtype."""
    w = jnp.asarray([[1 / 3, 0.1, 0.0]], jnp.float32)
    np.testing.assert_array_equal(np.asarray(round_topk_weights(w, jnp.float32)), w)
    rounded = np.asarray(round_topk_weights(w, jnp.bfloat16))
    np.testing.assert_array_equal(rounded, w.astype(jnp.bfloat16).astype(jnp.float32))
    assert not np.array_equal(rounded, np.asarray(w))
    with pytest.raises(ValueError, match="bfloat16 or float32, not float16"):
        round_topk_weights(w, jnp.float16)
