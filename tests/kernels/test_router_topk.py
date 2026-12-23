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
lowering.
"""

import jax.numpy as jnp
import numpy as np
import pytest
import torch
from jax import lax

from vllm_torchtpu.kernels.router_topk import (
    BIASED_BLOCK_ROWS,
    MAX_BLOCK_ROWS,
    select,
    select_biased,
    supports_biased,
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


BIASED_EXPERTS = 128
BIASED_TOPK = 6


def _biased_reference(scores_np, bias_np, topk=BIASED_TOPK):
    """The routing the kernel replaces: rowmax ids on scores + bias, then a
    gather of the unbiased scores."""
    scores = torch.from_numpy(scores_np)
    _, ids = rowmax_topk(scores + torch.from_numpy(bias_np), topk)
    return scores.gather(-1, ids.long()).numpy(), ids.numpy()


def _sigmoid_inputs(rows, experts=BIASED_EXPERTS, seed=0):
    rng = np.random.default_rng(seed + rows)
    logits = rng.standard_normal((rows, experts), dtype=np.float32) * 2.0
    scores = torch.from_numpy(logits).sigmoid().numpy()
    bias = (rng.standard_normal(experts, dtype=np.float32) * 0.5).astype(np.float32)
    return scores, bias


@pytest.mark.parametrize(
    "rows", [1, 16, 32, 100, BIASED_BLOCK_ROWS, BIASED_BLOCK_ROWS + 24, 3000, 8192]
)
def test_biased_kernel_matches_select_then_gather(rows):
    """Bit for bit, including row counts that leave a partial last block."""
    scores, bias = _sigmoid_inputs(rows)
    kw, ki = select_biased(
        jnp.asarray(scores), jnp.asarray(bias), BIASED_TOPK, interpret=True
    )
    rw, ri = _biased_reference(scores, bias)
    assert np.asarray(ki).shape == (rows, BIASED_TOPK)
    np.testing.assert_array_equal(np.asarray(ki), ri)
    np.testing.assert_array_equal(np.asarray(kw), rw)


@pytest.mark.parametrize("experts", [8, 24, 96, 128])
def test_biased_kernel_odd_group_counts(experts):
    """Expert counts whose 8-expert groups do not halve evenly keep every group."""
    scores, bias = _sigmoid_inputs(64, experts=experts, seed=experts)
    topk = min(BIASED_TOPK, experts)
    kw, ki = select_biased(jnp.asarray(scores), jnp.asarray(bias), topk, interpret=True)
    rw, ri = _biased_reference(scores, bias, topk)
    np.testing.assert_array_equal(np.asarray(ki), ri)
    np.testing.assert_array_equal(np.asarray(kw), rw)


def test_biased_kernel_ties_keep_the_lowest_expert():
    # Binary fractions, so every biased sum below is exact.
    scores = np.full((4, BIASED_EXPERTS), 0.5, dtype=np.float32)
    bias = np.zeros(BIASED_EXPERTS, dtype=np.float32)
    bias[120] = 0.125
    scores[0, 120] = 0.375  # biased tie with the rest of the row
    scores[1, 70:80] = 0.875  # tie across an 8-expert group boundary
    scores[2, 3] = 0.75
    scores[2, 120] = 0.625  # biased tie with expert 3; the weights differ
    scores[3, ::17] = 0.875
    kw, ki = select_biased(
        jnp.asarray(scores), jnp.asarray(bias), BIASED_TOPK, interpret=True
    )
    rw, ri = _biased_reference(scores, bias)
    ki, kw = np.asarray(ki), np.asarray(kw)
    np.testing.assert_array_equal(ki, ri)
    np.testing.assert_array_equal(kw, rw)
    assert ki[0].tolist() == list(range(BIASED_TOPK))
    assert ki[1].tolist() == list(range(70, 70 + BIASED_TOPK))
    assert ki[2, :2].tolist() == [3, 120]
    assert kw[2, :2].tolist() == [0.75, 0.625]


@pytest.mark.parametrize(
    "bad",
    [
        pytest.param(np.nan, id="nan"),
        pytest.param(-np.inf, id="neg_inf"),
        pytest.param(np.finfo(np.float32).min, id="neg_flt_max"),
    ],
)
def test_biased_kernel_rows_at_the_sentinel_select_distinct_experts(bad):
    scores, bias = _sigmoid_inputs(3)
    scores[0] = bad  # whole row
    scores[1, :20] = bad  # part of a row
    kw, ki = select_biased(
        jnp.asarray(scores), jnp.asarray(bias), BIASED_TOPK, interpret=True
    )
    rw, ri = _biased_reference(scores, bias)
    ki, kw = np.asarray(ki), np.asarray(kw)
    np.testing.assert_array_equal(ki, ri)
    np.testing.assert_array_equal(kw, rw)  # NaN positions compare equal too
    for row in ki:
        assert len(set(row.tolist())) == BIASED_TOPK
    assert ki[1].min() >= 20


def test_supports_biased_router_shapes():
    assert supports_biased(128, 6)
    assert supports_biased(96, 8)
    assert not supports_biased(100, 6)  # not whole 8-expert groups
    assert not supports_biased(256, 8)  # not measured past 128 experts
    assert not supports_biased(8, 10)
    with pytest.raises(ValueError, match="does not serve"):
        select_biased(jnp.zeros((4, 256)), jnp.zeros(256), 8, interpret=True)
