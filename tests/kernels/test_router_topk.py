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
    MAX_BLOCK_ROWS,
    biased_supported,
    select,
    select_biased,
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


# select_biased: the noaux_tc router's selection (top-k of scores + bias,
# weights gathered from scores), tokens on lanes. 64 experts keep the
# interpreter fast and still span 8 vregs of 8 experts.
BIASED_EXPERTS = 64
BIASED_TOPK = 8


def _biased_reference(scores_np, bias_np, topk=BIASED_TOPK):
    _, ri = rowmax_topk(torch.from_numpy(scores_np + bias_np), topk)
    ri = ri.numpy()
    return np.take_along_axis(scores_np, ri, axis=1), ri


def _biased_both(scores_np, bias_np, topk=BIASED_TOPK):
    kw, ki = select_biased(
        jnp.asarray(scores_np), jnp.asarray(bias_np), topk, interpret=True
    )
    return (np.asarray(kw), np.asarray(ki)), _biased_reference(scores_np, bias_np, topk)


@pytest.mark.parametrize("rows", [8, 100, 128, 300, 1024, 1100])
def test_biased_matches_reference(rows):
    """Whole and partial blocks and slabs, and fewer rows than a slab."""
    rng = np.random.default_rng(rows)
    scores = rng.random((rows, BIASED_EXPERTS), dtype=np.float32)
    bias = rng.uniform(-0.1, 0.1, BIASED_EXPERTS).astype(np.float32)
    (kw, ki), (rw, ri) = _biased_both(scores, bias)
    assert kw.shape == ki.shape == (rows, BIASED_TOPK)
    np.testing.assert_array_equal(ki, ri)
    np.testing.assert_array_equal(kw, rw)


@pytest.mark.parametrize("topk", [1, 3, 8])
def test_biased_topk_below_a_vreg(topk):
    rng = np.random.default_rng(topk)
    scores = rng.random((256, BIASED_EXPERTS), dtype=np.float32)
    bias = rng.uniform(-0.1, 0.1, BIASED_EXPERTS).astype(np.float32)
    (kw, ki), (rw, ri) = _biased_both(scores, bias, topk)
    np.testing.assert_array_equal(ki, ri)
    np.testing.assert_array_equal(kw, rw)


def test_biased_ties_go_to_the_lowest_expert():
    """Ties inside one vreg's sublanes, across vregs, and a fully tied row."""
    scores = np.full((128, BIASED_EXPERTS), 0.25, dtype=np.float32)
    bias = np.zeros(BIASED_EXPERTS, dtype=np.float32)
    scores[1, [3, 5, 11, 19, 40, 63]] = 0.9  # tied across sublanes and vregs
    scores[2, [62, 7, 15]] = 0.8
    scores[3, 7] = 0.9
    scores[3, 8] = 0.9  # tied across a vreg boundary
    bias[[11, 19]] = 0.0
    (kw, ki), (rw, ri) = _biased_both(scores, bias)
    np.testing.assert_array_equal(ki, ri)
    np.testing.assert_array_equal(kw, rw)
    assert ki[0].tolist() == list(range(BIASED_TOPK))
    assert ki[1, :6].tolist() == [3, 5, 11, 19, 40, 63]


def test_biased_bias_decides_the_pick_and_not_the_weight():
    scores = np.full((128, BIASED_EXPERTS), 0.5, dtype=np.float32)
    bias = np.zeros(BIASED_EXPERTS, dtype=np.float32)
    bias[[9, 30, 50]] = [0.3, 0.2, 0.1]
    (kw, ki), _ = _biased_both(scores, bias)
    assert ki[0, :3].tolist() == [9, 30, 50]
    assert (kw == 0.5).all()


def test_biased_nan_rows_select_k_distinct_experts():
    """Poisoned scores clamp as select's do: a fully NaN row still names
    k distinct experts (and keeps NaN weights), a partial one skips them."""
    rng = np.random.default_rng(3)
    scores = rng.random((128, BIASED_EXPERTS), dtype=np.float32)
    bias = rng.uniform(-0.1, 0.1, BIASED_EXPERTS).astype(np.float32)
    scores[0] = np.nan
    scores[1, :12] = np.nan
    scores[2] = -np.inf
    (kw, ki), (rw, ri) = _biased_both(scores, bias)
    np.testing.assert_array_equal(ki, ri)
    for row in (0, 2):
        assert sorted(ki[row].tolist()) == list(range(BIASED_TOPK))
    assert np.isnan(kw[0]).all()
    assert min(ki[1].tolist()) >= 12
    np.testing.assert_array_equal(kw[1:], rw[1:])


@pytest.mark.parametrize("experts,topk", [(60, 8), (64, 9)])
def test_biased_rejects_unsupported_router_shapes(experts, topk):
    assert not biased_supported(experts, topk)
    with pytest.raises(ValueError, match="multiple of 8 experts"):
        select_biased(
            jnp.zeros((16, experts), jnp.float32),
            jnp.zeros((experts,), jnp.float32),
            topk,
            interpret=True,
        )
