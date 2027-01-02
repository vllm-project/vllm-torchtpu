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
# Copied from tests/kernels/test_router_topk.py at main f65982e8d with the Qwen3.8-2.4T
# decode tests; runs against models/qwen3_5/experimental/kernels/router_topk.py.
"""Pallas router top-k kernels vs their references.

``interpret=True`` runs the kernel body on the host, so block splitting, the
clamp and the tie rule are gated without a TPU. It does not gate Mosaic
lowering; the ``tpu`` cases of the softmax kernel do, on the TPU lane.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from jax import lax

from vllm_torchtpu.layers.core.rowmax_topk import rowmax_topk
from vllm_torchtpu.models.qwen3_5.experimental.kernels.router_topk import (
    MAX_BLOCK_ROWS,
    select,
    select_softmax_renormalized,
)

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


SOFTMAX_EXPERTS = 768
MODES = [
    pytest.param(True, id="interpret"),
    pytest.param(False, id="tpu", marks=pytest.mark.tpu_test),
]


def _softmax_both(logits, interpret):
    """The fused kernel and what routing ran before it: the f32 softmax,
    ``select``, then division by the selected scores' sum."""
    # At run time: a backend touched at collection claims the TPU.
    if not interpret and jax.devices()[0].platform != "tpu":
        pytest.skip("Mosaic lowering needs a TPU")

    def softmax_path(x):
        w, i = select(jax.nn.softmax(x.astype(jnp.float32), axis=-1), TOPK, interpret)
        return w / w.sum(axis=-1, keepdims=True), i

    fused = jax.jit(lambda x: select_softmax_renormalized(x, TOPK, interpret))
    logits = jnp.asarray(logits)
    return (
        tuple(np.asarray(a) for a in fused(logits)),
        tuple(np.asarray(a) for a in jax.jit(softmax_path)(logits)),
    )


def _bf16_ulps(a, b):
    """Per-element distance in bf16 ulps of two positive f32 arrays, after
    the cast routing applies to the weights."""
    bits = [
        np.asarray(jnp.asarray(x).astype(jnp.bfloat16).view(jnp.int16), np.int32)
        for x in (a, b)
    ]
    return np.abs(bits[0] - bits[1])


@pytest.mark.parametrize("interpret", MODES)
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float32])
@pytest.mark.parametrize("rows", [48, 1040])
def test_softmax_select_matches_the_softmax_path(rows, dtype, interpret):
    """Same experts, weights within f32 rounding. bf16 logits tie often at
    768 experts, so this also gates the lowest-id rule through the packed
    key."""
    rng = np.random.default_rng(rows)
    logits = jnp.asarray(
        rng.standard_normal((rows, SOFTMAX_EXPERTS), dtype=np.float32) * 2.0, dtype
    )
    (fw, fi), (rw, ri) = _softmax_both(logits, interpret)
    np.testing.assert_array_equal(fi, ri)
    rel = np.abs(fw - rw) / rw
    ulps = _bf16_ulps(fw, rw)
    print(
        f"softmax select {jnp.dtype(dtype).name} rows={rows}: max rel f32 diff "
        f"{rel.max():.2e}, bf16 weights differing {(ulps > 0).mean():.2%} "
        f"(max {ulps.max()} ulp)"
    )
    assert rel.max() < 1e-5
    assert ulps.max() <= 1


@pytest.mark.parametrize("interpret", MODES)
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float32])
def test_softmax_select_ties_and_padded_tokens(dtype, interpret):
    logits = np.full((7, SOFTMAX_EXPERTS), -1.0, dtype=np.float32)
    logits[0] = 0.0  # padded token: every expert tied
    logits[1, 200:212] = 4.0  # tie across the boundary
    logits[2, 100:120:2] = -0.0  # -0.0 ties +0.0: lowest ids win
    logits[2, 101:121:2] = 0.0
    logits[3, :] = -np.inf  # five finite experts, the rest score exactly 0
    logits[3, 400:405] = np.arange(5)
    logits[4, 700:] = 3.0  # the tie at the top of the id range
    logits[5, 300:310] = -np.arange(1, 11) / 16  # distinct negatives on top
    logits[6, 500:510] = 100 + np.arange(10) / 2  # their exp overflows f32
    (fw, fi), (rw, ri) = _softmax_both(jnp.asarray(logits, dtype), interpret)
    np.testing.assert_array_equal(fi, ri)
    np.testing.assert_allclose(fw, rw, rtol=1e-6, atol=0)
    assert fi[0].tolist() == list(range(TOPK))
    np.testing.assert_allclose(fw[0], 1.0 / TOPK, rtol=1e-6)
    assert fi[2].tolist() == list(range(100, 100 + TOPK))
    assert (fw[3, 5:] == 0).all()
    assert fi[5].tolist() == list(range(300, 300 + TOPK))
    assert fi[6].tolist() == list(range(509, 509 - TOPK, -1))
    assert np.isfinite(fw[5:]).all()


@pytest.mark.parametrize("interpret", MODES)
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float32])
def test_softmax_select_poisons_rows_as_the_softmax_does(dtype, interpret):
    """NaN anywhere (either sign), +inf, or a row of -inf: every weight NaN,
    and still ``TOPK`` distinct real experts."""
    neg_nan = np.array(0xFFC00000, np.uint32).view(np.float32)
    rng = np.random.default_rng(3)
    logits = rng.standard_normal((4, SOFTMAX_EXPERTS), dtype=np.float32)
    logits[0, 37] = np.nan
    logits[1, 600] = neg_nan
    logits[2, 5] = np.inf
    logits[3] = -np.inf
    (fw, fi), (rw, _) = _softmax_both(jnp.asarray(logits, dtype), interpret)
    assert np.isnan(rw).all()
    assert np.isnan(fw).all()
    for row in fi:
        assert len(set(row.tolist())) == TOPK
        assert all(0 <= e < SOFTMAX_EXPERTS for e in row)


def test_softmax_select_refuses_more_experts_than_the_row_has():
    with pytest.raises(ValueError, match="topk k=5 exceeds the expert count 4"):
        select_softmax_renormalized(jnp.zeros((2, 4), jnp.bfloat16), 5, interpret=True)
