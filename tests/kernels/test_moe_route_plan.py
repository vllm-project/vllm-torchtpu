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
"""moe_route_plan (interpret mode) against a NumPy stable sort of the routes."""

import numpy as np
import pytest

pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402

from vllm_torchtpu.kernels.megablox import moe_route_plan as mrp  # noqa: E402

SLOTS, RANKS, TOPK = 18, 8, 4


def _reference(ids, w, start, skip_padded):
    """The values fused_moe_gmm's dense one-hot path derives (EP remap,
    counting sort, one-hot permute and combine, computed-row mask)."""
    t, topk = ids.shape
    m = t * topk
    w = np.where(np.isfinite(w), w, 0.0)
    local = ids - start
    valid = (local >= 0) & (local < SLOTS)
    w = np.where(valid, w, 0.0)
    if skip_padded:
        valid &= w != 0
    keys = np.where(valid, local, SLOTS).reshape(-1)
    pos = np.empty(m, np.int64)
    pos[np.argsort(keys, kind="stable")] = np.arange(m)
    dispatch = np.zeros((t, m), np.float32)
    combine = np.zeros((t, m), np.float32)
    for i in range(m):
        dispatch[i // topk, pos[i]] += 1
        combine[i // topk, pos[i]] += w.reshape(-1)[i] * valid.reshape(-1)[i]
    sizes = np.bincount(keys, minlength=SLOTS + 1)[:SLOTS]
    computed = (np.arange(m) < valid.sum()).astype(np.int32)
    return sizes, dispatch, combine, computed


def _inputs(t, seed, *, pad_rows=0, nonfinite=False):
    rng = np.random.default_rng(seed)
    # Skewed routing over every rank's slots, plus out-of-range -1 ids.
    p = rng.dirichlet(np.full(RANKS * SLOTS, 0.3))
    ids = rng.choice(RANKS * SLOTS, size=(t, TOPK), p=p).astype(np.int32)
    ids[rng.random((t, TOPK)) < 0.05] = -1
    w = rng.random((t, TOPK)).astype(np.float32) * 2
    if pad_rows:
        w[-pad_rows:] = 0
    if nonfinite:
        w[0, 1] = np.inf
        w[1, 0] = np.nan
    w = np.asarray(jnp.asarray(w, jnp.bfloat16).astype(jnp.float32))
    return ids, w


@pytest.mark.parametrize("t", [16, 32, 48, 96, 256])
@pytest.mark.parametrize("skip_padded", [True, False])
@pytest.mark.parametrize("rank", [0, 3, 7])
def test_matches_reference(t, skip_padded, rank):
    ids, w = _inputs(t, seed=t + rank, pad_rows=t // 4, nonfinite=True)
    start = rank * SLOTS
    got = mrp.route_plan(
        jnp.asarray(ids), jnp.asarray(w, jnp.bfloat16), jnp.int32(start),
        num_experts=SLOTS, skip_padded=skip_padded, interpret=True,
    )
    want = _reference(ids, w, start, skip_padded)
    for g, r in zip(got, want):
        np.testing.assert_array_equal(np.asarray(g).astype(np.float32), r)


def test_fault_is_caught():
    """A plan for the wrong rank must not pass the comparison."""
    ids, w = _inputs(48, seed=1)
    got = mrp.route_plan(
        jnp.asarray(ids), jnp.asarray(w, jnp.bfloat16), jnp.int32(SLOTS),
        num_experts=SLOTS, skip_padded=True, interpret=True,
    )
    want = _reference(ids, w, 0, True)
    assert any(
        not np.array_equal(np.asarray(g).astype(np.float32), r)
        for g, r in zip(got, want)
    )


@pytest.mark.parametrize(
    "t,topk,ok",
    [(16, 4, True), (48, 4, True), (256, 4, True), (8, 4, False), (40, 4, False),
     (512, 4, False), (128, 8, True), (256, 8, False)],
)
def test_supported(t, topk, ok):
    assert mrp.supported(t, topk, SLOTS) is ok


def _fold_reference(ids, w, start, skip_padded):
    """fused_moe_gmm's inputs to the folded decode kernel: the counting sort's
    revert indices (transposed to [K, T]), the masked weights, group sizes and
    valid route count."""
    t, topk = ids.shape
    w = np.where(np.isfinite(w), w, 0.0)
    local = ids - start
    valid = (local >= 0) & (local < SLOTS)
    w = np.where(valid, w, 0.0)
    if skip_padded:
        valid &= w != 0
    keys = np.where(valid, local, SLOTS).reshape(-1)
    pos = np.empty(t * topk, np.int64)
    pos[np.argsort(keys, kind="stable")] = np.arange(t * topk)
    sizes = np.bincount(keys, minlength=SLOTS + 1)[:SLOTS]
    return sizes, pos.reshape(t, topk).T, np.where(valid, w, 0.0), [valid.sum()]


@pytest.mark.parametrize("t", [128, 256, 512])
@pytest.mark.parametrize("skip_padded", [True, False])
@pytest.mark.parametrize("rank", [0, 5])
def test_fold_plan_matches_reference(t, skip_padded, rank):
    ids, w = _inputs(t, seed=3 * t + rank, pad_rows=t // 4, nonfinite=True)
    start = rank * SLOTS
    got = mrp.fold_plan(
        jnp.asarray(ids), jnp.asarray(w, jnp.bfloat16), jnp.int32(start),
        num_experts=SLOTS, skip_padded=skip_padded, interpret=True,
    )
    assert got[2].dtype == jnp.bfloat16
    want = _fold_reference(ids, w, start, skip_padded)
    for g, r in zip(got, want):
        np.testing.assert_array_equal(np.asarray(g).astype(np.float32), np.asarray(r))


def test_fold_plan_fault_is_caught():
    ids, w = _inputs(128, seed=2)
    got = mrp.fold_plan(
        jnp.asarray(ids), jnp.asarray(w, jnp.bfloat16), jnp.int32(SLOTS),
        num_experts=SLOTS, skip_padded=True, interpret=True,
    )
    want = _fold_reference(ids, w, 0, True)
    assert not np.array_equal(np.asarray(got[1]), want[1])


@pytest.mark.parametrize(
    "t,ok",
    [(128, True), (256, True), (512, True), (96, False), (384, True), (1024, False)],
)
def test_fold_supported(t, ok):
    assert mrp.fold_supported(t, TOPK, SLOTS) is ok


@pytest.mark.parametrize("t", [64, 192, 320, 480])
@pytest.mark.parametrize("skip_padded", [True, False])
def test_fold_plan_ragged_matches_reference(t, skip_padded):
    """TPU_MOE_DECODE_STREAM_FOLD_RAGGED buckets (T % 128 != 0): the row table
    comes out padded to whole lanes, the first T columns equal the reference
    and the pad columns are -1 (no slot); the rest is unchanged."""
    ids, w = _inputs(t, seed=5 * t, pad_rows=t // 4, nonfinite=True)
    start = 2 * SLOTS
    got = mrp.fold_plan(
        jnp.asarray(ids), jnp.asarray(w, jnp.bfloat16), jnp.int32(start),
        num_experts=SLOTS, skip_padded=skip_padded, interpret=True,
    )
    want = _fold_reference(ids, w, start, skip_padded)
    lanes = -(-t // 128) * 128
    rev = np.asarray(got[1])
    assert rev.shape == (TOPK, lanes)
    np.testing.assert_array_equal(rev[:, :t], np.asarray(want[1]))
    assert (rev[:, t:] == -1).all()
    for i in (0, 2, 3):
        np.testing.assert_array_equal(
            np.asarray(got[i]).astype(np.float32), np.asarray(want[i])
        )


@pytest.mark.parametrize(
    "t,ok",
    [(128, True), (192, True), (64, True), (480, True), (512, True), (200, False),
     (640, False)],
)
def test_fold_supported_ragged(t, ok):
    assert mrp.fold_supported(t, TOPK, SLOTS, ragged=True) is ok
    if t % 128:
        assert not mrp.fold_supported(t, TOPK, SLOTS)
