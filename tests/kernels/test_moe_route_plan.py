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

import jax  # noqa: E402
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
    revert indices (transposed to [K, Tp], tokens past T as -1), the masked
    weights, group sizes and valid route count."""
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
    revert_t = np.full((topk, -(-t // 128) * 128), -1, np.int64)
    revert_t[:, :t] = pos.reshape(t, topk).T
    return sizes, revert_t, np.where(valid, w, 0.0), [valid.sum()]


@pytest.mark.parametrize("t", [16, 48, 64, 96, 128, 192, 256, 288, 480, 512])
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
    [(128, True), (256, True), (512, True), (96, True), (192, True), (384, True),
     (40, False), (1024, False)],
)
def test_fold_supported(t, ok):
    assert mrp.fold_supported(t, TOPK, SLOTS) is ok


def _u16(x):
    return np.asarray(jax.lax.bitcast_convert_type(x, jnp.uint16))


def _fused(monkeypatch, mode, t, start, skip_padded=False):
    """fused_moe_func on an EP one-hot decode step (fake GMM; CPU) with
    mode "off" (dense one-hot XLA path), "plan" (route_plan lever) or
    "prep" (TPU_MOE_ROUTE_PREP). Returns (out, route_plan ran)."""
    import functools

    from vllm_torchtpu import envs
    from vllm_torchtpu.layers.core import fused_moe_gmm as F

    jax.clear_caches()  # the levers are read at trace time
    k, g, ep, h = 4, 18, 8, 256
    rng = np.random.default_rng(100 + t)
    ids = np.stack([rng.choice(g * ep, k, replace=False) for _ in range(t)])
    ids = np.where(rng.random(ids.shape) < 0.05, -1, ids).astype(np.int32)
    w = rng.uniform(0.01, 1.0, ids.shape).astype(np.float32)
    w[0, 0], w[-1, -1] = np.nan, np.inf
    if skip_padded:
        w[-t // 4 :] = 0
    hidden = jax.random.normal(jax.random.key(t), (t, h), jnp.float32).astype(jnp.bfloat16)
    hidden = hidden.at[1, 3].set(jnp.nan)
    w1 = jnp.zeros((g, h, 2 * h), jnp.float4_e2m1fn)
    w2 = jnp.zeros((g, h, h), jnp.float4_e2m1fn)
    monkeypatch.setattr(envs, "TPU_MOE_ROUTE_PREP", mode == "prep")
    monkeypatch.setitem(F._MODEL_LEVERS, "route_plan", mode == "plan")
    monkeypatch.setattr(F, "decode_stream_applies", lambda *a, **kw: True)

    def fake_mlp(x, w1, w2, gs, **kw):
        # Depends on every row and on the group sizes; rows past the prefix
        # are garbage (NaN) like unwritten kernel output.
        rows = jnp.arange(x.shape[0])[:, None]
        tot = gs.sum()
        out = (x.astype(jnp.float32) * 1.5 + jnp.cumsum(gs)[rows % gs.shape[0]]).astype(x.dtype)
        out = jnp.where(rows < tot, out, jnp.nan).astype(x.dtype)
        if kw.get("row_mask"):
            return out, (rows < tot).astype(jnp.int32)
        return out

    monkeypatch.setattr(F, "gmm_v2_mlp", fake_mlp)
    called = []
    plan = functools.partial(mrp.route_plan, interpret=True)
    monkeypatch.setattr(
        mrp, "route_plan", lambda *a, **kw: called.append(1) or plan(*a, **kw)
    )
    monkeypatch.setattr(F, "_DENSE_FP4_MAX_TOKENS", 0)
    out = F.fused_moe_func(
        hidden, w1, w2, None, None, None, None, jnp.asarray(w, jnp.bfloat16),
        jnp.asarray(ids), experts_start=jnp.int32(start), topk=k,
        activation="silu", use_ep=True, use_sparse_core=True,
        onehot_moe_permute_threshold=t * k, skip_padded_tokens=skip_padded,
    )
    return out, bool(called)


@pytest.mark.parametrize("t,start", [(16, 36), (48, 0), (32, 126)])
@pytest.mark.parametrize("skip_padded", [False, True])
def test_fused_moe_route_plan_bitwise(monkeypatch, t, start, skip_padded):
    """The route_plan lever gives fused_moe_func's bits with it off (and
    with TPU_MOE_ROUTE_PREP when that applies), NaN weights and hidden
    values included."""
    ref, used_ref = _fused(monkeypatch, "off", t, start, skip_padded)
    new, used = _fused(monkeypatch, "plan", t, start, skip_padded)
    assert not used_ref and used, "route_plan did not take the step"
    assert new.shape == ref.shape == (t, 256)
    np.testing.assert_array_equal(_u16(new), _u16(ref))
    if not skip_padded:
        prep, _ = _fused(monkeypatch, "prep", t, start)
        np.testing.assert_array_equal(_u16(new), _u16(prep))
