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
"""moe_route_select (interpret mode) against the chain it replaces: the
biased top-k kernel, renorm, padding mask, skip-padded ids, replica moves."""

import numpy as np
import pytest

pytest.importorskip("jax")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from vllm_torchtpu.kernels import moe_replica_assign as mra  # noqa: E402
from vllm_torchtpu.kernels import moe_route_select as mrs  # noqa: E402
from vllm_torchtpu.kernels.router_topk import select_values  # noqa: E402

EP, LOCAL, REDUNDANT, TOPK, SCALE = 8, 16, 2, 4, 2.0
SLOTS = LOCAL + REDUNDANT
KW = dict(topk=TOPK, scale=SCALE, ep=EP, local=LOCAL, slots=SLOTS)


def _chain(logits, bias, padding, moves, cost=False):
    scores = jax.nn.sigmoid(logits)
    w, ids = select_values(scores + bias[None, :], scores, TOPK, interpret=True)
    # IEEE f32 in numpy, with the row sum in the order XLA's 4-wide reduce
    # adds on tpu7x (the device checks): XLA on CPU adds left to right and
    # may rewrite the divide, 1 ulp apart on some rows.
    w = np.asarray(w, np.float32)
    total = (w[:, 0:1] + w[:, 2:3]) + (w[:, 1:2] + w[:, 3:4])
    w = w / np.maximum(total, np.float32(1e-20)) * np.float32(SCALE)
    w = jnp.asarray(w).astype(jnp.bfloat16)
    w = jnp.where(padding[:, None] != 0, jnp.zeros_like(w), w)
    ids = jnp.where(w != 0, ids, -1)
    phys = mra.replica_moves(
        ids,
        moves,
        num_experts=EP * LOCAL,
        ep=EP,
        local=LOCAL,
        slots=SLOTS,
        cost=cost,
        interpret=True,
    )
    return w, phys


def _moves(rng):
    rep, phys = [], []
    for r in range(EP):
        for j in range(REDUNDANT):
            e = int(rng.integers(0, EP * LOCAL))
            while e // LOCAL == r:
                e = int(rng.integers(0, EP * LOCAL))
            rep.append(e)
            phys.append(r * SLOTS + LOCAL + j)
    return jnp.asarray(mra.moves_table(rep, phys, EP, REDUNDANT), jnp.int32)


def _inputs(t, seed, *, hot=0.0, pad_rows=0, ties=False):
    rng = np.random.default_rng(seed)
    logits = rng.normal(0, 1, (t, EP * LOCAL)).astype(np.float32)
    logits[:, rng.choice(EP * LOCAL, 8, replace=False)] += hot
    logits = jnp.asarray(logits)
    if ties:  # equal biased scores: the lowest id must win
        logits = jnp.round(logits * 2) / 2
    bias = jnp.asarray(rng.normal(0, 0.05, EP * LOCAL).astype(np.float32))
    if ties:
        bias = jnp.zeros_like(bias)
    padding = (jnp.arange(t) >= t - pad_rows).astype(jnp.int32)
    return logits, bias, padding, _moves(rng)


def _assert_same(w0, p0, w1, p1):
    bits = [np.asarray(w).view(np.uint16) for w in (w1, w0)]
    np.testing.assert_array_equal(*bits)
    np.testing.assert_array_equal(np.asarray(p1), np.asarray(p0))


@pytest.mark.parametrize("t", [8, 16, 48, 128, 192, 320, 512])
@pytest.mark.parametrize("hot", [0.0, 2.0])
def test_matches_chain(t, hot):
    args = _inputs(t, t + int(hot), hot=hot, pad_rows=min(5, t // 4))
    w0, p0 = _chain(*args)
    w1, p1 = mrs.route_select(*args, interpret=True, **KW)
    _assert_same(w0, p0, w1, p1)


def test_moves_and_ties_exercised():
    args = _inputs(192, 3, hot=3.0, pad_rows=7, ties=True)
    w0, p0 = _chain(*args)
    w1, p1 = mrs.route_select(*args, interpret=True, **KW)
    moved = (np.asarray(p0) >= 0) & (np.asarray(p0) % SLOTS >= LOCAL)
    assert moved.any(), "no route took a replica copy: the walk is untested"
    assert (np.asarray(p0)[-7:] == -1).all()
    _assert_same(w0, p0, w1, p1)


def test_supported():
    assert mrs.supported(192, 128, 4)
    assert not mrs.supported(192, 128, 8)
    assert not mrs.supported(1024, 128, 4)
    assert not mrs.supported(12, 128, 4)
    assert not mrs.supported(192, 256, 4)


def _assert_plan(want, got):
    assert len(got) == 4
    for name, a, b in zip(("sizes", "revert_t", "weights", "valid"), want, got):
        assert a.shape == b.shape, name
        np.testing.assert_array_equal(
            np.asarray(a).view(np.uint16) if a.dtype == jnp.bfloat16 else np.asarray(a),
            np.asarray(b).view(np.uint16) if b.dtype == jnp.bfloat16 else np.asarray(b),
            err_msg=name,
        )


def _fold(w, phys, start):
    from vllm_torchtpu.kernels.megablox import moe_route_plan as mrp

    return mrp.fold_plan(
        phys, w, start, num_experts=SLOTS, skip_padded=True, interpret=True
    )


@pytest.mark.parametrize("t", [16, 48, 128, 192, 320, 512])
@pytest.mark.parametrize("rank", [0, 3, 7])
def test_fold_plan_matches_chain(t, rank):
    args = _inputs(t, 100 * t + rank, hot=3.0, pad_rows=min(5, t // 4))
    start = jnp.int32(rank * SLOTS)
    w0, p0 = _chain(*args)
    want = _fold(w0, p0, start)
    got = mrs.route_select(
        *args, experts_start=start, groups=SLOTS, interpret=True, **KW
    )
    _assert_plan(want, got)


def test_fold_plan_with_replica_hits():
    """A rank whose replica slots take moved experts: the plan's sizes and
    rows follow the walk, not the native placement."""
    args = _inputs(192, 11, hot=4.0, pad_rows=3)
    w0, p0 = _chain(*args)
    p0 = np.asarray(p0)
    ranks = sorted({int(x) // SLOTS for x in p0[(p0 >= 0) & (p0 % SLOTS >= LOCAL)]})
    assert ranks, "no route took a replica copy"
    start = jnp.int32(ranks[0] * SLOTS)
    want = _fold(w0, jnp.asarray(p0), start)
    got = mrs.route_select(
        *args, experts_start=start, groups=SLOTS, interpret=True, **KW
    )
    assert int(np.asarray(want[0])[LOCAL:].sum()) > 0
    _assert_plan(want, got)


def _router_inputs(t, seed, hidden=1024):
    rng = np.random.default_rng(seed)
    rows = jnp.asarray(rng.normal(0, 1, (t, hidden)), jnp.bfloat16)
    gate = jnp.asarray(rng.normal(0, 0.05, (EP * LOCAL, hidden)), jnp.bfloat16)
    return rows, gate


@pytest.mark.parametrize("t", [16, 128, 448])
def test_router_in_kernel(t):
    """The gate stage: the chain fed with the same bf16 product the kernel
    takes (its equality with XLA's widened dot is a device property)."""
    rows, gate = _router_inputs(t, t)
    _, bias, padding, moves = _inputs(t, t + 1, pad_rows=min(5, t // 4))
    logits = jax.lax.dot_general(
        rows, gate, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
    )
    start = jnp.int32(2 * SLOTS)
    w0, p0 = _chain(logits, bias, padding, moves)
    want = _fold(w0, p0, start)
    w1, p1 = mrs.route_select(
        rows, bias, padding, moves, gate=gate, interpret=True, **KW
    )
    _assert_same(w0, p0, w1, p1)
    got = mrs.route_select(
        rows,
        bias,
        padding,
        moves,
        gate=gate,
        experts_start=start,
        groups=SLOTS,
        interpret=True,
        **KW,
    )
    _assert_plan(want, got)


def _rank_costs(phys, t):
    """Each rank's summed `move_costs` of the experts it computes."""
    p = np.asarray(phys).reshape(-1)
    p = p[p >= 0]
    slots_, rows = np.unique(p, return_counts=True)
    w = np.asarray(mra.move_costs(jnp.asarray(rows), t))
    out = np.zeros(EP, np.int64)
    np.add.at(out, slots_ // SLOTS, w)
    return out


@pytest.mark.parametrize("t", [16, 128, 192, 512])
def test_cost_walk_matches_chain(t):
    """TPU_MOE_REPLICA_ASSIGN_COST: the kernel's row-weighted walk is the
    chain's (replica_moves with cost)."""
    args = _inputs(t, 7 * t, hot=3.0, pad_rows=min(5, t // 4))
    w0, p0 = _chain(*args, cost=True)
    w1, p1 = mrs.route_select(*args, cost=True, interpret=True, **KW)
    _assert_same(w0, p0, w1, p1)
    start = jnp.int32(3 * SLOTS)
    got = mrs.route_select(
        *args, experts_start=start, groups=SLOTS, cost=True, interpret=True, **KW
    )
    _assert_plan(_fold(w0, p0, start), got)


def test_cost_walk_no_busier_than_count_walk_below_17_rows():
    """With every expert under 17 rows each weighs the same; over these steps
    the row-weighted walk's extra (tie, second-pass) moves leave the busiest
    ranks no busier than the count walk's."""
    busiest = np.zeros(2, np.int64)
    for seed in range(8):
        args = _inputs(16, seed, hot=3.0)
        for j, cost in enumerate((False, True)):
            busiest[j] += _rank_costs(_chain(*args, cost=cost)[1], 16).max()
    assert busiest[1] <= busiest[0]


def test_cost_walk_moves_heavy_experts():
    """With many-row hot experts the row-weighted walk moves other experts
    than the count walk and leaves the busiest rank less to compute."""
    t = 512
    args = _inputs(t, 9, hot=4.0)
    _, p0 = _chain(*args)
    _, p1 = _chain(*args, cost=True)
    p0, p1 = np.asarray(p0), np.asarray(p1)
    assert (p0 != p1).any()
    assert _rank_costs(p1, t).max() < _rank_costs(p0, t).max()
    _, q1 = mrs.route_select(*args, cost=True, interpret=True, **KW)
    np.testing.assert_array_equal(np.asarray(q1), p1)


def test_move_costs_table():
    rows = jnp.asarray([0, 1, 16, 17, 32, 33, 48, 49, 64, 65, 200])
    np.testing.assert_array_equal(
        np.asarray(mra.move_costs(rows, 512)), [0, 8, 8, 9, 9, 12, 12, 16, 16, 16, 32]
    )
    np.testing.assert_array_equal(
        np.asarray(mra.move_costs(rows, 128)), [0, 8, 8, 9, 9, 17, 17, 17, 17, 29, 58]
    )
    np.testing.assert_array_equal(
        np.asarray(mra.move_costs(rows.astype(jnp.float32), 512)),
        [0, 8, 8, 9, 9, 12, 12, 16, 16, 16, 32],
    )
    assert mra.max_move_cost(512) == 64 and mra.max_move_cost(128) == 29


@pytest.mark.parametrize("t", [128, 512])
def test_cost_walk_reference_matches_kernel(t):
    """replica_moves' CPU reference and its scalar kernel make the same
    row-weighted moves."""
    logits, bias, padding, moves = _inputs(t, 3 * t, hot=4.0)
    scores = jax.nn.sigmoid(logits)
    _, ids = select_values(scores + bias[None, :], scores, TOPK, interpret=True)
    kw = dict(num_experts=EP * LOCAL, ep=EP, local=LOCAL, slots=SLOTS, cost=True)
    ref = mra.replica_moves(ids, moves, **kw)
    got = mra.replica_moves(ids, moves, interpret=True, **kw)
    np.testing.assert_array_equal(np.asarray(ref), np.asarray(got))
