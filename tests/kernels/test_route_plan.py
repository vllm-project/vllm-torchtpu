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
"""The route plan kernel of the capacity exchange against the XLA ops it
replaces: `route_plan` with the owner and streamed destinations, the fp8
exchange's receive-row scales and the owner combine's `owner_plan`."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.megablox.route_plan import (
    RUN_SLOTS,
    local_route_plan,
    local_route_plan_supported,
)
from vllm_torchtpu.kernels.megablox.sc_dispatch import sender_region_rows
from vllm_torchtpu.layers.core import ragged_a2a_moe as ram

TOPK = 10


def gathered_words(rng, num_members, tp_size, num_tokens, local, *, routing):
    """Packed routing [D, K, S] (bf16 weights in the low half, a fifth of them
    zero, some subnormal or non-finite): ``uniform``, ``skewed`` (most routes
    on the first ranks), ``hot_rank`` (rank 0's experts first in every token),
    ``padded`` (uniform, the last tokens' ids -1 and weights 0) or ``repeated``
    (uniform, some tokens naming one expert three times)."""
    slots = num_members * tp_size * local
    count = num_members * num_tokens
    if routing in ("uniform", "padded", "repeated"):
        ids = np.stack([rng.permutation(slots)[:TOPK] for _ in range(count)])
    elif routing == "skewed":
        p = np.exp(-np.arange(slots) / (slots / 6))
        ids = np.stack(
            [
                rng.choice(slots, TOPK, replace=False, p=p / p.sum())
                for _ in range(count)
            ]
        )
    elif routing == "hot_rank":
        hot = min(TOPK, local)
        ids = np.stack([
            np.r_[rng.permutation(local)[:hot],
                  rng.permutation(np.arange(local, slots))[:TOPK - hot]]
            for _ in range(count)
        ])  # fmt: skip
    else:
        raise ValueError(routing)
    ids = ids.reshape(num_members, num_tokens, TOPK)
    weights = rng.integers(0x3000, 0x3F80, ids.shape)
    weights = np.where(rng.random(ids.shape) < 0.2, 0, weights)
    weights = np.where(rng.random(ids.shape) < 0.03, 0x0011, weights)  # subnormal
    weights = np.where(rng.random(ids.shape) < 0.03, 0x7FC0, weights)  # nan
    if routing == "padded":
        ids[:, -max(1, num_tokens // 6) :] = -1
        weights[:, -max(1, num_tokens // 6) :] = 0
    if routing == "repeated":
        again = rng.random(ids.shape[:2]) < 0.3
        for k in (2, 5):
            ids[..., k] = np.where(again, ids[..., 0], ids[..., k])
    words = (ids.astype(np.int64) << 16) | weights
    return np.swapaxes(words, 1, 2).astype(np.int32)


def reference(words, ep, fits, scale, *, local, tp_size, owner, rows, routes):
    """`route_plan` and the receive-row scale scatter of `_capacity_exchange`,
    with the receive rows the exchange plan gives."""
    num_members = words.shape[0]
    packed = jnp.swapaxes(words, 1, 2)
    ids = packed >> 16
    member_index = functools.partial(
        ram._member_index,
        ep_rank=ep,
        dp_size=num_members,
        tp_size=tp_size,
        local_num_experts=local,
    )
    need_in = (member_index(ids) == ep // tp_size).any(axis=2)
    recv_start = ram._exclusive_cumsum(need_in.sum(axis=1, dtype=jnp.int32), 0)
    in_row = recv_start[:, None] + jnp.cumsum(need_in, axis=1, dtype=jnp.int32) - 1
    if owner:
        dests = functools.partial(
            ram.owner_dests,
            dp_size=num_members,
            tp_size=tp_size,
            local_num_experts=local,
        )
    else:
        dests = functools.partial(
            ram.streamed_dests, member_index=member_index, dp_size=num_members
        )
    plan = ram.route_plan(
        ids,
        in_row,
        jnp.bool_(fits),
        jnp.array([ep * local], jnp.int32),
        dests,
        local_num_experts=local,
        routes=routes,
        rows=rows,
    )
    reach = ((ids >= 0) & (ids // local == ep)).any(axis=2)
    row_scale = (
        jnp.ones((rows + 1,), jnp.float32)
        .at[jnp.where(reach, in_row, rows)]
        .set(scale)[:rows]
    )
    return plan, row_scale


def check(words, ep, fits, scale, interpret, **kw):
    (token_sorted, group_sizes, dest_member, dest_row), row_scale = reference(
        words, ep, fits, scale, **kw
    )
    got = local_route_plan(
        words,
        jnp.array([ep], jnp.int32),
        jnp.array([int(fits)], jnp.int32),
        scale,
        local_num_experts=kw["local"],
        tp_size=kw["tp_size"],
        owner=kw["owner"],
        rows=kw["rows"],
        routes=kw["routes"],
        owner_plan=kw["owner"],
        interpret=interpret,
    )
    n = int(group_sizes.sum())
    np.testing.assert_array_equal(got.group_sizes, group_sizes, "group_sizes")
    np.testing.assert_array_equal(got.token_sorted, token_sorted, "token_sorted")
    # Past the sorted routes the readers take no destination.
    np.testing.assert_array_equal(got.dest_member[:n], dest_member[:n], "member")
    np.testing.assert_array_equal(got.dest_row[:n], dest_row[:n], "dest_row")
    # One destination row per route, a token's repeated experts included.
    dests = np.asarray(got.dest_member[:n]).astype(np.int64) << 32
    dests = dests | np.asarray(got.dest_row[:n])
    assert len(np.unique(dests)) == n, "repeated destinations"
    if fits:
        # A step that overflows lands no rows (the caller discards it).
        np.testing.assert_array_equal(
            np.asarray(got.row_scale).view(np.int32),
            np.asarray(row_scale).view(np.int32),
            "row_scale",
        )
    assert got.route_scale is None
    by_route = local_route_plan(
        words,
        jnp.array([ep], jnp.int32),
        jnp.array([int(fits)], jnp.int32),
        scale,
        local_num_experts=kw["local"],
        tp_size=kw["tp_size"],
        owner=kw["owner"],
        rows=kw["rows"],
        routes=kw["routes"],
        interpret=interpret,
        route_scale=True,
    )
    assert by_route.row_scale is None
    for name in ("token_sorted", "group_sizes", "dest_member", "dest_row"):
        np.testing.assert_array_equal(
            getattr(by_route, name), getattr(got, name), f"{name} by route"
        )
    want_route_scale = np.ones((kw["routes"],), np.float32)
    want_route_scale[:n] = np.asarray(row_scale)[np.asarray(token_sorted)[:n]]
    np.testing.assert_array_equal(
        np.asarray(by_route.route_scale).view(np.int32),
        want_route_scale.view(np.int32),
        "route_scale",
    )
    if not kw["owner"]:
        assert got.owner is None
        return
    num_members, _, num_tokens = words.shape
    ids, weights = ram._unpack_routes(jnp.swapaxes(words, 1, 2)[ep // kw["tp_size"]])
    want = ram.owner_plan(
        ids,
        weights,
        jnp.bool_(fits),
        ep,
        skip_padded_tokens=False,
        dtype=jnp.bfloat16,
        dp_size=num_members,
        tp_size=kw["tp_size"],
        local_num_experts=kw["local"],
    )
    for name, a, b in zip(want._fields, got.owner, want, strict=True):
        np.testing.assert_array_equal(
            np.asarray(a).view(np.int32), np.asarray(b).view(np.int32), name
        )
    # The owner tail waits, per owned token, for one row per position sent
    # from another rank: the rows the other ranks send here.
    tp_size = kw["tp_size"]
    owner = got.owner
    here = (np.asarray(owner.tp_rank) == ep % tp_size) & (
        np.asarray(owner.dp_pos) == ep // tp_size
    )
    landing = ((np.asarray(owner.sent) != 0) & ~here).sum()
    assert landing == int(owner.expected[0]) or not fits, "owner landing rows"


# (members, TP size, tokens per member, local experts): the 32-chip decode
# exchange (16 members x TP 4, 768 experts) at 48, 128 (a route's fields
# past 25 bits) and 32 tokens, and smaller ones.
LAYOUTS = [
    (16, 4, 48, 12),
    (16, 4, 128, 12),
    (16, 4, 32, 12),
    (16, 2, 20, 8),
    (2, 4, 92, 8),
    (4, 2, 24, 16),
    (8, 1, 128, 8),
]
ROUTINGS = ["uniform", "skewed", "hot_rank", "padded", "repeated"]


def _run(layout, routing, interpret, ranks):
    num_members, tp_size, num_tokens, local = layout
    rng = np.random.default_rng(num_members * 100 + num_tokens + len(routing))
    words = jnp.asarray(
        gathered_words(rng, num_members, tp_size, num_tokens, local, routing=routing)
    )
    scale = jnp.asarray(rng.random((num_members, num_tokens)), jnp.float32)
    rows = num_members * num_tokens
    for owner in (True, False):
        kw = dict(
            local=local,
            tp_size=tp_size,
            owner=owner,
            rows=rows,
            routes=rows * TOPK,
        )
        assert local_route_plan_supported(
            num_members=num_members,
            num_tokens=num_tokens,
            topk=TOPK,
            local_num_experts=local,
            tp_size=tp_size,
            rows=rows,
            owner=owner,
            owner_plan=owner,
        )
        for ep in ranks(num_members * tp_size, rng):
            check(words, ep, True, scale, interpret, **kw)
        check(words, 0, False, scale, interpret, **kw)


def _ranks(n, rng):
    return sorted({0, n - 1, int(rng.integers(n))})


@pytest.mark.parametrize("local_num_experts, supported", [(128, True), (256, False)])
def test_route_plan_kernel_takes_at_most_128_local_experts(
    local_num_experts, supported
):
    """The kernel counts each local expert's routes in one lane of a 128-lane
    row, so a layer with more local experts keeps the XLA route plan."""
    assert (
        local_route_plan_supported(
            num_members=2,
            num_tokens=32,
            topk=TOPK,
            local_num_experts=local_num_experts,
            tp_size=1,
            rows=64,
            owner=False,
        )
        is supported
    )


@pytest.mark.tpu_test
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("routing", ROUTINGS)
def test_route_plan_kernel_matches_the_xla_plan(layout, routing):
    """On TPU: the kernel's sorted routes, group sizes and receive-row scales
    equal the XLA ops' bitwise, at three ranks and on a step that overflows:
    owner and streamed destinations, routing skewed onto a few ranks or
    every route of a token on one, and tokens naming an expert more than
    once (equal sort keys)."""
    if jax.default_backend() != "tpu":
        pytest.skip("needs a TPU")
    _run(layout, routing, False, _ranks)


@pytest.mark.cpu_test
@pytest.mark.parametrize("routing", ["uniform", "repeated"])
def test_route_plan_kernel_matches_the_xla_plan_interpreted(routing):
    """Interpret mode, a small layout."""
    _run((2, 4, 12, 8), routing, True, lambda n, rng: [0, n - 1])


def _region_runs(words, ep, *, local):
    """The (start, length, landing row) of each (sender, local expert) run of
    receiver ``ep``'s route order in sender regions, [3, RUN_SLOTS,
    RUN_SLOTS], and the senders with no route."""
    num_members, topk, num_tokens = words.shape
    ids = words >> 16
    expert = ids - ep * local
    computed = (expert >= 0) & (expert < local)
    length = np.zeros((RUN_SLOTS, RUN_SLOTS), np.int64)
    for e in range(local):
        length[:num_members, e] = (computed & (expert == e)).sum(axis=(1, 2))
    order = length.T.reshape(-1)  # (e, s) order
    start = (np.cumsum(order) - order).reshape(RUN_SLOTS, RUN_SLOTS).T
    region = sender_region_rows(num_tokens, topk)
    land = np.arange(RUN_SLOTS)[:, None] * region + np.cumsum(length, 1) - length
    silent = int(np.sum(length[:num_members].sum(axis=1) == 0))
    return np.stack([start, length, land]), silent


def _run_regions(layout, routing, interpret, ranks):
    num_members, tp_size, num_tokens, local = layout
    rng = np.random.default_rng(num_members * 50 + num_tokens + len(routing))
    words = jnp.asarray(
        gathered_words(rng, num_members, tp_size, num_tokens, local, routing=routing)
    )
    scale = jnp.asarray(rng.random((num_members, num_tokens)), jnp.float32)
    rows = num_members * num_tokens
    kw = dict(
        local_num_experts=local,
        tp_size=tp_size,
        owner=True,
        rows=rows,
        routes=rows * TOPK,
        owner_plan=True,
        route_scale=True,
        interpret=interpret,
    )
    for ep in ranks(num_members * tp_size, rng):
        args = (words, jnp.array([ep], jnp.int32), jnp.array([1], jnp.int32), scale)
        got = local_route_plan(*args, sender_regions=True, **kw)
        base = local_route_plan(*args, **kw)
        where = f"rank {ep}"
        # The route plan itself is unchanged.
        for name in set(base._fields) - {"runs", "sentinels"}:
            a, b = getattr(got, name), getattr(base, name)
            for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
                np.testing.assert_array_equal(
                    np.asarray(x).view(np.int32), np.asarray(y).view(np.int32), name
                )
        want, silent = _region_runs(np.asarray(words), ep, local=local)
        runs = np.asarray(got.runs)[: 3 * RUN_SLOTS**2].reshape(want.shape)
        live = want[1] > 0
        np.testing.assert_array_equal(runs[1], want[1], where)
        np.testing.assert_array_equal(runs[0][live], want[0][live], where)
        np.testing.assert_array_equal(runs[2][live], want[2][live], where)
        assert int(got.sentinels[0]) == silent, where
        # Each run covers its expert's routes from its sender, in order.
        assert want[1].sum() == int(got.group_sizes.sum()), where


@pytest.mark.tpu_test
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("routing", ROUTINGS)
def test_route_plan_kernel_maps_sender_regions(layout, routing):
    """On TPU: with sender regions, each (sender, local expert) run of the
    route order has its start, length and landing row in the sender's
    region, and the senders with no route here are counted; the route plan's
    other arrays are bitwise unchanged."""
    if jax.default_backend() != "tpu":
        pytest.skip("needs a TPU")
    _run_regions(layout, routing, False, _ranks)


@pytest.mark.cpu_test
@pytest.mark.parametrize("routing", ["uniform", "repeated"])
def test_route_plan_kernel_maps_sender_regions_interpreted(routing):
    """Interpret mode, a small layout."""
    _run_regions((2, 4, 12, 8), routing, True, lambda n, rng: [0, n - 1])
