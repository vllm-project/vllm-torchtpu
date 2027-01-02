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
"""Exchange options of the ragged all-to-all EP MoE that must not change any
output bit: each against the same exchange without it. No output bit depends
on the receive rows the row gather leaves unwritten either."""

import functools
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh

from tests.models.qwen3_5.experimental.ops.ragged_a2a_test_utils import (
    capacity_branch,
    capacity_checks,
    exchange_collective_id,
    fill_receive_buffers,
    poison_other_exchange,
    scatter_kernel,
)
from vllm_torchtpu.layers.core.fused_moe_gmm import (
    quantize_to_native_fp4_kmajor,
)
from vllm_torchtpu.models.qwen3_5.experimental.ops import ragged_a2a_core as ram
from vllm_torchtpu.models.qwen3_5.experimental.ops.exchange_gmm import (
    resolve_onehot_permute_threshold,
    scatter_route_plan,
)
from vllm_torchtpu.models.qwen3_5.experimental.ops.ragged_a2a_core import (
    DP_AXIS,
    TP_AXIS,
    _member_index,
    owner_dests,
    owner_order,
    owner_plan,
    ragged_a2a_moe,
    route_order,
    route_plan,
    streamed_dests,
)

HIDDEN = 2048
INTER = 512

# Each option set is compared against the same call without it.
OPTIONS = {
    "sorted_plan": dict(sorted_plan=True),
}
# (option, combine) pairs: the sorted plan only acts with the streamed or owner
# combine.
CASES = [(option, "owner") for option in OPTIONS] + [
    ("sorted_plan", "streamed"),
]
# Base outputs by (layout, combine): computed once for every option.
_BASE = {}
# The row copy kernels act on the sorted plan's path.
OPTIONS["row_gather"] = dict(sorted_plan=True, row_gather=True)
OPTIONS["row_scatter"] = dict(sorted_plan=True, row_scatter=True)
OPTIONS["row_copy"] = dict(sorted_plan=True, row_gather=True, row_scatter=True)
CASES += [
    (option, combine)
    for option in ("row_gather", "row_scatter", "row_copy")
    for combine in ("owner", "streamed")
]
# The one-shot routing all-gather moves the same words, alone and with the
# sorted plan and the row copies (the owner tail only with the owner combine).
OPTIONS["routing_dma"] = dict(routing_dma=True)
OPTIONS["routing_dma_plan_copies"] = dict(
    sorted_plan=True, row_gather=True, row_scatter=True, routing_dma=True
)
OPTIONS["routing_dma_owner_tail"] = dict(
    OPTIONS["routing_dma_plan_copies"], owner_tail=True
)
CASES += [("routing_dma", "owner"), ("routing_dma_owner_tail", "owner")] + [
    ("routing_dma_plan_copies", combine) for combine in ("owner", "streamed")
]
# The row scatter's send index summed with the send rows on the minor axis,
# alone with the row scatter and with the sorted plan, the row copies and the
# routing all-gather.
OPTIONS["send_index_rows_minor"] = dict(
    OPTIONS["row_scatter"], send_index_rows_minor=True
)
OPTIONS["send_index_rows_minor_plan_copies"] = dict(
    OPTIONS["routing_dma_plan_copies"], send_index_rows_minor=True
)
CASES += [
    (option, combine)
    for option in ("send_index_rows_minor", "send_index_rows_minor_plan_copies")
    for combine in ("owner", "streamed")
]
# The plan kernel computes the capacity exchange's plan, with the sorted plan
# alone and with the served options (the owner tail only with the owner combine).
OPTIONS["plan_kernel"] = dict(sorted_plan=True, plan_kernel=True)
OPTIONS["plan_kernel_served"] = dict(
    OPTIONS["send_index_rows_minor_plan_copies"], plan_kernel=True
)
OPTIONS["plan_kernel_owner_tail"] = dict(OPTIONS["plan_kernel_served"], owner_tail=True)
CASES += [
    (option, combine)
    for option in ("plan_kernel", "plan_kernel_served")
    for combine in ("owner", "streamed")
] + [("plan_kernel_owner_tail", "owner")]
# The kernel each option adds to the lowered program.
KERNELS = {
    "row_gather": "row_copy_gather",
    "row_scatter": "row_copy_send",
    "routing_dma": "dma_all_gather",
}
# The receive (gather) and send (scatter) buffer rows of the row copy kernels
# in a lowered program.
ROW_COPY_ROWS = {
    "row_gather": re.compile(r"row_copy_gather-p_\d+-r_(\d+)-"),
    "row_scatter": re.compile(r"row_copy_send-s_\d+-r_(\d+)-"),
}


def _row_copy_buffers(text):
    """The buffer rows of each row copy kernel (`ROW_COPY_ROWS`) in the
    lowered program ``text``, as strings."""
    return {flag: set(pattern.findall(text)) for flag, pattern in ROW_COPY_ROWS.items()}


def _routing(rng, dp_size, num_tokens, num_experts, topk, skew):
    p = np.ones(num_experts)
    if skew:
        p[: num_experts // 8] = 20.0
    p = p / p.sum()
    ids = np.stack(
        [
            rng.choice(num_experts, topk, replace=False, p=p)
            for _ in range(dp_size * num_tokens)
        ]
    ).reshape(dp_size, num_tokens, topk)
    weights = rng.uniform(0.01, 1.0, size=ids.shape).astype(np.float32)
    return ids.astype(np.int32), weights


@pytest.mark.parametrize("combine", ["owner", "streamed"])
@pytest.mark.parametrize(
    "dp_size,tp_size,num_tokens,local,topk,skew,padded,capacity",
    [
        (8, 4, 96, 16, 10, False, False, True),  # dp8 x tp4, capacity
        (8, 4, 96, 16, 10, True, True, True),
        (8, 4, 22, 16, 10, False, False, False),
        (2, 4, 92, 64, 10, False, False, False),  # dp2 x tp4, full size
        (4, 2, 24, 8, 2, True, True, True),
        (8, 1, 13, 8, 10, False, True, True),
    ],
)
def test_route_plan_matches_the_received_rows_plan(
    combine, dp_size, tp_size, num_tokens, local, topk, skew, padded, capacity
):
    """`route_plan` from the gathered routing gives the expert kernel the
    routes `scatter_route_plan` derives from the received rows: same rows,
    destinations and group sizes, in the same order, on every rank."""
    rng = np.random.default_rng(dp_size * 1000 + num_tokens + 7 * skew)
    num_experts = dp_size * tp_size * local
    ids, weights = _routing(rng, dp_size, num_tokens, num_experts, topk, skew)
    ids[0, 1, topk - 1] = -1
    if padded:
        weights[:, -3:] = 0
        weights[1, 0, topk - 1] = np.nan
    w_bf16 = jnp.asarray(weights, jnp.bfloat16)
    gathered = jnp.asarray(ids)
    mesh = dict(dp_size=dp_size, tp_size=tp_size, local_num_experts=local)
    for ep_rank in range(dp_size * tp_size):
        dp_pos = ep_rank // tp_size
        member_index = functools.partial(
            _member_index,
            ep_rank=jnp.int32(ep_rank),
            dp_size=dp_size,
            tp_size=tp_size,
            local_num_experts=local,
        )
        es = jnp.asarray([ep_rank * local], jnp.int32)
        need_in = np.asarray((member_index(gathered) == dp_pos).any(axis=2))
        # Received rows: the sources in DP order, each in its token order;
        # capacity buffers are filled without gaps, full-size ones by region.
        sources = [(s, t) for s in range(dp_size) for t in range(num_tokens)]
        in_row = np.zeros((dp_size, num_tokens), np.int32)
        if capacity:
            rows = int(need_in.sum()) + 5
            got_rows = [(s, t) for s, t in sources if need_in[s, t]]
            for r, (s, t) in enumerate(got_rows):
                in_row[s, t] = r
            row_of = dict(enumerate(got_rows))
        else:
            rows = dp_size * num_tokens
            row_of = {}
            for s in range(dp_size):
                pos = np.cumsum(need_in[s]) - 1
                for t in range(num_tokens):
                    in_row[s, t] = s * num_tokens + pos[t]
                    if need_in[s, t]:
                        row_of[int(in_row[s, t])] = (s, t)
        recv_ids = np.full((rows, topk), -1, np.int32)
        recv_w = np.zeros((rows, topk), np.float32)
        sender_member = np.zeros(rows, np.int32)
        sender_token = np.zeros(rows, np.int32)
        for r, (s, t) in row_of.items():
            recv_ids[r] = ids[s, t]
            recv_w[r] = np.asarray(w_bf16[s, t].astype(jnp.float32))
            sender_member[r], sender_token[r] = s, t
        recv_ids_j = jnp.asarray(recv_ids)
        if combine == "owner":
            blk = -(-num_tokens // tp_size)
            row_member = sender_member * tp_size + sender_token // blk
            row_dest = (
                np.asarray(owner_order(recv_ids_j, **mesh)) * blk
                + (sender_token % blk)[:, None]
            )
            dests = functools.partial(owner_dests, **mesh)
        else:
            in_group = member_index(recv_ids_j) < dp_size
            row_dest = (
                np.asarray(route_order(recv_ids_j, in_group)) * num_tokens
                + sender_token[:, None]
            )
            row_member = sender_member
            dests = functools.partial(
                streamed_dests, member_index=member_index, dp_size=dp_size
            )
        routes = rows * topk if not capacity else int(rows * topk * 0.6) // 8 * 8
        num_local = int(
            ((ids >= ep_rank * local) & (ids < (ep_rank + 1) * local)).sum()
        )
        routes = max(routes, num_local)
        want = scatter_route_plan(
            jnp.asarray(recv_w, jnp.bfloat16),
            recv_ids_j,
            es[0],
            jnp.asarray(row_member, jnp.int32),
            jnp.asarray(row_dest, jnp.int32),
            local_num_experts=local,
            topk=topk,
            skip_padded_tokens=padded,
            max_local_routes=routes,
            dtype=jnp.bfloat16,
        )
        got = route_plan(
            gathered,
            jnp.asarray(in_row),
            jnp.bool_(True),
            es,
            dests,
            local_num_experts=local,
            routes=routes,
            rows=rows,
            gathered_weights=w_bf16 if padded else None,
        )
        want = [np.asarray(a) for a in want]
        got = [np.asarray(a) for a in got]
        np.testing.assert_array_equal(got[1], want[1])
        n = int(want[1].sum())
        for g, w in zip(got[:1] + got[2:], want[:1] + want[2:]):
            assert g.shape == w.shape
            np.testing.assert_array_equal(g[:n], w[:n])
        assert (got[0][n:] == rows).all()


def test_route_plan_has_no_routes_when_the_step_does_not_fit():
    rng = np.random.default_rng(5)
    ids, _ = _routing(rng, 8, 24, 512, 10, False)
    mesh = dict(dp_size=8, tp_size=4, local_num_experts=16)
    got = route_plan(
        jnp.asarray(ids),
        jnp.zeros((8, 24), jnp.int32),
        jnp.bool_(False),
        jnp.asarray([32], jnp.int32),
        functools.partial(owner_dests, **mesh),
        local_num_experts=16,
        routes=128,
        rows=96,
    )
    assert int(np.asarray(got[1]).sum()) == 0
    assert (np.asarray(got[0]) == 96).all()


@pytest.mark.parametrize("recv_rows", [1 << 14, 1 << 20])
def test_route_plan_wide_destinations_match_one_key(recv_rows):
    """Destinations too wide for one sort key ride the sort as a packed payload
    (2**14 receive rows) or as separate operands (2**20), with the same
    result for what the expert kernel reads: the sorted rows, past-the-end
    row sentinels included, the group sizes and the routed rows'
    destinations (it reads no others). This rank's experts are cold (the skew
    heats experts 0..63), so its routes fill only part of the sorted rows."""
    rng = np.random.default_rng(6)
    ids, _ = _routing(rng, 8, 96, 512, 10, True)
    mesh = dict(dp_size=8, tp_size=4, local_num_experts=16)
    # Distinct receive rows per (source, token), as the exchange assigns them.
    in_row = jnp.asarray(np.arange(8 * 96).reshape(8, 96), jnp.int32)

    def wide(gathered_ids, computed):
        member, row, members, _ = owner_dests(gathered_ids, computed, **mesh)
        return member, row, members, recv_rows

    args = (jnp.asarray(ids), in_row, jnp.bool_(True), jnp.asarray([64], jnp.int32))
    kw = dict(local_num_experts=16, routes=512, rows=8 * 96)
    one_key = route_plan(*args, functools.partial(owner_dests, **mesh), **kw)
    got = route_plan(*args, wide, **kw)
    one_key, got = [np.asarray(a) for a in one_key], [np.asarray(a) for a in got]
    np.testing.assert_array_equal(got[0], one_key[0])
    np.testing.assert_array_equal(got[1], one_key[1])
    routed = int(got[1].sum())
    assert 0 < routed < kw["routes"]
    for a, b in zip(one_key[2:], got[2:]):
        np.testing.assert_array_equal(b[:routed], a[:routed])
    assert (got[0][:routed] < kw["rows"]).all()
    assert (got[0][routed:] == kw["rows"]).all()


@pytest.mark.cpu_test
@pytest.mark.parametrize("skip", [False, True])
def test_repeated_experts_get_their_own_positions(skip):
    """Tokens naming their first expert three times, one of those routes with
    weight 0 for half of them: `owner_order` and `route_order` give every
    route of a token its own position, a repeated expert's routes in a row,
    the computed ones first (with ``skip``, padded routes skipped) and each
    by k (`route_order`: experts of the DP group; it orders the others by k);
    `owner_dests` and `streamed_dests` give every route its own destination
    row, the one its `owner_order` / `route_order` position names; and
    `owner_plan` expects one landing row per position another rank sends."""
    dp_size, tp_size, num_tokens, local, topk = 4, 2, 24, 8, 10
    mesh = dict(dp_size=dp_size, tp_size=tp_size, local_num_experts=local)
    rng = np.random.default_rng(12)
    num_experts = dp_size * tp_size * local
    ids, weights = _routing(rng, dp_size, num_tokens, num_experts, topk, False)
    again = rng.random(ids.shape[:2]) < 0.4
    drop = again & (rng.random(again.shape) < 0.5)
    for k in (2, 5):
        ids[..., k] = np.where(again, ids[..., 0], ids[..., k])
    weights[..., 2] = np.where(drop, 0, weights[..., 2])
    w = jnp.asarray(weights, jnp.bfloat16)
    computed = w != 0 if skip else None
    # A repeated expert's routes in order: 0, 5, 2 when route 2 is skipped,
    # else 0, 2, 5.
    late = drop if skip else np.zeros_like(drop)
    want_order = np.where(late[..., None], [0, 5, 2], [0, 2, 5])
    flat = (-1, topk)

    def check_order(order, tokens):
        order = np.asarray(order).reshape(ids.shape)
        assert (np.sort(order, axis=-1) == np.arange(topk)).all(), "not a permutation"
        repeated = np.take_along_axis(order, want_order, axis=-1)[tokens]
        assert (np.diff(repeated, axis=-1) == 1).all(), "repeated routes out of order"

    blk = -(-num_tokens // tp_size)
    t = np.arange(num_tokens)

    def check_dests(member, row, order, stride, name):
        # Each route of token t at row ``order * stride + t % stride`` of its
        # member, ``order`` [D * S, K] being where the combine reads it.
        order = np.moveaxis(np.asarray(order).reshape(ids.shape), -1, 0)
        want_row = order * stride + t % stride
        np.testing.assert_array_equal(np.asarray(row), want_row, err_msg=name)
        dest = np.broadcast_to(np.asarray(member), row.shape) * (1 << 20)
        dest = dest + np.asarray(row)
        assert len(np.unique(dest)) == dest.size, f"{name} destinations repeat"

    gathered = jnp.asarray(ids)
    flat_computed = None if computed is None else computed.reshape(flat)
    order = owner_order(gathered.reshape(flat), flat_computed, **mesh)
    check_order(order, again)
    k_major = jnp.moveaxis(gathered, -1, 0)
    k_computed = None if computed is None else jnp.moveaxis(computed, -1, 0)
    member, row, _, _ = owner_dests(k_major, k_computed, **mesh)
    check_dests(member, row, order, blk, "owner")
    for ep_rank in range(dp_size * tp_size):
        member_index = functools.partial(
            _member_index,
            ep_rank=jnp.int32(ep_rank),
            dp_size=dp_size,
            tp_size=tp_size,
            local_num_experts=local,
        )
        in_group = member_index(gathered) < dp_size
        order = route_order(
            gathered.reshape(flat), in_group.reshape(flat), flat_computed
        )
        check_order(order, again & np.asarray(in_group[..., 0]))
        member, row, _, _ = streamed_dests(
            k_major, k_computed, member_index=member_index, dp_size=dp_size
        )
        check_dests(member, row, order, num_tokens, "streamed")
        dp_pos = ep_rank // tp_size
        plan = owner_plan(
            gathered[dp_pos],
            w[dp_pos],
            jnp.bool_(True),
            ep_rank,
            skip_padded_tokens=skip,
            dtype=jnp.bfloat16,
            **mesh,
        )
        here = (np.asarray(plan.tp_rank) == ep_rank % tp_size) & (
            np.asarray(plan.dp_pos) == dp_pos
        )
        landing = ((np.asarray(plan.sent) != 0) & ~here).sum()
        assert landing == int(plan.expected[0]), (ep_rank, landing, plan.expected)


def _require_eight_tpu_devices():
    devices = jax.devices()
    if devices[0].platform != "tpu" or len(devices) < 8:
        pytest.skip("needs 8 TPU devices")
    return devices[:8]


def _inputs(num_ranks, tp_size, num_tokens, num_experts, *, topk, skew, seed=0):
    key = jax.random.key(seed * 1000 + num_ranks * 100 + num_tokens + skew)
    kx, kl, k1, k2 = jax.random.split(key, 4)
    engines = num_ranks // tp_size
    x = (jax.random.normal(kx, (engines, 1, num_tokens, HIDDEN)) / 4).astype(
        jnp.bfloat16
    )
    x = jnp.broadcast_to(x, (engines, tp_size, num_tokens, HIDDEN)).reshape(-1, HIDDEN)
    logits = jax.random.normal(kl, (engines, 1, num_tokens, num_experts))
    if skew:
        local = num_experts // num_ranks
        owner_dp = (jnp.arange(num_experts) // local) // tp_size
        logits = logits + jnp.where(owner_dp == 0, 4.0, 0.0)
    logits = jnp.broadcast_to(logits, (engines, tp_size, num_tokens, num_experts))
    weights, ids = jax.lax.top_k(jax.nn.softmax(logits.reshape(-1, num_experts)), topk)
    w1 = jax.random.normal(k1, (num_experts, HIDDEN, 2 * INTER)) / 8
    w2 = jax.random.normal(k2, (num_experts, INTER, HIDDEN)) / 8
    w1, s1 = quantize_to_native_fp4_kmajor(w1, 256, pack=False)
    w2, s2 = quantize_to_native_fp4_kmajor(w2, 256, pack=False)
    es = jnp.arange(num_ranks, dtype=jnp.int32) * (num_experts // num_ranks)
    return x, w1, w2, s1, s2, weights.astype(jnp.bfloat16), ids.astype(jnp.int32), es


@pytest.mark.timeout(900, method="thread")
@pytest.mark.multichip
@pytest.mark.parametrize("option,combine", CASES)
# The last column: the exchange the step's result comes from, as
# `capacity_branch` names it. Under uniform routing every rank's rows sit at
# least 4.9 and its routes at least 10 standard deviations below the
# "capacity" layouts' sizes. The skewed routing puts nearly every top-2 route
# on rank 0's experts: rank 0 receives all 96 token rows, twice the capacity
# rows.
@pytest.mark.parametrize(
    "dp_size,tp_size,num_tokens,topk,factor,route_factor,skew,padded,branch",
    [
        (8, 1, 24, 10, 1.15, 1.5, False, False, "capacity"),
        (8, 1, 24, 10, 1.15, 1.5, False, True, "capacity"),
        (8, 1, 12, 2, 2.0, 0.0, True, False, "overflow"),  # skewed
        (4, 2, 48, 10, 1.15, 1.5, False, False, "capacity"),
        (2, 4, 92, 10, 2.5, 3.0, False, False, "full"),  # dp2 x tp4
    ],
)
def test_option_keeps_every_output_bit(
    monkeypatch,
    option,
    combine,
    dp_size,
    tp_size,
    num_tokens,
    topk,
    factor,
    route_factor,
    skew,
    padded,
    branch,
):
    devices = _require_eight_tpu_devices()
    mesh = Mesh(np.asarray(devices).reshape(dp_size, tp_size), (DP_AXIS, TP_AXIS))
    x, w1, w2, s1, s2, weights, ids, es = _inputs(
        8, tp_size, num_tokens, 64, topk=topk, skew=skew
    )
    if padded:
        weights = weights.reshape(8, num_tokens, topk).at[:, -5:].set(0)
        weights = weights.reshape(-1, topk)
    stacked = tuple(
        a.reshape(dp_size, tp_size, -1, *a.shape[1:])
        for a in (x, w1, w2, s1, s2, weights, ids, es)
    )
    common = dict(
        mesh=mesh,
        topk=topk,
        activation="silu",
        use_sparse_core=True,
        onehot_moe_permute_threshold=resolve_onehot_permute_threshold(
            dp_size * num_tokens * topk
        ),
        skip_padded_tokens=padded,
        capacity_factor=factor,
        route_factor=route_factor,
        streamed_combine=combine == "streamed",
        owner_combine=combine == "owner",
    )
    kwargs = {}
    if combine == "owner":
        rng = np.random.default_rng(3)
        kwargs["shared"] = jnp.asarray(
            rng.standard_normal((dp_size, tp_size, num_tokens, HIDDEN)) / 8,
            jnp.bfloat16,
        )
    key = (dp_size, tp_size, num_tokens, topk, factor, route_factor, skew, padded)
    key += (combine,)
    if key not in _BASE:
        run = jax.jit(functools.partial(ragged_a2a_moe, **common))
        _BASE[key] = np.asarray(run(*stacked, **kwargs))
    base = _BASE[key]
    rows, routes, got_branch = capacity_branch(
        stacked[6],
        dp_size=dp_size,
        tp_size=tp_size,
        num_tokens=num_tokens,
        topk=topk,
        local_num_experts=64 // 8,
        capacity_factor=factor,
        route_factor=route_factor,
    )
    assert got_branch == branch
    checks = capacity_checks(monkeypatch)
    # The other exchange returns NaN rows: a finite result is this one's.
    poison_other_exchange(monkeypatch, branch)
    # The plan kernel's calls, made while the exchange is traced.
    planned = []
    real_exchange_plan = ram.exchange_plan

    def exchange_plan(*args, **plan_kwargs):
        planned.append((plan_kwargs["rows"], plan_kwargs["routes"]))
        return real_exchange_plan(*args, **plan_kwargs)

    monkeypatch.setattr(ram, "exchange_plan", exchange_plan)
    # The receive rows of each exchange whose routes the sorted plan orders,
    # traced with the exchange.
    sorted_rows = []
    real_route_plan = ram.route_plan

    def traced_route_plan(*args, **plan_kwargs):
        sorted_rows.append(plan_kwargs["rows"])
        return real_route_plan(*args, **plan_kwargs)

    monkeypatch.setattr(ram, "route_plan", traced_route_plan)
    # The send buffer rows of each row scatter from an XLA send index.
    scattered = []
    real_scatter_send = ram._scatter_send

    def scatter_send(*args, **send_kwargs):
        scattered.append(send_kwargs["rows"])
        return real_scatter_send(*args, **send_kwargs)

    monkeypatch.setattr(ram, "_scatter_send", scatter_send)
    run = jax.jit(functools.partial(ragged_a2a_moe, **common, **OPTIONS[option]))
    # The gated kernels are in the program exactly when their option is on.
    text = run.lower(*stacked, **kwargs).as_text()
    for flag, kernel in KERNELS.items():
        assert (kernel in text) == OPTIONS[option].get(flag, False), kernel
    # The owner tail sums the owned tokens in the tail of the expert kernel
    # of the exchange whose result is compared, instead of the owner sum
    # kernel; without it no expert kernel has a tail.
    if OPTIONS[option].get("owner_tail", False):
        assert scatter_kernel(exchange_collective_id(branch), tail=True).search(text)
        assert "ragged_a2a_owner_sum" not in text
    else:
        assert not scatter_kernel(tail=True).search(text)
    # The row copies' buffers: on the exchange whose result is compared, the
    # capacity exchange's (its rows) on a step that fits them, else the
    # full-size exchange's (its token slots).
    slots = dp_size * num_tokens
    compared = rows if branch == "capacity" else slots
    for flag, found in _row_copy_buffers(text).items():
        if OPTIONS[option].get(flag):
            assert str(compared) in found, (flag, found)
            assert found <= {str(rows), str(slots)}, (flag, found)
        else:
            assert found == set(), (flag, found)
    got = np.asarray(run(*stacked, **kwargs))
    assert np.abs(base.astype(np.float32)).max() > 0
    assert np.isfinite(got.astype(np.float32)).all()
    np.testing.assert_array_equal(got.view(np.uint16), base.view(np.uint16))
    # A layout whose capacity rows undercut the group's tokens runs the
    # capacity exchange, overflowing or not: with the option on, the plan
    # kernel plans it and checks its sizes, else XLA's ops check them.
    plan_kernel = OPTIONS[option].get("plan_kernel", False)
    capacity = {(rows, routes)} if branch != "full" else set()
    assert set(planned) == (capacity if plan_kernel else set())
    assert set(checks) == (set() if plan_kernel else capacity)
    # With the sorted plan, route_plan orders the routes of the exchange whose
    # result is compared (`compared`: the capacity exchange's rows on a step
    # that fits them, else the full-size exchange's token slots), and plans no
    # rows but these two sizes; without it, none.
    if OPTIONS[option].get("sorted_plan", False):
        assert compared in sorted_rows
        assert set(sorted_rows) <= {rows, slots}
    else:
        assert sorted_rows == []
    # With the row scatter, the capacity exchange's send rows come from the
    # plan kernel's send index (copy_send_rows), else from an XLA one; the
    # full-size exchange's buffer holds every token slot.
    if OPTIONS[option].get("row_scatter") and branch != "full":
        assert (rows in scattered) == (not plan_kernel), scattered


@pytest.mark.timeout(900, method="thread")
@pytest.mark.multichip
@pytest.mark.parametrize("option", ["row_gather", "plan_kernel_served"])
@pytest.mark.parametrize("combine", ["owner", "streamed"])
# The last column: the exchange the step's result comes from, as
# `capacity_branch` names it (layouts of `test_option_keeps_every_output_bit`).
@pytest.mark.parametrize(
    "dp_size,tp_size,num_tokens,topk,factor,route_factor,skew,branch",
    [
        (8, 1, 24, 10, 1.15, 1.5, False, "capacity"),
        (4, 2, 48, 10, 1.15, 1.5, False, "capacity"),
        (8, 1, 12, 2, 2.0, 0.0, True, "overflow"),  # skewed
        (2, 4, 92, 10, 2.5, 3.0, False, "full"),  # dp2 x tp4
    ],
)
def test_row_gather_reads_only_the_rows_the_sources_send(
    monkeypatch,
    option,
    combine,
    dp_size,
    tp_size,
    num_tokens,
    topk,
    factor,
    route_factor,
    skew,
    branch,
):
    """The row gather's receive buffer is uninitialized, so the expert side
    must read only the rows the sources send: with 1.0 and NaN in the others
    (the gaps between the full-size exchange's source regions, the capacity
    exchange's rows past the received ones), every output bit of the same
    run with zeros there, with the XLA plan and the plan kernel, from the
    exchange the step takes."""
    devices = _require_eight_tpu_devices()
    mesh = Mesh(np.asarray(devices).reshape(dp_size, tp_size), (DP_AXIS, TP_AXIS))
    args = _inputs(8, tp_size, num_tokens, 64, topk=topk, skew=skew)
    stacked = tuple(a.reshape(dp_size, tp_size, -1, *a.shape[1:]) for a in args)
    rows, _, got_branch = capacity_branch(
        stacked[6],
        dp_size=dp_size,
        tp_size=tp_size,
        num_tokens=num_tokens,
        topk=topk,
        local_num_experts=64 // 8,
        capacity_factor=factor,
        route_factor=route_factor,
    )
    assert got_branch == branch
    # The other exchange returns NaN rows: a finite result is this one's.
    poison_other_exchange(monkeypatch, branch)
    common = dict(
        OPTIONS[option],
        mesh=mesh,
        topk=topk,
        activation="silu",
        use_sparse_core=True,
        onehot_moe_permute_threshold=resolve_onehot_permute_threshold(
            dp_size * num_tokens * topk
        ),
        capacity_factor=factor,
        route_factor=route_factor,
        streamed_combine=combine == "streamed",
        owner_combine=combine == "owner",
    )
    kwargs = {}
    if combine == "owner":
        rng = np.random.default_rng(3)
        kwargs["shared"] = jnp.asarray(
            rng.standard_normal((dp_size, tp_size, num_tokens, HIDDEN)) / 8,
            jnp.bfloat16,
        )
    # The row gather reads the buffer of the exchange the result comes from:
    # the capacity exchange's rows, or the full-size one's token slots.
    compared = rows if branch == "capacity" else dp_size * num_tokens
    out = {}
    for fill in ("zeros", "garbage"):
        filled = fill_receive_buffers(monkeypatch, fill)
        run = jax.jit(functools.partial(ragged_a2a_moe, **common))
        out[fill] = np.asarray(run(*stacked, **kwargs))
        assert (jnp.dtype(jnp.bfloat16), compared) in filled, filled
    base, got = out["zeros"], out["garbage"]
    assert np.abs(base.astype(np.float32)).max() > 0
    assert np.isfinite(base.astype(np.float32)).all()
    np.testing.assert_array_equal(got.view(np.uint16), base.view(np.uint16))


@pytest.mark.timeout(900, method="thread")
@pytest.mark.multichip
@pytest.mark.parametrize("combine", ["owner", "streamed"])
@pytest.mark.parametrize(
    "num_tokens,topk,factor",
    [
        (24, 16, 1.0),  # top-16: past the kernel's 4-bit route counters
        (136, 10, 1.15),  # a prefill bucket: past 128 tokens per member
    ],
)
def test_plan_kernel_leaves_shapes_it_does_not_take_to_xla(
    monkeypatch, combine, num_tokens, topk, factor
):
    """A capacity exchange whose shape the plan kernel does not take is
    planned by XLA's ops with plan_kernel on (the kernel would refuse it):
    every output bit of the same options without plan_kernel, from the
    capacity exchange, which XLA's ops check against its sizes."""
    devices = _require_eight_tpu_devices()
    dp_size, tp_size, route_factor = 8, 1, 1.5
    mesh = Mesh(np.asarray(devices).reshape(dp_size, tp_size), (DP_AXIS, TP_AXIS))
    threshold = resolve_onehot_permute_threshold(dp_size * num_tokens * topk)
    args = _inputs(8, tp_size, num_tokens, 64, topk=topk, skew=False)
    if topk == 16:
        # Uniform top-16 reaches ~90% of the 8 ranks per token, past the
        # capacity rows. Here token n of the group takes the experts of ranks
        # n % 8 and (n + 1) % 8: every rank receives 48 of the 192 token rows
        # and 384 routes, and every member sends 48 rows, within the 176
        # rows and 640 routes.
        ranks = np.arange(dp_size * num_tokens)[:, None] + np.arange(2)
        ids = (ranks[:, :, None] % 8 * 8 + np.arange(8)).reshape(-1, topk)
        args = args[:6] + (jnp.asarray(ids, jnp.int32), args[7])
    stacked = tuple(a.reshape(dp_size, tp_size, -1, *a.shape[1:]) for a in args)
    # Under uniform top-10 every rank's rows sit at least 9 standard
    # deviations below the capacity rows.
    rows, routes, branch = capacity_branch(
        stacked[6],
        dp_size=dp_size,
        tp_size=tp_size,
        num_tokens=num_tokens,
        topk=topk,
        local_num_experts=64 // 8,
        capacity_factor=factor,
        route_factor=route_factor,
    )
    assert branch == "capacity"
    checks = capacity_checks(monkeypatch)
    # The full-size exchange returns NaN rows: a finite result is the
    # capacity exchange's.
    poison_other_exchange(monkeypatch, branch)
    real_supported = ram.exchange_plan_supported
    shape = dict(
        num_members=dp_size,
        tp_size=tp_size,
        num_tokens=num_tokens,
        topk=topk,
        slots_per_rank=64 // 8,
    )
    assert not real_supported(**shape)
    # The kernel's admission, asked where the capacity exchange is planned.
    asked = []

    def supported(**kwargs):
        asked.append((kwargs, real_supported(**kwargs)))
        return asked[-1][1]

    monkeypatch.setattr(ram, "exchange_plan_supported", supported)
    common = dict(
        OPTIONS["send_index_rows_minor_plan_copies"],
        mesh=mesh,
        topk=topk,
        activation="silu",
        use_sparse_core=True,
        onehot_moe_permute_threshold=threshold,
        capacity_factor=factor,
        route_factor=route_factor,
        streamed_combine=combine == "streamed",
        owner_combine=combine == "owner",
    )
    kwargs = {}
    if combine == "owner":
        rng = np.random.default_rng(3)
        kwargs["shared"] = jnp.asarray(
            rng.standard_normal((dp_size, tp_size, num_tokens, HIDDEN)) / 8,
            jnp.bfloat16,
        )
    base = jax.jit(functools.partial(ragged_a2a_moe, **common))(*stacked, **kwargs)
    assert asked == []
    assert set(checks) == {(rows, routes)}
    # The checks of the plan_kernel program alone.
    checks.clear()
    got = jax.jit(functools.partial(ragged_a2a_moe, **common, plan_kernel=True))(
        *stacked, **kwargs
    )
    assert asked == [(shape, False)]
    base, got = np.asarray(base), np.asarray(got)
    assert np.abs(base.astype(np.float32)).max() > 0
    assert np.isfinite(base.astype(np.float32)).all()
    np.testing.assert_array_equal(got.view(np.uint16), base.view(np.uint16))
    assert set(checks) == {(rows, routes)}


# Zeros, subnormals, infinities, NaNs and the smallest normals. The largest
# normals would overflow the experts into NaN everywhere; the kernel tests
# carry them.
_SPECIALS = np.array(
    [0x0000, 0x8000, 0x0001, 0x8001, 0x007F, 0x807F, 0x7F80, 0xFF80, 0x7FC0,
     0xFFC1, 0x0080, 0x8080],
    np.uint16,
)  # fmt: skip


@pytest.mark.timeout(900, method="thread")
@pytest.mark.multichip
@pytest.mark.parametrize("option", ["row_gather", "row_scatter", "row_copy"])
@pytest.mark.parametrize("combine", ["owner", "streamed"])
# The last column: the exchange the step's result comes from, as
# `capacity_branch` names it. Under uniform routing every rank's rows sit at
# least 4.9 standard deviations below the capacity rows; the skewed routing
# sends all 192 token rows to rank 0, past its 176.
@pytest.mark.parametrize(
    "dp_size,tp_size,num_tokens,factor,route_factor,full_fits,branch",
    [
        (8, 1, 24, 1.15, 1.5, True, "capacity"),
        # Skewed: overflows into the full-size exchange, whose row copies do
        # not fit VMEM.
        (8, 1, 24, 1.15, 1.5, False, "overflow"),
        (2, 4, 92, 2.5, 3.0, True, "full"),
    ],
)
def test_row_copy_keeps_every_output_bit_with_special_values(
    monkeypatch,
    option,
    combine,
    dp_size,
    tp_size,
    num_tokens,
    factor,
    route_factor,
    full_fits,
    branch,
):
    """The row copies carry zeros, subnormals and non-finite token values the
    way the one-hot permute does. Where the full-size exchange's row copies
    do not fit VMEM, it copies its rows with XLA while the capacity exchange
    keeps the kernels, and a step that overflows keeps every bit too. Both
    programs check the step against the capacity sizes, and the result
    comes from the exchange the step takes."""
    devices = _require_eight_tpu_devices()
    mesh = Mesh(np.asarray(devices).reshape(dp_size, tp_size), (DP_AXIS, TP_AXIS))
    x, w1, w2, s1, s2, weights, ids, es = _inputs(
        8, tp_size, num_tokens, 64, topk=10, skew=not full_fits
    )
    rng = np.random.default_rng(11)
    bits = np.array(x).view(np.uint16)
    hit = rng.random(bits.shape) < 0.02
    bits[hit] = rng.choice(_SPECIALS, size=int(hit.sum()))
    # Tokens are replicated across their engine's TP ranks.
    bits = bits.reshape(-1, tp_size, num_tokens, HIDDEN)
    bits[:] = bits[:, :1]
    x = jnp.asarray(bits.reshape(-1, HIDDEN).view(jnp.bfloat16))
    stacked = tuple(
        a.reshape(dp_size, tp_size, -1, *a.shape[1:])
        for a in (x, w1, w2, s1, s2, weights, ids, es)
    )
    common = dict(
        mesh=mesh,
        topk=10,
        activation="silu",
        use_sparse_core=True,
        onehot_moe_permute_threshold=resolve_onehot_permute_threshold(
            dp_size * num_tokens * 10
        ),
        capacity_factor=factor,
        route_factor=route_factor,
        streamed_combine=combine == "streamed",
        owner_combine=combine == "owner",
    )
    kwargs = {}
    if combine == "owner":
        kwargs["shared"] = jnp.asarray(
            rng.standard_normal((dp_size, tp_size, num_tokens, HIDDEN)) / 8,
            jnp.bfloat16,
        )
    rows, routes, got_branch = capacity_branch(
        stacked[6],
        dp_size=dp_size,
        tp_size=tp_size,
        num_tokens=num_tokens,
        topk=10,
        local_num_experts=64 // 8,
        capacity_factor=factor,
        route_factor=route_factor,
    )
    assert got_branch == branch
    checks = capacity_checks(monkeypatch)
    # The other exchange returns NaN rows: a finite result is this one's.
    poison_other_exchange(monkeypatch, branch)
    base = jax.jit(functools.partial(ragged_a2a_moe, **common, sorted_plan=True))(
        *stacked, **kwargs
    )
    want_checks = set() if branch == "full" else {(rows, routes)}
    assert set(checks) == want_checks
    # The checks of the option's program alone.
    checks.clear()
    run = jax.jit(functools.partial(ragged_a2a_moe, **common, **OPTIONS[option]))
    slots = dp_size * num_tokens
    if not full_fits:
        gather_fit, send_fit = ram.gather_rows_fit, ram.send_rows_fit
        monkeypatch.setattr(
            ram, "gather_rows_fit", lambda src, *a: src < slots and gather_fit(src, *a)
        )
        monkeypatch.setattr(
            ram,
            "send_rows_fit",
            lambda tokens, dst, *a: dst < slots and send_fit(tokens, dst, *a),
        )
    # Where both fit, the kernels copy the rows of the exchange the result
    # comes from: the capacity exchange's rows or the full-size one's slots.
    compared = rows if branch == "capacity" else slots
    text = run.lower(*stacked, **kwargs).as_text()
    for flag, found in _row_copy_buffers(text).items():
        if not OPTIONS[option].get(flag):
            assert found == set(), (flag, found)
        elif full_fits:
            assert str(compared) in found, (flag, found)
        else:
            # Only the capacity exchange's buffers get the kernels.
            assert found == {str(rows)}, (flag, found)
    got = run(*stacked, **kwargs)
    base, got = np.asarray(base), np.asarray(got)
    assert np.abs(base.astype(np.float32)).max() > 0
    assert np.isfinite(base.astype(np.float32)).all()
    np.testing.assert_array_equal(got.view(np.uint16), base.view(np.uint16))
    assert set(checks) == want_checks


@pytest.mark.multichip
@pytest.mark.parametrize("combine,sorted_plan", [("partials", True), ("owner", False)])
def test_row_copies_off_the_planned_kernel_path_ask_no_fit(
    monkeypatch, combine, sorted_plan
):
    """The row copies act only where the fused kernel runs on the sorted plan:
    with the returned partials or without the sorted plan, no exchange asks
    whether their kernels fit VMEM and the program has none of them."""
    devices = _require_eight_tpu_devices()
    dp_size, tp_size, num_tokens, topk = 8, 1, 24, 10
    mesh = Mesh(np.asarray(devices).reshape(dp_size, tp_size), (DP_AXIS, TP_AXIS))
    args = _inputs(8, tp_size, num_tokens, 64, topk=topk, skew=False)
    stacked = tuple(a.reshape(dp_size, tp_size, -1, *a.shape[1:]) for a in args)

    def fit(*_):
        raise AssertionError("asked whether a row copy fits VMEM")

    monkeypatch.setattr(ram, "gather_rows_fit", fit)
    monkeypatch.setattr(ram, "send_rows_fit", fit)
    run = jax.jit(
        functools.partial(
            ragged_a2a_moe,
            mesh=mesh,
            topk=topk,
            activation="silu",
            use_sparse_core=True,
            onehot_moe_permute_threshold=resolve_onehot_permute_threshold(
                dp_size * num_tokens * topk
            ),
            capacity_factor=1.15,
            route_factor=1.5,
            owner_combine=combine == "owner",
            sorted_plan=sorted_plan,
            row_gather=True,
            row_scatter=True,
        )
    )
    text = run.lower(*stacked).as_text()
    assert "row_copy_gather" not in text and "row_copy_send" not in text


@pytest.mark.timeout(900, method="thread")
@pytest.mark.multichip
@pytest.mark.parametrize("combine", ["owner", "streamed"])
# The last column: the exchange the step's result comes from, as
# `capacity_branch` names it. Under uniform routing every rank's rows sit at
# least 7.5 standard deviations below the capacity rows; the skewed routing
# sends all 192 token rows to rank 0, past its 176.
@pytest.mark.parametrize(
    "dp_size,tp_size,num_tokens,topk,factor,route_factor,routing,branch",
    [
        (8, 1, 104, 10, 1.15, 1.5, "uniform", "capacity"),
        # 128 tokens: the default sum compiles with the send rows major.
        (8, 1, 128, 10, 1.15, 1.5, "uniform", "capacity"),
        # The last 20 tokens unrouted.
        (8, 1, 128, 10, 1.15, 1.5, "unrouted", "capacity"),
        (8, 1, 24, 10, 1.15, 1.5, "skewed", "overflow"),
        (4, 2, 128, 10, 1.15, 1.5, "uniform", "capacity"),
        (2, 4, 128, 10, 2.5, 3.0, "uniform", "full"),
    ],
)
def test_send_index_rows_minor_keeps_every_output_bit(
    monkeypatch,
    combine,
    dp_size,
    tp_size,
    num_tokens,
    topk,
    factor,
    route_factor,
    routing,
    branch,
):
    """With the sorted plan, the row copies and the routing all-gather, the
    row scatter's send index summed with the send rows on the minor axis
    gives every output bit of the default sum: capacity steps, steps with
    unrouted tokens (id -1, weight 0), a step that overflows into the
    full-size exchange, and full-size layouts. Every send index the
    option's program traces takes the rows-minor sum. Both programs check
    the step against the capacity sizes, and the result comes from the
    exchange the step takes."""
    devices = _require_eight_tpu_devices()
    mesh = Mesh(np.asarray(devices).reshape(dp_size, tp_size), (DP_AXIS, TP_AXIS))
    x, w1, w2, s1, s2, weights, ids, es = _inputs(
        8, tp_size, num_tokens, 64, topk=topk, skew=routing == "skewed"
    )
    if routing == "unrouted":
        ids = ids.reshape(8, num_tokens, topk).at[:, -20:].set(-1).reshape(-1, topk)
        weights = weights.reshape(8, num_tokens, topk).at[:, -20:].set(0)
        weights = weights.reshape(-1, topk)
    stacked = tuple(
        a.reshape(dp_size, tp_size, -1, *a.shape[1:])
        for a in (x, w1, w2, s1, s2, weights, ids, es)
    )
    threshold = resolve_onehot_permute_threshold(dp_size * num_tokens * topk)
    rows, routes, got_branch = capacity_branch(
        stacked[6],
        dp_size=dp_size,
        tp_size=tp_size,
        num_tokens=num_tokens,
        topk=topk,
        local_num_experts=64 // 8,
        capacity_factor=factor,
        route_factor=route_factor,
    )
    assert got_branch == branch
    checks = capacity_checks(monkeypatch)
    # The other exchange returns NaN rows: a finite result is this one's.
    poison_other_exchange(monkeypatch, branch)
    common = dict(
        mesh=mesh,
        topk=topk,
        activation="silu",
        use_sparse_core=True,
        onehot_moe_permute_threshold=threshold,
        capacity_factor=factor,
        route_factor=route_factor,
        streamed_combine=combine == "streamed",
        owner_combine=combine == "owner",
        sorted_plan=True,
        row_gather=True,
        row_scatter=True,
        routing_dma=True,
    )
    kwargs = {}
    if combine == "owner":
        rng = np.random.default_rng(3)
        kwargs["shared"] = jnp.asarray(
            rng.standard_normal((dp_size, tp_size, num_tokens, HIDDEN)) / 8,
            jnp.bfloat16,
        )
    base = jax.jit(functools.partial(ragged_a2a_moe, **common))(*stacked, **kwargs)
    want_checks = set() if branch == "full" else {(rows, routes)}
    assert set(checks) == want_checks
    # The checks of the option's program alone.
    checks.clear()
    # The send index sums of the option's program, made while it is traced.
    rows_minor = []
    real_scatter_send = ram._scatter_send

    def scatter_send(*args, **send_kwargs):
        rows_minor.append(send_kwargs.get("rows_minor", False))
        return real_scatter_send(*args, **send_kwargs)

    monkeypatch.setattr(ram, "_scatter_send", scatter_send)
    got = jax.jit(
        functools.partial(ragged_a2a_moe, **common, send_index_rows_minor=True)
    )(*stacked, **kwargs)
    assert rows_minor and all(rows_minor), rows_minor
    base, got = np.asarray(base), np.asarray(got)
    assert np.abs(base.astype(np.float32)).max() > 0
    assert np.isfinite(base.astype(np.float32)).all()
    np.testing.assert_array_equal(got.view(np.uint16), base.view(np.uint16))
    assert set(checks) == want_checks
