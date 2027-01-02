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
"""Padded rows left unrouted, by id -1 alone, in the EP MoE paths.

The padded rows of a partly filled step carry identical hidden states, so with
their selected experts kept they all route to the same experts. Routed nowhere,
nothing is sent, counted or computed for them, their routed output is 0, and
the real rows' outputs stay those of the step with the padded rows routed.
"""

import functools
from unittest import mock

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from jax.sharding import Mesh

from tests.models.qwen3_5.experimental.ops.ragged_a2a_test_utils import (
    SCATTER_KERNEL_ID,
    capacity_branch,
    capacity_checks,
    exchange_collective_id,
    poison_other_exchange,
)
from vllm_torchtpu.layers.core import fused_moe_gmm
from vllm_torchtpu.layers.core.fused_moe_gmm import quantize_to_native_fp4_kmajor
from vllm_torchtpu.models.qwen3_5.experimental.ops import fused_moe, gmm
from vllm_torchtpu.models.qwen3_5.experimental.ops.exchange_gmm import (
    resolve_onehot_permute_threshold,
)
from vllm_torchtpu.models.qwen3_5.experimental.ops.fused_moe import fused_moe_func
from vllm_torchtpu.models.qwen3_5.experimental.ops.ragged_a2a_core import (
    DP_AXIS,
    TP_AXIS,
    _capacity_overflow,
    _member_index,
    exchange_capacity,
    owner_dests,
    ragged_a2a_moe,
    route_plan,
    streamed_dests,
)

HIDDEN = 2048
INTER = 512
NUM_EXPERTS = 64
BF16 = ml_dtypes.bfloat16


def _hot_routing(rng, dp_size, num_tokens, num_padded, num_experts, topk, *, drop):
    """[D, S, K] ids and f32 weights: real rows a random top-k, the last
    ``num_padded`` rows of every member one shared top-k (experts 0..k-1, the
    first ranks' experts), or id -1 / weight 0 with ``drop``."""
    logits = rng.standard_normal((dp_size, num_tokens, num_experts))
    order = np.argsort(-logits, axis=-1)[..., :topk]
    probs = np.exp(logits - logits.max(axis=-1, keepdims=True))
    probs /= probs.sum(axis=-1, keepdims=True)
    ids = order.astype(np.int32)
    weights = np.take_along_axis(probs, order, axis=-1).astype(np.float32)
    pad = slice(num_tokens - num_padded, num_tokens)
    if drop:
        ids[:, pad] = -1
        weights[:, pad] = 0
    else:
        ids[:, pad] = np.arange(topk, dtype=np.int32)
        weights[:, pad] = np.linspace(0.3, 0.05, topk, dtype=np.float32)
    return ids, weights


def _require_eight_tpu_devices():
    devices = jax.devices()
    if devices[0].platform != "tpu" or len(devices) < 8:
        pytest.skip("needs 8 TPU devices")
    return devices[:8]


def _require_tpu():
    if jax.default_backend() != "tpu":
        pytest.fail(f"Expected JAX TPU backend, got {jax.default_backend()}.")


def _exchange_inputs(dp_size, tp_size, num_tokens, num_padded, topk, *, drop):
    """Stacked [dp, tp, ...] operands of `ragged_a2a_moe`; padded rows share
    one hidden state."""
    rng = np.random.default_rng(dp_size * 100 + num_tokens + topk)
    x = rng.standard_normal((dp_size, 1, num_tokens, HIDDEN)) / 4
    x[:, :, num_tokens - num_padded :] = x[0, 0, -1].copy()
    x = np.broadcast_to(x, (dp_size, tp_size, num_tokens, HIDDEN))
    ids, weights = _hot_routing(
        np.random.default_rng(7),
        dp_size,
        num_tokens,
        num_padded,
        NUM_EXPERTS,
        topk,
        drop=drop,
    )
    ids = np.broadcast_to(ids[:, None], (dp_size, tp_size, num_tokens, topk))
    weights = np.broadcast_to(weights[:, None], ids.shape)
    key = jax.random.key(11)
    k1, k2 = jax.random.split(key)
    w1 = jax.random.normal(k1, (NUM_EXPERTS, HIDDEN, 2 * INTER)) / 8
    w2 = jax.random.normal(k2, (NUM_EXPERTS, INTER, HIDDEN)) / 8
    w1, s1 = quantize_to_native_fp4_kmajor(w1, 256, pack=False)
    w2, s2 = quantize_to_native_fp4_kmajor(w2, 256, pack=False)
    num_ranks = dp_size * tp_size
    local = NUM_EXPERTS // num_ranks
    es = jnp.arange(num_ranks, dtype=jnp.int32) * local

    def per_rank(a):
        return a.reshape(dp_size, tp_size, local, *a.shape[1:])

    return (
        jnp.asarray(x, jnp.bfloat16),
        per_rank(w1),
        per_rank(w2),
        per_rank(s1),
        per_rank(s2),
        jnp.asarray(weights, jnp.bfloat16),
        jnp.asarray(ids),
        es.reshape(dp_size, tp_size, 1),
    )


@pytest.mark.parametrize("num_real", [52, 80, 104])
def test_dropped_padded_rows_keep_the_capacity_exchange(num_real):
    """DP8 x TP4, 16 experts per rank, 104 tokens per engine, capacity x2 / x2
    in 32-row tiles: rows past ``num_real`` routed to one shared top-10
    overflow the capacity buffers at half load (every padded row of the group
    lands on the same ranks); routed nowhere they leave the step within
    capacity."""
    dp_size, tp_size, num_tokens, local, topk = 8, 4, 104, 16, 10
    rows, routes = exchange_capacity(
        dp_size=dp_size,
        tp_size=tp_size,
        num_tokens=num_tokens,
        topk=topk,
        local_num_experts=local,
        factor=2.0,
        onehot_moe_permute_threshold=3840,
        use_sparse_core=True,
        route_factor=2.0,
        row_tile=32,
    )
    assert (rows, routes) == (480, 640)
    overflow = {}
    for drop in (False, True):
        ids, _ = _hot_routing(
            np.random.default_rng(3),
            dp_size,
            num_tokens,
            num_tokens - num_real,
            dp_size * tp_size * local,
            topk,
            drop=drop,
        )
        overflow[drop] = bool(
            _capacity_overflow(
                jnp.asarray(ids),
                tp_size=tp_size,
                local_num_experts=local,
                rows=rows,
                routes=routes,
            )
        )
    assert not overflow[True]
    if num_real == 52:
        assert overflow[False]
    if num_real == num_tokens:
        assert not overflow[False]


@pytest.mark.parametrize("combine", ["streamed", "owner"])
@pytest.mark.parametrize("dp_size,tp_size,local", [(8, 4, 16), (2, 4, 64), (4, 2, 8)])
def test_dropped_rows_reach_no_member_and_plan_no_route(
    combine, dp_size, tp_size, local
):
    """Id -1 rows need no member of any TP rank's group, and the sorted plan of
    every rank computes none of their routes; the real rows' plan is that of
    the same step without the padded rows."""
    num_tokens, num_padded, topk = 24, 9, 10
    num_experts = dp_size * tp_size * local
    hot, hot_w = _hot_routing(
        np.random.default_rng(5),
        dp_size,
        num_tokens,
        num_padded,
        num_experts,
        topk,
        drop=False,
    )
    ids, _ = _hot_routing(
        np.random.default_rng(5),
        dp_size,
        num_tokens,
        num_padded,
        num_experts,
        topk,
        drop=True,
    )
    assert (
        ids[:, : num_tokens - num_padded] == hot[:, : num_tokens - num_padded]
    ).all()
    gathered = jnp.asarray(ids)
    mesh = dict(dp_size=dp_size, tp_size=tp_size, local_num_experts=local)
    for ep_rank in range(dp_size * tp_size):
        member_index = functools.partial(
            _member_index,
            ep_rank=jnp.int32(ep_rank),
            dp_size=dp_size,
            tp_size=tp_size,
            local_num_experts=local,
        )
        # The padded tokens reach no member of the group.
        member = np.asarray(member_index(gathered))
        assert (member[:, num_tokens - num_padded :] == dp_size).all()
        if combine == "owner":
            dests = functools.partial(owner_dests, **mesh)
        else:
            dests = functools.partial(
                streamed_dests, member_index=member_index, dp_size=dp_size
            )
        slots = dp_size * num_tokens
        in_row = jnp.arange(slots, dtype=jnp.int32).reshape(dp_size, num_tokens)
        es = jnp.asarray([ep_rank * local], jnp.int32)
        # As the op plans it: no weights, so the id -1 alone drops the rows.
        plan = route_plan(
            gathered,
            in_row,
            jnp.bool_(True),
            es,
            dests,
            local_num_experts=local,
            routes=slots * topk,
            rows=slots,
            gathered_weights=None,
        )
        token_sorted, group_sizes, _, _ = (np.asarray(a) for a in plan)
        n = int(group_sizes.sum())
        computed = token_sorted[:n]
        assert ((computed % num_tokens) < num_tokens - num_padded).all()
        # The same routes as the step whose padded rows route but are skipped
        # as zero-weight rows.
        hot_w[:, num_tokens - num_padded :] = 0
        ref = route_plan(
            jnp.asarray(hot),
            in_row,
            jnp.bool_(True),
            es,
            dests,
            local_num_experts=local,
            routes=slots * topk,
            rows=slots,
            gathered_weights=jnp.asarray(hot_w, jnp.bfloat16),
        )
        # The routes per local expert in full, then the computed routes.
        np.testing.assert_array_equal(group_sizes, np.asarray(ref[1]))
        for i in (0, 2, 3):
            np.testing.assert_array_equal(
                np.asarray(plan[i])[:n], np.asarray(ref[i])[:n]
            )


def _tp_sum_f32(a):
    """[dp, tp, S, H] bf16 -> [dp, S, H]: f32 sum in rank order, one rounding."""
    acc = a[:, 0].astype(np.float32)
    for r in range(1, a.shape[1]):
        acc = acc + a[:, r].astype(np.float32)
    return acc.astype(BF16)


@pytest.mark.timeout(900, method="thread")
@pytest.mark.multichip
@pytest.mark.parametrize(
    "combine,topk,sorted_plan,row_copy",
    [
        ("partials", 2, False, False),
        ("partials", 10, False, False),
        ("streamed", 10, False, False),
        ("streamed", 10, True, False),
        ("streamed", 10, True, True),
        ("owner", 2, False, False),
        ("owner", 10, False, False),
        ("owner", 10, True, False),
        ("owner", 10, True, True),
    ],
)
@pytest.mark.parametrize(
    "dp_size,tp_size,num_tokens,factor,route_factor",
    [
        (8, 1, 24, 1.15, 1.5),  # capacity exchange; the padded hot spot overflows it
        (4, 2, 24, 1.0, 1.5),
        (8, 1, 24, 0.0, 0.0),  # full-size exchange
        (2, 4, 48, 2.5, 3.0),  # dp2 x tp4: full-size exchange
    ],
)
def test_dropped_padded_rows_keep_real_rows(
    monkeypatch,
    combine,
    topk,
    sorted_plan,
    row_copy,
    dp_size,
    tp_size,
    num_tokens,
    factor,
    route_factor,
):
    """Real rows: bitwise the step with the padded rows routed (the streamed and
    owner sums run in a fixed per-token order; the returned partials' combine
    matmul only where no member serves three or more routes of one token).
    Padded rows: routed output 0 (owner mode: the shared partials' TP sum).
    As the op runs it: padded rows unrouted by id -1 alone (no skip by
    weight). The program checks both steps against the capacity sizes, where
    they undercut the group's tokens; there the hot step's result comes from
    the full-size exchange and the dropped step's from the capacity one."""
    devices = _require_eight_tpu_devices()
    mesh = Mesh(np.asarray(devices).reshape(dp_size, tp_size), (DP_AXIS, TP_AXIS))
    num_padded = num_tokens // 2
    num_real = num_tokens - num_padded
    hot = _exchange_inputs(dp_size, tp_size, num_tokens, num_padded, topk, drop=False)
    dropped = _exchange_inputs(
        dp_size, tp_size, num_tokens, num_padded, topk, drop=True
    )
    # The padded rows keep the routed step's weights: id -1 alone drops them.
    dropped = (*dropped[:5], hot[5], *dropped[6:])
    threshold = resolve_onehot_permute_threshold(dp_size * num_tokens * topk)
    sizes = dict(
        dp_size=dp_size,
        tp_size=tp_size,
        num_tokens=num_tokens,
        topk=topk,
        local_num_experts=NUM_EXPERTS // (dp_size * tp_size),
        capacity_factor=factor,
        route_factor=route_factor,
    )
    rows, routes, hot_branch = capacity_branch(hot[6], **sizes)
    dropped_branch = capacity_branch(dropped[6], **sizes)[2]
    capacity = rows < dp_size * num_tokens
    # The hot step runs the full-size exchange, the dropped one fits.
    branches = ("overflow", "capacity") if capacity else ("full", "full")
    assert (hot_branch, dropped_branch) == branches
    checks = capacity_checks(monkeypatch)
    common = dict(
        mesh=mesh,
        topk=topk,
        activation="silu",
        use_sparse_core=True,
        onehot_moe_permute_threshold=threshold,
        skip_padded_tokens=False,
        capacity_factor=factor,
        route_factor=route_factor,
        streamed_combine=combine == "streamed",
        owner_combine=combine == "owner",
        sorted_plan=sorted_plan,
        row_gather=row_copy,
        row_scatter=row_copy,
    )
    kwargs = {}
    if combine == "owner":
        shared = np.random.default_rng(3).standard_normal(
            (dp_size, tp_size, num_tokens, HIDDEN)
        )
        kwargs["shared"] = jnp.asarray(shared / 8, jnp.bfloat16)
    runs = {}

    def run(args, branch):
        with pytest.MonkeyPatch.context() as patch:
            # The other exchange returns NaN rows: a finite result is this
            # one's. The full-size layouts run both steps in one program.
            poison_other_exchange(patch, branch)
            if branch not in runs:
                runs[branch] = jax.jit(functools.partial(ragged_a2a_moe, **common))
            program = runs[branch]
            if combine != "partials":
                # The fused kernel's handling of id -1 rows is what runs, not
                # the partials fallback: the exchange the step takes has it.
                text = program.lower(*args, **kwargs).as_text()
                taken = exchange_collective_id(branch)
                assert str(taken) in set(SCATTER_KERNEL_ID.findall(text))
            out = np.asarray(program(*args, **kwargs))
        assert np.isfinite(out.astype(np.float32)).all()
        return out

    base = run(hot, hot_branch)
    got = run(dropped, dropped_branch)
    real_base, real_got = base[:, :, :num_real], got[:, :, :num_real]
    assert np.abs(real_base.astype(np.float32)).max() > 0
    if combine != "partials" or topk <= 2:
        np.testing.assert_array_equal(
            real_got.view(np.uint16), real_base.view(np.uint16)
        )
    else:
        differ = (real_got.view(np.uint16) != real_base.view(np.uint16)).mean()
        assert differ < 1e-3, differ
        np.testing.assert_allclose(
            real_got.astype(np.float32),
            real_base.astype(np.float32),
            rtol=2**-7,
            atol=1e-6,
        )
    padded = got[:, :, num_real:]
    if combine == "owner":
        want = _tp_sum_f32(np.asarray(kwargs["shared"]))[:, None, num_real:]
        want = np.broadcast_to(want, padded.shape)
        np.testing.assert_array_equal(padded.view(np.uint16), want.view(np.uint16))
    else:
        assert (padded.astype(np.float32) == 0).all()
    assert set(checks) == ({(rows, routes)} if capacity else set())


@pytest.mark.tpu_test
@pytest.mark.parametrize("skip_padded", [False, True])
@pytest.mark.parametrize("topk", [2, 10])
@pytest.mark.parametrize("path", ["onehot", "sparse_core"])
def test_local_moe_drops_padded_routes(monkeypatch, path, topk, skip_padded):
    """The EP path's local MoE on rows routed nowhere (id -1): a rank whose
    experts the padded rows all select computes none of their routes; the
    real rows keep their outputs (bitwise where the combine sums each token's
    routes in a fixed order: the SparseCore combine, or at most two routes of a
    token on the rank) and the padded rows' output is 0. Id -1 alone drops a
    route (the exchange's local MoE skips no routes by weight): the padded
    rows keep their routed weights, and the experts' group sizes count only
    the real rows' routes. Only the "sparse_core" path calls the SparseCore
    gather and gather-reduce: the "onehot" path permutes and combines with
    one-hot matmuls."""
    _require_tpu()
    num_tokens, num_padded, local = 96, 40, 8
    num_real = num_tokens - num_padded
    rng = np.random.default_rng(topk)
    x = rng.standard_normal((num_tokens, HIDDEN)) / 4
    x[num_real:] = x[-1].copy()
    x = jnp.asarray(x, jnp.bfloat16)
    k1, k2 = jax.random.split(jax.random.key(13))
    w1 = (jax.random.normal(k1, (local, HIDDEN, 2 * INTER)) / 8).astype(jnp.bfloat16)
    w2 = (jax.random.normal(k2, (local, INTER, HIDDEN)) / 8).astype(jnp.bfloat16)
    # The group sizes `prepare_routed_gmm_inputs` gives the experts, read when
    # the program runs.
    group_sizes = []
    real_prepare = fused_moe.prepare_routed_gmm_inputs

    def prepare(*args, **kwargs):
        out = real_prepare(*args, **kwargs)
        jax.debug.callback(lambda g: group_sizes.append(np.asarray(g)), out[1])
        return out

    monkeypatch.setattr(fused_moe, "prepare_routed_gmm_inputs", prepare)
    gather = mock.MagicMock(wraps=fused_moe_gmm.ragged_gather_v2)
    gather_reduce = mock.MagicMock(wraps=fused_moe_gmm.ragged_gather_reduce)
    monkeypatch.setattr(fused_moe_gmm, "ragged_gather_v2", gather)
    monkeypatch.setattr(fused_moe_gmm, "ragged_gather_reduce", gather_reduce)
    routings = {
        drop: _hot_routing(
            np.random.default_rng(9),
            1,
            num_tokens,
            num_padded,
            NUM_EXPERTS,
            topk,
            drop=drop,
        )
        for drop in (False, True)
    }
    outs = {}
    for drop in (False, True):
        # Both steps carry the routed step's weights: id -1 alone drops a
        # padded route.
        ids, weights = routings[drop][0], routings[False][1]
        kw = dict(
            experts_start=jnp.int32(0),
            topk=topk,
            activation="silu",
            use_sparse_core=True,
            onehot_moe_permute_threshold=num_tokens * topk if path == "onehot" else 0,
            skip_padded_tokens=skip_padded,
        )
        args = (
            x,
            w1,
            w2,
            None,
            None,
            jnp.asarray(weights[0], jnp.bfloat16),
            jnp.asarray(ids[0]),
        )
        group_sizes.clear()
        gather.reset_mock()
        gather_reduce.reset_mock()
        fused_moe_func.clear_cache()
        with jax.default_device(jax.devices()[0]):
            outs[drop] = np.asarray(
                jax.jit(functools.partial(fused_moe_func, **kw))(*args)
            )
        jax.effects_barrier()
        assert gather.called == (path == "sparse_core")
        assert gather_reduce.called == (path == "sparse_core")
    # The dropped step's experts see only the real rows' routes to them.
    real_ids = routings[True][0][0, :num_real]
    np.testing.assert_array_equal(
        group_sizes[-1], np.bincount(real_ids[real_ids < local], minlength=local)
    )
    base, got = outs[False], outs[True]
    assert np.isfinite(got.astype(np.float32)).all()
    assert np.abs(base[:num_real].astype(np.float32)).max() > 0
    if path == "sparse_core" or topk <= 2:
        np.testing.assert_array_equal(
            got[:num_real].view(np.uint16), base[:num_real].view(np.uint16)
        )
    else:
        differ = (
            got[:num_real].view(np.uint16) != base[:num_real].view(np.uint16)
        ).mean()
        assert differ < 1e-2, differ
        np.testing.assert_allclose(
            got[:num_real].astype(np.float32),
            base[:num_real].astype(np.float32),
            rtol=2**-7,
            atol=1e-6,
        )
    assert (got[num_real:].astype(np.float32) == 0).all()


def _plain_gather(x, indices, starts, counts):
    """`ragged_gather_v2` on a host without SparseCore: every indexed row."""
    return x[indices]


def _plain_gather_reduce(rows, revert, weights, valid, *, reduce_group_size):
    """`ragged_gather_reduce` on a host without SparseCore: each token's
    valid routed rows, weighted and summed."""
    picked = rows[revert] * jnp.where(valid, weights, 0)[:, None]
    return picked.reshape(-1, reduce_group_size, rows.shape[-1]).sum(axis=1)


@pytest.mark.parametrize("skip_padded", [False, True])
@pytest.mark.parametrize("topk", [2, 10])
@pytest.mark.parametrize("path", ["onehot", "sparse_core"])
def test_local_moe_padded_step_takes_the_path_of_its_threshold(
    monkeypatch, path, topk, skip_padded
):
    """`test_local_moe_drops_padded_routes`'s step with its padded rows
    routed nowhere (id -1), on CPU with the kernels stood in: at a one-hot
    threshold of the step's routes ("onehot") neither the SparseCore gather
    nor the gather-reduce runs, at 0 ("sparse_core") both do."""
    num_tokens, num_padded, local, hidden = 96, 40, 8, 128
    step = (1, num_tokens, num_padded, NUM_EXPERTS, topk)
    # The padded rows keep the routed step's weights: id -1 alone drops them.
    ids = _hot_routing(np.random.default_rng(9), *step, drop=True)[0]
    weights = _hot_routing(np.random.default_rng(9), *step, drop=False)[1]
    monkeypatch.setattr(gmm, "expert_mlp", lambda x, *args, **kwargs: x)
    gather = mock.MagicMock(wraps=_plain_gather)
    gather_reduce = mock.MagicMock(wraps=_plain_gather_reduce)
    monkeypatch.setattr(fused_moe_gmm, "ragged_gather_v2", gather)
    monkeypatch.setattr(fused_moe_gmm, "ragged_gather_reduce", gather_reduce)
    fused_moe_func.clear_cache()
    try:
        out = fused_moe_func(
            jnp.ones((num_tokens, hidden), jnp.bfloat16),
            jnp.zeros((local, hidden, 2 * INTER), jnp.bfloat16),
            jnp.zeros((local, INTER, hidden), jnp.bfloat16),
            None,
            None,
            jnp.asarray(weights[0], jnp.bfloat16),
            jnp.asarray(ids[0]),
            experts_start=jnp.int32(0),
            topk=topk,
            activation="silu",
            use_sparse_core=True,
            onehot_moe_permute_threshold=num_tokens * topk if path == "onehot" else 0,
            skip_padded_tokens=skip_padded,
        )
    finally:
        fused_moe_func.clear_cache()
    assert out.shape == (num_tokens, hidden)
    assert gather.called == (path == "sparse_core")
    assert gather_reduce.called == (path == "sparse_core")
