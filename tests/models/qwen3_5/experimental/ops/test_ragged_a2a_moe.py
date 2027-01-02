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
"""Ragged all-to-all EP exchange against the all-gather + reduce-scatter path."""

import functools
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from tests.models.qwen3_5.experimental.ops.ragged_a2a_test_utils import (
    capacity_branch,
    capacity_checks,
    poison_exchange,
    poison_other_exchange,
)
from vllm_torchtpu.layers.core.fused_moe_gmm import (
    fused_moe_func,
    quantize_to_native_fp4_kmajor,
)
from vllm_torchtpu.models.qwen3_5.experimental.ops import (
    exchange_gmm,
    fused_moe,
    ragged_a2a_core,
)
from vllm_torchtpu.models.qwen3_5.experimental.ops.exchange_gmm import (
    resolve_onehot_permute_threshold,
)
from vllm_torchtpu.models.qwen3_5.experimental.ops.ragged_a2a_core import (
    DP_AXIS,
    ROUTING_GATHER_COLLECTIVE_ID,
    TP_AXIS,
    _capacity_overflow,
    _gather_routing,
    _member_index,
    _tile_rows,
    exchange_capacity,
    ragged_a2a_moe,
)

HIDDEN = 2048
INTER = 512
TOPK = 10


def _member_reference(ids, ep_rank, dp_size, tp_size, local_num_experts):
    member = np.full(ids.shape, dp_size, dtype=np.int32)
    for index, e in np.ndenumerate(ids):
        owner = e // local_num_experts
        if 0 <= e < dp_size * tp_size * local_num_experts and (
            owner % tp_size == ep_rank % tp_size
        ):
            member[index] = owner // tp_size
    return member


@pytest.mark.parametrize("dp_size,tp_size", [(2, 4), (4, 2), (8, 1)])
def test_member_index_matches_brute_force(dp_size, tp_size):
    local = 4
    rng = np.random.default_rng(dp_size)
    ids = np.stack(
        [
            np.stack(
                [
                    rng.choice(dp_size * tp_size * local, TOPK, replace=False)
                    for _ in range(6)
                ]
            )
            for _ in range(dp_size)
        ]
    ).astype(np.int32)
    ids[0, 0, :2] = -1  # unrouted
    ids[-1, -1, 0] = dp_size * tp_size * local  # past the mesh's experts
    for ep_rank in range(dp_size * tp_size):
        got = _member_index(
            jnp.asarray(ids),
            jnp.int32(ep_rank),
            dp_size=dp_size,
            tp_size=tp_size,
            local_num_experts=local,
        )
        np.testing.assert_array_equal(
            np.asarray(got), _member_reference(ids, ep_rank, dp_size, tp_size, local)
        )


def _exchange_need(gathered_ids, ep_rank, *, tp_size, local_num_experts):
    """need [D, S, D]: token t of member s has an expert on member d of this TP
    rank's DP group."""
    dp_size = gathered_ids.shape[0]
    owner = gathered_ids // local_num_experts
    here = (gathered_ids >= 0) & (owner % tp_size == ep_rank % tp_size)
    member = jnp.arange(dp_size, dtype=jnp.int32)
    hit = here[..., None] & (owner[..., None] // tp_size == member)
    return hit.any(axis=2)


@pytest.mark.tpu_test
@pytest.mark.parametrize("weight_dtype", [jnp.bfloat16, jnp.float32])
def test_gather_routing_reads_rows_and_empty_slots(weight_dtype):
    """Rows read the gathered routing bitwise; out-of-range rows read id -1
    with weight +0.0."""
    devices = jax.devices()
    if len(devices) < 2:
        pytest.skip("needs 2 devices")
    mesh = Mesh(np.asarray(devices[:2]), (DP_AXIS,))
    rng = np.random.default_rng(0)
    ids = rng.integers(-1, 512, size=(2, 6, TOPK)).astype(np.int32)
    weights = rng.standard_normal((2, 6, TOPK)).astype(np.float32)
    weights[0, 0, 0] = -0.0
    weights = jnp.asarray(weights).astype(weight_dtype)
    rows = jnp.asarray([[11, 0, 12, 5, 6, 13]] * 2, jnp.int32)

    def body(i, w, r):
        gathered_ids, read, *_ = _gather_routing(i[0], w[0])
        got_ids, got_weights = read(r[0])
        return gathered_ids[None], got_ids[None], got_weights[None]

    spec = P(DP_AXIS)
    gathered, got_ids, got_weights = jax.jit(
        jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(spec,) * 3,
            out_specs=(spec,) * 3,
            check_vma=False,
        )
    )(jnp.asarray(ids), weights, rows)
    # Compare on the host: device-side indexing may drop the sign of -0.0.
    gathered, got_ids = np.asarray(gathered), np.asarray(got_ids)
    got_bits = np.asarray(got_weights).view(np.uint8)
    flat_ids = ids.reshape(12, TOPK)
    flat_bits = np.asarray(weights).reshape(12, TOPK).view(np.uint8)
    for rank in range(2):
        np.testing.assert_array_equal(gathered[rank], ids)
        for j, row in enumerate(np.asarray(rows[rank])):
            if row < 12:
                np.testing.assert_array_equal(got_ids[rank, j], flat_ids[row])
                np.testing.assert_array_equal(got_bits[rank, j], flat_bits[row])
            else:
                assert (got_ids[rank, j] == -1).all()
                assert (got_bits[rank, j] == 0).all()


def test_gather_routing_dma_takes_the_routing_gather_collective_id(monkeypatch):
    """With ``dma_members``, the packed routing travels by one `dma_all_gather`
    over the DP group on barrier semaphore ROUTING_GATHER_COLLECTIVE_ID."""
    calls = []

    def gather(x, *, axis, num_members, collective_id):
        calls.append((axis, num_members, collective_id))
        return jax.lax.all_gather(x, axis)

    monkeypatch.setattr(ragged_a2a_core, "dma_all_gather", gather)
    mesh = jax.sharding.AbstractMesh((2,), (DP_AXIS,))
    spec = P(DP_AXIS)

    def body(i, w):
        return _gather_routing(i[0], w[0], dma_members=2)[0][None]

    fn = jax.shard_map(
        body, mesh=mesh, in_specs=(spec, spec), out_specs=spec, check_vma=False
    )
    sharding = jax.sharding.NamedSharding(mesh, spec)
    jax.jit(fn).trace(
        jax.ShapeDtypeStruct((2, 6, TOPK), jnp.int32, sharding=sharding),
        jax.ShapeDtypeStruct((2, 6, TOPK), jnp.bfloat16, sharding=sharding),
    )
    assert calls == [(DP_AXIS, 2, ROUTING_GATHER_COLLECTIVE_ID)]


def _require_eight_tpu_devices():
    devices = jax.devices()
    if devices[0].platform != "tpu" or len(devices) < 8:
        pytest.skip("needs 8 TPU devices")
    return devices[:8]


def _require_tpu():
    if jax.default_backend() != "tpu":
        pytest.fail(f"Expected JAX TPU backend, got {jax.default_backend()}.")


def _allgather_moe_local(
    x, w1, w2, w1_scale, w2_scale, topk_weights, topk_ids, es, **kw
):
    """The default path: DP all-gather, local experts, DP reduce-scatter."""
    gathered = [
        jax.lax.all_gather(a, DP_AXIS, tiled=True) for a in (x, topk_weights, topk_ids)
    ]
    out = fused_moe_func(
        gathered[0],
        w1,
        w2,
        w1_scale,
        w2_scale,
        None,
        None,
        gathered[1],
        gathered[2],
        experts_start=es[0],
        topk=TOPK,
        use_ep=True,
        **kw,
    )
    return jax.lax.psum_scatter(out, DP_AXIS, scatter_dimension=0, tiled=True)


def _reference_gather_routing(topk_ids, topk_weights):
    if topk_weights.dtype != jnp.bfloat16:
        return (
            jax.lax.all_gather(topk_ids, DP_AXIS),
            jax.lax.all_gather(topk_weights, DP_AXIS),
        )
    bits = jax.lax.bitcast_convert_type(topk_weights, jnp.uint16).astype(jnp.int32)
    packed = jax.lax.all_gather(jnp.left_shift(topk_ids, 16) | bits, DP_AXIS)
    weights = jax.lax.bitcast_convert_type(
        jnp.bitwise_and(packed, 0xFFFF).astype(jnp.uint16), jnp.bfloat16
    )
    return jnp.right_shift(packed, 16), weights


def _reference_ragged_a2a_moe_local(
    x,
    w1,
    w2,
    w1_scale,
    w2_scale,
    topk_weights,
    topk_ids,
    experts_start,
    *,
    tp_size,
    dp_size,
    topk,
    activation,
    use_sparse_core,
    onehot_moe_permute_threshold,
    rhs_quant_dtype=None,
    skip_padded_tokens=False,
):
    """A reference exchange: one routing gather, full-size receive regions per
    member, the default local MoE and a second exchange for the partials."""
    num_tokens, hidden = x.shape
    local_num_experts = w1.shape[0]
    ep_rank = experts_start[0] // local_num_experts
    dp_pos = ep_rank // tp_size
    slots = dp_size * num_tokens

    gathered_ids, gathered_weights = _reference_gather_routing(topk_ids, topk_weights)
    need = _exchange_need(
        gathered_ids, ep_rank, tp_size=tp_size, local_num_experts=local_num_experts
    )
    counts = need.sum(axis=1, dtype=jnp.int32)
    send_sizes = jnp.take(counts, dp_pos, axis=0)
    recv_sizes = jnp.take(counts, dp_pos, axis=1)
    member = jnp.arange(dp_size, dtype=jnp.int32)
    token = jnp.arange(num_tokens, dtype=jnp.int32)
    region = member * num_tokens
    landing = jnp.full((dp_size,), dp_pos * num_tokens, dtype=jnp.int32)

    need_out = jnp.take(need, dp_pos, axis=0)
    pos_out = jnp.cumsum(need_out, axis=0, dtype=jnp.int32) - 1
    slot_out = jnp.where(need_out, region[None, :] + pos_out, slots)
    send_index = (
        jnp.zeros((slots,), jnp.int32)
        .at[slot_out.reshape(-1)]
        .set(jnp.broadcast_to(token[:, None], need_out.shape).reshape(-1), mode="drop")
    )

    need_in = jnp.take(need, dp_pos, axis=2)
    pos_in = jnp.cumsum(need_in, axis=1, dtype=jnp.int32) - 1
    slot_in = jnp.where(need_in, region[:, None] + pos_in, slots)
    source_row = (
        jnp.zeros((slots,), jnp.int32)
        .at[slot_in.reshape(-1)]
        .set((region[:, None] + token[None, :]).reshape(-1), mode="drop")
    )
    filled = (jnp.arange(slots, dtype=jnp.int32) % num_tokens) < jnp.repeat(
        recv_sizes, num_tokens, total_repeat_length=slots
    )
    recv_ids = jnp.where(
        filled[:, None], gathered_ids.reshape(slots, topk)[source_row], -1
    )
    recv_weights = jnp.where(
        filled[:, None],
        gathered_weights.reshape(slots, topk)[source_row],
        jnp.zeros((), gathered_weights.dtype),
    )

    sent = _tile_rows(x[send_index])
    received = jax.lax.ragged_all_to_all(
        sent,
        jnp.zeros_like(sent),
        region,
        send_sizes,
        landing,
        recv_sizes,
        axis_name=DP_AXIS,
    ).reshape(slots, hidden)
    partial = fused_moe_func(
        received,
        w1,
        w2,
        w1_scale,
        w2_scale,
        None,
        None,
        recv_weights,
        recv_ids,
        experts_start=experts_start[0],
        topk=topk,
        activation=activation,
        use_ep=True,
        use_sparse_core=use_sparse_core,
        onehot_moe_permute_threshold=onehot_moe_permute_threshold,
        rhs_quant_dtype=rhs_quant_dtype,
        skip_padded_tokens=skip_padded_tokens,
    )
    returned = _tile_rows(partial)
    back = jax.lax.ragged_all_to_all(
        returned,
        jnp.zeros_like(returned),
        region,
        recv_sizes,
        landing,
        send_sizes,
        axis_name=DP_AXIS,
    ).reshape(slots, hidden)
    back = jnp.concatenate([back, jnp.zeros((1, hidden), back.dtype)], axis=0)
    rows = back[slot_out.T]
    return rows.astype(jnp.float32).sum(axis=0).astype(x.dtype)


def _inputs(num_ranks, tp_size, num_tokens, num_experts, *, skew, topk=TOPK):
    key = jax.random.key(num_ranks * 100 + num_tokens + skew)
    kx, kl, k1, k2 = jax.random.split(key, 4)
    engines = num_ranks // tp_size
    # TP ranks of one engine hold the same tokens.
    x = (jax.random.normal(kx, (engines, 1, num_tokens, HIDDEN)) / 4).astype(
        jnp.bfloat16
    )
    x = jnp.broadcast_to(x, (engines, tp_size, num_tokens, HIDDEN)).reshape(-1, HIDDEN)
    logits = jax.random.normal(kl, (engines, 1, num_tokens, num_experts))
    if skew:
        # Route most tokens to the experts of DP position 0 only.
        local = num_experts // num_ranks
        owner_dp = (jnp.arange(num_experts) // local) // tp_size
        logits = logits + jnp.where(owner_dp == 0, 4.0, 0.0)
    logits = jnp.broadcast_to(logits, (engines, tp_size, num_tokens, num_experts))
    logits = logits.reshape(-1, num_experts)
    weights, ids = jax.lax.top_k(jax.nn.softmax(logits, axis=-1), topk)
    w1 = jax.random.normal(k1, (num_experts, HIDDEN, 2 * INTER)) / 8
    w2 = jax.random.normal(k2, (num_experts, INTER, HIDDEN)) / 8
    w1, s1 = quantize_to_native_fp4_kmajor(w1, 256, pack=False)
    w2, s2 = quantize_to_native_fp4_kmajor(w2, 256, pack=False)
    es = (jnp.arange(num_ranks, dtype=jnp.int32) * (num_experts // num_ranks)).reshape(
        num_ranks
    )
    return x, w1, w2, s1, s2, weights.astype(jnp.bfloat16), ids.astype(jnp.int32), es


def _onehot_threshold(rule, dp_size, num_tokens):
    """``auto``: the SparseCore-block default; ``decode``: raised to this
    step's routed rows, as the adapters resolve it for a decode step."""
    if rule == "auto":
        return resolve_onehot_permute_threshold()
    return resolve_onehot_permute_threshold(dp_size * num_tokens * TOPK)


@pytest.mark.timeout(900, method="thread")
@pytest.mark.multichip
@pytest.mark.parametrize("threshold", ["auto", "decode"])
@pytest.mark.parametrize(
    "dp_size,tp_size,num_tokens,skew",
    [
        (2, 4, 12, False),  # dp2 x tp4, decode batch below the one-hot cap
        (2, 4, 48, False),  # dp2 x tp4, 960 routed rows
        (2, 4, 12, True),
        (4, 2, 12, False),
        (8, 1, 12, False),
        (8, 1, 12, True),
    ],
)
def test_ragged_a2a_matches_allgather_path(
    dp_size, tp_size, num_tokens, skew, threshold
):
    devices = _require_eight_tpu_devices()
    mesh = Mesh(np.asarray(devices).reshape(dp_size, tp_size), (DP_AXIS, TP_AXIS))
    num_experts = 64
    args = _inputs(8, tp_size, num_tokens, num_experts, skew=skew)
    kw = dict(
        activation="silu",
        use_sparse_core=True,
        onehot_moe_permute_threshold=_onehot_threshold(threshold, dp_size, num_tokens),
    )
    spec = P((DP_AXIS, TP_AXIS))
    reference = jax.jit(
        jax.shard_map(
            functools.partial(_allgather_moe_local, **kw),
            mesh=mesh,
            in_specs=(spec,) * 8,
            out_specs=spec,
            check_vma=False,
        )
    )(*args)
    stacked = tuple(a.reshape(dp_size, tp_size, -1, *a.shape[1:]) for a in args)
    ragged = jax.jit(functools.partial(ragged_a2a_moe, mesh=mesh, topk=TOPK, **kw))(
        *stacked
    ).reshape(reference.shape)
    reference, ragged = (
        np.asarray(reference, np.float32),
        np.asarray(ragged, np.float32),
    )
    assert np.isfinite(ragged).all()
    assert np.abs(reference).max() > 0
    if dp_size == 2:
        # Two partials per token: the sum is the same in either order.
        np.testing.assert_array_equal(ragged, reference)
    else:
        np.testing.assert_allclose(ragged, reference, rtol=2e-2, atol=2e-2)


@pytest.mark.timeout(900, method="thread")
@pytest.mark.multichip
@pytest.mark.parametrize(
    "dp_size,tp_size,num_tokens,skew,weight_dtype,padded",
    [
        (2, 4, 48, False, jnp.bfloat16, False),  # dp2 x tp4, 960 rows
        (2, 4, 12, False, jnp.bfloat16, False),
        (2, 4, 48, True, jnp.bfloat16, False),
        (2, 4, 48, False, jnp.float32, False),  # unpacked routing gather
        (2, 4, 48, False, jnp.bfloat16, True),  # zero-weight padded tokens
        (4, 2, 24, False, jnp.bfloat16, False),
        (8, 1, 12, True, jnp.bfloat16, False),
    ],
)
def test_ragged_a2a_matches_reference_exchange(
    dp_size, tp_size, num_tokens, skew, weight_dtype, padded
):
    """Bitwise the reference exchange, which permutes with the SparseCore
    kernels above the auto threshold: with that threshold, and with the
    decode-step threshold that moves the local permute to one-hot matmuls."""
    devices = _require_eight_tpu_devices()
    mesh = Mesh(np.asarray(devices).reshape(dp_size, tp_size), (DP_AXIS, TP_AXIS))
    x, w1, w2, s1, s2, weights, ids, es = _inputs(8, tp_size, num_tokens, 64, skew=skew)
    weights = weights.astype(weight_dtype)
    if padded:
        # Padded tokens keep their expert ids but carry zero routing weights.
        weights = weights.reshape(8, num_tokens, TOPK).at[:, -5:].set(0)
        weights = weights.reshape(-1, TOPK)
    args = (x, w1, w2, s1, s2, weights, ids, es)
    common = dict(
        topk=TOPK, activation="silu", use_sparse_core=True, skip_padded_tokens=padded
    )
    reference_local = functools.partial(
        _reference_ragged_a2a_moe_local,
        tp_size=tp_size,
        dp_size=dp_size,
        onehot_moe_permute_threshold=resolve_onehot_permute_threshold(),
        **common,
    )
    spec = P((DP_AXIS, TP_AXIS))
    reference = jax.jit(
        jax.shard_map(
            lambda *a: reference_local(*a[:7], a[7].reshape(1)),
            mesh=mesh,
            in_specs=(spec,) * 8,
            out_specs=spec,
            check_vma=False,
        )
    )(*args)
    assert np.isfinite(np.asarray(reference, np.float32)).all()
    assert np.abs(np.asarray(reference, np.float32)).max() > 0
    reference = np.asarray(reference).view(np.uint16)
    stacked = tuple(a.reshape(dp_size, tp_size, -1, *a.shape[1:]) for a in args)
    for rule in ("auto", "decode"):
        got = jax.jit(
            functools.partial(
                ragged_a2a_moe,
                mesh=mesh,
                onehot_moe_permute_threshold=_onehot_threshold(
                    rule, dp_size, num_tokens
                ),
                **common,
            )
        )(*stacked)
        got = np.asarray(got).reshape(reference.shape[0], -1).view(np.uint16)
        np.testing.assert_array_equal(got, reference, err_msg=rule)


def test_exchange_capacity_sizes():
    # dp2 x tp4, top-10 of 512: ~74% of the 96 rows reach a rank, so the
    # rows stay full; the routes shrink to 2 x 120, rounded to 256.
    kw = dict(topk=10, local_num_experts=64, onehot_moe_permute_threshold=960)
    assert ra_capacity(dp_size=2, tp_size=4, num_tokens=48, factor=2.0, **kw) == (
        96,
        256,
    )
    assert ra_capacity(dp_size=2, tp_size=4, num_tokens=48, factor=0.0, **kw) == (
        96,
        960,
    )
    # dp8 x tp4 (16 experts per rank): ~27% of 96 rows, 30 routes.
    kw = dict(topk=10, local_num_experts=16, onehot_moe_permute_threshold=960)
    assert ra_capacity(dp_size=8, tp_size=4, num_tokens=12, factor=2.0, **kw) == (
        64,
        128,
    )
    # dp16 x tp4, 48 tokens per engine: 768 rows of 7680 routed rows exceed the
    # one-hot cap; capacity brings them under it.
    kw = dict(topk=10, local_num_experts=8, onehot_moe_permute_threshold=3840)
    assert ra_capacity(dp_size=16, tp_size=4, num_tokens=48, factor=2.0, **kw) == (
        240,
        256,
    )
    # dp8 x tp4, 88 tokens per engine: 400 rows carry 4000 routed rows, over
    # the one-hot cap, but the 512 bounded routes fit it.
    kw = dict(topk=10, local_num_experts=16, onehot_moe_permute_threshold=3840)
    assert ra_capacity(dp_size=8, tp_size=4, num_tokens=88, factor=2.0, **kw) == (
        400,
        512,
    )
    # At 96 tokens per engine x2 is 432 rows in 16-row tiles, 448 in 32-row.
    assert ra_capacity(dp_size=8, tp_size=4, num_tokens=96, factor=2.0, **kw) == (
        432,
        512,
    )
    assert ra_capacity(
        dp_size=8, tp_size=4, num_tokens=96, factor=2.0, row_tile=32, **kw
    ) == (448, 512)
    # Bounded routes above the one-hot threshold are not bounded.
    kw = dict(topk=10, local_num_experts=64, onehot_moe_permute_threshold=255)
    assert ra_capacity(dp_size=2, tp_size=4, num_tokens=48, factor=2.0, **kw) == (
        96,
        960,
    )
    # dp8 x tp4: past 2**24 capacity rows x group tokens (from 640 tokens per
    # engine on, prefill buckets included) the plan's compares outgrow the
    # step, so it runs the full size.
    kw = dict(topk=10, local_num_experts=16, onehot_moe_permute_threshold=3840)
    big = dict(dp_size=8, tp_size=4, factor=2.5, route_factor=3.0, row_tile=32, **kw)
    assert ra_capacity(num_tokens=576, **big) == (3168, 31680)
    assert ra_capacity(num_tokens=640, **big) == (5120, 51200)
    assert ra_capacity(num_tokens=8192, **big) == (65536, 655360)


def ra_capacity(**kw):
    return exchange_capacity(use_sparse_core=True, **kw)


# (dp, tp, tokens per engine, topk, skewed routing, rows x, routes x, the
# exchange the step's result comes from, as `capacity_branch` names it).
# Uniform routing reaches a rank with probability 0.236 per token at top-2
# and 0.77 at top-10: the "capacity" sizes sit at least 6 standard deviations
# above every rank's rows and routes, the uniform "overflow" ones at least
# 1.6 below each rank's mean rows, so that some rank of 8 overflows them with
# probability above 1 - 1e-9. The skewed routing puts nearly every route on
# DP position 0's ranks: at DP 2 each of its 4 ranks receives 42.6 of the 96
# token rows on average (standard deviation 4.9), 5 standard deviations past
# 16; at DP 8, rank 0 receives all 96.
CAPACITY_CASES = [
    (2, 4, 48, 10, False, 0.5, 0.0, "overflow"),  # dp2 x tp4
    (2, 4, 48, 10, False, 0.5, 3.0, "overflow"),
    (2, 4, 48, 10, False, 2.0, 0.0, "full"),  # rows past the group's tokens
    (2, 4, 48, 10, False, 2.0, 3.0, "full"),
    (2, 4, 92, 10, False, 1.2, 0.0, "capacity"),
    (2, 4, 92, 10, False, 1.2, 3.0, "capacity"),
    (2, 4, 48, 2, False, 0.5, 0.0, "overflow"),  # ~24% occupancy
    (2, 4, 48, 2, False, 0.5, 3.0, "overflow"),
    (2, 4, 48, 2, False, 2.0, 0.0, "capacity"),
    (2, 4, 48, 2, False, 2.0, 3.0, "capacity"),
    (2, 4, 48, 2, True, 0.5, 0.0, "overflow"),  # skewed onto DP position 0
    (2, 4, 48, 2, True, 0.5, 3.0, "overflow"),
    (4, 2, 24, 2, False, 0.5, 0.0, "overflow"),
    (4, 2, 24, 2, False, 2.0, 0.0, "capacity"),
    (4, 2, 24, 2, False, 2.0, 3.0, "capacity"),
    (8, 1, 48, 10, False, 0.5, 0.0, "overflow"),  # 8 members, 3840 routed rows
    (8, 1, 48, 10, False, 0.5, 3.0, "overflow"),
    (8, 1, 48, 10, False, 1.15, 0.0, "capacity"),
    (8, 1, 48, 10, False, 1.15, 3.0, "capacity"),
    (8, 1, 48, 10, False, 2.0, 0.0, "full"),
    (8, 1, 12, 2, True, 0.5, 0.0, "overflow"),
    (8, 1, 12, 2, True, 2.0, 0.0, "overflow"),
    (8, 1, 12, 2, True, 2.0, 3.0, "overflow"),
]


@pytest.mark.timeout(900, method="thread")
@pytest.mark.multichip
@pytest.mark.parametrize(
    "dp_size,tp_size,num_tokens,topk,skew,factor,route_factor,branch", CAPACITY_CASES
)
def test_capacity_exchange_matches_full_exchange(
    monkeypatch, dp_size, tp_size, num_tokens, topk, skew, factor, route_factor, branch
):
    """Bitwise the full-size exchange, whether the step fits the capacity
    buffers or overflows into the full-size path. The program checks the
    step against the capacity sizes and returns the exchange it takes."""
    devices = _require_eight_tpu_devices()
    mesh = Mesh(np.asarray(devices).reshape(dp_size, tp_size), (DP_AXIS, TP_AXIS))
    x, w1, w2, s1, s2, weights, ids, es = _inputs(
        8, tp_size, num_tokens, 64, skew=skew, topk=topk
    )
    stacked = tuple(
        a.reshape(dp_size, tp_size, -1, *a.shape[1:])
        for a in (x, w1, w2, s1, s2, weights, ids, es)
    )
    threshold = resolve_onehot_permute_threshold(dp_size * num_tokens * topk)
    common = dict(
        mesh=mesh,
        topk=topk,
        activation="silu",
        use_sparse_core=True,
        onehot_moe_permute_threshold=threshold,
    )
    full = jax.jit(functools.partial(ragged_a2a_moe, **common))(*stacked)
    full = np.asarray(full)
    assert np.isfinite(full.astype(np.float32)).all()
    assert np.abs(full.astype(np.float32)).max() > 0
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
    got = jax.jit(
        functools.partial(
            ragged_a2a_moe,
            capacity_factor=factor,
            route_factor=route_factor,
            **common,
        )
    )(*stacked)
    # Fewer capacity rows than group tokens: the program checks the step.
    assert set(checks) == (set() if branch == "full" else {(rows, routes)})
    got = np.asarray(got)
    assert np.isfinite(got.astype(np.float32)).all()
    np.testing.assert_array_equal(got.view(np.uint16), full.view(np.uint16))


@pytest.mark.timeout(900, method="thread")
@pytest.mark.multichip
@pytest.mark.parametrize("weight_dtype", [jnp.bfloat16, jnp.float32])
def test_capacity_exchange_runs_both_branches(monkeypatch, weight_dtype):
    """One step that fits the capacity buffers, one that overflows them (every
    token routed to rank 0's experts), through the same jitted program; with
    float32 routing weights the routing is gathered unpacked. The program
    checks both steps against the capacity sizes, and with the full-size
    exchange's rows NaN it returns the capacity exchange's rows on the step
    that fits and NaN rows on the one that overflows: it runs the full-size
    exchange on the overflowing step only."""
    devices = _require_eight_tpu_devices()
    mesh = Mesh(np.asarray(devices).reshape(2, 4), (DP_AXIS, TP_AXIS))
    threshold = resolve_onehot_permute_threshold(2 * 48 * 2)
    common = dict(
        mesh=mesh,
        topk=2,
        activation="silu",
        use_sparse_core=True,
        onehot_moe_permute_threshold=threshold,
    )
    args = _inputs(8, 4, 48, 64, skew=False, topk=2)
    args = args[:5] + (args[5].astype(weight_dtype),) + args[6:]
    # Experts 0 and 1 are both rank 0's: it receives all 96 token rows. Under
    # the uniform top-2 routing a token reaches a given rank with probability
    # 0.236, so a rank receives 22.7 of the 96 token rows on average
    # (standard deviation 4.2) and each (engine, TP position) sends as many
    # (standard deviation 3.2): the 48 capacity rows sit at least 6 standard
    # deviations above every count.
    hot = jnp.broadcast_to(jnp.asarray([0, 1], jnp.int32), args[6].shape)
    steps, sizes = [], set()
    for ids, want in ((args[6], "capacity"), (hot, "overflow")):
        rows, routes, branch = capacity_branch(
            ids,
            dp_size=2,
            tp_size=4,
            num_tokens=48,
            topk=2,
            local_num_experts=8,
            capacity_factor=2.0,
            route_factor=0.0,
        )
        assert branch == want
        sizes.add((rows, routes))
        step = (*args[:6], ids, args[7])
        steps.append((tuple(a.reshape(2, 4, -1, *a.shape[1:]) for a in step), want))
    checks = capacity_checks(monkeypatch)
    full_run = jax.jit(functools.partial(ragged_a2a_moe, **common))
    capacity = functools.partial(ragged_a2a_moe, capacity_factor=2.0, **common)
    capacity_run = jax.jit(capacity)
    fulls = []
    for stacked, _ in steps:
        full = np.asarray(full_run(*stacked)).view(np.uint16)
        got = np.asarray(capacity_run(*stacked)).view(np.uint16)
        np.testing.assert_array_equal(got, full)
        fulls.append(full)
    # The capacity program checks every step against the capacity sizes.
    assert set(checks) == sizes
    # The same program traced again (a new function) with the full-size
    # exchange's rows NaN.
    poison_exchange(monkeypatch, "full")
    marked_run = jax.jit(functools.partial(capacity))
    for (stacked, want), full in zip(steps, fulls, strict=True):
        got = np.asarray(marked_run(*stacked))
        if want == "capacity":
            np.testing.assert_array_equal(got.view(np.uint16), full)
        else:
            assert np.isnan(got.astype(np.float32)).all()


def _overflow_reference(ids, tp_size, local_num_experts, rows, routes):
    dp_size, num_tokens, _ = ids.shape
    num_ranks = dp_size * tp_size
    hit = np.zeros((dp_size, num_tokens, num_ranks), bool)
    rank_routes = np.zeros(num_ranks, int)
    for s in range(dp_size):
        for t in range(num_tokens):
            for e in ids[s, t]:
                hit[s, t, e // local_num_experts] = True
                rank_routes[e // local_num_experts] += 1
    recv = hit.sum(axis=(0, 1))
    send = hit.reshape(dp_size, num_tokens, dp_size, tp_size).sum(axis=(1, 2))
    return bool(rank_routes.max() > routes or recv.max() > rows or send.max() > rows)


@pytest.mark.multichip
@pytest.mark.parametrize("dp_size,tp_size", [(2, 4), (4, 2), (8, 1)])
@pytest.mark.parametrize("topk", [2, 10])
def test_capacity_overflow_matches_brute_force(dp_size, tp_size, topk):
    devices = jax.devices()
    if len(devices) < 8:
        pytest.skip("needs 8 devices")
    local = 8
    rng = np.random.default_rng(dp_size * 10 + topk)
    ids = np.stack(
        [
            np.stack(
                [
                    rng.choice(dp_size * tp_size * local, topk, replace=False)
                    for _ in range(12)
                ]
            )
            for _ in range(dp_size)
        ]
    ).astype(np.int32)
    mesh = Mesh(np.asarray(devices[:8]).reshape(dp_size, tp_size), (DP_AXIS, TP_AXIS))
    for rows, routes in [
        (4, 1000),
        (8, 1000),
        (12, 1000),
        (24, 10),
        (24, 20),
        (24, 1000),
    ]:
        body = functools.partial(
            _capacity_overflow,
            tp_size=tp_size,
            local_num_experts=local,
            rows=rows,
            routes=routes,
        )
        got = jax.jit(
            jax.shard_map(
                lambda g, body=body: body(g[0, 0])[None, None],
                mesh=mesh,
                in_specs=P(DP_AXIS, TP_AXIS),
                out_specs=P(DP_AXIS, TP_AXIS),
                check_vma=False,
            )
        )(
            jnp.broadcast_to(
                jnp.asarray(ids)[None, None], (dp_size, tp_size) + ids.shape
            )
        )
        want = _overflow_reference(ids, tp_size, local, rows, routes)
        assert (np.asarray(got) == want).all(), (rows, routes)


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "num_tokens,max_local_routes,threshold",
    [
        (400, 512, 3840),  # dp8 x tp4 rank at 88 tokens per engine
        (96, 256, 512),  # dp2 x tp4 rank, threshold below all 960 routes
    ],
)
def test_local_routes_bound_above_threshold_matches_sparse_core(
    num_tokens, max_local_routes, threshold
):
    """With all routes over the one-hot threshold but the local bound under it,
    the local-routes path runs and gives the SparseCore path's output
    bitwise."""
    assert max_local_routes <= threshold < num_tokens * TOPK
    _require_tpu()
    num_experts, local = 64, 8
    x, w1, w2, s1, s2, weights, ids, _ = _inputs(
        8, 1, num_tokens, num_experts, skew=False
    )
    x, weights, ids = x[:num_tokens], weights[:num_tokens], ids[:num_tokens]
    # Rank 0 hosts experts 0..7; keep the local routes within the bound.
    ids_np = np.array(ids)
    local_rows = np.nonzero((ids_np < local).any(axis=1))[0]
    drop = local_rows[
        np.cumsum((ids_np[local_rows] < local).sum(axis=1)) > max_local_routes
    ]
    ids_np[drop] = np.where(ids_np[drop] < local, ids_np[drop] + local, ids_np[drop])
    ids = jnp.asarray(ids_np)
    assert (ids_np < local).sum() <= max_local_routes
    kw = dict(
        experts_start=jnp.int32(0),
        topk=TOPK,
        activation="silu",
        use_sparse_core=True,
        onehot_moe_permute_threshold=threshold,
    )
    args = (x, w1[:local], w2[:local], s1[:local], s2[:local], weights, ids)
    local_routes = mock.patch.object(
        exchange_gmm,
        "onehot_moe_local_routes",
        wraps=exchange_gmm.onehot_moe_local_routes,
    )
    copy = fused_moe.fused_moe_func
    with jax.default_device(jax.devices()[0]):
        want = jax.jit(functools.partial(copy, **kw))(*args)
        # The copy is jitted: drop its traces so the spy sees this one.
        copy.clear_cache()
        with local_routes as spy:
            got = jax.jit(
                functools.partial(copy, max_local_routes=max_local_routes, **kw)
            )(*args)
        copy.clear_cache()
    spy.assert_called_once()
    assert spy.call_args.kwargs["max_local_routes"] == max_local_routes
    want = np.asarray(want)
    assert np.isfinite(want.astype(np.float32)).all()
    assert np.abs(want.astype(np.float32)).max() > 0
    np.testing.assert_array_equal(np.asarray(got).view(np.uint16), want.view(np.uint16))


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "num_tokens,max_local_routes,skip_padded",
    [
        (96, 128, False),  # dp2 x tp4 rank: 96 rows, ~120 local routes
        (96, 256, False),
        (96, 256, True),
        (384, 1024, False),  # 8 members: 3840 routed rows
        (64, 640, False),  # bound at the routed rows: no rows skipped
    ],
)
def test_local_routes_matches_onehot_path(num_tokens, max_local_routes, skip_padded):
    """``max_local_routes`` gives the one-hot path's output bitwise when the
    local routes fit."""
    _require_tpu()
    num_experts, local = 64, 8
    x, w1, w2, s1, s2, weights, ids, _ = _inputs(
        8, 1, num_tokens, num_experts, skew=False
    )
    x, weights, ids = x[:num_tokens], weights[:num_tokens], ids[:num_tokens]
    if skip_padded:
        weights = weights.at[-7:].set(0)
    # Rank 0 hosts experts 0..7; keep the local routes within the bound.
    ids_np = np.array(ids)
    local_rows = np.nonzero((ids_np < local).any(axis=1))[0]
    keep = max_local_routes
    drop = local_rows[np.cumsum((ids_np[local_rows] < local).sum(axis=1)) > keep]
    ids_np[drop] = np.where(ids_np[drop] < local, ids_np[drop] + local, ids_np[drop])
    ids = jnp.asarray(ids_np)
    assert (ids_np < local).sum() <= max_local_routes
    threshold = num_tokens * TOPK
    kw = dict(
        experts_start=jnp.int32(0),
        topk=TOPK,
        activation="silu",
        use_sparse_core=True,
        onehot_moe_permute_threshold=threshold,
        skip_padded_tokens=skip_padded,
    )
    args = (x, w1[:local], w2[:local], s1[:local], s2[:local], weights, ids)
    local_routes = mock.patch.object(
        exchange_gmm,
        "onehot_moe_local_routes",
        wraps=exchange_gmm.onehot_moe_local_routes,
    )
    copy = fused_moe.fused_moe_func
    with jax.default_device(jax.devices()[0]):
        want = jax.jit(functools.partial(copy, **kw))(*args)
        # The copy is jitted: drop its traces so the spy sees this one.
        copy.clear_cache()
        with local_routes as spy:
            got = jax.jit(
                functools.partial(copy, max_local_routes=max_local_routes, **kw)
            )(*args)
        copy.clear_cache()
    spy.assert_called_once()
    assert spy.call_args.kwargs["max_local_routes"] == max_local_routes
    assert spy.call_args.kwargs["skip_padded_tokens"] == skip_padded
    want = np.asarray(want)
    assert np.isfinite(want.astype(np.float32)).all()
    assert np.abs(want.astype(np.float32)).max() > 0
    np.testing.assert_array_equal(np.asarray(got).view(np.uint16), want.view(np.uint16))


def test_exchange_capacity_route_factor():
    # dp8 x tp4, 48 tokens per engine: ~105 rows and 120 routes per rank on
    # average.
    kw = dict(
        dp_size=8,
        tp_size=4,
        num_tokens=48,
        topk=10,
        local_num_experts=16,
        onehot_moe_permute_threshold=3840,
        use_sparse_core=True,
    )
    assert exchange_capacity(factor=2.0, **kw) == (224, 256)
    # The full-size exchange's 3840 routes stay one-hot: factors capped at 2.
    assert exchange_capacity(factor=2.5, route_factor=3.0, **kw) == (224, 256)
    # Without the SparseCore no step is one-hot: no cap and no route bound.
    no_sc = kw | {"use_sparse_core": False}
    assert exchange_capacity(factor=2.5, route_factor=3.0, **no_sc) == (272, 2720)
    kw["onehot_moe_permute_threshold"] = 3839
    assert exchange_capacity(factor=2.0, route_factor=3.0, **kw) == (224, 384)
    assert exchange_capacity(factor=2.5, route_factor=3.0, **kw) == (272, 384)
    # 92 tokens per engine: 7360 routes leave the one-hot path.
    kw.update(num_tokens=92, onehot_moe_permute_threshold=3840)
    assert exchange_capacity(factor=2.5, route_factor=3.0, **kw) == (512, 768)
    # Route bounds above the one-hot threshold are not bounded.
    kw["onehot_moe_permute_threshold"] = 512
    assert exchange_capacity(factor=2.5, route_factor=3.0, **kw) == (512, 5120)


def _routes_only_ids(num_tokens, local):
    """Top-2 routing on 8 members of 8 experts: token n routes to experts
    n % 64 and (n + 32) % 64, so every member gets 2 * tokens / 8 rows and
    routes; tokens whose first expert is on member 0 send their second route
    there too, which raises member 0's routes by half and keeps its rows."""
    n = np.arange(8 * num_tokens)
    ids = np.stack([n % 64, (n + 32) % 64], axis=1)
    on0 = ids[:, 0] // local == 0
    ids[on0, 1] = (ids[on0, 0] + 1) % local
    return ids.reshape(8, num_tokens, 2).astype(np.int32)


@pytest.mark.timeout(900, method="thread")
@pytest.mark.multichip
def test_route_factor_keeps_route_only_overflow_off_the_full_exchange():
    """A step whose rows fit and whose busiest rank's routes pass the row
    factor's route bound: with the route factor it stays on the capacity
    path; both match the full-size exchange bitwise, and the route factor
    sizes the capacity exchange's routes and its local MoE."""
    devices = _require_eight_tpu_devices()
    mesh = Mesh(np.asarray(devices).reshape(8, 1), (DP_AXIS, TP_AXIS))
    num_tokens, local, topk = 48, 8, 2
    threshold = resolve_onehot_permute_threshold(8 * num_tokens * topk)
    ids = _routes_only_ids(num_tokens, local)
    common = dict(
        mesh=mesh,
        topk=topk,
        activation="silu",
        use_sparse_core=True,
        onehot_moe_permute_threshold=threshold,
    )
    base = _inputs(8, 1, num_tokens, 64, skew=False, topk=topk)
    args = base[:6] + (jnp.asarray(ids.reshape(-1, topk)), base[7])
    stacked = tuple(a.reshape(8, 1, -1, *a.shape[1:]) for a in args)
    full = np.asarray(jax.jit(functools.partial(ragged_a2a_moe, **common))(*stacked))
    assert np.abs(full.astype(np.float32)).max() > 0
    for route_factor, want in [(0.0, "overflow"), (2.5, "capacity")]:
        rows, routes, branch = capacity_branch(
            ids,
            dp_size=8,
            tp_size=1,
            num_tokens=num_tokens,
            topk=topk,
            local_num_experts=local,
            capacity_factor=1.25,
            route_factor=route_factor,
        )
        assert branch == want
        local_spy = mock.patch.object(
            exchange_gmm,
            "onehot_moe_local_routes",
            wraps=exchange_gmm.onehot_moe_local_routes,
        )
        # The local MoE is jitted: drop its traces so the spy sees this one.
        fused_moe.fused_moe_func.clear_cache()
        with pytest.MonkeyPatch.context() as patch, local_spy as local_routes:
            checks = capacity_checks(patch)
            # The other exchange returns NaN rows: a finite result is this
            # one's.
            poison_other_exchange(patch, branch)
            got = jax.jit(
                functools.partial(
                    ragged_a2a_moe,
                    capacity_factor=1.25,
                    route_factor=route_factor,
                    **common,
                )
            )(*stacked)
        fused_moe.fused_moe_func.clear_cache()
        assert set(checks) == {(rows, routes)}
        bounds = [c.kwargs["max_local_routes"] for c in local_routes.call_args_list]
        assert routes in bounds
        got = np.asarray(got)
        assert np.isfinite(got.astype(np.float32)).all()
        np.testing.assert_array_equal(got.view(np.uint16), full.view(np.uint16))


@pytest.mark.timeout(900, method="thread")
@pytest.mark.multichip
def test_capacity_exchange_matches_full_exchange_on_hot_experts(monkeypatch):
    """Routing skewed toward a few hot experts (each layer draws a token's
    top-10 of 128 experts with Zipf weights over its own expert order) on one
    TP rank's DP group: 8 members with 16 experts each and 48 tokens per
    member. Every capacity variant overflows on every layer and returns the
    full-size exchange's result bitwise, from the full-size exchange."""
    devices = _require_eight_tpu_devices()
    mesh = Mesh(np.asarray(devices).reshape(8, 1), (DP_AXIS, TP_AXIS))
    num_layers, topk = 4, 10
    hidden, inter, local, num_tokens = 256, 256, 16, 48
    num_experts = 8 * local
    k1, k2, kx, kw = jax.random.split(jax.random.key(0), 4)
    w1 = jax.random.normal(k1, (num_experts, hidden, 2 * inter)) / 8
    w2 = jax.random.normal(k2, (num_experts, inter, hidden)) / 8
    w1, s1 = quantize_to_native_fp4_kmajor(w1, 256, pack=False)
    w2, s2 = quantize_to_native_fp4_kmajor(w2, 256, pack=False)
    es = jnp.arange(8, dtype=jnp.int32) * local
    x = (jax.random.normal(kx, (8 * num_tokens, hidden)) / 4).astype(jnp.bfloat16)
    weights = jax.nn.softmax(jax.random.normal(kw, (8 * num_tokens, topk)), -1)
    weights = weights.astype(jnp.bfloat16)
    threshold = resolve_onehot_permute_threshold(8 * num_tokens * topk)
    common = dict(
        mesh=mesh,
        topk=topk,
        activation="silu",
        use_sparse_core=True,
        onehot_moe_permute_threshold=threshold,
    )
    variants = {
        "full": {},
        "rows": dict(capacity_factor=0.6),
        "routes": dict(capacity_factor=0.6, route_factor=0.8),
        "both": dict(capacity_factor=0.75, route_factor=0.8),
        "tight": dict(capacity_factor=0.45, route_factor=0.4),
    }
    runs = {
        name: jax.jit(functools.partial(ragged_a2a_moe, **knobs, **common))
        for name, knobs in variants.items()
    }
    sizes = set()
    checks = capacity_checks(monkeypatch)
    # The capacity exchange returns NaN rows: a finite result is the
    # full-size exchange's.
    poison_exchange(monkeypatch, "capacity")
    rng = np.random.default_rng(0)
    zipf = 1.0 / np.arange(1, num_experts + 1)
    for layer in range(num_layers):
        hot = rng.permutation(zipf)
        hot /= hot.sum()
        ids = np.stack(
            [
                rng.choice(num_experts, topk, replace=False, p=hot)
                for _ in range(8 * num_tokens)
            ]
        ).astype(np.int32)
        # The rank of a layer's hottest experts receives nearly every token
        # row (at least 354 of the 384 in 300 draws of such layers), past
        # every variant's capacity rows (at most 224).
        for name, knobs in variants.items():
            rows, routes, branch = capacity_branch(
                ids,
                dp_size=8,
                tp_size=1,
                num_tokens=num_tokens,
                topk=topk,
                local_num_experts=local,
                capacity_factor=knobs.get("capacity_factor", 0.0),
                route_factor=knobs.get("route_factor", 0.0),
            )
            assert branch == ("full" if name == "full" else "overflow"), name
            if name != "full":
                sizes.add((rows, routes))
        args = (x, w1, w2, s1, s2, weights, jnp.asarray(ids), es)
        stacked = tuple(a.reshape(8, 1, -1, *a.shape[1:]) for a in args)
        full = np.asarray(runs["full"](*stacked))
        assert np.abs(full.astype(np.float32)).max() > 0
        assert np.isfinite(full.astype(np.float32)).all()
        for name, run in runs.items():
            got = np.asarray(run(*stacked)).view(np.uint16)
            np.testing.assert_array_equal(
                got, full.view(np.uint16), err_msg=f"layer {layer} {name}"
            )
    # Each capacity variant's program checks the steps against its sizes.
    assert set(checks) == sizes
