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
"""SPMD TP-replica numerical checks on one host, plus a two-host regression.

Single-host tests use eight local TPU devices, with deliberately permuted mesh
order. Run with TPU_SKIP_MDS_QUERY=true and select ``-k single_host``. Device
queries happen during fixture setup, never during pytest collection.
"""

import json
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from tests.kernels.fused_moe.expert_ids_test_utils import (
    REORDERED_MESH,
    ROUTING_EXCHANGES,
    assert_program_runs,
    pin_routing_exchange,
)
from vllm_torchtpu.kernels.fused_moe.v2 import (
    AXIS,
    WeightFormat,
    fused_ep_moe_v2,
    layer,
)
from vllm_torchtpu.kernels.fused_moe.v2.host import U32_SUBLANE_TILE
from vllm_torchtpu.kernels.fused_moe.v2.token_parallel import replica_wire_rows

pytestmark = pytest.mark.multichip

_TP2_PERMUTED = ((6, 1), (4, 3), (0, 7), (2, 5))
_TP4_PERMUTED = ((7, 1, 4, 2), (6, 0, 5, 3))
# The number of experts `_run_layer` routes each row to.
_TOPK = 4


@pytest.fixture(scope="module")
def single_host_mesh():
    devices = jax.local_devices()
    if len(devices) < 8 or devices[0].platform != "tpu":
        pytest.skip("requires eight local TPU devices")
    # Group members are mesh positions, not physical device ids.
    order = (3, 0, 6, 1, 7, 4, 2, 5)
    return Mesh(np.asarray([devices[i] for i in order]), (AXIS,))


def _make_inputs(mesh, groups, rows, weight_format):
    ep = mesh.shape[AXIS]
    owner = [0] * ep
    for i, group in enumerate(groups):
        for device in group:
            owner[device] = i
    rank = jax.device_put(
        np.arange(ep, dtype=np.int32).reshape(ep, 1), NamedSharding(mesh, P(AXIS))
    )

    def init(rank_l):
        me = rank_l[0, 0]
        group_id = jnp.asarray(owner, dtype=jnp.int32)[me]
        tk = jax.random.split(jax.random.fold_in(jax.random.key(123), group_id), 2)
        wk = jax.random.split(jax.random.fold_in(jax.random.key(456), me), 2)
        x = (jax.random.normal(tk[0], (rows, 512)) * 0.2).astype(jnp.bfloat16)
        gate = jax.random.normal(tk[1], (rows, 2 * ep))

        def weights(key, width):
            raw = jax.random.normal(key, (2, 512, width)) / jnp.sqrt(512.0)
            fp4 = weight_format == WeightFormat.FP4
            dtype = jnp.float4_e2m1fn if fp4 else jnp.float8_e4m3fn
            maximum = 6.0 if fp4 else float(jnp.finfo(dtype).max)
            scale = jnp.maximum(
                jnp.max(jnp.abs(raw), axis=1, keepdims=True) / maximum, 1e-12
            )
            weight = (raw / scale).astype(dtype)
            # FP4 uses one contraction block, FP8 uses per-channel scales.
            return weight, scale if fp4 else scale[:, 0, :]

        w1, s1 = weights(wk[0], 1024)
        w2, s2 = weights(wk[1], 512)
        return x, w1, w2, s1, s2, gate

    inputs = jax.jit(
        jax.shard_map(
            init, mesh=mesh, in_specs=P(AXIS), out_specs=(P(AXIS),) * 6, check_vma=False
        )
    )(rank)
    return rank, inputs


def _run_layer(
    mesh,
    rank,
    inputs,
    groups,
    weight_format,
    sharded_plan,
    *,
    scoring_fn="softmax",
    score_bias=None,
    routed_scaling_factor=1.0,
    renormalize=True,
    return_expert_ids=False,
    program_check=None,
    **kernel_kwargs,
):
    input_rows = inputs[0].shape[0] // mesh.shape[AXIS]
    # The original router accepts aligned blocks or a whole power-of-two
    # array. Pad unsupported reference inputs here, as the serving runner
    # does, without widening the kernel's no-replica contract.
    reference_padding = 0
    if groups is None and input_rows & (input_rows - 1):
        reference_padding = -input_rows % U32_SUBLANE_TILE
    if reference_padding:

        def pad(x, gate):
            return (
                jnp.pad(x, ((0, reference_padding), (0, 0))),
                jnp.pad(
                    gate, ((0, reference_padding), (0, 0)), constant_values=-jnp.inf
                ),
            )

        x, gate = jax.shard_map(
            pad,
            mesh=mesh,
            in_specs=(P(AXIS), P(AXIS)),
            out_specs=(P(AXIS), P(AXIS)),
            check_vma=False,
        )(inputs[0], inputs[-1])
        inputs = (x, *inputs[1:-1], gate)

    def run(rank_arg, bias_arg, *args):
        return fused_ep_moe_v2(
            *args,
            topk=_TOPK,
            renormalize=renormalize,
            mesh=mesh,
            capacity=128,
            weight_format=weight_format,
            rhs_qb=512 if weight_format == WeightFormat.FP4 else None,
            rank=rank_arg,
            sharded_plan=sharded_plan,
            token_replica_groups=groups,
            scoring_fn=scoring_fn,
            score_bias=bias_arg,
            routed_scaling_factor=routed_scaling_factor,
            return_expert_ids=return_expert_ids,
            **kernel_kwargs,
        )

    if program_check is not None:
        program_check(jax.jit(run).lower(rank, score_bias, *inputs).as_text())
    result = jax.jit(run)(rank, score_bias, *inputs)
    if reference_padding:
        result = jax.shard_map(
            lambda outputs: jax.tree.map(lambda rows: rows[:input_rows], outputs),
            mesh=mesh,
            in_specs=P(AXIS),
            out_specs=P(AXIS),
            check_vma=False,
        )(result)
    return jax.block_until_ready(result)


def _assert_outputs_match(actual, reference, rows, groups):
    assert actual.shape == reference.shape
    refs = {
        s.device.id: np.asarray(s.data).astype(np.float32)
        for s in reference.addressable_shards
    }
    stats = {}
    by_rank = {}
    for shard in actual.addressable_shards:
        got = np.asarray(shard.data).astype(np.float32)
        want = refs[shard.device.id]
        assert np.isfinite(got).all() and np.isfinite(want).all()
        assert got.shape == want.shape == (rows, 512)
        assert np.linalg.norm(want) > 1e-8, "zero output is not a useful oracle"
        delta = got - want
        relative = float(np.linalg.norm(delta) / max(np.linalg.norm(want), 1e-20))
        worst = float(
            np.max(
                np.linalg.norm(delta, axis=1)
                / np.maximum(np.linalg.norm(want, axis=1), 1e-20)
            )
        )
        assert relative < 0.002, (shard.device.id, relative)
        assert worst < 0.01, (shard.device.id, worst)
        stats[str(shard.device.id)] = {
            "relative_l2": relative,
            "worst_token_relative_l2": worst,
            "bitwise_equal": bool(np.array_equal(got, want)),
        }
        by_rank[shard.index[0].start // rows] = got
    # Every TP member must regain the complete output in the same row order.
    for group in groups:
        local = [by_rank[r] for r in group if r in by_rank]
        for output in local[1:]:
            np.testing.assert_array_equal(output, local[0])
    return stats


@pytest.mark.nightly
@pytest.mark.parametrize(
    "weight_format", [WeightFormat.FP8, WeightFormat.FP4], ids=["fp8", "fp4"]
)
@pytest.mark.parametrize("sharded_plan", [False, True], ids=["full", "sharded"])
@pytest.mark.parametrize(
    "groups,rows",
    [
        pytest.param(tuple((i,) for i in range(8)), 32, id="tp1"),
        pytest.param(((0, 1), (2, 3), (4, 5), (6, 7)), 256, id="tp2-aligned"),
        pytest.param(_TP2_PERMUTED, 24, id="tp2-permuted-padding"),
        pytest.param(_TP4_PERMUTED, 7, id="tp4-permuted-tail"),
        pytest.param(_TP4_PERMUTED, 1, id="tp4-empty-members"),
    ],
)
def test_single_host_replicas_match_original_layer(
    single_host_mesh, groups, rows, weight_format, sharded_plan
):
    mesh = single_host_mesh
    rank, inputs = _make_inputs(mesh, groups, rows, weight_format)
    reference = _run_layer(mesh, rank, inputs, None, weight_format, sharded_plan)
    actual = _run_layer(mesh, rank, inputs, groups, weight_format, sharded_plan)
    _assert_outputs_match(actual, reference, rows, groups)


# The expert-id tests in this file run per PR, and the rest run nightly.
# Without them, no per-PR test reads a group's expert ids from the routing
# exchange.
@pytest.mark.parametrize("routing_exchange", ROUTING_EXCHANGES)
@pytest.mark.parametrize(
    "groups,rows",
    [
        pytest.param(((0, 1), (2, 3), (4, 5), (6, 7)), 256, id="tp2-aligned"),
        pytest.param(_TP2_PERMUTED, 24, id="tp2-permuted-padding"),
        pytest.param(_TP4_PERMUTED, 7, id="tp4-permuted-tail"),
        pytest.param(_TP4_PERMUTED, 1, id="tp4-empty-members"),
    ],
)
def test_single_host_replicas_return_every_rows_expert_ids(
    monkeypatch,
    single_host_mesh,
    groups,
    rows,
    routing_exchange,
):
    """Each TP member routes only its share of the group's rows and returns
    the experts of every row it was given, in input order. The layer's output
    does not change. This holds for the default payload, the route-plan kernel
    and the run-copy payload."""
    pin_routing_exchange(monkeypatch, routing_exchange)
    mesh = single_host_mesh
    rank, inputs = _make_inputs(mesh, groups, rows, WeightFormat.FP8)

    def run(**kwargs):
        return _run_layer(
            mesh,
            rank,
            inputs,
            groups,
            WeightFormat.FP8,
            sharded_plan=True,
            # The EP ranks are not in mesh order, so the test fails if the
            # returned ids are in mesh order.
            mesh_ep_ranks=REORDERED_MESH,
            use_route_kernel=routing_exchange == "route_kernel",
            **kwargs,
        )

    out, expert_ids = run(
        return_expert_ids=True,
        program_check=lambda program: assert_program_runs(program, routing_exchange),
    )
    scores = layer._apply_scoring_fn(inputs[-1], "softmax")
    want = jax.lax.top_k(scores, _TOPK)[1]
    np.testing.assert_array_equal(np.asarray(expert_ids), np.asarray(want))
    np.testing.assert_array_equal(np.asarray(out), np.asarray(run()))


@pytest.mark.parametrize("routing_exchange", ROUTING_EXCHANGES)
def test_single_host_replicas_return_expert_0_for_a_nan_row_with_hash_ids(
    monkeypatch, single_host_mesh, routing_exchange
):
    """Hash ids are never 0 here, so the NaN row's ids are 0 only if the layer
    masks them."""
    pin_routing_exchange(monkeypatch, routing_exchange)
    mesh = single_host_mesh
    groups, rows, nan_row = _TP2_PERMUTED, 24, 1
    rank, inputs = _make_inputs(mesh, groups, rows, WeightFormat.FP8)
    ep = mesh.shape[AXIS]
    sharding = NamedSharding(mesh, P(AXIS))
    # Every member of a group holds the same rows, so we set the same local
    # row on every shard.
    gate = np.array(inputs[-1])
    gate[nan_row::rows] = np.nan
    slots = np.arange(rows * _TOPK).reshape(rows, _TOPK)
    hash_ids = np.tile(1 + slots % (2 * ep - 1), (ep, 1)).astype(np.int32)
    out, expert_ids = _run_layer(
        mesh,
        rank,
        (*inputs[:-1], jax.device_put(gate, sharding)),
        groups,
        WeightFormat.FP8,
        sharded_plan=True,
        hash_topk_ids=jax.device_put(hash_ids, sharding),
        return_expert_ids=True,
        use_route_kernel=routing_exchange == "route_kernel",
        program_check=lambda program: assert_program_runs(program, routing_exchange),
    )
    want = hash_ids.copy()
    want[nan_row::rows] = 0
    np.testing.assert_array_equal(np.asarray(expert_ids), want)
    assert np.isfinite(np.asarray(out).astype(np.float32)).all()


@pytest.mark.nightly
@pytest.mark.parametrize(
    "weight_format", [WeightFormat.FP8, WeightFormat.FP4], ids=["fp8", "fp4"]
)
@pytest.mark.parametrize("sharded_plan", [False, True], ids=["full", "sharded"])
@pytest.mark.parametrize(
    "scoring_fn,renormalize,scale",
    [
        pytest.param("softmax", True, 1.75, id="softmax"),
        pytest.param("sigmoid", False, 2.5, id="sigmoid"),
        pytest.param("sqrtsoftplus", True, 0.75, id="sqrtsoftplus"),
    ],
)
def test_single_host_replica_routing_options(
    single_host_mesh, weight_format, sharded_plan, scoring_fn, renormalize, scale
):
    mesh = single_host_mesh
    groups, rows = _TP2_PERMUTED, 17
    rank, inputs = _make_inputs(mesh, groups, rows, weight_format)
    bias = jax.device_put(
        np.linspace(-4, 4, 2 * mesh.shape[AXIS], dtype=np.float32),
        NamedSharding(mesh, P()),
    )
    options = dict(scoring_fn=scoring_fn, score_bias=bias, renormalize=renormalize)
    reference = _run_layer(
        mesh,
        rank,
        inputs,
        None,
        weight_format,
        sharded_plan,
        routed_scaling_factor=scale,
        **options,
    )
    actual = _run_layer(
        mesh,
        rank,
        inputs,
        groups,
        weight_format,
        sharded_plan,
        routed_scaling_factor=scale,
        **options,
    )
    _assert_outputs_match(actual, reference, rows, groups)

    # Independent controls ensure non-default routing options affect outputs;
    # comparison with the same kernel alone would miss a dropped argument.
    unit_scale = _run_layer(
        mesh, rank, inputs, groups, weight_format, sharded_plan, **options
    )
    # Each output is rounded to BF16 independently. Two rounding errors can
    # accumulate to roughly 2 * 2**-8 when comparing a non-power-of-two scale.
    np.testing.assert_allclose(
        np.asarray(actual).astype(np.float32),
        np.asarray(unit_scale).astype(np.float32) * scale,
        rtol=0.008,
        atol=1e-7,
    )
    without_bias = _run_layer(
        mesh,
        rank,
        inputs,
        groups,
        weight_format,
        sharded_plan,
        scoring_fn=scoring_fn,
        routed_scaling_factor=scale,
        renormalize=renormalize,
    )
    assert not np.allclose(
        np.asarray(actual), np.asarray(without_bias), rtol=0.01, atol=1e-6
    )
    if scoring_fn != "softmax":
        softmax = _run_layer(
            mesh,
            rank,
            inputs,
            groups,
            weight_format,
            sharded_plan,
            scoring_fn="softmax",
            score_bias=bias,
            routed_scaling_factor=scale,
            renormalize=renormalize,
        )
        assert not np.allclose(
            np.asarray(actual), np.asarray(softmax), rtol=0.01, atol=1e-6
        )


@pytest.mark.nightly
@pytest.mark.parametrize(
    "case,rows",
    [
        ("tp1", 32),
        ("tp2", 256),
        ("tp2_permuted", 24),
        ("tp2_cross_host", 264),
        ("tp4_permuted", 24),
    ],
)
def test_fp4_replicas_match_original_layer(case, rows):
    if jax.default_backend() != "tpu" or jax.device_count() != 16:
        pytest.skip("requires the two-host 16-device SPMD slice")
    ep = 16
    mesh = Mesh(np.asarray(jax.devices()), (AXIS,))
    if case == "tp1":
        groups = tuple((i,) for i in range(ep))
    elif case == "tp2":
        groups = tuple((i, i + 1) for i in range(0, ep, 2))
    elif case == "tp2_permuted":
        groups = tuple(tuple(i + h for i in g) for h in (0, 8) for g in _TP2_PERMUTED)
    elif case == "tp2_cross_host":
        groups = tuple((i + 8, i) for i in range(8))
    else:
        groups = tuple(tuple(i + h for i in g) for h in (0, 8) for g in _TP4_PERMUTED)
    rank, inputs = _make_inputs(mesh, groups, rows, WeightFormat.FP4)
    reference = _run_layer(mesh, rank, inputs, None, WeightFormat.FP4, True)
    actual = _run_layer(mesh, rank, inputs, groups, WeightFormat.FP4, True)
    stats = _assert_outputs_match(actual, reference, rows, groups)
    output_dir = os.environ.get("MOE_TP_TEST_OUTPUT")
    if output_dir:
        p = Path(output_dir) / f"host{jax.process_index()}"
        p.mkdir(parents=True, exist_ok=True)
        (p / f"{case}.json").write_text(
            json.dumps({"groups": groups, "rows": rows, "results": stats}, indent=2)
            + "\n"
        )


def _run_split_stages(mesh, rank, inputs, groups, **kwargs):
    """Returns the fused layer's result, then the result of route, a
    reordered gather of q, and compute."""
    ep = mesh.shape[AXIS]
    rows = inputs[0].shape[0] // ep
    common = dict(
        topk=_TOPK,
        renormalize=True,
        mesh=mesh,
        capacity=128,
        weight_format=WeightFormat.FP8,
        token_replica_groups=groups,
        **kwargs,
    )
    fused = jax.jit(lambda r, *a: fused_ep_moe_v2(*a, rank=r, **common))(rank, *inputs)
    q, weights, payload = jax.jit(
        lambda r, *a: fused_ep_moe_v2(*a, rank=r, stage="route", **common)
    )(rank, *inputs)
    assert q.shape[0] == ep * replica_wire_rows(rows, len(groups[0]), U32_SUBLANE_TILE)

    order = (0, 1, 6, 7, 2, 3, 4, 5)
    blocks = np.asarray(q).reshape((ep, -1) + q.shape[1:])
    gathered = blocks[np.asarray(order)].reshape(q.shape)
    q_g = jax.device_put(np.concatenate([gathered] * ep), NamedSharding(mesh, P(AXIS)))
    positions = tuple(order.index(i) for i in range(ep))
    split = jax.jit(
        lambda r, routed, *a: fused_ep_moe_v2(
            *a,
            rank=r,
            stage="compute",
            routed=routed,
            gather_positions=positions,
            **common,
        )
    )(rank, (q_g, weights, payload), *inputs)
    return fused, split


@pytest.mark.nightly
@pytest.mark.parametrize(
    "groups,rows",
    [
        pytest.param(((0, 1), (2, 3), (4, 5), (6, 7)), 256, id="tp2-whole-blocks"),
        pytest.param(_TP4_PERMUTED, 7, id="tp4-wire-padding"),
        pytest.param(_TP4_PERMUTED, 1, id="tp4-empty-members"),
    ],
)
def test_split_stages_with_replicas_are_bit_exact(single_host_mesh, groups, rows):
    """route, a reordered gather, compute == fused, with route's padding live.

    Below one block of rows per member, route returns more rows than the
    layer computes (replica_wire_rows); compute must drop exactly those.
    """
    mesh = single_host_mesh
    rank, inputs = _make_inputs(mesh, groups, rows, WeightFormat.FP8)
    fused, split = _run_split_stages(mesh, rank, inputs, groups)
    np.testing.assert_array_equal(np.asarray(split), np.asarray(fused))


@pytest.mark.parametrize(
    "groups,rows",
    [
        pytest.param(_TP2_PERMUTED, 24, id="tp2-permuted-padding"),
        pytest.param(_TP4_PERMUTED, 7, id="tp4-wire-padding"),
    ],
)
def test_split_stages_with_replicas_return_every_rows_expert_ids(
    single_host_mesh, groups, rows
):
    """The compute stage reads the other members' expert ids from the route
    stage's padded payloads and returns the same ids as the fused stage."""
    mesh = single_host_mesh
    rank, inputs = _make_inputs(mesh, groups, rows, WeightFormat.FP8)
    (fused, fused_ids), (split, split_ids) = _run_split_stages(
        mesh,
        rank,
        inputs,
        groups,
        # The EP ranks are not in mesh order, so the test fails if the
        # returned ids are in mesh order.
        mesh_ep_ranks=REORDERED_MESH,
        return_expert_ids=True,
    )
    scores = layer._apply_scoring_fn(inputs[-1], "softmax")
    want = np.asarray(jax.lax.top_k(scores, _TOPK)[1])
    np.testing.assert_array_equal(np.asarray(fused_ids), want)
    np.testing.assert_array_equal(np.asarray(split_ids), want)
    np.testing.assert_array_equal(np.asarray(split), np.asarray(fused))
