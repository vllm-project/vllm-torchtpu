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
"""Tests for the routing MoE bridge (layers/adapter/routing_moe.py).

Only the op body test needs a TPU: the refusals and arming are decided before
any op is built, `_build_op` is stubbed where prebuild would reach it, and
routing and expert relabelling are plain JAX.
"""

from types import SimpleNamespace
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from jax.sharding import Mesh, NamedSharding, PartitionSpec

import vllm_torchtpu.envs as envs
from vllm_torchtpu.layers.adapter import routing_moe as bridge

_STUB_EP = 2


def _layer(experts=4, hidden=8, inter=16, **overrides):
    """A layer the integration would accept."""
    layer = SimpleNamespace(
        w13_weight=torch.zeros(experts, hidden, 2 * inter, dtype=torch.float8_e4m3fn),
        w2_weight=torch.zeros(experts, inter, hidden, dtype=torch.float8_e4m3fn),
        global_num_experts=experts * _STUB_EP,
        scoring_func="softmax",
        e_score_correction_bias=None,
        routed_scaling_factor=1.0,
        custom_routing_function=None,
        use_grouped_topk=False,
        num_expert_group=None,
        topk_group=None,
        moe_config=SimpleNamespace(
            moe_parallel_config=SimpleNamespace(
                use_ep=True, is_sequence_parallel=False
            ),
            pcp_size=1,
        ),
    )
    for name, value in overrides.items():
        setattr(layer, name, value)
    return layer


def _prebuild(layer, *, has_mesh=True, ep_order=(0, 1), build_op=None):
    """Call prebuild with the distributed lookups and the op build stubbed."""
    mesh = SimpleNamespace(shape={bridge.EP_AXIS_NAME: _STUB_EP}) if has_mesh else None
    build_op = build_op or (lambda *_args, **_kwargs: "op")
    with (
        patch.object(bridge, "build_ep_mesh", return_value=mesh),
        patch.object(bridge, "ep_mesh_index", return_value=0),
        patch.object(bridge, "ep_rank_order", return_value=ep_order),
        patch.object(bridge, "ep_token_replica_groups", return_value=((0, 1),)),
        patch.object(bridge, "_build_op", side_effect=build_op),
    ):
        return bridge.prebuild_routing_moe(
            layer, topk=2, renormalize=True, activation="silu"
        )


@pytest.fixture(autouse=True)
def _armed():
    """Every test here runs as if the operator asked for the kernel."""
    with (
        patch.object(envs, "TPU_USE_ROUTING_MOE", True),
        patch.object(envs, "TPU_ROUTING_MOE_REMOTE_SCATTER", True),
    ):
        yield


def test_off_without_the_flag():
    with patch.object(envs, "TPU_USE_ROUTING_MOE", False):
        assert _prebuild(_layer()) is None


def test_arms_on_a_supported_layer():
    assert _prebuild(_layer()) == "op"


@pytest.mark.parametrize(
    "overrides, has_mesh, want",
    [
        (
            dict(
                moe_config=SimpleNamespace(
                    moe_parallel_config=SimpleNamespace(
                        use_ep=False, is_sequence_parallel=False
                    ),
                    pcp_size=1,
                )
            ),
            True,
            "expert-parallel",
        ),
        (
            dict(
                moe_config=SimpleNamespace(
                    moe_parallel_config=SimpleNamespace(
                        use_ep=True, is_sequence_parallel=False
                    ),
                    pcp_size=2,
                )
            ),
            True,
            "context parallelism",
        ),
        (dict(scoring_func="noaux_tc"), True, "noaux_tc"),
        (dict(e_score_correction_bias=torch.zeros(8)), True, "correction bias"),
        (dict(routed_scaling_factor=2.5), True, "routed_scaling_factor"),
        (dict(custom_routing_function=lambda *a: a), True, "custom_routing"),
        (
            dict(use_grouped_topk=True, num_expert_group=4, topk_group=2),
            True,
            "grouped top-k",
        ),
        (dict(hash_indices_table=torch.zeros(8, 2)), True, "hash routing"),
        (dict(w13_bias=torch.zeros(4, 1, 32)), True, "biases"),
        ({}, False, "no EP group"),
        (dict(global_num_experts=9), True, "split evenly"),
    ],
)
def test_refuses_an_unsupported_layer(overrides, has_mesh, want):
    """A layer the integration can't run raises, rather than running on
    another backend."""
    with pytest.raises(ValueError, match=want):
        _prebuild(_layer(**overrides), has_mesh=has_mesh)


def test_refuses_a_routing_simulation():
    """The op routes by itself, so the simulation would not be in effect."""
    with (
        patch.object(bridge.moe_routing, "_SIMULATION_STRATEGY", object()),
        pytest.raises(ValueError, match="SIMULATION_STRATEGY"),
    ):
        _prebuild(_layer())


@pytest.mark.parametrize("remote", [True, False])
def test_scatter_mode_follows_the_flag(remote):
    seen = []
    with patch.object(envs, "TPU_ROUTING_MOE_REMOTE_SCATTER", remote):
        _prebuild(_layer(), build_op=lambda *args, **kw: seen.append(args) or "op")
    assert seen[0][-1] is remote


def test_identity_ep_order_needs_no_relabelling():
    seen = []
    _prebuild(_layer(), build_op=lambda *args, **kw: seen.append(args) or "op")
    assert seen[0][5] is None


def test_relabel_table():
    """Mesh index m holds EP rank order[m]'s experts, and the kernel reads
    expert e as mesh index e // local_experts."""
    order = (2, 0, 3, 1)
    table = bridge._relabel_table(order, local_experts=3)
    for g, kernel_id in enumerate(table):
        assert order[kernel_id // 3] == g // 3
        assert kernel_id % 3 == g % 3
    assert sorted(table) == list(range(12))


@pytest.mark.parametrize("scoring_fn", ["softmax", "sigmoid"])
@pytest.mark.parametrize("renormalize", [True, False])
def test_route_matches_a_numpy_reference(scoring_fn, renormalize):
    gating = jax.random.normal(jax.random.key(0), (5, 16), jnp.bfloat16)
    weights, ids = bridge._route(gating, 4, renormalize, scoring_fn)
    g = np.asarray(gating, np.float32)
    scores = (
        np.exp(g) / np.exp(g).sum(-1, keepdims=True)
        if scoring_fn == "softmax"
        else 1 / (1 + np.exp(-g))
    )
    want_ids = np.argsort(-scores, axis=-1, kind="stable")[:, :4]
    want = np.take_along_axis(scores, want_ids, axis=-1)
    if renormalize:
        want = want / want.sum(-1, keepdims=True)
    np.testing.assert_array_equal(np.sort(ids, -1), np.sort(want_ids, -1))
    np.testing.assert_allclose(np.sort(weights, -1), np.sort(want, -1), rtol=1e-5)
    assert ids.dtype == jnp.int32


@pytest.fixture
def two_devices():
    # In a fixture rather than a module-level skipif: asking JAX for its
    # devices at collection claims the TPU (see tests/conftest.py).
    if jax.device_count() < 2:
        pytest.skip(f"needs 2 devices, saw {jax.device_count()}")
    return jax.devices()[:2]


def _quantize_fp8(w):
    """FP8 [E, K, N] with one scale per output channel, [E, 1, 1, N]."""
    amax = np.maximum(np.abs(w).max(axis=1, keepdims=True), 1e-12)
    scale = (amax / float(jnp.finfo(jnp.float8_e4m3fn).max)).astype(np.float32)
    return np.asarray(w / scale, jnp.float8_e4m3fn), scale[:, None]


def _reference_moe(x, gating, w1, w2, topk):
    """Float32 softmax top-k (renormalized), SiLU(gate) * up, weighted sum."""
    scores = np.exp(gating - gating.max(-1, keepdims=True))
    scores /= scores.sum(-1, keepdims=True)
    ids = np.argsort(-scores, axis=-1, kind="stable")[:, :topk]
    weights = np.take_along_axis(scores, ids, axis=-1)
    weights /= weights.sum(-1, keepdims=True)
    inter = w2.shape[1]
    out = np.zeros(x.shape, np.float32)
    for k in range(topk):
        h = np.einsum("th,thn->tn", x, w1[ids[:, k]])
        gate, up = h[:, :inter], h[:, inter:]
        act = gate / (1 + np.exp(-gate)) * up
        out += weights[:, k : k + 1] * np.einsum("ti,tih->th", act, w2[ids[:, k]])
    return out


@pytest.mark.tpu_test
@pytest.mark.parametrize("remote_scatter", [True, False], ids=["remote", "local"])
@pytest.mark.parametrize("order", [(0, 1), (1, 0)], ids=["in_order", "swapped"])
@pytest.mark.parametrize(
    "replica_groups", [((0,), (1,)), ((0, 1),)], ids=["tp1", "tp2"]
)
def test_op_body_matches_a_reference(
    two_devices, replica_groups, order, remote_scatter
):
    """The function _build_op exports, on a 2-device EP mesh, against a float32
    reference of each device's own rows. Covers the token split over a replica
    group, the relabelling for a mesh that holds the EP ranks out of order, and
    both scatter modes."""
    ep, local, hidden, inter, topk, rows = 2, 4, 256, 256, 2, 16
    rng = np.random.default_rng(0)
    w1 = rng.standard_normal((ep * local, hidden, 2 * inter)).astype(np.float32) * 0.1
    w2 = rng.standard_normal((ep * local, inter, hidden)).astype(np.float32) * 0.1
    w1_q, w1_scale = _quantize_fp8(w1)
    w2_q, w2_scale = _quantize_fp8(w2)
    x = np.asarray(rng.standard_normal((ep, rows, hidden)) * 0.5, jnp.bfloat16)
    gating = rng.standard_normal((ep, rows, ep * local)).astype(np.float32)
    if len(replica_groups[0]) > 1:
        # Ranks of one replica group hold the same tokens.
        x[1], gating[1] = x[0], gating[0]

    # Mesh index m holds the experts of EP rank order[m].
    held = np.concatenate([np.arange(r * local, (r + 1) * local) for r in order])
    mesh = Mesh(np.asarray(two_devices), (bridge.EP_AXIS_NAME,))
    sharding = NamedSharding(mesh, PartitionSpec(bridge.EP_AXIS_NAME))

    def put(a):
        return jax.device_put(jnp.asarray(a), sharding)

    moe = bridge._moe_fn(
        mesh,
        topk,
        True,
        "softmax",
        "silu",
        None if order == (0, 1) else order,
        replica_groups,
        remote_scatter,
    )
    out = jax.jit(moe)(
        put(x.reshape(ep * rows, hidden)),
        put(w1_q[held]),
        put(w2_q[held]),
        put(w1_scale[held]),
        put(w2_scale[held]),
        put(gating.reshape(ep * rows, ep * local)),
        put(np.arange(ep, dtype=np.int32).reshape(ep, 1)),
    )

    w1_deq = w1_q.astype(np.float32) * w1_scale[:, 0]
    w2_deq = w2_q.astype(np.float32) * w2_scale[:, 0]
    want = np.concatenate(
        [
            _reference_moe(x[m].astype(np.float32), gating[m], w1_deq, w2_deq, topk)
            for m in range(ep)
        ]
    )
    got = np.asarray(out, np.float32)
    # The kernel may also quantize the activations to FP8, so the bound per
    # element is loose and the relative L2 error is the tight check (the bounds
    # of tests/models/qwen4_exp/test_qwen4_exp_moe.py).
    assert np.linalg.norm(got - want) / np.linalg.norm(want) < 5e-2
    np.testing.assert_allclose(got, want, rtol=1e-1, atol=1e-1)
