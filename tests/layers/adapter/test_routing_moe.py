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
any op is built, `_build_op` is stubbed where prebuild would reach it, and the
expert relabelling is plain Python.
"""

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh, NamedSharding
from tokamax._src.ops.experimental.routing_moe.common import (
    extended_tpu_info as tk_tpu_info,
)
from tokamax._src.ops.experimental.routing_moe.common import (
    out_format as tk_out_format,
)
from tokamax._src.ops.experimental.routing_moe.common import spec as tk_spec
from tokamax._src.ops.experimental.routing_moe.gmm import plan as tk_gmm_plan
from tokamax._src.ops.experimental.routing_moe.gmm import spec as tk_gmm_spec
from tokamax._src.ops.experimental.routing_moe.layer import plan as tk_plan

import vllm_torchtpu.envs as envs
from vllm_torchtpu.layers.adapter import routing_moe as bridge
from vllm_torchtpu.layers.adapter import token_padding

_STUB_EP = 2


def _moe_config(
    *,
    use_ep=True,
    pcp_size=1,
    dp_size=1,
    sequence_parallel=False,
    skip_final_all_reduce=False,
):
    return SimpleNamespace(
        moe_parallel_config=SimpleNamespace(use_ep=use_ep),
        pcp_size=pcp_size,
        dp_size=dp_size,
        is_sequence_parallel=sequence_parallel,
        skip_final_all_reduce=skip_final_all_reduce,
    )


def _layer(experts=4, hidden=8, inter=16, **overrides):
    """A layer the integration would accept."""
    layer = torch.nn.Module()
    layer.w13_weight = torch.zeros(
        experts, hidden, 2 * inter, dtype=torch.float8_e4m3fn
    )
    layer.w2_weight = torch.zeros(experts, inter, hidden, dtype=torch.float8_e4m3fn)
    layer.w13_weight_scale_inv = torch.ones(experts, 1, 1, 2 * inter)
    layer.w2_weight_scale_inv = torch.ones(experts, 1, 1, hidden)
    layer.global_num_experts = experts * _STUB_EP
    layer.moe_config = _moe_config()
    for name, value in overrides.items():
        setattr(layer, name, value)
    return layer


def _prebuild(
    layer, *, has_mesh=True, ep_order=(0, 1), build_op=None, additional_config=None
):
    """Call prebuild with the distributed lookups and the op build stubbed."""
    mesh = SimpleNamespace(shape={bridge.EP_AXIS_NAME: _STUB_EP}) if has_mesh else None
    build_op = build_op or (lambda *_args, **_kwargs: "op")
    vllm_config = SimpleNamespace(additional_config=additional_config or {})
    with (
        patch.object(
            bridge, "get_current_vllm_config_or_none", return_value=vllm_config
        ),
        patch.object(bridge, "build_ep_mesh", return_value=mesh),
        patch.object(bridge, "ep_mesh_index", return_value=1),
        patch.object(bridge, "ep_rank_order", return_value=ep_order),
        patch.object(bridge, "_build_op", side_effect=build_op),
    ):
        return bridge.prebuild_routing_moe(layer, activation="silu")


@pytest.fixture(autouse=True)
def _armed():
    """Every test here runs as if the operator asked for the kernel."""
    with patch.object(envs, "TPU_USE_ROUTING_MOE", True):
        yield


def test_off_without_the_flag():
    with patch.object(envs, "TPU_USE_ROUTING_MOE", False):
        assert _prebuild(_layer()) is None


def test_arms_on_a_supported_layer():
    assert _prebuild(_layer()) == "op"


@pytest.mark.parametrize(
    "overrides, has_mesh, want",
    [
        (dict(moe_config=_moe_config(use_ep=False)), True, "expert-parallel"),
        (dict(moe_config=_moe_config(pcp_size=2)), True, "context parallelism"),
        (
            dict(moe_config=_moe_config(skip_final_all_reduce=True)),
            True,
            "reduces the MoE output itself",
        ),
        ({}, False, "no EP group"),
        (dict(global_num_experts=9), True, "split evenly"),
    ],
)
def test_refuses_an_unsupported_layer(overrides, has_mesh, want):
    """A layer the integration can't run raises, rather than running on
    another backend."""
    with pytest.raises(ValueError, match=want):
        _prebuild(_layer(**overrides), has_mesh=has_mesh)


@pytest.mark.parametrize(
    "additional_config, remote",
    [({"tpu_moe_remote_scatter": True}, True), ({}, False)],
    ids=["set", "unset"],
)
def test_scatter_mode_follows_the_additional_config(additional_config, remote):
    seen = []
    layer = _layer(moe_config=_moe_config(sequence_parallel=True))
    _prebuild(
        layer,
        build_op=lambda *args, **kw: seen.append(args) or "op",
        additional_config=additional_config,
    )
    assert seen[0][3] is remote


def test_remote_scatter_refuses_replicated_tokens():
    """Remote scatter needs each device to hold its own tokens."""
    with pytest.raises(ValueError, match="hold its own tokens"):
        _prebuild(_layer(), additional_config={"tpu_moe_remote_scatter": True})


_GMM_BUDGET = tk_gmm_plan.RoutingGmmPlan(vmem_usage_fraction=0.6)


@pytest.mark.parametrize(
    "remote_scatter, fraction, want",
    [
        (False, None, None),
        (True, None, tk_plan.RoutingMoEPlan(remote_scatter=True)),
        (False, 0.6, tk_plan.RoutingMoEPlan(gmm_plan=_GMM_BUDGET)),
        (
            True,
            0.6,
            tk_plan.RoutingMoEPlan(remote_scatter=True, gmm_plan=_GMM_BUDGET),
        ),
    ],
    ids=["neither", "remote_scatter", "gmm_budget", "both"],
)
def test_plan_leaves_unset_choices_to_tokamax(remote_scatter, fraction, want):
    """A choice not asked for stays None so tokamax's heuristic makes it."""
    assert bridge._moe_plan(remote_scatter, fraction) == want


@pytest.mark.parametrize("fraction", [None, 0.6], ids=["unset", "set"])
def test_prebuild_hands_the_vmem_fraction_to_the_op(fraction):
    seen = []
    _prebuild(
        _layer(),
        build_op=lambda *args, **kw: seen.append(args) or "op",
        additional_config=(
            {} if fraction is None else {"tpu_routing_moe_gmm_vmem_fraction": fraction}
        ),
    )
    assert seen[0][5] == fraction


def _resolved_gmm_plan(gmm_plan):
    """routing_gmm's plan as tokamax resolves it for 7x at a large FP8 shape:
    hidden 8192, 4,096 tokens, top-8 of 128 experts over 8 EP ranks, weights
    laid out as the bridge's (fused gate and up, per-channel scales)."""
    tokens, hidden, inter, local, ep, topk = 4096, 8192, 2048, 16, 8, 8

    def weight(in_size, out_size, *, fused_gate_up):
        return tk_spec.WeightSpec(
            group_size=local,
            in_size=in_size,
            out_size=out_size,
            dtype=jnp.dtype(jnp.float8_e4m3fn),
            quant=tk_spec.SubchannelQuantSpec(
                block_size=in_size, is_replicated_scale=False
            ),
            has_bias=False,
            fused_gate_up=fused_gate_up,
        )

    x = tk_spec.ActivationSpec(
        row_size=tokens, col_size=hidden, dtype=jnp.dtype(jnp.bfloat16), quant=None
    )
    rows = tokens * topk
    spec = tk_gmm_spec.RoutingGmmSpec(
        x=x,
        w=weight(hidden, 2 * inter, fused_gate_up=True),
        w2=weight(inter, hidden, fused_gate_up=False),
        gather=tk_spec.RoutingSpec(num_indices=rows, remote_axis=None),
        scatter=tk_spec.RoutingSpec(num_indices=rows, remote_axis=("ep",)),
        num_global_groups=local * ep,
        fuse_act="silu",
        size_ep=ep,
        size_row_group=rows,
    )
    out_format = tk_out_format.ResolvedActivationFormat.create(
        None,
        default_dtype=x.dtype,
        default_quant=tk_out_format.ResolvedLaneStrided(
            block_col_size=tk_out_format.tile_size
        ),
    )
    return tk_gmm_plan.ResolvedGmmPlan.create(
        gmm_plan,
        spec=spec,
        out_format=out_format,
        tpu_info=tk_tpu_info.ExtendedTpuInfo.from_chip(pltpu.ChipVersion.TPU_7X),
    )


def test_vmem_fraction_changes_the_routing_gmm_tiles_tokamax_picks():
    """The fraction in the bridge's plan reaches tokamax's tile planner: at a
    shape whose tiles fill the VMEM budget, a lower fraction picks other tiles.
    Two explicit fractions, so a change to tokamax's default can't break it."""
    full, lowered = (
        _resolved_gmm_plan(bridge._moe_plan(False, fraction).gmm_plan)
        for fraction in (1.0, 0.8)
    )
    assert lowered != full


@pytest.mark.parametrize(
    "fraction, suffix",
    [(None, "_sp"), (0.6, "_sp_vmem0p6"), (1e-05, "_sp_vmem1em05")],
    ids=["unset", "set", "exponent"],
)
def test_build_op_puts_the_vmem_fraction_in_the_plan_and_the_name(fraction, suffix):
    """Ops built with different budgets must not share a name: ops registered
    under one name share a dispatch entry."""
    moe_fn = MagicMock(return_value="moe")
    jax_op = MagicMock()
    with (
        patch.object(bridge, "_moe_spec", return_value=MagicMock()),
        patch.object(bridge, "_moe_fn", moe_fn),
        patch.object(bridge.pallas, "jax_op", jax_op),
    ):
        bridge._build_op.__wrapped__("mesh", "silu", None, False, True, fraction)
    assert moe_fn.call_args.args[2] == bridge._moe_plan(False, fraction)
    name = jax_op.call_args.args[0]
    assert name == f"{bridge.ROUTING_MOE_OP_NAME}_silu_local{suffix}"


@pytest.mark.parametrize(
    ("sp_counts", "small_buckets", "suffix"),
    [
        (False, False, ""),
        (True, False, "_spcounts"),
        (False, True, "_smallbuckets"),
        (True, True, "_spcounts_smallbuckets"),
    ],
    ids=["off", "spcounts", "smallbuckets", "both"],
)
def test_build_op_includes_sp_counts_and_small_buckets_in_name_and_plan(
    sp_counts, small_buckets, suffix
):
    moe_fn = MagicMock(return_value="moe")
    jax_op = MagicMock()
    with (
        patch.object(bridge, "_moe_spec", return_value=MagicMock()),
        patch.object(bridge, "_moe_fn", moe_fn),
        patch.object(bridge.pallas, "jax_op", jax_op),
    ):
        bridge._build_op.__wrapped__(
            "mesh",
            "silu",
            None,
            True,
            True,
            None,
            sp_local_expert_counts=sp_counts,
            small_row_buckets=small_buckets,
        )
    assert moe_fn.call_args.kwargs["sp_local_expert_counts"] is sp_counts
    assert moe_fn.call_args.kwargs["small_row_buckets"] is small_buckets
    name = jax_op.call_args.args[0]
    assert name == f"{bridge.ROUTING_MOE_OP_NAME}_silu_remote_sp{suffix}"


def test_prebuild_forwards_sp_counts_and_small_buckets():
    seen = []
    layer = _layer(moe_config=_moe_config(sequence_parallel=True))
    with (
        patch.object(envs, "TPU_MOE_SP_LOCAL_EXPERT_COUNTS", True),
        patch.object(envs, "TPU_RMOE_GMM_SMALL_ROW_BUCKETS", True),
        patch.object(bridge, "_tk_packed_gather"),
    ):
        _prebuild(
            layer,
            additional_config={"tpu_moe_remote_scatter": True},
            build_op=lambda *a, **kw: seen.append((a, kw)) or "op",
        )
    assert seen[0][1]["sp_local_expert_counts"] is True
    assert seen[0][1]["small_row_buckets"] is True


def test_build_op_cache_distinguishes_sp_counts_and_small_buckets():
    mesh = jax.sharding.AbstractMesh((2,), (bridge.EP_AXIS_NAME,))
    built = []
    with (
        patch.object(bridge, "_moe_spec", return_value=MagicMock()),
        patch.object(bridge, "_moe_fn", return_value="moe"),
        patch.object(
            bridge.pallas,
            "jax_op",
            side_effect=lambda name, *_a, **_kw: (
                built.append(name) or MagicMock(op_name=name)
            ),
        ),
    ):
        bridge._build_op.cache_clear()
        try:
            a = bridge._build_op(
                mesh, "silu", None, True, True, None, sp_local_expert_counts=False
            )
            b = bridge._build_op(
                mesh, "silu", None, True, True, None, sp_local_expert_counts=True
            )
            c = bridge._build_op(
                mesh, "silu", None, True, True, None, small_row_buckets=True
            )
        finally:
            bridge._build_op.cache_clear()
    assert len({a.op_name, b.op_name, c.op_name}) == 3
    assert len(built) == 3


def test_build_op_resolves_small_row_buckets_from_env():
    mesh = jax.sharding.AbstractMesh((2,), (bridge.EP_AXIS_NAME,))
    moe_fn = MagicMock(return_value="moe")
    jax_op = MagicMock()
    with (
        patch.object(envs, "TPU_RMOE_GMM_SMALL_ROW_BUCKETS", True),
        patch.object(bridge, "_moe_spec", return_value=MagicMock()),
        patch.object(bridge, "_moe_fn", moe_fn),
        patch.object(bridge.pallas, "jax_op", jax_op),
    ):
        bridge._build_op.cache_clear()
        try:
            bridge._build_op(
                mesh, "silu", None, True, True, None, small_row_buckets=None
            )
            env_name = jax_op.call_args.args[0]
            env_forwarded = moe_fn.call_args.kwargs["small_row_buckets"]

            bridge._build_op(
                mesh, "silu", None, True, True, None, small_row_buckets=False
            )
            explicit_name = jax_op.call_args.args[0]
            explicit_forwarded = moe_fn.call_args.kwargs["small_row_buckets"]
        finally:
            bridge._build_op.cache_clear()
    assert env_name == f"{bridge.ROUTING_MOE_OP_NAME}_silu_remote_sp_smallbuckets"
    assert env_forwarded is True
    assert explicit_name == f"{bridge.ROUTING_MOE_OP_NAME}_silu_remote_sp"
    assert explicit_forwarded is False


@pytest.mark.parametrize(
    "dp_size, sequence_parallel, use_sp",
    [(1, False, False), (1, True, True), (2, False, True)],
    ids=["dp1", "dp1_sp", "dp2"],
)
def test_use_sp_follows_the_token_layout(dp_size, sequence_parallel, use_sp):
    """Every device holds the same tokens only at DP=1 without MoE SP."""
    seen = []
    layer = _layer(
        moe_config=_moe_config(dp_size=dp_size, sequence_parallel=sequence_parallel)
    )
    _prebuild(layer, build_op=lambda *args, **kw: seen.append(args) or "op")
    assert seen[0][4] is use_sp


def test_forward_passes_the_layer_and_the_router_output():
    """routing_moe hands the op the router's top-k (ids as int32), the layer's
    experts and scales, and the EP shard index prebuild put on the layer."""
    layer = _layer()
    calls = []
    owner = SimpleNamespace()
    setattr(
        owner,
        bridge.ROUTING_MOE_OP_ATTR,
        _prebuild(layer, build_op=lambda *a, **k: lambda *args: calls.append(args)),
    )
    x, weights = torch.ones(3, 8), torch.ones(3, 2)
    ids = torch.zeros(3, 2, dtype=torch.int64)
    bridge.routing_moe(owner, layer, x, weights, ids)
    (args,) = calls
    assert args[0] is x and args[1] is weights
    assert args[2].dtype == torch.int32 and torch.equal(args[2], ids.int())
    experts = (
        layer.w13_weight,
        layer.w2_weight,
        layer.w13_weight_scale_inv,
        layer.w2_weight_scale_inv,
    )
    assert all(got is want for got, want in zip(args[3:7], experts, strict=True))
    assert args[7].tolist() == [1]


@pytest.mark.parametrize(
    ("skip_padded", "sequence_parallel", "valid", "want"),
    [
        pytest.param(True, False, 2, [1.0, 1.0, 0.0], id="local"),
        # TP rank 1 of 2 owns rows [3, 6) of the step; rows 4 and 5 are padding.
        pytest.param(True, True, 4, [1.0, 0.0, 0.0], id="sequence_parallel"),
        pytest.param(False, False, 2, [1.0, 1.0, 1.0], id="flag_off"),
    ],
)
def test_forward_zeroes_padded_rows(skip_padded, sequence_parallel, valid, want):
    """With TPU_MOE_SKIP_PADDED_TOKENS, padded rows reach the op with zero
    routing weights, which the kernel skips; the ids are unchanged. Without
    the flag, an active padding state leaves the weights alone."""
    layer = _layer(moe_config=_moe_config(sequence_parallel=sequence_parallel))
    layer.register_buffer(
        bridge.ROUTING_MOE_EP_SHARD_IDX_ATTR, torch.tensor([0], dtype=torch.int32)
    )
    calls = []
    owner = SimpleNamespace()
    setattr(owner, bridge.ROUTING_MOE_OP_ATTR, lambda *args: calls.append(args))
    state = token_padding.TokenPaddingState.create(
        8,
        "cpu",
        sequence_parallel_rank=1 if sequence_parallel else None,
        sequence_parallel_size=2 if sequence_parallel else 1,
    )
    state.update(valid, 6 if sequence_parallel else 3)
    token_padding.set_padding_state(state)
    try:
        with patch.object(envs, "TPU_MOE_SKIP_PADDED_TOKENS", skip_padded):
            ids = torch.ones(3, 2, dtype=torch.int64)
            bridge.routing_moe(owner, layer, torch.ones(3, 8), torch.ones(3, 2), ids)
    finally:
        token_padding.set_padding_state(None)
    (args,) = calls
    assert args[1].tolist() == [[w, w] for w in want]
    assert torch.equal(args[2], ids.int())


def test_fp8_forward_hands_the_router_output_to_the_op(fp8_moe_runner_kit):
    """apply_monolithic picks the experts with the shared router, input_ids
    included (hash routing here), and hands them to the op."""
    kit = fp8_moe_runner_kit
    moe_cfg = kit.moe_config(use_ep=True, n_ranks=2, topk=2, hidden=8)
    qm = kit.fp8_method(moe_cfg)
    routed = kit.routed_experts(
        moe_cfg,
        qm,
        local_experts=4,
        global_experts=8,
        hidden=8,
        inter=16,
        scoring_func="softmax",
        use_grouped_topk=False,
        random_weights=False,
    )
    routed.hash_indices_table = torch.tensor([[5, 1], [2, 7], [0, 3]])
    routed.register_buffer(
        bridge.ROUTING_MOE_EP_SHARD_IDX_ATTR, torch.tensor([0], dtype=torch.int32)
    )
    calls = []
    setattr(qm, bridge.ROUTING_MOE_OP_ATTR, lambda *args: calls.append(args) or args[0])
    x = torch.ones(3, 8, dtype=torch.bfloat16)
    qm.apply_monolithic(routed, x, torch.zeros(3, 8), input_ids=torch.tensor([2, 0, 1]))
    (args,) = calls
    assert args[2].tolist() == [[0, 3], [5, 1], [2, 7]]


def test_identity_ep_order_needs_no_relabelling():
    seen = []
    _prebuild(_layer(), build_op=lambda *args, **kw: seen.append(args) or "op")
    assert seen[0][2] is None


def test_relabel_table():
    """Mesh index m holds EP rank order[m]'s experts, and the kernel reads
    expert e as mesh index e // local_experts."""
    order = (2, 0, 3, 1)
    table = bridge._relabel_table(order, local_experts=3)
    for g, kernel_id in enumerate(table):
        assert order[kernel_id // 3] == g // 3
        assert kernel_id % 3 == g % 3
    assert sorted(table) == list(range(12))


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


def _topk(gating, topk):
    """Softmax top-k, renormalized: the router's output the op is given."""
    scores = np.exp(gating - gating.max(-1, keepdims=True))
    scores /= scores.sum(-1, keepdims=True)
    ids = np.argsort(-scores, axis=-1, kind="stable")[:, :topk]
    weights = np.take_along_axis(scores, ids, axis=-1)
    return (weights / weights.sum(-1, keepdims=True)).astype(np.float32), ids


def _reference_moe(x, weights, ids, w1, w2):
    """Float32 SiLU(gate) * up, down, summed with the top-k weights."""
    inter = w2.shape[1]
    out = np.zeros(x.shape, np.float32)
    for k in range(ids.shape[1]):
        h = np.einsum("th,thn->tn", x, w1[ids[:, k]])
        gate, up = h[:, :inter], h[:, inter:]
        act = gate / (1 + np.exp(-gate)) * up
        out += weights[:, k : k + 1] * np.einsum("ti,tih->th", act, w2[ids[:, k]])
    return out


_REMOTE_PLAN = tk_plan.RoutingMoEPlan(remote_scatter=True)
_LOCAL_PLAN = tk_plan.RoutingMoEPlan(remote_scatter=False)
_VMEM_PLAN = bridge._moe_plan(remote_scatter=False, vmem_fraction=0.8)


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    (
        "use_sp",
        "moe_plan",
        "rows",
        "inter",
        "sp_local_expert_counts",
        "split",
        "small_row_buckets",
    ),
    [
        pytest.param(
            True, _REMOTE_PLAN, 16, 256, False, 1, False, id="distinct-remote"
        ),
        pytest.param(
            False, _REMOTE_PLAN, 16, 256, False, 1, False, id="replicated-remote"
        ),
        pytest.param(True, _LOCAL_PLAN, 16, 256, False, 1, False, id="distinct-local"),
        pytest.param(
            False, _LOCAL_PLAN, 16, 256, False, 1, False, id="replicated-local"
        ),
        pytest.param(
            True, _VMEM_PLAN, 16, 256, False, 1, False, id="distinct-vmem_0.8"
        ),
        pytest.param(
            False, _VMEM_PLAN, 16, 256, False, 1, False, id="replicated-vmem_0.8"
        ),
        pytest.param(
            True,
            _REMOTE_PLAN,
            16,
            256,
            True,
            1,
            False,
            id="distinct-remote-sp_counts-counted",
        ),
        pytest.param(
            True,
            _REMOTE_PLAN,
            5,
            256,
            True,
            1,
            False,
            id="distinct-remote-sp_counts-multicol",
        ),
        pytest.param(
            True,
            _REMOTE_PLAN,
            2,
            256,
            True,
            1,
            False,
            id="distinct-remote-sp_counts-onehot",
        ),
        pytest.param(
            True, _REMOTE_PLAN, 16, 256, False, 2, False, id="distinct-remote-split2"
        ),
        pytest.param(
            False, _REMOTE_PLAN, 16, 256, False, 2, False, id="replicated-remote-split2"
        ),
        pytest.param(
            True,
            _REMOTE_PLAN,
            16,
            2048,
            False,
            1,
            True,
            id="distinct-remote-small_buckets-k2_256",
        ),
        pytest.param(
            True,
            _REMOTE_PLAN,
            2,
            256,
            False,
            1,
            True,
            id="distinct-remote-rows2-small_buckets",
        ),
    ],
)
@pytest.mark.parametrize("order", [(0, 1), (1, 0)], ids=["in_order", "swapped"])
@pytest.mark.parametrize("padded", [False, True], ids=["no_padding", "padded"])
def test_op_body_matches_a_reference(
    two_devices,
    use_sp,
    moe_plan,
    rows,
    inter,
    sp_local_expert_counts,
    split,
    small_row_buckets,
    order,
    padded,
):
    """The function _build_op exports, on a 2-device EP mesh with operands laid
    out by tokamax's specs, against a float32 reference. Covers both token
    layouts, the relabelling for a mesh that holds the EP ranks out of order,
    both scatter modes, a lowered routing_gmm VMEM budget, padded rows that reach
    the op with zero weights, SP local expert counts (single-column,
    multi-column with padding, and one-hot branches), expert split, and
    small-row buckets (including `tile_k2=256` and `tile_m=16`)."""
    ep, local, hidden, topk = 2, 4, 256, 2
    rng = np.random.default_rng(0)
    w1 = rng.standard_normal((ep * local, hidden, 2 * inter)).astype(np.float32) * 0.1
    w2 = rng.standard_normal((ep * local, inter, hidden)).astype(np.float32) * 0.1
    w1_q, w1_scale = _quantize_fp8(w1)
    w2_q, w2_scale = _quantize_fp8(w2)
    # Distinct tokens: each device holds its own `rows`. Replicated: every
    # device holds the same `rows`.
    tokens = ep * rows if use_sp else rows
    x = np.asarray(rng.standard_normal((tokens, hidden)) * 0.5, jnp.bfloat16)
    gating = rng.standard_normal((tokens, ep * local)).astype(np.float32)
    weights, ids = _topk(gating, topk)
    # Zeroes the first half of the rows: all of device 0's rows when tokens
    # are distinct, some rows when they are replicated.
    pad = np.arange(tokens) < (tokens // 2 if padded else 0)
    weights[pad] = 0.0

    # Mesh index m holds the experts of EP rank order[m].
    held = np.concatenate([np.arange(r * local, (r + 1) * local) for r in order])
    mesh = Mesh(np.asarray(two_devices), (bridge.EP_AXIS_NAME,))
    spec = bridge._moe_spec(mesh, "silu", use_sp)

    def put(a, pspec):
        return jax.device_put(jnp.asarray(a), NamedSharding(mesh, pspec))

    ep_idx = put(np.arange(ep, dtype=np.int32), spec.ep_shard_idx_pspec)
    w1_in = put(w1_q[held], spec.w1_pspec)
    w2_in = put(w2_q[held], spec.w2_pspec)
    w1s_in = put(w1_scale[held], spec.w1_scale_pspec)
    w2s_in = put(w2_scale[held], spec.w2_scale_pspec)
    if split > 1:
        w1_in, w2_in, w1s_in, w2s_in = jax.jit(bridge._split_experts_fn(mesh, split))(
            w1_in, w2_in, w1s_in, w2s_in, ep_idx
        )

    moe = bridge._moe_fn(
        mesh,
        spec,
        moe_plan,
        None if order == (0, 1) else order,
        split=split,
        sp_local_expert_counts=sp_local_expert_counts,
        small_row_buckets=small_row_buckets,
    )
    out = jax.jit(moe)(
        put(x, spec.act_pspec),
        put(weights, spec.act_pspec),
        put(ids.astype(np.int32), spec.act_pspec),
        w1_in,
        w2_in,
        w1s_in,
        w2s_in,
        ep_idx,
    )

    w1_deq = w1_q.astype(np.float32) * w1_scale[:, 0]
    w2_deq = w2_q.astype(np.float32) * w2_scale[:, 0]
    want = _reference_moe(x.astype(np.float32), weights, ids, w1_deq, w2_deq)
    got = np.asarray(out, np.float32)
    np.testing.assert_array_equal(got[pad], 0.0)
    # The kernel may also quantize the activations to FP8, so the bound per
    # element is loose and the relative L2 error is the tight check (the bounds
    # of tests/models/qwen4_exp/test_qwen4_exp_moe.py).
    assert np.linalg.norm(got - want) / np.linalg.norm(want) < 5e-2
    np.testing.assert_allclose(got, want, rtol=1e-1, atol=1e-1)


@pytest.mark.parametrize(
    ("num_tokens", "small_buckets", "remote", "intermediate_size", "split", "want"),
    [
        # Defaults leave the base plan untouched.
        (64, False, True, 2048, 1, None),
        (128, False, True, 2048, 1, None),
        # Floors tile_m at 16 so T=16 is not inflated to 32.
        (16, True, True, 2048, 1, (16, 16, 256)),
        (64, True, True, 2048, 1, (64, 32, 256)),
        (128, True, True, 2048, 1, (64, 32, 256)),
        (256, True, True, 2048, 1, (64, 32, 256)),
        (512, True, True, 2048, 1, (64, 32, 256)),
        (2048, True, True, 2048, 1, (128, 64, None)),
        (8192, True, True, 2048, 1, None),
        # tile_k2=256 requires remote scatter, width >= 2048 (or >= 1024 with
        # split > 1), and divisibility by 256.
        (64, True, False, 2048, 1, (64, 32, None)),
        (128, True, True, 1024, 1, (64, 32, None)),
        (128, True, True, 2176, 1, (64, 32, None)),
        (128, True, True, 1152, 2, (64, 32, None)),
    ],
)
def test_gmm_plan_for_call_optin_flags(
    num_tokens, small_buckets, remote, intermediate_size, split, want
):
    plan = bridge._gmm_plan_for_call(
        None,
        num_tokens=num_tokens,
        topk=10,
        num_experts=512,
        intermediate_size=intermediate_size,
        remote_scatter=remote,
        split=split,
        small_row_buckets=small_buckets,
    )
    if want is None:
        assert plan is None
    else:
        assert (plan.tile_m, plan.bucket_base, plan.tile_k2) == want


def test_gmm_plan_for_call_preserves_vmem_fraction():
    base = bridge.tk_gmm_plan.RoutingGmmPlan(vmem_usage_fraction=0.75)
    plan = bridge._gmm_plan_for_call(
        base,
        num_tokens=128,
        topk=10,
        num_experts=512,
        intermediate_size=2048,
        remote_scatter=True,
        small_row_buckets=True,
    )
    assert (plan.tile_m, plan.bucket_base, plan.tile_k2, plan.vmem_usage_fraction) == (
        64,
        32,
        256,
        0.75,
    )


@pytest.mark.parametrize(
    "rows", [2, 10, 64], ids=["one_hot", "counted_multicol", "counted"]
)
def test_sp_routing_moe_local_counts_match_global_onehot(rows):
    """Execute the real _sp_routing_moe local function (with stubbed mesh
    collectives/kernels) and verify topk_ids/group_sizes match global one-hot
    bitwise across one-hot (`rows*topk < num_experts`), multi-column padded
    (`rows=10, num_experts=16, topk=2 -> width=2`), and single-column counted
    branches."""
    ep, num_experts, topk = 2, 16, 2
    rng = np.random.default_rng(7)
    all_ids = rng.integers(0, num_experts, size=(ep * rows, topk), dtype=np.int32)
    all_ids[0, 0] = num_experts  # skipped pick
    want_counts0 = np.asarray(
        jax.nn.one_hot(all_ids[:rows].reshape(-1), num_experts, dtype=jnp.int32).sum(0)
    )
    want_groups = np.asarray(
        jax.nn.one_hot(all_ids.reshape(-1), num_experts, dtype=jnp.int32).sum(axis=0)
    )
    seen = {}
    abs_mesh = jax.sharding.AbstractMesh((ep,), (bridge.EP_AXIS_NAME,))
    spec = bridge._moe_spec(abs_mesh, "silu", True)
    plan = bridge.tk_plan.RoutingMoEPlan(remote_scatter=True)
    tpu_info = tk_tpu_info.ExtendedTpuInfo.from_chip(pltpu.ChipVersion.TPU_7X)

    def fake_shard_map(fn, **kw):
        def run(*args):
            return fn(*args)

        return run

    def fake_prepare(topk_ids, topk_weights, ep_shard_idx, *, local_num_experts, cfg):
        return ep * local_num_experts, jnp.array([0], jnp.int32), topk_ids, topk_weights

    def fake_ag(x_c, extras, axis_name):
        assert len(extras) == 1
        seen["extra_shape"] = tuple(extras[0].shape)
        # Replicate shard 0 + build shard 1 counts consistently when packed.
        shard0 = np.asarray(extras[0])
        if shard0.shape[1] > topk:
            width = shard0.shape[1] - topk
            packed0 = shard0[:, topk:].reshape(-1)
            np.testing.assert_array_equal(packed0[:num_experts], want_counts0)
            np.testing.assert_array_equal(packed0[num_experts:], 0)
            ids1 = jnp.asarray(all_ids[rows:])
            c1 = jax.nn.one_hot(ids1.reshape(-1), num_experts, dtype=jnp.int32).sum(0)
            c1 = jnp.pad(c1, (0, rows * width - num_experts))
            shard1 = np.asarray(
                jnp.concatenate([ids1, c1.reshape(rows, width)], axis=1)
            )
            return x_c, (jnp.asarray(np.concatenate([shard0, shard1], axis=0)),)
        return x_c, (jnp.asarray(all_ids),)

    def fake_gmm(*, group_sizes, row_group, gather, scatter, **kw):
        seen["group_sizes"] = np.asarray(group_sizes)
        seen["row_group"] = np.asarray(row_group)
        return jnp.zeros((ep * rows, 256), jnp.bfloat16)

    x_in = jnp.zeros((rows, 256), jnp.bfloat16)
    w_in = jnp.ones((rows, topk), jnp.bfloat16)
    ids_in = jnp.asarray(all_ids[:rows])
    w1_in = jnp.zeros((num_experts // ep, 256, 512), jnp.float8_e4m3fn)
    w2_in = jnp.zeros((num_experts // ep, 256, 256), jnp.float8_e4m3fn)
    w1s_in = jnp.ones((num_experts // ep, 1, 512), jnp.float8_e8m0fnu)
    w2s_in = jnp.ones((num_experts // ep, 1, 256), jnp.float8_e8m0fnu)
    ep_idx_in = jnp.array([0], jnp.int32)

    with (
        patch.object(
            bridge.tk_extended_tpu_info,
            "get_extended_tpu_info",
            return_value=tpu_info,
        ),
        patch.object(bridge.jax, "shard_map", side_effect=fake_shard_map),
        patch.object(bridge.tk_modular, "_prepare_inputs", side_effect=fake_prepare),
        patch.object(bridge.tk_pack, "input_pack", side_effect=lambda x, *a, **k: x),
        patch.object(
            bridge,
            "_tk_packed_gather",
            return_value=SimpleNamespace(all_gather_data=fake_ag),
        ),
        patch.object(bridge.tk_gmm, "routing_gmm", side_effect=fake_gmm),
        patch.object(
            bridge.tk_combine,
            "output_reduce_unpack",
            side_effect=lambda r, *a, **k: r[:rows],
        ),
    ):
        bridge._sp_routing_moe(
            x_in,
            w_in,
            ids_in,
            w1_in,
            w2_in,
            w1s_in,
            w2s_in,
            ep_idx_in,
            mesh=abs_mesh,
            spec=spec,
            plan=plan,
        )
    np.testing.assert_array_equal(seen["group_sizes"], want_groups)
    np.testing.assert_array_equal(seen["row_group"], np.sort(all_ids.reshape(-1)))
    if rows * topk >= num_experts:
        assert seen["extra_shape"][1] == topk + -(-num_experts // rows)
    else:
        assert seen["extra_shape"][1] == topk


def test_moe_fn_dispatches_sp_local_counts_only_when_opted_in():
    abs_mesh = jax.sharding.AbstractMesh((2,), (bridge.EP_AXIS_NAME,))
    spec = bridge._moe_spec(abs_mesh, "silu", True)
    plan = bridge.tk_plan.RoutingMoEPlan(remote_scatter=True)
    args = (
        jax.ShapeDtypeStruct((128, 256), jnp.bfloat16),
        jax.ShapeDtypeStruct((128, 2), jnp.bfloat16),
        jax.ShapeDtypeStruct((128, 2), jnp.int32),
        jax.ShapeDtypeStruct((8, 256, 512), jnp.bfloat16),
        jax.ShapeDtypeStruct((8, 256, 256), jnp.bfloat16),
        jax.ShapeDtypeStruct((8, 1, 512), jnp.float32),
        jax.ShapeDtypeStruct((8, 1, 256), jnp.float32),
        jax.ShapeDtypeStruct((2,), jnp.int32),
    )
    calls = []
    with (
        patch.object(
            bridge,
            "_sp_routing_moe",
            side_effect=lambda *a, **k: calls.append("sp"),
        ),
        patch.object(
            bridge.tk_modular,
            "routing_moe",
            side_effect=lambda *a, **k: calls.append("tk"),
        ),
    ):
        bridge._moe_fn(abs_mesh, spec, plan, None, sp_local_expert_counts=False)(*args)
        bridge._moe_fn(abs_mesh, spec, plan, None, sp_local_expert_counts=True)(*args)
    assert calls == ["tk", "sp"]


def test_moe_fn_passes_small_row_buckets_gmm_plan_to_kernels():
    abs_mesh = jax.sharding.AbstractMesh((8,), (bridge.EP_AXIS_NAME,))
    spec = bridge._moe_spec(abs_mesh, "silu", True)
    args = (
        jax.ShapeDtypeStruct((128, 256), jnp.bfloat16),
        jax.ShapeDtypeStruct((128, 10), jnp.bfloat16),
        jax.ShapeDtypeStruct((128, 10), jnp.int32),
        jax.ShapeDtypeStruct((512, 256, 4096), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((512, 2048, 256), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((512, 1, 1, 4096), jnp.float32),
        jax.ShapeDtypeStruct((512, 1, 1, 256), jnp.float32),
        jax.ShapeDtypeStruct((8,), jnp.int32),
    )
    remote_vmem_plan = bridge._moe_plan(remote_scatter=True, vmem_fraction=0.75)
    tk_plans = []
    sp_plans = []
    with (
        patch.object(
            bridge.tk_modular,
            "routing_moe",
            side_effect=lambda *a, **k: tk_plans.append(k["plan"]),
        ),
        patch.object(
            bridge,
            "_sp_routing_moe",
            side_effect=lambda *a, **k: sp_plans.append(k["plan"]),
        ),
    ):
        bridge._moe_fn(abs_mesh, spec, None, None, small_row_buckets=True)(*args)
        bridge._moe_fn(
            abs_mesh,
            spec,
            remote_vmem_plan,
            None,
            sp_local_expert_counts=False,
            small_row_buckets=True,
        )(*args)
        bridge._moe_fn(
            abs_mesh,
            spec,
            remote_vmem_plan,
            None,
            sp_local_expert_counts=True,
            small_row_buckets=True,
        )(*args)
    assert (
        tk_plans[0].gmm_plan.tile_m,
        tk_plans[0].gmm_plan.bucket_base,
        tk_plans[0].gmm_plan.tile_k2,
    ) == (64, 32, None)
    for got_plan in (tk_plans[1], sp_plans[0]):
        assert got_plan.remote_scatter is True
        assert (
            got_plan.gmm_plan.tile_m,
            got_plan.gmm_plan.bucket_base,
            got_plan.gmm_plan.tile_k2,
            got_plan.gmm_plan.vmem_usage_fraction,
        ) == (64, 32, 256, 0.75)


def test_routing_moe_imports_without_tokamax_packed_gather():
    code = """
import sys
from types import SimpleNamespace
from unittest.mock import patch
import pytest
import torch
# Simulate tokamax >= 0.0.20: modular imports cleanly while packed_gather
# is absent from tokamax._src.ops.experimental.routing_moe.collective.
import tokamax._src.ops.experimental.routing_moe.collective as collective
import tokamax._src.ops.experimental.routing_moe.layer.modular  # noqa: F401
if hasattr(collective, "packed_gather"):
    delattr(collective, "packed_gather")
sys.modules["tokamax._src.ops.experimental.routing_moe.collective.packed_gather"] = None
import vllm_torchtpu.envs as envs
import vllm_torchtpu.layers.adapter.routing_moe as bridge
with pytest.raises(ImportError, match="TPU_MOE_SP_LOCAL_EXPERT_COUNTS"):
    bridge._tk_packed_gather()


def _make_layer(sequence_parallel=True):
    layer = torch.nn.Module()
    layer.w13_weight = torch.zeros(4, 8, 32, dtype=torch.float8_e4m3fn)
    layer.w2_weight = torch.zeros(4, 16, 8, dtype=torch.float8_e4m3fn)
    layer.w13_weight_scale_inv = torch.ones(4, 1, 1, 32)
    layer.w2_weight_scale_inv = torch.ones(4, 1, 1, 8)
    layer.global_num_experts = 8
    layer.moe_config = SimpleNamespace(
        moe_parallel_config=SimpleNamespace(use_ep=True),
        pcp_size=1,
        dp_size=1,
        is_sequence_parallel=sequence_parallel,
        skip_final_all_reduce=False,
    )
    return layer


def _run_prebuild(*, sp_counts, sequence_parallel, remote_scatter):
    mesh = SimpleNamespace(shape={bridge.EP_AXIS_NAME: 2})
    vllm_config = SimpleNamespace(
        additional_config={"tpu_moe_remote_scatter": True} if remote_scatter else {}
    )
    with (
        patch.object(envs, "TPU_USE_ROUTING_MOE", True),
        patch.object(envs, "TPU_MOE_SP_LOCAL_EXPERT_COUNTS", sp_counts),
        patch.object(
            bridge, "get_current_vllm_config_or_none", return_value=vllm_config
        ),
        patch.object(bridge, "build_ep_mesh", return_value=mesh),
        patch.object(bridge, "ep_mesh_index", return_value=0),
        patch.object(bridge, "ep_rank_order", return_value=(0, 1)),
        patch.object(bridge, "_build_op", return_value="op"),
    ):
        return bridge.prebuild_routing_moe(
            _make_layer(sequence_parallel=sequence_parallel), activation="silu"
        )


with pytest.raises(ImportError, match="TPU_MOE_SP_LOCAL_EXPERT_COUNTS"):
    _run_prebuild(sp_counts=True, sequence_parallel=True, remote_scatter=True)
assert (
    _run_prebuild(sp_counts=False, sequence_parallel=True, remote_scatter=True)
    == "op"
)
assert (
    _run_prebuild(sp_counts=True, sequence_parallel=True, remote_scatter=False)
    == "op"
)
assert (
    _run_prebuild(sp_counts=True, sequence_parallel=False, remote_scatter=False)
    == "op"
)

import jax
import jax.numpy as jnp
from tokamax._src.ops.experimental.routing_moe.layer import plan as tk_plan
mesh = jax.sharding.AbstractMesh((2,), (bridge.EP_AXIS_NAME,))
spec = bridge._moe_spec(mesh, "silu", True)
moe = bridge._moe_fn(
    mesh,
    spec,
    tk_plan.RoutingMoEPlan(remote_scatter=True),
    None,
    sp_local_expert_counts=True,
)
args = (
    jax.ShapeDtypeStruct((128, 256), jnp.bfloat16),
    jax.ShapeDtypeStruct((128, 2), jnp.bfloat16),
    jax.ShapeDtypeStruct((128, 2), jnp.int32),
    jax.ShapeDtypeStruct((8, 256, 512), jnp.float8_e4m3fn),
    jax.ShapeDtypeStruct((8, 256, 256), jnp.float8_e4m3fn),
    jax.ShapeDtypeStruct((8, 1, 1, 512), jnp.float32),
    jax.ShapeDtypeStruct((8, 1, 1, 256), jnp.float32),
    jax.ShapeDtypeStruct((2,), jnp.int32),
)
with pytest.raises(ImportError, match="TPU_MOE_SP_LOCAL_EXPERT_COUNTS"):
    moe(*args)
"""
    src_dir = str(Path(bridge.__file__).resolve().parents[3])
    repo_dir = str(Path(bridge.__file__).resolve().parents[4])
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=repo_dir,
        env=dict(os.environ, JAX_PLATFORMS="cpu", PYTHONPATH=src_dir),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-4000:]


def test_slice_table_and_expand_split_routing():
    order = (2, 0, 3, 1)
    table = bridge._slice_table(order, local_experts=2, ep=4, split=2)
    assert len(table) == 8
    # Every kernel slot (4 ranks * 4 slots) appears once across all slices.
    assert sorted(slot for pair in table for slot in pair) == list(range(16))
    # order=(2, 0, 3, 1): mesh 0 holds EP rank 2 (g=4,5), mesh 1 holds rank 0
    # (g=0,1), mesh 2 holds rank 3 (g=6,7), mesh 3 holds rank 1 (g=2,3).
    assert table == [
        [2, 6],
        [3, 7],
        [10, 14],
        [11, 15],
        [0, 4],
        [1, 5],
        [8, 12],
        [9, 13],
    ]
    assert table != bridge._slice_table(None, local_experts=2, ep=4, split=2)

    weights = jnp.asarray([[0.7, 0.3], [0.4, 0.6]], jnp.bfloat16)
    ids = jnp.asarray([[0, 5], [7, 2]], jnp.int32)
    exp_w, exp_ids = bridge._expand_split_routing(
        weights, ids, order, num_w1_experts=16, ep=4, split=2
    )
    assert exp_w.shape == (2, 4)
    assert exp_ids.shape == (2, 4)
    want_w = np.asarray(
        jnp.asarray([[0.7, 0.7, 0.3, 0.3], [0.4, 0.4, 0.6, 0.6]], jnp.bfloat16)
    )
    np.testing.assert_array_equal(np.asarray(exp_w), want_w)
    want_ids = np.asarray(
        [[*table[0], *table[5]], [*table[7], *table[2]]], dtype=np.int32
    )
    np.testing.assert_array_equal(np.asarray(exp_ids), want_ids)


def test_gmm_plan_for_call_with_expert_split():
    # num_tokens=2048 at intermediate_size=1024 without split > 1 gives tile_m=128
    # (no tile_k2); split=2 caps tile_m at max(bucket, 1024 // 16) = 64 and
    # unlocks tile_k2=256.
    split2 = bridge._gmm_plan_for_call(
        None,
        num_tokens=2048,
        topk=10,
        num_experts=512,
        intermediate_size=1024,
        remote_scatter=True,
        split=2,
        small_row_buckets=True,
    )
    assert (split2.tile_m, split2.bucket_base, split2.tile_k2) == (64, 64, 256)

    # split=1 at intermediate_size=1024 leaves tile_k2 unset even with tile_m < 128.
    split1 = bridge._gmm_plan_for_call(
        None,
        num_tokens=128,
        topk=10,
        num_experts=512,
        intermediate_size=1024,
        remote_scatter=True,
        split=1,
        small_row_buckets=True,
    )
    assert (split1.tile_m, split1.bucket_base, split1.tile_k2) == (64, 32, None)


def test_split_refusal_checks_constraints():
    assert bridge._split_refusal(_layer(), ep=4, split=1) is None
    assert "not a slice count" in bridge._split_refusal(_layer(), ep=4, split=0)
    assert "does not divide" in bridge._split_refusal(_layer(), ep=3, split=2)

    valid_fp8 = _layer(inter=256)
    assert bridge._split_refusal(valid_fp8, ep=4, split=2) is None

    bad_inter = _layer(inter=192)
    assert "128-column slices" in bridge._split_refusal(bad_inter, ep=4, split=2)

    nvfp4_like = _layer(inter=256)
    del nvfp4_like.w13_weight_scale_inv
    del nvfp4_like.w2_weight_scale_inv
    nvfp4_like.w13_weight_scale = torch.ones(4, 1, 1, 512)
    nvfp4_like.w2_weight_scale = torch.ones(4, 1, 1, 8)
    assert bridge._split_refusal(nvfp4_like, ep=4, split=1) is None
    assert "w13_weight_scale_inv" in bridge._split_refusal(nvfp4_like, ep=4, split=2)
    with (
        patch.object(envs, "TPU_ROUTING_MOE_EXPERT_SPLIT", 2),
        pytest.raises(ValueError, match="w13_weight_scale_inv"),
    ):
        _prebuild(nvfp4_like)
    with patch.object(envs, "TPU_ROUTING_MOE_EXPERT_SPLIT", 1):
        assert _prebuild(nvfp4_like) == "op"


def test_prebuild_routing_moe_arms_and_refuses_expert_split():
    bad = _layer(inter=192)
    with (
        patch.object(envs, "TPU_ROUTING_MOE_EXPERT_SPLIT", 2),
        pytest.raises(ValueError, match="128-column slices"),
    ):
        _prebuild(bad)

    good = _layer(inter=256)
    seen = []
    with (
        patch.object(envs, "TPU_ROUTING_MOE_EXPERT_SPLIT", 2),
        patch.object(bridge, "_split_layer_experts") as mock_split,
    ):
        _prebuild(good, build_op=lambda *a, **kw: seen.append((a, kw)) or "op")
    mock_split.assert_called_once()
    assert seen[0][1]["split"] == 2


def test_split_experts_fn_4device_cpu_mesh_exact():
    code = """
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec
from vllm_torchtpu.layers.adapter import routing_moe as bridge

mesh = Mesh(np.asarray(jax.devices('cpu')[:4]), (bridge.EP_AXIS_NAME,))
ep, local, h, inter, split = 4, 2, 16, 256, 2
rng = np.random.default_rng(11)
table = bridge._slice_table(None, local, ep, split)
for w2_blocks in (1, 4):
    w13 = jnp.asarray(
        rng.integers(0, 100, (ep * local, h, 2 * inter)), jnp.float8_e4m3fn
    )
    w2 = jnp.asarray(rng.integers(0, 100, (ep * local, inter, h)), jnp.float8_e4m3fn)
    w13s = jnp.asarray(rng.random((ep * local, 1, 1, 2 * inter)) + 0.1, jnp.float32)
    w2s = jnp.asarray(rng.random((ep * local, w2_blocks, 1, h)) + 0.1, jnp.float32)
    sh = NamedSharding(mesh, PartitionSpec(bridge.EP_AXIS_NAME))
    fn = jax.jit(bridge._split_experts_fn(mesh, split))
    ow13, ow2, ow13s, ow2s = fn(
        jax.device_put(w13, sh),
        jax.device_put(w2, sh),
        jax.device_put(w13s, sh),
        jax.device_put(w2s, sh),
        jax.device_put(jnp.arange(ep, dtype=jnp.int32), sh),
    )
    got_w13 = np.asarray(ow13.astype(jnp.float32))
    got_w2 = np.asarray(ow2.astype(jnp.float32))
    got_w13s = np.asarray(ow13s)
    got_w2s = np.asarray(ow2s)
    ref_w13 = np.asarray(w13.astype(jnp.float32))
    ref_w2 = np.asarray(w2.astype(jnp.float32))
    ref_w13s = np.asarray(w13s)
    ref_w2s = np.asarray(w2s)
    cols = inter // split
    rows = inter // split
    for g in range(ep * local):
        for s_idx, k_slot in enumerate(table[g]):
            np.testing.assert_array_equal(
                got_w13[k_slot],
                np.concatenate(
                    [
                        ref_w13[g, :, s_idx * cols : (s_idx + 1) * cols],
                        ref_w13[
                            g, :, inter + s_idx * cols : inter + (s_idx + 1) * cols
                        ],
                    ],
                    axis=-1,
                ),
            )
            np.testing.assert_array_equal(
                got_w2[k_slot], ref_w2[g, s_idx * rows : (s_idx + 1) * rows]
            )
            np.testing.assert_array_equal(
                got_w13s[k_slot],
                np.concatenate(
                    [
                        ref_w13s[g, :, :, s_idx * cols : (s_idx + 1) * cols],
                        ref_w13s[
                            g, :, :, inter + s_idx * cols : inter + (s_idx + 1) * cols
                        ],
                    ],
                    axis=-1,
                ),
            )
            if w2_blocks == 1:
                np.testing.assert_array_equal(got_w2s[k_slot], ref_w2s[g])
            else:
                w2s_rows = w2_blocks // split
                np.testing.assert_array_equal(
                    got_w2s[k_slot],
                    ref_w2s[g, s_idx * w2s_rows : (s_idx + 1) * w2s_rows],
                )
"""
    flags = [
        f
        for f in os.environ.get("XLA_FLAGS", "").split()
        if not f.startswith("--xla_force_host_platform_device_count")
    ]
    src_dir = str(Path(bridge.__file__).resolve().parents[3])
    repo_dir = str(Path(bridge.__file__).resolve().parents[4])
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        PYTHONPATH=src_dir,
        XLA_FLAGS=" ".join([*flags, "--xla_force_host_platform_device_count=4"]),
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=repo_dir,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-4000:]


def test_prebuild_routing_moe_allows_replicated_remote_scatter_when_opted_in():
    cfg = {bridge.MOE_REMOTE_SCATTER_KEY: True}
    with (
        patch.object(envs, "TPU_ROUTING_MOE_REPLICATED_DISPATCH", False),
        pytest.raises(ValueError, match="TPU_MOE_SEQUENCE_PARALLEL or DP > 1"),
    ):
        _prebuild(_layer(), additional_config=cfg)

    seen = []
    with patch.object(envs, "TPU_ROUTING_MOE_REPLICATED_DISPATCH", True):
        _prebuild(
            _layer(),
            additional_config=cfg,
            build_op=lambda *a, **kw: seen.append((a, kw)) or "op",
        )
    assert seen[0][0][3] is True
    assert seen[0][0][4] is False


def test_moe_fn_dispatches_replicated_dispatch_when_supported():
    abs_mesh = jax.sharding.AbstractMesh((8,), (bridge.EP_AXIS_NAME,))
    spec = bridge._moe_spec(abs_mesh, "silu", False)
    plan = bridge.tk_plan.RoutingMoEPlan(remote_scatter=True)
    moe = bridge._moe_fn(abs_mesh, spec, plan, None)

    def make_args(tokens):
        return (
            jax.ShapeDtypeStruct((tokens, 256), jnp.bfloat16),
            jax.ShapeDtypeStruct((tokens, 10), jnp.bfloat16),
            jax.ShapeDtypeStruct((tokens, 10), jnp.int32),
            jax.ShapeDtypeStruct((512, 256, 512), jnp.bfloat16),
            jax.ShapeDtypeStruct((512, 256, 256), jnp.bfloat16),
            jax.ShapeDtypeStruct((512, 1, 512), jnp.float32),
            jax.ShapeDtypeStruct((512, 1, 256), jnp.float32),
            jax.ShapeDtypeStruct((8,), jnp.int32),
        )

    calls = []
    with (
        patch.object(
            bridge.routing_moe_replicated,
            "routing_moe",
            side_effect=lambda *a, **k: calls.append(("rep", a[0].shape[0])),
        ),
        patch.object(
            bridge.tk_modular,
            "routing_moe",
            side_effect=lambda *a, **k: calls.append(("tk", a[0].shape[0], k["plan"])),
        ),
        patch.object(envs, "TPU_ROUTING_MOE_REPLICATED_DISPATCH", True),
    ):
        moe(*make_args(64))
        moe(*make_args(2048))
    assert calls == [("rep", 64), ("tk", 2048, None)]


@pytest.mark.tpu_test
@pytest.mark.parametrize("order", [(0, 1), (1, 0)], ids=["in_order", "swapped"])
@pytest.mark.parametrize("padded", [False, True], ids=["no_padding", "padded"])
def test_op_body_replicated_dispatch_matches_a_reference(two_devices, order, padded):
    """Run replicated remote-scatter routing_moe on 2 TPU devices (16 rows,
    topk=8 -> 128 picks, 8 tokens per rank) and verify parity vs reference."""
    ep, local, hidden, inter, topk, rows = 2, 4, 256, 256, 8, 16
    rng = np.random.default_rng(0)
    w1 = rng.standard_normal((ep * local, hidden, 2 * inter)).astype(np.float32) * 0.1
    w2 = rng.standard_normal((ep * local, inter, hidden)).astype(np.float32) * 0.1
    w1_q, w1_scale = _quantize_fp8(w1)
    w2_q, w2_scale = _quantize_fp8(w2)
    x = np.asarray(rng.standard_normal((rows, hidden)) * 0.5, jnp.bfloat16)
    gating = rng.standard_normal((rows, ep * local)).astype(np.float32)
    weights, ids = _topk(gating, topk)
    pad = np.arange(rows) < (rows // 2 if padded else 0)
    weights[pad] = 0.0

    held = np.concatenate([np.arange(r * local, (r + 1) * local) for r in order])
    mesh = Mesh(np.asarray(two_devices), (bridge.EP_AXIS_NAME,))
    spec = bridge._moe_spec(mesh, "silu", False)
    moe_plan = tk_plan.RoutingMoEPlan(remote_scatter=True)

    def put(a, pspec):
        return jax.device_put(jnp.asarray(a), NamedSharding(mesh, pspec))

    moe = bridge._moe_fn(mesh, spec, moe_plan, None if order == (0, 1) else order)
    with (
        patch.object(envs, "TPU_ROUTING_MOE_REPLICATED_DISPATCH", True),
        patch.object(
            bridge.routing_moe_replicated,
            "routing_moe",
            wraps=bridge.routing_moe_replicated.routing_moe,
        ) as spy,
    ):
        out = jax.jit(moe)(
            put(x, spec.act_pspec),
            put(weights, spec.act_pspec),
            put(ids.astype(np.int32), spec.act_pspec),
            put(w1_q[held], spec.w1_pspec),
            put(w2_q[held], spec.w2_pspec),
            put(w1_scale[held], spec.w1_scale_pspec),
            put(w2_scale[held], spec.w2_scale_pspec),
            put(np.arange(ep, dtype=np.int32), spec.ep_shard_idx_pspec),
        )
    assert spy.called

    w1_deq = w1_q.astype(np.float32) * w1_scale[:, 0]
    w2_deq = w2_q.astype(np.float32) * w2_scale[:, 0]
    want = _reference_moe(x.astype(np.float32), weights, ids, w1_deq, w2_deq)
    got = np.asarray(out, np.float32)
    np.testing.assert_array_equal(got[pad], 0.0)
    assert np.linalg.norm(got - want) / np.linalg.norm(want) < 5e-2
    np.testing.assert_allclose(got, want, rtol=1e-1, atol=1e-1)


def test_split_layer_experts_cpu_and_sync_behavior():
    layer = _layer(experts=4, hidden=16, inter=256)
    layer.register_buffer(
        bridge.ROUTING_MOE_EP_SHARD_IDX_ATTR, torch.tensor([0], dtype=torch.int32)
    )
    outs = tuple(
        torch.empty_like(t)
        for t in (
            layer.w13_weight,
            layer.w2_weight,
            layer.w13_weight_scale_inv,
            layer.w2_weight_scale_inv,
        )
    )
    with (
        patch.object(bridge, "_build_split_op", return_value=lambda *_a: outs),
        patch.object(bridge, "synchronize_tensors") as mock_sync,
    ):
        bridge._split_layer_experts(layer, mesh="mesh", split=2)
    mock_sync.assert_not_called()
    assert getattr(layer, bridge._EXPERT_SPLIT_ATTR) == 2
    assert layer.w13_weight.data.data_ptr() == outs[0].data_ptr()
    assert layer.w2_weight.data.data_ptr() == outs[1].data_ptr()
    assert layer.w13_weight_scale_inv.data.data_ptr() == outs[2].data_ptr()
    assert layer.w2_weight_scale_inv.data.data_ptr() == outs[3].data_ptr()
    with pytest.raises(RuntimeError, match="already served in slices"):
        bridge._split_layer_experts(layer, mesh="mesh", split=2)


def test_split_layer_experts_syncs_on_tpu_before_rebinding():
    layer = _layer(experts=4, hidden=16, inter=256)
    layer.register_buffer(
        bridge.ROUTING_MOE_EP_SHARD_IDX_ATTR, torch.tensor([0], dtype=torch.int32)
    )
    orig_w13 = layer.w13_weight.data
    outs = tuple(
        torch.empty_like(t)
        for t in (
            layer.w13_weight,
            layer.w2_weight,
            layer.w13_weight_scale_inv,
            layer.w2_weight_scale_inv,
        )
    )
    events = []

    def check_sync(tensors):
        assert tensors == list(outs)
        # Rebinding must happen after synchronize_tensors so pre-split weights
        # stay intact until outs are materialized.
        assert layer.w13_weight.data.data_ptr() == orig_w13.data_ptr()
        events.append("synced")

    tpu_like = SimpleNamespace(type="tpu")
    with (
        patch.object(bridge, "_build_split_op", return_value=lambda *_a: outs),
        patch.object(bridge, "synchronize_tensors", side_effect=check_sync),
        patch.object(torch.Tensor, "device", new=property(lambda _self: tpu_like)),
    ):
        bridge._split_layer_experts(layer, mesh="mesh", split=2)
    assert events == ["synced"]
    assert layer.w13_weight.data.data_ptr() == outs[0].data_ptr()


def test_layer_scales_falls_back_to_nvfp4_weight_scale():
    w13_scale = torch.ones((2, 1, 1, 32))
    w2_scale = torch.ones((2, 1, 1, 16))
    layer = SimpleNamespace(
        w13_weight=torch.zeros((2, 16, 32)),
        w2_weight=torch.zeros((2, 16, 16)),
        w13_weight_scale=w13_scale,
        w2_weight_scale=w2_scale,
        routing_moe_ep_shard_idx=torch.tensor([0], dtype=torch.int32),
    )
    assert bridge._layer_scales(layer) == (w13_scale, w2_scale)

    op = MagicMock(return_value=torch.zeros((4, 16)))
    owner = SimpleNamespace(**{bridge.ROUTING_MOE_OP_ATTR: op})
    with patch.object(envs, "TPU_MOE_SKIP_PADDED_TOKENS", False):
        bridge.routing_moe(
            owner,
            layer,
            torch.zeros((4, 16)),
            torch.ones((4, 2)),
            torch.zeros((4, 2), dtype=torch.int32),
        )
    assert op.call_args.args[5] is w13_scale
    assert op.call_args.args[6] is w2_scale
