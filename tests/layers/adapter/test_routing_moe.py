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
from tokamax._src.ops.experimental.routing_moe.layer import modular as tk_modular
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


def test_plan_combines_vmem_fraction_and_acc_dtype():
    f32 = jnp.dtype(jnp.float32)
    assert bridge._moe_plan(True, 0.6, f32) == tk_plan.RoutingMoEPlan(
        remote_scatter=True,
        gmm_plan=tk_gmm_plan.RoutingGmmPlan(vmem_usage_fraction=0.6, acc_dtype=f32),
    )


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


@pytest.mark.parametrize(
    "weight_quant_dtype, acc_dtype, want",
    [
        (
            "int4",
            "float32",
            {
                "weight_quant_dtype": jnp.dtype(jnp.int4),
                "acc_dtype": jnp.dtype(jnp.float32),
            },
        ),
        # What FP8 layers pass: no dtype may be made up for them.
        (None, None, {"weight_quant_dtype": None, "acc_dtype": None}),
    ],
    ids=["int4_float32", "unset"],
)
def test_prebuild_forwards_weight_quant_and_acc_dtypes(
    weight_quant_dtype, acc_dtype, want
):
    seen_kw = []
    layer = _layer()
    mesh = SimpleNamespace(shape={bridge.EP_AXIS_NAME: _STUB_EP})
    vllm_config = SimpleNamespace(additional_config={})
    with (
        patch.object(
            bridge, "get_current_vllm_config_or_none", return_value=vllm_config
        ),
        patch.object(bridge, "build_ep_mesh", return_value=mesh),
        patch.object(bridge, "ep_mesh_index", return_value=0),
        patch.object(bridge, "ep_rank_order", return_value=(0, 1)),
        patch.object(
            bridge,
            "_build_op",
            side_effect=lambda *args, **kw: seen_kw.append(kw) or "op",
        ),
    ):
        assert (
            bridge.prebuild_routing_moe(
                layer,
                activation="silu",
                weight_quant_dtype=weight_quant_dtype,
                acc_dtype=acc_dtype,
            )
            == "op"
        )
    (kw,) = seen_kw
    assert kw.keys() == want.keys()
    for key, value in want.items():
        # numpy reads None as float64, so `==` can't tell an unset dtype from
        # one made up by jnp.dtype(None).
        if value is None:
            assert kw[key] is None
        else:
            assert kw[key] is not None
            assert kw[key] == value


def test_bitcast_weight():
    raw = jnp.array([0, 3, -5, -8, 7], dtype=jnp.int4)
    carrier = jax.lax.bitcast_convert_type(raw, jnp.float4_e2m1fn)
    recovered = bridge._bitcast_weight(carrier, jnp.dtype(jnp.int4))
    assert recovered.dtype == jnp.dtype(jnp.int4)
    np.testing.assert_array_equal(np.asarray(recovered), np.asarray(raw))

    with pytest.raises(ValueError, match="same bitwidth"):
        bridge._bitcast_weight(
            jnp.zeros((2, 4), dtype=jnp.float8_e4m3fn), jnp.dtype(jnp.int4)
        )


@pytest.mark.parametrize(
    "vmem_fraction, vmem_suffix",
    [(None, ""), (0.6, "_vmem0p6")],
    ids=["default_vmem", "vmem_0.6"],
)
def test_build_op_wires_plan_name_and_weight_bitcast(vmem_fraction, vmem_suffix):
    """_build_op builds RoutingGmmPlan(acc_dtype), distinct op names, and bitcasts."""
    mesh = SimpleNamespace(shape={bridge.EP_AXIS_NAME: _STUB_EP})
    captured = {}

    def _fake_moe_spec(_mesh, activation, use_sp):
        return SimpleNamespace(
            activation=activation,
            tp_axis=None,
            ep_axis=bridge.EP_AXIS_NAME,
            use_sp=use_sp,
            reduce_output=True,
            act_pspec=None,
            w1_pspec=None,
            w2_pspec=None,
            w1_scale_pspec=None,
            w2_scale_pspec=None,
            ep_shard_idx_pspec=None,
            out_pspec=None,
        )

    def _fake_jax_op(name, fn, **_kwargs):
        captured["name"] = name
        captured["fn"] = fn
        return SimpleNamespace(register_fake=lambda _f: None)

    modular_calls = []

    def _fake_modular(*args, **kwargs):
        modular_calls.append((args, kwargs))
        return args[0]

    with (
        patch.object(bridge, "_moe_spec", side_effect=_fake_moe_spec),
        patch.object(bridge.pallas, "jax_op", side_effect=_fake_jax_op),
        patch.object(tk_modular, "routing_moe", side_effect=_fake_modular),
    ):
        bridge._build_op.__wrapped__(
            mesh,
            "silu",
            None,
            False,
            False,
            vmem_fraction,
            weight_quant_dtype=jnp.dtype(jnp.int4),
            acc_dtype=jnp.dtype(jnp.float32),
        )
        raw_w1 = jnp.array([[[0, 3], [-5, 7]]], dtype=jnp.int4)
        raw_w2 = jnp.array([[[-8, 1], [2, -1]]], dtype=jnp.int4)
        w1_carrier = jax.lax.bitcast_convert_type(raw_w1, jnp.float4_e2m1fn)
        w2_carrier = jax.lax.bitcast_convert_type(raw_w2, jnp.float4_e2m1fn)
        captured["fn"](
            jnp.zeros((1, 2), jnp.bfloat16),
            jnp.ones((1, 1), jnp.float32),
            jnp.zeros((1, 1), jnp.int32),
            w1_carrier,
            w2_carrier,
            jnp.ones((1, 1, 1, 2), jnp.float32),
            jnp.ones((1, 1, 1, 2), jnp.float32),
            jnp.zeros((1,), jnp.int32),
        )

    expected_plan = tk_plan.RoutingMoEPlan(
        remote_scatter=None,
        gmm_plan=tk_gmm_plan.RoutingGmmPlan(
            vmem_usage_fraction=vmem_fraction,
            acc_dtype=jnp.dtype(jnp.float32),
        ),
    )
    assert (
        captured["name"]
        == f"pallas::routing_moe_silu_local_replicated{vmem_suffix}_int4_acc_float32"
    )
    assert len(modular_calls) == 1
    args, kwargs = modular_calls[0]
    assert args[3].dtype == jnp.dtype(jnp.int4)
    assert args[4].dtype == jnp.dtype(jnp.int4)
    np.testing.assert_array_equal(np.asarray(args[3]), np.asarray(raw_w1))
    np.testing.assert_array_equal(np.asarray(args[4]), np.asarray(raw_w2))
    assert kwargs["plan"] == expected_plan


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


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "moe_plan",
    [
        tk_plan.RoutingMoEPlan(remote_scatter=True),
        tk_plan.RoutingMoEPlan(remote_scatter=False),
        bridge._moe_plan(remote_scatter=False, vmem_fraction=0.8),
    ],
    ids=["remote", "local", "vmem_0.8"],
)
@pytest.mark.parametrize("order", [(0, 1), (1, 0)], ids=["in_order", "swapped"])
@pytest.mark.parametrize("use_sp", [True, False], ids=["distinct", "replicated"])
@pytest.mark.parametrize("padded", [False, True], ids=["no_padding", "padded"])
def test_op_body_matches_a_reference(two_devices, use_sp, order, moe_plan, padded):
    """The function _build_op exports, on a 2-device EP mesh with operands laid
    out by tokamax's specs, against a float32 reference. Covers both token
    layouts, the relabelling for a mesh that holds the EP ranks out of order,
    both scatter modes, a lowered routing_gmm VMEM budget, and padded rows
    that reach the op with zero weights."""
    ep, local, hidden, inter, topk, rows = 2, 4, 256, 256, 2, 16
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

    def put(a, spec):
        return jax.device_put(jnp.asarray(a), NamedSharding(mesh, spec))

    moe = bridge._moe_fn(mesh, spec, moe_plan, None if order == (0, 1) else order)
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


def _quantize_int4(w, group):
    """INT4 [E, K, N] with one scale per `group` inputs of an output channel,
    [E, K / group, 1, N]."""
    e, k, n = w.shape
    blocks = w.reshape(e, k // group, group, n)
    amax = np.maximum(np.abs(blocks).max(axis=2, keepdims=True), 1e-12)
    scale = (amax / 7.0).astype(np.float32)
    q = np.rint(blocks / scale).clip(-8, 7).astype(np.int8).reshape(e, k, n)
    return q, scale


@pytest.mark.tpu_test
@pytest.mark.parametrize("group", [128, 512], ids=["group_128", "group_512"])
@pytest.mark.parametrize("remote_scatter", [True, False], ids=["remote", "local"])
@pytest.mark.parametrize("use_sp", [True, False], ids=["distinct", "replicated"])
def test_op_body_int4_carrier_matches_a_reference(
    two_devices, use_sp, remote_scatter, group
):
    """INT4 experts in the float4 carrier the compressed-tensors loader hands
    the op, which reads them back as INT4, against a float32 reference with
    the same INT4 weights, on a 2-device EP mesh. With groups of 128 inputs
    the kernel dequantizes the weights; with groups of 512 it quantizes the
    activations to FP8 instead, so the bound is wider. Half of the rows are
    padded and accumulation is float32, as the quant method asks for.
    remote_scatter=False leaves the plan's field unset, as serving does, and
    tokamax resolves an unset field to local scatter."""
    ep, local, hidden, inter, topk, rows = 2, 4, 1024, 512, 2, 16
    rng = np.random.default_rng(0)
    w1 = rng.standard_normal((ep * local, hidden, 2 * inter)).astype(np.float32) * 0.1
    w2 = rng.standard_normal((ep * local, inter, hidden)).astype(np.float32) * 0.1
    w1_q, w1_scale = _quantize_int4(w1, group)
    w2_q, w2_scale = _quantize_int4(w2, group)
    tokens = ep * rows if use_sp else rows
    x = np.asarray(rng.standard_normal((tokens, hidden)) * 0.5, jnp.bfloat16)
    gating = rng.standard_normal((tokens, ep * local)).astype(np.float32)
    weights, ids = _topk(gating, topk)
    pad = np.arange(tokens) < tokens // 2
    weights[pad] = 0.0

    mesh = Mesh(np.asarray(two_devices), (bridge.EP_AXIS_NAME,))
    spec = bridge._moe_spec(mesh, "silu", use_sp)

    def put(a, spec):
        return jax.device_put(a, NamedSharding(mesh, spec))

    def carrier(q):
        # The float4 array whose bits are q's two's-complement nibbles.
        return (q.astype(np.uint8) & 0xF).view(jnp.float4_e2m1fn)

    moe_plan = bridge._moe_plan(remote_scatter, None, jnp.dtype(jnp.float32))
    moe = bridge._moe_fn(mesh, spec, moe_plan, None, jnp.dtype(jnp.int4))
    out = jax.jit(moe)(
        put(x, spec.act_pspec),
        put(weights, spec.act_pspec),
        put(ids.astype(np.int32), spec.act_pspec),
        put(carrier(w1_q), spec.w1_pspec),
        put(carrier(w2_q), spec.w2_pspec),
        put(w1_scale, spec.w1_scale_pspec),
        put(w2_scale, spec.w2_scale_pspec),
        put(np.arange(ep, dtype=np.int32), spec.ep_shard_idx_pspec),
    )

    def dequant(q, scale):
        e, k, n = q.shape
        blocks = q.reshape(e, k // group, group, n).astype(np.float32)
        return (blocks * scale).reshape(e, k, n)

    want = _reference_moe(
        x.astype(np.float32),
        weights,
        ids,
        dequant(w1_q, w1_scale),
        dequant(w2_q, w2_scale),
    )
    got = np.asarray(out, np.float32)
    np.testing.assert_array_equal(got[pad], 0.0)
    rel_l2 = np.linalg.norm(got - want) / np.linalg.norm(want)
    # Measured on TPU v8i with tokamax 0.0.20.dev20261218, the same on two runs:
    # groups of 128, 0.5% with local scatter and 2.1% with remote scatter, whose
    # rows travel as FP8; groups of 512, 4.0% to 5.1%. Each bound is about
    # twice the worst case it covers. Reading the carrier as FP4 gives over 900%.
    bound = {128: 5e-2 if remote_scatter else 1.5e-2, 512: 1e-1}[group]
    assert rel_l2 < bound
