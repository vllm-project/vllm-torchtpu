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

import functools
import inspect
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


def _fp4_layer(experts=4, hidden=512, inter=256, block=256, **overrides):
    """An FP4 layer as MOE_REQUANTIZE_WEIGHT_DTYPE=fp4 installs it: packed
    float4_e2m1fn_x2 [E, K, N // 2] with fp32 [E, K // block, 1, N] scales."""
    fp4 = torch.float4_e2m1fn_x2
    w13 = torch.zeros(experts, hidden, inter, dtype=torch.uint8).view(fp4)
    w2 = torch.zeros(experts, inter, hidden // 2, dtype=torch.uint8).view(fp4)
    fields = dict(
        w13_weight=w13,
        w2_weight=w2,
        w13_weight_scale_inv=torch.ones(experts, hidden // block, 1, 2 * inter),
        w2_weight_scale_inv=torch.ones(experts, inter // block, 1, hidden),
    )
    fields.update(overrides)
    return _layer(experts=experts, hidden=hidden, inter=inter, **fields)


def _build_args(layer, monkeypatch=None, **env):
    seen = []
    if monkeypatch is not None:
        for key, value in env.items():
            if key == "MOE_FP4_QUANTIZE_LHS":
                monkeypatch.setattr(envs, key, value == "1")
            else:
                monkeypatch.setattr(envs, key, int(value or 0))
    _prebuild(layer, build_op=lambda *args, **kw: seen.append(args) or "op")
    (args,) = seen
    return args


def test_fp8_build_args_are_unchanged(monkeypatch):
    """FP8 layers build with the FP8 spec and the kernel's default plan."""
    args = _build_args(_layer(), monkeypatch, TPU_ROUTING_MOE_X_QUANT_BLOCK_SIZE=None)
    weight_dtype, block, x_quant, w4a16 = args[6:10]
    assert weight_dtype == bridge.FP8_WEIGHT_DTYPE
    assert block == 128  # per-channel scales keep the default spec block
    assert x_quant is None and w4a16 is False


def test_fp8_block_scales_set_the_spec_block():
    layer = _layer(
        hidden=256,
        inter=256,
        w13_weight=torch.zeros(4, 256, 512, dtype=torch.float8_e4m3fn),
        w2_weight=torch.zeros(4, 256, 256, dtype=torch.float8_e4m3fn),
        w13_weight_scale_inv=torch.ones(4, 2, 1, 512),
        w2_weight_scale_inv=torch.ones(4, 2, 1, 256),
    )
    assert _build_args(layer)[7] == 128


@pytest.mark.parametrize(
    "quantize_lhs, override, want_x_quant, want_w4a16",
    [
        ("1", None, 256, False),  # W4A8 like gmm_v2: min(512, block 256)
        ("1", "512", 512, False),
        ("1", "0", 256, False),
        ("0", None, None, True),  # W4A16 like gmm_v2 without the flag
        (None, None, None, True),
    ],
)
def test_fp4_arms_with_the_gmm_activation_numerics(
    monkeypatch, quantize_lhs, override, want_x_quant, want_w4a16
):
    """FP4 layers arm routing_moe with the layer's dtype and K block, and
    the activation numerics of the GMM path they replace."""
    args = _build_args(
        _fp4_layer(),
        monkeypatch,
        MOE_FP4_QUANTIZE_LHS=quantize_lhs,
        TPU_ROUTING_MOE_X_QUANT_BLOCK_SIZE=override,
    )
    weight_dtype, block, x_quant, w4a16 = args[6:10]
    assert weight_dtype == bridge.FP4_WEIGHT_DTYPE
    assert block == 256
    assert x_quant == want_x_quant and w4a16 is want_w4a16


@pytest.mark.parametrize(
    "overrides, want",
    [
        (
            dict(w2_weight=torch.zeros(4, 256, 512, dtype=torch.float8_e4m3fn)),
            "mix dtypes",
        ),
        (dict(w13_weight_scale_inv=torch.ones(4, 2, 512)), "scales"),
        (
            dict(w13_weight_scale_inv=torch.ones(4, 2, 1, 512, dtype=torch.bfloat16)),
            "not float32",
        ),
        (dict(w13_weight_scale_inv=torch.ones(4, 3, 1, 512)), "doesn't split"),
        (dict(w2_weight_scale_inv=torch.ones(4, 2, 1, 512)), "different scale"),
    ],
)
def test_fp4_refuses_a_malformed_layer(overrides, want):
    with pytest.raises(ValueError, match=want):
        _prebuild(_fp4_layer(**overrides))


def test_refuses_unsupported_expert_dtype():
    layer = _layer(
        w13_weight=torch.zeros(4, 8, 32, dtype=torch.bfloat16),
        w2_weight=torch.zeros(4, 16, 8, dtype=torch.bfloat16),
    )
    with pytest.raises(ValueError, match="aren't FP8 or FP4"):
        _prebuild(layer)


@pytest.mark.parametrize(
    "dtype, block, want",
    [(jnp.float8_e4m3fn, 128, "float8_e4m3fn"), (jnp.float4_e2m1fn, 256, "float4")],
)
def test_moe_spec_takes_the_weight_format(dtype, block, want):
    mesh = SimpleNamespace(
        shape={bridge.EP_AXIS_NAME: 2},
        abstract_mesh=jax.sharding.AbstractMesh((2,), (bridge.EP_AXIS_NAME,)),
    )
    spec = bridge._moe_spec(mesh, "silu", False, jnp.dtype(dtype), block)
    assert want in spec.w1.dtype.name and spec.w2.dtype == spec.w1.dtype
    assert spec.w1.quant.block_size == block and spec.w1.in_size == block
    # One K block per spec weight: the w2 scale is never split over TP.
    assert spec.w2_scale_pspec[1] is None


def test_moe_plan():
    assert bridge._moe_plan(False, None, None, False) is None
    plan = bridge._moe_plan(True, None, 256, False)
    assert plan.remote_scatter is True and plan.gmm_plan.x_quant_block_size == 256
    plan = bridge._moe_plan(False, 0.8, 256, True)
    assert plan.gmm_plan.vmem_usage_fraction == 0.8
    assert plan.remote_scatter is None
    assert plan.gmm_plan.x_quant_block_size is None
    assert jnp.dtype(plan.gmm_plan.matmul_dtype) == jnp.bfloat16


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


def _fake_quant_lhs_fp8(x, block):
    """Per-row FP8 absmax fake-quant of x [T, K] in K blocks (the kernels'
    dynamic activation quantization), returned as float32."""
    t, k = x.shape
    xb = x.reshape(t, k // block, block)
    amax = np.maximum(np.abs(xb).max(-1, keepdims=True), 1e-12)
    scale = amax / float(jnp.finfo(jnp.float8_e4m3fn).max)
    q = np.asarray(xb / scale, jnp.float8_e4m3fn).astype(np.float32)
    return (q * scale).reshape(t, k)


@pytest.mark.tpu_test
@pytest.mark.parametrize("quantize_lhs", [True, False], ids=["w4a8", "w4a16"])
def test_fp4_op_body_matches_gmm_v2(two_devices, monkeypatch, quantize_lhs):
    """FP4 experts (block 256) through the exported routing_moe function on a
    2-device EP mesh (replicated tokens, as at DP=1 without SP) against the
    gmm_v2 FP4 path (fused_moe_func on all experts) on the same weights, and
    both against a float32 reference."""
    from vllm_torchtpu.layers.core import fused_moe_gmm as gmm

    monkeypatch.setenv("MOE_FP4_QUANTIZE_LHS", "1" if quantize_lhs else "0")
    monkeypatch.setattr(envs, "MOE_FP4_QUANTIZE_LHS", quantize_lhs)
    ep, local, hidden, inter, topk, rows, block = 2, 4, 512, 512, 2, 32, 256
    rng = np.random.default_rng(1)
    w1 = rng.standard_normal((ep * local, hidden, 2 * inter)).astype(np.float32) * 0.1
    w2 = rng.standard_normal((ep * local, inter, hidden)).astype(np.float32) * 0.1
    w1_q, w1_s = gmm.quantize_to_native_fp4_kmajor(jnp.asarray(w1), block, pack=False)
    w2_q, w2_s = gmm.quantize_to_native_fp4_kmajor(jnp.asarray(w2), block, pack=False)
    assert w1_q.dtype == jnp.float4_e2m1fn and w1_s.shape == (8, 2, 1, 2 * inter)
    x = np.asarray(rng.standard_normal((rows, hidden)) * 0.5, jnp.bfloat16)
    gating = rng.standard_normal((rows, ep * local)).astype(np.float32)
    weights, ids = _topk(gating, topk)

    mesh = Mesh(np.asarray(two_devices), (bridge.EP_AXIS_NAME,))
    x_quant, w4a16 = bridge._fp4_lhs_settings(block)
    assert (x_quant, w4a16) == ((256, False) if quantize_lhs else (None, True))
    moe_plan = bridge._moe_plan(False, None, x_quant, w4a16)
    spec = bridge._moe_spec(mesh, "silu", False, bridge.FP4_WEIGHT_DTYPE, block)

    def put(a, pspec):
        return jax.device_put(jnp.asarray(a), NamedSharding(mesh, pspec))

    moe = bridge._moe_fn(mesh, spec, moe_plan, None)
    got = jax.jit(moe)(
        put(x, spec.act_pspec),
        put(weights, spec.act_pspec),
        put(ids.astype(np.int32), spec.act_pspec),
        put(w1_q, spec.w1_pspec),
        put(w2_q, spec.w2_pspec),
        put(w1_s, spec.w1_scale_pspec),
        put(w2_s, spec.w2_scale_pspec),
        put(np.arange(ep, dtype=np.int32), spec.ep_shard_idx_pspec),
    )
    got = np.asarray(got, np.float32)

    dev = two_devices[0]
    on = functools.partial(jax.device_put, device=dev)
    gmm_out = jax.jit(
        functools.partial(
            gmm.fused_moe_func,
            topk=topk,
            activation="silu",
            use_ep=False,
            use_sparse_core=False,
        )
    )(
        on(jnp.asarray(x)),
        on(w1_q),
        on(w2_q),
        on(w1_s),
        on(w2_s),
        None,
        None,
        on(jnp.asarray(weights)),
        on(jnp.asarray(ids.astype(np.int32))),
    )
    gmm_out = np.asarray(gmm_out, np.float32)

    def deq(q, s):
        q = np.asarray(q.astype(jnp.float32))
        e, k, n = q.shape
        s = np.asarray(s)[:, :, 0, :]  # [E, K // block, N]
        return (q.reshape(e, k // block, block, n) * s[:, :, None, :]).reshape(e, k, n)

    xf = x.astype(np.float32)
    if quantize_lhs:
        xf = _fake_quant_lhs_fp8(xf, block)
    want = _reference_moe(xf, weights, ids, deq(w1_q, w1_s), deq(w2_q, w2_s))

    def rel(a, b):
        return float(np.linalg.norm(a - b) / np.linalg.norm(b))

    print(
        f"[fp4 parity {'w4a8' if quantize_lhs else 'w4a16'}] "
        f"routing_moe-vs-gmm_v2={rel(got, gmm_out):.4e} "
        f"routing_moe-vs-ref={rel(got, want):.4e} "
        f"gmm_v2-vs-ref={rel(gmm_out, want):.4e}"
    )
    assert np.isfinite(got).all()
    if quantize_lhs:
        # W4A8: same FP4 weights and FP8 activation blocks; the kernels differ
        # only in accumulation order and the intermediate's rounding (on v7x:
        # 1.97e-2 between them, 3.64e-2 each against the reference, which
        # does not quantize the intermediate).
        assert rel(got, want) < 5e-2
        # gmm_v2 quantizes FP4 activations only where it reads
        # MOE_FP4_QUANTIZE_LHS; otherwise it is W4A16 and not comparable.
        if "MOE_FP4_QUANTIZE_LHS" in inspect.getsource(gmm.gmm_wrapper):
            assert rel(gmm_out, want) < 5e-2
            assert rel(got, gmm_out) < 3e-2
    else:
        # W4A16: routing_moe keeps bf16 activations (7.3e-3 on v7x). gmm_v2's
        # bf16-LHS FP4 form is looser (4.6e-2), so the kernels are each held
        # to the reference rather than to each other.
        assert rel(got, want) < 2e-2
        assert rel(gmm_out, want) < 8e-2


@pytest.mark.parametrize(
    "name",
    [
        "TPU_USE_ROUTING_MOE",
        "MOE_FP4_QUANTIZE_LHS",
        "TPU_ROUTING_MOE_X_QUANT_BLOCK_SIZE",
    ],
)
def test_routing_moe_settings_reach_ray_workers(name):
    """Arming and the FP4 activation numerics are decided on every rank at
    weight load, so the driver's settings are forwarded to Ray workers."""
    from vllm_torchtpu.platforms.tpu_platform import TpuPlatform

    assert name in TpuPlatform.additional_env_vars
