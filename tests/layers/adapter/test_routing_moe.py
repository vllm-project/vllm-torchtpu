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

Only the op body tests need a TPU: the refusals and arming are decided before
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
from tokamax._src.ops.experimental.routing_moe.gmm import config as tk_gmm_config
from tokamax._src.ops.experimental.routing_moe.gmm import plan as tk_gmm_plan
from tokamax._src.ops.experimental.routing_moe.gmm import spec as tk_gmm_spec
from tokamax._src.ops.experimental.routing_moe.layer import plan as tk_plan

import vllm_torchtpu.envs as envs
from vllm_torchtpu.layers.adapter import routing_moe as bridge
from vllm_torchtpu.layers.adapter import token_padding
from vllm_torchtpu.layers.core.fused_moe_gmm import quantize_to_native_fp4_kmajor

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
    bridge.routing_moe(
        owner,
        layer,
        x,
        weights,
        ids,
        w13_scale=layer.w13_weight_scale_inv,
        w2_scale=layer.w2_weight_scale_inv,
    )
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
            bridge.routing_moe(
                owner,
                layer,
                torch.ones(3, 8),
                torch.ones(3, 2),
                ids,
                w13_scale=layer.w13_weight_scale_inv,
                w2_scale=layer.w2_weight_scale_inv,
            )
    finally:
        token_padding.set_padding_state(None)
    (args,) = calls
    assert args[1].tolist() == [[w, w] for w in want]
    assert torch.equal(args[2], ids.int())


def test_forward_uses_explicit_weight_scales():
    """routing_moe forwards caller-supplied scales without probing
    ``w*_weight_scale_inv`` on the layer."""
    layer = _layer()
    del layer.w13_weight_scale_inv
    del layer.w2_weight_scale_inv
    w13_scale = torch.ones(4, 1, 1, 32)
    w2_scale = torch.ones(4, 1, 1, 8)
    calls = []
    owner = SimpleNamespace()
    setattr(
        owner,
        bridge.ROUTING_MOE_OP_ATTR,
        _prebuild(
            layer,
            build_op=lambda *_args, **_kwargs: lambda *op_args: calls.append(op_args),
        ),
    )
    hidden_states = torch.ones(3, 8)
    topk_weights = torch.ones(3, 2)
    topk_ids = torch.zeros(3, 2, dtype=torch.int64)
    bridge.routing_moe(
        owner,
        layer,
        hidden_states,
        topk_weights,
        topk_ids,
        w13_scale=w13_scale,
        w2_scale=w2_scale,
    )
    (recorded_args,) = calls
    assert recorded_args[5] is w13_scale
    assert recorded_args[6] is w2_scale


@pytest.mark.parametrize(
    ("hidden_size", "configured_block", "expected_block"),
    [
        pytest.param(512, None, 256, id="v7x_default"),
        pytest.param(512, 256, 256, id="v7x_256"),
        pytest.param(512, 512, 512, id="v7x_512"),
        pytest.param(768, 256, 256, id="v7x_768_b256"),
        pytest.param(1024, 1024, 1024, id="v7x_1024_b1024"),
    ],
)
def test_resolve_w4a8_weight_block_size_uses_chip_bounds(
    monkeypatch, hidden_size, configured_block, expected_block
):
    monkeypatch.setattr(bridge, "get_tpu_type", lambda: "tpu7x-8")
    assert (
        bridge.resolve_w4a8_weight_block_size(
            hidden_size=hidden_size, configured_block=configured_block
        )
        == expected_block
    )


@pytest.mark.parametrize(
    "tpu_type",
    [
        pytest.param("v6e-8", id="v6e"),
        pytest.param("v5e-4", id="v5e"),
    ],
)
def test_resolve_w4a8_weight_block_size_refuses_unsupported_chips(
    monkeypatch, tpu_type
):
    monkeypatch.setattr(bridge, "get_tpu_type", lambda: tpu_type)
    with pytest.raises(ValueError, match="FP4 W4A8"):
        bridge.resolve_w4a8_weight_block_size(hidden_size=512, configured_block=None)


@pytest.mark.parametrize(
    "tpu_type",
    [
        pytest.param(None, id="none"),
        pytest.param("", id="empty"),
        pytest.param("unknown-tpu-8", id="unknown"),
    ],
)
def test_resolve_w4a8_weight_block_size_refuses_unrecognized_accelerator(
    monkeypatch, tpu_type
):
    """Unrecognized accelerator types must raise instead of defaulting to TPU_7X."""
    monkeypatch.setattr(bridge, "get_tpu_type", lambda: tpu_type)
    with pytest.raises(ValueError, match="Unrecognized TPU accelerator type"):
        bridge.resolve_w4a8_weight_block_size(hidden_size=512, configured_block=None)


@pytest.mark.parametrize(
    ("configured_block", "hidden_size", "error_match"),
    [
        pytest.param(
            128, 512, r"MOE_REQUANTIZE_BLOCK_SIZE.*>= 256", id="v7x_below_mxu"
        ),
        pytest.param(
            384, 768, r"MOE_REQUANTIZE_BLOCK_SIZE.*activation block 512", id="mismatch"
        ),
        pytest.param(
            512,
            256,
            r"divisible by MOE_REQUANTIZE_BLOCK_SIZE \(512\)",
            id="hidden_indivisible_explicit",
        ),
        pytest.param(
            None,
            384,
            r"divisible by default weight block \(256",
            id="hidden_indivisible_default",
        ),
    ],
)
def test_resolve_w4a8_weight_block_size_rejects_invalid(
    monkeypatch, configured_block, hidden_size, error_match
):
    monkeypatch.setattr(bridge, "get_tpu_type", lambda: "tpu7x-8")
    with pytest.raises(ValueError, match=error_match):
        bridge.resolve_w4a8_weight_block_size(
            hidden_size=hidden_size, configured_block=configured_block
        )


def test_resolve_w4a8_weight_block_size_matches_tokamax_w4a8_contract(monkeypatch):
    """Resolved FP4 blocks select tokamax's FP8 MXU path across block ratios;
    half-MXU drops to BF16."""
    chip = pltpu.ChipVersion.TPU_7X
    tpu_info = tk_tpu_info.ExtendedTpuInfo.from_chip(chip)
    monkeypatch.setattr(bridge, "get_tpu_type", lambda: "tpu7x-8")

    def weight_spec(
        in_size: int, out_size: int, block_size: int, *, fused_gate_up: bool
    ) -> tk_spec.WeightSpec:
        return tk_spec.WeightSpec(
            group_size=2,
            in_size=in_size,
            out_size=out_size,
            dtype=jnp.dtype(jnp.float4_e2m1fn),
            quant=tk_spec.SubchannelQuantSpec(
                block_size=block_size, is_replicated_scale=False
            ),
            has_bias=False,
            fused_gate_up=fused_gate_up,
        )

    out_format = tk_out_format.ResolvedActivationFormat.create(
        None,
        default_dtype=jnp.dtype(jnp.bfloat16),
        default_quant=tk_out_format.ResolvedLaneStrided(
            block_col_size=tk_out_format.tile_size
        ),
    )

    for hidden_size, inter_size, configured in (
        (512, 512, None),
        (512, 512, 256),
        (512, 512, 512),
        # Non-512-multiple contracting size (768, block 256) and a weight block
        # wider than the 512 activation block (1024).
        (768, 768, 256),
        (1024, 1024, 1024),
    ):
        resolved = bridge.resolve_w4a8_weight_block_size(
            hidden_size=hidden_size, configured_block=configured
        )
        w1_spec = weight_spec(hidden_size, 2 * inter_size, resolved, fused_gate_up=True)
        w2_spec = weight_spec(inter_size, hidden_size, resolved, fused_gate_up=False)
        assert (
            tk_gmm_plan.preferred_matmul_x_dtype(
                None,
                x_dtype=jnp.bfloat16,
                w=w1_spec,
                tpu_info=tpu_info,
            )
            == jnp.float8_e4m3fn
        )
        gmm_spec = tk_gmm_spec.RoutingGmmSpec(
            x=tk_spec.ActivationSpec(
                row_size=64,
                col_size=hidden_size,
                dtype=jnp.dtype(jnp.bfloat16),
                quant=None,
            ),
            w=w1_spec,
            w2=w2_spec,
            gather=tk_spec.RoutingSpec(num_indices=128, remote_axis=None),
            scatter=tk_spec.RoutingSpec(num_indices=128, remote_axis=("ep",)),
            num_global_groups=4,
            fuse_act="silu",
            size_ep=2,
            size_row_group=128,
        )
        resolved_plan = tk_gmm_plan.ResolvedGmmPlan.create(
            None, spec=gmm_spec, out_format=out_format, tpu_info=tpu_info
        )
        assert resolved_plan.matmul_dtype == jnp.float8_e4m3fn
        gmm_config = tk_gmm_config.RoutingGmmConfig.create(
            spec=gmm_spec,
            out_format=out_format,
            plan=resolved_plan,
            tpu_info=tpu_info,
        )
        assert gmm_config.compute.matmul_dtype == jnp.float8_e4m3fn

    assert (
        tk_gmm_plan.preferred_matmul_x_dtype(
            None,
            x_dtype=jnp.bfloat16,
            w=weight_spec(512, 1024, tpu_info.mxu_column_size // 2, fused_gate_up=True),
            tpu_info=tpu_info,
        )
        == jnp.bfloat16
    )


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


_SWIGLUOAI_ALPHA = 1.702
_SWIGLUOAI_LIMIT = 7.0
_SWIGLUOAI_BETA = 1.0


def _reference_moe(x, weights, ids, w1, w2, *, activation: str = "silu"):
    """Float32 gated MoE reference matching tokamax's [gate; up] activations."""
    inter = w2.shape[1]
    out = np.zeros(x.shape, np.float32)
    for k in range(ids.shape[1]):
        h = np.einsum("th,thn->tn", x, w1[ids[:, k]])
        gate, up = h[:, :inter], h[:, inter:]
        if activation == "silu":
            act = gate / (1 + np.exp(-gate)) * up
        elif activation == "swigluoai":
            clamped_gate = np.minimum(gate, _SWIGLUOAI_LIMIT)
            clamped_up = np.clip(up, -_SWIGLUOAI_LIMIT, _SWIGLUOAI_LIMIT)
            act = (
                clamped_gate
                / (1.0 + np.exp(-_SWIGLUOAI_ALPHA * clamped_gate))
                * (clamped_up + _SWIGLUOAI_BETA)
            )
        else:
            raise ValueError(f"Unsupported reference activation: {activation}")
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


@pytest.mark.tpu_test
@pytest.mark.parametrize("use_sp", [True, False], ids=["distinct", "replicated"])
@pytest.mark.parametrize("remote_scatter", [True, False], ids=["remote", "local"])
@pytest.mark.parametrize("activation", ["silu", "swigluoai"])
def test_fp4_op_body_matches_reference(two_devices, use_sp, remote_scatter, activation):
    """Subchannel block-256 FP4 weights in routing_moe match a float32
    reference on dequantized FP4 weights over a 2-device EP mesh across token
    layouts, scatter modes, and gated activations (FP8 activation selection is
    verified by test_resolve_w4a8_weight_block_size_matches_tokamax_w4a8_contract)."""
    if remote_scatter and not use_sp:
        pytest.skip("remote_scatter requires per-device tokens (use_sp=True)")

    ep_size = 2
    local_experts = 4
    total_experts = ep_size * local_experts
    hidden_size = 512
    inter_size = 512
    weight_block_size = 256
    topk = 2
    rows_per_rank = 16
    num_tokens = ep_size * rows_per_rank if use_sp else rows_per_rank

    rng = np.random.default_rng(1)
    w1_float = rng.standard_normal((total_experts, hidden_size, 2 * inter_size)).astype(
        np.float32
    ) / np.sqrt(hidden_size)
    w2_float = rng.standard_normal((total_experts, inter_size, hidden_size)).astype(
        np.float32
    ) / np.sqrt(inter_size)
    w1_fp4, w1_scale = quantize_to_native_fp4_kmajor(
        jnp.asarray(w1_float), block=weight_block_size, pack=False
    )
    w2_fp4, w2_scale = quantize_to_native_fp4_kmajor(
        jnp.asarray(w2_float), block=weight_block_size, pack=False
    )
    # Multi-block subchannel layout: 512 / 256 == 2 weight scale blocks per expert.
    assert w1_scale.shape == (
        total_experts,
        hidden_size // weight_block_size,
        1,
        2 * inter_size,
    )
    assert w2_scale.shape == (
        total_experts,
        inter_size // weight_block_size,
        1,
        hidden_size,
    )

    hidden_states = np.asarray(
        rng.standard_normal((num_tokens, hidden_size)) * 0.5, jnp.bfloat16
    )
    gating_logits = rng.standard_normal((num_tokens, total_experts)).astype(np.float32)
    topk_weights, topk_ids = _topk(gating_logits, topk)

    mesh = Mesh(np.asarray(two_devices), (bridge.EP_AXIS_NAME,))
    moe_plan = tk_plan.RoutingMoEPlan(remote_scatter=remote_scatter)
    spec = bridge._moe_spec(mesh, activation, use_sp=use_sp)

    def place_on_mesh(array, partition_spec):
        return jax.device_put(jnp.asarray(array), NamedSharding(mesh, partition_spec))

    routing_fn = bridge._moe_fn(mesh, spec, moe_plan, None)
    routing_out = jax.jit(routing_fn)(
        place_on_mesh(hidden_states, spec.act_pspec),
        place_on_mesh(topk_weights, spec.act_pspec),
        place_on_mesh(topk_ids.astype(np.int32), spec.act_pspec),
        place_on_mesh(w1_fp4, spec.w1_pspec),
        place_on_mesh(w2_fp4, spec.w2_pspec),
        place_on_mesh(w1_scale, spec.w1_scale_pspec),
        place_on_mesh(w2_scale, spec.w2_scale_pspec),
        place_on_mesh(np.arange(ep_size, dtype=np.int32), spec.ep_shard_idx_pspec),
    )

    def dequantize_fp4(weight_fp4, weight_scale):
        weight_f32 = np.asarray(weight_fp4.astype(jnp.float32))
        num_experts, size_k, size_n = weight_f32.shape
        scale_f32 = np.asarray(weight_scale)[:, :, 0, :]
        return (
            weight_f32.reshape(
                num_experts, size_k // weight_block_size, weight_block_size, size_n
            )
            * scale_f32[:, :, None, :]
        ).reshape(num_experts, size_k, size_n)

    got = np.asarray(routing_out, np.float32)
    want = _reference_moe(
        hidden_states.astype(np.float32),
        topk_weights,
        topk_ids,
        dequantize_fp4(w1_fp4, w1_scale),
        dequantize_fp4(w2_fp4, w2_scale),
        activation=activation,
    )
    assert np.isfinite(got).all()
    # routing_moe quantizes activations, the gated intermediate, and (under
    # remote_scatter) the output wire to FP8 E4M3 while _reference_moe stays
    # float32. Bounds match test_fused_ep_moe_v2's FP8 band.
    batch_rel_l2 = np.linalg.norm(got - want) / np.linalg.norm(want)
    token_rel_l2 = np.linalg.norm(got - want, axis=-1) / np.linalg.norm(want, axis=-1)
    assert batch_rel_l2 < 6e-2, f"batch rel L2 {batch_rel_l2:.4f}"
    assert float(token_rel_l2.max()) < 8e-2, (
        f"max token rel L2 {float(token_rel_l2.max()):.4f}"
    )
    np.testing.assert_allclose(got, want, rtol=1e-1, atol=1e-1)


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    ("hidden_size", "inter_size", "weight_block_size"),
    [
        pytest.param(768, 768, 256, id="hidden768_block256"),
        pytest.param(1024, 1024, 1024, id="hidden1024_block1024"),
    ],
)
def test_fp4_op_body_matches_reference_block_ratios(
    two_devices, hidden_size, inter_size, weight_block_size
):
    """Non-512-multiple contracting size (768, block 256) and weight blocks
    wider than tokamax's 512 activation block (1024) execute accurately on TPU."""
    ep_size = 2
    local_experts = 4
    total_experts = ep_size * local_experts
    topk = 2
    rows_per_rank = 16
    num_tokens = ep_size * rows_per_rank

    rng = np.random.default_rng(2)
    w1_float = rng.standard_normal((total_experts, hidden_size, 2 * inter_size)).astype(
        np.float32
    ) / np.sqrt(hidden_size)
    w2_float = rng.standard_normal((total_experts, inter_size, hidden_size)).astype(
        np.float32
    ) / np.sqrt(inter_size)
    w1_fp4, w1_scale = quantize_to_native_fp4_kmajor(
        jnp.asarray(w1_float), block=weight_block_size, pack=False
    )
    w2_fp4, w2_scale = quantize_to_native_fp4_kmajor(
        jnp.asarray(w2_float), block=weight_block_size, pack=False
    )

    hidden_states = np.asarray(
        rng.standard_normal((num_tokens, hidden_size)) * 0.5, jnp.bfloat16
    )
    gating_logits = rng.standard_normal((num_tokens, total_experts)).astype(np.float32)
    topk_weights, topk_ids = _topk(gating_logits, topk)

    mesh = Mesh(np.asarray(two_devices), (bridge.EP_AXIS_NAME,))
    moe_plan = tk_plan.RoutingMoEPlan(remote_scatter=False)
    spec = bridge._moe_spec(mesh, "silu", use_sp=True)

    def place_on_mesh(array, partition_spec):
        return jax.device_put(jnp.asarray(array), NamedSharding(mesh, partition_spec))

    routing_fn = bridge._moe_fn(mesh, spec, moe_plan, None)
    routing_out = jax.jit(routing_fn)(
        place_on_mesh(hidden_states, spec.act_pspec),
        place_on_mesh(topk_weights, spec.act_pspec),
        place_on_mesh(topk_ids.astype(np.int32), spec.act_pspec),
        place_on_mesh(w1_fp4, spec.w1_pspec),
        place_on_mesh(w2_fp4, spec.w2_pspec),
        place_on_mesh(w1_scale, spec.w1_scale_pspec),
        place_on_mesh(w2_scale, spec.w2_scale_pspec),
        place_on_mesh(np.arange(ep_size, dtype=np.int32), spec.ep_shard_idx_pspec),
    )

    def dequantize_fp4(weight_fp4, weight_scale):
        weight_f32 = np.asarray(weight_fp4.astype(jnp.float32))
        num_experts, size_k, size_n = weight_f32.shape
        scale_f32 = np.asarray(weight_scale)[:, :, 0, :]
        return (
            weight_f32.reshape(
                num_experts, size_k // weight_block_size, weight_block_size, size_n
            )
            * scale_f32[:, :, None, :]
        ).reshape(num_experts, size_k, size_n)

    got = np.asarray(routing_out, np.float32)
    want = _reference_moe(
        hidden_states.astype(np.float32),
        topk_weights,
        topk_ids,
        dequantize_fp4(w1_fp4, w1_scale),
        dequantize_fp4(w2_fp4, w2_scale),
    )
    assert np.isfinite(got).all()
    batch_rel_l2 = np.linalg.norm(got - want) / np.linalg.norm(want)
    token_rel_l2 = np.linalg.norm(got - want, axis=-1) / np.linalg.norm(want, axis=-1)
    assert batch_rel_l2 < 6e-2, f"batch rel L2 {batch_rel_l2:.4f}"
    assert float(token_rel_l2.max()) < 8e-2, (
        f"max token rel L2 {float(token_rel_l2.max()):.4f}"
    )
    np.testing.assert_allclose(got, want, rtol=1e-1, atol=1e-1)
