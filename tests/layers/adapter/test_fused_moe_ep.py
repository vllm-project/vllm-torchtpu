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
"""Gating tests for the fused expert-parallel MoE bridge.

Every refusal in `prebuild_fused_moe_ep` is a claim that a configuration would
be served WRONG rather than merely slowly, so each one needs a test that says
it still refuses. None of this needs a TPU: the refusals are decided before any
op is built, and the one path that does build stops at `_build_op`.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import jax.numpy as jnp
import numpy as np
import pytest
import torch

import vllm_torchtpu.envs as envs
from vllm_torchtpu.kernels.fused_moe.v2.host import token_gather_smem_bytes
from vllm_torchtpu.layers.adapter import fused_moe_ep as bridge
from vllm_torchtpu.layers.adapter.custom_ops.moe_runner import VllmMoERunner

# The width of the mesh `_prebuild` stubs in. `_layer` sizes the global expert
# count against it, because the kernel requires one equal block per shard.
_STUB_EP = 2

# Positions in `_build_op`'s positional argument list, which is what the tests
# below inspect: (mesh, topk, renormalize, activation, mesh_expert_order,
# sharded_plan, weight_format, rhs_qb, scoring_fn, has_score_bias,
# routed_scaling_factor).
_MESH_ORDER_ARG = 4
_SHARDED_PLAN_ARG = 5
_WEIGHT_FORMAT_ARG = 6


def _layer(experts=4, hidden=8, inter=16, **overrides):
    """A layer whose weights and routing the kernel would accept."""
    layer = SimpleNamespace(
        w13_weight=torch.zeros(experts, hidden, 2 * inter, dtype=torch.float8_e4m3fn),
        w2_weight=torch.zeros(experts, inter, hidden, dtype=torch.float8_e4m3fn),
        w13_weight_scale_inv=torch.ones(experts, 1, 1, 2 * inter),
        w2_weight_scale_inv=torch.ones(experts, 1, 1, hidden),
        global_num_experts=experts * _STUB_EP,
        custom_routing_function=None,
        scoring_func="softmax",
        e_score_correction_bias=None,
        use_grouped_topk=False,
        num_expert_group=None,
        topk_group=None,
        routed_scaling_factor=1.0,
        moe_config=SimpleNamespace(
            experts_per_token=2,
            moe_parallel_config=SimpleNamespace(
                use_ep=True, pcp_size=1, is_sequence_parallel=False
            ),
        ),
    )
    for name, value in overrides.items():
        setattr(layer, name, value)
    return layer


def _prebuild(
    layer,
    *,
    has_mesh=True,
    node_tokens=4096,
    smem_bytes=1024 * 1024,
    ep_order=None,
    replica_groups=((0,), (1,)),
    build_op=None,
    **kwargs,
):
    """Call prebuild with the distributed lookups stubbed out.

    `build_ep_mesh` does an `all_gather_object` over the EP group, so it is
    replaced by a two-way mesh stub. Everything under test decides before the
    op would be built, and `_build_op` is stubbed so the one accepting case
    does not need a device.
    """
    mesh = SimpleNamespace(shape={bridge.EP_AXIS_NAME: _STUB_EP}) if has_mesh else None
    build_op = build_op or (lambda *_args, **_kwargs: "op")
    with (
        patch.object(bridge, "build_ep_mesh", return_value=mesh),
        patch.object(bridge, "ep_mesh_index", return_value=0),
        patch.object(bridge, "ep_rank_order", return_value=ep_order),
        patch.object(bridge, "ep_token_replica_groups", return_value=replica_groups),
        patch.object(bridge, "_max_node_tokens", return_value=node_tokens),
        patch.object(bridge, "_smem_capacity_bytes", return_value=smem_bytes),
        patch.object(bridge, "_build_op", side_effect=build_op),
    ):
        defaults = dict(topk=2, renormalize=True, activation="silu")
        defaults.update(kwargs)
        return bridge.prebuild_fused_moe_ep(layer, **defaults)


@pytest.fixture(autouse=True)
def _armed():
    """Every test here runs as if the operator asked for the kernel."""
    with (
        patch.object(envs, "USE_MOE_FUSED_EP_KERNEL", True),
        patch.object(envs, "MOE_FUSED_EP_ENABLE_W4A8", True),
        patch.object(envs, "MOE_FUSED_EP_KERNEL_MIN_TOKENS", 1024),
        patch.object(envs, "MOE_FUSED_EP_V2_SHARDED_PLAN", False),
    ):
        yield


def test_arms_on_a_supported_layer():
    assert _prebuild(_layer()) == "op"


def test_native_replica_groups_reach_prebuilt_op():
    groups = ((0, 1),)
    seen = []
    assert (
        _prebuild(
            _layer(),
            replica_groups=groups,
            build_op=lambda *args, **kw: seen.append(kw) or "op",
        )
        == "op"
    )
    assert seen[0]["token_replica_groups"] == groups


@pytest.mark.parametrize("sharded_plan", [False, True])
@pytest.mark.parametrize(
    "scoring_fn,has_bias,scale",
    [
        ("softmax", False, 1.0),
        ("sigmoid", True, 2.5),
        ("sqrtsoftplus", True, 0.75),
    ],
)
def test_replica_groups_are_part_of_op_cache_and_kernel_call(
    monkeypatch, sharded_plan, scoring_fn, has_bias, scale
):
    from unittest.mock import Mock

    from vllm_torchtpu.kernels.fused_moe import v2

    monkeypatch.setattr(bridge, "_OPS", {})
    closures = []

    def build(name, fn, **kwargs):
        closures.append(fn)
        return Mock()

    # This branch builds the fused EP op with Torchtpu's native
    # jax_op; the local shim it used to go through is gone.
    monkeypatch.setattr(bridge, "jax_op", build)
    kernel = Mock(side_effect=lambda x, *args, **kwargs: x)
    monkeypatch.setattr(v2, "fused_ep_moe_v2", kernel)
    groups = ((0, 1),)
    args = (None, 2, True, "silu", None, sharded_plan)
    options = dict(
        scoring_fn=scoring_fn,
        has_score_bias=has_bias,
        routed_scaling_factor=scale,
        token_replica_groups=groups,
    )
    replicated = bridge._build_op(*args, **options)
    assert bridge._build_op(*args, **options) is replicated
    # Every independent routing setting and the TP membership separate caches.
    for changed in (
        dict(token_replica_groups=((0,), (1,))),
        dict(scoring_fn="sigmoid" if scoring_fn == "softmax" else "softmax"),
        dict(has_score_bias=not has_bias),
        dict(routed_scaling_factor=scale + 1.0),
    ):
        assert bridge._build_op(*args, **(options | changed)) is not replicated
    assert len(closures) == 5
    x = jnp.ones((8, 8), dtype=jnp.bfloat16)
    bias = jnp.arange(4, dtype=jnp.bfloat16)
    operands = (
        x,
        None,
        None,
        None,
        None,
        jnp.zeros((8, 4)),
        jnp.zeros((1, 1), dtype=jnp.int32),
    )
    if has_bias:
        operands += (bias,)
    assert closures[0](*operands) is x
    forwarded = kernel.call_args.kwargs
    assert forwarded["token_replica_groups"] == groups
    assert forwarded["scoring_fn"] == scoring_fn
    assert forwarded["routed_scaling_factor"] == scale
    assert forwarded["sharded_plan"] is sharded_plan
    if has_bias:
        np.testing.assert_array_equal(forwarded["score_bias"], bias)
        assert forwarded["score_bias"].dtype == jnp.float32
    else:
        assert "score_bias" not in forwarded


def test_sharded_plan_flag_reaches_the_built_op():
    seen = []
    with patch.object(envs, "MOE_FUSED_EP_V2_SHARDED_PLAN", True):
        assert (
            _prebuild(
                _layer(), build_op=lambda *args, **kwargs: seen.append(args) or "op"
            )
            == "op"
        )
    assert seen and seen[0][_SHARDED_PLAN_ARG] is True


def test_mesh_expert_order_is_closed_into_the_built_op():
    order = (1, 0)
    seen = []
    assert (
        _prebuild(
            _layer(),
            ep_order=order,
            build_op=lambda *args, **kwargs: seen.append(args) or "op",
        )
        == "op"
    )
    assert seen and seen[0][_MESH_ORDER_ARG] == order


def test_mesh_expert_order_is_none_when_the_mesh_is_rank_ordered():
    """The permutation exists only to undo a mesh ordered by device id.

    Since google-pytorch/torch_tpu#3522 `build_ep_mesh` orders by rank, so mesh
    index i holds EP rank i's experts and the op must be handed nothing.
    """
    seen = []
    assert (
        _prebuild(
            _layer(),
            ep_order=tuple(range(_STUB_EP)),
            build_op=lambda *args, **kwargs: seen.append(args) or "op",
        )
        == "op"
    )
    assert seen and seen[0][_MESH_ORDER_ARG] is None


def test_ep_rank_order_is_the_identity():
    """It no longer depends on how the group's ranks are arranged."""
    from vllm_torchtpu.distributed import ep_mesh

    group = SimpleNamespace(ranks=[3, 1, 2, 0])
    with patch.object(ep_mesh, "get_ep_group", return_value=group):
        assert ep_mesh.ep_rank_order() == (0, 1, 2, 3)


def test_ep_rank_order_is_none_without_a_group():
    from vllm_torchtpu.distributed import ep_mesh

    with patch.object(ep_mesh, "get_ep_group", return_value=None):
        assert ep_mesh.ep_rank_order() is None


def test_refused_without_the_env_flag():
    with patch.object(envs, "USE_MOE_FUSED_EP_KERNEL", False):
        assert _prebuild(_layer()) is None


def test_refused_when_experts_are_replicated():
    """vLLM builds an EP group for any MoE model, EP enabled or not.

    Without `use_ep` each rank holds the whole expert set, so the kernel would
    read its shard as one 1/ep block of a global set ep times too large.
    """
    layer = _layer()
    layer.moe_config.moe_parallel_config.use_ep = False
    assert _prebuild(layer) is None


def test_arms_under_prefill_context_parallelism():
    layer = _layer()
    layer.moe_config.moe_parallel_config.pcp_size = 4
    assert _prebuild(layer) == "op"


def test_pcp_threshold_counts_one_logical_scheduler_batch():
    """PCP partitions one batch; DP contributes independent batches."""
    cfg = SimpleNamespace(scheduler_config=SimpleNamespace(max_num_batched_tokens=4096))
    with patch("vllm.config.get_current_vllm_config", return_value=cfg):
        assert bridge._max_node_tokens(ep=8, pcp=8) == 4096
        assert bridge._max_node_tokens(ep=8, pcp=1) == 32768


def test_refused_without_an_ep_group():
    assert _prebuild(_layer(), has_mesh=False) is None


def test_refused_below_the_token_threshold():
    with patch.object(envs, "MOE_FUSED_EP_KERNEL_MIN_TOKENS", 1 << 20):
        assert _prebuild(_layer()) is None


def test_qwen_4096_bucket_is_not_refused_by_smem():
    """A 4K/rank DP8 bucket no longer scales the SMEM working set."""
    layer = _layer(experts=256)  # 512 global experts over the stub's ep=2
    assert _prebuild(layer, topk=10, node_tokens=32768) == "op"


def test_fixed_smem_working_set_is_still_checked():
    gather_bytes = token_gather_smem_bytes(bridge._TILE_M)
    assert gather_bytes == 2048
    needed = bridge._SMEM_OVERHEAD_BYTES + gather_bytes
    assert _prebuild(_layer(), smem_bytes=needed) == "op"
    assert _prebuild(_layer(), smem_bytes=needed - 1) is None


@pytest.mark.parametrize(
    "weights",
    [
        dict(
            w13_weight=torch.zeros(4, 8, 32, dtype=torch.bfloat16),
            w2_weight=torch.zeros(4, 16, 8, dtype=torch.bfloat16),
        ),
        dict(w2_weight=torch.zeros(4, 999, 8, dtype=torch.float8_e4m3fn)),
        dict(w13_weight_scale_inv=torch.ones(4, 3, 1, 32)),
        dict(w2_weight_scale_inv=torch.ones(4, 3, 1, 8)),
    ],
)
def test_refused_on_an_unservable_weight_layout(weights):
    assert _prebuild(_layer(**weights)) is None


def test_refused_when_the_expert_blocks_are_not_equal():
    """The kernel reads an expert id as `mesh_index * (e_total // ep) + j`, so
    an uneven `determine_expert_map` split -- or EPLB -- would address the
    wrong shard for every id past the first uneven boundary."""
    assert _prebuild(_layer(global_num_experts=9)) is None
    assert _prebuild(_layer(global_num_experts=4 * _STUB_EP)) == "op"


def test_refused_on_a_non_silu_activation():
    assert _prebuild(_layer(), activation="gelu") is None


def test_refused_when_the_layer_carries_expert_biases():
    """The kernel takes biases; this bridge does not pass them. Dropping one
    is silent -- the output is wrong by the bias term on every routed token."""
    assert _prebuild(_layer(w13_bias=torch.zeros(4, 32))) is None
    assert _prebuild(_layer(w2_bias=torch.zeros(4, 8))) is None


@pytest.mark.parametrize(
    "routing",
    [
        dict(custom_routing_function=lambda **_: None),
        dict(use_grouped_topk=True, num_expert_group=8, topk_group=2),
        dict(hash_indices_table=torch.zeros(8, dtype=torch.int32)),
    ],
)
def test_refused_on_routing_the_kernel_does_not_implement(routing):
    """The fused path never calls `moe_routing.route`: the kernel selects
    top-k itself. Anything it cannot reproduce routes tokens to a different
    set of experts, so it is refused rather than run."""
    assert _prebuild(_layer(**routing)) is None


def test_refused_while_the_routing_simulator_is_on():
    from vllm_torchtpu.layers.adapter import moe_routing

    with patch.object(moe_routing, "_SIMULATION_STRATEGY", object()):
        assert _prebuild(_layer()) is None


def test_arming_is_per_layer_not_per_process():
    """One armed layer must not answer for a layer that was refused."""
    armed = SimpleNamespace()
    refused = SimpleNamespace()
    setattr(armed, bridge.FUSED_MOE_EP_OP_ATTR, _prebuild(_layer()))
    setattr(
        refused,
        bridge.FUSED_MOE_EP_OP_ATTR,
        _prebuild(_layer(w2_bias=torch.zeros(4, 8))),
    )

    assert bridge.fused_moe_ep_supported(armed)
    assert not bridge.fused_moe_ep_supported(refused)
    assert not bridge.fused_moe_ep_supported(SimpleNamespace())
    assert not bridge.fused_moe_ep_supported(None)


@pytest.mark.timeout(10)
def test_squeeze_channel_scale_terminates_on_a_non_singleton_axis():
    """The hot-path squeeze must not be able to spin: a raise here reaches the
    operator as `Unsupported: Observed exception` with the message discarded,
    because the backbone compiles with fullgraph=True.

    Timed out rather than left to the step timeout: without the guard this
    loops forever, and an assertion alone would never be reached.
    """
    scale = torch.ones(4, 3, 1, 256)
    assert bridge._squeeze_channel_scale_checked(scale).shape == scale.shape


def test_selected_expert_ids_move_each_rank_block_to_its_mesh_index():
    """Relabel only selected IDs, not the full router-logit tensor."""
    from vllm_torchtpu.kernels.fused_moe.v2.layer import (
        _relabel_expert_ids_to_mesh_order,
    )

    ep, per_shard = 4, 2
    order = (0, 2, 3, 1)
    selected = jnp.arange(ep * per_shard, dtype=jnp.int32).reshape(2, 4)
    got = np.asarray(
        _relabel_expert_ids_to_mesh_order(
            selected, g_local=per_shard, mesh_ep_ranks=order
        )
    )
    mesh_index_of_rank = {ep_rank: i for i, ep_rank in enumerate(order)}
    want = np.asarray(
        [
            [
                mesh_index_of_rank[int(e) // per_shard] * per_shard + int(e) % per_shard
                for e in row
            ]
            for row in np.asarray(selected)
        ],
        np.int32,
    )
    np.testing.assert_array_equal(got, want)


def test_forward_passes_router_logits_without_a_full_expert_gather():
    """The Torch graph must hand the original logits straight to the op."""
    seen = []
    owner = SimpleNamespace()

    def op(*args):
        seen.append(args)
        return args[0]

    setattr(owner, bridge.FUSED_MOE_EP_OP_ATTR, op)
    hidden = torch.zeros(1, 8)
    weights = torch.empty(0)
    scales = torch.ones(1, 1)
    logits = torch.zeros(1, 8)
    assert (
        bridge.fused_moe_ep(owner, hidden, weights, weights, scales, scales, logits)
        is hidden
    )
    assert seen[0][5] is logits


@pytest.mark.parametrize(
    "order,expected",
    [
        ((0, 1, 2, 3), None),
        ((0, 2, 3, 1), (0, 2, 3, 1)),
    ],
)
def test_mesh_expert_order(order, expected):
    with patch.object(bridge, "ep_rank_order", return_value=order):
        assert bridge._mesh_expert_order(len(order)) == expected


def test_ep_rank_order_does_not_depend_on_where_the_devices_sit():
    """It used to undo a mesh ordered by device id.

    google-pytorch/torch_tpu#3522 binds partition p to rank p and
    `build_ep_mesh` orders by rank to match, so mesh index i holds EP rank i's
    experts whatever the chips underneath are doing.
    """
    from vllm_torchtpu.distributed import ep_mesh

    group = SimpleNamespace(ranks=list(range(8)), world_size=8)
    orders = []
    for device_ids in ((0, 1, 4, 5, 6, 7, 2, 3), (0, 1, 2, 3, 4, 5, 6, 7)):
        with (
            patch.object(ep_mesh, "get_ep_group", return_value=group),
            patch.object(ep_mesh, "ep_device_ids", return_value=device_ids),
        ):
            orders.append(ep_mesh.ep_rank_order())

    assert orders[0] == orders[1] == tuple(range(8))


def test_supports_internal_mk_tracks_both_owners():
    """`supports_internal_mk` claims vLLM's dispatch/combine. Either owner --
    chunk pipelining or the fused kernel -- has to claim it alone, and the
    fused half must follow what prebuild ARMED, not what the operator asked
    for: on a refusal vLLM's collectives have to stay."""
    from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8MoEMethodTPU

    prop = VllmFp8MoEMethodTPU.supports_internal_mk
    armed = SimpleNamespace()
    setattr(armed, bridge.FUSED_MOE_EP_OP_ATTR, "op")

    with patch(
        "vllm_torchtpu.layers.adapter.quantization.fp8."
        "enable_pipelined_collective_and_compute",
        return_value=False,
    ):
        assert prop.fget(SimpleNamespace()) is False
        assert prop.fget(armed) is True

    with patch(
        "vllm_torchtpu.layers.adapter.quantization.fp8."
        "enable_pipelined_collective_and_compute",
        return_value=True,
    ):
        assert prop.fget(SimpleNamespace()) is True


def test_env_flag_alone_does_not_claim_the_collectives():
    """The refusals only hold if the request does not claim ownership."""
    from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8MoEMethodTPU

    prop = VllmFp8MoEMethodTPU.supports_internal_mk
    with (
        patch.object(envs, "USE_MOE_FUSED_EP_KERNEL", True),
        patch(
            "vllm_torchtpu.layers.adapter.quantization.fp8."
            "enable_pipelined_collective_and_compute",
            return_value=False,
        ),
    ):
        assert prop.fget(SimpleNamespace()) is False


class TestFusedOutputIsReduced:
    """`VllmMoERunner._fused_output_is_reduced` overrides an upstream answer.

    It is the guard that stops vLLM all-reducing an output the kernel already
    combined, so it has to be right about three things: it stays out of runs
    that do not use the kernel, it defers to upstream under
    `skip_final_all_reduce`, and it answers per layer.
    """

    def _answer(self, *, armed, skip_final_all_reduce=False):
        # `moe_kernel=None` is what the TPU fp8 method actually has, and it
        # is what makes upstream's own getter return False -- so a True here
        # can only have come from the override.
        quant_method = SimpleNamespace(moe_kernel=None)
        if armed:
            setattr(quant_method, bridge.FUSED_MOE_EP_OP_ATTR, "op")
        runner = VllmMoERunner.__new__(VllmMoERunner)
        torch.nn.Module.__init__(runner)
        runner.routed_experts = SimpleNamespace(quant_method=quant_method)
        runner.moe_config = SimpleNamespace(skip_final_all_reduce=skip_final_all_reduce)
        return runner._fused_output_is_reduced

    def test_defers_to_upstream_without_the_env_flag(self):
        with patch.object(envs, "USE_MOE_FUSED_EP_KERNEL", False):
            assert self._answer(armed=True) is False

    def test_reports_reduced_only_for_an_armed_layer(self):
        with patch.object(envs, "USE_MOE_FUSED_EP_KERNEL", True):
            assert self._answer(armed=True) is True
            assert self._answer(armed=False) is False

    def test_defers_to_upstream_under_skip_final_all_reduce(self):
        """The upstream assert requires an un-reduced fused output there."""
        with patch.object(envs, "USE_MOE_FUSED_EP_KERNEL", True):
            assert self._answer(armed=True, skip_final_all_reduce=True) is False


def _fp4_layer(block=512, hidden=512, inter=512):
    layer = _layer(experts=1, hidden=hidden, inter=inter)
    layer.w13_weight = torch.empty((1, hidden, inter), dtype=torch.float4_e2m1fn_x2)
    layer.w2_weight = torch.empty((1, inter, hidden // 2), dtype=torch.float4_e2m1fn_x2)
    layer.w13_weight_scale = torch.ones(1, hidden // block, 1, 2 * inter)
    layer.w2_weight_scale = torch.ones(1, inter // block, 1, hidden)
    del layer.w13_weight_scale_inv, layer.w2_weight_scale_inv
    return layer


@pytest.mark.parametrize("setting,enabled", [(None, False), ("0", False), ("1", True)])
def test_nvfp4_requires_explicit_w4a8_opt_in(monkeypatch, setting, enabled):
    name = "MOE_FUSED_EP_ENABLE_W4A8"
    if setting is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, setting)
    value = envs.environment_variables[name]()
    assert value is enabled
    monkeypatch.setitem(vars(envs), name, value)
    assert _prebuild(_fp4_layer(), weight_format="fp4", rhs_qb=512) == (
        "op" if enabled else None
    )
    # The new opt-in applies only to FP4; FP8 fused EP retains its behavior.
    assert _prebuild(_layer()) == "op"


@pytest.mark.parametrize("block", [64, 128, 256, 512, 1024])
def test_nvfp4_aligned_block_arms_and_passes_format(block):
    seen = []
    assert (
        _prebuild(
            _fp4_layer(block, hidden=1024, inter=1024),
            weight_format="fp4",
            rhs_qb=block,
            build_op=lambda *args, **kwargs: seen.append(args) or "op",
        )
        == "op"
    )
    assert seen[0][_WEIGHT_FORMAT_ARG : _WEIGHT_FORMAT_ARG + 2] == ("fp4", block)


@pytest.mark.parametrize("block", [None, 0, -64, 16, 32, 96, 192, 1024])
def test_nvfp4_refuses_invalid_blocks(block):
    assert _prebuild(_fp4_layer(), weight_format="fp4", rhs_qb=block) is None


@pytest.mark.parametrize("hidden,inter", [(768, 1024), (1024, 768)])
def test_nvfp4_block_must_divide_both_contractions(hidden, inter):
    assert (
        _prebuild(
            _fp4_layer(hidden=hidden, inter=inter), weight_format="fp4", rhs_qb=512
        )
        is None
    )


@pytest.mark.parametrize("block", [64, 256, 512])
@pytest.mark.parametrize("fault", ["scale", "dtype", "routing", "bias"])
def test_nvfp4_refuses_invalid_contract(fault, block):
    layer = _fp4_layer(block)
    if fault == "scale":
        layer.w2_weight_scale = torch.ones(1, 32, 1, 512)
    elif fault == "dtype":
        layer.w2_weight = torch.empty((1, 512, 512), dtype=torch.float8_e4m3fn)
    elif fault == "routing":
        layer.hash_indices_table = torch.zeros(8, dtype=torch.int32)
    else:
        layer.w2_bias = torch.zeros(1, 512)
    assert _prebuild(layer, weight_format="fp4", rhs_qb=block) is None


def test_nvfp4_forward_preserves_single_block_scale_axis():
    layer = _fp4_layer()
    seen = []
    owner = SimpleNamespace()
    setattr(
        owner, bridge.FUSED_MOE_EP_OP_ATTR, lambda *args: seen.append(args) or args[0]
    )
    s1 = layer.w13_weight_scale.squeeze(2)
    s2 = layer.w2_weight_scale.squeeze(2)
    x = torch.ones(2, 512)
    assert (
        bridge.fused_moe_ep(
            owner, x, layer.w13_weight, layer.w2_weight, s1, s2, torch.ones(2, 2)
        )
        is x
    )
    assert seen[0][3] is s1 and seen[0][4] is s2
    assert seen[0][3].shape == (1, 1, 1024)


@pytest.mark.parametrize(
    "armed,pipelined", [(False, False), (True, False), (False, True), (True, True)]
)
def test_nvfp4_communication_ownership(armed, pipelined):
    from vllm_torchtpu.layers.adapter.quantization import nvfp4

    method = object.__new__(nvfp4.VllmNvfp4MoEMethod)
    setattr(method, bridge.FUSED_MOE_EP_OP_ATTR, "op" if armed else None)
    with patch.object(
        nvfp4, "enable_pipelined_collective_and_compute", return_value=pipelined
    ):
        assert method.supports_internal_mk == (armed or pipelined)


def _nvfp4_checkpoint_layer(hidden=512, inter=512, use_ep=True):
    layer = torch.nn.Module()
    for name, shape, dtype in (
        ("w13_weight", (1, 2 * inter, hidden // 2), torch.uint8),
        ("w2_weight", (1, hidden, inter // 2), torch.uint8),
        ("w13_weight_scale", (1, 2 * inter, hidden // 16), torch.float8_e4m3fn),
        ("w2_weight_scale", (1, hidden, inter // 16), torch.float8_e4m3fn),
        ("w13_weight_scale_2", (1, 2), torch.float32),
        ("w2_weight_scale_2", (1,), torch.float32),
    ):
        layer.register_parameter(
            name,
            torch.nn.Parameter(torch.ones(shape, dtype=dtype), requires_grad=False),
        )
    layer.w13_weight_scale_2.data.copy_(torch.tensor([[2.0, 3.0]]))
    layer.w2_weight_scale_2.data.fill_(4.0)
    layer.activation = "silu"
    layer.renormalize = True
    # RoutedExperts.__init__ always sets these, and the test stubs it out.
    layer.custom_routing_function = None
    layer.scoring_func = "softmax"
    layer.e_score_correction_bias = None
    layer.use_grouped_topk = False
    layer.num_expert_group = None
    layer.topk_group = None
    layer.routed_scaling_factor = 1.0
    layer.global_num_experts = _STUB_EP
    layer.moe_config = SimpleNamespace(
        experts_per_token=2,
        moe_parallel_config=SimpleNamespace(
            use_ep=use_ep, pcp_size=1, is_sequence_parallel=False
        ),
    )
    return layer


@pytest.mark.parametrize("block", [None, 64, 128, 256, 512])
@pytest.mark.parametrize("execution", ["fused", "gmm", "pipelined"])
def test_nvfp4_load_prepares_scales_and_dispatches_only_when_armed(
    monkeypatch, execution, block
):
    from vllm_torchtpu.layers.adapter.quantization import nvfp4

    admitted = execution == "fused"
    effective_block = 64 if block is None else block
    layer = _nvfp4_checkpoint_layer()
    method = object.__new__(nvfp4.VllmNvfp4MoEMethod)
    method.moe = SimpleNamespace(has_bias=False, is_act_and_mul=True)
    method.group_size = 16
    seen = []
    gmm_options = []

    def requant(w, scales, block):
        seen.append((scales.clone(), block))
        e, n, half_k = w.shape
        return (
            torch.empty((e, half_k * 2, n // 2), dtype=torch.float4_e2m1fn_x2),
            torch.ones(e, half_k * 2 // block, 1, n),
        )

    def op(*args):
        seen.append(args)
        return args[0]

    monkeypatch.setattr(nvfp4, "RoutedExperts", torch.nn.Module)
    monkeypatch.setattr(nvfp4, "requant_load_kmajor_fp4", requant)
    monkeypatch.setattr(
        nvfp4,
        "load_kmajor_fp4",
        lambda w: torch.empty(
            (w.shape[0], w.shape[2] * 2, w.shape[1] // 2), dtype=torch.float4_e2m1fn_x2
        ),
    )
    monkeypatch.setattr(
        nvfp4, "prebuild_fused_moe_kernel", lambda **kw: gmm_options.append(kw)
    )
    monkeypatch.setattr(
        nvfp4.moe_routing, "register_experts_start_buffer", lambda *a, **kw: None
    )
    monkeypatch.setattr(
        nvfp4.moe_routing, "validate_linear_ep_placement", lambda *a: None
    )

    def prebuild(candidate, **kwargs):
        assert candidate.w13_weight.dtype == torch.uint8
        assert seen == []  # Admission must precede requantization.
        assert all(w.device.type == "meta" for w in kwargs["weights"])
        assert kwargs["weight_format"] == "fp4"
        assert kwargs["rhs_qb"] == effective_block
        return op if admitted else None

    monkeypatch.setattr(bridge, "prebuild_fused_moe_ep", prebuild)
    monkeypatch.setitem(vars(envs), "MOE_REQUANTIZE_BLOCK_SIZE", block)
    method.process_weights_after_loading(layer)
    # Requantization must not enable FP8 activations in the GMM fallback,
    # even when the layer is also admitted to fused EP.
    assert len(gmm_options) == 1
    assert not gmm_options[0].get("quantize_fp4_lhs", False)
    if admitted or block is not None:
        assert seen[0][1] == seen[1][1] == effective_block
        torch.testing.assert_close(seen[0][0][:, :512], torch.full((1, 512, 32), 2.0))
        torch.testing.assert_close(seen[0][0][:, 512:], torch.full((1, 512, 32), 3.0))
        torch.testing.assert_close(seen[1][0], torch.full((1, 512, 32), 4.0))
    else:
        assert seen == []
        assert layer.w13_weight_scale.shape == (1, 32, 1, 1024)
        assert layer.w2_weight_scale.shape == (1, 32, 1, 512)
    assert bridge.fused_moe_ep_supported(method) == admitted
    if admitted:
        x = torch.ones(2, 512)
        assert method.apply_monolithic(layer, x, torch.ones(2, 2)) is x
        assert seen[-1][3].shape == (1, 512 // effective_block, 1024)
        assert seen[-1][4].shape == (1, 512 // effective_block, 512)
    else:
        assert not hasattr(layer, "_tpu_fused_w13_scale")
        assert layer.w13_weight_scale.ndim == 4
        layer._experts_start = torch.zeros((), dtype=torch.int32)
        fallback_calls = []

        def fallback(path, **kwargs):
            fallback_calls.append((path, kwargs))
            return kwargs["hidden_states"]

        monkeypatch.setattr(nvfp4, "fused_moe_gmm", lambda **kw: fallback("gmm", **kw))
        monkeypatch.setattr(
            nvfp4, "pipelined_fused_moe_gmm", lambda **kw: fallback("pipelined", **kw)
        )
        monkeypatch.setattr(
            nvfp4,
            "enable_pipelined_collective_and_compute",
            lambda: execution == "pipelined",
        )
        monkeypatch.setattr(
            nvfp4.moe_routing,
            "route",
            lambda *args: (
                torch.ones(2, 2, dtype=torch.bfloat16),
                torch.zeros(2, 2, dtype=torch.int32),
            ),
        )
        x = torch.ones(2, 512, dtype=torch.bfloat16)
        assert method.apply_monolithic(layer, x, torch.ones(2, 2)) is x
        assert len(fallback_calls) == 1
        path, kwargs = fallback_calls[0]
        assert path == execution
        assert kwargs["hidden_states"].dtype == torch.bfloat16
        assert kwargs["w1"].dtype == torch.float4_e2m1fn_x2
        assert kwargs["w2"].dtype == torch.float4_e2m1fn_x2
        assert not kwargs.get("quantize_fp4_lhs", False)


@pytest.mark.parametrize("w4a8_enabled", [False, True])
@pytest.mark.parametrize(
    "fused_enabled,use_ep,configured_block,hidden,inter,expected_block,armed",
    [
        (True, True, None, 512, 512, 64, True),
        (True, True, None, 512, 528, 64, True),  # Pad intermediate to 576.
        (False, True, None, 512, 512, 16, False),
        (True, False, None, 512, 512, 16, False),
        (True, True, None, 528, 512, 16, False),  # Hidden cannot be padded.
        (True, True, 0, 512, 512, 16, False),  # Explicit values win.
        (True, True, 16, 512, 512, 16, False),
        (True, True, 128, 512, 512, 128, True),
        (False, True, 128, 512, 512, 128, False),
    ],
)
def test_nvfp4_default_block_and_explicit_override(
    monkeypatch,
    fused_enabled,
    use_ep,
    configured_block,
    hidden,
    inter,
    expected_block,
    armed,
    w4a8_enabled,
):
    from vllm_torchtpu.layers.adapter.quantization import nvfp4

    if not w4a8_enabled:
        expected_block = configured_block or 16
        armed = False
    layer = _nvfp4_checkpoint_layer(hidden, inter, use_ep)
    method = object.__new__(nvfp4.VllmNvfp4MoEMethod)
    method.moe = SimpleNamespace(has_bias=False, is_act_and_mul=True)
    method.group_size = 16
    requant_blocks = []
    prebuild_calls = []

    def load(w):
        e, n, half_k = w.shape
        return torch.empty((e, half_k * 2, n // 2), dtype=torch.float4_e2m1fn_x2)

    def requant(w, scales, block):
        requant_blocks.append(block)
        e, n, half_k = w.shape
        return load(w), torch.ones(e, half_k * 2 // block, 1, n)

    # Exercise real bridge admission with only distributed/op building stubbed.
    original_prebuild = bridge.prebuild_fused_moe_ep

    def prebuild(layer, **kwargs):
        assert layer.w13_weight.dtype == torch.uint8
        assert requant_blocks == []
        prebuild_calls.append(kwargs["rhs_qb"])
        with patch.object(bridge, "prebuild_fused_moe_ep", original_prebuild):
            return _prebuild(layer, **kwargs)

    monkeypatch.setitem(vars(envs), "USE_MOE_FUSED_EP_KERNEL", fused_enabled)
    monkeypatch.setitem(vars(envs), "MOE_FUSED_EP_ENABLE_W4A8", w4a8_enabled)
    monkeypatch.setitem(vars(envs), "MOE_REQUANTIZE_BLOCK_SIZE", configured_block)
    monkeypatch.setattr(nvfp4, "RoutedExperts", torch.nn.Module)
    monkeypatch.setattr(nvfp4, "load_kmajor_fp4", load)
    monkeypatch.setattr(nvfp4, "requant_load_kmajor_fp4", requant)
    monkeypatch.setattr(nvfp4, "prebuild_fused_moe_kernel", lambda **kw: None)
    monkeypatch.setattr(
        nvfp4.moe_routing, "register_experts_start_buffer", lambda *a, **kw: None
    )
    monkeypatch.setattr(
        nvfp4.moe_routing, "validate_linear_ep_placement", lambda *a: None
    )
    monkeypatch.setattr(bridge, "prebuild_fused_moe_ep", prebuild)
    method.process_weights_after_loading(layer)

    padded_inter = (inter + expected_block - 1) // expected_block * expected_block
    assert layer.w13_weight_scale.shape == (
        1,
        hidden // expected_block,
        1,
        2 * padded_inter,
    )
    assert layer.w2_weight_scale.shape == (1, padded_inter // expected_block, 1, hidden)
    assert bridge.fused_moe_ep_supported(method) == armed
    if (
        w4a8_enabled
        and fused_enabled
        and use_ep
        and (configured_block is None or configured_block > 0)
        and hidden % (configured_block or 64) == 0
    ):
        assert prebuild_calls == [configured_block or 64]
    else:
        assert prebuild_calls == []
    if configured_block or armed:
        if inter % expected_block == 0:
            assert requant_blocks == [expected_block, expected_block]
    else:
        assert requant_blocks == []


@pytest.mark.parametrize("configured_block", [None, 128])
@pytest.mark.parametrize(
    "refusal",
    [
        "mesh",
        "tokens",
        "smem",
        "routing",
        "experts",
        "activation",
        "simulation",
        "prepared_scales",
    ],
)
def test_nvfp4_admission_and_prepared_weight_validation(
    monkeypatch, refusal, configured_block
):
    from vllm_torchtpu.layers.adapter.quantization import nvfp4

    layer = _nvfp4_checkpoint_layer()
    originals = (layer.w13_weight, layer.w2_weight)
    original_values = tuple(w.clone() for w in originals)
    method = object.__new__(nvfp4.VllmNvfp4MoEMethod)
    method.moe = SimpleNamespace(has_bias=False, is_act_and_mul=True)
    method.group_size = 16
    admission = {}
    if refusal == "mesh":
        admission["has_mesh"] = False
    elif refusal == "tokens":
        admission["node_tokens"] = 1
    elif refusal == "smem":
        admission["smem_bytes"] = 1
    elif refusal == "routing":
        layer.hash_indices_table = torch.zeros(8, dtype=torch.int32)
    elif refusal == "experts":
        layer.global_num_experts = 3
    elif refusal == "activation":
        layer.activation = "gelu"
    elif refusal == "simulation":
        monkeypatch.setattr(nvfp4.moe_routing, "_SIMULATION_STRATEGY", object())

    loads = []
    requants = []
    events = []

    def load(w):
        loads.append(w.clone())
        e, n, half_k = w.shape
        return torch.empty((e, 2 * half_k, n // 2), dtype=torch.float4_e2m1fn_x2)

    def requant(w, scales, block):
        events.append("requant")
        requants.append(block)
        # No candidate may replace the checkpoint tensors before validation.
        assert layer.w13_weight is originals[0]
        assert layer.w2_weight is originals[1]
        e, n, half_k = w.shape
        weight = torch.empty((e, 2 * half_k, n // 2), dtype=torch.float4_e2m1fn_x2)
        scale = torch.ones(e, 2 * half_k // block, 1, n)
        if refusal == "prepared_scales":
            scale = scale[..., :-1]  # Force final validation to refuse.
        return weight, scale

    original_prebuild = bridge.prebuild_fused_moe_ep

    def prebuild(candidate, **kwargs):
        events.append("admission")
        assert requants == [] and loads == []
        assert candidate.w13_weight is originals[0]
        assert candidate.w2_weight is originals[1]
        with patch.object(bridge, "prebuild_fused_moe_ep", original_prebuild):
            return _prebuild(candidate, **admission, **kwargs)

    monkeypatch.setitem(vars(envs), "MOE_REQUANTIZE_BLOCK_SIZE", configured_block)
    monkeypatch.setattr(nvfp4, "RoutedExperts", torch.nn.Module)
    monkeypatch.setattr(nvfp4, "load_kmajor_fp4", load)
    monkeypatch.setattr(nvfp4, "requant_load_kmajor_fp4", requant)
    monkeypatch.setattr(nvfp4, "prebuild_fused_moe_kernel", lambda **kw: None)
    monkeypatch.setattr(
        nvfp4.moe_routing, "register_experts_start_buffer", lambda *a, **kw: None
    )
    monkeypatch.setattr(
        nvfp4.moe_routing, "validate_linear_ep_placement", lambda *a: None
    )
    monkeypatch.setattr(bridge, "prebuild_fused_moe_ep", prebuild)
    if refusal == "prepared_scales":
        with pytest.raises(
            AssertionError,
            match="prepared weights violate the admitted layout: w1_scale",
        ):
            method.process_weights_after_loading(layer)
        assert events == ["admission", "requant", "requant"]
        assert requants == [configured_block or 64] * 2
        assert loads == []  # No second preparation or GMM fallback.
        assert layer.w13_weight is originals[0]
        assert layer.w2_weight is originals[1]
        for original, value in zip(originals, original_values):
            torch.testing.assert_close(original, value)
        assert not bridge.fused_moe_ep_supported(method)
        return
    method.process_weights_after_loading(layer)

    assert events[0] == "admission"
    assert not bridge.fused_moe_ep_supported(method)
    assert not hasattr(layer, "_tpu_fused_w13_scale")
    expected_block = configured_block or 16
    assert layer.w13_weight_scale.shape == (1, 512 // expected_block, 1, 1024)
    assert layer.w2_weight_scale.shape == (1, 512 // expected_block, 1, 512)
    expected_requants = [configured_block] * 2 if configured_block else []
    assert requants == expected_requants
    for original, value in zip(originals, original_values):
        torch.testing.assert_close(original, value)
    if configured_block is None:
        assert len(loads) == 2
        for loaded, original in zip(loads, original_values):
            torch.testing.assert_close(loaded, original)
        torch.testing.assert_close(
            layer.w13_weight_scale[..., :512], torch.full((1, 32, 1, 512), 2.0)
        )
        torch.testing.assert_close(
            layer.w13_weight_scale[..., 512:], torch.full((1, 32, 1, 512), 3.0)
        )
        torch.testing.assert_close(
            layer.w2_weight_scale, torch.full((1, 32, 1, 512), 4.0)
        )


@pytest.mark.parametrize(
    "field",
    [
        "custom_routing_function",
        "scoring_func",
        "e_score_correction_bias",
        "use_grouped_topk",
        "routed_scaling_factor",
    ],
)
def test_missing_routing_field_cannot_arm_fused_ep(field):
    layer = _layer()
    delattr(layer, field)
    with pytest.raises(AttributeError, match=field):
        _prebuild(layer)


def test_pcp_size_reads_the_layer_parallel_config():
    layer = _layer()
    assert bridge._pcp_size(layer) == 1
    layer.moe_config.moe_parallel_config.pcp_size = 4
    assert bridge._pcp_size(layer) == 4


def test_explicit_policy_ignores_legacy_enable_and_token_threshold():
    observed = []

    def build(*args, **kwargs):
        observed.append(args[_SHARDED_PLAN_ARG])
        return "op"

    with patch.object(envs, "USE_MOE_FUSED_EP_KERNEL", False):
        assert (
            _prebuild(
                _layer(),
                node_tokens=1,
                build_op=build,
                policy=bridge.FusedEPPolicy.REQUIRED,
            )
            == "op"
        )
    assert observed == [True]


def test_explicit_policy_keeps_hardware_and_placement_checks():
    assert (
        _prebuild(_layer(), smem_bytes=0, policy=bridge.FusedEPPolicy.REQUIRED) is None
    )
    assert (
        _prebuild(_layer(global_num_experts=9), policy=bridge.FusedEPPolicy.REQUIRED)
        is None
    )


@pytest.mark.parametrize("required", [False, True])
def test_mxfp4_explicit_backend_never_silently_changes_to_gmm(required, monkeypatch):
    from vllm_torchtpu.layers.adapter.quantization.mxfp4 import (
        VllmDeepseekV4Mxfp4MoEMethod,
    )

    # The subject is the REQUIRED policy's error; the in-op shared expert
    # (on by default on this measurement branch) adds its own prebuild step.
    monkeypatch.setitem(vars(envs), "MOE_FUSED_EP_PUSH_SHARED_EXPERT", False)

    method = object.__new__(VllmDeepseekV4Mxfp4MoEMethod)
    method.fused_ep = required
    layer = _layer(renormalize=True)
    w13 = torch.empty((4, 512, 1024), device="meta")
    w2 = torch.empty((4, 512, 512), device="meta")
    with patch.object(bridge, "prebuild_fused_moe_ep", return_value=None) as build:
        if required:
            with pytest.raises(ValueError, match="unsupported for this layer"):
                method._prebuild_w4a8(layer, "silu", w13, w2, 512)
            assert build.call_args.kwargs["policy"] == bridge.FusedEPPolicy.REQUIRED
        else:
            assert method._prebuild_w4a8(layer, "silu", w13, w2, 512) is None
            build.assert_not_called()


# ---------------------------------------------------------------------------
# Static expert layout: a placed layer holds `slots` experts per shard and
# keeps `global_num_experts` logical; the slot table rides as one more
# replicated operand of the op.


def _placed_layer(slots=5, experts_logical=8, **overrides):
    """A layer `expert_placement.apply_to_layer` placed: `slots` local slots
    over `_STUB_EP` shards of `experts_logical` logical experts."""
    layer = _layer(experts=slots, global_num_experts=experts_logical, **overrides)
    table = torch.full((experts_logical, 2), -1, dtype=torch.int32)
    table[:, 0] = torch.arange(experts_logical)
    table[0, 1] = experts_logical  # expert 0 twice: slots 0 and the spare
    table[1, 1] = experts_logical + slots  # expert 1 twice: the other spare
    layer._tpu_expert_slot = table
    return layer


def test_a_placed_layer_arms_with_more_slots_than_the_linear_split():
    calls = []

    def build_op(*args, **kwargs):
        calls.append((args, kwargs))
        return "op"

    with patch.object(bridge.expert_placement, "physical_experts", return_value=10):
        assert _prebuild(_placed_layer(), build_op=build_op) == "op"
    assert calls[0][1]["has_expert_slot"] is True


def test_an_unplaced_layer_does_not_declare_the_slot_operand():
    calls = []

    def build_op(*args, **kwargs):
        calls.append((args, kwargs))
        return "op"

    assert _prebuild(_layer(), build_op=build_op) == "op"
    assert calls[0][1]["has_expert_slot"] is False


@pytest.mark.parametrize("physical", [8, 12])
def test_a_placed_layer_whose_slots_do_not_match_its_layout_is_refused(physical):
    with patch.object(
        bridge.expert_placement, "physical_experts", return_value=physical
    ):
        assert _prebuild(_placed_layer()) is None


def test_a_slot_table_for_another_expert_count_is_refused():
    layer = _placed_layer()
    layer._tpu_expert_slot = torch.zeros((9, 2), dtype=torch.int32)
    with patch.object(bridge.expert_placement, "physical_experts", return_value=10):
        assert _prebuild(layer) is None


def test_op_key_tells_placed_and_unplaced_closures_apart():
    with (
        patch.object(bridge, "jax_op") as jax_op,
        patch.dict(bridge._OPS, {}, clear=True),
    ):
        jax_op.side_effect = lambda *a, **k: MagicMock(register_fake=lambda f: None)
        common = (
            "mesh",
            2,
            True,
            "silu",
            None,
            False,
            "fp8",
            None,
            "softmax",
            False,
            1.0,
            False,
        )
        with patch(
            "vllm_torchtpu.compilation.moe_preprocessing.prepare_moe_preprocessing",
            return_value=None,
        ):
            a = bridge._build_op(*common, has_expert_slot=False)
            b = bridge._build_op(*common, has_expert_slot=True)
            again = bridge._build_op(*common, has_expert_slot=True)
    assert a is not b and b is again
    # The placed closure declares one more replicated operand.
    specs = [c.kwargs["input_partition_specs"] for c in jax_op.call_args_list]
    assert len(specs[0]) == 7 and len(specs[1]) == 8
    assert specs[1][-1] == bridge.PartitionSpec()
    names = [c.args[1].__name__ for c in jax_op.call_args_list]
    assert names == ["moe", "moe_with_expert_slot"]


def test_forward_passes_the_slot_table_after_the_routing_operands():
    op = MagicMock(return_value="out")
    owner = SimpleNamespace(**{bridge.FUSED_MOE_EP_OP_ATTR: op})
    w1 = torch.zeros(2, 4, 8, dtype=torch.float8_e4m3fn)
    w2 = torch.zeros(2, 4, 4, dtype=torch.float8_e4m3fn)
    s1 = torch.ones(2, 1, 1, 8)
    s2 = torch.ones(2, 1, 1, 4)
    x = torch.zeros(3, 4)
    logits = torch.zeros(3, 4)
    bias = torch.zeros(4)
    table = torch.zeros(4, 2, dtype=torch.int32)
    with patch.object(bridge, "_RANK_BUFFER", "rank"):
        bridge.fused_moe_ep(owner, x, w1, w2, s1, s2, logits, bias, None, table)
    args = op.call_args.args
    assert args[-3] == "rank" and args[-2] is bias and args[-1] is table


# ---------------------------------------------------------------------------
# Routed-row accumulator (layers/adapter/expert_load.py): one more replicated,
# donated operand and a second output.


def test_op_with_the_load_accumulator_donates_it_and_returns_two_outputs():
    with (
        patch.object(bridge, "jax_op") as jax_op,
        patch.dict(bridge._OPS, {}, clear=True),
    ):
        jax_op.side_effect = lambda *a, **k: MagicMock(register_fake=lambda f: None)
        common = (
            "mesh",
            2,
            True,
            "silu",
            None,
            False,
            "fp8",
            None,
            "softmax",
            True,
            1.0,
            False,
        )
        with patch(
            "vllm_torchtpu.compilation.moe_preprocessing.prepare_moe_preprocessing",
            return_value=None,
        ):
            bridge._build_op(*common, has_expert_slot=True, has_expert_load=True)
            bridge._build_op(*common, has_expert_slot=True, has_expert_load=False)
    with_load, without = jax_op.call_args_list
    # x, w1, w2, w1_scale, w2_scale, gating, rank, score_bias, expert_slot, expert_load
    assert with_load.kwargs["donate_argnums"] == (9,)
    assert len(with_load.kwargs["input_partition_specs"]) == 10
    assert with_load.kwargs["output_partition_specs"] == (
        bridge.PartitionSpec(bridge.EP_AXIS_NAME),
        bridge.PartitionSpec(),
    )
    assert with_load.args[1].__name__ == "moe_with_score_bias_expert_slot_expert_load"
    # torch_tpu derives the op schema from the annotations: two outputs here,
    # one for the placed-only closure.
    import inspect

    assert inspect.signature(with_load.args[1]).return_annotation == tuple[
        jnp.ndarray, jnp.ndarray
    ] or (
        inspect.signature(with_load.args[1]).return_annotation
        == tuple[bridge.jax.Array, bridge.jax.Array]
    )
    assert inspect.signature(without.args[1]).return_annotation is bridge.jax.Array
    assert without.kwargs["donate_argnums"] is None
    assert without.kwargs["output_partition_specs"] == bridge.PartitionSpec(
        bridge.EP_AXIS_NAME
    )


def test_forward_writes_the_returned_accumulator_back():
    load = torch.zeros(8, dtype=torch.int32)
    updated = torch.arange(8, dtype=torch.int32)
    op = MagicMock(return_value=("out", updated))
    owner = SimpleNamespace(**{bridge.FUSED_MOE_EP_OP_ATTR: op})
    w1 = torch.zeros(2, 4, 8, dtype=torch.float8_e4m3fn)
    w2 = torch.zeros(2, 4, 4, dtype=torch.float8_e4m3fn)
    s1 = torch.ones(2, 1, 1, 8)
    s2 = torch.ones(2, 1, 1, 4)
    with patch.object(bridge, "_RANK_BUFFER", "rank"):
        out = bridge.fused_moe_ep(
            owner,
            torch.zeros(3, 4),
            w1,
            w2,
            s1,
            s2,
            torch.zeros(3, 4),
            None,
            None,
            None,
            load,
        )
    assert out == "out"
    assert op.call_args.args[-1] is load
    assert load.tolist() == list(range(8))


def test_placed_hash_layer_arms_with_hash_ids_slot_table_and_load():
    with (
        patch.object(bridge, "jax_op") as jax_op,
        patch.dict(bridge._OPS, {}, clear=True),
    ):
        jax_op.side_effect = lambda *a, **k: MagicMock(register_fake=lambda f: None)
        common = (
            "mesh",
            2,
            True,
            "silu",
            None,
            False,
            "fp8",
            None,
            "softmax",
            False,
            1.0,
            True,
        )
        with patch(
            "vllm_torchtpu.compilation.moe_preprocessing.prepare_moe_preprocessing",
            return_value=None,
        ):
            bridge._build_op(*common, has_expert_slot=True, has_expert_load=True)
            bridge._build_op(*common, has_expert_slot=True, has_expert_load=False)
    with_load, without = jax_op.call_args_list
    assert with_load.args[1].__name__ == "moe_with_hash_ids_expert_slot_expert_load"
    assert without.args[1].__name__ == "moe_with_hash_ids_expert_slot"
    assert with_load.kwargs["donate_argnums"] == (9,)
    assert len(with_load.kwargs["input_partition_specs"]) == 10
    assert len(without.kwargs["input_partition_specs"]) == 9


@pytest.mark.parametrize("impl", ["push", "v2"])
def test_build_op_picks_the_push_layer_and_passes_its_knobs(monkeypatch, impl):
    """MOE_FUSED_EP_KERNEL_IMPL=push builds the op around fused_ep_moe_push,
    with its knobs read from envs here (never inside kernels/) and passed as
    arguments; v2 gets none of them."""
    from unittest.mock import Mock

    from vllm_torchtpu.kernels.experimental import push_fused_moe
    from vllm_torchtpu.kernels.fused_moe import v2

    monkeypatch.setattr(bridge, "_OPS", {})
    closures = []

    def build(name, fn, **kwargs):
        closures.append(fn)
        return Mock()

    monkeypatch.setattr(bridge, "jax_op", build)
    v2_kernel = Mock(side_effect=lambda x, *args, **kwargs: x)
    push_kernel = Mock(side_effect=lambda x, *args, **kwargs: x)
    monkeypatch.setattr(v2, "fused_ep_moe_v2", v2_kernel)
    monkeypatch.setattr(push_fused_moe, "fused_ep_moe_push", push_kernel)
    monkeypatch.setitem(vars(envs), "MOE_FUSED_EP_KERNEL_IMPL", impl)
    monkeypatch.setitem(vars(envs), "MOE_FUSED_EP_PUSH_SC_PREPUSH", 3)
    monkeypatch.setitem(vars(envs), "MOE_FUSED_EP_PUSH_TC_EXCHANGE", True)
    monkeypatch.setitem(vars(envs), "MOE_FUSED_EP_V2_HEIGHT_RUNGS_OVERRIDE", 4)
    monkeypatch.setitem(vars(envs), "MOE_FUSED_EP_PUSH_TAIL_BARRIER", False)
    monkeypatch.setitem(vars(envs), "MOE_FUSED_EP_PUSH_ONEHOT_SLOTS", True)
    monkeypatch.setitem(vars(envs), "MOE_FUSED_EP_PUSH_HBM_STAGING", True)
    monkeypatch.setitem(vars(envs), "MOE_FUSED_EP_PUSH_DISPATCH_AHEAD", 25)
    monkeypatch.setitem(vars(envs), "MOE_FUSED_EP_PUSH_MATMUL_SCALE_REPEAT", True)
    monkeypatch.setitem(vars(envs), "MOE_FUSED_EP_PUSH_EXCHANGE_ROW_GATHER", True)
    monkeypatch.setitem(vars(envs), "MOE_FUSED_EP_PUSH_BF16_SORT_COUNTS", True)
    monkeypatch.setitem(vars(envs), "MOE_FUSED_EP_PUSH_SLIM_PREPUSH_BARRIER", True)
    monkeypatch.setitem(vars(envs), "MOE_FUSED_EP_PUSH_FUSED_DISPATCH_META", True)
    monkeypatch.setitem(vars(envs), "MOE_FUSED_EP_PUSH_TABLE_KERNEL", True)
    monkeypatch.setitem(vars(envs), "MOE_FUSED_EP_PUSH_EXCHANGE_TABLES", True)
    monkeypatch.setitem(vars(envs), "MOE_FUSED_EP_PUSH_KERNEL_PLAN_TABLES", True)
    bridge._build_op(None, 2, True, "silu", None, False)
    x = jnp.ones((8, 8), dtype=jnp.bfloat16)
    operands = (
        x,
        None,
        None,
        None,
        None,
        jnp.zeros((8, 4)),
        jnp.zeros((1, 1), dtype=jnp.int32),
    )
    assert closures[0](*operands) is x
    if impl == "push":
        v2_kernel.assert_not_called()
        forwarded = push_kernel.call_args.kwargs
        assert forwarded["sc_prepush"] == 3
        assert forwarded["tc_exchange"] is True
        assert forwarded["height_rungs_override"] == 4
        assert forwarded["tail_barrier"] is False
        assert forwarded["onehot_slots"] is True
        assert forwarded["hbm_staging"] is True
        assert forwarded["dispatch_ahead"] == 25
        assert forwarded["matmul_scale_repeat"] is True
        assert forwarded["exchange_row_gather"] is True
        assert forwarded["bf16_sort_counts"] is True
        assert forwarded["slim_prepush_barrier"] is True
        assert forwarded["fused_dispatch_meta"] is True
        assert forwarded["table_kernel"] is True
        assert forwarded["exchange_tables"] is True
        assert forwarded["kernel_plan_tables"] is True
    else:
        push_kernel.assert_not_called()
        forwarded = v2_kernel.call_args.kwargs
        for knob in (
            "sc_prepush",
            "tc_exchange",
            "height_rungs_override",
            "tail_barrier",
            "onehot_slots",
            "hbm_staging",
            "dispatch_ahead",
            "matmul_scale_repeat",
            "exchange_row_gather",
            "bf16_sort_counts",
            "slim_prepush_barrier",
            "fused_dispatch_meta",
            "table_kernel",
            "exchange_tables",
            "kernel_plan_tables",
        ):
            assert knob not in forwarded


def test_shared_expert_operands_reach_the_push_layer(monkeypatch):
    """A shared limit adds four replicated operands, hands them to the push
    layer as `shared_expert`, and keys its own op."""
    from vllm_torchtpu.kernels.experimental import push_fused_moe

    monkeypatch.setenv("MOE_FUSED_EP_KERNEL_IMPL", "push")
    monkeypatch.setattr(bridge, "_OPS", {})
    built = []

    def build(name, fn, **kwargs):
        built.append((fn, kwargs))
        return MagicMock()

    monkeypatch.setattr(bridge, "jax_op", build)
    kernel = MagicMock(side_effect=lambda x, *a, **kw: (x, x))
    monkeypatch.setattr(push_fused_moe, "fused_ep_moe_push", kernel)
    args = (None, 2, True, "silu", None, True)
    plain = bridge._build_op(*args)
    shared = bridge._build_op(*args, shared_limit=10.0)
    assert shared is not plain
    fn, kwargs = built[-1]
    assert kwargs["input_partition_specs"][-4:] == (bridge.PartitionSpec(),) * 4
    # Two outputs, two specs: one spec fails Dynamo's output pytree at compile.
    out_specs = kwargs["output_partition_specs"]
    assert isinstance(out_specs, tuple) and len(out_specs) == 2
    x = jnp.ones((8, 8), dtype=jnp.bfloat16)
    weights = tuple(jnp.full((2,), i, jnp.float32) for i in range(4))
    operands = (x, None, None, None, None, jnp.zeros((8, 4)), jnp.zeros((1, 1)))
    fn(*operands, *weights)
    forwarded = kernel.call_args.kwargs
    assert forwarded["shared_limit"] == 10.0
    for got, want in zip(forwarded["shared_expert"], weights, strict=True):
        assert got is want


@pytest.mark.parametrize(
    "impl,shared_limit", [(None, None), ("v2", None), ("push", 10.0)]
)
@pytest.mark.parametrize("enabled", [False, True])
def test_mxfp4_prebuild_only_fuses_shared_expert_for_push(
    monkeypatch, impl, shared_limit, enabled
):
    """V2 serving keeps its standalone shared expert with the push flag enabled."""
    from vllm_torchtpu.layers.adapter.quantization.mxfp4 import (
        VllmDeepseekV4Mxfp4MoEMethod,
    )

    monkeypatch.setitem(vars(envs), "MOE_FUSED_EP_KERNEL_IMPL", impl)
    monkeypatch.setitem(vars(envs), "MOE_FUSED_EP_PUSH_SHARED_EXPERT", enabled)
    method = object.__new__(VllmDeepseekV4Mxfp4MoEMethod)
    method.fused_ep = True
    layer = _layer(renormalize=True, swiglu_limit=10.0)
    w13 = torch.empty((4, 512, 1024), device="meta")
    w2 = torch.empty((4, 512, 512), device="meta")
    with patch.object(bridge, "prebuild_fused_moe_ep", return_value="op") as build:
        assert method._prebuild_w4a8(layer, "silu", w13, w2, 512) == "op"
    assert build.call_args.kwargs["shared_limit"] == (shared_limit if enabled else None)


def test_shared_expert_needs_the_push_kernel(monkeypatch):
    monkeypatch.setenv("MOE_FUSED_EP_KERNEL_IMPL", "v2")
    monkeypatch.setattr(bridge, "_OPS", {})
    monkeypatch.setattr(bridge, "jax_op", lambda *a, **kw: MagicMock())
    with pytest.raises(ValueError, match="push"):
        bridge._build_op(None, 2, True, "silu", None, True, shared_limit=10.0)


def _runner_with_shared(limit, shared_limit=10.0):
    routed = SimpleNamespace()
    calls = []

    def forward(layer, x, logits, input_ids, shared):
        calls.append(shared)
        return "routed", "shared"

    routed.quant_method = SimpleNamespace(
        shared_expert_limit=limit, forward_monolithic_with_shared_expert=forward
    )
    mlp = SimpleNamespace(
        fused_operands=lambda: ("w13", "s13", "w2", "s2", shared_limit)
    )
    runner = SimpleNamespace(
        _quant_method=routed.quant_method, routed_experts=routed, _tpu_shared_mlp=mlp
    )
    return runner, calls


def test_runner_takes_the_shared_expert_from_the_fused_op():
    runner, calls = _runner_with_shared(10.0)
    hidden = torch.zeros(2, 4)
    out = VllmMoERunner._apply_quant_method(runner, hidden, torch.zeros(2, 3), hidden)
    assert out == ("shared", "routed")
    assert calls == [("w13", "s13", "w2", "s2")]


def test_runner_refuses_a_shared_expert_the_op_was_not_built_for():
    runner, _ = _runner_with_shared(10.0, shared_limit=7.0)
    hidden = torch.zeros(2, 4)
    with pytest.raises(ValueError, match="swiglu limit"):
        VllmMoERunner._apply_quant_method(runner, hidden, torch.zeros(2, 3), hidden)
    runner, _ = _runner_with_shared(10.0)
    with pytest.raises(NotImplementedError):
        VllmMoERunner._apply_quant_method(
            runner, hidden, torch.zeros(2, 3), hidden.clone()
        )


def test_op_sees_padded_rows_routed_nowhere_and_real_rows_unchanged():
    from vllm_torchtpu.layers.adapter import token_padding

    seen = []
    owner = SimpleNamespace()

    def op(*args):
        seen.append(args)
        return args[0]

    setattr(owner, bridge.FUSED_MOE_EP_OP_ATTR, op)
    hidden = torch.zeros(4, 8)
    weights = torch.empty(0)
    scales = torch.ones(1, 1)
    logits = torch.arange(32, dtype=torch.float32).reshape(4, 8)
    state = token_padding.TokenPaddingState(
        local_padding_mask=torch.zeros(4, dtype=torch.bool)
    )
    token_padding.set_padding_state(state)
    try:
        state.update(2, 4)
        bridge.fused_moe_ep(owner, hidden, weights, weights, scales, scales, logits)
    finally:
        token_padding.set_padding_state(None)
    routed = seen[0][5]
    assert torch.equal(routed[:2], logits[:2])
    assert torch.isneginf(routed[2:]).all()


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("valid_rows", [0, 2, 4])
def test_fused_ep_padding_uses_stage_bounds_and_obeys_the_global_switch(
    monkeypatch, enabled, valid_rows
):
    from vllm_torchtpu.layers.adapter import token_padding

    token_padding.set_padding_state(None)
    metadata = SimpleNamespace(
        query_start_loc=torch.tensor([0, valid_rows, valid_rows], dtype=torch.int32),
        input_positions=torch.zeros(4, dtype=torch.int32),
    )
    context = SimpleNamespace(additional_kwargs={}, attn_metadata={"layer": metadata})
    monkeypatch.setattr(envs, "TPU_MOE_SKIP_PADDED_TOKENS", enabled)
    monkeypatch.setattr(token_padding, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(token_padding, "get_forward_context", lambda: context)
    logits = torch.arange(32, dtype=torch.float32).reshape(4, 8)
    routed = bridge._route_padded_rows_nowhere(logits)
    if enabled:
        assert torch.equal(routed[:valid_rows], logits[:valid_rows])
        assert torch.isneginf(routed[valid_rows:]).all()
    else:
        assert routed is logits


def test_split_routed_op_skips_dynamic_eplb_and_rejects_expert_load(monkeypatch):
    """arm_split_routed_op skips dynamic-EPLB layers and _build_op refuses both."""
    # Both maps are keyed by id(op), and this test's ops do not outlive it.
    monkeypatch.setattr(bridge, "_SPLIT_RECIPES", {})
    monkeypatch.setattr(bridge, "_SPLIT_ROUTED_OPS", {})
    built: list[dict] = []

    def fake_build_op(*_args, **kwargs):
        built.append(dict(kwargs))
        return object()

    fake_mesh = SimpleNamespace(shape={bridge.EP_AXIS_NAME: _STUB_EP})
    placed = torch.zeros((_STUB_EP, 1), dtype=torch.int32)
    monkeypatch.setattr(bridge.expert_placement, "expert_slot_table", lambda *_: placed)
    monkeypatch.setattr(
        bridge.expert_placement, "physical_experts", lambda *_: _STUB_EP
    )

    # Static placement (no expert load): prebuild stashes recipe; arm builds sibling.
    monkeypatch.setattr(bridge.expert_load_tap, "enabled", lambda: False)
    op_ok = _prebuild(
        _fp4_layer(), weight_format="fp4", rhs_qb=512, build_op=fake_build_op
    )
    assert op_ok is not None
    assert len(built) == 1  # prebuild alone must not eagerly build split op
    owner_ok = SimpleNamespace(**{bridge.FUSED_MOE_EP_OP_ATTR: op_ok})
    with patch.object(bridge, "_build_op", side_effect=fake_build_op):
        assert bridge.arm_split_routed_op(owner_ok, pop_routed=lambda: None) is not None
    assert len(built) == 2 and built[-1].get("has_split_routed") is True

    # Dynamic EPLB (placed + expert_load_tap enabled): must not arm split op.
    built.clear()
    monkeypatch.setattr(bridge.expert_load_tap, "enabled", lambda: True)
    op_eplb = _prebuild(
        _fp4_layer(), weight_format="fp4", rhs_qb=512, build_op=fake_build_op
    )
    assert op_eplb is not None
    owner_eplb = SimpleNamespace(**{bridge.FUSED_MOE_EP_OP_ATTR: op_eplb})
    with patch.object(bridge, "_build_op", side_effect=fake_build_op):
        assert bridge.arm_split_routed_op(owner_eplb, pop_routed=lambda: None) is None
    assert len(built) == 1

    # Direct _build_op with both has_split_routed and has_expert_load must raise.
    with (
        patch(
            "vllm_torchtpu.compilation.moe_preprocessing.prepare_moe_preprocessing",
            return_value=None,
        ),
        pytest.raises(ValueError, match="has_split_routed.*has_expert_load"),
    ):
        bridge._build_op(
            fake_mesh,
            6,
            True,
            "silu",
            tuple(range(_STUB_EP)),
            True,
            "fp4",
            512,
            "softmax",
            False,
            1.0,
            False,
            has_expert_load=True,
            has_split_routed=True,
        )


@pytest.mark.parametrize("routed", [("g0", "g1", "rs0", "rs1"), None])
def test_fused_moe_ep_runs_the_split_op_only_with_a_routed_tuple(monkeypatch, routed):
    """The sibling op gets the usual operands, then the routed tuple, in order."""
    calls = []

    def make(name):
        def op(*args):
            calls.append((name, args))
            return args[0]

        return op

    op = make("whole")
    owner = SimpleNamespace(**{bridge.FUSED_MOE_EP_OP_ATTR: op})
    monkeypatch.setattr(
        bridge, "_SPLIT_ROUTED_OPS", {id(op): (make("split"), lambda: routed)}
    )
    hidden, weights = torch.zeros(4, 8), torch.empty(0)
    slot = torch.zeros((8, 1), dtype=torch.int32)
    bridge.fused_moe_ep(
        owner,
        hidden,
        weights,
        weights,
        torch.ones(1, 1),
        torch.ones(1, 1),
        torch.zeros(4, 8),
        expert_slot=slot,
    )
    ((name, args),) = calls
    if routed is None:
        assert name == "whole" and args[-1] is slot
    else:
        assert name == "split" and args[-5] is slot and args[-4:] == routed


def test_split_routed_op_hands_both_slabs_to_the_compute_stage():
    """The built sibling op passes FP8 slabs in order and checks their shapes."""
    ep, s0, s1, dim = 2, 4, 4, 256
    captured = {}

    def fake_moe(x, *_args, **kwargs):
        captured.update(kwargs)
        return x

    with (
        patch.object(bridge, "jax_op") as jax_op,
        patch.dict(bridge._OPS, {}, clear=True),
        patch.object(envs, "MOE_FUSED_EP_KERNEL_IMPL", "v2", create=True),
        patch("vllm_torchtpu.kernels.fused_moe.v2.fused_ep_moe_v2", fake_moe),
        patch(
            "vllm_torchtpu.compilation.moe_preprocessing.prepare_moe_preprocessing",
            return_value=None,
        ),
    ):
        jax_op.side_effect = lambda *a, **k: MagicMock(register_fake=lambda f: None)
        bridge._build_op(
            SimpleNamespace(shape={bridge.EP_AXIS_NAME: ep}),
            6,
            True,
            "silu",
            tuple(range(ep)),
            True,
            "fp4",
            512,
            "softmax",
            False,
            1.0,
            False,
            has_split_routed=True,
        )
    fn = jax_op.call_args.args[1]
    x = jnp.ones((ep * (s0 + s1), dim), jnp.bfloat16)
    slabs = [
        jnp.full((ep * ep * s, dim // 128, 128), fill, jnp.uint8)
        for s, fill in ((s0, 0x38), (s1, 0x40))
    ]
    scales = [jnp.full((ep * s, 1), fill) for s, fill in ((s0, 3.0), (s1, 5.0))]
    common = (x, x, x, x, x, jnp.ones((x.shape[0], 8)), jnp.zeros((ep, 1)))

    assert fn(*common, *slabs, *scales) is x
    assert captured["stage"] == "compute"
    g0, g1, rs0, rs1 = captured["routed"]
    assert g0.dtype == g1.dtype == jnp.float8_e4m3fn
    # 0x38 and 0x40 are the FP8 encodings of 1 and 2.
    assert (float(g0[0, 0, 0]), float(g1[0, 0, 0])) == (1.0, 2.0)
    assert rs0 is scales[0] and rs1 is scales[1]
    with pytest.raises(ValueError, match="split routed shape mismatch"):
        fn(*common, slabs[0][:-1], slabs[1], *scales)
