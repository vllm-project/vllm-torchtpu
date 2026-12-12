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
"""Gating tests for DeepSeek-V4.1's fused expert-parallel MoE bridge.

Every refusal in `prebuild_fused_moe_ep` is a claim that a configuration would
be served WRONG rather than merely slowly, so each one needs a test that says
it still refuses. None of this needs a TPU: the refusals are decided before any
op is built, and the one path that does build stops at `_build_op`.
"""

from types import SimpleNamespace
from unittest.mock import patch

import jax.numpy as jnp
import numpy as np
import pytest
import torch

from vllm_torchtpu.models.deepseek_v41.experimental.adapter import (
    fused_moe_ep as bridge,
)
from vllm_torchtpu.models.deepseek_v41.experimental.adapter.quantization import mxfp4
from vllm_torchtpu.models.deepseek_v41.experimental.kernels.fused_moe_v2 import (
    layer as moe_layer,
)
from vllm_torchtpu.models.deepseek_v41.experimental.kernels.fused_moe_v2.host import (
    token_gather_smem_bytes,
)

# The width of the mesh `_prebuild` stubs in. `_layer` sizes the global expert
# count against it, because the kernel requires one equal block per shard.
_STUB_EP = 2

# Positions in `_build_op`'s positional argument list, which is what the tests
# below inspect: (mesh, topk, renormalize, activation, mesh_expert_order,
# weight_format, rhs_qb, scoring_fn, has_score_bias, routed_scaling_factor).
_MESH_ORDER_ARG = 4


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
        patch.object(bridge, "_smem_capacity_bytes", return_value=smem_bytes),
        patch.object(bridge, "_build_op", side_effect=build_op),
    ):
        defaults = dict(topk=2, renormalize=True, activation="silu")
        defaults.update(kwargs)
        return bridge.prebuild_fused_moe_ep(layer, **defaults)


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


@pytest.mark.parametrize(
    "scoring_fn,has_bias,scale",
    [
        ("softmax", False, 1.0),
        ("sigmoid", True, 2.5),
        ("sqrtsoftplus", True, 0.75),
    ],
)
def test_replica_groups_are_part_of_op_cache_and_kernel_call(
    monkeypatch, scoring_fn, has_bias, scale
):
    from unittest.mock import Mock

    from vllm_torchtpu.models.deepseek_v41.experimental.kernels import (
        fused_moe_v2 as v2,
    )

    monkeypatch.setattr(bridge, "_OPS", {})
    closures = []

    def build(name, fn, **kwargs):
        closures.append(fn)
        return Mock()

    # The op is built with torch.tpu.pallas.jax_op.
    monkeypatch.setattr(bridge, "jax_op", build)
    kernel = Mock(side_effect=lambda x, *args, **kwargs: x)
    monkeypatch.setattr(v2, "fused_ep_moe_v2", kernel)
    groups = ((0, 1),)
    args = (None, 2, True, "silu", None)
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
    # The sharded plan is the one DeepSeek-V4.1 serves with.
    assert forwarded["sharded_plan"] is True
    if has_bias:
        np.testing.assert_array_equal(forwarded["score_bias"], bias)
        assert forwarded["score_bias"].dtype == jnp.float32
    else:
        assert "score_bias" not in forwarded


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

    With DeepSeek-V4.1's rank-ordered EP mesh (`ep_mesh_rank_order`), mesh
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


def test_refused_without_an_ep_group():
    assert _prebuild(_layer(), has_mesh=False) is None


def test_4096_token_bucket_is_not_refused_by_smem():
    """A 4K/rank DP8 bucket no longer scales the SMEM working set."""
    layer = _layer(experts=256)  # 512 global experts over the stub's ep=2
    assert _prebuild(layer, topk=10) == "op"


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
    ep, per_shard = 4, 2
    order = (0, 2, 3, 1)
    selected = jnp.arange(ep * per_shard, dtype=jnp.int32).reshape(2, 4)
    got = np.asarray(
        moe_layer._relabel_expert_ids_to_mesh_order(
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


def test_arms_whatever_the_scheduler_batch():
    """No deployment-size threshold: the serving policy arms every layer."""
    assert _prebuild(_layer()) == "op"


def test_hardware_and_expert_block_checks_still_refuse():
    assert _prebuild(_layer(), smem_bytes=0) is None
    assert _prebuild(_layer(global_num_experts=9)) is None


def test_mxfp4_fused_ep_never_silently_changes_to_gmm():
    method = object.__new__(mxfp4.VllmDeepseekV4Mxfp4MoEMethod)
    layer = _layer(renormalize=True)
    w13 = torch.empty((4, 512, 1024), device="meta")
    w2 = torch.empty((4, 512, 512), device="meta")
    with (
        patch.object(mxfp4, "prebuild_fused_moe_ep", return_value=None),
        pytest.raises(ValueError, match="unsupported for this layer"),
    ):
        method._prebuild_w4a8(layer, "silu", w13, w2, 512)


def test_mxfp4_method_requires_the_fused_ep_policy():
    with pytest.raises(NotImplementedError, match="fused_ep_w4a8"):
        mxfp4.VllmDeepseekV4Mxfp4MoEMethod(None, fused_ep=False)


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
