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

import inspect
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
        experts_per_token=2,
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
    # A plain softmax router that renormalizes (`_router_refusal`).
    layer.scoring_func = "softmax"
    layer.renormalize = True
    layer.e_score_correction_bias = None
    layer.routed_scaling_factor = 1.0
    layer.custom_routing_function = None
    layer.use_grouped_topk = False
    layer.num_expert_group = None
    layer.capture_fn = None
    for name, value in overrides.items():
        setattr(layer, name, value)
    return layer


def _prebuild(
    layer,
    *,
    has_mesh=True,
    ep_order=(0, 1),
    build_op=None,
    additional_config=None,
    mesh_devices=None,
    topk_weights_float32=False,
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
        patch.object(
            bridge, "mesh_device_attributes", return_value=list(mesh_devices or [])
        ),
    ):
        return bridge.prebuild_routing_moe(
            layer, activation="silu", topk_weights_float32=topk_weights_float32
        )


def _slice_2x2x4():
    """The 32 TensorCores of a 2x2x4 slice, as their PJRT clients report them."""
    return [
        SimpleNamespace(
            id=i, coords=((i // 2) % 2, (i // 4) % 2, i // 8), core_on_chip=i % 2
        )
        for i in range(32)
    ]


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


@pytest.mark.parametrize("min_tokens", [0, 256], ids=["off", "on"])
def test_sequence_parallel_builds_a_replicated_token_op(min_tokens):
    """With TPU_MOE_SEQUENCE_PARALLEL_MIN_TOKENS, an SP layer also gets an op
    for replicated tokens (use_sp=False), keeping the scatter mode."""
    seen = []
    layer = _layer(moe_config=_moe_config(sequence_parallel=True))
    with patch.object(envs, "TPU_MOE_SEQUENCE_PARALLEL_MIN_TOKENS", min_tokens):
        _prebuild(
            layer,
            build_op=lambda *args, **kw: seen.append(args) or f"op{len(seen)}",
            additional_config={"tpu_moe_remote_scatter": True},
        )
    replicated = getattr(layer, bridge.ROUTING_MOE_REPLICATED_OP_ATTR)
    routed = getattr(layer, bridge.ROUTING_MOE_ROUTED_OP_ATTR)
    if not min_tokens:
        assert replicated is None and routed is None and len(seen) == 1
        return
    assert (replicated, routed) == ("op1", "op2")
    assert [(args[3], args[4]) for args in seen] == [
        (True, False),
        (True, False),
        (True, True),
    ]


def _prebuild_routed(layer, *, ep_order=(0, 1), topk_weights_float32=False):
    """Prebuild an SP layer with replicated tokens; returns each op build's
    router (None for the ops that take picks)."""
    routers = []
    with patch.object(envs, "TPU_MOE_SEQUENCE_PARALLEL_MIN_TOKENS", 256):
        _prebuild(
            layer,
            ep_order=ep_order,
            build_op=lambda *a, **kw: routers.append(kw.get("router")) or "op",
            additional_config={"tpu_moe_remote_scatter": True},
            topk_weights_float32=topk_weights_float32,
        )
    return routers


@pytest.mark.parametrize("float32", [False, True], ids=["bf16", "f32"])
def test_replicated_tokens_get_an_op_that_routes(float32):
    """A plain softmax router's layer also gets a replicated-token op that
    takes the router logits: top-k of the layer, weights in route's dtype."""
    layer = _layer(moe_config=_moe_config(sequence_parallel=True))
    # Built in order: the replicated-token op, the one that routes, the main op.
    replicated, routed, main = _prebuild_routed(layer, topk_weights_float32=float32)
    assert replicated is None and main is None
    assert routed.topk == 2
    assert routed.weights_dtype == (jnp.float32 if float32 else jnp.bfloat16)
    assert getattr(layer, bridge.ROUTING_MOE_ROUTED_OP_ATTR) == "op"


@pytest.mark.parametrize(
    "overrides",
    [
        {"scoring_func": "sigmoid"},
        {"renormalize": False},
        {"e_score_correction_bias": torch.zeros(8)},
        {"routed_scaling_factor": 2.5},
        {"custom_routing_function": lambda **kw: None},
        {"use_grouped_topk": True, "num_expert_group": 4},
        {"hash_indices_table": torch.zeros(3, 2)},
    ],
    ids=["sigmoid", "no_renorm", "bias", "scaling", "custom", "grouped", "hash"],
)
def test_other_routers_keep_the_shared_router(overrides):
    layer = _layer(moe_config=_moe_config(sequence_parallel=True), **overrides)
    assert _prebuild_routed(layer) == [None, None]
    assert getattr(layer, bridge.ROUTING_MOE_ROUTED_OP_ATTR) is None


def test_routing_in_the_op_needs_the_mesh_order():
    """A mesh holding the EP ranks out of order relabels the picks, which the
    dispatch kernel's ids are not: that layer keeps the shared router."""
    layer = _layer(moe_config=_moe_config(sequence_parallel=True))
    assert _prebuild_routed(layer, ep_order=(1, 0)) == [None, None]


@pytest.mark.parametrize("skip_padded", [True, False], ids=["skip", "flag_off"])
def test_routing_moe_from_logits_hands_the_op_logits_and_padding(skip_padded):
    """Under replicated tokens, the routed op gets the router logits and the
    step's padding mask (all False with TPU_MOE_SKIP_PADDED_TOKENS off)."""
    layer = _layer(moe_config=_moe_config(sequence_parallel=True))
    layer.register_buffer(
        bridge.ROUTING_MOE_EP_SHARD_IDX_ATTR, torch.tensor([0], dtype=torch.int32)
    )
    calls = []
    setattr(layer, bridge.ROUTING_MOE_ROUTED_OP_ATTR, lambda *a: calls.append(a))
    assert not bridge.routes_in_op(layer)  # tokens not replicated
    state = token_padding.TokenPaddingState.create(8, "cpu")
    state.update(2, 4)
    token_padding.set_padding_state(state)
    logits = torch.ones(4, 8, dtype=torch.bfloat16)
    try:
        with (
            patch.object(envs, "TPU_MOE_SKIP_PADDED_TOKENS", skip_padded),
            bridge.replicated_tokens(),
        ):
            assert bridge.routes_in_op(layer)
            bridge.routing_moe_from_logits(layer, torch.ones(4, 8), logits)
            layer.capture_fn = lambda ids: None
            assert not bridge.routes_in_op(layer)  # the capture reads the picks
    finally:
        token_padding.set_padding_state(None)
    (args,) = calls
    assert args[1] is logits
    want = [False, False, True, True] if skip_padded else [False] * 4
    assert args[2].dtype == torch.bool and args[2].tolist() == want
    assert args[7].tolist() == [0]


@pytest.mark.parametrize(
    "flag, devices, staged",
    [(True, _slice_2x2x4(), True), (False, _slice_2x2x4(), False), (True, [], False)],
    ids=["slice", "flag_off", "other_mesh"],
)
def test_replicated_op_gathers_on_staged_tp32_on_a_2x2x4_slice(flag, devices, staged):
    """The replicated-token op's output all-gather runs on staged_tp32 only
    with the flag and a mesh of a 2x2x4 slice's 32 TensorCores, read from the
    devices' reported coordinates."""
    seen = []
    layer = _layer(moe_config=_moe_config(sequence_parallel=True))
    with (
        patch.object(envs, "TPU_MOE_SEQUENCE_PARALLEL_MIN_TOKENS", 256),
        patch.object(envs, "TPU_STAGED_TP32_COLLECTIVES", flag),
    ):
        _prebuild(
            layer,
            build_op=lambda *args, **kw: seen.append(args) or "op",
            additional_config={"tpu_moe_remote_scatter": True},
            mesh_devices=devices,
        )
    assert seen[0][5] is staged


def test_owned_rows_config_leaves_the_output_collective_out():
    from tokamax._src.ops.experimental.routing_moe.layer import config as tk_config

    cfg = object.__new__(bridge._OwnedRowsConfig)
    assert cfg.output_collective == tk_config.OutputCollective.NONE


def test_replicated_tokens_run_the_replicated_op():
    """Inside replicated_tokens() the layer's replicated op runs, and padding
    is read from the whole step's mask rather than this rank's shard."""
    layer = _layer(moe_config=_moe_config(sequence_parallel=True))
    layer.register_buffer(
        bridge.ROUTING_MOE_EP_SHARD_IDX_ATTR, torch.tensor([0], dtype=torch.int32)
    )
    calls = []
    owner = SimpleNamespace()
    setattr(owner, bridge.ROUTING_MOE_OP_ATTR, lambda *args: calls.append("sp"))
    setattr(
        layer,
        bridge.ROUTING_MOE_REPLICATED_OP_ATTR,
        lambda *args: calls.append(args[1].tolist()),
    )
    state = token_padding.TokenPaddingState.create(
        8, "cpu", sequence_parallel_rank=1, sequence_parallel_size=2
    )
    state.update(2, 4)
    token_padding.set_padding_state(state)
    try:
        with (
            patch.object(envs, "TPU_MOE_SKIP_PADDED_TOKENS", True),
            bridge.replicated_tokens(),
        ):
            ids = torch.ones(4, 2, dtype=torch.int64)
            bridge.routing_moe(owner, layer, torch.ones(4, 8), torch.ones(4, 2), ids)
    finally:
        token_padding.set_padding_state(None)
    assert calls == [[[1.0, 1.0], [1.0, 1.0], [0.0, 0.0], [0.0, 0.0]]]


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


def _plan(num_tokens, inter=2048, remote_scatter=True, split=1):
    return bridge._gmm_plan(
        num_tokens,
        topk=10 * split,
        num_experts=512 * split,
        intermediate_size=inter,
        remote_scatter=remote_scatter,
        split=split,
    )


@pytest.mark.parametrize(
    ("num_tokens", "want_tile_m", "want_bucket"),
    [
        (64, 64, 32),
        (128, 64, 32),
        (2048, 128, 64),
        # At least 32 rows, in whole sublane pairs.
        (16, 32, 32),
        (4, 32, 32),
        (40, 48, 32),
        # 160 rows per expert: tokamax's own multi-bucket tiling.
        (8192, None, None),
    ],
)
def test_gmm_plan_sizes_row_buckets_to_the_rows_per_expert(
    num_tokens, want_tile_m, want_bucket
):
    """Top-10 of 512 experts: decode buckets (a few rows per expert) get
    32/64-row buckets, a 2048-token chunk (40 rows per expert) 64/128."""
    plan = _plan(num_tokens)
    assert (plan.tile_m, plan.bucket_base) == (want_tile_m, want_bucket)


@pytest.mark.parametrize(
    ("num_tokens", "want_tile_m", "want_bucket"),
    [(64, 64, 32), (128, 64, 32), (2048, 64, 64)],
)
def test_gmm_plan_stops_slice_tiles_at_the_width_floor(
    num_tokens, want_tile_m, want_bucket
):
    """1024-wide halves: a 2048-token chunk's 40 rows per slice fit one
    64-row tile."""
    plan = _plan(num_tokens, inter=1024, split=2)
    assert (plan.tile_m, plan.bucket_base) == (want_tile_m, want_bucket)


@pytest.mark.parametrize(
    ("num_tokens", "inter", "remote_scatter", "split", "want_k2"),
    [
        (64, 2048, True, 1, 256),
        (128, 2048, True, 1, 256),
        # 128-row tiles keep tokamax's slicing.
        (2048, 2048, True, 1, None),
        (64, 256, True, 1, None),
        (64, 1024, True, 1, None),
        # 2048-wide experts served in two slices; narrower slices are not.
        (64, 1024, True, 2, 256),
        (64, 512, True, 4, None),
        (64, 2048, False, 1, None),
        # tokamax's own tiling (160 rows per expert): not sliced either.
        (8192, 2048, True, 1, None),
    ],
)
def test_gmm_plan_slices_wide_intermediates_of_decode_tiles(
    num_tokens, inter, remote_scatter, split, want_k2
):
    plan = _plan(num_tokens, inter, remote_scatter, split)
    assert plan.tile_k2 == want_k2
    assert plan.max_num_w_buffers is None


def test_gmm_plan_carries_the_vmem_fraction():
    with patch.object(envs, "RMOE_GMM_VMEM_USAGE_FRACTION", 0.8):
        assert _plan(64).vmem_usage_fraction == 0.8
    with patch.object(envs, "RMOE_GMM_VMEM_USAGE_FRACTION", None):
        assert _plan(64).vmem_usage_fraction is None


def test_moe_plan_gathers_fp8_tokens_from_16_rows_per_rank():
    plan = bridge._moe_plan(
        True,
        num_tokens=2048,
        topk=20,
        num_experts=1024,
        intermediate_size=1024,
        split=2,
    )
    assert plan.quant_gather_min_local_tokens == 16


@pytest.mark.parametrize(
    "split, inter, want",
    [
        (0, 256, "not a slice count"),
        (4, 256, "does not divide 2 EP ranks"),
        (2, 192, "128-column slices"),
    ],
)
def test_split_refuses_what_it_cannot_cut(split, inter, want):
    with (
        patch.object(envs, "TPU_ROUTING_MOE_EXPERT_SPLIT", split),
        pytest.raises(ValueError, match=want),
    ):
        _prebuild(_layer(inter=inter))


def test_split_slices_the_weights_and_builds_split_ops():
    """Every op (SP tokens, replicated tokens, replicated tokens routed in
    the op) takes the split, and the layer's experts are exchanged once,
    after its EP index is known."""
    seen, exchanged = [], []
    layer = _layer(inter=256, moe_config=_moe_config(sequence_parallel=True))

    def exchange(layer, mesh, split):
        index = getattr(layer, bridge.ROUTING_MOE_EP_SHARD_IDX_ATTR)
        exchanged.append((index.tolist(), split))

    with (
        patch.object(envs, "TPU_ROUTING_MOE_EXPERT_SPLIT", 2),
        patch.object(envs, "TPU_MOE_SEQUENCE_PARALLEL_MIN_TOKENS", 256),
        patch.object(bridge, "_split_layer_experts", side_effect=exchange),
    ):
        _prebuild(layer, build_op=lambda *args, **kw: seen.append(kw) or "op")
    assert exchanged == [([1], 2)]
    assert [kw["split"] for kw in seen] == [2, 2, 2]


@pytest.mark.parametrize(
    "order, split", [(None, 2), ((2, 0, 3, 1), 2), (None, 4), ((3, 1, 0, 2), 4)]
)
def test_slice_table(order, split):
    """Slice h of every expert lives on member h of its mesh index's group,
    and the slices of all experts fill every kernel id once."""
    ep, local = 4, 3
    table = bridge._slice_table(order, local, ep, split)
    held = order or tuple(range(ep))
    for g, slices in enumerate(table):
        m = held.index(g // local)
        for h, kernel_id in enumerate(slices):
            assert kernel_id // (split * local) == m - m % split + h
    assert sorted(k for slices in table for k in slices) == list(
        range(split * ep * local)
    )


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


def test_split_experts_fn_cuts_and_exchanges_slices(two_devices):
    """On a 2-device mesh, member r ends with slice r of both devices'
    experts: the columns of gate and up and the rows of w2 that slice holds,
    and their scales, at the kernel ids `_slice_table` gives."""
    ep, local, hidden, inter, split = 2, 3, 8, 256, 2
    rng = np.random.default_rng(0)
    w13 = rng.standard_normal((ep * local, hidden, 2 * inter)).astype(np.float32)
    w2 = rng.standard_normal((ep * local, inter, hidden)).astype(np.float32)
    s13 = rng.standard_normal((ep * local, 2, 1, 2 * inter)).astype(np.float32)
    s2 = rng.standard_normal((ep * local, 1, 1, hidden)).astype(np.float32)
    mesh = Mesh(np.asarray(two_devices), (bridge.EP_AXIS_NAME,))
    sharded = NamedSharding(mesh, jax.sharding.PartitionSpec(bridge.EP_AXIS_NAME))
    args = [jax.device_put(a, sharded) for a in (w13, w2, s13, s2)]
    args.append(jax.device_put(np.arange(ep, dtype=np.int32), sharded))
    got = [np.asarray(o) for o in jax.jit(bridge._split_experts_fn(mesh, split))(*args)]
    cols = inter // split
    table = bridge._slice_table(None, local, ep, split)
    for g in range(ep * local):
        for h, kernel_id in enumerate(table[g]):
            gate_up = np.r_[
                h * cols : (h + 1) * cols, inter + h * cols : inter + (h + 1) * cols
            ]
            np.testing.assert_array_equal(got[0][kernel_id], w13[g][:, gate_up])
            np.testing.assert_array_equal(
                got[1][kernel_id], w2[g][h * cols : (h + 1) * cols]
            )
            np.testing.assert_array_equal(got[2][kernel_id], s13[g][..., gate_up])
            np.testing.assert_array_equal(got[3][kernel_id], s2[g])


@pytest.mark.tpu_test
@pytest.mark.parametrize("split", [1, 2], ids=["whole", "split2"])
@pytest.mark.parametrize("remote_scatter", [True, False], ids=["remote", "local"])
@pytest.mark.parametrize("order", [(0, 1), (1, 0)], ids=["in_order", "swapped"])
@pytest.mark.parametrize("use_sp", [True, False], ids=["distinct", "replicated"])
@pytest.mark.parametrize("padded", [False, True], ids=["no_padding", "padded"])
@pytest.mark.parametrize("inter", [256, 2048], ids=["one_k2_slice", "k2_slices"])
@pytest.mark.parametrize("rows", [16, 64])
def test_op_body_matches_a_reference(
    two_devices, use_sp, order, remote_scatter, padded, inter, rows, split
):
    """The function _build_op exports, on a 2-device EP mesh with operands laid
    out by tokamax's specs, against a float32 reference. Covers both token
    layouts, the relabelling for a mesh that holds the EP ranks out of order,
    both scatter modes, padded rows that reach the op with zero weights, an
    intermediate _gmm_plan slices, (64 replicated rows with remote scatter)
    the dispatch kernel of routing_moe_replicated, and experts served in
    slices."""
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

    def put(a, spec):
        return jax.device_put(jnp.asarray(a), NamedSharding(mesh, spec))

    mesh_order = None if order == (0, 1) else order
    shard_idx = put(np.arange(ep, dtype=np.int32), spec.ep_shard_idx_pspec)
    weights_args = (
        put(w1_q[held], spec.w1_pspec),
        put(w2_q[held], spec.w2_pspec),
        put(w1_scale[held], spec.w1_scale_pspec),
        put(w2_scale[held], spec.w2_scale_pspec),
    )
    if split > 1:
        weights_args = jax.jit(bridge._split_experts_fn(mesh, split))(
            *weights_args, shard_idx
        )
    moe = bridge._moe_fn(mesh, spec, remote_scatter, mesh_order, split=split)
    out = jax.jit(moe)(
        put(x, spec.act_pspec),
        put(weights, spec.act_pspec),
        put(ids.astype(np.int32), spec.act_pspec),
        *weights_args,
        shard_idx,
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
@pytest.mark.parametrize("split", [1, 2], ids=["whole", "split2"])
@pytest.mark.parametrize("padded", [False, True], ids=["no_padding", "padded"])
def test_replicated_dispatch_matches_tokamax_bitwise(two_devices, padded, split):
    """routing_moe_replicated (one-kernel index glue) against tokamax's own
    replicated-token remote-scatter op on the same operands and plan: the
    same kernels on the same arrays, so the outputs are equal bitwise. With
    expert slices ours takes the whole experts' picks and tokamax's the
    slices' (`_moe_fn`)."""
    from tokamax._src.ops.experimental.routing_moe.layer import modular

    from vllm_torchtpu.kernels import routing_moe_replicated

    ep, local, hidden, inter, topk, rows = 2, 4, 256, 256, 2, 64
    rng = np.random.default_rng(1)
    w1, w1_scale = _quantize_fp8(
        rng.standard_normal((ep * local, hidden, 2 * inter)).astype(np.float32) * 0.1
    )
    w2, w2_scale = _quantize_fp8(
        rng.standard_normal((ep * local, inter, hidden)).astype(np.float32) * 0.1
    )
    x = np.asarray(rng.standard_normal((rows, hidden)) * 0.5, jnp.bfloat16)
    weights, ids = _topk(rng.standard_normal((rows, ep * local)), topk)
    if padded:
        weights[rows // 2 :] = 0.0
    table = np.asarray(bridge._slice_table(None, local, ep, split))
    slice_ids = table[ids].reshape(rows, -1)
    slice_weights = np.repeat(weights, split, axis=1)
    assert routing_moe_replicated.supported(rows, topk, ep * local, ep, split)

    mesh = Mesh(np.asarray(two_devices), (bridge.EP_AXIS_NAME,))
    spec = bridge._moe_spec(mesh, "silu", use_sp=False)

    def put(a, spec):
        return jax.device_put(jnp.asarray(a), NamedSharding(mesh, spec))

    weights_args = (
        put(w1, spec.w1_pspec),
        put(w2, spec.w2_pspec),
        put(w1_scale, spec.w1_scale_pspec),
        put(w2_scale, spec.w2_scale_pspec),
    )
    shard_idx = put(np.arange(ep, dtype=np.int32), spec.ep_shard_idx_pspec)
    if split > 1:
        weights_args = jax.jit(bridge._split_experts_fn(mesh, split))(
            *weights_args, shard_idx
        )

    def picks(w, i):
        return put(w, spec.act_pspec), put(i.astype(np.int32), spec.act_pspec)

    plan = bridge._moe_plan(
        True,
        num_tokens=rows,
        topk=topk * split,
        num_experts=ep * local * split,
        intermediate_size=inter // split,
        split=split,
    )
    ours = jax.jit(
        lambda *a: routing_moe_replicated.routing_moe(
            *a,
            mesh=mesh,
            activation="silu",
            ep_axis=bridge.EP_AXIS_NAME,
            plan=plan,
            split=split,
        )
    )(put(x, spec.act_pspec), *picks(weights, ids), *weights_args, shard_idx)
    args = (
        put(x, spec.act_pspec),
        *picks(slice_weights, slice_ids),
        *weights_args,
        shard_idx,
    )
    theirs = jax.jit(
        lambda *a: modular.routing_moe(
            *a[:7],
            None,
            None,
            mesh=mesh,
            activation="silu",
            tp_axis=None,
            ep_axis=bridge.EP_AXIS_NAME,
            use_sp=False,
            reduce_output=True,
            plan=plan,
            ep_shard_idx=a[7],
        )
    )(*args)
    np.testing.assert_array_equal(
        np.asarray(ours, np.float32), np.asarray(theirs, np.float32)
    )


@pytest.mark.tpu_test
@pytest.mark.parametrize("split", [1, 2], ids=["whole", "split2"])
@pytest.mark.parametrize("padded", [False, True], ids=["no_padding", "padded"])
@pytest.mark.parametrize("rows", [16, 64])
def test_routed_op_matches_the_op_on_the_router_picks(two_devices, padded, split, rows):
    """The op that routes (`_moe_fn` with a router) against the op given the
    picks of the same softmax top-k (`_route_in_op`), on a 2-device mesh: at
    64 rows the dispatch kernel routes, whose weights may differ from the
    unfused ops' by a bf16 ulp; at 16 rows (no dispatch kernel) the op
    routes with the unfused ops, so the outputs are equal bitwise."""
    from vllm_torchtpu.kernels import routing_moe_replicated

    ep, local, hidden, inter, topk = 2, 4, 256, 256, 2
    rng = np.random.default_rng(2)
    w1, w1_scale = _quantize_fp8(
        rng.standard_normal((ep * local, hidden, 2 * inter)).astype(np.float32) * 0.1
    )
    w2, w2_scale = _quantize_fp8(
        rng.standard_normal((ep * local, inter, hidden)).astype(np.float32) * 0.1
    )
    x = np.asarray(rng.standard_normal((rows, hidden)) * 0.5, jnp.bfloat16)
    logits = np.asarray(rng.standard_normal((rows, ep * local)) * 2, jnp.bfloat16)
    padding = np.arange(rows) >= (rows // 2 if padded else rows)
    router = routing_moe_replicated.Router(topk=topk, weights_dtype=jnp.bfloat16)

    mesh = Mesh(np.asarray(two_devices), (bridge.EP_AXIS_NAME,))
    spec = bridge._moe_spec(mesh, "silu", use_sp=False)

    def put(a, spec):
        return jax.device_put(jnp.asarray(a), NamedSharding(mesh, spec))

    shard_idx = put(np.arange(ep, dtype=np.int32), spec.ep_shard_idx_pspec)
    weights_args = (
        put(w1, spec.w1_pspec),
        put(w2, spec.w2_pspec),
        put(w1_scale, spec.w1_scale_pspec),
        put(w2_scale, spec.w2_scale_pspec),
    )
    if split > 1:
        weights_args = jax.jit(bridge._split_experts_fn(mesh, split))(
            *weights_args, shard_idx
        )
    weights, ids = jax.jit(lambda lg, pad: bridge._route_in_op(lg, pad, router, mesh))(
        put(logits, spec.act_pspec), put(padding, spec.act_pspec)
    )
    routed = bridge._moe_fn(mesh, spec, True, None, split=split, router=router)
    plain = bridge._moe_fn(mesh, spec, True, None, split=split)
    got = jax.jit(routed)(
        put(x, spec.act_pspec),
        put(logits, spec.act_pspec),
        put(padding, spec.act_pspec),
        *weights_args,
        shard_idx,
    )
    want = jax.jit(plain)(
        put(x, spec.act_pspec),
        put(weights, spec.act_pspec),
        put(ids, spec.act_pspec),
        *weights_args,
        shard_idx,
    )
    got, want = np.asarray(got, np.float32), np.asarray(want, np.float32)
    np.testing.assert_array_equal(got[padding], 0.0)
    if not routing_moe_replicated.supported(rows, topk, ep * local, ep, split):
        np.testing.assert_array_equal(got, want)
    np.testing.assert_allclose(got, want, rtol=2e-2, atol=2e-2)
    assert np.linalg.norm(got - want) <= 1e-2 * np.linalg.norm(want)


@pytest.mark.tpu_test
@pytest.mark.parametrize("split", [1, 2], ids=["whole", "split2"])
@pytest.mark.parametrize("padded", [False, True], ids=["no_padding", "padded"])
@pytest.mark.parametrize("rows", [2, 64], ids=["one_hot", "counted"])
def test_sharded_tokens_op_matches_tokamax_bitwise(two_devices, padded, split, rows):
    """`_moe_fn` for token-sharded remote scatter (`_sp_routing_moe`: at 64
    rows per rank its group sizes are counted per rank and gathered with the
    picks, at 2 rows one-hot summed after the gather) against tokamax's
    routing_moe on the same picks (the slices' with split > 1), on 2
    devices: the same arrays reach the same kernels, so the outputs are
    equal bitwise."""
    from tokamax._src.ops.experimental.routing_moe.layer import modular

    ep, local, hidden, inter, topk = 2, 4, 256, 256, 2
    rng = np.random.default_rng(3)
    w1, w1_scale = _quantize_fp8(
        rng.standard_normal((ep * local, hidden, 2 * inter)).astype(np.float32) * 0.1
    )
    w2, w2_scale = _quantize_fp8(
        rng.standard_normal((ep * local, inter, hidden)).astype(np.float32) * 0.1
    )
    tokens = ep * rows
    x = np.asarray(rng.standard_normal((tokens, hidden)) * 0.5, jnp.bfloat16)
    weights, ids = _topk(rng.standard_normal((tokens, ep * local)), topk)
    if padded:
        weights[rows // 2 : rows] = 0.0
    table = np.asarray(bridge._slice_table(None, local, ep, split))
    slice_ids = table[ids].reshape(tokens, -1)
    counted = rows * topk * split >= ep * local * split
    assert counted == (rows == 64)
    slice_weights = np.repeat(weights, split, axis=1)

    mesh = Mesh(np.asarray(two_devices), (bridge.EP_AXIS_NAME,))
    spec = bridge._moe_spec(mesh, "silu", use_sp=True)

    def put(a, spec):
        return jax.device_put(jnp.asarray(a), NamedSharding(mesh, spec))

    weights_args = (
        put(w1, spec.w1_pspec),
        put(w2, spec.w2_pspec),
        put(w1_scale, spec.w1_scale_pspec),
        put(w2_scale, spec.w2_scale_pspec),
    )
    shard_idx = put(np.arange(ep, dtype=np.int32), spec.ep_shard_idx_pspec)
    if split > 1:
        weights_args = jax.jit(bridge._split_experts_fn(mesh, split))(
            *weights_args, shard_idx
        )
    ours = jax.jit(bridge._moe_fn(mesh, spec, True, None, split=split))(
        put(x, spec.act_pspec),
        put(weights, spec.act_pspec),
        put(ids.astype(np.int32), spec.act_pspec),
        *weights_args,
        shard_idx,
    )
    plan = bridge._moe_plan(
        True,
        num_tokens=tokens,
        topk=topk * split,
        num_experts=ep * local * split,
        intermediate_size=inter // split,
        split=split,
    )
    theirs = jax.jit(
        lambda *a: modular.routing_moe(
            *a[:7],
            None,
            None,
            mesh=mesh,
            activation="silu",
            tp_axis=None,
            ep_axis=bridge.EP_AXIS_NAME,
            use_sp=True,
            reduce_output=True,
            plan=plan,
            ep_shard_idx=a[7],
        )
    )(
        put(x, spec.act_pspec),
        put(slice_weights, spec.act_pspec),
        put(slice_ids.astype(np.int32), spec.act_pspec),
        *weights_args,
        shard_idx,
    )
    np.testing.assert_array_equal(
        np.asarray(ours, np.float32), np.asarray(theirs, np.float32)
    )


def _moe_operands(rng, ep, local, hidden, inter):
    w1, w1_scale = _quantize_fp8(
        rng.standard_normal((ep * local, hidden, 2 * inter)).astype(np.float32) * 0.1
    )
    w2, w2_scale = _quantize_fp8(
        rng.standard_normal((ep * local, inter, hidden)).astype(np.float32) * 0.1
    )
    return w1, w2, w1_scale, w2_scale


def _put_weights(mesh, spec, split, operands):
    def put(a, spec):
        return jax.device_put(jnp.asarray(a), NamedSharding(mesh, spec))

    ep = mesh.shape[bridge.EP_AXIS_NAME]
    shard_idx = put(np.arange(ep, dtype=np.int32), spec.ep_shard_idx_pspec)
    w1, w2, w1_scale, w2_scale = operands
    weights = (
        put(w1, spec.w1_pspec),
        put(w2, spec.w2_pspec),
        put(w1_scale, spec.w1_scale_pspec),
        put(w2_scale, spec.w2_scale_pspec),
    )
    if split > 1:
        weights = jax.jit(bridge._split_experts_fn(mesh, split))(*weights, shard_idx)
    return put, weights, shard_idx


@pytest.mark.parametrize("shared", [None, "shared", "shared_norm"])
def test_counted_op_takes_and_returns_the_counts(shared):
    """torch_tpu builds the op's schema from the exported function's
    signature: the counted op takes the counts and the layer's first row in
    them right after ep_shard_idx and returns the counts after the rows."""
    from vllm_torchtpu.kernels import routing_moe_replicated

    mesh = SimpleNamespace(shape={bridge.EP_AXIS_NAME: 2})
    spec = SimpleNamespace(use_sp=False)
    kw = {"router": routing_moe_replicated.Router(topk=2, weights_dtype=jnp.bfloat16)}
    if shared:
        kw["shared_expert"] = True
    if shared == "shared_norm":
        kw["norm_eps"] = 1e-6
    plain = inspect.signature(bridge._moe_fn(mesh, spec, True, None, **kw))
    counted = inspect.signature(
        bridge._moe_fn(mesh, spec, True, None, count_streams=True, **kw)
    )
    names = list(plain.parameters)
    names[bridge._COUNTS_POSITION : bridge._COUNTS_POSITION] = [
        "eplb_counts",
        "eplb_row",
    ]
    assert list(counted.parameters) == names
    assert names[bridge._COUNTS_POSITION - 1] == "ep_shard_idx"
    assert all(p.annotation is jax.Array for p in counted.parameters.values())
    rows = plain.return_annotation
    rows = rows.__args__ if getattr(rows, "__origin__", None) is tuple else (rows,)
    assert counted.return_annotation == tuple[(*rows, jax.Array)]


@pytest.mark.parametrize(
    "ep,split,local", [(32, 2, 16), (8, 2, 4), (8, 4, 2), (4, 1, 8)]
)
def test_first_slices_are_the_first_slots_of_each_group(ep, split, local):
    """The token-sharded counted op reads each expert's first slice's rows as
    a static slice of the slices' group sizes: `_slice_table` must put every
    expert's first slice in the first split * local slots of its group's
    block, in expert order."""
    table = bridge._slice_table(None, local, ep, split)
    slots = np.arange(ep * local * split)
    first = slots.reshape(ep // split, split, -1)[:, 0].reshape(-1)
    np.testing.assert_array_equal(first, [t[0] for t in table])


@pytest.mark.tpu_test
@pytest.mark.parametrize("split", [1, 2], ids=["whole", "split2"])
@pytest.mark.parametrize("rows", [2, 64], ids=["one_hot", "counted"])
def test_counted_sharded_op_adds_row_tiles(two_devices, split, rows):
    """The token-sharded op with count_streams: the same rows as the op
    without, and the counts (two layers', the call's the second) with every
    rank's row tiles per whole expert added in the second layer's prefill
    half, the rest untouched."""
    # Counts come in whole lane rows of experts.
    ep, local, hidden, inter, topk = 2, 64, 256, 256, 2
    rng = np.random.default_rng(5)
    tokens = ep * rows
    x = np.asarray(rng.standard_normal((tokens, hidden)) * 0.5, jnp.bfloat16)
    weights, ids = _topk(rng.standard_normal((tokens, ep * local)), topk)
    mesh = Mesh(np.asarray(two_devices), (bridge.EP_AXIS_NAME,))
    spec = bridge._moe_spec(mesh, "silu", use_sp=True)
    put, w, shard_idx = _put_weights(
        mesh, spec, split, _moe_operands(rng, ep, local, hidden, inter)
    )
    # Whole experts' picks: the op expands them to the slices.
    args = (
        put(x, spec.act_pspec),
        put(weights, spec.act_pspec),
        put(ids.astype(np.int32), spec.act_pspec),
        *w,
        shard_idx,
    )
    layer_rows = 2 * ep * local // 128
    counts = rng.integers(0, 100, (2 * layer_rows, 128)).astype(np.int32)
    row = np.array([layer_rows], np.int32)
    plain = jax.jit(bridge._moe_fn(mesh, spec, True, None, split=split))(*args)
    out, updated = jax.jit(
        bridge._moe_fn(mesh, spec, True, None, split=split, count_streams=True)
    )(*args, put(counts, PartitionSpec()), put(row, PartitionSpec()))
    np.testing.assert_array_equal(
        np.asarray(out, np.float32), np.asarray(plain, np.float32)
    )
    plan = bridge._moe_plan(
        True,
        num_tokens=tokens,
        topk=topk * split,
        num_experts=ep * local * split,
        intermediate_size=inter // split,
        split=split,
    )
    tile = plan.gmm_plan.tile_m or inter // split // 16
    rows_per_expert = np.bincount(ids.reshape(-1), minlength=ep * local)
    want = counts.reshape(2, 2, -1).copy()
    want[1, 1] += -(-rows_per_expert // tile)
    np.testing.assert_array_equal(np.asarray(updated), want.reshape(counts.shape))


@pytest.mark.tpu_test
@pytest.mark.parametrize("split", [1, 2], ids=["whole", "split2"])
def test_counted_routed_op_adds_picked_experts(two_devices, split):
    """The routing op with count_streams: the same rows as without, and the
    counts (two layers', the call's the second) with one added in the second
    layer's decode half per expert a real (unpadded) token picked, the rest
    untouched."""
    from vllm_torchtpu.kernels import routing_moe_replicated

    # The dispatch kernel counts whole lane rows of experts.
    ep, local, hidden, inter, topk, rows = 2, 64, 256, 256, 2, 64
    rng = np.random.default_rng(6)
    x = np.asarray(rng.standard_normal((rows, hidden)) * 0.5, jnp.bfloat16)
    logits = np.asarray(rng.standard_normal((rows, ep * local)) * 2, jnp.bfloat16)
    padding = np.arange(rows) >= rows // 2
    router = routing_moe_replicated.Router(topk=topk, weights_dtype=jnp.bfloat16)
    mesh = Mesh(np.asarray(two_devices), (bridge.EP_AXIS_NAME,))
    spec = bridge._moe_spec(mesh, "silu", use_sp=False)
    put, w, shard_idx = _put_weights(
        mesh, spec, split, _moe_operands(rng, ep, local, hidden, inter)
    )
    args = (
        put(x, spec.act_pspec),
        put(logits, spec.act_pspec),
        put(padding, spec.act_pspec),
        *w,
        shard_idx,
    )
    layer_rows = 2 * ep * local // 128
    counts = rng.integers(0, 100, (2 * layer_rows, 128)).astype(np.int32)
    row = np.array([layer_rows], np.int32)
    routed = bridge._moe_fn(mesh, spec, True, None, split=split, router=router)
    plain = jax.jit(routed)(*args)
    counted = bridge._moe_fn(
        mesh, spec, True, None, split=split, router=router, count_streams=True
    )
    out, updated = jax.jit(counted)(
        *args, put(counts, PartitionSpec()), put(row, PartitionSpec())
    )
    np.testing.assert_array_equal(
        np.asarray(out, np.float32), np.asarray(plain, np.float32)
    )
    _, ids = jax.jit(lambda lg, pad: bridge._route_in_op(lg, pad, router, mesh))(
        put(logits, spec.act_pspec), put(padding, spec.act_pspec)
    )
    want = counts.reshape(2, 2, -1).copy()
    want[1, 0, np.unique(np.asarray(ids)[~padding])] += 1
    np.testing.assert_array_equal(np.asarray(updated), want.reshape(counts.shape))


@pytest.mark.tpu_test
def test_swap_slots_fn_trades_the_planned_slots(two_devices):
    """On a 2-device mesh (two groups of one device), a round of the swap
    trades slot slots[g] of each group with its partner's; an idle round
    moves nothing."""
    ep, slots = 2, 4
    mesh = Mesh(np.asarray(two_devices), (bridge.EP_AXIS_NAME,))
    sharded = NamedSharding(mesh, PartitionSpec(bridge.EP_AXIS_NAME))
    replicated = NamedSharding(mesh, PartitionSpec())
    w = np.arange(ep * slots * 3, dtype=np.float32).reshape(ep * slots, 3)
    fn = jax.jit(bridge._swap_slots_fn(mesh, 1, (1, 1)))
    plan_slots = np.array([[1, 3], [0, 0]], np.int32)  # round 2 idle
    plan_active = np.array([[1, 1], [0, 0]], np.int32)
    got = fn(
        jax.device_put(w, sharded),
        jax.device_put(np.arange(ep, dtype=np.int32), sharded),
        jax.device_put(plan_slots, replicated),
        jax.device_put(plan_active, replicated),
    )
    want = w.copy()
    want[1], want[slots + 3] = w[slots + 3], w[1]
    np.testing.assert_array_equal(np.asarray(got), want)


@pytest.mark.tpu_test
@pytest.mark.parametrize("split", [1, 2], ids=["whole", "split2"])
@pytest.mark.parametrize("padded", [False, True], ids=["no_padding", "padded"])
@pytest.mark.parametrize("counted", [False, True], ids=["plain", "counted"])
@pytest.mark.parametrize("one_shard", [False, True], ids=["spread", "one_shard"])
def test_fused_front_matches_the_separate_kernels_bitwise(
    two_devices, padded, split, counted, one_shard
):
    """The routing op with input_pack, the dispatch and routing_gmm in one
    kernel (`_routed_front`) against the same op as three kernels, on a
    2-device mesh: the same arithmetic on the same arrays, so the outputs
    and the counts are equal bitwise. one_shard: every pick goes to shard 0's
    experts, so with whole experts shard 1 runs no grid step (and starts no
    weight prefetch)."""
    from vllm_torchtpu.kernels import routing_moe_replicated

    # Counts come in whole lane rows of experts.
    ep, local, hidden, inter, topk, rows = 2, 64, 256, 256, 2, 64
    rng = np.random.default_rng(8)
    x = np.asarray(rng.standard_normal((rows, hidden)) * 0.5, jnp.bfloat16)
    logits = rng.standard_normal((rows, ep * local)) * 2
    if one_shard:
        logits[:, :local] += 100.0
    logits = np.asarray(logits, jnp.bfloat16)
    padding = np.arange(rows) >= (rows // 2 if padded else rows)
    router = routing_moe_replicated.Router(topk=topk, weights_dtype=jnp.bfloat16)
    assert routing_moe_replicated.supported(rows, topk, ep * local, ep, split)
    mesh = Mesh(np.asarray(two_devices), (bridge.EP_AXIS_NAME,))
    spec = bridge._moe_spec(mesh, "silu", use_sp=False)
    put, w, shard_idx = _put_weights(
        mesh, spec, split, _moe_operands(rng, ep, local, hidden, inter)
    )
    plan = bridge._moe_plan(
        True,
        num_tokens=rows,
        topk=topk * split,
        num_experts=ep * local * split,
        intermediate_size=inter // split,
        split=split,
    )
    # Two layers' counts, the call's the second.
    layer_rows = 2 * ep * local // 128
    counts = rng.integers(0, 100, (2 * layer_rows, 128)).astype(np.int32)
    args = (
        put(x, spec.act_pspec),
        put(logits, spec.act_pspec),
        put(padding, spec.act_pspec),
        *w,
        shard_idx,
    )
    if counted:
        row = np.array([layer_rows], np.int32)
        args += (put(counts, PartitionSpec()), put(row, PartitionSpec()))

    def op(fused_front):
        def run(*a):
            return routing_moe_replicated.routing_moe(
                *a[:8],
                mesh=mesh,
                activation="silu",
                ep_axis=bridge.EP_AXIS_NAME,
                plan=plan,
                split=split,
                router=router,
                counts=a[8] if counted else None,
                counts_row=a[9] if counted else None,
                fused_front=fused_front,
            )

        return jax.jit(run)

    fused, separate = op(True), op(False)
    assert "routing_moe_dispatch" not in fused.lower(*args).as_text()
    assert "routing_moe_dispatch" in separate.lower(*args).as_text()
    got, want = fused(*args), separate(*args)
    if counted:
        np.testing.assert_array_equal(np.asarray(got[1]), np.asarray(want[1]))
        updated = np.asarray(got[1])
        np.testing.assert_array_equal(updated[:layer_rows], counts[:layer_rows])
        assert not np.array_equal(updated[layer_rows:], counts[layer_rows:])
        got, want = got[0], want[0]
    got, want = np.asarray(got, np.float32), np.asarray(want, np.float32)
    np.testing.assert_array_equal(got[padding], 0.0)
    np.testing.assert_array_equal(got, want)


def test_swap_ops_of_different_pairings_have_different_names():
    """Each group pairing's swap is its own op: ops registered under one name
    share a dispatch entry, so one pairing's would run for all."""
    names = []

    def jax_op(name, fn, **_kwargs):
        names.append(name)
        return SimpleNamespace(name=name)

    bridge._build_swap_op.cache_clear()
    with patch.object(bridge.pallas, "jax_op", jax_op):
        # Hashable, as functools.cache needs.
        mesh = type("Mesh", (), {"shape": {bridge.EP_AXIS_NAME: 32}})()
        for mask in range(1, 16):
            bridge._build_swap_op(mesh, 2, (mask,), "w13_weight")
        bridge._build_swap_op(mesh, 2, (1,), "w2_weight")
    bridge._build_swap_op.cache_clear()
    assert len(set(names)) == len(names) == 16
