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
from tokamax._src.ops.experimental.routing_moe.layer import plan as tk_plan

import vllm_torchtpu.envs as envs
from vllm_torchtpu.kernels import routing_moe as routing_moe_kernels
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
@pytest.mark.parametrize("fast_metadata", [False, True], ids=["std_meta", "fast_meta"])
@pytest.mark.parametrize(
    "sparse_output_reduce", [False, True], ids=["dense_combine", "sparse_combine"]
)
def test_op_body_matches_a_reference(
    two_devices,
    use_sp,
    order,
    moe_plan,
    padded,
    fast_metadata,
    sparse_output_reduce,
):
    """The function _build_op exports, on a 2-device EP mesh with operands laid
    out by tokamax's specs, against a float32 reference. Covers both token
    layouts, the relabelling for a mesh that holds the EP ranks out of order,
    both scatter modes, a lowered routing_gmm VMEM budget, padded rows
    that reach the op with zero weights, and fast-metadata/sparse-combine."""
    ep, local, hidden, inter, topk = 2, 4, 256, 256, 2
    # fast_metadata switches 1-D sort_key_val calls with >= 1024 elements.
    rows = 512 if fast_metadata else 16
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

    orig_sort = bridge._FastMetaLaxProxy.sort_key_val
    sort_unstable_calls = 0

    def _spy_sort(self, keys, values, *args, **kwargs):
        nonlocal sort_unstable_calls
        before = self._hits["sort_key_val"]
        out_sort = orig_sort(self, keys, values, *args, **kwargs)
        sort_unstable_calls += self._hits["sort_key_val"] - before
        return out_sort

    orig_make_sparse = bridge._make_sparse_output_reduce_kernel
    sparse_kernel_calls = 0

    def _spy_make_sparse(tk_or):
        kernel = orig_make_sparse(tk_or)

        def _wrapped_sparse_kernel(*args, **kwargs):
            nonlocal sparse_kernel_calls
            sparse_kernel_calls += 1
            return kernel(*args, **kwargs)

        return _wrapped_sparse_kernel

    with (
        patch.object(envs, "TPU_MOE_FAST_METADATA", fast_metadata),
        patch.object(envs, "TPU_MOE_OUTPUT_REDUCE_SPARSE", sparse_output_reduce),
        patch.object(bridge._FastMetaLaxProxy, "sort_key_val", _spy_sort),
        patch.object(
            bridge, "_make_sparse_output_reduce_kernel", side_effect=_spy_make_sparse
        ),
    ):
        moe = bridge._moe_fn(
            mesh,
            spec,
            moe_plan,
            None if order == (0, 1) else order,
            fast_metadata=envs.TPU_MOE_FAST_METADATA,
            sparse_output_reduce=envs.TPU_MOE_OUTPUT_REDUCE_SPARSE,
        )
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
    if fast_metadata:
        assert sort_unstable_calls >= 1
    else:
        assert sort_unstable_calls == 0
    if sparse_output_reduce:
        assert sparse_kernel_calls >= 1
    else:
        assert sparse_kernel_calls == 0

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
@pytest.mark.parametrize(
    ("batch_size", "in_cols", "dim_size"),
    [
        pytest.param(5, 256, 256, id="batch_lt_tile_rows"),
        pytest.param(13, 256, 256, id="non_mult_tile_or_8"),
        pytest.param(37, 512, 512, id="multi_tile_non_mult_8_multi_block"),
        pytest.param(13, 384, 256, id="wider_input_sliced_to_dim_size"),
    ],
)
def test_dequant_input_pack_matches_tokamax_input_pack(
    two_devices, batch_size, in_cols, dim_size
):
    """Pallas dequant_input_pack matches tokamax input_pack on bf16 input.

    Tokamax's InputPackConfig rejects odd multiples of 128 for bfloat16 output
    (dim_size must be divisible by packing * num_lanes = 256), so hidden sizes
    tested here are multiples of 256.
    """
    dev = two_devices[0]
    rng = np.random.default_rng(2)
    x_raw = rng.standard_normal((batch_size, dim_size)).astype(np.float32) * 0.5
    amax = np.maximum(np.abs(x_raw).max(axis=1, keepdims=True), 1e-12)
    scale_np = (amax / float(jnp.finfo(jnp.float8_e4m3fn).max)).astype(np.float32)
    x_f8_np = np.asarray(x_raw / scale_np, jnp.float8_e4m3fn)
    if in_cols > dim_size:
        x_q_np = np.full(
            (batch_size, in_cols),
            np.asarray(
                jax.lax.bitcast_convert_type(jnp.float8_e4m3fn(127.0), jnp.uint8)
            ),
            dtype=np.uint8,
        )
        x_q_np[:, :dim_size] = np.asarray(
            jax.lax.bitcast_convert_type(jnp.asarray(x_f8_np), jnp.uint8)
        )
        x_q = jax.device_put(jnp.asarray(x_q_np), dev)
    else:
        x_q = jax.device_put(
            jax.lax.bitcast_convert_type(jnp.asarray(x_f8_np), jnp.uint8), dev
        )
    x_scale = jax.device_put(jnp.asarray(scale_np), dev)
    x_bf16_ref = jax.device_put(
        jnp.asarray(x_f8_np.astype(np.float32) * scale_np, jnp.bfloat16), dev
    )
    out_format = tk_out_format.ActivationFormat(dtype=jnp.bfloat16, quant=None)
    want = bridge.tk_modular.pack.input_pack(x_bf16_ref, out_format)
    got = routing_moe_kernels.dequant_input_pack(
        x_q, x_scale, out_format, dim_size=dim_size
    )
    assert got.spec == want.spec
    assert got.data.shape == want.data.shape
    np.testing.assert_allclose(
        np.asarray(got.data, np.float32),
        np.asarray(want.data, np.float32),
        rtol=1e-2,
        atol=1e-3,
    )


@pytest.mark.tpu_test
def test_moe_dq_fn_matches_reference(two_devices):
    """_moe_dq_fn runs _routing_moe_local with fused dequant_input_pack."""
    ep, local, hidden, inter, topk = 2, 4, 256, 256, 2
    rows = 13  # Not a multiple of tile_rows or 8.
    rng = np.random.default_rng(3)
    w1 = rng.standard_normal((ep * local, hidden, 2 * inter)).astype(np.float32) * 0.1
    w2 = rng.standard_normal((ep * local, inter, hidden)).astype(np.float32) * 0.1
    w1_q, w1_scale = _quantize_fp8(w1)
    w2_q, w2_scale = _quantize_fp8(w2)

    x_raw = rng.standard_normal((rows, hidden)).astype(np.float32) * 0.5
    amax = np.maximum(np.abs(x_raw).max(axis=1, keepdims=True), 1e-12)
    x_scale_np = (amax / float(jnp.finfo(jnp.float8_e4m3fn).max)).astype(np.float32)
    x_f8_np = np.asarray(x_raw / x_scale_np, jnp.float8_e4m3fn)
    x_q_np = np.asarray(jax.lax.bitcast_convert_type(jnp.asarray(x_f8_np), jnp.uint8))
    x_deq = x_f8_np.astype(np.float32) * x_scale_np

    gating = rng.standard_normal((rows, ep * local)).astype(np.float32)
    weights, ids = _topk(gating, topk)
    pad = np.arange(rows) < 4
    weights[pad] = 0.0

    mesh = Mesh(np.asarray(two_devices), (bridge.EP_AXIS_NAME,))
    spec = bridge._moe_spec(mesh, "silu", False, reduce_output=False)

    def put(a, pspec):
        return jax.device_put(jnp.asarray(a), NamedSharding(mesh, pspec))

    orig_dq_kernel = routing_moe_kernels.dequant_input_pack_kernel
    dq_kernel_calls = 0

    def _spy_dq_kernel(*args, **kwargs):
        nonlocal dq_kernel_calls
        dq_kernel_calls += 1
        return orig_dq_kernel(*args, **kwargs)

    moe_dq = bridge._moe_dq_fn(mesh, spec, None, None, hidden_size=hidden)
    with patch.object(
        routing_moe_kernels, "dequant_input_pack_kernel", side_effect=_spy_dq_kernel
    ):
        out = jax.jit(moe_dq)(
            put(x_q_np, spec.act_pspec),
            put(x_scale_np, spec.act_pspec),
            put(weights, spec.act_pspec),
            put(ids.astype(np.int32), spec.act_pspec),
            put(w1_q, spec.w1_pspec),
            put(w2_q, spec.w2_pspec),
            put(w1_scale, spec.w1_scale_pspec),
            put(w2_scale, spec.w2_scale_pspec),
            put(np.arange(ep, dtype=np.int32), spec.ep_shard_idx_pspec),
        )
    assert dq_kernel_calls >= 1

    w1_deq = w1_q.astype(np.float32) * w1_scale[:, 0]
    w2_deq = w2_q.astype(np.float32) * w2_scale[:, 0]
    want = _reference_moe(x_deq, weights, ids, w1_deq, w2_deq)
    got = np.asarray(out, np.float32).reshape(ep, rows, hidden).sum(axis=0)
    np.testing.assert_array_equal(got[pad], 0.0)
    assert np.linalg.norm(got - want) / np.linalg.norm(want) < 5e-2
    np.testing.assert_allclose(got, want, rtol=1e-1, atol=1e-1)


@pytest.mark.tpu_test
def test_sparse_output_reduce_kernel_matches_tokamax_original(two_devices):
    """Our copied sparse combine._kernel matches tokamax's original kernel."""
    dev = two_devices[0]
    num_tokens, topk, hidden = 16, 4, 256
    rng = np.random.default_rng(1)
    rows_2d = jnp.asarray(
        rng.standard_normal((num_tokens * topk, hidden)) * 0.25, jnp.bfloat16
    )
    rows_2d = jax.device_put(rows_2d, dev)
    rows_packed = bridge.tk_modular.pack.input_pack(
        rows_2d,
        out_format=tk_out_format.ActivationFormat(dtype=jnp.bfloat16, quant=None),
    )

    weights_np = np.abs(rng.standard_normal((num_tokens, topk))).astype(np.float32)
    # Exercise +0.0, -0.0, and span == 0 padded tokens.
    weights_np[0, :] = 0.0
    weights_np[1, 0] = -0.0
    weights_np[1, 2] = 0.0
    weights_np[2, 1:3] = -0.0
    weights = jax.device_put(jnp.asarray(weights_np, jnp.bfloat16), dev)
    topk_indices = jax.device_put(
        jnp.broadcast_to(jnp.arange(topk, dtype=jnp.int32), (num_tokens, topk)),
        dev,
    )

    tk_combine = bridge.tk_modular.combine
    tk_combine.output_reduce_unpack.clear_cache()
    orig_out = np.asarray(
        tk_combine.output_reduce_unpack(rows_packed, weights, topk_indices, 0, topk),
        np.float32,
    )
    orig_make_sparse = bridge._make_sparse_output_reduce_kernel
    sparse_kernel_calls = 0

    def _spy_make_sparse(tk_or):
        kernel = orig_make_sparse(tk_or)

        def _wrapped_sparse_kernel(*args, **kwargs):
            nonlocal sparse_kernel_calls
            sparse_kernel_calls += 1
            return kernel(*args, **kwargs)

        return _wrapped_sparse_kernel

    with (
        patch.object(
            bridge, "_make_sparse_output_reduce_kernel", side_effect=_spy_make_sparse
        ),
        bridge._tokamax_output_reduce_sparse_ctx(),
    ):
        sparse_out = np.asarray(
            tk_combine.output_reduce_unpack(
                rows_packed, weights, topk_indices, 0, topk
            ),
            np.float32,
        )
    assert sparse_kernel_calls >= 1
    np.testing.assert_allclose(sparse_out, orig_out, rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(sparse_out[0], 0.0)


def test_fast_metadata_ctx_switches_only_large_1d_sort_is_stable():
    seen = []

    class _FakeLax:
        def sort_key_val(self, keys, values, *args, **kwargs):
            seen.append((keys.size, kwargs.get("is_stable")))
            return keys, values

    orig_jax = bridge.tk_modular.jax
    fake_orig = SimpleNamespace(lax=_FakeLax())
    with patch.object(bridge.tk_modular, "jax", fake_orig):
        with bridge._tokamax_fast_metadata_ctx():
            bridge.tk_modular.jax.lax.sort_key_val(
                jnp.zeros((2048,), dtype=jnp.int32),
                jnp.zeros((2048,), dtype=jnp.int32),
                is_stable=True,
            )
            bridge.tk_modular.jax.lax.sort_key_val(
                jnp.zeros((512,), dtype=jnp.int32),
                jnp.zeros((512,), dtype=jnp.int32),
                is_stable=True,
            )
        assert bridge.tk_modular.jax is fake_orig
    assert bridge.tk_modular.jax is orig_jax
    assert seen == [(2048, False), (512, True)]


def test_sparse_output_reduce_ctx_arms_and_restores_combine_kernel():
    tk_combine = getattr(bridge.tk_modular, "combine", None)
    assert tk_combine is not None
    orig_kernel = tk_combine._kernel
    with patch.object(
        tk_combine.output_reduce_unpack, "clear_cache"
    ) as clear_cache_mock:
        with bridge._tokamax_output_reduce_sparse_ctx():
            assert tk_combine._kernel is not orig_kernel
            assert clear_cache_mock.call_count == 1
        assert tk_combine._kernel is orig_kernel
        assert clear_cache_mock.call_count == 2

    with patch.object(
        tk_combine.output_reduce_unpack,
        "clear_cache",
        side_effect=[RuntimeError("boom"), None],
    ) as clear_cache_mock:
        with (
            pytest.raises(RuntimeError, match="boom"),
            bridge._tokamax_output_reduce_sparse_ctx(),
        ):
            pass
        assert tk_combine._kernel is orig_kernel
        assert clear_cache_mock.call_count == 2

    with (
        patch.object(tk_combine, "_kernel", None),
        bridge._tokamax_output_reduce_sparse_ctx(),
    ):
        assert tk_combine._kernel is None


def test_fast_metadata_ctx_warns_when_missing_or_zero_hits():
    with (
        patch.object(bridge.tk_modular, "jax", None),
        patch.object(bridge.logger, "warning_once") as warn_mock,
        bridge._tokamax_fast_metadata_ctx(),
    ):
        pass
    warn_mock.assert_called_once()
    msg = warn_mock.call_args.args[0] % warn_mock.call_args.args[1:]
    assert "TPU_MOE_FAST_METADATA=1" in msg
    assert "sort_key_val=0" in msg

    class _FakeLax:
        def sort_key_val(self, keys, values, *args, **kwargs):
            return keys, values

    fake_orig = SimpleNamespace(lax=_FakeLax())
    with (
        patch.object(bridge.tk_modular, "jax", fake_orig),
        patch.object(bridge.logger, "warning_once") as warn_mock,
        bridge._tokamax_fast_metadata_ctx(),
    ):
        bridge.tk_modular.jax.lax.sort_key_val(
            jnp.zeros((512,), dtype=jnp.int32),
            jnp.zeros((512,), dtype=jnp.int32),
            is_stable=True,
        )
    warn_mock.assert_called_once()
    msg = warn_mock.call_args.args[0] % warn_mock.call_args.args[1:]
    assert "TPU_MOE_FAST_METADATA=1" in msg
    assert "sort_key_val=0" in msg


def test_build_op_and_dq_op_plumb_fast_metadata_and_sparse_flags():
    moe_fn = MagicMock(return_value="moe")
    jax_op = MagicMock(side_effect=lambda name, *_a, **_kw: MagicMock(op_name=name))
    with (
        patch.object(bridge, "_moe_spec", return_value=MagicMock()),
        patch.object(bridge, "_moe_fn", moe_fn),
        patch.object(bridge.pallas, "jax_op", jax_op),
    ):
        bridge._build_op.cache_clear()
        op_default = bridge._build_op(
            "m1", "silu", None, False, True, None, False, False
        )
        op_both = bridge._build_op("m1", "silu", None, False, True, None, True, True)
        assert op_default is not op_both
        assert op_default is bridge._build_op(
            "m1", "silu", None, False, True, None, False, False
        )
        assert op_both is bridge._build_op(
            "m1", "silu", None, False, True, None, True, True
        )
        bridge._build_op.cache_clear()
    assert jax_op.call_args_list[0].args[0].endswith("_sp")
    assert jax_op.call_args_list[1].args[0].endswith("_sp_fastmeta_sparse")
    assert moe_fn.call_args_list[1].kwargs == {
        "fast_metadata": True,
        "sparse_output_reduce": True,
    }

    seen = []
    with (
        patch.object(envs, "TPU_MOE_FAST_METADATA", True),
        patch.object(envs, "TPU_MOE_OUTPUT_REDUCE_SPARSE", True),
    ):
        _prebuild(_layer(), build_op=lambda *args, **kw: seen.append(args) or "op")
    assert seen[0][6:] == (True, True)


@pytest.mark.parametrize(
    ("batch_size", "in_cols", "dim_size", "tile_rows", "want_rows"),
    [
        pytest.param(5, 256, 256, 16, 16, id="lt_tile_rows"),
        pytest.param(13, 384, 256, 16, 16, id="wider_input_lt_tile"),
        pytest.param(37, 256, 256, 16, 40, id="gt_tile_rows_non_mult_sublanes"),
        pytest.param(40, 256, 256, 16, 40, id="gt_tile_rows_sublane_aligned"),
    ],
)
def test_dequant_input_pack_pads_rows_and_slices_cols_in_bounds(
    batch_size, in_cols, dim_size, tile_rows, want_rows
):
    """dequant_input_pack pads HBM inputs to cover every sublane-rounded DMA."""
    real_pack = bridge.tk_modular.pack
    tpu_info = tk_tpu_info.ExtendedTpuInfo.from_chip(pltpu.ChipVersion.TPU_7X)
    num_sublanes = tpu_info.num_sublanes
    num_lanes = tpu_info.num_lanes
    captured_inputs = []
    captured_kernel_fn = []

    def _fake_pl_kernel(fn, *, out_type, **_kw):
        captured_kernel_fn.append(fn)

        def _run(x_q_in, x_s_2d):
            captured_inputs.append((x_q_in, x_s_2d))
            return jnp.zeros(out_type.shape, out_type.dtype)

        return _run

    x_q = jnp.arange(batch_size * in_cols, dtype=jnp.int8).reshape(batch_size, in_cols)
    x_s = jnp.ones((batch_size, 1), dtype=jnp.float32)
    out_format = tk_out_format.ActivationFormat(dtype=jnp.bfloat16, quant=None)
    orig_cfg_create = real_pack.config.InputPackConfig.create

    def _cfg_with_tile_rows(*args, **kwargs):
        cfg = orig_cfg_create(*args, **kwargs)
        num_tiles = -(-batch_size // tile_rows)
        # Ensure num_active_buffers == num_tiles so the prologue executes
        # copy_in for every tile (including tail tiles) with pl.loop stubbed.
        num_buffers = max(cfg.plan.num_buffers, num_tiles)
        plan = SimpleNamespace(
            tile_rows=tile_rows,
            num_buffers=num_buffers,
            vmem_limit_bytes=cfg.plan.vmem_limit_bytes,
        )
        return SimpleNamespace(
            spec=cfg.spec,
            plan=plan,
            tpu_info=tpu_info,
            num_tiles=num_tiles,
            num_active_buffers=min(num_buffers, num_tiles),
            kernel_name=cfg.kernel_name,
        )

    with (
        patch.object(
            real_pack.extended_tpu_info, "get_extended_tpu_info", return_value=tpu_info
        ),
        patch.object(
            real_pack.config.InputPackConfig, "create", side_effect=_cfg_with_tile_rows
        ),
        patch.object(routing_moe_kernels.pl, "kernel", side_effect=_fake_pl_kernel),
    ):
        routing_moe_kernels.dequant_input_pack(x_q, x_s, out_format, dim_size=dim_size)

    (x_q_in, x_s_2d) = captured_inputs[0]
    assert x_q_in.shape == (want_rows, in_cols)
    assert x_s_2d.shape == (want_rows, num_lanes)
    if batch_size == want_rows:
        assert x_q_in is x_q
    else:
        assert np.all(np.asarray(x_q_in[batch_size:]) == 0)
        assert np.all(np.asarray(x_s_2d[batch_size:]) == 0)

    # Check copy_in DMA slices stay strictly within padded HBM bounds and slice
    # trailing columns when in_cols != dim_size.
    class _FakeIndexedRef:
        def __init__(self, shape, idx, name):
            self.shape = shape
            self.idx = idx
            self.name = name

    class _FakeRef:
        def __init__(self, shape, name=""):
            self.shape = shape
            self.name = name

        @property
        def at(self):
            shape = self.shape
            name = self.name

            class _At:
                def __getitem__(self, idx):
                    return _FakeIndexedRef(shape, idx, name)

            return _At()

    copies = []

    class _FakeCopy:
        def start(self, **_kw):
            return None

        def wait(self):
            return None

    def _fake_async_copy(src, dst, _sem):
        copies.append((src, dst))
        return _FakeCopy()

    cfg = captured_kernel_fn[0].keywords["cfg"]
    in_q_ref = _FakeRef(x_q_in.shape, name="in_q")
    in_s_ref = _FakeRef(x_s_2d.shape, name="in_s")
    with (
        patch.object(
            routing_moe_kernels.pltpu, "make_async_copy", side_effect=_fake_async_copy
        ),
        patch.object(routing_moe_kernels.pl, "loop", lambda *_a: lambda f: None),
    ):
        captured_kernel_fn[0](
            in_q_ref,
            in_s_ref,
            _FakeRef((batch_size,), name="out"),
            q_scratch_ref=_FakeRef(
                (cfg.plan.num_buffers, tile_rows, dim_size), name="q_scratch"
            ),
            scale_scratch_ref=_FakeRef(
                (cfg.plan.num_buffers, tile_rows, num_lanes), name="scale_scratch"
            ),
            out_scratch_ref=_FakeRef(
                (cfg.plan.num_buffers, tile_rows, 1, 2, num_lanes), name="out_scratch"
            ),
            send_sem_ref=_FakeRef((cfg.plan.num_buffers,), name="send_sem"),
            recv_sem_ref=_FakeRef((cfg.plan.num_buffers,), name="recv_sem"),
        )

    q_copies = [(src, dst) for src, dst in copies if src.name == "in_q"]
    s_copies = [(src, dst) for src, dst in copies if src.name == "in_s"]
    assert len(q_copies) == cfg.num_tiles
    assert len(s_copies) == cfg.num_tiles
    for tile_idx, ((q_src, _q_dst), (s_src, _s_dst)) in enumerate(
        zip(q_copies, s_copies, strict=True)
    ):
        if in_cols != dim_size:
            assert isinstance(q_src.idx, tuple)
            q_row_ds, q_col_ds = q_src.idx
            assert int(q_col_ds.start) == 0
            assert int(q_col_ds.size) == dim_size
        else:
            assert not isinstance(q_src.idx, tuple)
            q_row_ds = q_src.idx
        s_row_ds = s_src.idx[0] if isinstance(s_src.idx, tuple) else s_src.idx
        expected_start = tile_idx * tile_rows
        expected_raw = min(tile_rows, max(batch_size, tile_rows) - expected_start)
        expected_rows = -(-expected_raw // num_sublanes) * num_sublanes
        for src, row_ds in ((q_src, q_row_ds), (s_src, s_row_ds)):
            start = int(row_ds.start)
            size = int(row_ds.size)
            assert start >= 0
            assert start + size <= src.shape[0]
            assert start == expected_start
            assert size == expected_rows


@pytest.mark.parametrize(
    "case",
    ["quantized_out_format", "non_bf16_dtype", "non_2d_input", "wider_input"],
)
def test_dequant_input_pack_fallback_avoids_recursion(case):
    """Fallback under _tokamax_dequant_to_compact_ctx calls orig_pack."""
    real_pack = bridge.tk_modular.pack
    calls = []

    def _fake_orig_input_pack(x, out_format=None, *, plan=None):
        calls.append((x, out_format, plan))
        return ("fallback", x)

    fake_orig_pack = SimpleNamespace(
        input_pack=_fake_orig_input_pack,
        out_format_lib=real_pack.out_format_lib,
        spec_lib=real_pack.spec_lib,
        extended_tpu_info=real_pack.extended_tpu_info,
        plan_lib=real_pack.plan_lib,
        config=real_pack.config,
        layout_util=real_pack.layout_util,
    )

    dim_size = 8
    if case == "non_2d_input":
        x_f8 = jnp.ones((2, 4, 8), dtype=jnp.float8_e4m3fn)
        x_scale = jnp.full((2, 4, 1), 2.0, dtype=jnp.float32)
        out_format = tk_out_format.ActivationFormat(dtype=jnp.bfloat16, quant=None)
    elif case == "wider_input":
        lead = jnp.ones((4, 8), dtype=jnp.float8_e4m3fn)
        trail = jnp.full((4, 8), 16.0, dtype=jnp.float8_e4m3fn)
        x_f8 = jnp.concatenate([lead, trail], axis=1)
        x_scale = jnp.full((4, 1), 2.0, dtype=jnp.float32)
        out_format = tk_out_format.ActivationFormat(dtype=jnp.float32, quant=None)
    else:
        x_f8 = jnp.ones((4, 8), dtype=jnp.float8_e4m3fn)
        x_scale = jnp.full((4, 1), 2.0, dtype=jnp.float32)
        out_format = (
            tk_out_format.ActivationFormat(
                dtype=jnp.bfloat16,
                quant=tk_out_format.Subchannel(block_size=128),
            )
            if case == "quantized_out_format"
            else tk_out_format.ActivationFormat(dtype=jnp.float32, quant=None)
        )
    x_q = jax.lax.bitcast_convert_type(x_f8, jnp.uint8)

    with (
        patch.object(bridge.tk_modular, "pack", fake_orig_pack),
        patch.object(routing_moe_kernels.logger, "warning_once") as warn_mock,
        patch.object(routing_moe_kernels.logger, "info_once") as info_mock,
        bridge._tokamax_dequant_to_compact_ctx(x_q, x_scale, dim_size=dim_size),
    ):
        res = bridge.tk_modular.pack.input_pack(x_q, out_format, plan="p")

    warn_mock.assert_called_once()
    warn_msg = warn_mock.call_args.args[0] % warn_mock.call_args.args[1:]
    assert "TPU_MOE_DEQUANT_TO_COMPACT=1" in warn_msg
    assert str(x_q.shape) in warn_msg
    assert "resolved_format=" in warn_msg
    info_mock.assert_not_called()
    assert len(calls) == 1
    passed_x, passed_fmt, passed_plan = calls[0]
    assert res == ("fallback", passed_x)
    assert passed_x.dtype == jnp.bfloat16
    assert passed_fmt is out_format and passed_plan == "p"
    expected_shape = (4, 8) if case == "wider_input" else x_f8.shape
    assert passed_x.shape == expected_shape
    np.testing.assert_allclose(
        np.asarray(passed_x, np.float32),
        np.full(expected_shape, 2.0, np.float32),
        rtol=1e-2,
    )


def test_prebuild_routing_moe_dequant_gates_and_hidden_size():
    layer = _layer()
    with patch.object(envs, "TPU_MOE_DEQUANT_TO_COMPACT", False):
        assert bridge.prebuild_routing_moe_dequant(layer, "silu", hidden_size=8) is None

    with patch.object(envs, "TPU_MOE_DEQUANT_TO_COMPACT", True):
        # Without unreduced overlap flag -> None.
        assert bridge.prebuild_routing_moe_dequant(layer, "silu", hidden_size=8) is None

        layer._tpu_routing_moe_unreduced_overlap = True
        mesh = SimpleNamespace(shape={bridge.EP_AXIS_NAME: _STUB_EP})
        vllm_config = SimpleNamespace(additional_config={})
        seen = []
        with (
            patch.object(envs, "TPU_ROUTING_MOE_UNREDUCED", True, create=True),
            patch.object(envs, "TPU_MOE_FAST_METADATA", True),
            patch.object(envs, "TPU_MOE_OUTPUT_REDUCE_SPARSE", False),
            patch.object(
                bridge, "get_current_vllm_config_or_none", return_value=vllm_config
            ),
            patch.object(bridge, "build_ep_mesh", return_value=mesh),
            patch.object(bridge, "ep_rank_order", return_value=(0, 1)),
            patch.object(
                bridge,
                "_build_dq_op",
                side_effect=lambda *a, **k: seen.append(a) or "dq_op",
            ),
        ):
            got = bridge.prebuild_routing_moe_dequant(layer, "silu", hidden_size=128)
        assert got == "dq_op"
        assert seen == [
            (mesh, "silu", None, False, False, None, False, 128, True, False)
        ]


@pytest.mark.parametrize(
    ("moe_cfg", "additional_config", "match"),
    [
        (_moe_config(dp_size=2), {}, "replicated tokens"),
        (_moe_config(sequence_parallel=True), {}, "replicated tokens"),
        (
            _moe_config(sequence_parallel=True),
            {"tpu_moe_remote_scatter": True},
            "replicated tokens",
        ),
        (
            _moe_config(dp_size=1, sequence_parallel=False),
            {"tpu_moe_remote_scatter": True},
            "hold its own tokens",
        ),
    ],
)
def test_prebuild_routing_moe_dequant_rejects_unsupported_layouts(
    moe_cfg, additional_config, match
):
    layer = _layer(moe_config=moe_cfg)
    layer._tpu_routing_moe_unreduced_overlap = True
    mesh = SimpleNamespace(shape={bridge.EP_AXIS_NAME: _STUB_EP})
    vllm_config = SimpleNamespace(additional_config=additional_config)
    with (
        patch.object(envs, "TPU_MOE_DEQUANT_TO_COMPACT", True),
        patch.object(envs, "TPU_ROUTING_MOE_UNREDUCED", True, create=True),
        patch.object(
            bridge, "get_current_vllm_config_or_none", return_value=vllm_config
        ),
        patch.object(bridge, "build_ep_mesh", return_value=mesh),
        patch.object(bridge, "ep_rank_order", return_value=(0, 1)),
        pytest.raises(ValueError, match=match),
    ):
        bridge.prebuild_routing_moe_dequant(layer, "silu", hidden_size=128)


def test_build_dq_op_fake_uses_hidden_size_and_forward_supports_nvfp4():
    moe_dq_fn = MagicMock(return_value="moe_dq")
    jax_op = MagicMock()
    op_mock = MagicMock()
    jax_op.return_value = op_mock
    with (
        patch.object(bridge, "_moe_spec", return_value=MagicMock()),
        patch.object(bridge, "_moe_dq_fn", moe_dq_fn),
        patch.object(bridge.pallas, "jax_op", jax_op),
    ):
        built = bridge._build_dq_op.__wrapped__(
            "mesh", "silu", None, False, False, None, False, 256, True, True
        )
    assert built is op_mock
    assert jax_op.call_args.args[0].endswith("_unreduced_h256_fastmeta_sparse")
    assert moe_dq_fn.call_args.kwargs == {
        "hidden_size": 256,
        "fast_metadata": True,
        "sparse_output_reduce": True,
    }
    fake_fn = op_mock.register_fake.call_args.args[0]
    fake_out = fake_fn(torch.empty((4, 384), dtype=torch.uint8))
    assert fake_out.shape == (4, 256)
    assert fake_out.dtype == torch.bfloat16

    layer = _layer()
    del layer.w13_weight_scale_inv
    del layer.w2_weight_scale_inv
    layer.w13_weight_scale = torch.ones(4, 1, 1, 32)
    layer.w2_weight_scale = torch.ones(4, 1, 1, 8)
    layer.register_buffer(
        bridge.ROUTING_MOE_EP_SHARD_IDX_ATTR, torch.tensor([1], dtype=torch.int32)
    )
    calls = []
    owner = SimpleNamespace()
    setattr(owner, bridge.ROUTING_MOE_DQ_OP_ATTR, lambda *a: calls.append(a) or a[0])
    x_q = torch.zeros((3, 8), dtype=torch.uint8)
    x_s = torch.ones((3, 1), dtype=torch.float32)
    w = torch.ones((3, 2), dtype=torch.bfloat16)
    ids = torch.ones((3, 2), dtype=torch.int64)
    bridge.routing_moe_dequant(owner, layer, x_q, x_s, w, ids)
    (args,) = calls
    assert args[0] is x_q and args[1] is x_s and args[2] is w
    assert args[3].dtype == torch.int32 and torch.equal(args[3], ids.int())
    assert args[6] is layer.w13_weight_scale and args[7] is layer.w2_weight_scale
    assert args[8].tolist() == [1]
