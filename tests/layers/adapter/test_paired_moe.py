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
"""EP4 must own dispatch and combine together, only on an eligible stage."""

import os
import subprocess
import sys
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, Mock, patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh, NamedSharding, PartitionSpec
from vllm.distributed import parallel_state

from vllm_torchtpu.distributed.ep_mesh import EP_AXIS_NAME
from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8MoEMethodTPU
from vllm_torchtpu.models.glm_loop.experimental.ops import paired_moe as core
from vllm_torchtpu.models.glm_loop.experimental.parallel import moe_exchange as bridge


def _fake_mesh(devices, axis_names):
    arr = np.asarray(devices, dtype=object)
    return NS(
        devices=arr,
        axis_names=axis_names,
        shape=dict(zip(axis_names, arr.shape)),
    )


def _stage_mesh(names, shape, group, ids):
    del shape, group
    devices = [NS(id=dev_id, process_index=rank) for rank, dev_id in enumerate(ids)]
    return _fake_mesh(devices, names)


def _mesh_ids(mesh) -> tuple[int, ...]:
    return tuple(int(d.id) for d in mesh.devices.flat)


@pytest.fixture
def layer(monkeypatch):
    for name, value in {
        "VLLM_TPU_DEVICE_ORDER": "0,2,4,6,1,3,5,7",
        "USE_MOE_SPARSE_CORE": True,
        "USE_MOE_FUSED_EP_KERNEL": False,
        "TPU_USE_ROUTING_MOE": False,
        "TPU_MOE_SKIP_PADDED_TOKENS": False,
        "TPU_MOE_EP_HIER_RS": "off",
        "TPU_MOE_DENSE_EXPERT_THRESHOLD": 0,
    }.items():
        monkeypatch.setattr(bridge.envs, name, value)
    monkeypatch.setattr(bridge.vllm_envs, "VLLM_MOE_ROUTING_SIMULATION_STRATEGY", None)
    group = NS(ranks=[0, 4, 8, 12])
    monkeypatch.setattr(bridge, "get_ep_group", lambda: group)
    monkeypatch.setattr(bridge, "get_dp_group", lambda: group)
    monkeypatch.setattr(bridge, "get_pipeline_stage", lambda: (1, 4))
    monkeypatch.setattr(bridge, "get_chip_version", lambda: pltpu.ChipVersion.TPU_7X)
    monkeypatch.setattr(bridge, "resolve_onehot_permute_threshold", lambda: 511)
    monkeypatch.setattr(bridge, "ep_device_ids", lambda: (4, 5, 2, 3))
    monkeypatch.setattr(bridge, "get_stage_mesh", _stage_mesh)
    monkeypatch.setattr(jax.sharding, "Mesh", _fake_mesh)
    monkeypatch.setattr(bridge, "_build_logits_ag_op", lambda mesh: ("logits_ag", mesh))
    monkeypatch.setattr(
        bridge, "_build_op", lambda mesh, threshold, paired: (mesh, threshold, paired)
    )
    return NS(
        global_num_experts=256,
        moe_config=NS(
            moe_parallel_config=NS(
                use_ep=True, ep_size=4, dp_size=4, tp_size=1, pcp_size=1
            ),
            is_sequence_parallel=False,
            experts_per_token=8,
        ),
        use_grouped_topk=False,
        custom_routing_function=None,
        w13_weight=NS(shape=(64, 6144, 4096), dtype=torch.float8_e4m3fn),
        w2_weight=NS(shape=(64, 2048, 6144), dtype=torch.float8_e4m3fn),
        w13_weight_scale_inv=NS(shape=(64, 1, 1, 4096)),
        w2_weight_scale_inv=NS(shape=(64, 1, 1, 6144)),
    )


@pytest.mark.parametrize(
    "order,ids,expected_ids,paired",
    [
        ("", (0, 4, 2, 6), (0, 4, 2, 6), False),
        ("", (0, 1, 8, 9), (0, 1, 8, 9), False),
        ("", (4, 5, 2, 3), (4, 5, 2, 3), False),
        ("0,2,4,6,1,3,5,7", (4, 5, 2, 3), (4, 5, 2, 3), True),
        ("0,2,4,6,1,3,5,7", (0, 1, 2, 4), (0, 1, 2, 4), False),
    ],
)
def test_keep_rank_order_when_not_canonicalized(
    layer, monkeypatch, order, ids, expected_ids, paired
):
    ranked_meshes = []

    def make_stage_mesh(names, shape, group, device_ids):
        mesh = _stage_mesh(names, shape, group, device_ids)
        ranked_meshes.append(mesh)
        return mesh

    monkeypatch.setattr(bridge, "get_stage_mesh", make_stage_mesh)
    monkeypatch.setattr(bridge.envs, "VLLM_TPU_DEVICE_ORDER", order)
    monkeypatch.setattr(bridge, "ep_device_ids", lambda: ids)
    ops = bridge.prebuild_paired_moe(layer, "silu")
    assert isinstance(ops, bridge.PairedMoeOps)
    ag_tag, ag_mesh = ops.logits_all_gather
    moe_mesh, threshold, use_paired_rs = ops.moe
    assert ag_tag == "logits_ag"
    assert ag_mesh is moe_mesh
    assert moe_mesh is ranked_meshes[0]
    assert _mesh_ids(moe_mesh) == expected_ids
    assert (threshold, use_paired_rs) == (511, paired)


@pytest.mark.parametrize(
    "slow_ids,fast_ids",
    [
        ((0, 1, 8, 9), (8, 9, 0, 1)),
        ((4, 5, 12, 13), (12, 13, 4, 5)),
        ((6, 7, 14, 15), (14, 15, 6, 7)),
        ((2, 3, 10, 11), (10, 11, 2, 3)),
    ],
)
def test_canonical_chip_descending_mesh_across_2x2x2_stages(
    layer, monkeypatch, slow_ids, fast_ids
):
    """Both 2x2x2 host orientations must build the identical chip-descending Mesh
    and pass that same Mesh to both the logits all_gather and paired_ep_moe."""
    monkeypatch.setattr(
        torch.distributed,
        "new_group",
        Mock(side_effect=AssertionError("must not create a new torch process group")),
    )

    monkeypatch.setattr(bridge, "ep_device_ids", lambda: slow_ids)
    slow_ops = bridge.prebuild_paired_moe(layer, "silu")
    assert slow_ops is not None
    _, slow_ag_mesh = slow_ops.logits_all_gather
    slow_moe_mesh, slow_threshold, slow_paired = slow_ops.moe

    monkeypatch.setattr(bridge, "ep_device_ids", lambda: fast_ids)
    fast_ops = bridge.prebuild_paired_moe(layer, "silu")
    assert fast_ops is not None
    _, fast_ag_mesh = fast_ops.logits_all_gather
    fast_moe_mesh, fast_threshold, fast_paired = fast_ops.moe

    assert slow_ag_mesh is slow_moe_mesh
    assert fast_ag_mesh is fast_moe_mesh
    assert slow_moe_mesh.axis_names == (EP_AXIS_NAME,)
    assert fast_moe_mesh.axis_names == (EP_AXIS_NAME,)
    assert _mesh_ids(slow_moe_mesh) == fast_ids
    assert _mesh_ids(fast_moe_mesh) == fast_ids
    # Reordering swaps chip pairs (ranks [2, 3, 0, 1]) while keeping each
    # device's original process_index intact.
    assert [d.process_index for d in slow_moe_mesh.devices.flat] == [2, 3, 0, 1]
    assert [d.process_index for d in fast_moe_mesh.devices.flat] == [0, 1, 2, 3]
    assert (slow_threshold, slow_paired) == (511, True)
    assert (fast_threshold, fast_paired) == (511, True)


# Check all four ranks on both sides of the 256-expert boundary. The
# device order only matters after the global shape check has passed.
@pytest.mark.parametrize("ep_rank", range(4))
@pytest.mark.parametrize("global_num_experts", [255, 256, 257])
def test_all_ranks_agree_before_device_gather(
    layer, monkeypatch, ep_rank, global_num_experts
):
    layer.global_num_experts = global_num_experts
    layer.moe_config.ep_rank = ep_rank
    # Linear placement gives one extra expert to each of the first ranks.
    base, remainder = divmod(global_num_experts, 4)
    local = base + int(ep_rank < remainder)
    for tensor in (
        layer.w13_weight,
        layer.w2_weight,
        layer.w13_weight_scale_inv,
        layer.w2_weight_scale_inv,
    ):
        tensor.shape = (local, *tensor.shape[1:])

    device_ids = Mock(return_value=(4, 5, 2, 3))
    monkeypatch.setattr(bridge, "ep_device_ids", device_ids)
    ops = bridge.prebuild_paired_moe(layer, "silu")
    if global_num_experts == 256:
        device_ids.assert_called_once_with()
        assert ops is not None
        _, ag_mesh = ops.logits_all_gather
        moe_mesh, threshold, paired = ops.moe
        assert ag_mesh is moe_mesh
        assert _mesh_ids(moe_mesh) == device_ids.return_value
        assert (threshold, paired) == (511, True)
    else:
        device_ids.assert_not_called()
        assert ops is None


def test_decline_missing_global_expert_count(layer, monkeypatch):
    del layer.global_num_experts
    device_ids = Mock()
    monkeypatch.setattr(bridge, "ep_device_ids", device_ids)
    assert bridge.prebuild_paired_moe(layer, "silu") is None
    device_ids.assert_not_called()


@pytest.mark.parametrize("ids", [None, (0, 1, 0, 1), (0, 1, 2), (0, 1, 2, 3, 3)])
def test_decline_invalid_mesh(layer, monkeypatch, ids):
    monkeypatch.setattr(bridge, "ep_device_ids", lambda: ids)
    assert bridge.prebuild_paired_moe(layer, "silu") is None


def test_decline_mismatched_dp(layer, monkeypatch):
    monkeypatch.setattr(bridge, "get_dp_group", lambda: NS(ranks=[4, 0, 8, 12]))
    assert bridge.prebuild_paired_moe(layer, "silu") is None


@pytest.mark.parametrize("tokens", [16, 1024])
@pytest.mark.parametrize("paired", [False, True])
def test_one_hidden_gather_and_one_reduction(monkeypatch, tokens, paired):
    x = NS(shape=(tokens, 6144), dtype=jnp.bfloat16)
    collectives = Mock()
    pack, experts, experts_raw, paired_rs_f32 = Mock(), Mock(), Mock(), Mock()
    raw_f32, mask = Mock(), Mock()
    experts_raw.return_value = (raw_f32, mask)
    monkeypatch.setattr(core, "lax", collectives)
    monkeypatch.setattr(core.packed_lhs, "pack", pack)
    monkeypatch.setattr(core, "fused_moe_func", experts)
    monkeypatch.setattr(core, "fused_moe_func_raw_sc_f32", experts_raw)
    monkeypatch.setattr(core, "paired_reduce_scatter_f32_masked", paired_rs_f32)
    core.paired_ep_moe(
        x,
        *(Mock() for _ in range(7)),
        axis_name="ep",
        onehot_threshold=511,
        use_paired_rs=paired,
    )
    packed = tokens == 1024
    assert pack.call_count == int(packed)
    collectives.all_gather.assert_called_once_with(
        pack.return_value if packed else x, "ep", axis=0, tiled=True
    )
    collectives.switch.assert_not_called()
    if paired and packed:
        experts_raw.assert_called_once()
        assert experts_raw.call_args.kwargs["lhs_prepacked"] is True
        experts.assert_not_called()
        paired_rs_f32.assert_called_once_with(raw_f32, mask, axis_name="ep")
        collectives.psum_scatter.assert_not_called()
    else:
        experts.assert_called_once()
        assert experts.call_args.kwargs["lhs_prepacked"] is packed
        experts_raw.assert_not_called()
        paired_rs_f32.assert_not_called()
        collectives.psum_scatter.assert_called_once_with(
            experts.return_value, "ep", scatter_dimension=0, tiled=True
        )


def test_paired_ep_moe_overlaps_shared_expert_before_rs(monkeypatch):
    """When shared-expert weights are supplied on packed paired EP4, shared MLP
    is anchored via optimization_barrier before paired_reduce_scatter_f32_masked."""
    x = NS(shape=(1024, 6144), dtype=jnp.bfloat16)
    collectives = Mock()
    collectives.optimization_barrier.side_effect = lambda val: val
    pack, experts_raw, paired_rs_f32, shared_fn = Mock(), Mock(), Mock(), Mock()
    raw_f32, mask = Mock(), Mock()
    experts_raw.return_value = (raw_f32, mask)
    routed_arr = MagicMock()
    shared_arr = MagicMock()
    paired_rs_f32.return_value = routed_arr
    shared_fn.return_value = shared_arr
    monkeypatch.setattr(core, "lax", collectives)
    monkeypatch.setattr(core.packed_lhs, "pack", pack)
    monkeypatch.setattr(core, "fused_moe_func_raw_sc_f32", experts_raw)
    monkeypatch.setattr(core, "paired_reduce_scatter_f32_masked", paired_rs_f32)
    monkeypatch.setattr(core, "_shared_mlp", shared_fn)

    sw13, ss13, sw2, ss2 = Mock(), Mock(), Mock(), Mock()
    out = core.paired_ep_moe(
        x,
        *(Mock() for _ in range(7)),
        sw13,
        ss13,
        sw2,
        ss2,
        axis_name="ep",
        onehot_threshold=511,
        use_paired_rs=True,
    )
    shared_fn.assert_called_once_with(x, sw13, ss13, sw2, ss2)
    collectives.optimization_barrier.assert_called_once_with(
        (raw_f32, mask, shared_arr)
    )
    paired_rs_f32.assert_called_once_with(raw_f32, mask, axis_name="ep")
    assert out == routed_arr.__add__.return_value


@pytest.mark.parametrize(
    "name,value",
    [
        ("USE_MOE_SPARSE_CORE", False),
        ("TPU_MOE_SKIP_PADDED_TOKENS", True),
        ("USE_MOE_FUSED_EP_KERNEL", True),
        ("TPU_USE_ROUTING_MOE", True),
        ("TPU_MOE_EP_HIER_RS", "bf16"),
    ],
)
def test_decline_conflicts(layer, monkeypatch, name, value):
    monkeypatch.setattr(bridge.envs, name, value)
    assert bridge.prebuild_paired_moe(layer, "silu") is None


def test_decline_unsupported_model(layer):
    assert bridge.prebuild_paired_moe(layer, "gelu") is None
    layer.w13_weight_scale_inv.shape = (64, 48, 1, 4096)
    assert bridge.prebuild_paired_moe(layer, "silu") is None
    layer.w13_weight_scale_inv.shape = (64, 1, 1, 4096)
    layer.moe_config.moe_parallel_config.pcp_size = 2
    assert bridge.prebuild_paired_moe(layer, "silu") is None


def test_build_logits_ag_op_registers_sharded_spec_and_fake(monkeypatch):
    """_build_logits_ag_op must annotate its jax_op function and size fake outputs
    to 4x input rows across every token bucket and dtype."""
    bridge._build_logits_ag_op.cache_clear()
    captured = {}

    class _FakeOp:
        def register_fake(self, fn):
            captured["fake"] = fn

    def fake_jax_op(name, fn, *, mesh, input_partition_specs, output_partition_specs):
        captured["name"] = name
        captured["fn"] = fn
        captured["mesh"] = mesh
        captured["in_specs"] = input_partition_specs
        captured["out_specs"] = output_partition_specs
        return _FakeOp()

    monkeypatch.setattr(
        jax,
        "shard_map",
        lambda fn, **kwargs: (captured.setdefault("sm", kwargs), fn)[1],
    )
    fake_pallas = NS(jax_op=fake_jax_op)
    monkeypatch.setitem(sys.modules, "torch.tpu", NS(pallas=fake_pallas))
    monkeypatch.setitem(sys.modules, "torch.tpu.pallas", fake_pallas)

    mesh = _stage_mesh((EP_AXIS_NAME,), (4,), None, (8, 9, 0, 1))
    # Make fake mesh hashable for functools.cache.
    mesh_key = _mesh_ids(mesh)

    class _HashableMesh:
        devices = mesh.devices
        axis_names = mesh.axis_names
        shape = mesh.shape

        def __hash__(self):
            return hash(mesh_key)

    hmesh = _HashableMesh()
    try:
        op = bridge._build_logits_ag_op(hmesh)
        assert bridge._build_logits_ag_op(hmesh) is op
    finally:
        bridge._build_logits_ag_op.cache_clear()

    spec = PartitionSpec(EP_AXIS_NAME)
    assert captured["name"] == "pallas::glm_loop_paired_ep_logits_all_gather"
    assert captured["mesh"] is hmesh
    assert captured["in_specs"] == (spec,)
    assert captured["out_specs"] == spec
    assert captured["sm"] == {
        "mesh": hmesh,
        "in_specs": (spec,),
        "out_specs": spec,
        "check_vma": False,
    }
    assert captured["fn"].__annotations__ == {"x": jax.Array, "return": jax.Array}
    for rows, dtype in ((16, torch.bfloat16), (1024, torch.float32)):
        sample = torch.empty((rows, 256), dtype=dtype)
        fake_out = captured["fake"](sample)
        assert fake_out.shape == (rows * 4, 256)
        assert fake_out.dtype == dtype


_DEVICE_COUNT_FLAG = "--xla_force_host_platform_device_count"


def _run_logits_ag_on_reordered_mesh() -> None:
    devices = jax.devices("cpu")
    assert len(devices) >= 4
    reordered = [devices[2], devices[3], devices[0], devices[1]]
    mesh = Mesh(np.asarray(reordered), axis_names=(EP_AXIS_NAME,))
    spec = PartitionSpec(EP_AXIS_NAME)
    sharding = NamedSharding(mesh, spec)

    captured: dict = {}

    class _FakeOp:
        def register_fake(self, fn):
            captured["fake"] = fn

    def fake_jax_op(name, fn, *, mesh, input_partition_specs, output_partition_specs):
        captured["name"] = name
        captured["fn"] = fn
        captured["mesh"] = mesh
        captured["in_specs"] = input_partition_specs
        captured["out_specs"] = output_partition_specs
        return _FakeOp()

    fake_pallas = NS(jax_op=fake_jax_op)
    bridge._build_logits_ag_op.cache_clear()
    try:
        with patch.dict(
            sys.modules,
            {"torch.tpu": NS(pallas=fake_pallas), "torch.tpu.pallas": fake_pallas},
        ):
            bridge._build_logits_ag_op(mesh)
    finally:
        bridge._build_logits_ag_op.cache_clear()

    tokens_per_rank, num_experts, hidden = 3, 8, 5
    # Put distinct rows on each physical device id (0..3). On `mesh`, positions
    # 0..3 hold devices [2, 3, 0, 1], so the gather must concatenate in that
    # chip-swapped order rather than ascending device-id order.
    logits_by_dev = {
        d.id: jnp.asarray(
            (d.id * tokens_per_rank + np.arange(tokens_per_rank, dtype=np.float32))[
                :, None
            ]
            * 100.0
            + np.arange(num_experts, dtype=np.float32)
        )
        for d in devices[:4]
    }
    hidden_by_dev = {
        d.id: jnp.asarray(
            (d.id * tokens_per_rank + np.arange(tokens_per_rank, dtype=np.float32))[
                :, None
            ]
            * 100.0
            + np.arange(hidden, dtype=np.float32)
        )
        for d in devices[:4]
    }
    logits = jax.make_array_from_single_device_arrays(
        (4 * tokens_per_rank, num_experts),
        sharding,
        [jax.device_put(logits_by_dev[d.id], d) for d in reordered],
    )
    x = jax.make_array_from_single_device_arrays(
        (4 * tokens_per_rank, hidden),
        sharding,
        [jax.device_put(hidden_by_dev[d.id], d) for d in reordered],
    )

    out_logits = jax.jit(captured["fn"])(logits)
    hidden_ag = jax.jit(
        jax.shard_map(
            lambda t: jax.lax.all_gather(t, EP_AXIS_NAME, axis=0, tiled=True),
            mesh=mesh,
            in_specs=(spec,),
            out_specs=spec,
            check_vma=False,
        )
    )
    out_x = hidden_ag(x)

    expected_logits = np.concatenate(
        [np.asarray(logits_by_dev[d.id]) for d in reordered], axis=0
    )
    assert out_logits.sharding.spec == spec
    assert out_logits.shape == (16 * tokens_per_rank, num_experts)
    assert len(out_logits.addressable_shards) == 4
    for shard_l, shard_x in zip(
        out_logits.addressable_shards, out_x.addressable_shards
    ):
        assert shard_l.device == shard_x.device
        arr_l = np.asarray(shard_l.data)
        arr_x = np.asarray(shard_x.data)
        assert arr_l.shape == (4 * tokens_per_rank, num_experts)
        assert arr_x.shape == (4 * tokens_per_rank, hidden)
        np.testing.assert_array_equal(arr_l, expected_logits)
        np.testing.assert_array_equal(arr_l[:, 0], arr_x[:, 0])


def test_logits_all_gather_runs_shard_map_and_aligns_with_hidden_gather():
    """Real 4-device JAX shard_map execution of _build_logits_ag_op on a
    [2, 3, 0, 1] Mesh produces (4T, E) per shard in the same row order as the
    hidden-state all_gather in paired_ep_moe."""
    if len(jax.devices("cpu")) >= 4:
        _run_logits_ag_on_reordered_mesh()
        return
    flags = [
        f
        for f in os.environ.get("XLA_FLAGS", "").split()
        if not f.startswith(_DEVICE_COUNT_FLAG)
    ]
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS=" ".join([*flags, f"{_DEVICE_COUNT_FLAG}=4"]),
    )
    proc = subprocess.run(
        [sys.executable, __file__],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-5000:]


def test_fp8_apply_monolithic_uses_paired_logits_all_gather(monkeypatch):
    """Armed VllmFp8MoEMethodTPU.apply_monolithic gathers router_logits via
    paired_ops.logits_all_gather rather than get_dp_group().all_gather."""

    x = torch.randn(4, 16, dtype=torch.bfloat16)
    local_logits = torch.randn(4, 8, dtype=torch.float32)
    gathered_logits = torch.randn(16, 8, dtype=torch.float32)
    expected_out = torch.randn(4, 16, dtype=torch.bfloat16)

    logits_ag = Mock(return_value=gathered_logits)
    moe_op = Mock(return_value=expected_out)

    method = object.__new__(VllmFp8MoEMethodTPU)
    method._use_adaptive_fused_moe = False
    method._tpu_activation_str = "silu"
    method._tpu_topk_weights_float32 = False
    method._moe_exchange_module = bridge
    setattr(
        method,
        bridge._OPS_ATTR,
        bridge.PairedMoeOps(logits_all_gather=logits_ag, moe=moe_op),
    )
    assert method.supports_internal_mk is True

    monkeypatch.setattr(
        parallel_state,
        "get_dp_group",
        Mock(side_effect=AssertionError("must not call get_dp_group().all_gather")),
    )

    layer = MagicMock()
    layer.quant_method = method
    layer.moe_config.experts_per_token = 2
    layer.renormalize = True
    layer.scoring_func = "softmax"
    layer.routed_scaling_factor = 1.0
    layer.e_score_correction_bias = None
    layer.custom_routing_function = None
    layer.hash_indices_table = None
    layer.use_grouped_topk = False
    layer.capture_fn = None
    layer._tpu_routing_counts = None
    layer._experts_start = torch.tensor(64, dtype=torch.int32)
    layer.w13_weight = torch.empty((1,))
    layer.w2_weight = torch.empty((1,))
    layer.w13_weight_scale_inv = torch.empty((1,))
    layer.w2_weight_scale_inv = torch.empty((1,))

    out = VllmFp8MoEMethodTPU.apply_monolithic(method, layer, x, local_logits)

    assert out is expected_out
    logits_ag.assert_called_once_with(local_logits)
    moe_op.assert_called_once()
    call_args = moe_op.call_args.args
    assert call_args[0] is x
    assert call_args[5].shape == (16, 2)
    assert call_args[6].shape == (16, 2)
    assert torch.equal(call_args[7], torch.tensor([64], dtype=torch.int32))


def test_arm_paired_moe_shared_experts_folds_and_dispatches(monkeypatch):
    """arm_paired_moe_shared_experts registers shared weight aliases, upgrades
    _paired_moe_ops, clears runner._shared_experts, and passes all 12 args."""
    from vllm.model_executor.layers.activation import SiluAndMul
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

    from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR
    from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8LinearMethodTPU

    sw13 = torch.zeros((6144, 4096), dtype=torch.float8_e4m3fn)
    ss13 = torch.ones((4096,), dtype=torch.float32)
    sw2 = torch.zeros((2048, 6144), dtype=torch.float8_e4m3fn)
    ss2 = torch.ones((6144,), dtype=torch.float32)

    def _make_linear(w, s):
        lin = torch.nn.Module()
        lin.quant_method = object.__new__(VllmFp8LinearMethodTPU)
        setattr(lin, WEIGHT_FLIPPED_ATTR, True)
        lin.bias = None
        lin.reduce_results = False
        lin.weight = torch.nn.Parameter(w, requires_grad=False)
        lin.weight_scale = torch.nn.Parameter(s, requires_grad=False)
        return lin

    mlp = torch.nn.Module()
    mlp.act_fn = object.__new__(SiluAndMul)
    mlp.gate_up_proj = _make_linear(sw13, ss13)
    mlp.down_proj = _make_linear(sw2, ss2)

    fake_mesh = _stage_mesh((EP_AXIS_NAME,), (4,), None, (4, 5, 2, 3))
    logits_ag = Mock()
    shared_op = Mock(return_value=torch.zeros((4, 16), dtype=torch.bfloat16))
    monkeypatch.setattr(bridge, "_build_shared_op", Mock(return_value=shared_op))

    qm = object.__new__(VllmFp8MoEMethodTPU)
    qm._use_adaptive_fused_moe = False
    qm._tpu_activation_str = "silu"
    qm._tpu_topk_weights_float32 = False
    qm._moe_exchange_module = bridge
    setattr(
        qm,
        bridge._OPS_ATTR,
        bridge.PairedMoeOps(
            logits_all_gather=logits_ag,
            moe=Mock(),
            mesh=fake_mesh,
            threshold=511,
            use_paired_rs=True,
        ),
    )

    routed_experts = torch.nn.Module()
    routed_experts.quant_method = qm

    class _FakeRunner(MoERunner):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.routed_experts = routed_experts
            self._shared_experts = NS(_layer=mlp)
            self.shared_expert_gate = None
            self.routed_input_transform = None
            self.routed_output_transform = None
            self.routed_scaling_factor = 1.0
            self._forward_entry = "old"

        def _select_forward(self):
            return "no_shared_entry"

    runner = _FakeRunner()
    model = torch.nn.Module()
    model.moe = runner

    armed = bridge.arm_shared_experts(model)
    assert armed == 1
    assert runner._shared_experts is None
    assert runner._forward_entry == "no_shared_entry"
    armed_ops = getattr(qm, bridge._OPS_ATTR)
    assert armed_ops.has_shared_experts is True
    assert armed_ops.moe is shared_op
    assert (
        getattr(routed_experts, bridge.SHARED_EXPERT_BUFFERS[0]).data_ptr()
        == sw13.data_ptr()
    )
    assert (
        getattr(routed_experts, bridge.SHARED_EXPERT_BUFFERS[2]).data_ptr()
        == sw2.data_ptr()
    )
    # Second call is a no-op (already armed).
    assert bridge.arm_shared_experts(model) == 0


@pytest.mark.parametrize("gate_kind", ["flipped_bf16", "unflipped_fp32", "bf16x3"])
@pytest.mark.parametrize("with_bias", [True, False])
def test_arm_shared_experts_folds_router_and_dispatches_monolithic(
    monkeypatch, gate_kind, with_bias
):
    """Eligible runner.gate (flipped 2D, unflipped 2D, or TpuGateLinear bf16x3)
    is folded into the paired EP4 op, enabling is_monolithic_exchange."""
    from vllm.model_executor.layers.activation import SiluAndMul
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    from vllm_torchtpu.layers.adapter.gate_linear import BF16X3_WEIGHT_BUFFER
    from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR
    from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8LinearMethodTPU

    sw13 = torch.zeros((6144, 4096), dtype=torch.float8_e4m3fn)
    ss13 = torch.ones((4096,), dtype=torch.float32)
    sw2 = torch.zeros((2048, 6144), dtype=torch.float8_e4m3fn)
    ss2 = torch.ones((6144,), dtype=torch.float32)
    score_bias = torch.ones((256,), dtype=torch.float32) if with_bias else None

    def _make_fp8_linear(w, s):
        lin = torch.nn.Module()
        lin.quant_method = object.__new__(VllmFp8LinearMethodTPU)
        setattr(lin, WEIGHT_FLIPPED_ATTR, True)
        lin.bias = None
        lin.reduce_results = False
        lin.weight = torch.nn.Parameter(w, requires_grad=False)
        lin.weight_scale = torch.nn.Parameter(s, requires_grad=False)
        return lin

    mlp = torch.nn.Module()
    mlp.act_fn = object.__new__(SiluAndMul)
    mlp.gate_up_proj = _make_fp8_linear(sw13, ss13)
    mlp.down_proj = _make_fp8_linear(sw2, ss2)

    gate = torch.nn.Module()
    gate.quant_method = object.__new__(UnquantizedLinearMethod)
    gate.bias = None
    if gate_kind == "flipped_bf16":
        expected_gate = torch.zeros((6144, 256), dtype=torch.bfloat16)
        setattr(gate, WEIGHT_FLIPPED_ATTR, True)
        gate.out_dtype = torch.bfloat16
        gate.weight = torch.nn.Parameter(expected_gate, requires_grad=False)
        expected_truncate, expected_transposed = True, True
    elif gate_kind == "unflipped_fp32":
        expected_gate = torch.zeros((256, 6144), dtype=torch.float32)
        setattr(gate, WEIGHT_FLIPPED_ATTR, False)
        gate.out_dtype = torch.float32
        gate.weight = torch.nn.Parameter(expected_gate, requires_grad=False)
        expected_truncate, expected_transposed = False, False
    else:
        expected_gate = torch.zeros((3, 256, 6144), dtype=torch.bfloat16)
        setattr(gate, WEIGHT_FLIPPED_ATTR, False)
        gate.out_dtype = torch.float32
        gate.allow_tpu_bf16x3_router_gemm = True
        setattr(gate, BF16X3_WEIGHT_BUFFER, expected_gate)
        gate.weight = torch.nn.Parameter(
            torch.zeros((256, 6144), dtype=torch.float32), requires_grad=False
        )
        expected_truncate, expected_transposed = False, False

    fake_mesh = _stage_mesh((EP_AXIS_NAME,), (4,), None, (4, 5, 2, 3))
    expected_out = torch.zeros((4, 16), dtype=torch.bfloat16)
    routed_op = Mock(return_value=expected_out)
    build_routed = Mock(return_value=routed_op)
    monkeypatch.setattr(bridge, "_build_routed_shared_op", build_routed)

    qm = object.__new__(VllmFp8MoEMethodTPU)
    qm._use_adaptive_fused_moe = False
    qm._tpu_activation_str = "silu"
    qm._tpu_topk_weights_float32 = False
    qm._moe_exchange_module = bridge
    setattr(
        qm,
        bridge._OPS_ATTR,
        bridge.PairedMoeOps(
            logits_all_gather=Mock(),
            moe=Mock(),
            mesh=fake_mesh,
            threshold=511,
            use_paired_rs=True,
        ),
    )

    routed_experts = torch.nn.Module()
    routed_experts.quant_method = qm
    routed_experts.global_num_experts = 256
    routed_experts.scoring_func = "sigmoid"
    routed_experts.renormalize = True
    routed_experts.routed_scaling_factor = 2.5
    routed_experts.e_score_correction_bias = score_bias
    routed_experts.custom_routing_function = None
    routed_experts.hash_indices_table = None
    routed_experts.use_grouped_topk = False
    routed_experts.capture_fn = None
    routed_experts._tpu_routing_counts = None
    routed_experts._experts_start = torch.tensor(64, dtype=torch.int32)
    routed_experts.w13_weight = torch.empty((1, 6144, 1))
    routed_experts.w2_weight = torch.empty((1,))
    routed_experts.w13_weight_scale_inv = torch.empty((1,))
    routed_experts.w2_weight_scale_inv = torch.empty((1,))
    routed_experts.moe_config = NS(is_sequence_parallel=False)

    class _FakeRunner(MoERunner):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.routed_experts = routed_experts
            self._shared_experts = NS(_layer=mlp)
            self.gate = gate
            self.router = object()
            self._fse_fuse_gate = False
            self.shared_expert_gate = None
            self.routed_input_transform = None
            self.routed_output_transform = None
            self.routed_scaling_factor = 1.0
            self._forward_entry = "old"

        def _select_forward(self):
            return "no_shared_entry"

    runner = _FakeRunner()
    model = torch.nn.Module()
    model.moe = runner

    assert bridge.arm_shared_experts(model) == 1
    assert runner.gate is None
    assert runner._shared_experts is None
    assert bridge.is_monolithic_exchange(qm) is True
    assert build_routed.call_args.args == (
        fake_mesh,
        511,
        True,
        1.0,
        "sigmoid",
        True,
        2.5,
        expected_truncate,
        with_bias,
        expected_transposed,
    )

    x = torch.randn(4, 16, dtype=torch.bfloat16)
    out = VllmFp8MoEMethodTPU.apply_monolithic(qm, routed_experts, x, x)
    assert out is expected_out
    routed_op.assert_called_once()
    expected_arity = 12 if with_bias else 11
    assert len(routed_op.call_args.args) == expected_arity
    assert routed_op.call_args.args[10].data_ptr() == expected_gate.data_ptr()
    if with_bias:
        assert routed_op.call_args.args[11].data_ptr() == score_bias.data_ptr()


@pytest.mark.parametrize(
    "reason",
    [
        "routing_simulator",
        "gate_bias",
        "bad_weight_shape",
        "bad_bf16x3_shape",
        "quantized_gate",
        "capture_fn",
        "routing_counts",
        "grouped_topk",
        "bad_bias_shape",
        "router_topk_sort",
        "fp32_topk_weights",
    ],
)
def test_arm_shared_experts_declines_ineligible_gate_router(monkeypatch, reason):
    """Any gate/routing condition unsupported by paired_ep_moe_routed keeps
    runner.gate intact and falls back to the non-monolithic shared-only op."""
    from vllm.model_executor.layers.activation import SiluAndMul
    from vllm.model_executor.layers.fused_moe.router.routing_simulator_router import (
        RoutingSimulatorRouter,
    )
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    from vllm_torchtpu.layers.adapter import moe_routing
    from vllm_torchtpu.layers.adapter.gate_linear import BF16X3_WEIGHT_BUFFER
    from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR
    from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8LinearMethodTPU

    sw13 = torch.zeros((6144, 4096), dtype=torch.float8_e4m3fn)
    ss13 = torch.ones((4096,), dtype=torch.float32)
    sw2 = torch.zeros((2048, 6144), dtype=torch.float8_e4m3fn)
    ss2 = torch.ones((6144,), dtype=torch.float32)

    def _make_fp8_linear(w, s):
        lin = torch.nn.Module()
        lin.quant_method = object.__new__(VllmFp8LinearMethodTPU)
        setattr(lin, WEIGHT_FLIPPED_ATTR, True)
        lin.bias = None
        lin.reduce_results = False
        lin.weight = torch.nn.Parameter(w, requires_grad=False)
        lin.weight_scale = torch.nn.Parameter(s, requires_grad=False)
        return lin

    mlp = torch.nn.Module()
    mlp.act_fn = object.__new__(SiluAndMul)
    mlp.gate_up_proj = _make_fp8_linear(sw13, ss13)
    mlp.down_proj = _make_fp8_linear(sw2, ss2)

    gate = torch.nn.Module()
    gate.quant_method = object.__new__(UnquantizedLinearMethod)
    setattr(gate, WEIGHT_FLIPPED_ATTR, True)
    gate.bias = None
    gate.out_dtype = torch.bfloat16
    gate.weight = torch.nn.Parameter(
        torch.zeros((6144, 256), dtype=torch.bfloat16), requires_grad=False
    )

    fake_mesh = _stage_mesh((EP_AXIS_NAME,), (4,), None, (4, 5, 2, 3))
    shared_op = Mock()
    monkeypatch.setattr(bridge, "_build_shared_op", Mock(return_value=shared_op))
    monkeypatch.setattr(
        bridge,
        "_build_routed_shared_op",
        Mock(side_effect=AssertionError("must not fold ineligible router")),
    )
    monkeypatch.setattr(
        moe_routing,
        "_ROUTER_TOPK",
        "sort" if reason == "router_topk_sort" else "rowmax",
    )

    qm = object.__new__(VllmFp8MoEMethodTPU)
    qm._use_adaptive_fused_moe = False
    qm._tpu_activation_str = "silu"
    qm._tpu_topk_weights_float32 = reason == "fp32_topk_weights"
    qm._moe_exchange_module = bridge
    setattr(
        qm,
        bridge._OPS_ATTR,
        bridge.PairedMoeOps(
            logits_all_gather=Mock(),
            moe=Mock(),
            mesh=fake_mesh,
            threshold=511,
            use_paired_rs=True,
        ),
    )

    routed_experts = torch.nn.Module()
    routed_experts.quant_method = qm
    routed_experts.global_num_experts = 256
    routed_experts.scoring_func = "sigmoid"
    routed_experts.renormalize = True
    routed_experts.routed_scaling_factor = 1.0
    routed_experts.e_score_correction_bias = torch.zeros((256,), dtype=torch.float32)
    routed_experts.custom_routing_function = None
    routed_experts.hash_indices_table = None
    routed_experts.use_grouped_topk = False
    routed_experts.num_expert_group = 1
    routed_experts.topk_group = 1
    routed_experts.capture_fn = None
    routed_experts._tpu_routing_counts = None
    routed_experts.w13_weight = torch.empty((1, 6144, 1))

    router: object = object()
    if reason == "routing_simulator":
        router = object.__new__(RoutingSimulatorRouter)
    elif reason == "gate_bias":
        gate.bias = torch.zeros((256,), dtype=torch.bfloat16)
    elif reason == "bad_weight_shape":
        setattr(gate, WEIGHT_FLIPPED_ATTR, False)  # [6144, 256] != [256, 6144]
    elif reason == "bad_bf16x3_shape":
        gate.allow_tpu_bf16x3_router_gemm = True
        setattr(gate, BF16X3_WEIGHT_BUFFER, torch.zeros((2, 256, 6144)))
    elif reason == "quantized_gate":
        gate.quant_method = object.__new__(VllmFp8LinearMethodTPU)
    elif reason == "capture_fn":
        routed_experts.capture_fn = lambda _ids: None
    elif reason == "routing_counts":
        routed_experts._tpu_routing_counts = torch.zeros((256,), dtype=torch.int32)
    elif reason == "grouped_topk":
        routed_experts.use_grouped_topk = True
        routed_experts.num_expert_group = 8
        routed_experts.topk_group = 4
    elif reason == "bad_bias_shape":
        routed_experts.e_score_correction_bias = torch.zeros(
            (128,), dtype=torch.float32
        )

    class _FakeRunner(MoERunner):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.routed_experts = routed_experts
            self._shared_experts = NS(_layer=mlp)
            self.gate = gate
            self.router = router
            self._fse_fuse_gate = False
            self.shared_expert_gate = None
            self.routed_input_transform = None
            self.routed_output_transform = None
            self.routed_scaling_factor = 1.0
            self._forward_entry = "old"

        def _select_forward(self):
            return "no_shared_entry"

    runner = _FakeRunner()
    model = torch.nn.Module()
    model.moe = runner

    assert bridge.arm_shared_experts(model) == 1
    assert runner.gate is gate
    assert runner._shared_experts is None
    ops = getattr(qm, bridge._OPS_ATTR)
    assert ops.has_shared_experts is True
    assert ops.has_folded_router is False
    assert ops.moe is shared_op
    assert bridge.is_monolithic_exchange(qm) is False


if __name__ == "__main__":
    _run_logits_ag_on_reordered_mesh()
