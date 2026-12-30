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

import sys
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, Mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import PartitionSpec

from vllm_torchtpu.distributed.ep_mesh import EP_AXIS_NAME
from vllm_torchtpu.layers.adapter import paired_moe as bridge
from vllm_torchtpu.layers.core import paired_moe as core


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
def test_select_reduction_in_ep_rank_order(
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
    pack, experts, paired_rs = Mock(), Mock(), Mock()
    monkeypatch.setattr(core, "lax", collectives)
    monkeypatch.setattr(core.packed_lhs, "pack", pack)
    monkeypatch.setattr(core, "fused_moe_func", experts)
    monkeypatch.setattr(core, "paired_reduce_scatter", paired_rs)
    core.paired_ep_moe(
        x,
        *(Mock() for _ in range(7)),
        axis_name="ep",
        onehot_threshold=511,
        use_paired_rs=paired,
    )
    packed = tokens == 1024
    assert pack.call_count == int(packed)
    assert experts.call_args.kwargs["lhs_prepacked"] is packed
    collectives.all_gather.assert_called_once_with(
        pack.return_value if packed else x, "ep", axis=0, tiled=True
    )
    collectives.switch.assert_not_called()
    if paired and packed:
        paired_rs.assert_called_once_with(experts.return_value, axis_name="ep")
        collectives.psum_scatter.assert_not_called()
    else:
        paired_rs.assert_not_called()
        collectives.psum_scatter.assert_called_once_with(
            experts.return_value, "ep", scatter_dimension=0, tiled=True
        )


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
    assert captured["name"] == "pallas::paired_ep_logits_all_gather"
    assert captured["mesh"] is hmesh
    assert captured["in_specs"] == (spec,)
    assert captured["out_specs"] == spec
    assert captured["fn"].__annotations__ == {"x": jax.Array, "return": jax.Array}
    for rows, dtype in ((16, torch.bfloat16), (1024, torch.float32)):
        sample = torch.empty((rows, 256), dtype=dtype)
        fake_out = captured["fake"](sample)
        assert fake_out.shape == (rows * 4, 256)
        assert fake_out.dtype == dtype


@pytest.mark.parametrize("tokens_per_rank", [16, 64])
@pytest.mark.parametrize("paired_rs", [True, False])
def test_chip_swapped_gather_order_is_bit_exact_per_rank(tokens_per_rank, paired_rs):
    """Gathering router_logits and x in [2, 3, 0, 1] order with per-rank
    experts_start and reducing back by mesh index yields bit-exact outputs per
    EP rank vs [0, 1, 2, 3] order, for both paired BF16 reduction and psum_scatter."""
    gen = torch.Generator().manual_seed(42)
    ep_size, experts_per_rank, hidden, topk = 4, 4, 16, 2
    num_experts = ep_size * experts_per_rank

    x_by_rank = [
        torch.randn((tokens_per_rank, hidden), generator=gen, dtype=torch.bfloat16)
        for _ in range(ep_size)
    ]
    logits_by_rank = [
        torch.randn((tokens_per_rank, num_experts), generator=gen, dtype=torch.float32)
        for _ in range(ep_size)
    ]
    expert_weights = torch.randn(
        (num_experts, hidden, hidden), generator=gen, dtype=torch.bfloat16
    )

    def run_mesh(order: tuple[int, ...]) -> dict[int, torch.Tensor]:
        # Both logits and hidden states gather in `order`
        # (mesh index m -> EP rank order[m]).
        gathered_x = torch.cat([x_by_rank[r] for r in order], dim=0)
        gathered_logits = torch.cat([logits_by_rank[r] for r in order], dim=0)
        probs = gathered_logits.softmax(dim=-1)
        topk_w, topk_ids = torch.topk(probs, k=topk, dim=-1)
        topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True)).to(torch.bfloat16)

        # Each mesh position m owns EP rank `r = order[m]`'s experts via its own
        # `experts_start = r * experts_per_rank` (not `m * experts_per_rank`).
        partials_by_mesh_idx = []
        for ep_rank in order:
            start = ep_rank * experts_per_rank
            end = start + experts_per_rank
            partial = torch.zeros_like(gathered_x)
            for e in range(start, end):
                mask = topk_ids == e
                if mask.any():
                    tok_idx, k_idx = mask.nonzero(as_tuple=True)
                    proj = (gathered_x[tok_idx] @ expert_weights[e]).to(torch.bfloat16)
                    partial.index_add_(
                        0,
                        tok_idx,
                        (proj * topk_w[tok_idx, k_idx].unsqueeze(-1)).to(
                            torch.bfloat16
                        ),
                    )
            partials_by_mesh_idx.append(partial)

        # Reduce-scatter block m back to mesh index m (= EP rank order[m]).
        out_by_ep_rank = {}
        for m, ep_rank in enumerate(order):
            sl = slice(m * tokens_per_rank, (m + 1) * tokens_per_rank)
            if paired_rs:
                # Two-hop BF16 tree from paired_reduce_scatter:
                # (local_pair_sum) + (remote_pair_sum), where sibling is m ^ 1
                # and remote peer is m ^ 2.
                local_sum = (
                    partials_by_mesh_idx[m][sl] + partials_by_mesh_idx[m ^ 1][sl]
                )
                remote_sum = (
                    partials_by_mesh_idx[m ^ 2][sl] + partials_by_mesh_idx[m ^ 3][sl]
                )
                out_by_ep_rank[ep_rank] = local_sum + remote_sum
            else:
                # Standard psum_scatter across mesh ranks (order-independent in fp32
                # sum over disjoint expert contributions: at most topk ranks contribute
                # per token, summed in EP-rank order for deterministic comparison).
                acc = torch.zeros((tokens_per_rank, hidden), dtype=torch.float32)
                for p in partials_by_mesh_idx:
                    acc = acc + p[sl].float()
                out_by_ep_rank[ep_rank] = acc.to(torch.bfloat16)
        return out_by_ep_rank

    ref = run_mesh((0, 1, 2, 3))
    swapped = run_mesh((2, 3, 0, 1))
    for ep_rank in range(ep_size):
        assert torch.equal(swapped[ep_rank], ref[ep_rank])


def test_fp8_apply_monolithic_uses_paired_logits_all_gather(monkeypatch):
    """Armed VllmFp8MoEMethodTPU.apply_monolithic gathers router_logits via
    paired_ops.logits_all_gather rather than get_dp_group().all_gather."""
    from vllm.distributed import parallel_state

    from vllm_torchtpu.layers.adapter.quantization.fp8 import VllmFp8MoEMethodTPU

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
    method._paired_moe_ops = bridge.PairedMoeOps(
        logits_all_gather=logits_ag, moe=moe_op
    )
    assert method.supports_internal_mk is True

    monkeypatch.setattr(
        parallel_state,
        "get_dp_group",
        Mock(side_effect=AssertionError("must not call get_dp_group().all_gather")),
    )

    layer = MagicMock()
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
