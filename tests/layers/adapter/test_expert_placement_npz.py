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
"""CPU unit tests for .npz static expert placement and route counting."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_torchtpu import envs
from vllm_torchtpu.compilation import tpu_compiler
from vllm_torchtpu.layers.adapter import expert_placement, moe_routing, token_padding
from vllm_torchtpu.layers.core import expert_placement as core
from vllm_torchtpu.platforms.tpu_platform import TpuPlatform


class _FakeExpertMapManager:
    def __init__(self, num_experts: int, *, placement_strategy: str = "linear"):
        self._expert_map = torch.arange(num_experts, dtype=torch.int32)
        self.placement_strategy = placement_strategy
        self.num_fused_shared_experts = 0

    @property
    def expert_map(self):
        return self._expert_map


class _FakeMoELayer(torch.nn.Module):
    def __init__(
        self,
        name: str,
        *,
        num_experts: int,
        ep_size: int,
        ep_rank: int,
        dp_size: int = 1,
        dp_rank: int = 0,
        pcp_size: int = 1,
        use_ep: bool = True,
        enable_eplb: bool = False,
        is_sequence_parallel: bool = False,
        supports_internal_mk: bool = True,
        placement_strategy: str = "linear",
    ):
        super().__init__()
        self.layer_name = name
        self.global_num_experts = num_experts
        parallel = SimpleNamespace(
            use_ep=use_ep,
            ep_size=ep_size,
            ep_rank=ep_rank,
            dp_size=dp_size,
            dp_rank=dp_rank,
            pcp_size=pcp_size,
            enable_eplb=enable_eplb,
        )
        self.moe_config = SimpleNamespace(
            moe_parallel_config=parallel,
            ep_size=ep_size,
            ep_rank=ep_rank,
            experts_per_token=2,
            is_sequence_parallel=is_sequence_parallel,
        )
        self.expert_map_manager = _FakeExpertMapManager(
            num_experts, placement_strategy=placement_strategy
        )
        self.quant_method = SimpleNamespace(supports_internal_mk=supports_internal_mk)
        self.capture_fn = None
        self.custom_routing_function = None
        self.renormalize = False
        self.scoring_func = "softmax"
        self.use_grouped_topk = False
        self.num_expert_group = 1
        self.topk_group = 1
        self.routed_scaling_factor = 1.0
        self.e_score_correction_bias = None
        self._tpu_routing_counts = None
        self.map_updated = 0

    def update_expert_map_info(self) -> None:
        self.map_updated += 1


@pytest.fixture(autouse=True)
def _clean_state():
    expert_placement.clear_cache()
    token_padding.set_padding_state(None)
    yield
    expert_placement.clear_cache()
    token_padding.set_padding_state(None)


def test_default_env_flags_off():
    assert envs.TPU_MOE_EXPERT_PLACEMENT == ""
    assert envs.TPU_MOE_ROUTING_COUNTS_DIR == ""
    assert "TPU_MOE_EXPERT_PLACEMENT" in tpu_compiler._TPU_COMPILE_ENV_IGNORED
    assert "TPU_MOE_ROUTING_COUNTS_DIR" in tpu_compiler._TPU_COMPILE_ENV_IGNORED
    assert "TPU_MOE_EXPERT_PLACEMENT" in TpuPlatform.additional_env_vars
    assert "TPU_MOE_ROUTING_COUNTS_DIR" in TpuPlatform.additional_env_vars


def test_mutual_exclusion_with_json_placement(monkeypatch, tmp_path):
    path = str(tmp_path / "p.npz")
    core.save(path, np.arange(8, dtype=np.int32)[None, :], ["l0"], ep_size=2)
    monkeypatch.setenv("TPU_EXPERT_PLACEMENT", str(tmp_path / "p.json"))
    monkeypatch.setenv("TPU_MOE_EXPERT_PLACEMENT", path)
    layer = _FakeMoELayer("l0", num_experts=8, ep_size=2, ep_rank=0)
    with pytest.raises(ValueError, match="mutually exclusive"):
        expert_placement.place_experts_npz(layer)


@pytest.mark.parametrize("ep_size", [8, 16])
def test_place_experts_npz_dp1_partitions_exactly(monkeypatch, tmp_path, ep_size):
    num_experts = 64
    local = num_experts // ep_size
    rng = np.random.default_rng(ep_size)
    slots = rng.permutation(num_experts).astype(np.int32)
    path = str(tmp_path / f"p_ep{ep_size}.npz")
    core.save(path, slots[None, :], ["model.layers.0.mlp.experts"], ep_size=ep_size)
    monkeypatch.setenv("TPU_MOE_EXPERT_PLACEMENT", path)

    seen = {}
    for rank in range(ep_size):
        layer = _FakeMoELayer(
            "model.layers.0.mlp.experts",
            num_experts=num_experts,
            ep_size=ep_size,
            ep_rank=rank,
        )
        expert_placement.place_experts_npz(layer)
        assert layer.map_updated == 1
        expert_map = layer.expert_map_manager.expert_map.numpy()
        for e in range(num_experts):
            expected_rank = slots[e] // local
            expected_local = slots[e] % local
            if rank == expected_rank:
                assert expert_map[e] == expected_local
                assert e not in seen
                seen[e] = (rank, int(expert_map[e]))
            else:
                assert expert_map[e] == -1
        expert_placement.register_slots_buffer(layer, device=torch.device("cpu"))
        assert torch.equal(layer._expert_slots, torch.from_numpy(slots))
    assert len(seen) == num_experts


def test_place_experts_npz_with_replicas(monkeypatch, tmp_path):
    counts = np.array([1000, 100, 10, 10, 10, 10, 10, 10], dtype=np.float64)
    slot_table, rep_counts, num_slots = core.balance_with_replicas(
        counts, ep_size=2, extra_per_rank=1
    )
    path = str(tmp_path / "replicas.npz")
    core.save_replicas(
        path,
        slot_table[None, :, :],
        rep_counts[None, :],
        ["model.layers.0.mlp.experts"],
        ep_size=2,
        num_slots=num_slots,
    )
    monkeypatch.setenv("TPU_MOE_EXPERT_PLACEMENT", path)

    layer = _FakeMoELayer(
        "model.layers.0.mlp.experts", num_experts=8, ep_size=2, ep_rank=1
    )
    assert expert_placement.local_num_experts_override(layer, 4) == 5
    expert_placement.place_experts_npz(layer)
    assert expert_placement.num_slots(layer) == 10
    expert_placement.register_slots_buffer(layer, device=torch.device("cpu"))
    moe_routing.register_experts_start_buffer(layer, device=torch.device("cpu"))
    assert int(layer._experts_start.item()) == 5
    assert layer._expert_slot_table is not None
    assert layer._expert_rep_counts is not None

    out = expert_placement.to_slots(layer, torch.tensor([[0, -1], [0, 1]]))
    assert out[0, 1].item() == -1
    # Expert 0 has 2 replicas across rank 0 and rank 1.
    assert out[0, 0].item() != out[1, 0].item()


def test_place_experts_npz_rejects_invalid_configs(monkeypatch, tmp_path):
    path = str(tmp_path / "p.npz")
    core.save(path, np.arange(8, dtype=np.int32)[None, :], ["l0"], ep_size=2)
    monkeypatch.setenv("TPU_MOE_EXPERT_PLACEMENT", path)

    with pytest.raises(NotImplementedError, match="needs EP"):
        expert_placement.place_experts_npz(
            _FakeMoELayer("l0", num_experts=8, ep_size=2, ep_rank=0, use_ep=False)
        )
    with pytest.raises(NotImplementedError, match="linear placement"):
        expert_placement.place_experts_npz(
            _FakeMoELayer(
                "l0",
                num_experts=8,
                ep_size=2,
                ep_rank=0,
                placement_strategy="round_robin",
            )
        )
    with pytest.raises(NotImplementedError, match="EPLB"):
        expert_placement.place_experts_npz(
            _FakeMoELayer("l0", num_experts=8, ep_size=2, ep_rank=0, enable_eplb=True)
        )
    with pytest.raises(ValueError, match="over EP"):
        expert_placement.place_experts_npz(
            _FakeMoELayer("l0", num_experts=8, ep_size=4, ep_rank=0)
        )
    with pytest.raises(NotImplementedError, match="NVFP4"):
        expert_placement.register_slots_buffer(
            _FakeMoELayer("l0", num_experts=8, ep_size=2, ep_rank=0),
            device=torch.device("cpu"),
        )


def test_to_slots_and_route_integration(monkeypatch, tmp_path):
    slots = np.array([3, 1, 0, 2], dtype=np.int32)
    path = str(tmp_path / "p.npz")
    counts_dir = str(tmp_path / "counts")
    core.save(path, slots[None, :], ["l0"], ep_size=2)
    monkeypatch.setenv("TPU_MOE_EXPERT_PLACEMENT", path)
    monkeypatch.setenv("TPU_MOE_ROUTING_COUNTS_DIR", counts_dir)

    layer = _FakeMoELayer("l0", num_experts=4, ep_size=2, ep_rank=0)
    captured = []
    layer.capture_fn = lambda ids: captured.append(ids.clone())
    expert_placement.place_experts_npz(layer)
    expert_placement.register_slots_buffer(layer, device=torch.device("cpu"))

    # Token 0, 1 are real; token 2, 3 are padded.
    state = token_padding.TokenPaddingState.create(4, device=torch.device("cpu"))
    state.update(local_valid_tokens=2, local_padded_tokens=4)
    token_padding.set_padding_state(state)

    # Row 0 picks experts (0, 2); Row 1 picks (2, 1); padded rows pick (3, 3).
    router_logits = torch.tensor(
        [
            [10.0, 1.0, 8.0, 0.0],
            [0.0, 8.0, 10.0, 1.0],
            [0.0, 0.0, 1.0, 10.0],
            [0.0, 0.0, 1.0, 10.0],
        ]
    )
    hidden = torch.zeros((4, 2))
    _, routed = moe_routing.route(layer, hidden, router_logits)

    # capture_fn and counts see logical IDs; route returns slot IDs.
    assert captured[0].tolist() == [[0, 2], [2, 1], [3, 2], [3, 2]]
    assert routed.tolist() == [[3, 0], [0, 1], [2, 0], [2, 0]]
    assert expert_placement.routing_counts(layer).tolist() == [1, 1, 2, 0]

    # Negative IDs stay untouched for both int32 and int64.
    for dtype in (torch.int32, torch.int64):
        ids = torch.tensor([[0, -1], [2, 3]], dtype=dtype)
        out = expert_placement.to_slots(layer, ids)
        assert out.dtype == dtype
        assert out.tolist() == [[3, -1], [0, 2]]


def test_count_routes_dp_gathered_and_sp(monkeypatch, tmp_path):
    counts_dir = str(tmp_path / "counts")
    monkeypatch.setenv("TPU_MOE_ROUTING_COUNTS_DIR", counts_dir)

    # Gathered DP=2: rank 1 counts rows [2, 4), excluding padded row 3.
    layer_dp = _FakeMoELayer(
        "l_dp",
        num_experts=4,
        ep_size=2,
        ep_rank=1,
        dp_size=2,
        dp_rank=1,
        supports_internal_mk=False,
    )
    expert_placement.place_experts_npz(layer_dp)
    expert_placement.register_slots_buffer(layer_dp, device=torch.device("cpu"))
    state = token_padding.TokenPaddingState.create(4, device=torch.device("cpu"))
    state.update(local_valid_tokens=1, local_padded_tokens=2)
    token_padding.set_padding_state(state)
    expert_placement.count_routes(
        layer_dp, torch.tensor([[0, 0], [0, 0], [1, 2], [3, 3]], dtype=torch.int64)
    )
    assert expert_placement.routing_counts(layer_dp).tolist() == [0, 1, 1, 0]

    # SP=True with TP=2: rank 1 owns rows [2, 4); valid=3 -> row 2 real, row 3 pad.
    expert_placement.clear_cache()
    layer_sp = _FakeMoELayer(
        "l_sp",
        num_experts=4,
        ep_size=2,
        ep_rank=1,
        is_sequence_parallel=True,
    )
    expert_placement.place_experts_npz(layer_sp)
    expert_placement.register_slots_buffer(layer_sp, device=torch.device("cpu"))
    state_sp = token_padding.TokenPaddingState.create(
        4,
        device=torch.device("cpu"),
        sequence_parallel_rank=1,
        sequence_parallel_size=2,
    )
    state_sp.update(local_valid_tokens=3, local_padded_tokens=4)
    token_padding.set_padding_state(state_sp)
    expert_placement.count_routes(
        layer_sp, torch.tensor([[2, 3], [0, 1]], dtype=torch.int32)
    )
    assert expert_placement.routing_counts(layer_sp).tolist() == [0, 0, 1, 1]


def test_counts_writer_skips_warmup_and_flushes_final(monkeypatch, tmp_path):
    counts_dir = tmp_path / "counts"
    monkeypatch.setenv("TPU_MOE_ROUTING_COUNTS_DIR", str(counts_dir))

    layer = _FakeMoELayer(
        "l0", num_experts=4, ep_size=2, ep_rank=0, is_sequence_parallel=True
    )
    expert_placement.place_experts_npz(layer)
    expert_placement.register_slots_buffer(layer, device=torch.device("cpu"))

    import vllm.distributed.parallel_state as ps

    fake_group = SimpleNamespace(rank_in_group=0)
    monkeypatch.setattr(ps, "get_dp_group", lambda: fake_group)
    monkeypatch.setattr(ps, "get_pp_group", lambda: fake_group)
    monkeypatch.setattr(ps, "get_tensor_model_parallel_rank", lambda: 1)

    # Warm-up counts happen before the first write_counts() call.
    layer._tpu_npz_routing_counts.copy_(torch.tensor([10, 0, 0, 0], dtype=torch.int32))
    expert_placement.start_writing_counts()
    # First write_counts() records the warm-up baseline without adding it.
    expert_placement.write_counts()
    layer._tpu_npz_routing_counts.add_(torch.tensor([2, 3, 0, 1], dtype=torch.int32))
    expert_placement.write_counts(final=True)

    files = list(counts_dir.glob(f"{core.COUNTS_PREFIX}*.npz"))
    assert len(files) == 1
    assert "-tp1-" in files[0].name
    totals, names = core.load_counts([str(counts_dir)])
    assert names == ["l0"]
    assert totals.tolist() == [[2, 3, 0, 1]]


def test_npz_placement_updates_ep_weight_filter(monkeypatch, tmp_path):
    from vllm_torchtpu import model_loader_patches

    # Rank 1 owns logical experts {0, 3} under this non-linear placement;
    # the default linear filter would only keep {2, 3} and drop expert 0.
    slots = np.array([2, 0, 1, 3], dtype=np.int32)
    path = str(tmp_path / "p_filter.npz")
    core.save(path, slots[None, :], ["model.layers.0.mlp.experts"], ep_size=2)
    monkeypatch.setenv("TPU_MOE_EXPERT_PLACEMENT", path)
    fake_target_layers = lambda: 1  # noqa: E731
    fake_target_layers.cache_clear = lambda: None
    monkeypatch.setattr(expert_placement, "_target_layers", fake_target_layers)

    layer = _FakeMoELayer(
        "model.layers.0.mlp.experts", num_experts=4, ep_size=2, ep_rank=1
    )
    expert_placement.place_experts_npz(layer)

    assert expert_placement.has_applied_layers()
    linear_ids = {2, 3}
    # Placed layer uses its assigned set {0, 3} even with a different HF prefix.
    t_local = "model.language_model.layers.0.mlp.experts.0.gate_proj.weight"
    t_local_scale = (
        "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_2"
    )
    t_remote = "model.language_model.layers.0.mlp.experts.2.gate_proj.weight"
    assert expert_placement.fetch_filter_ids(t_local) == frozenset({0, 3})
    assert not model_loader_patches._should_skip(t_local, linear_ids)
    assert not model_loader_patches._should_skip(t_local_scale, linear_ids)
    assert model_loader_patches._should_skip(t_remote, linear_ids)
    # Unplaced MTP layer falls back to the linear filter.
    t_mtp_linear = "mtp.layers.0.mlp.experts.2.gate_proj.weight"
    t_mtp_other = "mtp.layers.0.mlp.experts.0.gate_proj.weight"
    assert expert_placement.fetch_filter_ids(t_mtp_linear) is None
    assert not model_loader_patches._should_skip(t_mtp_linear, linear_ids)
    assert model_loader_patches._should_skip(t_mtp_other, linear_ids)

    expert_placement.reset_model_state()
    assert not expert_placement.has_applied_layers()
    assert expert_placement.fetch_filter_ids(t_local) is None
