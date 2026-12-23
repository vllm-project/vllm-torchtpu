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
"""Unit and TPU tests for manifest-backed `RaidenWorkerSync` and engine."""

from __future__ import annotations

import importlib.util
import math
import re
from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn

from tests.weight_sync._fakes import (
    Qwen2ForCausalLM,
    Qwen3_5MoeForCausalLM,
    RMSNorm,
)
from vllm_torchtpu.weight_sync import raiden_worker_sync
from vllm_torchtpu.weight_sync.manifest_generator import generate_manifest_dict
from vllm_torchtpu.weight_sync.weight_installer import ShardingCoords


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


_HAS_TORCH_TPU_AND_TPU_SYNC = _has_module("torch_tpu") and _has_module(
    "tpu_sync.api.torch.weight_synchronizer"
)


@contextmanager
def _patched_ws(
    *,
    local_port: int = 19500,
    listener_port: int = 29500,
    endpoints: list[dict[str, Any]] | None = None,
) -> Iterator[tuple[MagicMock, MagicMock]]:
    ws_inst = MagicMock()
    ws_inst.num_shards = 1
    ws_inst.local_port = local_port
    ws_inst.listener_port = listener_port
    ws_inst.get_local_endpoints.return_value = (
        endpoints
        if endpoints is not None
        else [{"endpoint": f"10.0.0.1:{local_port}", "shards": [0]}]
    )
    ws_inst.get_metrics.return_value = {"last_h2d_time_ms": 1.25}
    ws_cls = MagicMock(return_value=ws_inst)
    with (
        patch.object(
            raiden_worker_sync,
            "_ws_lib",
            SimpleNamespace(WeightSynchronizer=ws_cls),
        ),
        patch.object(raiden_worker_sync, "_check_bindable"),
    ):
        yield ws_cls, ws_inst


def test_collect_variables_preserves_exact_wrapper_prefixes() -> None:
    vlm = nn.Module()
    vlm.language_model = Qwen2ForCausalLM(tp_size=1, tie_word_embeddings=False)
    variables = raiden_worker_sync.collect_variables_from_manifest(vlm, tp_size=1)
    names = [v.name for v in variables]
    assert "language_model.model.embed_tokens.weight" in names
    assert "language_model.lm_head.weight" in names
    assert names == sorted(names)


def test_collect_variables_from_manifest_qwen2_tied_and_sharded() -> None:
    model = Qwen2ForCausalLM(tp_size=2, tie_word_embeddings=True)
    variables = raiden_worker_sync.collect_variables_from_manifest(model, tp_size=2)
    by_name = {v.name: v for v in variables}

    # Tied lm_head shares buffer with embed_tokens and must not be duplicated.
    assert "model.embed_tokens.weight" in by_name
    assert "lm_head.weight" not in by_name
    assert by_name["model.embed_tokens.weight"].shard_domain == "tp"
    assert by_name["model.embed_tokens.weight"].shard_dim == 0
    assert by_name["model.embed_tokens.weight"].num_shards == 2

    # Flipped column-parallel QKV/gate_up shard on dim 1; row-parallel on dim 0.
    assert by_name["model.layers.0.self_attn.qkv_proj.weight"].shard_domain == "tp"
    assert by_name["model.layers.0.self_attn.qkv_proj.weight"].shard_dim == 1
    assert by_name["model.layers.0.self_attn.o_proj.weight"].shard_dim == 0
    assert by_name["model.layers.0.input_layernorm.weight"].shard_domain == "replicated"
    assert by_name["model.layers.0.input_layernorm.weight"].shard_dim is None

    # Sorted deterministically by exact parameter name.
    assert [v.name for v in variables] == sorted(v.name for v in variables)


def test_collect_variables_from_manifest_qwen35_moe_ep_and_tmp_rules() -> None:
    # Qwen3.5-MoE has __tmp__:* chained rules (GDN) + EP-sharded RoutedExperts.
    model = Qwen3_5MoeForCausalLM(tp_size=2, ep_size=2, moe_tp_size=1)
    manifest = generate_manifest_dict(model, tp_size=2, dp_size=1, ep_size=2)
    coords = ShardingCoords(
        tp_rank=0, tp_size=2, dp_rank=0, dp_size=1, ep_rank=0, ep_size=2, moe_tp_size=1
    )
    variables = raiden_worker_sync.collect_variables_from_manifest(
        model, manifest=manifest, coords=coords
    )
    by_name = {v.name: v for v in variables}

    # Intermediate __tmp__:* keys must never be bound.
    assert not any(name.startswith("__tmp__:") for name in by_name)

    # Routed experts sharded on EP axis 0 (nested under VllmMoERunner).
    w13_key = "model.layers.0.mlp.experts.routed_experts.w13_weight"
    w2_key = "model.layers.0.mlp.experts.routed_experts.w2_weight"
    assert by_name[w13_key].shard_domain == "ep"
    assert by_name[w13_key].shard_dim == 0
    assert by_name[w13_key].num_shards == 2
    assert by_name[w2_key].shard_domain == "ep"
    assert by_name[w2_key].shard_dim == 0

    # GDN projections, 3D conv1d (must stay TP-sharded under EP, not replicated),
    # and 1D head-sharded A_log/dt_bias.
    assert by_name["model.layers.0.linear_attn.in_proj_qkvz.weight"].shard_domain == (
        "tp"
    )
    assert by_name["model.layers.0.linear_attn.conv1d.weight"].shard_domain == "tp"
    assert by_name["model.layers.0.linear_attn.conv1d.weight"].shard_dim == 0
    assert by_name["model.layers.0.linear_attn.conv1d.weight"].num_shards == 2
    assert by_name["model.layers.0.linear_attn.A_log"].shard_domain == "tp"
    assert by_name["model.layers.0.linear_attn.A_log"].shard_dim == 0

    # validate_stripes rejects mismatched coords.
    bad_coords = ShardingCoords(tp_size=4, ep_size=2, moe_tp_size=1)
    with pytest.raises(ValueError, match="Manifest stripe tp_size=2"):
        raiden_worker_sync.collect_variables_from_manifest(
            model, manifest=manifest, coords=bad_coords
        )


def test_collect_variables_from_manifest_tp_only_moe() -> None:
    # TP-sharded MoE (ep_size=1, moe_tp_size=2) emits "moe_tp" in rule["sharding"].
    model = Qwen3_5MoeForCausalLM(tp_size=2, ep_size=1, moe_tp_size=2)
    variables = raiden_worker_sync.collect_variables_from_manifest(
        model, tp_size=2, dp_size=1, ep_size=1
    )
    by_name = {v.name: v for v in variables}
    w13_key = "model.layers.0.mlp.experts.routed_experts.w13_weight"
    w2_key = "model.layers.0.mlp.experts.routed_experts.w2_weight"
    assert by_name[w13_key].shard_domain == "tp"
    assert by_name[w13_key].num_shards == 2
    assert by_name[w2_key].shard_domain == "tp"
    assert by_name[w2_key].num_shards == 2


def test_collect_variables_rejects_multi_axis_hybrid_ep_tp() -> None:
    model = Qwen3_5MoeForCausalLM(tp_size=2, ep_size=2, moe_tp_size=2)
    with pytest.raises(NotImplementedError, match="multi-axis sharding"):
        raiden_worker_sync.collect_variables_from_manifest(
            model, tp_size=2, dp_size=2, ep_size=2
        )


def test_check_bindable_valid_and_invalid_tensors() -> None:
    def _fake_tensor(
        *,
        device_type: str = "tpu",
        dtype: torch.dtype = torch.bfloat16,
        contiguous: bool = True,
        offset: int = 0,
        shape: tuple[int, ...] = (4, 8),
        ptr: int = 0x1000,
    ) -> SimpleNamespace:
        return SimpleNamespace(
            device=SimpleNamespace(type=device_type),
            dtype=dtype,
            shape=shape,
            is_contiguous=lambda: contiguous,
            storage_offset=lambda: offset,
            dim=lambda: len(shape),
            numel=lambda: math.prod(shape),
            data_ptr=lambda: ptr,
        )

    def _var(tensor: Any) -> raiden_worker_sync.BoundVariable:
        return raiden_worker_sync.BoundVariable(
            name="layers.0.w",
            tensor=tensor,
            shard_dim=None,
            num_shards=1,
            shard_domain="replicated",
            global_shape=tuple(tensor.shape),
        )

    # Valid contiguous root TPU tensor passes.
    raiden_worker_sync._check_bindable(_var(_fake_tensor()))

    # Non-TPU device (real CPU tensor).
    with pytest.raises(ValueError, match="expected TPU tensor"):
        raiden_worker_sync._check_bindable(
            _var(torch.zeros((4, 8), dtype=torch.bfloat16))
        )

    # Unsupported dtype.
    with pytest.raises(ValueError, match="unsupported tensor dtype"):
        raiden_worker_sync._check_bindable(_var(_fake_tensor(dtype=torch.int8)))

    # Non-contiguous view.
    with pytest.raises(ValueError, match="contiguous root view"):
        raiden_worker_sync._check_bindable(_var(_fake_tensor(contiguous=False)))

    # Non-zero storage_offset.
    with pytest.raises(ValueError, match="contiguous root view"):
        raiden_worker_sync._check_bindable(_var(_fake_tensor(offset=4)))

    # 0-D and empty shapes (including zero-size higher-rank dims).
    with pytest.raises(ValueError, match="empty or 0-D"):
        raiden_worker_sync._check_bindable(_var(_fake_tensor(shape=())))
    with pytest.raises(ValueError, match="empty or 0-D"):
        raiden_worker_sync._check_bindable(_var(_fake_tensor(shape=(0, 8))))
    with pytest.raises(ValueError, match="empty or 0-D"):
        raiden_worker_sync._check_bindable(_var(_fake_tensor(shape=(4, 0))))

    # Unmaterialized tensor (data_ptr == 0).
    with pytest.raises(ValueError, match="unmaterialized tensor"):
        raiden_worker_sync._check_bindable(_var(_fake_tensor(ptr=0)))


def test_raiden_worker_sync_lifecycle_metadata_h2d_and_checksums() -> None:
    model = Qwen3_5MoeForCausalLM(tp_size=2, ep_size=2, moe_tp_size=1)
    coords = ShardingCoords(
        tp_rank=1,
        tp_size=2,
        dp_rank=0,
        dp_size=1,
        ep_rank=1,
        ep_size=2,
        moe_tp_rank=0,
        moe_tp_size=1,
    )
    with (
        _patched_ws() as (ws_cls, ws_inst),
        patch("vllm_torchtpu.utils.synchronize_device") as mock_sync,
    ):
        sync = raiden_worker_sync.RaidenWorkerSync(
            "replica_rollout-0",
            worker_index=0,
            coords=coords,
        )
        assert not sync.bound
        sync.bind(model)
        assert sync.bound
        assert ws_cls.call_count == 1

        meta = sync.metadata_dict()
        assert meta["unit"] == {
            "job_name": "replica_rollout-0",
            "job_replica_id": "1",
        }
        assert "transport_type" not in meta
        assert meta["control_plane_rpc_address"] == "10.0.0.1:29500"
        assert meta["shards"] == ["10.0.0.1:19500"]
        assert meta["mesh_shape"] == [2]
        assert meta["mesh_axes"] == ["tp"]
        assert len(meta["variables"]) == len(sync.variables)

        # Re-bind with identical tensors does not recreate or rebind.
        sync.bind(model)
        assert ws_cls.call_count == 1
        ws_inst.bind_weights.assert_not_called()

        # H2D with valid uuid triggers wait + whole-device sync.
        sync.h2d(uuid=42)
        ws_inst.wait_for_transfer_completion.assert_called_once_with(42)
        mock_sync.assert_called_once()
        assert sync.metrics() == {
            "last_h2d_time_ms": 1.25,
            "h2d_tail_ms": 1.25,
        }

        # Invalid uuid rejected.
        for bad_uuid in (0, -1, True, None):
            with pytest.raises(ValueError, match="uuid"):
                sync.h2d(uuid=bad_uuid)  # type: ignore[arg-type]

        # Checksums match manual L1 sums.
        sums = sync.checksums(sample=2)
        expected_total = math.fsum(
            float(v.tensor.detach().abs().sum(dtype=torch.float32).item())
            for v in sync.variables
        )
        assert sums["__tensor_count__"] == len(sync.variables)
        assert sums["__element_count__"] == sum(
            v.tensor.numel() for v in sync.variables
        )
        assert math.isclose(sums["__grand_total__"], expected_total, rel_tol=1e-5)

        assert "replica_rollout-0" in sync.describe()

        # Shape change forces shutdown + recreate on rebind.
        small = nn.Module()
        small.norm = RMSNorm(8)
        sync.bind(small)
        assert ws_inst.shutdown.call_count == 1
        assert ws_cls.call_count == 2

        sync.shutdown()
        assert not sync.bound
        assert ws_inst.shutdown.call_count == 2


def test_topology_and_config_validation() -> None:
    with pytest.raises(ValueError, match="worker_index"):
        raiden_worker_sync.RaidenWorkerSync("rollout", worker_index=-1)
    with pytest.raises(ValueError, match="tp_rank"):
        raiden_worker_sync.RaidenWorkerSync("rollout", tp_rank=2, tp_size=2)
    with pytest.raises(ValueError, match="dp_rank"):
        raiden_worker_sync.RaidenWorkerSync("rollout", dp_rank=1, dp_size=1)
    with pytest.raises(ValueError, match="parallelism"):
        raiden_worker_sync.RaidenWorkerSync("rollout", parallelism=0)
    with pytest.raises(ValueError, match="parallelism"):
        raiden_worker_sync.RaidenWorkerSync("rollout", parallelism=True)  # type: ignore[arg-type]

    assert raiden_worker_sync.local_ip("2001:db8::1") == "[2001:db8::1]"
    assert (
        raiden_worker_sync._routable_endpoint("127.0.0.1:19500", "10.0.0.9")
        == "10.0.0.9:19500"
    )
    assert (
        raiden_worker_sync._routable_endpoint("[::1]:19500", "10.0.0.9")
        == "10.0.0.9:19500"
    )

    assert (
        raiden_worker_sync.get_raiden_sync_config(None)
        == raiden_worker_sync.RaidenSyncConfig()
    )
    valid_cfg = SimpleNamespace(
        additional_config={
            raiden_worker_sync.RAIDEN_RL_AUTO_H2D_KEY: False,
            raiden_worker_sync.RAIDEN_RL_PARALLELISM_KEY: 8,
            raiden_worker_sync.RAIDEN_RL_BIND_IP_KEY: " 10.0.0.5 ",
            raiden_worker_sync.RAIDEN_RL_VERIFY_WEIGHTS_KEY: True,
        }
    )
    assert raiden_worker_sync.get_raiden_sync_config(valid_cfg) == (
        raiden_worker_sync.RaidenSyncConfig(
            auto_h2d=False,
            parallelism=8,
            bind_ip="10.0.0.5",
            verify_weights=True,
        )
    )
    for bad_extra in (
        {raiden_worker_sync.RAIDEN_RL_AUTO_H2D_KEY: "false"},
        {raiden_worker_sync.RAIDEN_RL_PARALLELISM_KEY: 0},
        {raiden_worker_sync.RAIDEN_RL_PARALLELISM_KEY: True},
        {raiden_worker_sync.RAIDEN_RL_BIND_IP_KEY: 123},
        {raiden_worker_sync.RAIDEN_RL_VERIFY_WEIGHTS_KEY: "true"},
    ):
        with pytest.raises(ValueError, match="additional_config"):
            raiden_worker_sync.get_raiden_sync_config(
                SimpleNamespace(additional_config=bad_extra)
            )


def test_dp_metadata_mesh_shape_listener_port_zero_and_parallel_h2h() -> None:
    model = Qwen3_5MoeForCausalLM(tp_size=2, ep_size=4, moe_tp_size=1)
    coords = ShardingCoords(
        tp_rank=1,
        tp_size=2,
        dp_rank=1,
        dp_size=2,
        ep_rank=3,
        ep_size=4,
        moe_tp_rank=0,
        moe_tp_size=1,
    )
    with (
        _patched_ws(
            listener_port=0,
            endpoints=[{"endpoint": "127.0.0.1:19500", "shards": [0]}],
        ) as (_, ws_inst),
        patch.object(raiden_worker_sync, "local_ip", return_value="10.0.0.7"),
        patch("vllm_torchtpu.utils.synchronize_device") as mock_sync,
    ):
        sync = raiden_worker_sync.RaidenWorkerSync(
            "replica_rollout-0",
            worker_index=0,
            coords=coords,
            auto_h2d=False,
        )
        sync.bind(model)
        meta = sync.metadata_dict()
        assert meta["mesh_shape"] == [2, 2]
        assert meta["mesh_axes"] == ["dp", "tp"]
        assert meta["control_plane_rpc_address"] == ""
        assert meta["shards"] == ["10.0.0.7:19500"]

        vars_by_name = {v["name"]: v for v in meta["variables"]}
        ep_var = vars_by_name["model.layers.0.mlp.experts.routed_experts.w13_weight"]
        assert ep_var["sharding_spec"] == ["dp,tp", "", ""]
        assert ep_var["global_shard_indices"] == [3]  # dp_rank*tp_size + tp_rank

        # With auto_h2d=False, h2d() must call sync.h2d() explicitly.
        sync.h2d(uuid=7)
        ws_inst.wait_for_transfer_completion.assert_called_once_with(7)
        ws_inst.h2d.assert_called_once_with()
        mock_sync.assert_called_once()


def test_h2d_rejects_rebound_or_realiased_parameter_storage() -> None:
    model = Qwen2ForCausalLM(tp_size=1)
    with _patched_ws() as (_, ws_inst):
        sync = raiden_worker_sync.RaidenWorkerSync("replica_rollout-0")
        sync.bind(model)

        # Replacing param.data changes the live parameter's data_ptr().
        norm_param = model.model.norm.weight
        old_ptr = norm_param.data.data_ptr()
        norm_param.data = norm_param.data.clone()
        new_ptr = norm_param.data.data_ptr()
        assert new_ptr != old_ptr
        with pytest.raises(RuntimeError, match="storage pointer changed since bind"):
            sync.h2d(uuid=1)
        ws_inst.wait_for_transfer_completion.assert_not_called()
        ws_inst.bind_weights.assert_not_called()

        # Re-binding re-registers the new tensor buffers on the native synchronizer.
        sync.bind(model)
        ws_inst.bind_weights.assert_called_once()
        rebound_ptrs = {
            t.data_ptr()
            for group in ws_inst.bind_weights.call_args.args[0]
            for t in group
        }
        assert new_ptr in rebound_ptrs
        assert old_ptr not in rebound_ptrs
        with patch("vllm_torchtpu.utils.synchronize_device"):
            sync.h2d(uuid=2)
        ws_inst.wait_for_transfer_completion.assert_called_once_with(2)

        # Removing a bound parameter from the model must fail pointer verification.
        del model.model.norm._parameters["weight"]
        with pytest.raises(RuntimeError, match="no longer present on the model"):
            sync.check_bound_ptrs_unchanged()


def test_raiden_weight_transfer_engine_session_abort_and_ptr_drift_recovery() -> None:
    from vllm.config.weight_transfer import WeightTransferConfig

    model = Qwen2ForCausalLM(tp_size=1)
    vllm_cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            data_parallel_size=1,
            enable_expert_parallel=False,
            enable_eplb=False,
            eplb_config=None,
        ),
        model_config=SimpleNamespace(quantization=None, hf_config=None),
        additional_config={},
    )
    wt_cfg = WeightTransferConfig(backend="raiden")
    engine = raiden_worker_sync.RaidenWeightTransferEngine(
        wt_cfg,
        vllm_cfg,  # type: ignore[arg-type]
        torch.device("cpu"),
        model,
    )

    # Calling init_transfer_engine before set_sharding_coords must fail closed
    # instead of silently falling back to rank 0.
    with pytest.raises(RuntimeError, match="set_sharding_coords"):
        engine.init_transfer_engine(engine.parse_init_info({"job_name": "rollout"}))

    engine.set_sharding_coords(ShardingCoords())

    # Bool parallelism must be rejected rather than coerced to 1.
    with pytest.raises(ValueError, match="parallelism"):
        engine.init_transfer_engine(
            engine.parse_init_info({"job_name": "rollout", "parallelism": True})
        )

    with (
        _patched_ws() as (_, ws_inst),
        patch("vllm_torchtpu.utils.synchronize_device"),
    ):
        # auto_h2d=True: finish_weight_update without update_weights must raise.
        engine.init_transfer_engine(
            engine.parse_init_info({"job_name": "rollout", "auto_h2d": True})
        )
        engine.start_weight_update()
        assert engine.has_incomplete_weight_update
        with pytest.raises(RuntimeError, match="auto_h2d=True"):
            engine.finish_weight_update()
        assert engine.has_incomplete_weight_update

        # Committing update_weights(uuid) allows finish_weight_update to succeed.
        engine.update_weights({"uuid": 11, "verify_weights": True})
        ws_inst.wait_for_transfer_completion.assert_called_once_with(11)
        ws_inst.h2d.assert_not_called()
        assert engine.last_checksums["__tensor_count__"] > 0
        engine.finish_weight_update()
        assert not engine.has_incomplete_weight_update

        # Pointer drift is caught in start_weight_update BEFORE opening session,
        # so caller can immediately rebind via init_transfer_engine and retry.
        norm_param = model.model.norm.weight
        old_ptr = norm_param.data.data_ptr()
        norm_param.data = norm_param.data.clone()
        new_ptr = norm_param.data.data_ptr()
        assert new_ptr != old_ptr
        with pytest.raises(RuntimeError, match="storage pointer changed since bind"):
            engine.start_weight_update()
        assert not engine.weight_update_active
        assert not engine.has_incomplete_weight_update
        ws_inst.bind_weights.assert_not_called()

        engine.init_transfer_engine(
            engine.parse_init_info({"job_name": "rollout", "auto_h2d": True})
        )
        ws_inst.bind_weights.assert_called_once()
        rebound_ptrs = {
            t.data_ptr()
            for group in ws_inst.bind_weights.call_args.args[0]
            for t in group
        }
        assert new_ptr in rebound_ptrs
        assert old_ptr not in rebound_ptrs
        engine.start_weight_update()
        engine.update_weights({"uuid": 12})
        engine.finish_weight_update()
        assert not engine.has_incomplete_weight_update

        # auto_h2d=False: pre-H2D abort without update_weights is permitted,
        # and update_weights explicitly commits sync.h2d().
        engine.init_transfer_engine(
            engine.parse_init_info({"job_name": "rollout", "auto_h2d": False})
        )
        engine.start_weight_update()
        engine.finish_weight_update()
        assert not engine.has_incomplete_weight_update

        engine.start_weight_update()
        engine.update_weights({"uuid": 13})
        ws_inst.wait_for_transfer_completion.assert_called_with(13)
        ws_inst.h2d.assert_called_once_with()
        engine.finish_weight_update()

        # Invalid parallelism=0 fails before tearing down the existing binding.
        prev_shutdowns = ws_inst.shutdown.call_count
        with pytest.raises(ValueError, match="parallelism"):
            engine.init_transfer_engine(
                engine.parse_init_info({"job_name": "rollout", "parallelism": 0})
            )
        assert ws_inst.shutdown.call_count == prev_shutdowns

        engine.shutdown()
        assert not engine.has_incomplete_weight_update


# ---------------------------------------------------------------------------
# Delta weight sync, mesh-shape inspection, and round metrics
# ---------------------------------------------------------------------------

_QKV = "model.layers.0.self_attn.qkv_proj.weight"
_O_PROJ = "model.layers.0.self_attn.o_proj.weight"
_EMBED = "model.embed_tokens.weight"
_DELTA_SPEC = {"capacity": 64, "trainer_shards": [4, 2]}


def _ws_patch_layers(
    ws_inst: MagicMock, names: list[str], native: dict[int, dict[str, Any]]
) -> None:
    """Make the fake synchronizer report one patch layer per delta entry."""
    ws_inst.delta_patch_layers.return_value = [
        {
            "patch_layer_idx": len(names) + i,
            "weight_layer_idx": idx,
            "patch_capacity": spec["patch_capacity"],
            "segment_words": 8 + spec["patch_capacity"],
            "segments_per_shard": [1],
        }
        for i, (idx, spec) in enumerate(sorted(native.items()))
    ]


@pytest.mark.parametrize(
    "bad",
    [
        "not-a-mapping",
        {"": _DELTA_SPEC},
        {3: _DELTA_SPEC},
        {_QKV: [64, [4, 2]]},
        {_QKV: {"capacity": 64}},
        {_QKV: {**_DELTA_SPEC, "extra": 1}},
        {_QKV: {"capacity": True, "trainer_shards": [4, 2]}},
        {_QKV: {"capacity": 0, "trainer_shards": [4, 2]}},
        {_QKV: {"capacity": 1 << 32, "trainer_shards": [4, 2]}},
        {_QKV: {"capacity": 64, "trainer_shards": "42"}},
        {_QKV: {"capacity": 64, "trainer_shards": []}},
        {_QKV: {"capacity": 64, "trainer_shards": [0, 2]}},
        {_QKV: {"capacity": 64, "trainer_shards": [True, 2]}},
        {_QKV: {"capacity": 64, "trainer_shards": [4, 2.0]}},
    ],
)
def test_delta_layers_spec_validation_rejects(bad: Any) -> None:
    with pytest.raises(ValueError, match="delta_layers"):
        raiden_worker_sync.RaidenWorkerSync("rollout", delta_layers=bad)


def test_delta_layers_normalization_accepts_tuples_and_none() -> None:
    sync = raiden_worker_sync.RaidenWorkerSync(
        "rollout", delta_layers={_QKV: {"capacity": 64, "trainer_shards": (4, 2)}}
    )
    assert sync.delta_enabled
    copied = sync.delta_layers
    assert copied == {_QKV: {"capacity": 64, "trainer_shards": [4, 2]}}
    # Mutating the returned dict/list must not mutate internal binding state.
    copied[_QKV]["trainer_shards"].append(99)
    assert sync.delta_layers == {_QKV: {"capacity": 64, "trainer_shards": [4, 2]}}
    for off in (None, {}):
        off_sync = raiden_worker_sync.RaidenWorkerSync("rollout", delta_layers=off)
        assert not off_sync.delta_enabled
        assert off_sync.delta_layers == {}


def test_delta_off_keeps_legacy_native_call_and_metadata() -> None:
    model = Qwen2ForCausalLM(tp_size=1)
    with _patched_ws() as (ws_cls, ws_inst):
        sync = raiden_worker_sync.RaidenWorkerSync("rollout")
        sync.bind(model)
        assert "delta_layers" not in ws_cls.call_args.kwargs
        meta = sync.metadata_dict()
        assert not any(
            v["name"].endswith(raiden_worker_sync.DELTA_PATCH_SUFFIX)
            for v in meta["variables"]
        )
        assert sync._patch_variables(sync.variable_dicts()) == []
        # Older wheels lack delta_patch_layers(); it must never be touched.
        ws_inst.delta_patch_layers.assert_not_called()
        assert "(0 delta-encoded)" in sync.describe()


def test_delta_on_resolves_exact_keys_and_publishes_patches() -> None:
    model = Qwen2ForCausalLM(tp_size=2)
    coords = ShardingCoords(tp_rank=1, tp_size=2)
    delta_layers = {
        _QKV: _DELTA_SPEC,
        _O_PROJ: {
            "capacity": 16,
            "trainer_shards": (2, 1),
        },
    }
    with (
        _patched_ws() as (ws_cls, ws_inst),
        patch.object(raiden_worker_sync.logger, "info") as mock_log_info,
    ):
        # Populate delta_patch_layers before bind() so the host patch-byte log
        # runs against real segment counts (4*2/2=4 segments for QKV, 2*1/2=1
        # for o_proj; segment_words=8+capacity).
        ws_inst.delta_patch_layers.return_value = [
            {"segment_words": 8 + 64, "segments_per_shard": [4]},
            {"segment_words": 8 + 16, "segments_per_shard": [1]},
        ]
        sync = raiden_worker_sync.RaidenWorkerSync(
            "rollout", coords=coords, delta_layers=delta_layers
        )
        sync.bind(model)
        expected_patch_mib = (4 * (8 + 64) + 1 * (8 + 16)) * 4 / 2**20
        patch_logs = [
            call.args
            for call in mock_log_info.call_args_list
            if "host delta patch buffer" in str(call.args[0])
        ]
        assert len(patch_logs) == 1
        assert patch_logs[0][-2] == 2
        assert patch_logs[0][-1] == pytest.approx(expected_patch_mib)
        names = [v.name for v in sync.variables]
        native = ws_cls.call_args.kwargs["delta_layers"]
        by_name = {v.name: v for v in sync.variables}
        qkv_shape = list(by_name[_QKV].global_shape)
        o_shape = list(by_name[_O_PROJ].global_shape)
        # tp_rank=1 of 2: qkv is column-sharded (dim 1), o_proj row-sharded
        # (dim 0); the local slice starts half-way along the sharded axis.
        assert native == {
            names.index(_QKV): {
                "patch_capacity": 64,
                "sender_shards": [4, 2],
                "global_shape": qkv_shape,
                "shard_offsets": [[0, qkv_shape[1] // 2]],
            },
            names.index(_O_PROJ): {
                "patch_capacity": 16,
                "sender_shards": [2, 1],
                "global_shape": o_shape,
                "shard_offsets": [[o_shape[0] // 2, 0]],
            },
        }
        # Non-delta kwargs are unchanged.
        assert ws_cls.call_args.kwargs["global_shard_indices"] == [0]
        assert ws_cls.call_args.kwargs["auto_h2d"] is True

        _ws_patch_layers(ws_inst, names, native)
        meta = sync.metadata_dict()
        by_name = {v["name"]: v for v in meta["variables"]}
        assert len(meta["variables"]) == len(names) + 2

        qkv = by_name[_QKV]
        qkv_patch = by_name[_QKV + raiden_worker_sync.DELTA_PATCH_SUFFIX]
        assert qkv["mesh_shape"] == [1, 2]
        assert qkv_patch["shape"] == [4, 2, 8 + 64]
        assert qkv_patch["mesh_shape"] == [1, 2, 1]
        assert qkv_patch["layout"] == [2, 1, 0]
        assert qkv_patch["item_size"] == 4
        assert qkv_patch["layer_idx"] == len(names) + sorted(native).index(
            names.index(_QKV)
        )
        assert qkv_patch["sharding_spec"] == ["", "tp", ""]
        assert qkv_patch["global_shard_indices"] == qkv["global_shard_indices"] == [1]

        o_patch = by_name[_O_PROJ + raiden_worker_sync.DELTA_PATCH_SUFFIX]
        assert o_patch["shape"] == [2, 1, 8 + 16]
        assert o_patch["sharding_spec"] == ["tp", "", ""]
        assert "(2 delta-encoded)" in sync.describe()

        # Pointer-only rebind reuses the transport; the delta config is fixed.
        model.model.norm.weight.data = model.model.norm.weight.data.clone()
        sync.bind(model)
        assert ws_cls.call_count == 1
        ws_inst.bind_weights.assert_called_once()


def test_delta_layers_unbound_and_wrong_rank_fail_closed() -> None:
    model = Qwen2ForCausalLM(tp_size=1)
    with _patched_ws() as (ws_cls, _):
        # Unbound name (including non-exact canonical keys) fails before any
        # native synchronizer is created.
        for missing in (
            "model.layers.9.missing",
            "layers.0.self_attn.qkv_proj.weight",
        ):
            sync = raiden_worker_sync.RaidenWorkerSync(
                "rollout", delta_layers={missing: _DELTA_SPEC}
            )
            with pytest.raises(RuntimeError, match=f"not bound.*{re.escape(missing)}"):
                sync.bind(model)
            ws_cls.assert_not_called()
            assert not sync.bound

        # trainer_shards rank must match the weight's rank.
        sync = raiden_worker_sync.RaidenWorkerSync(
            "rollout", delta_layers={_QKV: {"capacity": 64, "trainer_shards": [4]}}
        )
        with pytest.raises(RuntimeError, match="has rank 1, but bound weight"):
            sync.bind(model)
        ws_cls.assert_not_called()


def test_delta_layers_domain_ep_shard_offsets_with_dp() -> None:
    """Verify _shard_index and shard_offsets for DOMAIN_EP weights when dp_size > 1."""
    model = Qwen3_5MoeForCausalLM(tp_size=2, ep_size=4, moe_tp_size=1)
    coords = ShardingCoords(
        tp_rank=1,
        tp_size=2,
        dp_rank=1,
        dp_size=2,
        ep_rank=3,
        ep_size=4,
        moe_tp_rank=0,
        moe_tp_size=1,
    )
    # Inspect bound variables to pick an EP-sharded expert weight and a TP weight.
    probe = raiden_worker_sync.RaidenWorkerSync("rollout", coords=coords)
    with _patched_ws():
        probe.bind(model)
    ep_var = next(
        v for v in probe.variables if v.shard_domain == raiden_worker_sync.DOMAIN_EP
    )
    tp_var = next(
        v
        for v in probe.variables
        if v.shard_domain == raiden_worker_sync.DOMAIN_TP and v.shard_dim is not None
    )
    assert ep_var.shard_dim is not None
    assert probe._shard_index(ep_var) == 3  # dp_rank * tp_size + tp_rank = 1*2 + 1
    assert probe._shard_index(tp_var) == 1  # tp_rank

    ep_shards = [1] * len(ep_var.global_shape)
    ep_shards[ep_var.shard_dim] = ep_var.num_shards
    tp_shards = [1] * len(tp_var.global_shape)
    tp_shards[tp_var.shard_dim] = tp_var.num_shards
    ep_rank_spec = {"capacity": 32, "trainer_shards": ep_shards}
    tp_rank_spec = {"capacity": 16, "trainer_shards": tp_shards}
    with _patched_ws() as (ws_cls, _):
        sync = raiden_worker_sync.RaidenWorkerSync(
            "rollout",
            coords=coords,
            delta_layers={ep_var.name: ep_rank_spec, tp_var.name: tp_rank_spec},
        )
        sync.bind(model)
        names = [v.name for v in sync.variables]
        native = ws_cls.call_args.kwargs["delta_layers"]

        expected_ep_offset = [0] * len(ep_var.global_shape)
        expected_ep_offset[ep_var.shard_dim] = 3 * int(
            ep_var.tensor.shape[ep_var.shard_dim]
        )
        expected_tp_offset = [0] * len(tp_var.global_shape)
        expected_tp_offset[tp_var.shard_dim] = 1 * int(
            tp_var.tensor.shape[tp_var.shard_dim]
        )
        assert native[names.index(ep_var.name)]["shard_offsets"] == [expected_ep_offset]
        assert native[names.index(tp_var.name)]["shard_offsets"] == [expected_tp_offset]


def test_matches_binding_delta_layers_semantics() -> None:
    base = dict(job_name="rollout", worker_index=0, parallelism=4)
    sync = raiden_worker_sync.RaidenWorkerSync(
        "rollout", delta_layers={_QKV: {"capacity": 64, "trainer_shards": (4, 2)}}
    )
    # None keeps the existing config; an equivalent mapping matches.
    assert sync.matches_binding(**base)
    assert sync.matches_binding(**base, delta_layers={_QKV: _DELTA_SPEC})
    # Different capacity, extra layer, or {} (delta off) do not match.
    assert not sync.matches_binding(
        **base, delta_layers={_QKV: {"capacity": 32, "trainer_shards": [4, 2]}}
    )
    assert not sync.matches_binding(
        **base, delta_layers={_QKV: _DELTA_SPEC, _O_PROJ: _DELTA_SPEC}
    )
    assert not sync.matches_binding(**base, delta_layers={})
    off = raiden_worker_sync.RaidenWorkerSync("rollout")
    assert off.matches_binding(**base, delta_layers={})
    assert not off.matches_binding(**base, delta_layers={_QKV: _DELTA_SPEC})
    with pytest.raises(ValueError, match="delta_layers"):
        off.matches_binding(**base, delta_layers={_QKV: {"capacity": 1}})

    # Once bound, equivalence is by resolved layer; an unbound or wrong-rank
    # entry does not match.
    with _patched_ws():
        sync.bind(Qwen2ForCausalLM(tp_size=1))
    assert sync.matches_binding(**base, delta_layers={_QKV: _DELTA_SPEC})
    assert not sync.matches_binding(**base, delta_layers={_O_PROJ: _DELTA_SPEC})
    assert not sync.matches_binding(**base, delta_layers={"nope": _DELTA_SPEC})
    assert not sync.matches_binding(
        **base, delta_layers={_QKV: {"capacity": 64, "trainer_shards": [4]}}
    )
    qkv_var = next(v for v in sync.variables if v.name == _QKV)
    assert sync.resolve_delta_layers({_QKV: _DELTA_SPEC}) == {
        [v.name for v in sync.variables].index(_QKV): {
            "patch_capacity": 64,
            "sender_shards": [4, 2],
            "global_shape": list(qkv_var.global_shape),
            "shard_offsets": [[0, 0]],  # tp_size=1: the whole tensor
        }
    }
    with pytest.raises(RuntimeError, match="not bound"):
        sync.resolve_delta_layers({"nope": _DELTA_SPEC})


def test_metrics_merges_and_filters_round_timings() -> None:
    model = Qwen2ForCausalLM(tp_size=1)
    with _patched_ws() as (_, ws_inst):
        sync = raiden_worker_sync.RaidenWorkerSync("rollout")
        assert sync.metrics() == {}  # unbound
        sync.bind(model)

        # Every source key is renamed and merged alongside raw keys when finite.
        raw = {
            "last_h2h_recv_span_ms": 12.5,
            "last_h2d_active_ms": 3,
            "last_h2d_span_ms": 4.5,
            "last_h2d_work_ms": 5.5,
            "last_h2d_time_ms": 6.5,
            "last_delta_validate_ms": 0.0,
            "last_delta_apply_ms": 7.5,
            "last_delta_h2d_ms": 8.5,
            "last_h2h_bytes": 999,  # not a round metric
        }
        ws_inst.get_metrics.return_value = raw
        assert sync.metrics() == {
            **raw,
            "h2h_recv_span_ms": 12.5,
            "h2d_active_ms": 3.0,
            "h2d_span_ms": 4.5,
            "h2d_work_ms": 5.5,
            "h2d_tail_ms": 6.5,
            "delta_validate_ms": 0.0,
            "delta_apply_ms": 7.5,
            "delta_h2d_ms": 8.5,
        }

        # Non-finite, bool, and non-numeric values are not promoted.
        bad_raw = {
            "last_h2h_recv_span_ms": 12.5,
            "last_h2d_span_ms": float("nan"),
            "last_h2d_work_ms": float("inf"),
            "last_h2d_time_ms": True,
            "last_delta_apply_ms": "1.0",
        }
        ws_inst.get_metrics.return_value = bad_raw
        out = sync.metrics()
        assert out["h2h_recv_span_ms"] == 12.5
        for omitted in ("h2d_span_ms", "h2d_work_ms", "h2d_tail_ms", "delta_apply_ms"):
            assert omitted not in out

        # Older wheels without timing keys keep raw dict only; errors propagate.
        ws_inst.get_metrics.return_value = {"last_h2h_bytes": 1}
        assert sync.metrics() == {"last_h2h_bytes": 1}
        ws_inst.get_metrics.side_effect = RuntimeError("boom")
        with pytest.raises(RuntimeError, match="boom"):
            sync.metrics()


def test_weight_mesh_shapes_is_read_only() -> None:
    model = Qwen2ForCausalLM(tp_size=2, tie_word_embeddings=True)
    with _patched_ws() as (ws_cls, _):
        shapes = raiden_worker_sync.weight_mesh_shapes(
            model, coords=ShardingCoords(tp_rank=0, tp_size=2)
        )
    ws_cls.assert_not_called()
    assert shapes[_EMBED] == [2, 1]
    assert shapes[_QKV] == [1, 2]
    assert shapes[_O_PROJ] == [2, 1]
    assert shapes["model.layers.0.input_layernorm.weight"] == [1]
    assert "lm_head.weight" not in shapes  # tied buffer, bound once
    # Keys match what bind() publishes, in the same order.
    with _patched_ws():
        sync = raiden_worker_sync.RaidenWorkerSync(
            "rollout", coords=ShardingCoords(tp_rank=0, tp_size=2)
        )
        sync.bind(model)
        assert list(shapes) == [v["name"] for v in sync.variable_dicts()]
        assert [shapes[v["name"]] for v in sync.variable_dicts()] == [
            v["mesh_shape"] for v in sync.variable_dicts()
        ]


def test_engine_delta_layers_init_rebind_and_metrics() -> None:
    from vllm.config.weight_transfer import WeightTransferConfig

    model = Qwen2ForCausalLM(tp_size=1)
    vllm_cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            data_parallel_size=1,
            enable_expert_parallel=False,
            enable_eplb=False,
            eplb_config=None,
        ),
        model_config=SimpleNamespace(quantization=None, hf_config=None),
        additional_config={},
    )
    engine = raiden_worker_sync.RaidenWeightTransferEngine(
        WeightTransferConfig(backend="raiden"),
        vllm_cfg,  # type: ignore[arg-type]
        torch.device("cpu"),
        model,
    )
    engine.set_sharding_coords(ShardingCoords())
    metrics = {"last_h2d_time_ms": 1.25, "last_h2h_recv_span_ms": 7.0}
    with (
        _patched_ws() as (ws_cls, ws_inst),
        patch("vllm_torchtpu.utils.synchronize_device"),
    ):
        ws_inst.get_metrics.return_value = metrics
        ws_inst.delta_patch_layers.return_value = []

        # Delta OFF: no delta kwarg reaches the native constructor; checksums
        # stay empty when verify_weights=False, while metrics() exposes timings.
        engine.init_transfer_engine(engine.parse_init_info({"job_name": "rollout"}))
        assert "delta_layers" not in ws_cls.call_args.kwargs
        engine.start_weight_update()
        engine.update_weights({"uuid": 1})
        engine.finish_weight_update()
        assert engine.last_checksums == {}
        assert engine.metrics()["h2d_tail_ms"] == 1.25
        assert engine.metrics()["h2h_recv_span_ms"] == 7.0

        # Invalid spec is rejected before tearing down the existing binding.
        with pytest.raises(ValueError, match="delta_layers"):
            engine.init_transfer_engine(
                engine.parse_init_info(
                    {"job_name": "rollout", "delta_layers": {_QKV: {"capacity": 1}}}
                )
            )
        ws_inst.shutdown.assert_not_called()

        # Turning delta ON recreates the synchronizer with resolved layers.
        engine.init_transfer_engine(
            engine.parse_init_info(
                {"job_name": "rollout", "delta_layers": {_QKV: _DELTA_SPEC}}
            )
        )
        assert ws_inst.shutdown.call_count == 1
        assert ws_cls.call_count == 2
        names = [v.name for v in engine._sync.variables]  # type: ignore[union-attr]
        qkv_var = engine._sync.variables[names.index(_QKV)]  # type: ignore[union-attr]
        expected_native = {
            names.index(_QKV): {
                "patch_capacity": 64,
                "sender_shards": [4, 2],
                "global_shape": list(qkv_var.global_shape),
                "shard_offsets": [[0, 0]],
            }
        }
        assert ws_cls.call_args.kwargs["delta_layers"] == expected_native

        # An unbound or wrong-rank entry on re-init is rejected before the
        # working synchronizer is torn down.
        for bad in (
            {"model.layers.9.typo": _DELTA_SPEC},
            {"layers.0.self_attn.qkv_proj.weight": _DELTA_SPEC},
            {_QKV: {"capacity": 64, "trainer_shards": [4]}},
        ):
            with pytest.raises(RuntimeError):
                engine.init_transfer_engine(
                    engine.parse_init_info({"job_name": "rollout", "delta_layers": bad})
                )
        assert ws_inst.shutdown.call_count == 1
        assert ws_cls.call_count == 2
        engine.start_weight_update()
        engine.update_weights({"uuid": 3})
        engine.finish_weight_update()

        # Re-init without delta_layers (None) or with an equivalent mapping
        # (tuple shards) reuses the binding; a different mapping recreates it.
        engine.init_transfer_engine(engine.parse_init_info({"job_name": "rollout"}))
        engine.init_transfer_engine(
            engine.parse_init_info(
                {
                    "job_name": "rollout",
                    "delta_layers": {_QKV: {"capacity": 64, "trainer_shards": (4, 2)}},
                }
            )
        )
        assert ws_cls.call_count == 2

        # Changing another field with delta_layers omitted recreates the
        # synchronizer but keeps the existing delta configuration.
        engine.init_transfer_engine(
            engine.parse_init_info({"job_name": "rollout", "parallelism": 2})
        )
        assert ws_cls.call_count == 3
        assert ws_cls.call_args.kwargs["parallelism"] == 2
        assert ws_cls.call_args.kwargs["delta_layers"] == expected_native
        engine.init_transfer_engine(
            engine.parse_init_info({"job_name": "rollout", "parallelism": 2})
        )
        assert ws_cls.call_count == 3
        # If re-init tears down the old sync and the new bind fails, retrying
        # with delta_layers=None still preserves the last bound delta config.
        ws_cls.side_effect = [RuntimeError("transient bind error"), ws_inst]
        with pytest.raises(RuntimeError, match="transient bind error"):
            engine.init_transfer_engine(
                engine.parse_init_info({"job_name": "rollout", "parallelism": 1})
            )
        assert engine._sync is None
        engine.init_transfer_engine(
            engine.parse_init_info({"job_name": "rollout", "parallelism": 1})
        )
        ws_cls.side_effect = None
        assert ws_cls.call_args.kwargs["delta_layers"] == expected_native
        engine.init_transfer_engine(
            engine.parse_init_info({"job_name": "rollout", "delta_layers": {}})
        )
        assert ws_cls.call_count == 6
        assert "delta_layers" not in ws_cls.call_args.kwargs

        # With verification on, checksums contain only checksums (no metrics).
        engine.start_weight_update()
        engine.update_weights({"uuid": 2, "verify_weights": True})
        engine.finish_weight_update()
        out = engine.last_checksums
        assert out["__tensor_count__"] == len(names)
        assert "__raiden_metrics__" not in out
        assert engine.metrics()["h2d_tail_ms"] == 1.25
        engine.shutdown()
        assert engine.last_checksums == {}
        # shutdown() clears _last_delta_layers: a fresh init with
        # delta_layers=None after a delta-ON session must stay delta-OFF.
        engine.init_transfer_engine(
            engine.parse_init_info(
                {"job_name": "rollout", "delta_layers": {_QKV: _DELTA_SPEC}}
            )
        )
        assert ws_cls.call_args.kwargs["delta_layers"] == expected_native
        engine.shutdown()
        engine.init_transfer_engine(engine.parse_init_info({"job_name": "rollout"}))
        assert "delta_layers" not in ws_cls.call_args.kwargs
        engine.shutdown()


def test_engine_delta_layers_reinit_rejects_dtype_divisibility_and_split() -> None:
    """Re-init rejects float32, indivisible shards, and split slices pre-teardown."""
    from vllm.config.weight_transfer import WeightTransferConfig

    model = Qwen2ForCausalLM(tp_size=2)
    model.model.norm.weight.data = model.model.norm.weight.data.float()
    vllm_cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=2,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            data_parallel_size=1,
            enable_expert_parallel=False,
            enable_eplb=False,
            eplb_config=None,
        ),
        model_config=SimpleNamespace(quantization=None, hf_config=None),
        additional_config={},
    )
    engine = raiden_worker_sync.RaidenWeightTransferEngine(
        WeightTransferConfig(backend="raiden"),
        vllm_cfg,  # type: ignore[arg-type]
        torch.device("cpu"),
        model,
    )
    engine.set_sharding_coords(ShardingCoords(tp_rank=1, tp_size=2))
    with _patched_ws() as (ws_cls, ws_inst):
        engine.init_transfer_engine(engine.parse_init_info({"job_name": "rollout"}))
        assert ws_cls.call_count == 1

        # 1. float32 weight (4-byte element) rejected before teardown.
        with pytest.raises(RuntimeError, match="element_size=4"):
            engine.init_transfer_engine(
                engine.parse_init_info(
                    {
                        "job_name": "rollout",
                        "delta_layers": {
                            "model.norm.weight": {"capacity": 8, "trainer_shards": [1]}
                        },
                    }
                )
            )
        # 2. Global dim not evenly divisible by trainer_shards rejected before teardown.
        with pytest.raises(RuntimeError, match="does not evenly divide"):
            engine.init_transfer_engine(
                engine.parse_init_info(
                    {
                        "job_name": "rollout",
                        "delta_layers": {
                            _QKV: {"capacity": 8, "trainer_shards": [3, 2]}
                        },
                    }
                )
            )
        # 3. Local TP slice splitting a trainer shard rejected before teardown.
        with pytest.raises(RuntimeError, match="splits trainer shard extent"):
            engine.init_transfer_engine(
                engine.parse_init_info(
                    {
                        "job_name": "rollout",
                        "delta_layers": {
                            _QKV: {"capacity": 8, "trainer_shards": [1, 1]}
                        },
                    }
                )
            )
        ws_inst.shutdown.assert_not_called()
        assert ws_cls.call_count == 1
        engine.shutdown()


@pytest.mark.tpu_test
@pytest.mark.skipif(
    not _HAS_TORCH_TPU_AND_TPU_SYNC,
    reason="torch_tpu and tpu_sync are required for real WeightSynchronizer test",
)
def test_raiden_worker_sync_real_tpu_bind_ptr_check_and_shutdown() -> None:
    """Bind real TPU parameters with unmocked WeightSynchronizer and check ptrs."""
    import torch_tpu  # noqa: F401

    from vllm_torchtpu.utils import synchronize_tensors

    model = nn.Module()
    model.norm = RMSNorm(16)
    model.to(torch.device("tpu"))
    synchronize_tensors([p.data for p in model.parameters()], wait=True)

    sync = raiden_worker_sync.RaidenWorkerSync(
        "tpu_bind_test",
        worker_index=0,
        coords=ShardingCoords(),
        parallelism=1,
        auto_h2d=False,
    )
    try:
        # Runs real _check_bindable and real tpu_sync WeightSynchronizer.
        sync.bind(model)
        assert sync.bound

        meta = sync.metadata_dict()
        assert meta["unit"] == {"job_name": "tpu_bind_test", "job_replica_id": "0"}
        assert meta["shards"]
        assert [v["name"] for v in meta["variables"]] == ["norm.weight"]

        # Unchanged TPU storage pointer passes check.
        sync.check_bound_ptrs_unchanged()

        # Reallocating the parameter on TPU triggers pointer-drift error.
        new_t = torch.ones(16, dtype=torch.bfloat16, device=torch.device("tpu"))
        synchronize_tensors([new_t], wait=True)
        model.norm.weight.data = new_t
        with pytest.raises(RuntimeError, match="storage pointer changed since bind"):
            sync.check_bound_ptrs_unchanged()

        # Rebinding updates pointers and passes again.
        sync.bind(model)
        sync.check_bound_ptrs_unchanged()
    finally:
        sync.shutdown()
    assert not sync.bound


@pytest.mark.tpu_test
@pytest.mark.skipif(
    not _HAS_TORCH_TPU_AND_TPU_SYNC,
    reason="torch_tpu and tpu_sync are required for real WeightSynchronizer test",
)
def test_raiden_worker_sync_real_tpu_delta_bind_and_rebind() -> None:
    """Bind real TPU parameters with delta_layers and verify patch metadata + rebind."""
    import torch_tpu  # noqa: F401

    from vllm_torchtpu.utils import synchronize_tensors

    model = nn.Module()
    model.norm = RMSNorm(16)
    model.to(torch.device("tpu"))
    synchronize_tensors([p.data for p in model.parameters()], wait=True)

    sync = raiden_worker_sync.RaidenWorkerSync(
        "tpu_delta_bind_test",
        worker_index=0,
        coords=ShardingCoords(),
        parallelism=1,
        auto_h2d=False,
        delta_layers={"norm.weight": {"capacity": 8, "trainer_shards": [2]}},
    )
    try:
        sync.bind(model)
        assert sync.bound
        meta = sync.metadata_dict()
        by_name = {v["name"]: v for v in meta["variables"]}
        assert "norm.weight" in by_name
        patch_name = "norm.weight" + raiden_worker_sync.DELTA_PATCH_SUFFIX
        assert patch_name in by_name
        assert by_name[patch_name]["item_size"] == 4
        assert by_name[patch_name]["layer_idx"] == 1
        assert by_name[patch_name]["shape"][:1] == [2]

        # Pointer-only rebind with delta enabled preserves the binding and
        # keeps publishing the #delta_patch variable.
        new_t = torch.ones(16, dtype=torch.bfloat16, device=torch.device("tpu"))
        synchronize_tensors([new_t], wait=True)
        model.norm.weight.data = new_t
        sync.bind(model)
        sync.check_bound_ptrs_unchanged()
        meta_after = sync.metadata_dict()
        assert patch_name in {v["name"] for v in meta_after["variables"]}
    finally:
        sync.shutdown()
    assert not sync.bound


def test_raiden_collect_variables_and_mesh_shapes_with_dcp() -> None:
    model = Qwen2ForCausalLM(tp_size=8)
    coords = ShardingCoords(tp_rank=3, tp_size=8, dp_rank=0, dp_size=1)
    pc_dcp1 = SimpleNamespace(
        tensor_parallel_size=8,
        data_parallel_size=1,
        pipeline_parallel_size=1,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
        enable_expert_parallel=False,
        enable_eplb=False,
        eplb_config=None,
    )
    pc_dcp4 = SimpleNamespace(
        tensor_parallel_size=8,
        data_parallel_size=1,
        pipeline_parallel_size=1,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=4,
        enable_expert_parallel=False,
        enable_eplb=False,
        eplb_config=None,
    )

    vars_dcp1 = raiden_worker_sync.collect_variables_from_manifest(
        model, coords=coords, parallel_config=pc_dcp1
    )
    vars_dcp4 = raiden_worker_sync.collect_variables_from_manifest(
        model, coords=coords, parallel_config=pc_dcp4
    )
    assert [
        (v.name, v.global_shape, v.shard_dim, v.num_shards, v.shard_domain)
        for v in vars_dcp4
    ] == [
        (v.name, v.global_shape, v.shard_dim, v.num_shards, v.shard_domain)
        for v in vars_dcp1
    ]

    shapes_dcp1 = raiden_worker_sync.weight_mesh_shapes(
        model, coords=coords, parallel_config=pc_dcp1
    )
    shapes_dcp4 = raiden_worker_sync.weight_mesh_shapes(
        model, coords=coords, parallel_config=pc_dcp4
    )
    assert shapes_dcp4 == shapes_dcp1


# ---------------------------------------------------------------------------
# TPU_EXPERT_PLACEMENT (static EPLB) Raiden weight sync & installer tests
# ---------------------------------------------------------------------------


class _SimulatedEpAllToAll:
    """In-process exact multi-rank uneven ``all_to_all_single`` for CPU tests."""

    def __init__(self, world_size: int) -> None:
        import threading

        self.world_size = world_size
        self._barrier = threading.Barrier(world_size)
        self._sends: list[tuple[torch.Tensor, list[int]] | None] = [None] * world_size

    def make_rank_fn(self, rank: int):
        def _all_to_all(
            recv_buf: torch.Tensor,
            send_buf: torch.Tensor,
            recv_splits: list[int],
            send_splits: list[int],
        ) -> None:
            assert sum(send_splits) == send_buf.shape[0]
            assert sum(recv_splits) == recv_buf.shape[0]
            self._sends[rank] = (send_buf.clone(), list(send_splits))
            self._barrier.wait()
            chunks: list[torch.Tensor] = []
            for src in range(self.world_size):
                src_entry = self._sends[src]
                assert src_entry is not None
                src_buf, src_splits = src_entry
                offset = sum(src_splits[:rank])
                count = src_splits[rank]
                assert count == recv_splits[src]
                if count > 0:
                    chunks.append(src_buf[offset : offset + count])
            if chunks:
                recv_buf.copy_(torch.cat(chunks, dim=0))
            self._barrier.wait()

        return _all_to_all


def _make_placed_moe_model(
    *,
    num_experts: int,
    ep_size: int,
    order: tuple[int, ...],
    gate_flipped: bool = False,
    with_gate_bias: bool = False,
    with_score_bias: bool = False,
) -> Qwen3_5MoeForCausalLM:
    from vllm_torchtpu.weight_sync.weight_installer import EXPERT_ORDER_ATTR

    model = Qwen3_5MoeForCausalLM(
        num_experts=num_experts,
        tp_size=min(ep_size, 2),
        ep_size=ep_size,
        moe_tp_size=1,
        moe_intermediate_size=64,
    )
    mlp = model.model.layers[0].mlp
    runner = mlp.experts
    routed = runner.routed_experts
    gate = mlp.gate
    # Attach gate onto the MoE runner (as VllmMoERunner holds runner.gate).
    runner.gate = gate
    currently_flipped = bool(getattr(gate, "_tpu_weight_flipped", False))
    if currently_flipped != gate_flipped:
        gate.weight = nn.Parameter(gate.weight.data.t().contiguous())
        gate._tpu_weight_flipped = gate_flipped
    if with_gate_bias:
        gate.bias = nn.Parameter(torch.zeros(num_experts, dtype=torch.bfloat16))
    if with_score_bias:
        routed.e_score_correction_bias = nn.Parameter(
            torch.zeros(num_experts, dtype=torch.float32)
        )
    setattr(routed, EXPERT_ORDER_ATTR, order)
    return model


@pytest.mark.parametrize("gate_flipped", [False, True])
def test_raiden_expert_placement_multi_rank_bf16_and_router_variants(
    monkeypatch: pytest.MonkeyPatch, gate_flipped: bool
) -> None:
    """Multi-rank (ep=4, dp=2, tp=2) Raiden sync with non-trivial TPU_EXPERT_PLACEMENT
    permutes BF16 experts across EP ranks and routers locally in place across
    multiple rounds while keeping all bound storage pointers unchanged."""
    import concurrent.futures

    monkeypatch.setenv("TPU_EXPERT_PLACEMENT", "/tmp/eplb.json")
    num_experts, ep_size = 8, 4
    local_e = num_experts // ep_size
    # Non-trivial uneven permutation: e.g. rank 0 gets experts from ranks 3 and 1;
    # rank 2 gets both experts from rank 0, etc.
    order = (7, 2, 5, 3, 0, 1, 6, 4)

    models = [
        _make_placed_moe_model(
            num_experts=num_experts,
            ep_size=ep_size,
            order=order,
            gate_flipped=gate_flipped,
            with_gate_bias=True,
        )
        for _ in range(ep_size)
    ]

    sim = _SimulatedEpAllToAll(ep_size)
    syncs: list[raiden_worker_sync.RaidenWorkerSync] = []
    with (
        _patched_ws(),
        patch("vllm_torchtpu.utils.synchronize_device"),
    ):
        for r in range(ep_size):
            coords = ShardingCoords(
                tp_rank=r % 2,
                tp_size=2,
                dp_rank=r // 2,
                dp_size=2,
                ep_rank=r,
                ep_size=ep_size,
                moe_tp_rank=0,
                moe_tp_size=1,
            )
            sync = raiden_worker_sync.RaidenWorkerSync(
                "rollout",
                worker_index=0,
                coords=coords,
                ep_group=sim.make_rank_fn(r),
            )
            sync.bind(models[r])
            syncs.append(sync)

        # Record bound pointers before any sync round.
        orig_ptrs = [
            {v.name: v.tensor.data_ptr() for v in sync.variables} for sync in syncs
        ]

        # Run 2 consecutive sync rounds to confirm in-place updates preserve
        # bound pointers and produce exact permuted weights every round.
        for round_idx in (1, 2):
            gen = torch.Generator().manual_seed(100 + round_idx)
            w13_shape = (
                models[0].model.layers[0].mlp.experts.routed_experts.w13_weight.shape
            )
            w2_shape = (
                models[0].model.layers[0].mlp.experts.routed_experts.w2_weight.shape
            )
            gate_w_shape = models[0].model.layers[0].mlp.gate.weight.shape

            global_w13 = torch.randn(
                (num_experts, *w13_shape[1:]), generator=gen, dtype=torch.bfloat16
            )
            global_w2 = torch.randn(
                (num_experts, *w2_shape[1:]), generator=gen, dtype=torch.bfloat16
            )
            global_gate_w = torch.randn(
                gate_w_shape, generator=gen, dtype=torch.bfloat16
            )
            global_gate_b = torch.randn(
                (num_experts,), generator=gen, dtype=torch.bfloat16
            )

            # Simulate Raiden H2D writing contiguous logical slices into each rank.
            for r in range(ep_size):
                mlp = models[r].model.layers[0].mlp
                routed = mlp.experts.routed_experts
                with torch.no_grad():
                    routed.w13_weight.data.copy_(
                        global_w13[r * local_e : (r + 1) * local_e]
                    )
                    routed.w2_weight.data.copy_(
                        global_w2[r * local_e : (r + 1) * local_e]
                    )
                    mlp.gate.weight.data.copy_(global_gate_w)
                    mlp.gate.bias.data.copy_(global_gate_b)

            with concurrent.futures.ThreadPoolExecutor(max_workers=ep_size) as pool:
                futs = [
                    pool.submit(syncs[r].h2d, uuid=round_idx) for r in range(ep_size)
                ]
                for fut in futs:
                    fut.result()

            order_idx = torch.tensor(order, dtype=torch.long)
            gate_dim = 1 if gate_flipped else 0
            expected_gate_w = global_gate_w.index_select(gate_dim, order_idx)
            expected_gate_b = global_gate_b.index_select(0, order_idx)

            for r in range(ep_size):
                syncs[r].check_bound_ptrs_unchanged()
                for v in syncs[r].variables:
                    assert v.tensor.data_ptr() == orig_ptrs[r][v.name]
                held = list(order[r * local_e : (r + 1) * local_e])
                mlp = models[r].model.layers[0].mlp
                routed = mlp.experts.routed_experts
                assert torch.equal(routed.w13_weight.data, global_w13[held])
                assert torch.equal(routed.w2_weight.data, global_w2[held])
                assert torch.equal(mlp.gate.weight.data, expected_gate_w)
                assert torch.equal(mlp.gate.bias.data, expected_gate_b)


def test_raiden_expert_placement_fp4_w4a8_and_fp8_with_scales() -> None:
    """Post-H2D EP permutation handles packed FP4 (float4_e2m1fn_x2), FP8
    (float8_e4m3fn), and float32 block scales bit-exactly and preserves data_ptr()."""
    import concurrent.futures

    num_experts, ep_size = 8, 4
    local_e = num_experts // ep_size
    order = (6, 0, 5, 7, 2, 4, 1, 3)

    plans = [
        raiden_worker_sync._build_ep_permute_plan(order, ep_size, r)
        for r in range(ep_size)
    ]

    fp4_dtype = getattr(torch, "float4_e2m1fn_x2", None)
    test_cases: list[tuple[str, torch.Tensor]] = [
        (
            "fp8_weight",
            torch.randn((num_experts, 16, 32), dtype=torch.float32).to(
                torch.float8_e4m3fn
            ),
        ),
        (
            "fp32_scale_inv",
            torch.randn((num_experts, 4, 1, 32), dtype=torch.float32),
        ),
    ]
    if fp4_dtype is not None:
        raw_fp4 = torch.randint(0, 256, (num_experts, 16, 16), dtype=torch.uint8).view(
            fp4_dtype
        )
        test_cases.append(("fp4_w4a8_weight", raw_fp4))

    for label, global_t in test_cases:
        sim = _SimulatedEpAllToAll(ep_size)
        shards = [
            global_t[r * local_e : (r + 1) * local_e].clone() for r in range(ep_size)
        ]
        ptrs = [s.data_ptr() for s in shards]

        with concurrent.futures.ThreadPoolExecutor(max_workers=ep_size) as pool:
            futs = [
                pool.submit(
                    raiden_worker_sync._permute_tensor_ep_inplace,
                    shards[r],
                    plans[r],
                    sim.make_rank_fn(r),
                )
                for r in range(ep_size)
            ]
            for fut in futs:
                fut.result()

        for r in range(ep_size):
            assert shards[r].data_ptr() == ptrs[r], f"{label} rank {r} ptr drifted"
            held = list(order[r * local_e : (r + 1) * local_e])
            if fp4_dtype is not None and global_t.dtype == fp4_dtype:
                assert torch.equal(
                    shards[r].view(torch.uint8), global_t.view(torch.uint8)[held]
                )
            else:
                assert torch.equal(shards[r], global_t[held])


def test_raiden_expert_placement_ep1_local_and_rejects_delta_layers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ep_size=1 permutes locally without invoking any EP collective, and
    delta_layers on a placed MoE parameter fails closed."""
    monkeypatch.setenv("TPU_EXPERT_PLACEMENT", "/tmp/eplb.json")
    num_experts = 4
    order = (2, 0, 3, 1)
    model = _make_placed_moe_model(
        num_experts=num_experts,
        ep_size=1,
        order=order,
    )
    coords = ShardingCoords(tp_rank=0, tp_size=1, ep_rank=0, ep_size=1)
    w13_key = "model.layers.0.mlp.experts.routed_experts.w13_weight"

    # Delta sync on placed parameter must fail closed.
    with _patched_ws():
        sync_delta = raiden_worker_sync.RaidenWorkerSync(
            "rollout",
            coords=coords,
            delta_layers={w13_key: {"capacity": 16, "trainer_shards": [1, 1, 1]}},
        )
        with pytest.raises(
            NotImplementedError, match="delta_layers.*TPU_EXPERT_PLACEMENT"
        ):
            sync_delta.bind(model)

    # Normal ep=1 sync permutes locally with no collective call.
    def _must_not_call(*_args, **_kwargs):
        raise AssertionError("EP collective must not run when ep_size == 1")

    with (
        _patched_ws(),
        patch("vllm_torchtpu.utils.synchronize_device"),
    ):
        sync = raiden_worker_sync.RaidenWorkerSync(
            "rollout", coords=coords, ep_group=_must_not_call
        )
        sync.bind(model)
        routed = model.model.layers[0].mlp.experts.routed_experts
        gate = model.model.layers[0].mlp.gate
        orig_w13 = torch.randn_like(routed.w13_weight.data)
        orig_gate = torch.randn_like(gate.weight.data)
        ptr_w13 = routed.w13_weight.data.data_ptr()
        ptr_gate = gate.weight.data.data_ptr()
        with torch.no_grad():
            routed.w13_weight.data.copy_(orig_w13)
            gate.weight.data.copy_(orig_gate)

        sync.h2d(uuid=1)
        sync.check_bound_ptrs_unchanged()
        assert routed.w13_weight.data.data_ptr() == ptr_w13
        assert gate.weight.data.data_ptr() == ptr_gate
        idx = torch.tensor(order, dtype=torch.long)
        assert torch.equal(routed.w13_weight.data, orig_w13.index_select(0, idx))
        assert torch.equal(gate.weight.data, orig_gate.index_select(0, idx))


def test_weight_installer_respects_expert_placement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """stage_converted_weights permutes placed routers and selects placed EP
    expert slices matching TPU_EXPERT_PLACEMENT."""
    from vllm_torchtpu.weight_sync.manifest_generator import (
        generate_manifest,
        generate_manifest_dict,
    )
    from vllm_torchtpu.weight_sync.weight_installer import (
        extract_sharding_map,
        install_converted_weights,
    )

    monkeypatch.setenv("TPU_EXPERT_PLACEMENT", "/tmp/eplb.json")
    num_experts, ep_size = 4, 2
    order = (3, 1, 0, 2)
    model = _make_placed_moe_model(
        num_experts=num_experts,
        ep_size=ep_size,
        order=order,
        gate_flipped=False,
    )
    manifest_dict = generate_manifest_dict(model, tp_size=2, dp_size=1, ep_size=2)
    manifest_json = generate_manifest(model, tp_size=2, dp_size=1, ep_size=2)
    sharding_map = extract_sharding_map(manifest_dict)
    stripes = manifest_dict["stripes"]

    converted: dict[str, torch.Tensor] = {}
    for name, param in model.named_parameters(remove_duplicate=True):
        sharding = sharding_map[name] or [None] * param.ndim
        global_shape = list(param.shape)
        for dim, axis in enumerate(sharding):
            if axis is not None:
                global_shape[dim] *= int(stripes[f"{axis}_size"])
        converted[name] = torch.randn(global_shape, dtype=param.dtype)

    coords = ShardingCoords(
        tp_rank=1, tp_size=2, dp_rank=0, dp_size=1, ep_rank=1, ep_size=2, moe_tp_size=1
    )
    install_converted_weights(model, converted, manifest_json, coords)

    routed = model.model.layers[0].mlp.experts.routed_experts
    gate = model.model.layers[0].mlp.gate
    w13_key = "model.layers.0.mlp.experts.routed_experts.w13_weight"
    w2_key = "model.layers.0.mlp.experts.routed_experts.w2_weight"
    gate_key = "model.layers.0.mlp.gate.weight"
    # EP rank 1 holds slots 2, 3 -> logical experts [0, 2].
    assert torch.equal(routed.w13_weight.data, converted[w13_key][[0, 2]])
    assert torch.equal(routed.w2_weight.data, converted[w2_key][[0, 2]])
    assert torch.equal(
        gate.weight.data, converted[gate_key].index_select(0, torch.tensor(order))
    )
