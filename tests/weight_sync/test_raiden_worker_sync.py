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
        assert sync.metrics() == {"last_h2d_time_ms": 1.25}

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
