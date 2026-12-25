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

import os
import socket
from unittest.mock import MagicMock, patch

import pytest
import ray.cloudpickle as cloudpickle
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy
from vllm.config import CacheConfig

from vllm_torchtpu.distributed import slicebuilder_hosts as sb
from vllm_torchtpu.executors import ray_distributed_executor_v2 as rde2
from vllm_torchtpu.executors.ray_distributed_executor_v2 import (
    RayDistributedExecutorV2,
    _order_bundles_by_slice,
    _validate_driver_ray_tpu_device_count,
    get_tpu_bundles_for_indices,
)
from vllm_torchtpu.platforms.tpu_platform import TpuPlatform

_ISOLATED_ENV_VARS = (
    "TORCH_TPU_SLICEBUILDER_ADDRESSES",
    "TORCH_TPU_XPROF_SESSION_ID",
    "MASTER_ADDR",
    "MASTER_PORT",
    "TPU_CHIPS_PER_HOST_BOUNDS",
)


@pytest.fixture(autouse=True)
def _isolate_ray_topology_env():
    """Prevent _init_executor() os.environ writes from leaking across tests."""
    prior = {var: os.environ.get(var) for var in _ISOLATED_ENV_VARS}
    for var in _ISOLATED_ENV_VARS:
        os.environ.pop(var, None)
    try:
        yield
    finally:
        for var, val in prior.items():
            if val is None:
                os.environ.pop(var, None)
            else:
                os.environ[var] = val


class MockParallelConfig:
    def __init__(self):
        self.world_size = 4
        self.tensor_parallel_size = 2
        self.pipeline_parallel_size = 1
        self.prefill_context_parallel_size = 1
        self.ray_workers_use_nsight = False
        self.placement_group = None
        self.max_parallel_loading_workers = None
        self.nnodes_within_dp = 1
        self.local_world_size = 4
        self.ray_runtime_env = {}
        self.data_parallel_rank_local = None
        self.data_parallel_master_port = 0
        self.data_parallel_master_ip = "127.0.0.1"
        self.data_parallel_size = 1
        self.data_parallel_rank = 0
        self.data_parallel_index = None


class MockVllmConfig:
    def __init__(self):
        self.parallel_config = MockParallelConfig()
        self.additional_config = {}
        self.model_config = MagicMock()
        self.cache_config = MagicMock(spec=CacheConfig)
        self.cache_config.num_gpu_blocks_override = None
        self.lora_config = MagicMock()
        self.load_config = MagicMock()
        self.scheduler_config = MagicMock()
        self.speculative_config = MagicMock()
        self.prompt_adapter_config = MagicMock()
        self.observability_config = MagicMock()
        self.device_config = MagicMock()
        self.kv_transfer_config = None
        self.instance_id = "vllm-test-instance"


@patch(
    "vllm.v1.executor.ray_executor_v2.RayExecutorV2.__init__",
    lambda x, y: setattr(x, "vllm_config", y),
)
@patch("vllm_torchtpu.executors.ray_distributed_executor_v2.ray")
@patch("vllm_torchtpu.executors.ray_distributed_executor_v2.current_platform")
@patch(
    "vllm_torchtpu.executors.ray_distributed_executor_v2.get_ip",
    return_value="127.0.0.1",
)
@patch("vllm_torchtpu.executors.ray_distributed_executor_v2._wait_until_pg_ready")
@patch("vllm_torchtpu.executors.ray_distributed_executor_v2.get_num_chips", lambda: 0)
class TestTpuRayDistributedExecutorV2:
    @pytest.fixture(autouse=True)
    def setup(self):
        self.vllm_config = MockVllmConfig()
        self.parallel_config = self.vllm_config.parallel_config

    def test_initialize_ray_cluster_basic(
        self, mock_wait_until_pg_ready, mock_get_ip, mock_platform, mock_ray
    ):
        # --- Setup mocks ---
        mock_platform.ray_device_key = "TPU"
        mock_platform.device_name = "tpu"

        mock_ray.is_initialized.return_value = False
        mock_ray.nodes.return_value = [{"NodeID": "node_1", "Resources": {"TPU": 4}}]
        mock_ray.get_runtime_context.return_value.get_node_id.return_value = "node_1"
        mock_wait_until_pg_ready.return_value = None

        mock_placement_group = MagicMock()
        mock_placement_group.bundle_specs = [{"TPU": 1.0}, {"TPU": 1.0}]
        mock_ray.util.placement_group.return_value = mock_placement_group

        executor = RayDistributedExecutorV2(self.vllm_config)
        executor.vllm_config = self.vllm_config
        executor.parallel_config = self.parallel_config

        # --- Test ---
        executor._initialize_ray_cluster()

        # --- Assertions ---
        mock_ray.init.assert_called_once()
        assert executor.parallel_config.placement_group == mock_placement_group
        mock_ray.util.placement_group.assert_called_once()

    @pytest.mark.parametrize("placement_group_provided", [False, True])
    def test_initialize_ray_cluster_rejects_over_reported_tpu_devices(
        self,
        mock_wait_until_pg_ready,
        mock_get_ip,
        mock_platform,
        mock_ray,
        placement_group_provided,
    ):
        mock_platform.ray_device_key = "TPU"
        mock_ray.is_initialized.return_value = True
        mock_ray.nodes.return_value = [
            {
                "NodeID": "node_1",
                "NodeManagerAddress": "10.0.0.1",
                "Resources": {"TPU": 6.0},
            }
        ]
        mock_ray.get_runtime_context.return_value.get_node_id.return_value = "node_1"
        executor = RayDistributedExecutorV2(self.vllm_config)
        executor.parallel_config = self.parallel_config
        if placement_group_provided:
            # As vLLM's Ray data-parallel backend and ray.serve.llm do.
            executor.parallel_config.placement_group = MagicMock()

        with (
            patch(
                "vllm_torchtpu.executors.ray_distributed_executor_v2.get_num_chips",
                return_value=4,
            ),
            pytest.raises(ValueError, match="4 usable TPU compute devices"),
        ):
            executor._initialize_ray_cluster()
        mock_ray.util.placement_group.assert_not_called()

    def test_initialize_ray_cluster_accepts_hosts_with_different_tpu_counts(
        self, mock_wait_until_pg_ready, mock_get_ip, mock_platform, mock_ray
    ):
        # Only the driver's own node is compared with get_num_chips(); another
        # host may hold more devices.
        mock_platform.ray_device_key = "TPU"
        mock_ray.is_initialized.return_value = True
        mock_ray.nodes.return_value = [
            {
                "NodeID": "node_2",
                "NodeManagerAddress": "10.0.0.2",
                "Resources": {"TPU": 8.0},
            },
            {
                "NodeID": "node_1",
                "NodeManagerAddress": "10.0.0.1",
                "Resources": {"TPU": 4.0},
            },
        ]
        mock_ray.get_runtime_context.return_value.get_node_id.return_value = "node_1"
        executor = RayDistributedExecutorV2(self.vllm_config)
        executor.parallel_config = self.parallel_config

        with patch(
            "vllm_torchtpu.executors.ray_distributed_executor_v2.get_num_chips",
            return_value=4,
        ):
            executor._initialize_ray_cluster()
        mock_ray.util.placement_group.assert_called_once()

    def test_initialize_ray_cluster_pipeline_parallelism(
        self, mock_wait_until_pg_ready, mock_get_ip, mock_platform, mock_ray
    ):
        mock_platform.ray_device_key = "TPU"
        mock_platform.device_name = "tpu"
        self.parallel_config.pipeline_parallel_size = 2
        self.parallel_config.world_size = 8

        mock_ray.is_initialized.return_value = True
        mock_ray.nodes.return_value = [
            {"NodeID": "node_1", "Resources": {"TPU": 4}},
            {"NodeID": "node_2", "Resources": {"TPU": 4}},
        ]
        mock_ray.get_runtime_context.return_value.get_node_id.return_value = "node_1"
        mock_placement_group = MagicMock()
        mock_ray.util.placement_group.return_value = mock_placement_group

        executor = RayDistributedExecutorV2(self.vllm_config)
        executor.vllm_config = self.vllm_config
        executor.parallel_config = self.parallel_config
        executor._initialize_ray_cluster()

        mock_ray.util.placement_group.assert_called_once_with(
            [{"TPU": 4, "node:127.0.0.1": 0.001}, {"TPU": 4}], strategy="PACK"
        )

    def test_initialize_ray_cluster_reuses_existing_pg(
        self, mock_wait_until_pg_ready, mock_get_ip, mock_platform, mock_ray
    ):
        mock_platform.ray_device_key = "TPU"
        existing_pg = MagicMock()

        executor = RayDistributedExecutorV2(self.vllm_config)
        executor.vllm_config = self.vllm_config
        executor.parallel_config = self.parallel_config
        executor.parallel_config.placement_group = existing_pg

        executor._initialize_ray_cluster()

        mock_ray.util.placement_group.assert_not_called()
        assert executor.parallel_config.placement_group == existing_pg

    def test_get_actor_resource_kwargs(
        self, mock_wait_until_pg_ready, mock_get_ip, mock_platform, mock_ray
    ):
        mock_platform.ray_device_key = "TPU"

        executor = RayDistributedExecutorV2(self.vllm_config)
        executor.parallel_config = self.parallel_config

        resource_kwargs = executor._get_actor_resource_kwargs()

        assert resource_kwargs == {"num_gpus": 0, "resources": {"TPU": 1.0}}

    def test_slice_host_layout_sorts_by_tpu_worker_id(
        self, mock_wait_until_pg_ready, mock_get_ip, mock_platform, mock_ray
    ):
        mock_platform.ray_device_key = "TPU"
        executor = RayDistributedExecutorV2(self.vllm_config)

        # Node with IP 10.0.0.99 has worker_id "0"
        # Node with IP 10.0.0.10 has worker_id "1"
        # By IP sorting alone, 10.0.0.10 would come first.
        # But by ray.io/tpu-worker-id, 10.0.0.99 must come first!
        mock_ray.nodes.return_value = [
            {
                "NodeID": "node_b",
                "NodeManagerAddress": "10.0.0.10",
                "Resources": {"TPU": 4.0},
                "labels": {"ray.io/tpu-worker-id": "1"},
            },
            {
                "NodeID": "node_a",
                "NodeManagerAddress": "10.0.0.99",
                "Resources": {"TPU": 4.0},
                "labels": {"ray.io/tpu-worker-id": "0"},
            },
        ]

        layout = executor._resolve_slice_host_layout("TPU")
        host_order, chips_per_host = layout.host_order, layout.chips_per_host
        assert host_order == ["10.0.0.99", "10.0.0.10"]
        assert chips_per_host == {"10.0.0.99": 4, "10.0.0.10": 4}

    def test_slice_host_layout_ignores_dead_nodes(
        self, mock_wait_until_pg_ready, mock_get_ip, mock_platform, mock_ray
    ):
        mock_platform.ray_device_key = "TPU"
        executor = RayDistributedExecutorV2(self.vllm_config)

        mock_ray.nodes.return_value = [
            {
                "NodeID": "node_alive",
                "NodeManagerAddress": "10.0.0.1",
                "Resources": {"TPU": 4.0},
                "labels": {"ray.io/tpu-worker-id": "0"},
                "Alive": True,
            },
            {
                "NodeID": "node_dead",
                "NodeManagerAddress": "10.0.0.2",
                "Resources": {"TPU": 4.0},
                "labels": {"ray.io/tpu-worker-id": "1"},
                "Alive": False,
            },
        ]

        layout = executor._resolve_slice_host_layout("TPU")
        host_order, chips_per_host = layout.host_order, layout.chips_per_host
        assert host_order == ["10.0.0.1"]
        assert chips_per_host == {"10.0.0.1": 4}

    def test_slice_host_layout_non_contiguous_worker_id_fallback(
        self, mock_wait_until_pg_ready, mock_get_ip, mock_platform, mock_ray
    ):
        mock_platform.ray_device_key = "TPU"
        executor = RayDistributedExecutorV2(self.vllm_config)

        # Worker IDs 1 and 2 (missing 0, not 0-indexed)
        # Should fallback to IP sorting: 10.0.0.10 < 10.0.0.99
        mock_ray.nodes.return_value = [
            {
                "NodeID": "node_b",
                "NodeManagerAddress": "10.0.0.99",
                "Resources": {"TPU": 4.0},
                "labels": {"ray.io/tpu-worker-id": "1"},
            },
            {
                "NodeID": "node_a",
                "NodeManagerAddress": "10.0.0.10",
                "Resources": {"TPU": 4.0},
                "labels": {"ray.io/tpu-worker-id": "2"},
            },
        ]

        layout = executor._resolve_slice_host_layout("TPU")
        host_order, chips_per_host = layout.host_order, layout.chips_per_host
        assert host_order == ["10.0.0.10", "10.0.0.99"]
        assert chips_per_host == {"10.0.0.10": 4, "10.0.0.99": 4}

    def test_slice_host_layout_missing_label_fallback(
        self, mock_wait_until_pg_ready, mock_get_ip, mock_platform, mock_ray
    ):
        mock_platform.ray_device_key = "TPU"
        executor = RayDistributedExecutorV2(self.vllm_config)

        # One node has label, one doesn't. Should fallback to IP sorting.
        mock_ray.nodes.return_value = [
            {
                "NodeID": "node_b",
                "NodeManagerAddress": "10.0.0.99",
                "Resources": {"TPU": 4.0},
                "labels": {"ray.io/tpu-worker-id": "0"},
            },
            {
                "NodeID": "node_a",
                "NodeManagerAddress": "10.0.0.10",
                "Resources": {"TPU": 4.0},
                "labels": {},
            },
        ]

        layout = executor._resolve_slice_host_layout("TPU")
        host_order, chips_per_host = layout.host_order, layout.chips_per_host
        assert host_order == ["10.0.0.10", "10.0.0.99"]
        assert chips_per_host == {"10.0.0.10": 4, "10.0.0.99": 4}

    @patch(
        "vllm_torchtpu.executors.ray_distributed_executor_v2.get_driver_env_vars",
        return_value={},
    )
    @patch(
        "vllm_torchtpu.executors.ray_distributed_executor_v2.get_open_port",
        return_value=9000,
    )
    @patch("vllm_torchtpu.executors.ray_distributed_executor_v2.MessageQueue")
    @pytest.mark.parametrize("bundle_indices", ["", "1,0"])
    def test_init_executor_env_vars_propagation(
        self,
        mock_mq,
        mock_port,
        mock_driver_env,
        mock_wait_until_pg_ready,
        mock_get_ip,
        mock_platform,
        mock_ray,
        monkeypatch,
        bundle_indices,
    ):
        # This test verifies that _init_executor correctly computes and propagates all
        # TPU-specific multi-host environment variables to the remote workers.

        monkeypatch.setenv("VLLM_RAY_BUNDLE_INDICES", bundle_indices)
        ordered_indices = (
            [int(i) for i in bundle_indices.split(",")] if bundle_indices else [0, 1]
        )
        mock_platform.ray_device_key = "TPU"
        mock_platform.device_control_env_var = "TPU_VISIBLE_CHIPS"
        mock_platform._get_tpu_topology.return_value = "2x2"

        # Mock Ray cluster placement group and nodes
        mock_ray.is_initialized.return_value = True
        mock_placement_group = MagicMock()
        mock_placement_group.bundle_specs = [{"TPU": 1.0}, {"TPU": 1.0}]
        mock_ray.util.placement_group.return_value = mock_placement_group
        mock_ray.nodes.return_value = [
            {
                "NodeID": "node_1",
                "NodeManagerAddress": "10.0.0.1",
                "Resources": {"TPU": 1.0},
            },
            {
                "NodeID": "node_2",
                "NodeManagerAddress": "10.0.0.2",
                "Resources": {"TPU": 1.0},
            },
        ]

        # We have 2 workers on 2 different nodes (multi-host setup)
        bundle_to_node = [(0, "node_1", "10.0.0.1"), (1, "node_2", "10.0.0.2")]

        # Mock get_bundles_sorted_by_node or similar utils
        with (
            patch(
                "vllm_torchtpu.executors.ray_distributed_executor_v2.get_bundles_sorted_by_node",
                return_value=bundle_to_node,
            ),
            patch(
                "vllm_torchtpu.executors.ray_distributed_executor_v2.get_tpu_multihost_topology",
                return_value="2x2",
            ),
        ):
            mock_ray.get_runtime_context().get_node_id.return_value = "node_1"

            # Setup parallel config
            self.parallel_config.world_size = 2
            self.parallel_config.tensor_parallel_size = 2
            self.parallel_config.pipeline_parallel_size = 1
            self.parallel_config.local_world_size = 1

            executor = RayDistributedExecutorV2(self.vllm_config)
            executor.vllm_config = self.vllm_config
            executor.parallel_config = self.parallel_config

            # Mock worker actors
            mock_worker_actor_1 = MagicMock()
            mock_worker_actor_1.get_node_and_physical_gpu_ids.remote.return_value = (
                "node_1_ref"
            )
            mock_worker_actor_2 = MagicMock()
            mock_worker_actor_2.get_node_and_physical_gpu_ids.remote.return_value = (
                "node_2_ref"
            )

            # ray.remote(RayWorkerProc).options().remote() mocks
            mock_remote_class = MagicMock()
            actors = [mock_worker_actor_1, mock_worker_actor_2]
            mock_remote_class.options.return_value.remote.side_effect = [
                actors[i] for i in ordered_indices
            ]
            mock_ray.remote.return_value = mock_remote_class

            # Mock physical TPU ID discovery for each worker.
            mock_ray.get.side_effect = [
                # Discover GPU/TPU IDs (Step 6)
                [(f"node_{i + 1}", [0]) for i in ordered_indices],
                "tcp://10.0.0.1:9000",  # rank 0 reserves the TCPStore
                # Initialize workers (Step 7)
                [None, None],
                # Collect response MQ handles (Step 8)
                [
                    {"status": "READY", "handle": "handle_1"},
                    {"status": "READY", "handle": "handle_2"},
                ],
            ]

            # Run initialization
            executor._init_executor()

            excluded_vars = mock_driver_env.call_args.kwargs["worker_specific_vars"]
            assert {
                "TPU_VISIBLE_CHIPS",
                "TPU_VISIBLE_DEVICES",
                "TPU_VISIBLE_DEVICE_PATHS",
                "CLOUD_TPU_TASK_ID",
                "TPU_WORKER_ID",
                "LWS_WORKER_INDEX",
            }.issubset(excluded_vars)

            # An explicit bundle permutation can move the local worker away
            # from rank 0. The queue must use its actual rank or remote
            # workers try to attach to the driver's shared-memory queue.
            mq_args = mock_mq.call_args
            local_readers = mq_args.kwargs.get(
                "local_reader_ranks", list(range(mq_args.args[1]))
            )
            assert local_readers == [ordered_indices.index(0)]

            # Verify the environment variables passed to each worker during
            # initialize_worker.remote()
            # Worker 0 (Rank 0, Node 1)
            mock_worker_actor_1.initialize_worker.remote.assert_called_once()
            args_w0 = mock_worker_actor_1.initialize_worker.remote.call_args[0]
            local_rank_w0 = args_w0[0]
            worker_env_w0 = args_w0[1]
            kwargs_w0 = mock_worker_actor_1.initialize_worker.remote.call_args.kwargs

            assert local_rank_w0 == 0
            assert worker_env_w0["LOCAL_WORLD_SIZE"] == "1"
            assert worker_env_w0["NNODES"] == "2"
            assert worker_env_w0["NODE_RANK"] == "0"
            assert worker_env_w0["MASTER_ADDR"] == "10.0.0.1"
            assert worker_env_w0["TORCH_TPU_TOPOLOGY"] == "2x2"
            assert worker_env_w0["TPU_VISIBLE_CHIPS"] == "0"
            assert worker_env_w0["TPU_VISIBLE_DEVICES"] == "0"
            assert "10.0.0.1:8070" in worker_env_w0["TORCH_TPU_SLICEBUILDER_ADDRESSES"]
            assert "10.0.0.2:8070" in worker_env_w0["TORCH_TPU_SLICEBUILDER_ADDRESSES"]
            assert kwargs_w0["assigned_physical_gpu_ids"] == [0]

            # Worker 1 (Rank 1, Node 2)
            mock_worker_actor_2.initialize_worker.remote.assert_called_once()
            args_w1 = mock_worker_actor_2.initialize_worker.remote.call_args[0]
            local_rank_w1 = args_w1[0]
            worker_env_w1 = args_w1[1]
            kwargs_w1 = mock_worker_actor_2.initialize_worker.remote.call_args.kwargs

            assert local_rank_w1 == 0
            assert worker_env_w1["LOCAL_WORLD_SIZE"] == "1"
            assert worker_env_w1["NNODES"] == "2"
            assert worker_env_w1["NODE_RANK"] == "1"
            assert worker_env_w1["MASTER_ADDR"] == "10.0.0.1"
            assert worker_env_w1["TORCH_TPU_TOPOLOGY"] == "2x2"
            assert worker_env_w1["TPU_VISIBLE_CHIPS"] == "0"
            assert worker_env_w1["TPU_VISIBLE_DEVICES"] == "0"
            assert kwargs_w1["assigned_physical_gpu_ids"] == [0]

            executor.ray_worker_handles = []

    @patch(
        "vllm_torchtpu.executors.ray_distributed_executor_v2.get_driver_env_vars",
        return_value={},
    )
    @patch(
        "vllm_torchtpu.executors.ray_distributed_executor_v2.get_open_port",
        return_value=9000,
    )
    @patch("vllm_torchtpu.executors.ray_distributed_executor_v2.MessageQueue")
    def test_init_executor_preserves_preset_env(
        self,
        mock_mq,
        mock_port,
        mock_driver_env,
        mock_wait_until_pg_ready,
        mock_get_ip,
        mock_platform,
        mock_ray,
        monkeypatch,
    ):
        monkeypatch.setenv("VLLM_RAY_BUNDLE_INDICES", "")
        monkeypatch.setenv(
            "TORCH_TPU_SLICEBUILDER_ADDRESSES", " 10.0.0.2:18070 , 10.0.0.1:18070 "
        )
        # Ambient MASTER_ADDR / MASTER_PORT / TPU_CHIPS_PER_HOST_BOUNDS must
        # not be read or copied; rendezvous overrides come from additional_config
        # and Ray no-set comes from TpuPlatform.ray_noset_device_env_vars.
        monkeypatch.setenv("MASTER_ADDR", "10.0.0.99")
        monkeypatch.setenv("MASTER_PORT", "55555")
        monkeypatch.setenv("TPU_CHIPS_PER_HOST_BOUNDS", "1,1,1")
        self.vllm_config.additional_config = {
            "tpu_ray_rendezvous": {
                "master_addr": "10.0.0.9",
                "master_port": 12345,
            }
        }

        mock_platform.ray_device_key = "TPU"
        mock_platform.device_control_env_var = "TPU_VISIBLE_CHIPS"
        mock_platform.ray_noset_device_env_vars = TpuPlatform.ray_noset_device_env_vars
        mock_platform._get_tpu_topology.return_value = "2x2"

        mock_ray.is_initialized.return_value = True
        mock_placement_group = MagicMock()
        mock_placement_group.bundle_specs = [{"TPU": 1.0}, {"TPU": 1.0}]
        mock_ray.util.placement_group.return_value = mock_placement_group
        # node_2 has tpu-worker-id 0, so slice host order is [10.0.0.2, 10.0.0.1]
        # while get_bundles_sorted_by_node returns IP order [node_1, node_2].
        mock_ray.nodes.return_value = [
            {
                "NodeID": "node_1",
                "NodeManagerAddress": "10.0.0.1",
                "Resources": {"TPU": 1.0},
                "labels": {"ray.io/tpu-worker-id": "1"},
            },
            {
                "NodeID": "node_2",
                "NodeManagerAddress": "10.0.0.2",
                "Resources": {"TPU": 1.0},
                "labels": {"ray.io/tpu-worker-id": "0"},
            },
        ]
        bundle_to_node = [(0, "node_1", "10.0.0.1"), (1, "node_2", "10.0.0.2")]

        with (
            patch(
                "vllm_torchtpu.executors.ray_distributed_executor_v2."
                "get_bundles_sorted_by_node",
                return_value=bundle_to_node,
            ),
            patch(
                "vllm_torchtpu.executors.ray_distributed_executor_v2."
                "get_tpu_multihost_topology",
                return_value="2x2",
            ),
        ):
            mock_ray.get_runtime_context().get_node_id.return_value = "node_2"
            self.parallel_config.world_size = 2
            self.parallel_config.tensor_parallel_size = 2
            self.parallel_config.pipeline_parallel_size = 1
            self.parallel_config.local_world_size = 1

            executor = RayDistributedExecutorV2(self.vllm_config)
            executor.vllm_config = self.vllm_config
            executor.parallel_config = self.parallel_config

            mock_actor_2 = MagicMock()
            mock_actor_1 = MagicMock()
            mock_remote_class = MagicMock()
            mock_remote_class.options.return_value.remote.side_effect = [
                mock_actor_2,
                mock_actor_1,
            ]
            mock_ray.remote.return_value = mock_remote_class
            mock_ray.get.side_effect = [
                [("node_2", [0]), ("node_1", [0])],
                "tcp://10.0.0.2:9000",
                [None, None],
                [
                    {"status": "READY", "handle": "handle_2"},
                    {"status": "READY", "handle": "handle_1"},
                ],
            ]

            try:
                executor._init_executor()
            finally:
                executor.ray_worker_handles = []

            for call in mock_remote_class.options.call_args_list:
                assert (
                    call.kwargs["runtime_env"]["env_vars"][
                        "RAY_EXPERIMENTAL_NOSET_TPU_VISIBLE_CHIPS"
                    ]
                    == "1"
                )
            env_0 = mock_actor_2.initialize_worker.remote.call_args[0][1]
            env_1 = mock_actor_1.initialize_worker.remote.call_args[0][1]
            assert env_0["NODE_RANK"] == "0"
            assert env_1["NODE_RANK"] == "1"
            for env in (env_0, env_1):
                assert env["MASTER_ADDR"] == "10.0.0.9"
                assert env["MASTER_PORT"] == "12345"
                assert (
                    env["TORCH_TPU_SLICEBUILDER_ADDRESSES"]
                    == "10.0.0.2:18070,10.0.0.1:18070"
                )
                assert "TPU_CHIPS_PER_HOST_BOUNDS" not in env
            mock_port.assert_not_called()

    @pytest.mark.parametrize(
        "preset_sb",
        [
            None,
            "10.0.0.1:8070",
            "10.0.0.1:8070,10.0.0.2:8070,10.0.0.3:8070",
            "10.0.0.1:8070,",
        ],
    )
    def test_init_executor_validates_preset_sb_and_loopback_master(
        self,
        mock_wait_until_pg_ready,
        mock_get_ip,
        mock_platform,
        mock_ray,
        monkeypatch,
        preset_sb,
    ):
        monkeypatch.setenv("VLLM_RAY_BUNDLE_INDICES", "")
        mock_platform.ray_device_key = "TPU"
        mock_platform.ray_noset_device_env_vars = TpuPlatform.ray_noset_device_env_vars
        mock_ray.is_initialized.return_value = True
        pg = MagicMock()
        pg.bundle_specs = [{"TPU": 1.0}, {"TPU": 1.0}]
        mock_ray.util.placement_group.return_value = pg
        mock_ray.nodes.return_value = [
            {
                "NodeID": "node_1",
                "NodeManagerAddress": "10.0.0.1",
                "Resources": {"TPU": 1.0},
                "labels": {"ray.io/tpu-worker-id": "0"},
            },
            {
                "NodeID": "node_2",
                "NodeManagerAddress": "10.0.0.2",
                "Resources": {"TPU": 1.0},
                "labels": {"ray.io/tpu-worker-id": "1"},
            },
        ]
        self.parallel_config.world_size = 2
        self.parallel_config.tensor_parallel_size = 2
        self.parallel_config.pipeline_parallel_size = 1
        self.parallel_config.local_world_size = 1

        cases = (
            [("sb", preset_sb)]
            if preset_sb is not None
            else [("addr", addr) for addr in ("127.0.0.1", "::1", "[::1]", "localhost")]
        )
        for kind, val in cases:
            if kind == "sb":
                monkeypatch.setenv("TORCH_TPU_SLICEBUILDER_ADDRESSES", val)
                self.vllm_config.additional_config = {}
                match = "Pre-set TORCH_TPU_SLICEBUILDER_ADDRESSES"
            else:
                monkeypatch.delenv("TORCH_TPU_SLICEBUILDER_ADDRESSES", raising=False)
                self.vllm_config.additional_config = {
                    "tpu_ray_rendezvous": {"master_addr": val, "master_port": 12345}
                }
                match = "must not be a loopback address"

            with (
                patch(
                    "vllm_torchtpu.executors.ray_distributed_executor_v2."
                    "get_bundles_sorted_by_node",
                    return_value=[(0, "node_1", "10.0.0.1"), (1, "node_2", "10.0.0.2")],
                ),
                patch(
                    "vllm_torchtpu.executors.ray_distributed_executor_v2."
                    "get_tpu_multihost_topology",
                    return_value="2x2",
                ),
                patch(
                    "vllm_torchtpu.executors.ray_distributed_executor_v2.MessageQueue"
                ),
                patch(
                    "vllm_torchtpu.executors.ray_distributed_executor_v2."
                    "get_driver_env_vars",
                    return_value={},
                ),
            ):
                mock_ray.get_runtime_context().get_node_id.return_value = "node_1"
                mock_remote_class = MagicMock()
                mock_remote_class.options.return_value.remote.side_effect = [
                    MagicMock(),
                    MagicMock(),
                ]
                mock_ray.remote.return_value = mock_remote_class
                mock_ray.get.side_effect = [
                    [("node_1", [0]), ("node_2", [0])],
                    "tcp://10.0.0.1:9000",
                ]
                executor = RayDistributedExecutorV2(self.vllm_config)
                executor.vllm_config = self.vllm_config
                executor.parallel_config = self.parallel_config
                try:
                    with pytest.raises(ValueError, match=match):
                        executor._init_executor()
                finally:
                    executor.ray_worker_handles = []

    @patch(
        "vllm_torchtpu.executors.ray_distributed_executor_v2.get_driver_env_vars",
        return_value={},
    )
    @patch(
        "vllm_torchtpu.executors.ray_distributed_executor_v2.get_open_port",
        return_value=9000,
    )
    @patch("vllm_torchtpu.executors.ray_distributed_executor_v2.MessageQueue")
    def test_init_executor_allows_loopback_master_addr_on_single_host(
        self,
        mock_mq,
        mock_port,
        mock_driver_env,
        mock_wait_until_pg_ready,
        mock_get_ip,
        mock_platform,
        mock_ray,
        monkeypatch,
    ):
        monkeypatch.setenv("VLLM_RAY_BUNDLE_INDICES", "")
        self.vllm_config.additional_config = {
            "tpu_ray_rendezvous": {"master_addr": "127.0.0.1", "master_port": 12345}
        }
        mock_platform.ray_device_key = "TPU"
        mock_platform.ray_noset_device_env_vars = TpuPlatform.ray_noset_device_env_vars
        mock_ray.is_initialized.return_value = True
        pg = MagicMock()
        pg.bundle_specs = [{"TPU": 1.0}]
        mock_ray.util.placement_group.return_value = pg
        mock_ray.nodes.return_value = [
            {
                "NodeID": "node_1",
                "NodeManagerAddress": "10.0.0.1",
                "Resources": {"TPU": 1.0},
            }
        ]
        with (
            patch(
                "vllm_torchtpu.executors.ray_distributed_executor_v2."
                "get_bundles_sorted_by_node",
                return_value=[(0, "node_1", "10.0.0.1")],
            ),
            patch(
                "vllm_torchtpu.executors.ray_distributed_executor_v2."
                "get_tpu_multihost_topology",
                return_value="1x1",
            ),
        ):
            mock_ray.get_runtime_context().get_node_id.return_value = "node_1"
            self.parallel_config.world_size = 1
            self.parallel_config.tensor_parallel_size = 1
            self.parallel_config.pipeline_parallel_size = 1
            self.parallel_config.local_world_size = 1
            actor = MagicMock()
            mock_remote_class = MagicMock()
            mock_remote_class.options.return_value.remote.return_value = actor
            mock_ray.remote.return_value = mock_remote_class
            mock_ray.get.side_effect = [
                [("node_1", [0])],
                "tcp://10.0.0.1:9000",
                [None],
                [{"status": "READY", "handle": "h1"}],
            ]
            executor = RayDistributedExecutorV2(self.vllm_config)
            executor.vllm_config = self.vllm_config
            executor.parallel_config = self.parallel_config
            try:
                executor._init_executor()
            finally:
                executor.ray_worker_handles = []
            env = actor.initialize_worker.remote.call_args[0][1]
            assert env["MASTER_ADDR"] == "127.0.0.1"
            assert env["MASTER_PORT"] == "12345"

    @patch(
        "vllm_torchtpu.executors.ray_distributed_executor_v2.get_driver_env_vars",
        return_value={},
    )
    @patch(
        "vllm_torchtpu.executors.ray_distributed_executor_v2.get_open_port",
        return_value=9000,
    )
    @patch("vllm_torchtpu.executors.ray_distributed_executor_v2.MessageQueue")
    def test_init_executor_dp1_subhost_assigns_ray_chips(
        self,
        mock_mq,
        mock_port,
        mock_driver_env,
        mock_wait_until_pg_ready,
        mock_get_ip,
        mock_platform,
        mock_ray,
        monkeypatch,
    ):
        # Sub-host dp_size == 1 placement: 2 workers placed by Ray onto chips
        # 4 and 5 of an 8-chip host while RAY_EXPERIMENTAL_NOSET_TPU_VISIBLE_CHIPS
        # is active. Workers must receive their Ray-assigned chips rather than
        # falling back to engine-local rank 0 and 1.
        monkeypatch.setenv("VLLM_RAY_BUNDLE_INDICES", "")
        self.vllm_config.additional_config = {}
        mock_platform.ray_device_key = "TPU"
        mock_platform.device_control_env_var = "TPU_VISIBLE_CHIPS"
        mock_platform.ray_noset_device_env_vars = TpuPlatform.ray_noset_device_env_vars
        mock_ray.is_initialized.return_value = True
        pg = MagicMock()
        pg.bundle_specs = [{"TPU": 1.0}, {"TPU": 1.0}]
        mock_ray.util.placement_group.return_value = pg
        mock_ray.nodes.return_value = [
            {
                "NodeID": "node_1",
                "NodeManagerAddress": "10.0.0.1",
                "Resources": {"TPU": 8.0},
            }
        ]
        with (
            patch(
                "vllm_torchtpu.executors.ray_distributed_executor_v2."
                "get_bundles_sorted_by_node",
                return_value=[(0, "node_1", "10.0.0.1"), (1, "node_1", "10.0.0.1")],
            ),
            patch(
                "vllm_torchtpu.executors.ray_distributed_executor_v2."
                "get_tpu_multihost_topology",
                return_value="1x2",
            ),
        ):
            mock_ray.get_runtime_context().get_node_id.return_value = "node_1"
            self.parallel_config.world_size = 2
            self.parallel_config.tensor_parallel_size = 2
            self.parallel_config.pipeline_parallel_size = 1
            self.parallel_config.local_world_size = 2
            self.parallel_config.data_parallel_size = 1

            actors = [MagicMock(), MagicMock()]
            mock_remote_class = MagicMock()
            mock_remote_class.options.return_value.remote.side_effect = actors
            mock_ray.remote.return_value = mock_remote_class
            mock_ray.get.side_effect = [
                [("node_1", [4]), ("node_1", [5])],
                "tcp://10.0.0.1:9000",
                [None, None],
                [
                    {"status": "READY", "handle": "h1"},
                    {"status": "READY", "handle": "h2"},
                ],
            ]

            executor = RayDistributedExecutorV2(self.vllm_config)
            executor.vllm_config = self.vllm_config
            executor.parallel_config = self.parallel_config
            try:
                executor._init_executor()
            finally:
                executor.ray_worker_handles = []

            for call in mock_remote_class.options.call_args_list:
                assert (
                    call.kwargs["runtime_env"]["env_vars"][
                        "RAY_EXPERIMENTAL_NOSET_TPU_VISIBLE_CHIPS"
                    ]
                    == "1"
                )
            args_0 = actors[0].initialize_worker.remote.call_args[0]
            args_1 = actors[1].initialize_worker.remote.call_args[0]
            assert args_0[0] == 0
            assert args_1[0] == 1
            assert args_0[1]["LOCAL_WORLD_SIZE"] == "8"
            assert args_0[1]["TPU_VISIBLE_CHIPS"] == "4"
            assert args_0[1]["TPU_VISIBLE_DEVICES"] == "4"
            assert args_1[1]["LOCAL_WORLD_SIZE"] == "8"
            assert args_1[1]["TPU_VISIBLE_CHIPS"] == "5"
            assert args_1[1]["TPU_VISIBLE_DEVICES"] == "5"
            assert actors[0].initialize_worker.remote.call_args.kwargs[
                "assigned_physical_gpu_ids"
            ] == [4, 5]

    @patch(
        "vllm_torchtpu.executors.ray_distributed_executor_v2.get_driver_env_vars",
        return_value={},
    )
    @patch("vllm_torchtpu.executors.ray_distributed_executor_v2.MessageQueue")
    def test_init_executor_rejects_tpu_ray_rendezvous_with_dp(
        self,
        mock_mq,
        mock_driver_env,
        mock_wait_until_pg_ready,
        mock_get_ip,
        mock_platform,
        mock_ray,
        monkeypatch,
    ):
        monkeypatch.setenv("VLLM_RAY_BUNDLE_INDICES", "")
        monkeypatch.delenv("TORCH_TPU_DP_SIZE", raising=False)
        monkeypatch.delenv("TORCH_TPU_SLICEBUILDER_ADDRESSES", raising=False)
        self.vllm_config.additional_config = {
            "tpu_ray_rendezvous": {"master_addr": "10.0.0.9"}
        }
        mock_platform.ray_device_key = "TPU"
        mock_platform.ray_noset_device_env_vars = TpuPlatform.ray_noset_device_env_vars
        mock_ray.is_initialized.return_value = True
        pg = MagicMock()
        pg.bundle_specs = [{"TPU": 1.0}]
        mock_ray.util.placement_group.return_value = pg
        mock_ray.nodes.return_value = [
            {
                "NodeID": "node_1",
                "NodeManagerAddress": "10.0.0.1",
                "Resources": {"TPU": 2.0},
            }
        ]
        self.parallel_config.world_size = 1
        self.parallel_config.tensor_parallel_size = 1
        self.parallel_config.pipeline_parallel_size = 1
        self.parallel_config.local_world_size = 1
        self.parallel_config.data_parallel_size = 2
        self.parallel_config.data_parallel_index = 0
        with (
            patch(
                "vllm_torchtpu.executors.ray_distributed_executor_v2."
                "get_bundles_sorted_by_node",
                return_value=[(0, "node_1", "10.0.0.1")],
            ),
            patch(
                "vllm_torchtpu.executors.ray_distributed_executor_v2."
                "get_tpu_multihost_topology",
                return_value="1x1",
            ),
        ):
            mock_ray.get_runtime_context().get_node_id.return_value = "node_1"
            mock_remote_class = MagicMock()
            mock_remote_class.options.return_value.remote.return_value = MagicMock()
            mock_ray.remote.return_value = mock_remote_class
            mock_ray.get.side_effect = [[("node_1", [0])]]
            executor = RayDistributedExecutorV2(self.vllm_config)
            executor.vllm_config = self.vllm_config
            executor.parallel_config = self.parallel_config
            try:
                with pytest.raises(
                    ValueError, match="is not supported with data_parallel_size=2"
                ):
                    executor._init_executor()
            finally:
                executor.ray_worker_handles = []

    @patch(
        "vllm_torchtpu.executors.ray_distributed_executor_v2.get_driver_env_vars",
        return_value={},
    )
    @patch(
        "vllm_torchtpu.executors.ray_distributed_executor_v2.get_open_port",
        return_value=9000,
    )
    @patch("vllm_torchtpu.executors.ray_distributed_executor_v2.MessageQueue")
    def test_init_executor_sequential_instances_do_not_reuse_generated_sb_addresses(
        self,
        mock_mq,
        mock_port,
        mock_driver_env,
        mock_wait_until_pg_ready,
        mock_get_ip,
        mock_platform,
        mock_ray,
        monkeypatch,
    ):
        monkeypatch.setenv("VLLM_RAY_BUNDLE_INDICES", "")
        mock_platform.ray_device_key = "TPU"
        mock_platform.device_control_env_var = "TPU_VISIBLE_CHIPS"
        mock_ray.is_initialized.return_value = True

        # Instance 1: single IPv6 host, 1 chip.
        pg1 = MagicMock()
        pg1.bundle_specs = [{"TPU": 1.0}]
        # Instance 2: two IPv6 hosts, 2 chips total.
        pg2 = MagicMock()
        pg2.bundle_specs = [{"TPU": 1.0}, {"TPU": 1.0}]
        mock_ray.util.placement_group.side_effect = [pg1, pg2]

        node_a, node_b, node_c = "a" * 56, "b" * 56, "c" * 56
        nodes_1 = [
            {
                "NodeID": node_a,
                "NodeManagerAddress": "fd00::1",
                "Resources": {"TPU": 1.0},
                "labels": {"ray.io/tpu-worker-id": "0"},
            }
        ]
        nodes_2 = [
            {
                "NodeID": node_b,
                "NodeManagerAddress": "fd00::2",
                "Resources": {"TPU": 1.0},
                "labels": {"ray.io/tpu-worker-id": "0"},
            },
            {
                "NodeID": node_c,
                "NodeManagerAddress": "fd00::3",
                "Resources": {"TPU": 1.0},
                "labels": {"ray.io/tpu-worker-id": "1"},
            },
        ]
        state = {"nodes": nodes_1, "node_id": node_a}
        mock_ray.nodes.side_effect = lambda: state["nodes"]
        mock_ray.get_runtime_context().get_node_id.side_effect = lambda: state[
            "node_id"
        ]

        actor_1 = MagicMock()
        actor_2a = MagicMock()
        actor_2b = MagicMock()
        mock_remote_class = MagicMock()
        mock_remote_class.options.return_value.remote.side_effect = [
            actor_1,
            actor_2a,
            actor_2b,
        ]
        probe_remote = MagicMock()
        probe_remote.options.return_value.remote.return_value = "probe_ref_c"
        mock_ray.remote.side_effect = (
            lambda target: mock_remote_class
            if isinstance(target, type)
            else probe_remote
        )
        mock_ray.get.side_effect = [
            [(node_a, [0])],
            "tcp://[fd00::1]:9000",
            [None],
            [{"status": "READY", "handle": "h1"}],
            [(1, "host-c.internal")],
            [(node_b, [0]), (node_c, [0])],
            "tcp://[fd00::2]:9000",
            [None, None],
            [
                {"status": "READY", "handle": "h2a"},
                {"status": "READY", "handle": "h2b"},
            ],
        ]

        with (
            patch(
                "vllm_torchtpu.executors.ray_distributed_executor_v2."
                "get_bundles_sorted_by_node",
                side_effect=[
                    [(0, node_a, "fd00::1")],
                    [(0, node_b, "fd00::2"), (1, node_c, "fd00::3")],
                ],
            ),
            patch(
                "vllm_torchtpu.executors.ray_distributed_executor_v2."
                "get_tpu_multihost_topology",
                return_value="2x1",
            ),
            patch(
                "vllm_torchtpu.executors.ray_distributed_executor_v2."
                "resolve_local_slicebuilder_host",
                side_effect=["host-a.internal", "host-b.internal"],
            ),
            patch(
                "vllm_torchtpu.executors.ray_distributed_executor_v2."
                "validate_slicebuilder_hosts",
                side_effect=[
                    ["host-a.internal"],
                    ["host-b.internal", "host-c.internal"],
                ],
            ) as mock_validate_sb,
        ):
            self.parallel_config.world_size = 1
            self.parallel_config.tensor_parallel_size = 1
            self.parallel_config.pipeline_parallel_size = 1
            self.parallel_config.local_world_size = 1
            exec1 = RayDistributedExecutorV2(self.vllm_config)
            exec1.vllm_config = self.vllm_config
            exec1.parallel_config = self.parallel_config
            try:
                exec1._init_executor()
            finally:
                exec1.ray_worker_handles = []

            assert "TORCH_TPU_SLICEBUILDER_ADDRESSES" not in os.environ
            assert (
                actor_1.initialize_worker.remote.call_args[0][1][
                    "TORCH_TPU_SLICEBUILDER_ADDRESSES"
                ]
                == "host-a.internal:8070"
            )

            state["nodes"] = nodes_2
            state["node_id"] = node_b
            self.parallel_config.placement_group = None
            self.parallel_config.world_size = 2
            self.parallel_config.tensor_parallel_size = 2
            exec2 = RayDistributedExecutorV2(self.vllm_config)
            exec2.vllm_config = self.vllm_config
            exec2.parallel_config = self.parallel_config
            try:
                exec2._init_executor()
            finally:
                exec2.ray_worker_handles = []

            assert "TORCH_TPU_SLICEBUILDER_ADDRESSES" not in os.environ
            assert mock_validate_sb.call_count == 2
            assert (
                actor_2a.initialize_worker.remote.call_args[0][1][
                    "TORCH_TPU_SLICEBUILDER_ADDRESSES"
                ]
                == "host-b.internal:8070,host-c.internal:8070"
            )

    def test_ray_distributed_executor_v2_bundle_expansion(
        self, mock_wait_until_pg_ready, mock_get_ip, mock_platform, mock_ray
    ):
        self.parallel_config.world_size = 16
        self.parallel_config.tensor_parallel_size = 16
        self.parallel_config.pipeline_parallel_size = 1

        executor = RayDistributedExecutorV2(self.vllm_config)
        executor.vllm_config = self.vllm_config
        executor.parallel_config = self.parallel_config
        executor.world_size = 16

        # 4 host-level bundles for world_size = 16
        bundle_to_node = [
            (0, "node_0", "10.0.0.1"),
            (1, "node_1", "10.0.0.2"),
            (2, "node_2", "10.0.0.3"),
            (3, "node_3", "10.0.0.4"),
        ]

        # Test get_tpu_bundles_for_indices helper function
        selected = get_tpu_bundles_for_indices(
            None, [0, 2], bundle_to_node_id=bundle_to_node
        )
        assert selected == [(0, "node_0", "10.0.0.1"), (2, "node_2", "10.0.0.3")]
        with pytest.raises(ValueError, match="Bundle index 99 not found"):
            get_tpu_bundles_for_indices(None, [99], bundle_to_node_id=bundle_to_node)

        # Test host-level bundle expansion (4 bundles for world_size = 16)
        assignments = executor._get_bundle_assignments(None, bundle_to_node)
        assert len(assignments) == 16
        assert len(executor.bundle_assignments) == 16
        for rank in range(16):
            expected_node_id = f"node_{rank // 4}"
            assert assignments[rank]["rank"] == rank
            assert assignments[rank]["node_id"] == expected_node_id

        # Test 1:1 chip-level bundle mapping (16 bundles for world_size = 16)
        chip_bundles = [
            (i, f"node_{i // 4}", f"10.0.0.{1 + (i // 4)}") for i in range(16)
        ]
        chip_assignments = executor._get_bundle_assignments(None, chip_bundles)
        assert len(chip_assignments) == 16
        for rank in range(16):
            assert chip_assignments[rank]["rank"] == rank
            assert chip_assignments[rank]["bundle_id_idx"] == rank

        # Indivisible bundle count raises ValueError
        bad_bundle_to_node = [
            (0, "node_0", "10.0.0.1"),
            (1, "node_1", "10.0.0.2"),
            (2, "node_2", "10.0.0.3"),
        ]
        with pytest.raises(ValueError, match="divisible"):
            executor._get_bundle_assignments(None, bad_bundle_to_node)

    def test_slice_host_layout_orders_hosts_by_address(
        self, mock_wait_until_pg_ready, mock_get_ip, mock_platform, mock_ray
    ):
        # Every engine derives the slice-wide view independently, so the
        # ordering has to be a function of the cluster alone.
        mock_ray.nodes.return_value = [
            {
                "NodeID": "node_2",
                "NodeManagerAddress": "10.0.0.2",
                "Resources": {"TPU": 4.0},
            },
            {
                "NodeID": "node_1",
                "NodeManagerAddress": "10.0.0.1",
                "Resources": {"TPU": 4.0},
            },
            {
                "NodeID": "node_3",
                "NodeManagerAddress": "10.0.0.3",
                "Resources": {"CPU": 8.0},
            },
        ]

        executor = RayDistributedExecutorV2(self.vllm_config)
        executor.parallel_config = self.parallel_config

        layout = executor._resolve_slice_host_layout("TPU")
        host_order, chips_per_host = layout.host_order, layout.chips_per_host

        assert host_order == ["10.0.0.1", "10.0.0.2"]
        assert chips_per_host == {"10.0.0.1": 4, "10.0.0.2": 4}

    def test_data_parallel_requests_only_this_engines_bundles(
        self, mock_wait_until_pg_ready, mock_get_ip, mock_platform, mock_ray
    ):
        # Under DP each engine must reserve exactly its own aligned block;
        # per-chip bundles anywhere in the slice let engines interleave.
        mock_platform.ray_device_key = "TPU"
        mock_platform.device_name = "tpu"
        mock_ray.is_initialized.return_value = True
        mock_ray.nodes.return_value = [
            {
                "NodeID": "node_1",
                "NodeManagerAddress": "10.0.0.1",
                "Resources": {"TPU": 8.0},
            },
            {
                "NodeID": "node_2",
                "NodeManagerAddress": "10.0.0.2",
                "Resources": {"TPU": 8.0},
            },
        ]
        mock_ray.get_runtime_context.return_value.get_node_id.return_value = "node_1"
        created_pg = MagicMock()
        mock_ray.util.placement_group.return_value = created_pg

        self.parallel_config.world_size = 2
        self.parallel_config.data_parallel_size = 8
        self.parallel_config.data_parallel_index = 3

        executor = RayDistributedExecutorV2(self.vllm_config)
        executor.vllm_config = self.vllm_config
        executor.parallel_config = self.parallel_config
        executor._initialize_ray_cluster()

        # DP rank 3 owns slice ranks 6..7, both on the first 8-chip host.
        mock_ray.util.placement_group.assert_called_once_with(
            [{"TPU": 1.0, "node:10.0.0.1": 0.001}] * 2, strategy="PACK"
        )
        assert executor.parallel_config.placement_group is created_pg

    def test_data_parallel_multi_host_block_uses_worker_id_order(
        self, mock_wait_until_pg_ready, mock_get_ip, mock_platform, mock_ray
    ):
        # Hardware host order is the reverse of IP order.
        mock_platform.ray_device_key = "TPU"
        mock_platform.device_name = "tpu"
        mock_ray.is_initialized.return_value = True
        mock_ray.nodes.return_value = [
            {
                "NodeID": f"node_{i}",
                "NodeManagerAddress": f"10.0.0.{i}",
                "labels": {"ray.io/tpu-worker-id": str(4 - i)},
                "Resources": {"TPU": 4.0},
            }
            for i in range(1, 5)
        ]
        mock_ray.get_runtime_context.return_value.get_node_id.return_value = "node_1"
        created_pg = MagicMock()
        mock_ray.util.placement_group.return_value = created_pg

        self.parallel_config.world_size = 8
        self.parallel_config.data_parallel_size = 2
        self.parallel_config.data_parallel_index = 1

        executor = RayDistributedExecutorV2(self.vllm_config)
        executor.vllm_config = self.vllm_config
        executor.parallel_config = self.parallel_config
        executor._initialize_ray_cluster()

        # DP rank 1 owns slice ranks 8..15: worker IDs 2 and 3.
        mock_ray.util.placement_group.assert_called_once_with(
            [{"TPU": 1.0, "node:10.0.0.2": 0.001}] * 4
            + [{"TPU": 1.0, "node:10.0.0.1": 0.001}] * 4,
            strategy="PACK",
        )
        assert executor.parallel_config.placement_group is created_pg

    @pytest.mark.parametrize("dp_rank", [0, 1])
    def test_data_parallel_assigns_uneven_host_overlap(
        self, mock_wait_until_pg_ready, mock_get_ip, mock_platform, mock_ray, dp_rank
    ):
        # Each worker has its own bundle even when a block splits 8 + 4.
        mock_platform.ray_device_key = "TPU"
        mock_platform.device_name = "tpu"
        mock_ray.is_initialized.return_value = True
        mock_ray.nodes.return_value = [
            {
                "NodeID": f"node_{i}",
                "NodeManagerAddress": f"10.0.0.{i}",
                "Resources": {"TPU": 8.0},
            }
            for i in range(1, 4)
        ]
        mock_ray.get_runtime_context.return_value.get_node_id.return_value = "node_1"

        self.parallel_config.world_size = 12
        self.parallel_config.data_parallel_size = 2
        self.parallel_config.data_parallel_index = dp_rank

        executor = RayDistributedExecutorV2(self.vllm_config)
        executor.vllm_config = self.vllm_config
        executor.parallel_config = self.parallel_config

        executor.world_size = 12
        executor._initialize_ray_cluster()
        specs = mock_ray.util.placement_group.call_args.args[0]
        host_ips = [
            next(k[5:] for k in spec if k.startswith("node:")) for spec in specs
        ]
        expected = (
            ["10.0.0.1"] * 8 + ["10.0.0.2"] * 4
            if dp_rank == 0
            else ["10.0.0.2"] * 4 + ["10.0.0.3"] * 8
        )
        assert host_ips == expected
        assert all(spec["TPU"] == 1.0 for spec in specs)
        bundles = [(i, ip, ip) for i, ip in enumerate(host_ips)]
        assignments = executor._get_bundle_assignments(None, bundles)
        assert [a["bundle_id_idx"] for a in assignments] == list(range(12))

    def test_data_parallel_rejects_insufficient_host_capacity(
        self, mock_wait_until_pg_ready, mock_get_ip, mock_platform, mock_ray
    ):
        mock_platform.ray_device_key = "TPU"
        mock_ray.is_initialized.return_value = True
        mock_ray.nodes.return_value = [
            {
                "NodeID": "node_1",
                "NodeManagerAddress": "10.0.0.1",
                "Resources": {"TPU": 4.0},
            }
        ]
        self.parallel_config.world_size = 4
        self.parallel_config.data_parallel_size = 2
        self.parallel_config.data_parallel_index = 1
        executor = RayDistributedExecutorV2(self.vllm_config)
        executor.parallel_config = self.parallel_config

        with pytest.raises(ValueError, match="could reserve only 0 of 4"):
            executor._initialize_ray_cluster()
        mock_ray.util.placement_group.assert_not_called()
        mock_wait_until_pg_ready.assert_not_called()

    @pytest.mark.parametrize(
        ("bundle_indices", "preset_sb"),
        [
            ("", None),
            ("0,1", None),
            ("1,0", None),
            (
                "0,1",
                "sb0:18070,sb0:18071,sb0:18072,sb0:18073,"
                "sb1:18070,sb1:18071,sb1:18072,sb1:18073",
            ),
        ],
    )
    @patch(
        "vllm_torchtpu.executors.ray_distributed_executor_v2.get_driver_env_vars",
        return_value={},
    )
    @patch("vllm_torchtpu.executors.ray_distributed_executor_v2.MessageQueue")
    def test_init_executor_data_parallel_slice_binding(
        self,
        mock_mq,
        mock_driver_env,
        mock_wait_until_pg_ready,
        mock_get_ip,
        mock_platform,
        mock_ray,
        monkeypatch,
        bundle_indices,
        preset_sb,
    ):
        # TP=2 x DP=4 over two 4-chip hosts. This engine is DP rank 1 and Ray
        # gave it chips 2 and 3 of the first host, so its slice position comes
        # from those chip ids rather than from any cross-engine agreement.
        monkeypatch.delenv("TORCH_TPU_DP_SIZE", raising=False)
        monkeypatch.delenv("TORCH_TPU_DP_MASTER_PORT", raising=False)
        monkeypatch.delenv("TORCH_TPU_BASE_PORT", raising=False)
        if preset_sb is not None:
            monkeypatch.setenv("TORCH_TPU_SLICEBUILDER_ADDRESSES", preset_sb)
        else:
            monkeypatch.delenv("TORCH_TPU_SLICEBUILDER_ADDRESSES", raising=False)
        # Pre-set MASTER_ADDR / MASTER_PORT must not override DP rendezvous
        # settings on host_order[0].
        monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
        monkeypatch.setenv("MASTER_PORT", "12345")
        monkeypatch.setenv("VLLM_RAY_BUNDLE_INDICES", bundle_indices)

        mock_platform.ray_device_key = "TPU"
        mock_ray.is_initialized.return_value = True
        mock_placement_group = MagicMock()

        def create_pg(specs, strategy):
            mock_placement_group.bundle_specs = specs
            return mock_placement_group

        mock_ray.util.placement_group.side_effect = create_pg
        mock_ray.nodes.return_value = [
            {
                "NodeID": "node_1",
                "NodeManagerAddress": "10.0.0.1",
                "Resources": {"TPU": 4.0},
            },
            {
                "NodeID": "node_2",
                "NodeManagerAddress": "10.0.0.2",
                "Resources": {"TPU": 4.0},
            },
        ]

        def get_bundles(pg):
            return [
                (i, "node_1", next(k[5:] for k in spec if k.startswith("node:")))
                for i, spec in enumerate(pg.bundle_specs)
            ]

        with (
            patch(
                "vllm_torchtpu.executors.ray_distributed_executor_v2.get_bundles_sorted_by_node",
                side_effect=get_bundles,
            ),
            patch(
                "vllm_torchtpu.executors.ray_distributed_executor_v2.get_tpu_multihost_topology",
                return_value="1,2,2,2",
            ),
        ):
            mock_ray.get_runtime_context().get_node_id.return_value = "node_1"

            self.parallel_config.world_size = 2
            self.parallel_config.tensor_parallel_size = 2
            self.parallel_config.pipeline_parallel_size = 1
            self.parallel_config.local_world_size = 2
            self.parallel_config.data_parallel_size = 4
            self.parallel_config.data_parallel_index = 1

            executor = RayDistributedExecutorV2(self.vllm_config)
            executor.vllm_config = self.vllm_config
            executor.parallel_config = self.parallel_config

            actors = [MagicMock(), MagicMock()]
            mock_remote_class = MagicMock()
            mock_remote_class.options.return_value.remote.side_effect = actors
            mock_ray.remote.return_value = mock_remote_class

            mock_ray.get.side_effect = [
                [("node_1", [2]), ("node_1", [3])],
                "tcp://10.0.0.1:9000",
                [None, None],
                [
                    {"status": "READY", "handle": "handle_1"},
                    {"status": "READY", "handle": "handle_2"},
                ],
            ]

            executor._init_executor()

            expected_indices = (
                [int(i) for i in bundle_indices.split(",")]
                if bundle_indices
                else [0, 1]
            )
            assert [
                call.kwargs["scheduling_strategy"].placement_group_bundle_index
                for call in mock_remote_class.options.call_args_list
            ] == expected_indices

            actor_names = [
                call.kwargs["name"] for call in mock_remote_class.options.call_args_list
            ]
            assert all(name.endswith("_dp1") for name in actor_names)
            assert len(set(actor_names)) == 2

            # vLLM slots workers into a list sized world_size, so the
            # local_rank it is handed must stay inside this engine even though
            # the chips it got sit further along the host.
            assert [
                call[0][0]
                for call in [a.initialize_worker.remote.call_args for a in actors]
            ] == [0, 1]

            env_w0 = actors[0].initialize_worker.remote.call_args[0][1]
            env_w1 = actors[1].initialize_worker.remote.call_args[0][1]

            # Chips 2 and 3 of the first host: slice-local 2 and 3, and the
            # same slice-global ranks since this host starts the slice.
            assert env_w0["TORCH_TPU_SLICE_RANK"] == "2"
            assert env_w0["TORCH_TPU_SLICE_LOCAL_RANK"] == "2"
            assert env_w1["TORCH_TPU_SLICE_RANK"] == "3"
            assert env_w1["TORCH_TPU_SLICE_LOCAL_RANK"] == "3"
            for env in (env_w0, env_w1):
                assert env["TORCH_TPU_SLICE_WORLD_SIZE"] == "8"
                assert env["TORCH_TPU_SLICE_LOCAL_WORLD_SIZE"] == "4"
                assert env["LOCAL_WORLD_SIZE"] == "4"
                assert env["NNODES"] == "2"
                assert env["NODE_RANK"] == "0"
                # Topology and slicebuilder list cover the whole DP*TP slice,
                # derived from the cluster rather than this engine's bundles
                # (or preserved when TORCH_TPU_SLICEBUILDER_ADDRESSES is set).
                assert env["TORCH_TPU_TOPOLOGY"] == "1,2,2,2"
                expected_sb = (
                    preset_sb
                    if preset_sb is not None
                    else "10.0.0.1:8070,10.0.0.1:8071,10.0.0.1:8072,10.0.0.1:8073,"
                    "10.0.0.2:8070,10.0.0.2:8071,10.0.0.2:8072,10.0.0.2:8073"
                )
                assert env["TORCH_TPU_SLICEBUILDER_ADDRESSES"] == expected_sb
                assert env["TORCH_TPU_DP_SIZE"] == "4"
                assert env["TORCH_TPU_DP_MASTER_ADDR"] == "10.0.0.1"
                assert env["TORCH_TPU_DP_MASTER_PORT"] == "8074"
                assert env["MASTER_ADDR"] == "10.0.0.1"
                assert env["MASTER_PORT"] == "8074"

            executor.ray_worker_handles = []

    @pytest.mark.parametrize(
        "mode",
        ["lws_worker_index_probe", "lws_worker_id_multinic", "probe_timeout"],
    )
    @patch(
        "vllm_torchtpu.executors.ray_distributed_executor_v2.get_driver_env_vars",
        return_value={},
    )
    @patch("vllm_torchtpu.executors.ray_distributed_executor_v2.MessageQueue")
    def test_init_executor_ipv6_slicebuilder_host_resolution(
        self,
        mock_mq,
        mock_driver_env,
        mock_wait_until_pg_ready,
        mock_get_ip,
        mock_platform,
        mock_ray,
        monkeypatch,
        mode,
    ):
        for key in (
            "TORCH_TPU_DP_SIZE",
            "TORCH_TPU_DP_MASTER_PORT",
            "TORCH_TPU_BASE_PORT",
            "TORCH_TPU_SLICEBUILDER_ADDRESSES",
            "TORCH_TPU_XPROF_SESSION_ID",
            "VLLM_RAY_BUNDLE_INDICES",
            "LWS_LEADER_ADDRESS",
            "LWS_WORKER_INDEX",
        ):
            monkeypatch.delenv(key, raising=False)

        # Host 0's IPv6 literal ("2001:db8::b") sorts lexicographically after
        # host 1 ("2001:db8::2"), verifying both host ordering, layout caching
        # across _initialize_ray_cluster + _init_executor, and Step 7
        # self-published hostname substitution.
        host0_ip, host1_ip = "2001:db8::b", "2001:db8::2"
        node0_id, node1_id = "0" * 56, "1" * 56
        leader_dns = "vllm-lws-0.vllm-lws.default.svc.cluster.local"
        worker1_dns = "vllm-lws-0-1.vllm-lws.default.svc.cluster.local"

        if mode == "lws_worker_index_probe":
            monkeypatch.setenv("LWS_LEADER_ADDRESS", leader_dns)
            monkeypatch.setenv("LWS_WORKER_INDEX", "0")
            dns_to_ip = {leader_dns: host0_ip, worker1_dns: host1_ip}
            expected_hosts = (leader_dns, worker1_dns)
            remote_probe_result: object = [(1, worker1_dns)]
            nodes = [
                {
                    "NodeID": node1_id,
                    "NodeManagerAddress": host1_ip,
                    "Resources": {"TPU": 4.0},
                },
                {
                    "NodeID": node0_id,
                    "NodeManagerAddress": host0_ip,
                    "Resources": {"TPU": 4.0},
                },
            ]
        elif mode == "lws_worker_id_multinic":
            monkeypatch.setenv("LWS_LEADER_ADDRESS", leader_dns)
            monkeypatch.setenv("LWS_WORKER_INDEX", "0")
            dns_to_ip = {leader_dns: "fd00::10", worker1_dns: "fd00::11"}
            expected_hosts = (leader_dns, worker1_dns)
            remote_probe_result = [(1, worker1_dns)]
            nodes = [
                {
                    "NodeID": node1_id,
                    "NodeManagerAddress": host1_ip,
                    "NodeManagerHostname": "baremetal-node-b",
                    "Resources": {"TPU": 4.0},
                    "labels": {"ray.io/tpu-worker-id": "1"},
                },
                {
                    "NodeID": node0_id,
                    "NodeManagerAddress": host0_ip,
                    "NodeManagerHostname": "baremetal-node-a",
                    "Resources": {"TPU": 4.0},
                    "labels": {"ray.io/tpu-worker-id": "0"},
                },
            ]
        else:
            # The driver resolves its own name, but the remote probe times out:
            # startup must fail rather than guess the other host's name.
            host0_name, host1_name = "tpu-host-0.internal", "tpu-host-1.internal"
            monkeypatch.setattr(socket, "getfqdn", lambda: host0_name)
            dns_to_ip = {host0_name: host0_ip}
            expected_hosts = (host0_name, host1_name)
            remote_probe_result = TimeoutError("probe timed out")
            nodes = [
                {
                    "NodeID": node1_id,
                    "NodeManagerAddress": host1_ip,
                    "NodeManagerHostname": host1_name,
                    "Resources": {"TPU": 4.0},
                    "labels": {"ray.io/tpu-worker-id": "1"},
                },
                {
                    "NodeID": node0_id,
                    "NodeManagerAddress": host0_ip,
                    "NodeManagerHostname": host0_name,
                    "Resources": {"TPU": 4.0},
                    "labels": {"ray.io/tpu-worker-id": "0"},
                },
            ]

        monkeypatch.setattr(
            socket,
            "getnameinfo",
            lambda sockaddr, flags: (_ for _ in ()).throw(socket.gaierror("no PTR")),
        )
        monkeypatch.setattr(
            socket,
            "getaddrinfo",
            lambda host, *a, **kw: (
                [
                    (
                        socket.AF_INET6,
                        socket.SOCK_STREAM,
                        6,
                        "",
                        (dns_to_ip[host], 0, 0, 0),
                    )
                ]
                if host in dns_to_ip
                else (_ for _ in ()).throw(socket.gaierror(f"unknown {host}"))
            ),
        )

        mock_platform.ray_device_key = "TPU"
        mock_ray.is_initialized.return_value = True
        mock_placement_group = MagicMock()

        def create_pg(specs, strategy):
            mock_placement_group.bundle_specs = specs
            return mock_placement_group

        mock_ray.util.placement_group.side_effect = create_pg
        mock_ray.nodes.return_value = nodes

        def get_bundles(pg):
            return [
                (i, node0_id, next(k[5:] for k in spec if k.startswith("node:")))
                for i, spec in enumerate(pg.bundle_specs)
            ]

        with (
            patch(
                "vllm_torchtpu.executors.ray_distributed_executor_v2.get_bundles_sorted_by_node",
                side_effect=get_bundles,
            ),
            patch(
                "vllm_torchtpu.executors.ray_distributed_executor_v2.get_tpu_multihost_topology",
                return_value="1,2,2,2",
            ),
        ):
            mock_ray.get_runtime_context().get_node_id.return_value = node0_id

            self.parallel_config.world_size = 2
            self.parallel_config.tensor_parallel_size = 2
            self.parallel_config.pipeline_parallel_size = 1
            self.parallel_config.local_world_size = 2
            self.parallel_config.data_parallel_size = 4
            self.parallel_config.data_parallel_index = 0

            executor = RayDistributedExecutorV2(self.vllm_config)
            executor.vllm_config = self.vllm_config
            executor.parallel_config = self.parallel_config

            probe_remote = MagicMock()
            probe_remote.options.return_value.remote.return_value = "probe_ref"
            actors = [MagicMock(), MagicMock()]
            actor_remote = MagicMock()
            actor_remote.options.return_value.remote.side_effect = actors

            def _ray_remote(target):
                if callable(target) and getattr(target, "__name__", "") == "_probe":
                    return probe_remote
                return actor_remote

            mock_ray.remote.side_effect = _ray_remote
            mock_ray.get.side_effect = [
                remote_probe_result,
                [(node0_id, [0]), (node0_id, [1])],
                f"tcp://[{host0_ip}]:9000",
                [None, None],
                [
                    {"status": "READY", "handle": "handle_1"},
                    {"status": "READY", "handle": "handle_2"},
                ],
            ]

            try:
                if mode == "probe_timeout":
                    with pytest.raises(RuntimeError, match="timed out"):
                        executor._init_executor()
                    mock_ray.util.placement_group.assert_not_called()
                    return
                executor._init_executor()

                # Probe ran exactly once (cached between _initialize_ray_cluster
                # and Step 7).
                assert probe_remote.options.call_count == 1
                expected_sb = ",".join(
                    f"{host}:{8070 + chip}"
                    for host in expected_hosts
                    for chip in range(4)
                )
                for actor in actors:
                    env = actor.initialize_worker.remote.call_args[0][1]
                    assert env["TORCH_TPU_SLICEBUILDER_ADDRESSES"] == expected_sb
                    assert env["MASTER_ADDR"] == host0_ip
            finally:
                executor.ray_worker_handles = []

    @patch(
        "vllm_torchtpu.executors.ray_distributed_executor_v2.get_driver_env_vars",
        return_value={},
    )
    @patch("vllm_torchtpu.executors.ray_distributed_executor_v2.MessageQueue")
    def test_data_parallel_rejects_misaligned_chip_block(
        self,
        mock_mq,
        mock_driver_env,
        mock_wait_until_pg_ready,
        mock_get_ip,
        mock_platform,
        mock_ray,
        monkeypatch,
    ):
        # Same geometry as above, but Ray hands this engine chips 1 and 2.
        # They are contiguous, so nothing downstream would look wrong, yet
        # vLLM reads the DP*TP world as `reshape(-1, dp, pp, pcp, tp)` and
        # would put slice rank 1 in the tensor parallel group of the engine on
        # chips 0..1 and slice rank 2 in the group of the engine on chips 2..3.
        # Two engines' activations would be reduced together silently, so the
        # executor has to refuse the placement instead of starting on it.
        monkeypatch.delenv("TORCH_TPU_DP_SIZE", raising=False)
        monkeypatch.delenv("TORCH_TPU_DP_MASTER_PORT", raising=False)
        monkeypatch.delenv("TORCH_TPU_BASE_PORT", raising=False)

        mock_platform.ray_device_key = "TPU"
        mock_ray.is_initialized.return_value = True
        mock_placement_group = MagicMock()
        mock_placement_group.bundle_specs = [{"TPU": 1.0}] * 2
        mock_ray.nodes.return_value = [
            {
                "NodeID": "node_1",
                "NodeManagerAddress": "10.0.0.1",
                "Resources": {"TPU": 4.0},
            },
            {
                "NodeID": "node_2",
                "NodeManagerAddress": "10.0.0.2",
                "Resources": {"TPU": 4.0},
            },
        ]

        bundle_to_node = [(0, "node_1", "10.0.0.1"), (1, "node_1", "10.0.0.1")]

        with (
            patch(
                "vllm_torchtpu.executors.ray_distributed_executor_v2.get_bundles_sorted_by_node",
                return_value=bundle_to_node,
            ),
            patch(
                "vllm_torchtpu.executors.ray_distributed_executor_v2.get_tpu_multihost_topology",
                return_value="1,2,2,2",
            ),
        ):
            mock_ray.get_runtime_context().get_node_id.return_value = "node_1"

            self.parallel_config.world_size = 2
            self.parallel_config.tensor_parallel_size = 2
            self.parallel_config.pipeline_parallel_size = 1
            self.parallel_config.local_world_size = 2
            self.parallel_config.data_parallel_size = 4
            self.parallel_config.data_parallel_index = 1
            self.parallel_config.placement_group = mock_placement_group

            executor = RayDistributedExecutorV2(self.vllm_config)
            executor.vllm_config = self.vllm_config
            executor.parallel_config = self.parallel_config

            actors = [MagicMock(), MagicMock()]
            mock_remote_class = MagicMock()
            mock_remote_class.options.return_value.remote.side_effect = actors
            mock_ray.remote.return_value = mock_remote_class

            mock_ray.get.side_effect = [
                [("node_1", [1]), ("node_1", [2])],
            ]

            with pytest.raises(RuntimeError, match="aligned block"):
                executor._init_executor()

            # The refusal has to land before any worker is told to bind a
            # chip, otherwise half the slice is already up.
            for actor in actors:
                actor.initialize_worker.remote.assert_not_called()

            executor.ray_worker_handles = []

    @patch(
        "vllm_torchtpu.executors.ray_distributed_executor_v2.get_driver_env_vars",
        return_value={},
    )
    @patch(
        "vllm_torchtpu.executors.ray_distributed_executor_v2.get_open_port",
        return_value=9000,
    )
    @patch("vllm_torchtpu.executors.ray_distributed_executor_v2.MessageQueue")
    def test_init_executor_worker_ranks_follow_slice_order(
        self,
        mock_mq,
        mock_port,
        mock_driver_env,
        mock_wait_until_pg_ready,
        mock_get_ip,
        mock_platform,
        mock_ray,
        monkeypatch,
    ):
        # The driver runs on slice host 1 (worker id 1), so
        # get_bundles_sorted_by_node returns its bundles first. Worker ranks
        # must still follow the slice: ranks 0-1 on host 0, ranks 2-3 on host 1.
        monkeypatch.delenv("VLLM_RAY_BUNDLE_INDICES", raising=False)
        mock_platform.ray_device_key = "TPU"
        mock_ray.is_initialized.return_value = True
        mock_ray.nodes.return_value = [
            {
                "NodeID": "node_a",
                "NodeManagerAddress": "10.0.0.1",
                "Resources": {"TPU": 2.0},
                "labels": {"ray.io/tpu-worker-id": "1"},
            },
            {
                "NodeID": "node_z",
                "NodeManagerAddress": "10.0.0.9",
                "Resources": {"TPU": 2.0},
                "labels": {"ray.io/tpu-worker-id": "0"},
            },
        ]
        mock_ray.get_runtime_context().get_node_id.return_value = "node_a"
        bundle_to_node = [
            (0, "node_a", "10.0.0.1"),
            (1, "node_a", "10.0.0.1"),
            (2, "node_z", "10.0.0.9"),
            (3, "node_z", "10.0.0.9"),
        ]

        self.parallel_config.world_size = 4
        self.parallel_config.tensor_parallel_size = 4
        self.parallel_config.placement_group = MagicMock()
        executor = RayDistributedExecutorV2(self.vllm_config)
        executor.vllm_config = self.vllm_config
        executor.parallel_config = self.parallel_config

        actors = [MagicMock() for _ in range(4)]
        mock_remote_class = MagicMock()
        mock_remote_class.options.return_value.remote.side_effect = actors
        mock_ray.remote.return_value = mock_remote_class
        worker_nodes = ["node_z", "node_z", "node_a", "node_a"]
        mock_ray.get.side_effect = [
            [(node, [chip]) for node, chip in zip(worker_nodes, [0, 1, 0, 1])],
            "tcp://10.0.0.9:9000",
            [None] * 4,
            [{"status": "READY", "handle": f"handle_{i}"} for i in range(4)],
        ]

        with (
            patch.object(
                rde2, "get_bundles_sorted_by_node", return_value=bundle_to_node
            ),
            patch.object(rde2, "get_tpu_multihost_topology", return_value="2x2x1"),
        ):
            try:
                executor._init_executor()
            finally:
                executor.ray_worker_handles = []

        assert [
            call.kwargs["scheduling_strategy"].placement_group_bundle_index
            for call in mock_remote_class.options.call_args_list
        ] == [2, 3, 0, 1]
        assert [
            actor.initialize_worker.remote.call_args[0][1]["NODE_RANK"]
            for actor in actors
        ] == ["0", "0", "1", "1"]


# Slice order of four hosts on a chain. It differs from the hosts' text order
# and from their node-ID order (hb=n0, ha=n1, hd=n2, hc=n3), so sorting on
# either would fail these cases.
_SLICE_HOSTS = ["hc", "ha", "hd", "hb"]


@pytest.mark.parametrize(
    ("bundles", "expected_bundle_order"),
    [
        # The driver's host (slice host 0) first, then node-ID order: slice
        # hosts 0, 3, 1, 2, an order whose TP ring crosses the middle link
        # twice as often. hb's bundles are out of index order, so the stable
        # sort must keep them as given.
        (
            [
                (0, "n3", "hc"),
                (1, "n3", "hc"),
                (7, "n0", "hb"),
                (6, "n0", "hb"),
                (2, "n1", "ha"),
                (3, "n1", "ha"),
                (4, "n2", "hd"),
                (5, "n2", "hd"),
            ],
            [0, 1, 2, 3, 4, 5, 7, 6],
        ),
        # The driver is on slice host 2 and Ray lists its bundle first. Rank 0
        # still goes to slice host 0, not to a rotation starting at the driver.
        (
            [(0, "n2", "hd"), (1, "n0", "hb"), (2, "n1", "ha"), (3, "n3", "hc")],
            [3, 2, 0, 1],
        ),
    ],
    ids=["congested_chain", "driver_mid_slice"],
)
def test_order_bundles_by_slice(bundles, expected_bundle_order):
    ordered = _order_bundles_by_slice(bundles, _SLICE_HOSTS)
    assert [bundle_idx for bundle_idx, _, _ in ordered] == expected_bundle_order


def test_order_bundles_by_slice_rejects_host_outside_slice():
    with pytest.raises(RuntimeError, match=r"bundles are on \['h9'\]"):
        _order_bundles_by_slice([(0, "n0", "h0"), (1, "n9", "h9")], ["h0", "h1"])


def test_ray_distributed_executor_bundle_expansion():
    """Verify V1 executor bundle index expansion for host-level and
    chip-level bundles.
    """

    def expand_bundles(bundle_indices, world_size):
        if len(bundle_indices) < world_size:
            if len(bundle_indices) == 0 or world_size % len(bundle_indices) != 0:
                raise ValueError(
                    f"world_size ({world_size}) must be divisible by "
                    f"the number of placement group bundles ({len(bundle_indices)})."
                )
            workers_per_bundle = world_size // len(bundle_indices)
            expanded_indices = []
            for b_id in bundle_indices:
                expanded_indices.extend([b_id] * workers_per_bundle)
            return expanded_indices
        elif len(bundle_indices) != world_size:
            raise ValueError(
                f"Number of bundle indices ({len(bundle_indices)}) must be less "
                f"than or equal to world_size ({world_size})."
            )
        return bundle_indices

    # 4 host-level bundle indices expanded 4x for world_size=16
    assert expand_bundles([0, 1, 2, 3], 16) == [
        0,
        0,
        0,
        0,
        1,
        1,
        1,
        1,
        2,
        2,
        2,
        2,
        3,
        3,
        3,
        3,
    ]

    # 16 chip-level bundle indices unchanged for world_size=16
    chip_indices = list(range(16))
    assert expand_bundles(chip_indices, 16) == chip_indices

    # Indivisible bundle count raises ValueError
    with pytest.raises(ValueError, match="must be divisible"):
        expand_bundles([0, 1, 2], 16)

    # Too many bundle indices raises ValueError
    with pytest.raises(ValueError, match="less than or equal to world_size"):
        expand_bundles(list(range(17)), 16)


def test_resolve_slice_host_layout_probes_once_with_affinity_and_timeout(monkeypatch):
    """Verify by-value probe, NodeAffinity node_id, ray.get timeout, and caching."""
    leader_dns = "vllm-lws-2.vllm-lws.default.svc.cluster.local"
    worker1_dns = "vllm-lws-2-1.vllm-lws.default.svc.cluster.local"
    worker2_dns = "vllm-lws-2-2.vllm-lws.default.svc.cluster.local"
    node0_id, node1_id, node2_id = "0" * 56, "1" * 56, "2" * 56

    monkeypatch.setenv("LWS_LEADER_ADDRESS", leader_dns)
    monkeypatch.setenv("LWS_WORKER_INDEX", "0")
    dns_map = {
        leader_dns: "2001:db8:1::9",
        worker1_dns: "2001:db8:1::a",
        worker2_dns: "2001:db8:1::1",
    }
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, *a, **kw: (
            [(socket.AF_INET6, socket.SOCK_STREAM, 6, "", (dns_map[host], 0, 0, 0))]
            if host in dns_map
            else (_ for _ in ()).throw(socket.gaierror(f"unknown {host}"))
        ),
    )

    nodes_calls = 0

    def _fake_nodes():
        nonlocal nodes_calls
        nodes_calls += 1
        return [
            {
                "NodeID": node2_id,
                "NodeManagerAddress": "fd00:1::1",
                "Resources": {"TPU": 8},
            },
            {
                "NodeID": node0_id,
                "NodeManagerAddress": "fd00:1::9",
                "Resources": {"TPU": 8},
            },
            {
                "NodeID": node1_id,
                "NodeManagerAddress": "fd00:1::a",
                "Resources": {"TPU": 8},
            },
        ]

    captured_fns = []
    probe_remote = MagicMock()
    probe_remote.options.return_value.remote.side_effect = ["ref_2", "ref_1"]

    def _fake_remote(fn):
        captured_fns.append(fn)
        return probe_remote

    ray_get_mock = MagicMock(return_value=[(2, worker2_dns), (1, worker1_dns)])

    monkeypatch.setattr(rde2.ray, "is_initialized", lambda: True)
    monkeypatch.setattr(
        rde2.ray,
        "get_runtime_context",
        lambda: MagicMock(get_node_id=lambda: node0_id),
    )
    monkeypatch.setattr(rde2.ray, "nodes", _fake_nodes)
    monkeypatch.setattr(rde2.ray, "remote", _fake_remote)
    monkeypatch.setattr(rde2.ray, "get", ray_get_mock)

    executor = RayDistributedExecutorV2.__new__(RayDistributedExecutorV2)
    layout1 = executor._resolve_slice_host_layout("TPU")
    layout2 = executor._resolve_slice_host_layout("TPU")

    assert layout1 is layout2
    assert nodes_calls == 1
    assert len(captured_fns) == 1
    assert captured_fns[0].__module__ == "__main__"

    # Assert exact NodeAffinitySchedulingStrategy node IDs on each remote probe.
    probed_node_ids = [
        call.kwargs["scheduling_strategy"].node_id
        for call in probe_remote.options.call_args_list
    ]
    assert probed_node_ids == [node2_id, node1_id]
    for call in probe_remote.options.call_args_list:
        strategy = call.kwargs["scheduling_strategy"]
        assert isinstance(strategy, NodeAffinitySchedulingStrategy)
        assert strategy.soft is False

    # Assert ray.get uses the bounded probe timeout.
    ray_get_mock.assert_called_once_with(
        ["ref_2", "ref_1"], timeout=rde2._RAY_NODE_PROBE_TIMEOUT_S
    )

    assert layout1.host_order == ["fd00:1::9", "fd00:1::a", "fd00:1::1"]
    assert layout1.chips_per_host == dict.fromkeys(layout1.host_order, 8)
    assert layout1.sb_host_by_ip == {
        "fd00:1::9": leader_dns,
        "fd00:1::a": worker1_dns,
        "fd00:1::1": worker2_dns,
    }


def test_resolve_slice_host_layout_probe_timeout_and_duplicate_rejection(monkeypatch):
    """Probe timeout fails startup; duplicate IPv6 slicebuilder hosts fail."""
    node0_id, node1_id = "0" * 56, "1" * 56
    monkeypatch.setenv(
        "LWS_LEADER_ADDRESS", "vllm-lws-0.vllm-lws.default.svc.cluster.local"
    )
    monkeypatch.setenv("LWS_WORKER_INDEX", "0")
    monkeypatch.setattr(rde2.ray, "is_initialized", lambda: True)
    monkeypatch.setattr(
        rde2.ray,
        "get_runtime_context",
        lambda: MagicMock(get_node_id=lambda: node0_id),
    )

    # Case 1: IPv4 LWS probe timeout raises instead of falling back to IP order,
    # so DP engines cannot derive different host orders.
    probe_remote = MagicMock()
    probe_remote.options.return_value.remote.return_value = "ref_1"
    monkeypatch.setattr(rde2.ray, "remote", lambda _fn: probe_remote)
    monkeypatch.setattr(
        rde2.ray,
        "get",
        MagicMock(side_effect=TimeoutError("raylet stuck")),
    )
    monkeypatch.setattr(
        rde2.ray,
        "nodes",
        lambda: [
            {
                "NodeID": node0_id,
                "NodeManagerAddress": "10.0.0.2",
                "Resources": {"TPU": 4},
            },
            {
                "NodeID": node1_id,
                "NodeManagerAddress": "10.0.0.1",
                "Resources": {"TPU": 4},
            },
        ],
    )
    executor = RayDistributedExecutorV2.__new__(RayDistributedExecutorV2)
    with pytest.raises(RuntimeError, match="timed out.*raylet stuck"):
        executor._resolve_slice_host_layout("TPU")

    # Case 2: Duplicate self-published IPv6 hostnames are rejected.
    monkeypatch.setattr(
        rde2,
        "resolve_local_slicebuilder_host",
        lambda _ip: "shared-host.internal",
    )
    monkeypatch.setattr(
        rde2.ray,
        "get",
        MagicMock(return_value=[(1, "shared-host.internal")]),
    )
    monkeypatch.setattr(
        rde2.ray,
        "nodes",
        lambda: [
            {
                "NodeID": node0_id,
                "NodeManagerAddress": "fd00::1",
                "Resources": {"TPU": 4},
                "labels": {"ray.io/tpu-worker-id": "0"},
            },
            {
                "NodeID": node1_id,
                "NodeManagerAddress": "fd00::2",
                "Resources": {"TPU": 4},
                "labels": {"ray.io/tpu-worker-id": "1"},
            },
        ],
    )
    executor2 = RayDistributedExecutorV2.__new__(RayDistributedExecutorV2)
    with pytest.raises(ValueError, match="same slicebuilder host"):
        executor2._resolve_slice_host_layout("TPU")


@pytest.mark.parametrize(
    "remote_resolves_driver",
    [
        pytest.param(False, id="driver_host_only_in_driver_hosts_file"),
        pytest.param(True, id="driver_host_resolves_after_dns_retry"),
    ],
)
def test_resolve_slice_host_layout_remote_probe_resolves_driver_host(
    monkeypatch, remote_resolves_driver
):
    """Remote probes resolve the driver's self-published IPv6 slicebuilder host.

    The driver validates every published host with its own resolver, so a name
    that only its /etc/hosts knows must fail on the remote node instead.
    """
    driver_host, worker_host = "tpu-host-0.internal", "tpu-host-1.internal"
    host_ips = {driver_host: "fd00::1", worker_host: "fd00::2"}
    node0_id, node1_id = "0" * 56, "1" * 56
    monkeypatch.delenv("LWS_LEADER_ADDRESS", raising=False)
    monkeypatch.delenv("LWS_WORKER_INDEX", raising=False)
    monkeypatch.setattr(sb, "_PEER_RESOLVE_RETRY_INTERVAL_S", 0.0)
    if not remote_resolves_driver:
        monkeypatch.setattr(sb, "_PEER_RESOLVE_TIMEOUT_S", 0.0)

    on_remote = {"active": False, "driver_lookups": 0}

    def _getaddrinfo(host, *args, **kwargs):
        ip = host_ips.get(host)
        if host == driver_host and on_remote["active"]:
            # Remote DNS never has the driver's name, or has it after one miss.
            on_remote["driver_lookups"] += 1
            if not remote_resolves_driver or on_remote["driver_lookups"] == 1:
                ip = None
        if ip is None:
            raise socket.gaierror(f"unknown {host}")
        return [(socket.AF_INET6, socket.SOCK_STREAM, 6, "", (ip, 0, 0, 0))]

    monkeypatch.setattr(socket, "getaddrinfo", _getaddrinfo)
    monkeypatch.setattr(socket, "getfqdn", lambda: worker_host)
    monkeypatch.setattr(
        rde2, "resolve_local_slicebuilder_host", lambda _ip: driver_host
    )

    shipped = []

    def _fake_remote(fn):
        # Ship the probe the way Ray does: pickled by value.
        shipped.append(cloudpickle.loads(cloudpickle.dumps(fn)))
        return probe_remote

    def _run_on_remote(*args):
        on_remote["active"] = True
        try:
            return shipped[0](*args)
        finally:
            on_remote["active"] = False

    probe_remote = MagicMock()
    probe_remote.options.return_value.remote.side_effect = _run_on_remote
    monkeypatch.setattr(rde2.ray, "remote", _fake_remote)
    monkeypatch.setattr(rde2.ray, "get", lambda refs, timeout: refs)
    monkeypatch.setattr(rde2.ray, "is_initialized", lambda: True)
    monkeypatch.setattr(
        rde2.ray,
        "get_runtime_context",
        lambda: MagicMock(get_node_id=lambda: node0_id),
    )
    monkeypatch.setattr(
        rde2.ray,
        "nodes",
        lambda: [
            {
                "NodeID": node0_id,
                "NodeManagerAddress": "fd00::1",
                "Resources": {"TPU": 4},
                "labels": {"ray.io/tpu-worker-id": "0"},
            },
            {
                "NodeID": node1_id,
                "NodeManagerAddress": "fd00::2",
                "Resources": {"TPU": 4},
                "labels": {"ray.io/tpu-worker-id": "1"},
            },
        ],
    )

    executor = RayDistributedExecutorV2.__new__(RayDistributedExecutorV2)
    if remote_resolves_driver:
        layout = executor._resolve_slice_host_layout("TPU")
        assert layout.sb_host_by_ip == {"fd00::1": driver_host, "fd00::2": worker_host}
        assert on_remote["driver_lookups"] == 2
    else:
        with pytest.raises(
            RuntimeError, match="Driver slicebuilder host 'tpu-host-0.internal'"
        ):
            executor._resolve_slice_host_layout("TPU")
    probe_remote.options.return_value.remote.assert_called_once_with(
        "fd00::2", "", driver_host
    )


def test_resolve_slice_host_layout_skips_ipv6_sb_probe_when_preset(monkeypatch):
    """Pre-set TORCH_TPU_SLICEBUILDER_ADDRESSES skips the IPv6 node probe."""
    monkeypatch.setenv("TORCH_TPU_SLICEBUILDER_ADDRESSES", "host0:8070,host1:8070")
    monkeypatch.setattr(rde2.ray, "is_initialized", lambda: True)
    monkeypatch.setattr(
        rde2.ray,
        "get_runtime_context",
        lambda: MagicMock(get_node_id=lambda: "0" * 56),
    )
    monkeypatch.setattr(
        rde2.ray,
        "nodes",
        lambda: [
            {
                "NodeID": "1" * 56,
                "NodeManagerAddress": "fd00::2",
                "Resources": {"TPU": 4},
                "labels": {"ray.io/tpu-worker-id": "1"},
            },
            {
                "NodeID": "0" * 56,
                "NodeManagerAddress": "fd00::1",
                "Resources": {"TPU": 4},
                "labels": {"ray.io/tpu-worker-id": "0"},
            },
        ],
    )
    monkeypatch.setattr(
        rde2.ray,
        "remote",
        lambda _fn: pytest.fail("IPv6 node probe must not run when preset"),
    )

    executor = RayDistributedExecutorV2.__new__(RayDistributedExecutorV2)
    layout = executor._resolve_slice_host_layout("TPU")
    assert layout.host_order == ["fd00::1", "fd00::2"]


def test_resolve_slice_host_layout_lws_ipv6_skips_sb_host_when_preset(monkeypatch):
    """With LWS IPv6 and preset slicebuilder addresses, probe skips host DNS."""
    leader_dns = "vllm-lws-2.vllm-lws.default.svc.cluster.local"
    node0_id, node1_id = "0" * 56, "1" * 56
    monkeypatch.setenv("TORCH_TPU_SLICEBUILDER_ADDRESSES", "host0:8070,host1:8070")
    monkeypatch.setenv("LWS_LEADER_ADDRESS", leader_dns)
    monkeypatch.setenv("LWS_WORKER_INDEX", "0")
    monkeypatch.setattr(
        rde2,
        "resolve_local_slicebuilder_host",
        lambda _ip: pytest.fail("Driver slicebuilder host resolution must skip"),
    )
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("Cluster DNS must not be queried when preset")
        ),
    )
    monkeypatch.setattr(rde2.ray, "is_initialized", lambda: True)
    monkeypatch.setattr(
        rde2.ray,
        "get_runtime_context",
        lambda: MagicMock(get_node_id=lambda: node0_id),
    )
    monkeypatch.setattr(
        rde2.ray,
        "nodes",
        lambda: [
            {
                "NodeID": node1_id,
                "NodeManagerAddress": "fd00::2",
                "Resources": {"TPU": 4},
            },
            {
                "NodeID": node0_id,
                "NodeManagerAddress": "fd00::1",
                "Resources": {"TPU": 4},
            },
        ],
    )

    probe_remote = MagicMock()
    probe_remote.options.return_value.remote.side_effect = (
        lambda ip, leader, verify_host, **kwargs: (ip, leader, verify_host, kwargs)
    )
    monkeypatch.setattr(rde2.ray, "remote", lambda fn: (fn, probe_remote)[1])

    def _run_probe(refs, timeout=None):
        probe_fn = sb.make_node_identity_probe()
        monkeypatch.setenv("LWS_WORKER_INDEX", "1")
        return [
            probe_fn(ip, leader, verify_host, **kwargs)
            for ip, leader, verify_host, kwargs in refs
        ]

    monkeypatch.setattr(rde2.ray, "get", _run_probe)

    executor = RayDistributedExecutorV2.__new__(RayDistributedExecutorV2)
    layout = executor._resolve_slice_host_layout("TPU")
    assert layout.host_order == ["fd00::1", "fd00::2"]
    assert layout.sb_host_by_ip == {"fd00::1": "fd00::1", "fd00::2": "fd00::2"}
    probe_remote.options.return_value.remote.assert_called_once_with(
        "fd00::2", leader_dns, None, resolve_sb_host=False
    )


def test_build_runtime_env_sets_ray_noset_tpu_visible_chips():
    executor = RayDistributedExecutorV2.__new__(RayDistributedExecutorV2)
    base_runtime_env = {"env_vars": {"EXISTING": "yes"}}
    executor.parallel_config = MockParallelConfig()
    executor.parallel_config.ray_runtime_env = base_runtime_env

    with patch(
        "vllm.v1.executor.ray_executor_v2.current_platform",
        TpuPlatform,
    ):
        runtime_env = executor._build_runtime_env()

    assert runtime_env["env_vars"]["RAY_EXPERIMENTAL_NOSET_TPU_VISIBLE_CHIPS"] == "1"
    assert runtime_env["env_vars"]["EXISTING"] == "yes"
    assert base_runtime_env == {"env_vars": {"EXISTING": "yes"}}


def _ray_node(node_id: str, num_tpus: int | None) -> dict:
    resources = {} if num_tpus is None else {"TPU": float(num_tpus)}
    return {
        "NodeID": node_id,
        "NodeManagerAddress": f"{node_id}-address",
        "Resources": resources,
    }


@pytest.mark.parametrize(
    ("nodes", "local_chips", "error"),
    [
        pytest.param(
            [_ray_node("driver", 6)],
            4,
            "Ray reports 6 TPU devices on node driver-address.*"
            'ray start --resources.*"TPU": 4',
            id="driver_node_over_reports",
        ),
        pytest.param(
            [_ray_node("remote", 8), _ray_node("driver", 4)],
            4,
            None,
            id="remote_host_holds_more_devices",
        ),
        pytest.param(
            [_ray_node("driver", 2)],
            4,
            None,
            id="ray_started_with_fewer_devices",
        ),
        pytest.param(
            [_ray_node("driver", None), _ray_node("remote", 8)],
            4,
            None,
            id="driver_node_has_no_tpu_resource",
        ),
        pytest.param(
            [_ray_node("driver", 6)],
            0,
            None,
            id="no_local_tpu_devices_found",
        ),
    ],
)
def test_validate_driver_ray_tpu_device_count(nodes, local_chips, error):
    module = "vllm_torchtpu.executors.ray_distributed_executor_v2"
    with (
        patch(f"{module}.ray") as mock_ray,
        patch(f"{module}.get_num_chips", return_value=local_chips),
    ):
        mock_ray.nodes.return_value = nodes
        mock_ray.get_runtime_context.return_value.get_node_id.return_value = "driver"
        if error is None:
            _validate_driver_ray_tpu_device_count("TPU")
        else:
            with pytest.raises(ValueError, match=error):
                _validate_driver_ray_tpu_device_count("TPU")


def _node(
    node_id: str,
    ip: str,
    chips: int | None = 8,
    slice_name: str | None = None,
    worker_id: str | None = None,
    *,
    tpu_topology: str | None = None,
    accelerator_type: str | None = None,
    alive: bool = True,
) -> dict:
    labels = {
        k: v
        for k, v in (
            ("ray.io/tpu-slice-name", slice_name),
            ("ray.io/tpu-worker-id", worker_id),
            ("ray.io/tpu-topology", tpu_topology),
            ("ray.io/accelerator-type", accelerator_type),
        )
        if v is not None
    }
    node: dict = {
        "NodeID": node_id,
        "NodeManagerAddress": ip,
        "Resources": {} if chips is None else {"TPU": float(chips)},
        "Alive": alive,
    }
    if labels:
        node["Labels"] = labels
    return node


def _clear_tpu_env(monkeypatch) -> None:
    for key in (
        "TORCH_TPU_DP_SIZE",
        "TORCH_TPU_DP_MASTER_PORT",
        "TORCH_TPU_BASE_PORT",
        "TORCH_TPU_SLICEBUILDER_ADDRESSES",
        "TORCH_TPU_XPROF_SESSION_ID",
        "TORCH_TPU_TOPOLOGY",
        "VLLM_RAY_BUNDLE_INDICES",
        "LWS_LEADER_ADDRESS",
        "LWS_WORKER_INDEX",
    ):
        monkeypatch.delenv(key, raising=False)


def _setup_mock_ray_common(
    monkeypatch,
    *,
    nodes: list[dict],
    current_node_id: str = "cpu_head",
    current_ip: str = "10.0.0.1",
    topology: str | None = "2,2,2,2",
) -> MagicMock:
    mock_ray, mock_platform = MagicMock(), MagicMock()
    mock_ray.is_initialized.return_value = True
    mock_ray.nodes.return_value = nodes
    mock_ray.get_runtime_context.return_value.get_node_id.return_value = current_node_id
    mock_platform.ray_device_key = "TPU"
    mock_platform.device_name = "tpu"
    monkeypatch.setattr(rde2, "ray", mock_ray)
    monkeypatch.setattr(rde2, "current_platform", mock_platform)
    monkeypatch.setattr(rde2, "get_ip", lambda: current_ip)
    monkeypatch.setattr(rde2, "_wait_until_pg_ready", lambda _pg: None)
    monkeypatch.setattr(rde2, "get_num_chips", lambda: 0)
    monkeypatch.setattr(rde2, "get_driver_env_vars", lambda **_kw: {})
    monkeypatch.setattr(rde2, "get_open_port", lambda: 9000)
    if topology is not None:
        monkeypatch.setattr(
            rde2, "get_tpu_multihost_topology", lambda _ws, **_kw: topology
        )
    monkeypatch.setattr(rde2, "MessageQueue", MagicMock())
    return mock_ray


def _make_executor(
    *,
    world_size: int,
    tp_size: int,
    pp_size: int = 1,
    dp_size: int = 1,
    dp_index: int = 0,
    dp_master_ip: str = "127.0.0.1",
    placement_group: object = None,
) -> RayDistributedExecutorV2:
    cfg = MockVllmConfig()
    pc = cfg.parallel_config
    pc.world_size, pc.tensor_parallel_size = world_size, tp_size
    pc.pipeline_parallel_size, pc.prefill_context_parallel_size = pp_size, 1
    pc.data_parallel_size, pc.data_parallel_rank, pc.data_parallel_index = (
        dp_size,
        dp_index,
        dp_index,
    )
    pc.data_parallel_master_ip = dp_master_ip
    pc.local_world_size, pc.placement_group = world_size, placement_group
    executor = RayDistributedExecutorV2.__new__(RayDistributedExecutorV2)
    executor.vllm_config, executor.parallel_config = cfg, pc
    executor.world_size = world_size
    return executor


def _run_init_executor_mocked(
    monkeypatch,
    *,
    executor: RayDistributedExecutorV2,
    nodes: list[dict],
    bundles: list[tuple[int, str, str]],
    worker_tpu_ids: list[tuple[str, list[int]]],
    current_node_id: str = "cpu_head",
    current_ip: str = "10.0.0.1",
    topology: str | None = "2,2,2,2",
    probe_results: list[tuple[int | None, str | None]] | None = None,
) -> list[MagicMock]:
    mock_ray = _setup_mock_ray_common(
        monkeypatch,
        nodes=nodes,
        current_node_id=current_node_id,
        current_ip=current_ip,
        topology=topology,
    )
    monkeypatch.setattr(rde2, "get_bundles_sorted_by_node", lambda _pg: bundles)
    world_size = executor.world_size
    actors = [MagicMock() for _ in range(world_size)]
    actor_remote, probe_remote = MagicMock(), MagicMock()
    actor_remote.options.return_value.remote.side_effect = actors
    probe_remote.options.return_value.remote.side_effect = ["probe_ref"]
    mock_ray.remote.side_effect = lambda target: (
        probe_remote if getattr(target, "__name__", "") == "_probe" else actor_remote
    )
    effects: list[object] = [probe_results] if probe_results is not None else []
    effects.extend(
        [
            worker_tpu_ids,
            f"tcp://{current_ip}:9000",
            [None] * world_size,
            [{"status": "READY", "handle": f"h_{i}"} for i in range(world_size)],
        ]
    )
    mock_ray.get.side_effect = effects
    try:
        executor._init_executor()
    finally:
        executor.ray_worker_handles = []
    return actors


@pytest.mark.parametrize(
    ("cluster_kind", "bundles", "worker_tpu_ids", "expected_hosts", "expected_ranks"),
    [
        pytest.param(
            "het",
            [(0, "n_small", "10.0.0.50")],
            [("n_small", [i]) for i in range(8)],
            ["10.0.0.50"],
            ["0"] * 8,
            id="heterogeneous_2x2x1",
        ),
        pytest.param(
            "het",
            [(0, "n_big_0", "10.0.0.99"), (1, "n_big_1", "10.0.0.10")],
            [("n_big_0", [i]) for i in range(8)] + [("n_big_1", [i]) for i in range(8)],
            ["10.0.0.99", "10.0.0.10"],
            ["0"] * 8 + ["1"] * 8,
            id="heterogeneous_2x2x2",
        ),
        pytest.param(
            "hom",
            [(0, "s1_w0", "10.0.0.88"), (1, "s1_w1", "10.0.0.22")],
            [("s1_w0", [i]) for i in range(8)] + [("s1_w1", [i]) for i in range(8)],
            ["10.0.0.88", "10.0.0.22"],
            ["0"] * 8 + ["1"] * 8,
            id="homogeneous_slice_1",
        ),
    ],
)
def test_multislice_isolates_heterogeneous_and_homogeneous_slices(
    monkeypatch, cluster_kind, bundles, worker_tpu_ids, expected_hosts, expected_ranks
):
    _clear_tpu_env(monkeypatch)
    if cluster_kind == "het":
        nodes = [
            _node("n_small", "10.0.0.50", 8, "slice-2x2x1", "0"),
            _node("n_big_1", "10.0.0.10", 8, "slice-2x2x2", "1"),
            _node("n_big_0", "10.0.0.99", 8, "slice-2x2x2", "0"),
        ]
    else:
        nodes = [
            _node("s0_w1", "10.0.1.10", 8, "slice-0", "1"),
            _node("s0_w0", "10.0.1.99", 8, "slice-0", "0"),
            _node("s1_w1", "10.0.0.22", 8, "slice-1", "1"),
            _node("s1_w0", "10.0.0.88", 8, "slice-1", "0"),
        ]
    ws = len(worker_tpu_ids)
    actors = _run_init_executor_mocked(
        monkeypatch,
        executor=_make_executor(world_size=ws, tp_size=ws, placement_group=MagicMock()),
        nodes=nodes,
        bundles=bundles,
        worker_tpu_ids=worker_tpu_ids,
        topology="2,2,1,2" if ws == 8 else "2,2,2,2",
    )
    expected_sb = ",".join(f"{h}:{8070 + c}" for h in expected_hosts for c in range(8))
    for rank, actor in enumerate(actors):
        env = actor.initialize_worker.remote.call_args[0][1]
        assert env["TORCH_TPU_SLICEBUILDER_ADDRESSES"] == expected_sb
        assert env["MASTER_ADDR"] == expected_hosts[0]
        assert env["NNODES"] == str(len(expected_hosts))
        assert env["TPU_NUM_HOSTS"] == str(len(expected_hosts))
        assert env["NODE_RANK"] == expected_ranks[rank]


@pytest.mark.parametrize(
    ("bundle_indices", "worker_nodes", "bundle_order", "node_ranks", "local_readers"),
    [
        pytest.param(
            None,
            ["n3", "n3", "n1", "n1", "n2", "n2", "n0", "n0"],
            [6, 7, 4, 5, 0, 1, 2, 3],
            ["0", "0", "1", "1", "2", "2", "3", "3"],
            [4, 5],
            id="slice_host_order",
        ),
        pytest.param(
            "2,3,0,1,6,7,4,5",
            ["n0", "n0", "n2", "n2", "n3", "n3", "n1", "n1"],
            [2, 3, 0, 1, 6, 7, 4, 5],
            ["3", "3", "2", "2", "0", "0", "1", "1"],
            [2, 3],
            id="explicit_bundle_indices",
        ),
    ],
)
def test_multislice_worker_ranks_follow_slice_hosts_or_explicit_indices(
    monkeypatch, bundle_indices, worker_nodes, bundle_order, node_ranks, local_readers
):
    # Slice "a" has four hosts whose worker-ID order (n3, n1, n2, n0) matches
    # neither node-ID order nor IP order. The driver is on host 2, so
    # get_bundles_sorted_by_node lists hosts 2, 3, 1, 0. Slice "b" reuses the
    # same worker IDs, so a layout resolved without a target slice mixes both.
    _clear_tpu_env(monkeypatch)
    if bundle_indices is not None:
        monkeypatch.setenv("VLLM_RAY_BUNDLE_INDICES", bundle_indices)
    nodes = [
        _node("n3", "10.0.0.30", 2, "slice-a", "0"),
        _node("n1", "10.0.0.40", 2, "slice-a", "1"),
        _node("n2", "10.0.0.10", 2, "slice-a", "2"),
        _node("n0", "10.0.0.20", 2, "slice-a", "3"),
        *(_node(f"b{i}", f"10.0.1.{i}", 2, "slice-b", str(i)) for i in range(4)),
    ]
    bundles = [
        (0, "n2", "10.0.0.10"),
        (1, "n2", "10.0.0.10"),
        (2, "n0", "10.0.0.20"),
        (3, "n0", "10.0.0.20"),
        (4, "n1", "10.0.0.40"),
        (5, "n1", "10.0.0.40"),
        (6, "n3", "10.0.0.30"),
        (7, "n3", "10.0.0.30"),
    ]
    strategy = MagicMock()
    monkeypatch.setattr(rde2, "PlacementGroupSchedulingStrategy", strategy)
    actors = _run_init_executor_mocked(
        monkeypatch,
        executor=_make_executor(world_size=8, tp_size=8, placement_group=MagicMock()),
        nodes=nodes,
        bundles=bundles,
        worker_tpu_ids=[(node_id, [i % 2]) for i, node_id in enumerate(worker_nodes)],
        current_node_id="n2",
        current_ip="10.0.0.10",
    )

    assert [
        call.kwargs["placement_group_bundle_index"] for call in strategy.call_args_list
    ] == bundle_order
    assert rde2.MessageQueue.call_args.kwargs["local_reader_ranks"] == local_readers
    # Only rank 0 reserves the TCPStore, on whichever host its bundle is on.
    tcpstore_calls = [a.create_dist_init_method.remote.call_count for a in actors]
    assert tcpstore_calls == [1, 0, 0, 0, 0, 0, 0, 0]
    slice_a_hosts = ["10.0.0.30", "10.0.0.40", "10.0.0.10", "10.0.0.20"]
    expected_sb = ",".join(f"{h}:{8070 + c}" for h in slice_a_hosts for c in range(2))
    for actor, node_rank in zip(actors, node_ranks, strict=True):
        env = actor.initialize_worker.remote.call_args[0][1]
        assert env["TORCH_TPU_SLICEBUILDER_ADDRESSES"] == expected_sb
        assert env["MASTER_ADDR"] == "10.0.0.30"
        assert env["NNODES"] == "4"
        assert env["NODE_RANK"] == node_rank


@pytest.mark.parametrize(
    (
        "driver_env",
        "ws",
        "hosts",
        "chips",
        "label_topo",
        "accel_type",
        "driver_id",
        "dev_name",
        "expected",
    ),
    [
        ("2,2,1,2", 16, 2, 8, "2x2x2", "TPU-V7X", "s0", None, "2,2,2,2"),
        ("9,9,9,9", 8, 1, 8, "2x4", "TPU-V6E", "s0", None, "2,4,1"),
        ("9,9,9,9", 8, 1, 8, "2x4", "TPU-V5LITEPOD", "s0", None, "2,4,1"),
        ("9,9,9,9", 8, 1, 8, "2x2x1", "TPU-V7X", "s0", None, "2,2,1,2"),
        ("9,9,9,9", 4, 1, 4, "2x2x1", "TPU-V5P", "s0", None, "9,9,9,9"),
        ("9,9,9,9", 8, 2, 4, "2x2x2", "TPU-V5P", "s0", None, "2,2,2,2"),
        ("2,2,2", 8, 2, 4, "2x2x2", "TPU-V5P", "s1_0", None, "2,2,2"),
        ("9,9,9,9", 32, 4, 8, "2x2x8", "TPU-V7X", "s0", None, "9,9,9,9"),
        (None, 4, 1, 8, "2x4", "TPU-V6E", "s0", "TPU v7", "2,2,1"),
        ("9,9,9,9", 16, 2, 8, "2x2x2", None, "s0", None, "9,9,9,9"),
        ("9,9,9,9", 8, 1, 8, None, "TPU-V7X", "s0", None, "9,9,9,9"),
    ],
    ids=[
        "2x2x2_v7x_off_slice_overrides_driver",
        "2x4_v6e_full_slice",
        "2x4_v5e_full_slice",
        "2x2x1_v7x_full_slice",
        "v5p_2x2x1_4chip_falls_back",
        "v5p_2x2x2_off_slice_full_slice",
        "v5p_2x2x2_on_slice_preserves_driver_env",
        "2x2x8_unmatched_falls_back",
        "2x4_v6e_partial_slice_falls_back",
        "missing_accel_type_falls_back",
        "fallback_without_label",
    ],
)
def test_multislice_topology_from_slice_labels(
    monkeypatch,
    driver_env,
    ws,
    hosts,
    chips,
    label_topo,
    accel_type,
    driver_id,
    dev_name,
    expected,
):
    _clear_tpu_env(monkeypatch)
    if driver_env is not None:
        monkeypatch.setenv("TORCH_TPU_TOPOLOGY", driver_env)
    if dev_name is not None:
        monkeypatch.setattr(TpuPlatform, "get_device_name", lambda: dev_name)
    nodes = [
        _node(
            "s0",
            "10.0.0.10",
            8,
            "slice-0",
            "0",
            tpu_topology="2x2x1",
            accelerator_type="TPU-V7X",
        )
    ] + [
        _node(
            f"s1_{i}",
            f"10.0.0.{20 + i}",
            chips,
            "slice-1",
            str(i),
            tpu_topology=label_topo,
            accelerator_type=accel_type,
        )
        for i in range(hosts)
    ]
    bundles = [(i, f"s1_{i}", f"10.0.0.{20 + i}") for i in range(hosts)]
    actors = _run_init_executor_mocked(
        monkeypatch,
        executor=_make_executor(world_size=ws, tp_size=ws, placement_group=MagicMock()),
        nodes=nodes,
        bundles=bundles,
        worker_tpu_ids=[(f"s1_{idx // chips}", [idx % chips]) for idx in range(ws)],
        current_node_id=driver_id,
        current_ip="10.0.0.10" if driver_id == "s0" else "10.0.0.20",
        topology=None,
    )
    assert actors
    for a in actors:
        assert (
            a.initialize_worker.remote.call_args[0][1]["TORCH_TPU_TOPOLOGY"] == expected
        )


@pytest.mark.parametrize(
    ("driver_id", "driver_ip", "expect_warning"),
    [
        ("cpu_head", "10.0.0.10", True),
        ("s1_0", "10.0.0.20", False),
    ],
    ids=["off_slice_fallback", "on_slice_fallback"],
)
def test_multislice_warns_on_off_slice_topology_fallback(
    monkeypatch, driver_id, driver_ip, expect_warning
):
    _clear_tpu_env(monkeypatch)
    monkeypatch.setattr(TpuPlatform, "get_device_name", lambda: "")
    nodes = [
        _node("cpu_head", "10.0.0.10", None),
        _node(
            "s1_0",
            "10.0.0.20",
            8,
            "slice-1",
            "0",
            tpu_topology="2x8",
            accelerator_type="TPU-V6E",
        ),
        _node(
            "s1_1",
            "10.0.0.21",
            8,
            "slice-1",
            "1",
            tpu_topology="2x8",
            accelerator_type="TPU-V6E",
        ),
    ]
    worker_ids = [("s1_0", [c]) for c in range(8)] + [("s1_1", [c]) for c in range(8)]
    with patch.object(rde2.logger, "warning") as mock_warn:
        actors = _run_init_executor_mocked(
            monkeypatch,
            executor=_make_executor(
                world_size=16, tp_size=16, placement_group=MagicMock()
            ),
            nodes=nodes,
            bundles=[(0, "s1_0", "10.0.0.20"), (1, "s1_1", "10.0.0.21")],
            worker_tpu_ids=worker_ids,
            current_node_id=driver_id,
            current_ip=driver_ip,
            topology=None,
        )
    for actor in actors:
        assert (
            actor.initialize_worker.remote.call_args[0][1]["TORCH_TPU_TOPOLOGY"]
            == "4,4,1"
        )
    formatted = [c.args[0] % c.args[1:] for c in mock_warn.call_args_list]
    assert len(formatted) == int(expect_warning)
    assert all(
        "Off-slice driver" in msg and "'slice-1'" in msg and "4,4,1" in msg
        for msg in formatted
    )


@pytest.mark.parametrize(
    (
        "slice_name",
        "ws",
        "hosts",
        "chips",
        "label_topo",
        "accel_types",
        "driver_id",
        "driver_device",
        "expected",
    ),
    [
        (
            "slice-1",
            4,
            1,
            8,
            "2x4",
            ["TPU-V6E"],
            "cpu_head",
            RuntimeError("no local TPU"),
            "2,2,1",
        ),
        (
            "slice-1",
            4,
            1,
            8,
            "2x4",
            ["TPU-V5LITEPOD"],
            "cpu_head",
            "",
            "2,2,1",
        ),
        (
            "slice-1",
            8,
            1,
            8,
            None,
            ["TPU-V5LITEPOD"],
            "s0",
            "TPU v7",
            "2,4,1",
        ),
        (
            "slice-1",
            8,
            1,
            8,
            None,
            ["TPU-V7X"],
            "cpu_head",
            "",
            "2,2,1,2",
        ),
        (
            "slice-1",
            8,
            2,
            4,
            None,
            ["TPU-V5P", "TPU-V5P"],
            "s0",
            "TPU v7",
            "2,2,2,2",
        ),
        (
            "slice-1",
            8,
            2,
            4,
            None,
            ["TPU-V4", "TPU-V4"],
            "s0",
            "TPU v6e",
            "2,2,2,2",
        ),
        (
            None,
            8,
            1,
            8,
            None,
            ["TPU-V7X"],
            "cpu_head",
            "",
            "2,2,1,2",
        ),
        (
            None,
            4,
            1,
            8,
            None,
            [None],
            "s1_0",
            "TPU v6e",
            "2,2,1",
        ),
        (
            None,
            16,
            2,
            8,
            None,
            ["TPU-V7X", "TPU-V6E"],
            "s1_0",
            "TPU v6e",
            "4,4,1",
        ),
    ],
    ids=[
        "v6e_partial_slice_cpu_driver",
        "v5e_partial_slice_cpu_driver",
        "v5e_missing_topo_v7x_driver",
        "v7x_missing_topo_cpu_driver",
        "v5p_missing_topo_v7x_driver",
        "v4_missing_topo_v6e_driver",
        "unlabeled_v7x_cpu_driver",
        "no_accel_label_uses_driver_device_name",
        "conflicting_accel_labels_falls_back_to_driver",
    ],
)
def test_multislice_topology_fallback_uses_slice_device_name(
    monkeypatch,
    slice_name,
    ws,
    hosts,
    chips,
    label_topo,
    accel_types,
    driver_id,
    driver_device,
    expected,
):
    _clear_tpu_env(monkeypatch)
    if isinstance(driver_device, Exception):
        monkeypatch.setattr(
            TpuPlatform,
            "get_device_name",
            lambda: (_ for _ in ()).throw(driver_device),
        )
    else:
        monkeypatch.setattr(TpuPlatform, "get_device_name", lambda: driver_device)
    nodes = [
        _node("cpu_head", "10.0.0.1", None),
        *(
            [
                _node(
                    "s0",
                    "10.0.0.10",
                    8,
                    "slice-0",
                    "0",
                    tpu_topology="2x2x1",
                    accelerator_type="TPU-V7X",
                )
            ]
            if slice_name is not None
            else []
        ),
        *[
            _node(
                f"s1_{i}",
                f"10.0.0.{20 + i}",
                chips,
                slice_name,
                str(i),
                tpu_topology=label_topo,
                accelerator_type=accel_types[i],
            )
            for i in range(hosts)
        ],
    ]
    bundles = [(i, f"s1_{i}", f"10.0.0.{20 + i}") for i in range(hosts)]
    driver_ip = {
        "cpu_head": "10.0.0.1",
        "s0": "10.0.0.10",
        "s1_0": "10.0.0.20",
    }[driver_id]
    actors = _run_init_executor_mocked(
        monkeypatch,
        executor=_make_executor(world_size=ws, tp_size=ws, placement_group=MagicMock()),
        nodes=nodes,
        bundles=bundles,
        worker_tpu_ids=[(f"s1_{idx // chips}", [idx % chips]) for idx in range(ws)],
        current_node_id=driver_id,
        current_ip=driver_ip,
        topology=None,
    )
    assert actors
    for a in actors:
        assert (
            a.initialize_worker.remote.call_args[0][1]["TORCH_TPU_TOPOLOGY"] == expected
        )


@pytest.mark.parametrize("dp_rank", [0, 1])
def test_multislice_dp2_tp8_on_slice0_ignores_slice1(monkeypatch, dp_rank):
    _clear_tpu_env(monkeypatch)
    nodes = [
        _node("s1_w1", "10.0.0.10", 8, "slice-1", "1"),
        _node("s1_w0", "10.0.0.99", 8, "slice-1", "0"),
        _node("s0_w1", "10.0.2.10", 8, "slice-0", "1"),
        _node("s0_w0", "10.0.2.99", 8, "slice-0", "0"),
    ]
    host_id, host_ip = (
        ("s0_w0", "10.0.2.99") if dp_rank == 0 else ("s0_w1", "10.0.2.10")
    )
    actors = _run_init_executor_mocked(
        monkeypatch,
        executor=_make_executor(
            world_size=8,
            tp_size=8,
            dp_size=2,
            dp_index=dp_rank,
            dp_master_ip="10.0.2.99",
            placement_group=MagicMock(),
        ),
        nodes=nodes,
        bundles=[(i, host_id, host_ip) for i in range(8)],
        worker_tpu_ids=[(host_id, [i]) for i in range(8)],
    )
    expected_sb = ",".join(
        f"{h}:{8070 + c}" for h in ("10.0.2.99", "10.0.2.10") for c in range(8)
    )
    for chip, actor in enumerate(actors):
        env = actor.initialize_worker.remote.call_args[0][1]
        assert env["TORCH_TPU_SLICEBUILDER_ADDRESSES"] == expected_sb
        assert env["TORCH_TPU_SLICE_WORLD_SIZE"] == "16"
        assert env["TORCH_TPU_SLICE_LOCAL_WORLD_SIZE"] == "8"
        assert env["TORCH_TPU_SLICE_RANK"] == str(dp_rank * 8 + chip)
        assert env["MASTER_ADDR"] == "10.0.2.99"
        assert env["TORCH_TPU_DP_MASTER_ADDR"] == "10.0.2.99"
        assert env["NNODES"] == "2"
        assert env["NODE_RANK"] == str(dp_rank)


@pytest.mark.parametrize(
    ("master_ip", "should_fail"),
    [("10.0.1.99", True), ("10.0.0.1", False)],
)
def test_multislice_dp_master_ip_slice_check(monkeypatch, master_ip, should_fail):
    _clear_tpu_env(monkeypatch)
    nodes = [
        _node("cpu_head", "10.0.0.1", None),
        _node("s0_w0", "10.0.1.99", 8, "slice-0", "0"),
        _node("s1_w0", "10.0.2.99", 8, "slice-1", "0"),
        _node("s1_w1", "10.0.2.10", 8, "slice-1", "1"),
    ]
    run_kw = dict(
        executor=_make_executor(
            world_size=8,
            tp_size=8,
            dp_size=2,
            dp_index=1,
            dp_master_ip=master_ip,
            placement_group=MagicMock(),
        ),
        nodes=nodes,
        bundles=[(i, "s1_w1", "10.0.2.10") for i in range(8)],
        worker_tpu_ids=[("s1_w1", [i]) for i in range(8)],
    )
    if should_fail:
        with pytest.raises(
            RuntimeError, match="all DP engines must run on the same TPU slice"
        ):
            _run_init_executor_mocked(monkeypatch, **run_kw)
        rde2.MessageQueue.assert_not_called()
        rde2.ray.remote.assert_not_called()
    else:
        actors = _run_init_executor_mocked(monkeypatch, **run_kw)
        assert actors[0].initialize_worker.remote.call_args[0][1]["MASTER_ADDR"] == (
            "10.0.2.99"
        )


@pytest.mark.parametrize(
    ("labeled", "pp_size", "dp_size", "dp_rank", "expected_specs"),
    [
        (True, 1, 1, 0, [{"TPU": 1.0, "node:10.0.1.1": 0.001}] + [{"TPU": 1.0}] * 7),
        (False, 1, 1, 0, [{"TPU": 1.0, "node:10.0.1.1": 0.001}] + [{"TPU": 1.0}] * 7),
        (True, 2, 1, 0, [{"TPU": 4, "node:10.0.1.1": 0.001}, {"TPU": 4}]),
        (False, 2, 1, 0, [{"TPU": 4, "node:10.0.1.1": 0.001}, {"TPU": 4}]),
        (True, 1, 2, 0, [{"TPU": 1.0, "node:10.0.1.1": 0.001}] * 4),
        (True, 1, 2, 1, [{"TPU": 1.0, "node:10.0.1.2": 0.001}] * 4),
        (True, 2, 2, 0, [{"TPU": 2}, {"TPU": 2}]),
    ],
    ids=[
        "dp1_pp1_labeled",
        "dp1_pp1_unlabeled",
        "dp1_pp2_labeled",
        "dp1_pp2_unlabeled",
        "dp2_pp1_rank0_labeled",
        "dp2_pp1_rank1_labeled",
        "dp2_pp2_labeled",
    ],
)
def test_multislice_standalone_pg_scoping(
    monkeypatch, labeled, pp_size, dp_size, dp_rank, expected_specs
):
    _clear_tpu_env(monkeypatch)
    s0 = "slice-0" if labeled else None
    nodes = [
        _node("s0_w0", "10.0.1.1", 4, s0, "0"),
        _node("s0_w1", "10.0.1.2", 4, s0, "1"),
    ]
    if labeled:
        nodes.extend(
            [
                _node("s1_w0", "10.0.2.1", 4, "slice-1", "0"),
                _node("s1_w1", "10.0.2.2", 4, "slice-1", "1"),
            ]
        )
    mock_ray = _setup_mock_ray_common(
        monkeypatch, nodes=nodes, current_node_id="s0_w0", current_ip="10.0.1.1"
    )
    world_size = 8 // dp_size
    _make_executor(
        world_size=world_size,
        tp_size=world_size // pp_size,
        pp_size=pp_size,
        dp_size=dp_size,
        dp_index=dp_rank,
    )._initialize_ray_cluster()
    if labeled:
        mock_ray.util.placement_group.assert_called_once_with(
            expected_specs,
            strategy="PACK",
            bundle_label_selector=[{"ray.io/tpu-slice-name": "slice-0"}]
            * len(expected_specs),
        )
    else:
        mock_ray.util.placement_group.assert_called_once_with(
            expected_specs, strategy="PACK"
        )


@pytest.mark.parametrize(
    ("second_node", "error_regex"),
    [
        (
            _node("n_b", "10.0.0.2", 8, "slice-1", "0"),
            r"spans multiple TPU slices.*bundle_label_selector",
        ),
        (_node("n_b", "10.0.0.2", 8), r"mixes labeled TPU slice.*unlabeled nodes"),
        (
            None,
            r"Placement group bundle node 'n_b' was not found in ray\.nodes\(\)\.",
        ),
    ],
    ids=["cross_slice", "mixed_labeled_unlabeled", "missing_bundle_node"],
)
def test_multislice_rejects_invalid_placement_group(
    monkeypatch, second_node, error_regex
):
    _clear_tpu_env(monkeypatch)
    nodes = [_node("n_a", "10.0.0.1", 8, "slice-0", "0")]
    if second_node is not None:
        nodes.append(second_node)
    with pytest.raises(RuntimeError, match=error_regex):
        _run_init_executor_mocked(
            monkeypatch,
            executor=_make_executor(
                world_size=16, tp_size=16, placement_group=MagicMock()
            ),
            nodes=nodes,
            bundles=[(0, "n_a", "10.0.0.1"), (1, "n_b", "10.0.0.2")],
            worker_tpu_ids=[("n_a", [i]) for i in range(8)]
            + [("n_b", [i]) for i in range(8)],
        )
    rde2.MessageQueue.assert_not_called()
    rde2.ray.remote.assert_not_called()


@pytest.mark.parametrize(
    ("slice_name", "num_hosts", "world_size", "dp_size", "expected_regex"),
    [
        (
            "tpu-2x2x2-0",
            2,
            8,
            1,
            r"Expected 8 chips \(world_size=8, dp_size=1\), but TPU slice "
            r"'tpu-2x2x2-0' reports 16 across 2 hosts;.*bundle_label_selector"
            r".*SlicePlacementGroup",
        ),
        (
            None,
            2,
            8,
            1,
            r"Expected 8 chips \(world_size=8, dp_size=1\), but the cluster "
            r"reports 16 across 2 hosts; label each slice with "
            r"'ray\.io/tpu-slice-name' to scope to one slice\.$",
        ),
        (
            None,
            1,
            2,
            2,
            r"Expected 4 chips \(world_size=2, dp_size=2\), but the cluster "
            r"reports 8 across 1 hosts\.$",
        ),
    ],
    ids=["named_slice", "unlabeled_multihost_cluster", "unlabeled_single_host_dp"],
)
def test_multislice_rejects_partial_slice_on_multihost(
    monkeypatch, slice_name, num_hosts, world_size, dp_size, expected_regex
):
    _clear_tpu_env(monkeypatch)
    monkeypatch.setenv("TORCH_TPU_TOPOLOGY", "2,2,2,2")
    topo = "2x2x2" if slice_name else None
    nodes = [
        _node(f"w{i}", f"10.0.0.{i + 1}", 8, slice_name, str(i), tpu_topology=topo)
        for i in range(num_hosts)
    ]
    with pytest.raises(ValueError, match=expected_regex):
        _run_init_executor_mocked(
            monkeypatch,
            executor=_make_executor(
                world_size=world_size,
                tp_size=world_size,
                dp_size=dp_size,
                placement_group=MagicMock(),
            ),
            nodes=nodes,
            bundles=[(i, "w0", "10.0.0.1") for i in range(world_size)],
            worker_tpu_ids=[("w0", [c]) for c in range(world_size)],
            topology=None,
        )
    rde2.MessageQueue.assert_not_called()
    rde2.ray.remote.assert_not_called()


@pytest.mark.parametrize(
    "external_pg",
    [False, True],
    ids=["standalone_pg_removed", "external_pg_preserved"],
)
def test_multislice_pg_cleanup_on_pre_spawn_validation_error(monkeypatch, external_pg):
    _clear_tpu_env(monkeypatch)
    nodes = [
        _node(
            "w0",
            "10.0.0.1",
            8,
            "tpu-2x2x2-0",
            "0",
            tpu_topology="2x2x2",
            accelerator_type="TPU-V7X",
        ),
        _node(
            "w1",
            "10.0.0.2",
            8,
            "tpu-2x2x2-0",
            "1",
            tpu_topology="2x2x2",
            accelerator_type="TPU-V7X",
        ),
    ]
    provided_pg = MagicMock(name="external_pg") if external_pg else None
    executor = _make_executor(world_size=8, tp_size=8, placement_group=provided_pg)
    with pytest.raises(ValueError, match="Expected 8 chips"):
        _run_init_executor_mocked(
            monkeypatch,
            executor=executor,
            nodes=nodes,
            bundles=[(i, "w0", "10.0.0.1") for i in range(8)],
            worker_tpu_ids=[("w0", [c]) for c in range(8)],
            current_node_id="w0",
            current_ip="10.0.0.1",
            topology=None,
        )
    if external_pg:
        rde2.ray.util.remove_placement_group.assert_not_called()
        assert executor.parallel_config.placement_group is provided_pg
    else:
        rde2.ray.util.remove_placement_group.assert_called_once_with(
            rde2.ray.util.placement_group.return_value
        )
        assert executor.parallel_config.placement_group is None


def test_multislice_pg_cleanup_error_preserves_validation_error(monkeypatch):
    _clear_tpu_env(monkeypatch)
    nodes = [
        _node(
            "w0",
            "10.0.0.1",
            8,
            "tpu-2x2x2-0",
            "0",
            tpu_topology="2x2x2",
            accelerator_type="TPU-V7X",
        ),
        _node(
            "w1",
            "10.0.0.2",
            8,
            "tpu-2x2x2-0",
            "1",
            tpu_topology="2x2x2",
            accelerator_type="TPU-V7X",
        ),
    ]
    mock_ray = _setup_mock_ray_common(
        monkeypatch,
        nodes=nodes,
        current_node_id="w0",
        current_ip="10.0.0.1",
        topology=None,
    )
    mock_ray.util.remove_placement_group.side_effect = RuntimeError("gcs unavailable")
    monkeypatch.setattr(
        rde2,
        "get_bundles_sorted_by_node",
        lambda _pg: [(i, "w0", "10.0.0.1") for i in range(8)],
    )
    executor = _make_executor(world_size=8, tp_size=8, placement_group=None)
    with (
        patch.object(rde2.logger, "warning") as mock_warn,
        pytest.raises(ValueError, match="Expected 8 chips"),
    ):
        executor._init_executor()
    mock_ray.util.remove_placement_group.assert_called_once_with(
        mock_ray.util.placement_group.return_value
    )
    assert executor.parallel_config.placement_group is None
    mock_warn.assert_called_once()
    assert mock_warn.call_args.kwargs.get("exc_info") is True


def test_multislice_pg_cleanup_when_bundle_host_left_slice_layout(monkeypatch):
    # w1 went down after its bundles were placed. Validation still passes on
    # the surviving single-host layout, so ordering is what rejects the stale
    # bundles, and the placement group this executor created must be removed.
    _clear_tpu_env(monkeypatch)
    nodes = [
        _node("w0", "10.0.0.1", 4, "slice-0", "0"),
        _node("w1", "10.0.0.2", 4, "slice-0", "1", alive=False),
    ]
    executor = _make_executor(world_size=4, tp_size=4, placement_group=None)
    with pytest.raises(RuntimeError, match=r"bundles are on \['10\.0\.0\.2'\]"):
        _run_init_executor_mocked(
            monkeypatch,
            executor=executor,
            nodes=nodes,
            bundles=[
                (0, "w0", "10.0.0.1"),
                (1, "w0", "10.0.0.1"),
                (2, "w1", "10.0.0.2"),
                (3, "w1", "10.0.0.2"),
            ],
            worker_tpu_ids=[],
            current_node_id="w0",
        )
    rde2.ray.util.remove_placement_group.assert_called_once_with(
        rde2.ray.util.placement_group.return_value
    )
    assert executor.parallel_config.placement_group is None
    rde2.MessageQueue.assert_not_called()
    rde2.ray.remote.assert_not_called()


@pytest.mark.parametrize(
    ("driver_id", "pp_size", "second_node", "exc_type", "error_regex"),
    [
        (
            "cpu_head",
            1,
            _node("s1_w0", "10.0.0.2", 8, "slice-1", "0"),
            RuntimeError,
            r"spans multiple TPU slices.*bundle_label_selector",
        ),
        (
            "cpu_head",
            1,
            _node("unlabeled", "10.0.0.2", 8),
            RuntimeError,
            r"mixes labeled TPU slice.*label all TPU nodes",
        ),
        (
            "cpu_head",
            2,
            _node("s1_w0", "10.0.0.2", 8, "slice-1", "0"),
            RuntimeError,
            r"spans multiple TPU slices.*bundle_label_selector",
        ),
        (
            "s0_w0",
            1,
            _node("s1_w0", "10.0.0.2", 8, "slice-1", "0"),
            ValueError,
            r"within TPU slice 'slice-0'; all DP ranks must fit within one TPU slice",
        ),
    ],
    ids=[
        "cpu_head_multi_slice",
        "cpu_head_mixed_labeled",
        "cpu_head_pp_dp_multi_slice",
        "single_slice_dp_cross_slice_capacity",
    ],
)
def test_multislice_standalone_dp_rejections(
    monkeypatch, driver_id, pp_size, second_node, exc_type, error_regex
):
    _clear_tpu_env(monkeypatch)
    nodes = [
        _node("cpu_head", "10.0.0.99", None),
        _node("s0_w0", "10.0.0.1", 8, "slice-0", "0"),
        second_node,
    ]
    mock_ray = _setup_mock_ray_common(
        monkeypatch,
        nodes=nodes,
        current_node_id=driver_id,
        current_ip="10.0.0.99" if driver_id == "cpu_head" else "10.0.0.1",
    )
    with pytest.raises(exc_type, match=error_regex):
        _make_executor(
            world_size=8, tp_size=8 // pp_size, pp_size=pp_size, dp_size=2, dp_index=1
        )._initialize_ray_cluster()
    mock_ray.util.placement_group.assert_not_called()


def test_unlabeled_lws_orders_hosts_by_worker_index(monkeypatch):
    _clear_tpu_env(monkeypatch)
    monkeypatch.setenv(
        "LWS_LEADER_ADDRESS", "vllm-lws-0.vllm-lws.default.svc.cluster.local"
    )
    monkeypatch.setenv("LWS_WORKER_INDEX", "0")
    n_0, n_1 = "0" * 56, "1" * 56
    nodes = [
        {"NodeID": n_1, "NodeManagerAddress": "10.0.0.10", "Resources": {"TPU": 4.0}},
        {"NodeID": n_0, "NodeManagerAddress": "10.0.0.99", "Resources": {"TPU": 4.0}},
    ]
    actors = _run_init_executor_mocked(
        monkeypatch,
        executor=_make_executor(world_size=8, tp_size=8, placement_group=MagicMock()),
        nodes=nodes,
        bundles=[(0, n_0, "10.0.0.99"), (1, n_1, "10.0.0.10")],
        worker_tpu_ids=[(n_0, [i]) for i in range(4)] + [(n_1, [i]) for i in range(4)],
        current_node_id=n_0,
        current_ip="10.0.0.99",
        topology="2,4,1",
        probe_results=[(1, "10.0.0.10")],
    )
    expected_sb = ",".join(
        f"{h}:{8070 + c}" for h in ("10.0.0.99", "10.0.0.10") for c in range(4)
    )
    for actor in actors:
        env = actor.initialize_worker.remote.call_args[0][1]
        assert env["TORCH_TPU_SLICEBUILDER_ADDRESSES"] == expected_sb
        assert env["MASTER_ADDR"] == "10.0.0.99"


def test_resolve_slice_host_layout_isolates_cache_per_slice(monkeypatch):
    _clear_tpu_env(monkeypatch)
    s0 = _node(
        "s0",
        "10.0.1.1",
        8,
        "slice-0",
        "0",
        tpu_topology="2x2x1",
        accelerator_type="TPU-V7X",
    )
    s1_w0 = _node(
        "s1_0",
        "10.0.2.1",
        8,
        "slice-1",
        "0",
        tpu_topology="2x2x2",
        accelerator_type="TPU-V7X",
    )
    s1_w1 = _node(
        "s1_1",
        "10.0.2.2",
        8,
        "slice-1",
        "1",
        tpu_topology="2x2x2",
        accelerator_type="TPU-V7X",
    )
    mock_ray = _setup_mock_ray_common(monkeypatch, nodes=[s0])
    executor = _make_executor(world_size=8, tp_size=8)

    unscoped = executor._resolve_slice_host_layout("TPU")
    assert unscoped.host_order == ["10.0.1.1"]
    assert unscoped.topology is None

    mock_ray.nodes.return_value = [s0, s1_w1, s1_w0]
    s0_layout = executor._resolve_slice_host_layout("TPU", target_slice_name="slice-0")
    s1_layout = executor._resolve_slice_host_layout("TPU", target_slice_name="slice-1")
    assert (s0_layout.host_order, s0_layout.topology) == (["10.0.1.1"], "2,2,1,2")
    assert (s1_layout.host_order, s1_layout.topology) == (
        ["10.0.2.1", "10.0.2.2"],
        "2,2,2,2",
    )

    mock_ray.nodes.return_value = []
    assert (
        executor._resolve_slice_host_layout("TPU", target_slice_name="slice-0")
        == s0_layout
    )
    assert (
        executor._resolve_slice_host_layout("TPU", target_slice_name="slice-1")
        == s1_layout
    )


@pytest.mark.parametrize(
    ("extra_nodes", "ws", "bundles", "expected_hosts", "expected_topo"),
    [
        (
            [
                _node(
                    "s0_1",
                    "10.0.0.2",
                    8,
                    "slice-0",
                    "1",
                    tpu_topology="2x2x2",
                    accelerator_type="TPU-V7X",
                    alive=False,
                ),
            ],
            8,
            [(0, "s0_0", "10.0.0.1")],
            ["10.0.0.1"],
            "9,9,9,9",
        ),
        (
            [
                _node(
                    "s0_1",
                    "10.0.0.2",
                    None,
                    "slice-0",
                    "1",
                    tpu_topology="2x2x2",
                    accelerator_type="TPU-V7X",
                    alive=True,
                ),
            ],
            8,
            [(0, "s0_0", "10.0.0.1")],
            ["10.0.0.1"],
            "9,9,9,9",
        ),
        (
            [],
            8,
            [(0, "s0_0", "10.0.0.1")],
            ["10.0.0.1"],
            "9,9,9,9",
        ),
        (
            [
                _node(
                    "s0_1_old",
                    "10.0.0.99",
                    8,
                    "slice-0",
                    "1",
                    tpu_topology="2x2x2",
                    accelerator_type="TPU-V7X",
                    alive=False,
                ),
                _node(
                    "s0_1_new",
                    "10.0.0.2",
                    8,
                    "slice-0",
                    "1",
                    tpu_topology="2x2x2",
                    accelerator_type="TPU-V7X",
                    alive=True,
                ),
            ],
            16,
            [(0, "s0_0", "10.0.0.1"), (1, "s0_1_new", "10.0.0.2")],
            ["10.0.0.1", "10.0.0.2"],
            "2,2,2,2",
        ),
    ],
    ids=["dead_host", "drained_host", "unregistered_host", "restarted_host"],
)
def test_multislice_host_lifecycle_topology(
    monkeypatch, extra_nodes, ws, bundles, expected_hosts, expected_topo
):
    _clear_tpu_env(monkeypatch)
    monkeypatch.setenv("TORCH_TPU_TOPOLOGY", "9,9,9,9")
    nodes = [
        _node("s1_alive", "10.0.0.99", 8, "slice-1", "0", alive=True),
        _node("s1_dead", "10.0.0.98", 8, "slice-1", "1", alive=False),
        _node(
            "s0_0",
            "10.0.0.1",
            8,
            "slice-0",
            "0",
            tpu_topology="2x2x2",
            accelerator_type="TPU-V7X",
        ),
        *extra_nodes,
    ]
    worker_tpu_ids = [(node_id, [c]) for _, node_id, _ in bundles for c in range(8)]
    actors = _run_init_executor_mocked(
        monkeypatch,
        executor=_make_executor(world_size=ws, tp_size=ws, placement_group=MagicMock()),
        nodes=nodes,
        bundles=bundles,
        worker_tpu_ids=worker_tpu_ids,
        topology=None,
    )
    assert actors
    expected_sb = ",".join(f"{h}:{8070 + c}" for h in expected_hosts for c in range(8))
    for a in actors:
        env = a.initialize_worker.remote.call_args[0][1]
        assert env["NNODES"] == str(len(expected_hosts))
        assert env["MASTER_ADDR"] == expected_hosts[0]
        assert env["TORCH_TPU_SLICEBUILDER_ADDRESSES"] == expected_sb
        assert env["TORCH_TPU_TOPOLOGY"] == expected_topo


def test_resolve_slice_host_layout_empty_hosts_fails_without_caching(monkeypatch):
    _clear_tpu_env(monkeypatch)
    mock_ray = _setup_mock_ray_common(
        monkeypatch, nodes=[_node("cpu_head", "10.0.0.99", None)]
    )
    executor = _make_executor(world_size=4, tp_size=4)
    with pytest.raises(
        RuntimeError,
        match=r"No alive Ray nodes with 'TPU' resources found in the cluster\.",
    ):
        executor._resolve_slice_host_layout("TPU")

    mock_ray.nodes.return_value = [
        _node("u0", "10.0.0.1", 4),
        _node("s0_drained", "10.0.0.3", None, "slice-0"),
    ]
    assert executor._resolve_slice_host_layout("TPU").host_order == ["10.0.0.1"]
    with pytest.raises(
        RuntimeError,
        match=(
            r"No alive Ray nodes with 'TPU' resources found in TPU slice 'slice-0'\."
        ),
    ):
        executor._resolve_slice_host_layout("TPU", target_slice_name="slice-0")


@pytest.mark.parametrize("use_existing_pg", [False, True])
def test_initialize_ray_cluster_applies_tpu_num_chips_override(
    monkeypatch, use_existing_pg
):
    """Ray DP engine-core actors bypass run_engine_core and configure here."""
    from vllm_torchtpu import tpu_info

    monkeypatch.setattr(tpu_info, "_accel_device_files", lambda: [])
    monkeypatch.setattr(tpu_info, "count_vfio_tpu_chips", lambda: 4)
    tpu_info.reset_num_chips_override()

    cfg = MockVllmConfig()
    cfg.additional_config = {tpu_info.TPU_NUM_CHIPS_KEY: 6}
    cfg.parallel_config.world_size = 2
    cfg.parallel_config.pipeline_parallel_size = 1
    if use_existing_pg:
        cfg.parallel_config.placement_group = MagicMock()

    mock_pg = MagicMock()
    mock_pg.bundle_specs = [{"TPU": 1.0}] * 2

    executor = RayDistributedExecutorV2.__new__(RayDistributedExecutorV2)
    executor.vllm_config = cfg
    executor.parallel_config = cfg.parallel_config

    with (
        patch.object(rde2, "ray") as mock_ray,
        patch.object(rde2, "current_platform") as mock_platform,
        patch.object(rde2, "_wait_until_pg_ready"),
    ):
        mock_platform.ray_device_key = "TPU"
        mock_platform.device_name = "tpu"
        mock_ray.is_initialized.return_value = True
        mock_ray.nodes.return_value = [_ray_node("driver", 6)]
        mock_ray.get_runtime_context.return_value.get_node_id.return_value = "driver"
        mock_ray.util.placement_group.return_value = mock_pg

        executor._initialize_ray_cluster()

    assert tpu_info.get_num_chips() == 6
