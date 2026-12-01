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

import asyncio
import copy
import os
from collections import defaultdict
from concurrent.futures import Future
from typing import TYPE_CHECKING, Union, cast

import ray
import vllm.envs as envs
from ray.actor import ActorHandle
from ray.util.placement_group import PlacementGroup
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy
from vllm.platforms import current_platform
from vllm.ray.ray_env import get_env_vars_to_copy
from vllm.sequence import IntermediateTensors
from vllm.utils.network_utils import get_distributed_init_method, get_ip, get_open_port
from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
from vllm.v1.executor.ray_executor import (
    RayDistributedExecutor as RayDistributedExecutorV1,
)
from vllm.v1.executor.ray_executor import RayWorkerMetaData
from vllm.v1.executor.ray_utils import WORKER_SPECIFIC_ENV_VARS, _wait_until_pg_ready
from vllm.v1.executor.ray_utils import RayWorkerWrapper as RayWorkerWrapperV1
from vllm.v1.outputs import ModelRunnerOutput

from vllm_torchtpu import envs as tpu_envs
from vllm_torchtpu.distributed.utils import set_node_kv_ip_port
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.platforms.tpu_platform import get_tpu_multihost_topology
from vllm_torchtpu.runner.tpu_runner import AsyncTPUModelRunnerOutput

if TYPE_CHECKING:
    from ray.dag.compiled_dag_node import CompiledDAG

logger = init_logger(__name__)


class AsyncResultFuture(Future):
    def __init__(self, result_ids_ref, workers, aggregator=None):
        super().__init__()
        self.result_ids_ref = result_ids_ref
        self.workers = workers
        self.aggregator = aggregator

    def result(self, timeout=None):
        result_ids = ray.get(self.result_ids_ref, timeout=timeout)
        ret_refs = []
        for result_id, worker in zip(result_ids, self.workers):
            ret_refs.append(
                worker.execute_method.remote("get_execute_model_output", result_id)
            )
        if self.aggregator is not None:
            outputs = ray.get(ret_refs, timeout=timeout)
            return self.aggregator.aggregate(outputs, output_rank=0)
        else:
            return ray.get(ret_refs[0], timeout=timeout)


class RayDistributedExecutor(RayDistributedExecutorV1):
    """Ray-based distributed executor for TPU.

    The implementation is similar to vllm/executor/ray_distributed_executor.py
    with these major differences:

    1. self._init_executor():
       VLLM_USE_RAY_SPMD_WORKER=1, in which the driver worker is the same as
       other workers.
    2. self._initialize_ray_cluster():
       This sets placement_group_specs for TPU.
       In vLLM one GPU maps to one placement group.
       While here one TPU node with all chips maps to one placement group.
    3. self._init_workers_ray():
       This set TPU resources when create each worker.
       And we omit the driver worker related logic.
    """

    @classmethod
    def supports_async_scheduling(cls) -> bool:
        """
        Whether the executor supports async scheduling.
        """
        return True

    def _init_executor(self) -> None:
        self.forward_dag: CompiledDAG | None = None

        os.environ["VLLM_USE_RAY_COMPILED_DAG_CHANNEL_TYPE"] = "shm"

        # Currently, this requires USE_RAY_SPMD_WORKER=True.
        self.use_ray_compiled_dag = True
        # If it is true, then we do not distinguish between the
        # "driver worker" vs other workers. Also, the rank 0 worker will
        # be executed in a remote Ray worker. Currently this requires
        # USE_RAY_COMPILED_DAG=True.
        self.use_ray_spmd_worker = True

        assert self.uses_ray
        self._initialize_ray_cluster()
        # _initialize_ray_cluster() sets the placement group.
        placement_group = cast(PlacementGroup, self.parallel_config.placement_group)

        # Disable Ray usage stats collection. Ray accepts exactly "0" or "1"
        # here and raises on anything else (ray/_common/usage/usage_lib.py),
        # so pass an explicit "1" through and force every other value to "0".
        if tpu_envs.RAY_USAGE_STATS_ENABLED != "1":
            os.environ["RAY_USAGE_STATS_ENABLED"] = "0"

        # Create the parallel GPU workers.
        self._init_workers_ray(placement_group)

        self.pp_locks: list[asyncio.Lock] | None = None

        self.scheduler_output: SchedulerOutput | None = None

        # KV connector setup
        self.has_connector = self.vllm_config.kv_transfer_config is not None
        if self.has_connector:
            ip_port = cast(list, self.collective_rpc("get_node_kv_ip_port"))
            for item in ip_port:
                set_node_kv_ip_port(item)
        self.uses_sampler = self.vllm_config.model_config.runner_type != "pooling" and (
            self.vllm_config.ec_transfer_config is None
            or not self.vllm_config.ec_transfer_config.is_ec_producer
        )

    def _initialize_ray_cluster(self) -> None:
        """Initialize the distributed cluster with Ray.

        it will connect to the Ray cluster and create a placement group
        for the workers, which includes the specification of the resources
        for each distributed worker.

        If a placement group is already provided (e.g., by ray.serve.llm),
        this method will reuse it instead of creating a new one.
        """
        from vllm.platforms import current_platform

        # Check if placement group is already provided (e.g., by ray.serve.llm)
        # This allows ray.serve.llm to pre-create a placement group with the correct
        # TPU topology (e.g., 4 bundles × 4 TPUs for v6e 4x4) and have vLLM reuse it.
        if self.parallel_config.placement_group is not None:
            logger.info(
                "Using existing placement group: %s",
                self.parallel_config.placement_group,
            )
            return

        if ray.is_initialized():
            logger.info("Ray is already initialized. Skipping Ray initialization.")
        else:
            logger.warning("Ray is not initialized, this is mainly for test.")
            ray.init()

        device_str = current_platform.ray_device_key
        if not device_str:
            raise ValueError(
                f"current platform {current_platform.device_name} does not support ray."
            )

        pp_size = self.parallel_config.pipeline_parallel_size
        placement_group_specs: list[dict[str, float]] = []

        ray_nodes = ray.nodes()
        logger.info("RayDistributedExecutor | ray_nodes=%s", ray_nodes)

        # Filter nodes that have the required TPU
        # This is necessary when the head node doesn't have TPU resources
        # (e.g., KubeRay deployments where head runs on a non-TPU node)
        nodes_with_device = [
            n for n in ray_nodes if device_str in n.get("Resources", {})
        ]
        logger.info(
            "RayDistributedExecutor | nodes_with_device=%s "
            "(filtered from %s total nodes)",
            len(nodes_with_device),
            len(ray_nodes),
        )

        if pp_size == 1:
            placement_group_specs = []
            for node in nodes_with_device:
                num_devices = int(node["Resources"][device_str])
                for _ in range(num_devices):
                    placement_group_specs.append({device_str: 1.0})
        else:
            # One bundle per pipeline stage, sized to the stage's devices.
            # PACK fills a host before moving to the next, so consecutive
            # stages share a host whenever the stage size allows it.
            num_devices_per_pp_rank = self.parallel_config.world_size // pp_size
            placement_group_specs = [
                {device_str: num_devices_per_pp_rank} for _ in range(pp_size)
            ]

        # vLLM engine is also a worker to execute model with an accelerator,
        # so it requires to have the device in a current node. Check if
        # the current node has at least one device.
        current_ip = get_ip()
        current_node_id = ray.get_runtime_context().get_node_id()
        # Get resources from ray.nodes() which is more reliable
        # than available_resources_per_node() for TPU resource reporting
        current_node_info = next(
            (n for n in ray.nodes() if n["NodeID"] == current_node_id), None
        )
        current_node_resource = (
            current_node_info.get("Resources", {}) if current_node_info else {}
        )
        if current_node_resource.get(device_str, 0) < 1:
            raise ValueError(
                f"Current node has no {device_str} available. "
                f"{current_node_resource=}. vLLM engine cannot start without "
                f"{device_str}. Make sure you have at least 1 {device_str} "
                f"available in a node {current_node_id=} {current_ip=}."
            )
        # This way, at least bundle is required to be created in a current
        # node.
        placement_group_specs[0][f"node:{current_ip}"] = 0.001
        logger.info(
            "RayDistributedExecutor | placement_group_specs=%s", placement_group_specs
        )

        # By default, Ray packs resources as much as possible.
        current_placement_group = ray.util.placement_group(
            placement_group_specs, strategy="PACK"
        )
        _wait_until_pg_ready(current_placement_group)

        assert current_placement_group is not None
        # Set the placement group in the parallel config
        self.parallel_config.placement_group = current_placement_group

    def _init_workers_ray(self, placement_group: "PlacementGroup", **ray_remote_kwargs):
        # The workers are the actual ray actors.
        self.workers: list[RayWorkerWrapper] = []

        # Used in ray compiled DAG: indexed first by PP rank,
        # and then TP rank. In other words, the inner list is
        # the TP group of workers for a PP rank.
        self.pp_tp_workers: list[list[RayWorkerWrapper]] = []

        if self.parallel_config.ray_workers_use_nsight:
            ray_remote_kwargs = self._configure_ray_workers_use_nsight(
                ray_remote_kwargs
            )

        # Create the workers.
        bundle_indices: list[int]
        if envs.VLLM_RAY_BUNDLE_INDICES:
            # Use the bundle indices specified by the user.
            bundle_indices = list(map(int, envs.VLLM_RAY_BUNDLE_INDICES.split(",")))
        else:
            bundle_indices = []
            for bundle_id, bundle in enumerate(placement_group.bundle_specs):
                if bundle.get(current_platform.ray_device_key, 0):
                    bundle_indices.append(bundle_id)

        if len(bundle_indices) < self.parallel_config.world_size:
            if (
                len(bundle_indices) == 0
                or self.parallel_config.world_size % len(bundle_indices) != 0
            ):
                raise ValueError(
                    f"world_size ({self.parallel_config.world_size}) must be "
                    "divisible by the number of placement group bundles "
                    f"({len(bundle_indices)})."
                )
            workers_per_bundle = self.parallel_config.world_size // len(bundle_indices)
            expanded_indices = []
            for b_id in bundle_indices:
                expanded_indices.extend([b_id] * workers_per_bundle)
            bundle_indices = expanded_indices
        elif len(bundle_indices) != self.parallel_config.world_size:
            raise ValueError(
                f"Number of bundle indices ({len(bundle_indices)}) must be "
                f"less than or equal to world_size ({self.parallel_config.world_size})."
            )

        worker_metadata: list[RayWorkerMetaData] = []
        driver_ip = get_ip()
        # For vllm-torchtpu, we always use 1 TPU per worker similar to Multiprocexecutor
        num_tpu_per_worker = 1.0
        for rank, bundle_id in enumerate(bundle_indices):
            scheduling_strategy = PlacementGroupSchedulingStrategy(
                placement_group=placement_group,
                placement_group_capture_child_tasks=True,
                placement_group_bundle_index=bundle_id,
            )
            worker = ray.remote(
                num_cpus=0,
                num_gpus=0,
                resources={current_platform.ray_device_key: num_tpu_per_worker},
                scheduling_strategy=scheduling_strategy,
                **ray_remote_kwargs,
            )(RayWorkerWrapper).remote(rpc_rank=rank)
            worker_metadata.append(
                RayWorkerMetaData(worker=cast(ActorHandle, worker), created_rank=rank)
            )

        worker_ips = ray.get(
            [
                each.worker.get_node_ip.remote()  # type: ignore[attr-defined]
                for each in worker_metadata
            ]
        )

        for each, ip in zip(worker_metadata, worker_ips):
            each.ip = ip

        logger.debug("Initialized worker_metadata: %s", worker_metadata)

        ip_counts: dict[str, int] = {}
        for ip in worker_ips:
            ip_counts[ip] = ip_counts.get(ip, 0) + 1

        def sort_by_driver_then_worker_ip(item: RayWorkerMetaData):
            """
            Sort the workers based on 3 properties:
            1. If the worker is on the same node as the driver (vllm engine),
                it should be placed first.
            2. Then, if the worker is on a node with fewer workers, it should
                be placed first.
            3. Finally, if the work is on a node with smaller IP address, it
                should be placed first.
            """
            ip = item.ip
            return (0 if ip == driver_ip else 1, ip_counts[ip], ip)

        # After sorting, the workers on the same node will be
        # close to each other, and the workers on the driver
        # node will be placed first.
        sorted_worker_metadata = sorted(
            worker_metadata, key=sort_by_driver_then_worker_ip
        )
        start_rank = 0
        for i, item in enumerate(sorted_worker_metadata):
            item.adjusted_rank = i + start_rank
        logger.info("Initialized sorted worker_metadata: %s", sorted_worker_metadata)

        self.workers = [item.worker for item in sorted_worker_metadata]
        rerank_mapping = {
            item.created_rank: item.adjusted_rank for item in sorted_worker_metadata
        }
        self.collective_rpc("adjust_rank", args=(rerank_mapping,))

        # Get the set of physical TPU IDs used on each node.
        worker_node_and_physical_tpu_ids = []
        for worker in self.workers:
            worker_node_and_physical_tpu_ids.append(
                ray.get(worker.get_node_and_physical_gpu_ids.remote())
            )  # type: ignore[attr-defined]

        node_workers = defaultdict(list)  # node id -> list of worker ranks
        node_physical_tpu_ids = defaultdict(list)

        for i, (node_id, physical_tpu_ids) in enumerate(
            worker_node_and_physical_tpu_ids
        ):
            node_workers[node_id].append(i)
            physical_tpu_ids = [
                current_platform.device_control_id_to_physical_device_id(str(x))
                for x in physical_tpu_ids
            ]
            node_physical_tpu_ids[node_id].extend(physical_tpu_ids)
        for node_id, physical_tpu_ids in node_physical_tpu_ids.items():
            node_physical_tpu_ids[node_id] = sorted(physical_tpu_ids)
        logger.info(
            "RayDistributedExecutor | node_workers=%s | node_physical_tpu_ids=%s",
            node_workers,
            node_physical_tpu_ids,
        )

        all_ips = set(worker_ips + [driver_ip])
        n_ips = len(all_ips)
        n_nodes = len(node_workers)

        if n_nodes != n_ips:
            logger.warning(
                "Got %s nodes but with %s IP addresses. "
                "This is not a typical production setup whose "
                "number of nodes and IPs is euqal. This setup may "
                "lead to unexpected behaviors.",
                n_nodes,
                n_ips,
            )

        # Construct TORCH_TPU_SLICEBUILDER_ADDRESSES for multi-host
        host_workers = defaultdict(list)
        for each in worker_metadata:
            host_workers[each.ip].append(each)

        sb_addresses = []
        base_port = tpu_envs.TORCH_TPU_BASE_PORT
        for ip in sorted(host_workers.keys()):
            for i in range(len(host_workers[ip])):
                sb_addresses.append(f"{ip}:{base_port + i}")

        os.environ["TORCH_TPU_SLICEBUILDER_ADDRESSES"] = ",".join(sb_addresses)
        logger.info(
            "Constructed TORCH_TPU_SLICEBUILDER_ADDRESSES: %s",
            os.environ["TORCH_TPU_SLICEBUILDER_ADDRESSES"],
        )

        # Set environment variables for the driver and workers.
        unique_node_ids = list(node_workers.keys())
        node_id_to_rank = {node_id: i for i, node_id in enumerate(unique_node_ids)}
        num_nodes = len(unique_node_ids)

        rank_0_node_id = unique_node_ids[0]
        rank_0_worker_index = node_workers[rank_0_node_id][0]
        master_addr = sorted_worker_metadata[rank_0_worker_index].ip

        all_args_to_update_environment_variables = []
        total_chips = len(worker_node_and_physical_tpu_ids)
        topology = get_tpu_multihost_topology(total_chips)
        master_port = str(get_open_port())
        for i, (node_id, _) in enumerate(worker_node_and_physical_tpu_ids):
            node_rank = node_id_to_rank[node_id]
            args = {
                "NNODES": str(num_nodes),
                "NODE_RANK": str(node_rank),
                "MASTER_ADDR": master_addr,
                "MASTER_PORT": master_port,
                "TORCH_TPU_TOPOLOGY": topology,
                "LOCAL_WORLD_SIZE": str(len(node_physical_tpu_ids[node_id])),
                "TPU_NUM_HOSTS": str(num_nodes),
            }
            if "TORCH_TPU_XPROF_SESSION_ID" not in os.environ:
                import time

                os.environ["TORCH_TPU_XPROF_SESSION_ID"] = str(time.time_ns())

            args["TORCH_TPU_XPROF_SESSION_ID"] = os.environ[
                "TORCH_TPU_XPROF_SESSION_ID"
            ]

            all_args_to_update_environment_variables.append(args)

        # Environment variables to copy from driver to workers
        env_vars_to_copy = get_env_vars_to_copy(
            exclude_vars=WORKER_SPECIFIC_ENV_VARS,
            additional_vars=set(current_platform.additional_env_vars),
            destination="workers",
        )

        # Copy existing env vars to each worker's args
        for i, args in enumerate(all_args_to_update_environment_variables):
            for name in env_vars_to_copy:
                if name in os.environ:
                    args[name] = os.environ[name]
            logger.debug(
                "RayDistributedExecutor | Worker %s environment variables: %s", i, args
            )

        self._env_vars_for_all_workers = all_args_to_update_environment_variables

        self.collective_rpc(
            "update_environment_variables", args=(self._get_env_vars_to_be_updated(),)
        )

        distributed_init_method = get_distributed_init_method(
            driver_ip, get_open_port()
        )

        # Get the Driver's Node ID to identify local vs remote workers
        driver_node_id = ray.get_runtime_context().get_node_id()

        # Initialize the actual workers inside worker wrapper.
        all_kwargs = []
        for rank, (node_id, _) in enumerate(worker_node_and_physical_tpu_ids):
            local_rank = node_workers[node_id].index(rank)
            ip = sorted_worker_metadata[rank].ip

            worker_vllm_config = self.vllm_config

            # When using object storage (e.g., RunAI), the Leader updates `model` to its
            # local cache path (e.g., /root/.cache/...) during ModelConfig
            # initialization (maybe_pull_model_tokenizer_for_runai), while
            # `model_weights` preserves the original URI after the model is pulled.
            # (Standard HF downloads do not overwrite `model`, allowing workers to pull
            # normally). Since workers on remote nodes cannot access the Leader's
            # filesystem, we create a worker-specific config copy and restore the
            # original GCS URI from `model_weights`. ModelConfig.__post_init__ does not
            # re-run on the worker, so nothing pulls automatically from this state:
            # TPUWorker.__init__ calls
            # vllm_torchtpu.worker.runai_repull.ensure_runai_aux_files, which recognises
            # the restored-URI state, invokes `maybe_pull_model_tokenizer_for_runai`
            # under a per-host lock, and rewrites model/tokenizer/model_weights as the
            # Leader did.
            if (
                node_id != driver_node_id
                and self.vllm_config.model_config
                and self.vllm_config.model_config.model_weights
            ):
                worker_vllm_config = copy.deepcopy(self.vllm_config)
                worker_vllm_config.model_config.model = (
                    worker_vllm_config.model_config.model_weights
                )
                # Unset model_weights so maybe_pull_model_tokenizer_for_runai will pull
                # the model.
                worker_vllm_config.model_config.model_weights = None

            kwargs = dict(
                vllm_config=worker_vllm_config,
                assigned_physical_gpu_ids=sorted(node_physical_tpu_ids[node_id]),
                local_rank=local_rank,
                rank=rank,
                distributed_init_method=distributed_init_method,
                is_driver_worker=(not self.parallel_config)
                or (rank % self.parallel_config.tensor_parallel_size == 0),
                ip=ip,
            )
            all_kwargs.append(kwargs)
        self.collective_rpc("init_worker", args=(all_kwargs,))
        self.collective_rpc("init_device")
        self.collective_rpc("load_model")
        if self.use_ray_spmd_worker:
            for pp_rank in range(self.parallel_config.pipeline_parallel_size):
                self.pp_tp_workers.append([])
                num_tp_workers = int(
                    len(self.workers) // self.parallel_config.pipeline_parallel_size
                )
                for tp_rank in range(num_tp_workers):
                    # PP=2, TP=4, num_tpu_per_worker=2
                    # pp_tp_workers = [[0, 1], [2, 3]]
                    rank = (pp_rank * num_tp_workers) + tp_rank
                    assert len(self.pp_tp_workers[pp_rank]) == tp_rank
                    assert pp_rank < len(self.pp_tp_workers)
                    self.pp_tp_workers[pp_rank].append(self.workers[rank])

    # Ray executor do not need handshake metadata
    # as we pass the kv_parameters through proxy server
    def get_kv_connector_handshake_metadata(self) -> None:
        pass

    # Override the execute_model method to suppprt async scheduling.
    # Once the vLLM V1 Ray executor supports async scheduling natively,
    # we can remove this method.
    def _execute_dag(
        self,
        scheduler_output: SchedulerOutput,
        grammar_output: "GrammarOutput | None",
        non_block: bool = False,
    ) -> ModelRunnerOutput | None | Future[ModelRunnerOutput | None]:
        if not self.scheduler_config.async_scheduling:
            return super()._execute_dag(scheduler_output, grammar_output, non_block)

        assert non_block
        # Build the compiled DAG for the first time.
        if self.forward_dag is None:  # type: ignore
            self.forward_dag = self._compiled_ray_dag(enable_asyncio=False)

        refs = self.forward_dag.execute((scheduler_output, grammar_output))  # type: ignore
        return AsyncResultFuture(refs, self.workers, self.kv_output_aggregator)


class RayWorkerWrapper(RayWorkerWrapperV1):
    """
    Ray worker wrapper for TPU.

    The implementation is similar to vllm/v1/executor/ray_utils.py
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        #  `_execute_model_outputs` is used to store the actual outputs
        #  for async scheduling, with result_id as the key.
        self._execute_model_outputs = dict()  # type: ignore
        self.result_id = 0

    def setup_device_if_necessary(self):
        # TODO(swang): This is needed right now because Ray CG executes
        # on a background thread, so we need to reset torch's current
        # device.
        # We can remove this API after it is fixed in compiled graph.
        assert self.worker is not None, "Worker is not initialized"
        if not self.compiled_dag_cuda_device_set:
            self.compiled_dag_cuda_device_set = True

    # Override the execute_model method to suppprt async scheduling.
    # Once the vLLM V1 Ray executor supports async scheduling natively,
    # we can remove this method.
    def execute_model_ray(
        self,
        execute_model_input: tuple["SchedulerOutput", "GrammarOutput"]
        | tuple["SchedulerOutput", "GrammarOutput", "IntermediateTensors"],
    ) -> Union[
        "ModelRunnerOutput",
        tuple["SchedulerOutput", "GrammarOutput", "IntermediateTensors"],
        int,  # result_id for async scheduling
    ]:
        assert self.vllm_config is not None
        if not self.vllm_config.scheduler_config.async_scheduling:
            return super().execute_model_ray(execute_model_input)

        # This method is used by Ray Compiled Graph to execute the model,
        # and it needs a special logic of self.setup_device_if_necessary()
        self.setup_device_if_necessary()
        assert self.worker is not None, "Worker is not initialized"
        if len(execute_model_input) == 3:
            scheduler_output, grammar_output, intermediate_tensors = execute_model_input
        else:
            scheduler_output, grammar_output = execute_model_input
            intermediate_tensors = None
        assert self.worker.model_runner is not None
        output = self.worker.model_runner.execute_model(
            scheduler_output, intermediate_tensors
        )
        assert self._is_last_rank()
        if output is None:
            output = self.worker.model_runner.sample_tokens(grammar_output)
        self.result_id += 1
        self._execute_model_outputs[self.result_id] = output
        return self.result_id

    # Method to get the actual output for async scheduling.
    def get_execute_model_output(self, result_id) -> ModelRunnerOutput:
        assert self.vllm_config and self.vllm_config.scheduler_config.async_scheduling
        output = self._execute_model_outputs.pop(result_id, None)
        assert output is not None, f"No output found for result_id {result_id}"
        if isinstance(output, AsyncTPUModelRunnerOutput):
            return output.get_output()
        return output

# --- EXOS_RAY_DISTRIBUTED_EXECUTOR_PATCH ---
import ipaddress as _exos_ipaddress
import os as _exos_os
_EXOS_LOCAL_HOST_IP = _exos_os.environ.get("VLLM_HOST_IP", "").strip()
_EXOS_NODE_LOCAL_ENV_KEYS = (
    "GCE_METADATA_HOST",
    "GCE_METADATA_IP",
    "GCE_METADATA_ROOT",
    "TPU_WORKER_ID",
    "TPU_NODE_ID",
    "CLOUD_TPU_TASK_ID",
    "TPU_VISIBLE_CHIPS",
    "TPU_VISIBLE_DEVICES",
    "VLLM_HOST_IP",
    "VLLM_LOOPBACK_IP",
)
def _exos_ip_to_host(ip_val) -> str:
    raw = str(ip_val).strip().strip("[]")
    if ":" not in raw:
        return raw
    try:
        norm = _exos_ipaddress.ip_address(raw).compressed
    except Exception:
        norm = raw
    try:
        if _exos_os.path.exists("/etc/hosts"):
            job_id = _exos_os.environ.get("CDK_JOB_ID", "").strip()
            candidates = []
            with open("/etc/hosts") as f:
                for line in f:
                    line = line.split("#", 1)[0].strip()
                    parts = line.split()
                    if len(parts) >= 2:
                        try:
                            entry_ip = _exos_ipaddress.ip_address(parts[0]).compressed
                        except Exception:
                            entry_ip = parts[0]
                        if entry_ip == norm:
                            candidates.extend(parts[1:])
            if candidates:
                if job_id:
                    for cand in candidates:
                        if cand.startswith(job_id):
                            return cand
                for cand in candidates:
                    if cand.startswith("j-") and "borgtask.google.com" not in cand:
                        return cand
                for cand in candidates:
                    if "borgtask.google.com" not in cand:
                        return cand
                return candidates[0]
    except Exception:
        pass
    return f"[{norm}]"

def _exos_bracket_sb(sb: str) -> str:
    if not sb:
        return sb
    parts = []
    for item in sb.split(","):
        h, sep, p = item.rpartition(":")
        if sep and ":" in h:
            parts.append(f"{_exos_ip_to_host(h)}:{p}")
        else:
            parts.append(item)
    return ",".join(parts)

def _exos_clean_env_dict(d, strip_node_local=True):
    if not isinstance(d, dict):
        return d
    d.pop("VLLM_LOOPBACK_IP", None)
    if _exos_os.path.exists("/var/tmp/exos_ipv6_preload.so"):
        _cur_ld = str(d.get("LD_PRELOAD") or _exos_os.environ.get("LD_PRELOAD") or "").strip()
        _ld_parts = [p for p in _cur_ld.split(":") if p and p != "/var/tmp/exos_ipv6_preload.so"]
        d["LD_PRELOAD"] = ":".join(["/var/tmp/exos_ipv6_preload.so"] + _ld_parts)
    d["MALLOC_ARENA_MAX"] = "2"
    d["MALLOC_TRIM_THRESHOLD_"] = "65536"
    d["MALLOC_MMAP_THRESHOLD_"] = "65536"
    d["TCMALLOC_RELEASE_RATE"] = "10"
    if d.get("MASTER_ADDR") in ("::1", "127.0.0.1", "localhost"):
        head_ip = _exos_os.environ.get("TPU_WORKER_HOSTNAMES", "").split(",")[0].strip().strip("[]")
        if head_ip:
            d["MASTER_ADDR"] = head_ip
    if strip_node_local:
        for k in _EXOS_NODE_LOCAL_ENV_KEYS:
            d.pop(k, None)
    else:
        for k in ("GCE_METADATA_HOST", "GCE_METADATA_IP", "GCE_METADATA_ROOT", "VLLM_HOST_IP"):
            d.pop(k, None)
    if "TORCH_TPU_SLICEBUILDER_ADDRESSES" in d:
        d["TORCH_TPU_SLICEBUILDER_ADDRESSES"] = _exos_bracket_sb(
            d.get("TORCH_TPU_SLICEBUILDER_ADDRESSES", "")
        )
    return d

if "get_driver_env_vars" in globals():
    _orig_get_driver_env_vars = globals()["get_driver_env_vars"]
    if not getattr(_orig_get_driver_env_vars, "_exos_patched", False):
        def _exos_get_driver_env_vars(*args, **kwargs):
            res = _orig_get_driver_env_vars(*args, **kwargs)
            return _exos_clean_env_dict(res, strip_node_local=True)
        _exos_get_driver_env_vars._exos_patched = True
        globals()["get_driver_env_vars"] = _exos_get_driver_env_vars

if "RayWorkerProc" in globals():
    _exos_rwp = globals()["RayWorkerProc"]
    if hasattr(_exos_rwp, "initialize_worker") and not getattr(_exos_rwp.initialize_worker, "_exos_patched", False):
        _orig_rwp_init = _exos_rwp.initialize_worker
        def _exos_rwp_initialize_worker(self, local_rank, env_vars, *args, **kwargs):
            _exos_os.environ.pop("VLLM_LOOPBACK_IP", None)
            _exos_clean_env_dict(env_vars, strip_node_local=False)
            if _EXOS_LOCAL_HOST_IP and _EXOS_LOCAL_HOST_IP not in ("::1", "127.0.0.1", "localhost"):
                if isinstance(env_vars, dict):
                    env_vars["VLLM_HOST_IP"] = _EXOS_LOCAL_HOST_IP
                _exos_os.environ["VLLM_HOST_IP"] = _EXOS_LOCAL_HOST_IP
            new_args = []
            for a in args:
                if isinstance(a, dict):
                    _exos_clean_env_dict(a, strip_node_local=True)
                new_args.append(a)
            if isinstance(kwargs.get("driver_env_vars"), dict):
                _exos_clean_env_dict(kwargs["driver_env_vars"], strip_node_local=True)
            return _orig_rwp_init(self, local_rank, env_vars, *new_args, **kwargs)
        _exos_rwp_initialize_worker._exos_patched = True
        _exos_rwp.initialize_worker = _exos_rwp_initialize_worker

for _exos_cls_name in ("RayDistributedExecutor", "RayDistributedExecutorV2", "RayExecutorV2"):
    _exos_cls = globals().get(_exos_cls_name)
    if _exos_cls is None:
        continue
    if hasattr(_exos_cls, "_get_env_vars_to_be_updated"):
        _orig_get_env = _exos_cls._get_env_vars_to_be_updated
        def _exos_make_get_env(_orig):
            def _wrapped(self, *args, **kwargs):
                res = _orig(self, *args, **kwargs)
                if isinstance(res, list):
                    for d in res:
                        _exos_clean_env_dict(d, strip_node_local=False)
                elif isinstance(res, dict):
                    _exos_clean_env_dict(res, strip_node_local=False)
                return res
            return _wrapped
        _exos_cls._get_env_vars_to_be_updated = _exos_make_get_env(_orig_get_env)
