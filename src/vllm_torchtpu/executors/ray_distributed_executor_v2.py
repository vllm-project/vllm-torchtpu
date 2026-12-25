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
import threading
import time
import weakref
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any, cast

import ray
import vllm.envs as envs
from ray.actor import ActorHandle
from ray.util.accelerators import (
    GOOGLE_TPU_V4,
    GOOGLE_TPU_V5LITEPOD,
    GOOGLE_TPU_V5P,
    GOOGLE_TPU_V6E,
    GOOGLE_TPU_V7X,
)
from ray.util.scheduling_strategies import (
    NodeAffinitySchedulingStrategy,
    PlacementGroupSchedulingStrategy,
)
from ray.util.tpu import get_tpu_nodes_for_slice, get_tpu_slice_name_from_node
from vllm.distributed.device_communicators.shm_broadcast import MessageQueue
from vllm.platforms import current_platform
from vllm.utils.network_utils import get_ip, get_open_port
from vllm.v1.executor.multiproc_executor import FutureWrapper
from vllm.v1.executor.ray_env_utils import get_driver_env_vars
from vllm.v1.executor.ray_executor_v2 import RayExecutorV2, RayWorkerHandle
from vllm.v1.executor.ray_utils import (
    WORKER_SPECIFIC_ENV_VARS,
    _wait_until_pg_ready,
    build_actor_name,
    get_bundles_sorted_by_node,
)
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheLayerConfig

from vllm_torchtpu import envs as tpu_envs
from vllm_torchtpu.distributed.slicebuilder_hosts import (
    is_loopback_address,
    make_node_identity_probe,
    resolve_local_slicebuilder_host,
    validate_slicebuilder_hosts,
)
from vllm_torchtpu.executors import ray_rendezvous
from vllm_torchtpu.executors.kv_block_override import (
    adopt_worker_num_gpu_blocks_override,
)
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.platforms.tpu_platform import (
    TPU_2D_TORUS_MULTIHOST_TOPOLOGY_MAP,
    TPU_3D_TORUS_DUAL_DEVICE_TOPOLOGY_MAP,
    TPU_3D_TORUS_MULTIHOST_TOPOLOGY_MAP,
    get_tpu_multihost_topology,
)
from vllm_torchtpu.tpu_info import configure_num_chips, get_num_chips
from vllm_torchtpu.utils import get_dp_size
from vllm_torchtpu.worker import cpu_pinning
from vllm_torchtpu.worker.tpu_rank_binding import slice_binding_env


def get_tpu_bundles_for_indices(
    placement_group,
    bundle_indices: list[int],
    bundle_to_node_id: list[tuple[int, str, str]] | None = None,
) -> list[tuple[int, str, str]]:
    """Return bundle metadata for the specified bundle indices."""
    if bundle_to_node_id is None:
        bundle_to_node_id = cast(
            list[tuple[int, str, str]], get_bundles_sorted_by_node(placement_group)
        )
    bundle_map = {b[0]: b for b in bundle_to_node_id}
    try:
        return [bundle_map[idx] for idx in bundle_indices]
    except KeyError as e:
        raise ValueError(
            f"Bundle index {e.args[0]} not found in placement group bundles: "
            f"{list(bundle_map.keys())}"
        ) from None


logger = init_logger(__name__)

# Excluded when copying the driver's os.environ to Ray workers. RayWorkerProc
# applies driver_env_vars with os.environ.setdefault, so slice-wide vars like
# TPU_HOST_BOUNDS / TPU_CHIPS_PER_HOST_BOUNDS remain propagated (for TPU VM
# setups where they are exported only on the driver), while per-host identity
# and device-binding vars must be excluded so a remote worker lacking one does
# not inherit host 0's index or device paths from the driver.
_TPU_WORKER_SPECIFIC_ENV_VARS: frozenset[str] = frozenset(
    {
        "TPU_VISIBLE_CHIPS",
        "TPU_VISIBLE_DEVICES",
        "TPU_VISIBLE_DEVICE_PATHS",
        "CLOUD_TPU_TASK_ID",
        "TPU_WORKER_ID",
        "LWS_WORKER_INDEX",
    }
)


# Probe tasks inherit the job's runtime_env, which a node may need to set up on
# first use; the cap still bounds a stuck raylet.
_RAY_NODE_PROBE_TIMEOUT_S = 120.0
_TPU_SLICE_NAME_LABEL = "ray.io/tpu-slice-name"
_TPU_WORKER_ID_LABEL = "ray.io/tpu-worker-id"
_TPU_TOPOLOGY_LABEL = "ray.io/tpu-topology"
_ACCELERATOR_TYPE_LABEL = "ray.io/accelerator-type"
_RAY_ACCEL_TO_SLICE_INFO: dict[str, tuple[str, dict[int, str]]] = {
    GOOGLE_TPU_V5LITEPOD: ("v5e", TPU_2D_TORUS_MULTIHOST_TOPOLOGY_MAP),
    GOOGLE_TPU_V6E: ("v6e", TPU_2D_TORUS_MULTIHOST_TOPOLOGY_MAP),
    GOOGLE_TPU_V4: ("v4", TPU_3D_TORUS_MULTIHOST_TOPOLOGY_MAP),
    GOOGLE_TPU_V5P: ("v5p", TPU_3D_TORUS_MULTIHOST_TOPOLOGY_MAP),
    GOOGLE_TPU_V7X: ("tpu7x", TPU_3D_TORUS_DUAL_DEVICE_TOPOLOGY_MAP),
}


@dataclass(frozen=True)
class _SliceHostLayout:
    host_order: list[str]
    chips_per_host: dict[str, int]
    sb_host_by_ip: dict[str, str]
    topology: str | None
    device_name: str | None = None


def _node_labels(node: dict[str, Any]) -> dict[str, Any]:
    return node.get("Labels") or node.get("labels") or {}


def _slice_scope(name: str | None) -> str:
    return f"TPU slice {name!r}" if name is not None else "the cluster"


def _slice_accel_type(nodes: list[dict[str, Any]]) -> str | None:
    accel_types = {
        a for n in nodes if (a := _node_labels(n).get(_ACCELERATOR_TYPE_LABEL))
    }
    return next(iter(accel_types)) if len(accel_types) == 1 else None


# TODO(ray>2.60.1): remove _derive_slice_topology once Ray unpins past 2.60.1
# and Step 7 uses ray.util.tpu.get_torchtpu_env_vars.
def _derive_slice_topology(
    nodes: list[dict[str, Any]],
    slice_devices: int,
    topo_map: dict[int, str] | None,
) -> str | None:
    """Derive TORCH_TPU_TOPOLOGY from Ray TPU slice labels and topology maps."""
    raw_topo = next(
        (t for n in nodes if (t := _node_labels(n).get(_TPU_TOPOLOGY_LABEL))),
        None,
    )
    if not raw_topo or topo_map is None:
        return None
    topo = topo_map.get(slice_devices)
    prefix = raw_topo.replace("x", ",")
    if (
        topo is None
        or not topo.startswith(f"{prefix},")
        or topo.count(",") != prefix.count(",") + 1
    ):
        return None
    return topo


def _require_single_slice_name(
    slice_names: set[str | None],
    *,
    scope: str,
    multiple_slices_hint: str,
    mixed_slices_hint: str,
) -> str | None:
    """Return the single slice name in `slice_names`, or None if all unlabeled."""
    labeled = sorted(s for s in slice_names if s is not None)
    if len(labeled) > 1:
        raise RuntimeError(
            f"{scope} spans multiple TPU slices {labeled}; {multiple_slices_hint}"
        )
    if labeled and None in slice_names:
        raise RuntimeError(
            f"{scope} mixes labeled TPU slice {labeled[0]!r} with "
            f"unlabeled nodes; {mixed_slices_hint}"
        )
    return labeled[0] if labeled else None


def _resolve_target_slice_name(
    ray_nodes: list[dict[str, Any]],
    bundle_to_node_id: list[tuple[int, str, str]],
) -> str | None:
    """Resolve the single TPU slice name across placed PG bundles."""
    nodes_by_id = {n["NodeID"]: n for n in ray_nodes if n.get("NodeID")}
    slice_names: set[str | None] = set()
    for _, node_id, _ in bundle_to_node_id:
        if node_id not in nodes_by_id:
            raise RuntimeError(
                f"Placement group bundle node {node_id!r} was not found in ray.nodes()."
            )
        slice_names.add(get_tpu_slice_name_from_node(nodes_by_id[node_id]))
    return _require_single_slice_name(
        slice_names,
        scope="Placement group",
        multiple_slices_hint=(
            "pin all engine bundles to one slice via bundle_label_selector."
        ),
        mixed_slices_hint="all engine bundles must belong to the same slice.",
    )


def _order_bundles_by_slice(
    bundle_to_node_id: list[tuple[int, str, str]],
    host_order: list[str],
) -> list[tuple[int, str, str]]:
    """Sort (bundle_idx, node_id, node_ip) into the slice's host order.

    vLLM's get_bundles_sorted_by_node puts the driver's node first and the
    other nodes in Ray node ID order, which changes on every `ray start`.
    TORCH_TPU_SLICEBUILDER_ADDRESSES and slice_rank follow host_order, so
    sorting on it makes worker rank follow slice rank: the TP collectives then
    run in the slice's own device order rather than a random host permutation
    of it, which on a 4-host slice can double their time. The sort is stable,
    so bundles on one host keep their relative order.
    """
    host_index = {ip: i for i, ip in enumerate(host_order)}
    unknown = sorted({ip for _, _, ip in bundle_to_node_id} - host_index.keys())
    if unknown:
        raise RuntimeError(
            f"Placement group bundles are on {unknown}, which are not among "
            f"the TPU slice hosts {host_order} resolved from ray.nodes(), so "
            "worker ranks cannot be mapped to slice ranks. Every node in the "
            "placement group must be alive and advertise the TPU resource."
        )
    return sorted(bundle_to_node_id, key=lambda b: host_index[b[2]])


def _validate_driver_ray_tpu_device_count(device_str: str) -> None:
    """Fail fast when Ray counts more TPU devices on this node than it has.

    TODO(https://github.com/ray-project/ray/issues/68548): remove once Ray
    excludes SR-IOV physical functions and ICI management VFs on bare-metal TPU
    hosts. Ray counts them as TPU devices, so a privileged bare-metal pod
    reports more TPU resources than it has compute devices, and the slice this
    executor builds from Ray's counts would be wrong.

    Checks only the node this process runs on: `get_num_chips()` counts local
    devices, and other hosts may hold a different number of them. Does nothing
    when `get_num_chips()` finds no device.
    """
    local_usable_devices = get_num_chips()
    if local_usable_devices <= 0:
        return
    driver_node_id = ray.get_runtime_context().get_node_id()
    for node in ray.nodes():
        if node.get("NodeID") != driver_node_id:
            continue
        reported_devices = int(node.get("Resources", {}).get(device_str, 0))
        if reported_devices > local_usable_devices:
            resources_arg = f'{{"{device_str}": {local_usable_devices}}}'
            raise ValueError(
                f"Ray reports {reported_devices} {device_str} devices on node "
                f"{node.get('NodeManagerAddress')}, but only "
                f"{local_usable_devices} usable TPU compute devices were found "
                "there. Restart Ray on that host with "
                f"`ray start --resources '{resources_arg}'`. Other hosts are "
                "not checked: start Ray with an explicit count on each "
                "bare-metal TPU host."
            )
        return


class RayDistributedExecutorV2(RayExecutorV2):
    """Ray-based distributed executor V2 for TPU.

    Inherits from vLLM V1's RayExecutorV2, leveraging the high-performance
    MessageQueue-based control plane, while keeping TPU-specific cluster
    initialization and PyTorch TPU/XLA parallelisms.
    """

    def _get_dp_geometry(self) -> tuple[int, int, int]:
        """Return (dp_size, dp_rank, slice_world_size) for this engine.

        vLLM runs one executor per DP engine, each sized `world_size` =
        TP x PP x PCP. TorchTPU instead needs the whole DP*TP grid bootstrapped
        as a single slice, so the executor reasons in slice-global terms and
        carves out the window of ranks belonging to this engine.
        """
        # Read the per-engine width off ParallelConfig rather than
        # self.world_size: placement group setup needs the geometry before
        # _get_parallel_sizes() has populated the executor attribute.
        parallel_config = self.parallel_config
        world_size = parallel_config.world_size
        dp_size = get_dp_size(parallel_config)
        if dp_size <= 1:
            return 1, 0, world_size

        dp_rank = parallel_config.data_parallel_index
        if dp_rank is None:
            dp_rank = parallel_config.data_parallel_rank
        if dp_rank is None:
            raise ValueError(
                "ParallelConfig.data_parallel_index must be resolved when "
                f"data_parallel_size={dp_size}."
            )
        return dp_size, int(dp_rank), world_size * dp_size

    def _probe_ray_nodes(
        self,
        nodes: list[tuple[str, str]],
        current_node_id: str | None,
        *,
        needs_sb_host: bool = True,
    ) -> dict[str, tuple[int | None, str | None]]:
        """Read ``(LWS_WORKER_INDEX, local_sb_host)`` once per Ray node.

        Defines a local stdlib-only task so Ray pickles it by value and remote
        probe workers never import ``vllm``, ``torch``, or ``libtpu``. Raises
        instead of falling back, so every DP engine either derives the same
        host layout or fails. Remote probes also resolve the driver's IPv6
        slicebuilder host, which the driver can only check with its own
        resolver. When ``needs_sb_host`` is False (pre-set
        ``TORCH_TPU_SLICEBUILDER_ADDRESSES``), skips hostname resolution and
        driver-host DNS verification.
        """
        probed: dict[str, tuple[int | None, str | None]] = {}
        remote_nodes: list[tuple[str, str]] = []
        driver_sb_host: str | None = None
        for node_id, node_ip in nodes:
            if current_node_id is not None and node_id == current_node_id:
                sb_host = (
                    resolve_local_slicebuilder_host(node_ip) if needs_sb_host else None
                )
                probed[node_ip] = (tpu_envs.LWS_WORKER_INDEX, sb_host)
                if needs_sb_host and ":" in node_ip:
                    # An IPv4 driver publishes its IP, which peers need not resolve.
                    driver_sb_host = sb_host
            elif not node_id:
                raise RuntimeError(
                    f"Ray node {node_ip} has no NodeID; cannot probe it for its "
                    "LWS_WORKER_INDEX and slicebuilder host."
                )
            else:
                remote_nodes.append((node_id, node_ip))

        if not remote_nodes:
            return probed

        leader_address = tpu_envs.LWS_LEADER_ADDRESS
        remote_kwargs = {} if needs_sb_host else {"resolve_sb_host": False}
        try:
            probe_fn = ray.remote(make_node_identity_probe())
            refs = [
                probe_fn.options(
                    num_cpus=0,
                    scheduling_strategy=NodeAffinitySchedulingStrategy(
                        node_id=node_id, soft=False
                    ),
                ).remote(node_ip, leader_address, driver_sb_host, **remote_kwargs)
                for node_id, node_ip in remote_nodes
            ]
            reported = ray.get(refs, timeout=_RAY_NODE_PROBE_TIMEOUT_S)
        except Exception as exc:
            raise RuntimeError(
                "RayDistributedExecutorV2 | Remote node identity probe failed or "
                f"timed out after {_RAY_NODE_PROBE_TIMEOUT_S:.0f}s on "
                f"{[ip for _, ip in remote_nodes]}: {exc}"
            ) from exc

        for (_, node_ip), result in zip(remote_nodes, reported):
            probed[node_ip] = result
        return probed

    def _resolve_slice_host_layout(
        self,
        device_str: str,
        target_slice_name: str | None = None,
        *,
        nodes: list[dict[str, Any]] | None = None,
    ) -> _SliceHostLayout:
        """Resolve and cache slice host order, device counts, and slicebuilder hosts.

        Every DP engine must derive the same slice-wide layout.
        A cache hit returns the cached layout and ignores `nodes`.
        """
        cache: dict[tuple[str, str | None], _SliceHostLayout] | None = getattr(
            self, "_slice_host_layout_cache", None
        )
        if cache is None:
            cache = {}
            self._slice_host_layout_cache = cache
        cache_key = (device_str, target_slice_name)
        if cache_key in cache:
            return cache[cache_key]

        all_nodes = ray.nodes() if nodes is None else nodes
        candidate_nodes = (
            get_tpu_nodes_for_slice(target_slice_name, nodes=all_nodes)
            if target_slice_name is not None
            else all_nodes
        )

        hosts: list[tuple[int, str, int, str]] = []
        slice_nodes: list[dict[str, Any]] = []
        has_worker_id = True
        unscoped_slice_names: set[str | None] = set()
        raw_current_node_id = (
            ray.get_runtime_context().get_node_id() if ray.is_initialized() else None
        )
        current_node_id = (
            raw_current_node_id if isinstance(raw_current_node_id, str) else None
        )
        for node in candidate_nodes:
            if not node.get("Alive", True):
                continue
            resources = node.get("Resources", {})
            if device_str not in resources:
                continue
            if target_slice_name is None:
                unscoped_slice_names.add(get_tpu_slice_name_from_node(node))
            node_ip = node.get("NodeManagerAddress") or next(
                (key.split(":", 1)[1] for key in resources if key.startswith("node:")),
                None,
            )
            if node_ip is None:
                raise RuntimeError(
                    f"Ray node {node.get('NodeID')} reports {device_str} but "
                    "no address to reach it by."
                )

            node_id = str(node.get("NodeID") or "")
            raw_worker_id = _node_labels(node).get(_TPU_WORKER_ID_LABEL)
            if raw_worker_id is not None:
                try:
                    w_id = int(raw_worker_id)
                except (ValueError, TypeError):
                    w_id = 0
                    has_worker_id = False
            else:
                w_id = 0
                has_worker_id = False

            hosts.append((w_id, node_ip, int(resources[device_str]), node_id))
            slice_nodes.append(node)

        if target_slice_name is None:
            _require_single_slice_name(
                unscoped_slice_names,
                scope="Cluster",
                multiple_slices_hint=(
                    "pass a placement group pinned with bundle_label_selector "
                    "or run from a node in the target slice."
                ),
                mixed_slices_hint=(
                    f"label all TPU nodes with {_TPU_SLICE_NAME_LABEL!r} "
                    "or remove slice labels."
                ),
            )
        if not hosts:
            raise RuntimeError(
                f"No alive Ray nodes with {device_str!r} resources found "
                f"in {_slice_scope(target_slice_name)}."
            )

        has_preset_sb = bool(
            (os.environ.get("TORCH_TPU_SLICEBUILDER_ADDRESSES") or "").strip()
        )
        needs_sb_host = any(":" in ip for _, ip, _, _ in hosts) and not has_preset_sb
        needs_lws_order = (
            len(hosts) > 1 and not has_worker_id and bool(tpu_envs.LWS_LEADER_ADDRESS)
        )
        probed = (
            self._probe_ray_nodes(
                [(node_id, ip) for _, ip, _, node_id in hosts],
                current_node_id,
                needs_sb_host=needs_sb_host,
            )
            if (needs_sb_host or needs_lws_order)
            else None
        )

        ordered_by = "IP"
        if has_worker_id:
            hosts.sort(key=lambda x: (x[0], x[1]))
            actual_w_ids = [w_id for w_id, _, _, _ in hosts]
            expected_w_ids = list(range(len(hosts)))
            if actual_w_ids != expected_w_ids:
                logger.warning(
                    "RayDistributedExecutorV2 | TPU worker IDs are not "
                    "contiguous 0-indexed: got %s, expected %s. Falling back "
                    "to IP sorting.",
                    actual_w_ids,
                    expected_w_ids,
                )
                hosts.sort(key=lambda x: x[1])
            else:
                ordered_by = _TPU_WORKER_ID_LABEL
        else:
            lws_ordered = False
            if needs_lws_order and probed is not None:
                lws_hosts = [
                    (w_id, ip, count, node_id)
                    for _, ip, count, node_id in hosts
                    if (w_id := probed[ip][0]) is not None
                ]
                if len(lws_hosts) == len(hosts):
                    lws_hosts.sort(key=lambda x: (x[0], x[1]))
                    if [w_id for w_id, _, _, _ in lws_hosts] == list(range(len(hosts))):
                        hosts = lws_hosts
                        ordered_by = "LWS_WORKER_INDEX"
                        lws_ordered = True
            if not lws_ordered:
                if len(hosts) > 1:
                    logger.warning(
                        "RayDistributedExecutorV2 | Multi-host TPU detected (%d "
                        "hosts) but '%s' label is missing on "
                        "one or more nodes. Falling back to IP sorting, which may "
                        "mismatch ICI hardware topology.",
                        len(hosts),
                        _TPU_WORKER_ID_LABEL,
                    )
                hosts.sort(key=lambda x: x[1])

        host_order = [ip for _, ip, _, _ in hosts]
        if needs_sb_host and probed is not None:
            raw_sb_hosts = [probed[ip][1] or "" for ip in host_order]
            validated_sb_hosts = validate_slicebuilder_hosts(host_order, raw_sb_hosts)
            sb_host_by_ip = dict(zip(host_order, validated_sb_hosts))
        else:
            sb_host_by_ip = {ip: ip for ip in host_order}

        chips_per_host = {ip: count for _, ip, count, _ in hosts}
        accel_type = _slice_accel_type(slice_nodes)
        device_name, topo_map = (
            _RAY_ACCEL_TO_SLICE_INFO.get(accel_type, (None, None))
            if accel_type
            else (None, None)
        )
        topology = (
            _derive_slice_topology(slice_nodes, sum(chips_per_host.values()), topo_map)
            if target_slice_name is not None
            else None
        )
        logger.info(
            "RayDistributedExecutorV2 | Resolved %d TPU slice hosts "
            "(slice=%s, ordered by %s, topology=%s): %s",
            len(hosts),
            target_slice_name,
            ordered_by,
            topology,
            [(w_id, ip) for w_id, ip, _, _ in hosts],
        )
        layout = _SliceHostLayout(
            host_order=host_order,
            chips_per_host=chips_per_host,
            sb_host_by_ip=sb_host_by_ip,
            topology=topology,
            device_name=device_name,
        )
        cache[cache_key] = layout
        return layout

    def _get_actor_resource_kwargs(self) -> dict[str, Any]:
        """Return Ray actor resource kwargs for the TPU platform.

        For vllm-torchtpu, we always use 1 TPU per worker similar to
        Multiprocexecutor.
        """
        device_key = current_platform.ray_device_key
        return {"num_gpus": 0, "resources": {device_key: 1.0}}

    def _validate_slice_placement(
        self,
        bundle_to_node_id: list[tuple[int, str, str]],
        dp_size: int,
        slice_world_size: int,
    ) -> tuple[list[dict[str, Any]], str | None, _SliceHostLayout]:
        """Validate placed bundles against one TPU slice before spawning actors."""
        ray_nodes = ray.nodes()
        target_slice_name = _resolve_target_slice_name(ray_nodes, bundle_to_node_id)
        # Verify an externally supplied DP PG shares the DP master's TPU slice.
        if (
            dp_size > 1
            and target_slice_name is not None
            and (master_ip := self.parallel_config.data_parallel_master_ip)
        ):
            master_slice = next(
                (
                    s
                    for node in ray_nodes
                    if node.get("Alive", True)
                    and node.get("NodeManagerAddress") == master_ip
                    and (s := get_tpu_slice_name_from_node(node)) is not None
                ),
                None,
            )
            if master_slice is not None and master_slice != target_slice_name:
                raise RuntimeError(
                    f"DP engine placed on TPU slice {target_slice_name!r}, "
                    f"while data_parallel_master_ip ({master_ip}) belongs to "
                    f"slice {master_slice!r}; all DP engines must run on "
                    "the same TPU slice."
                )

        slice_layout = self._resolve_slice_host_layout(
            current_platform.ray_device_key,
            target_slice_name,
            nodes=ray_nodes,
        )
        host_order = slice_layout.host_order
        slice_chips = sum(slice_layout.chips_per_host.values())
        # Multi-host and DP runs must span every chip in host_order; single-host
        # non-DP runs bypass this slice-size check.
        if (dp_size > 1 or len(host_order) > 1) and slice_chips != slice_world_size:
            if target_slice_name is not None:
                hint = (
                    "; pin placement group to a matching slice via "
                    "bundle_label_selector or SlicePlacementGroup"
                )
            elif len(host_order) > 1:
                hint = (
                    f"; label each slice with {_TPU_SLICE_NAME_LABEL!r} to "
                    "scope to one slice"
                )
            else:
                hint = ""
            raise ValueError(
                f"Expected {slice_world_size} chips (world_size={self.world_size}, "
                f"dp_size={dp_size}), but {_slice_scope(target_slice_name)} reports "
                f"{slice_chips} across {len(host_order)} hosts{hint}."
            )
        return ray_nodes, target_slice_name, slice_layout

    def _init_executor(self) -> None:
        """Initialize the RayDistributedExecutorV2 executor.

        NOTE(ranlihao): This method shares the exact same 10-step structure as
        vLLM's base RayExecutorV2._init_executor(). The main differences are:
          1. We use a custom, TPU-optimized placement group initialization.
          2. We construct and propagate a rich set of TorchTPU multi-host
             environment variables (e.g. RANK, LOCAL_RANK, WORLD_SIZE,
             TORCH_TPU_SLICEBUILDER_ADDRESSES, etc.) as part of the worker's
             env_vars.

        TODO: Eventually, we should add a hook in the upstream vLLM
        RayExecutorV2 to customize/extend the placement group creation and
        the worker env_vars. This will allow us to completely delete this
        duplicated _init_executor and reuse the upstream implementation.
        """
        self._finalizer = weakref.finalize(self, self.shutdown)
        self.is_failed = False
        self.failure_callback = None
        self.shutting_down = False
        self.shutdown_lock = threading.Lock()

        # Step 1: Initialize Ray cluster and retrieve placement group
        if ray is None:
            raise ImportError("Using Ray backend requires installation of ray.")

        tp_size, pp_size, pcp_size = self._get_parallel_sizes()
        assert self.world_size == tp_size * pp_size * pcp_size, (
            f"world_size ({self.world_size}) must be equal to the "
            f"tensor_parallel_size ({tp_size}) x pipeline"
            f"_parallel_size ({pp_size}) x prefill_context"
            f"_parallel_size ({pcp_size}). "
        )

        dp_size, dp_rank, slice_world_size = self._get_dp_geometry()
        if dp_size > 1 and pcp_size > 1:
            raise NotImplementedError(
                "Prefill context parallelism is not supported together with "
                "multihost data parallelism."
            )

        created_pg = self.parallel_config.placement_group is None
        self._initialize_ray_cluster()
        placement_group = self.parallel_config.placement_group
        # _initialize_ray_cluster sets the placement group or raises.
        assert placement_group is not None

        # Step 2: Build bundle assignments for worker rank placement while
        # respecting VLLM_RAY_BUNDLE_INDICES. If it specifies a complete 1:1
        # rank-to-bundle mapping (len == world_size), respect it; otherwise
        # fall back to all placement group bundles in slice host order. The
        # placement group holds only this engine's bundles, so these ranks are
        # per-engine; the slice-global view is resolved immediately below
        # (before Step 4/5) and exported to workers in Step 7.
        try:
            bundle_to_node_id = None
            if envs.VLLM_RAY_BUNDLE_INDICES:
                indices = [int(x) for x in envs.VLLM_RAY_BUNDLE_INDICES.split(",")]
                if len(indices) == self.world_size:
                    bundle_to_node_id = get_tpu_bundles_for_indices(
                        placement_group, indices
                    )
            explicit_order = bundle_to_node_id is not None
            if bundle_to_node_id is None:
                bundle_to_node_id = get_bundles_sorted_by_node(placement_group)

            # The target slice is read from the placed bundles, so its host
            # order exists only after validation. Ranks are assigned by
            # position, so reorder before _get_bundle_assignments.
            ray_nodes, target_slice_name, slice_layout = self._validate_slice_placement(
                bundle_to_node_id, dp_size, slice_world_size
            )
            if not explicit_order:
                bundle_to_node_id = _order_bundles_by_slice(
                    bundle_to_node_id, slice_layout.host_order
                )
            bundle_assignments = self._get_bundle_assignments(
                placement_group, bundle_to_node_id
            )
        except BaseException:
            if created_pg:
                try:
                    ray.util.remove_placement_group(placement_group)
                except Exception:
                    logger.warning(
                        "RayDistributedExecutorV2 | Failed to remove placement "
                        "group during init cleanup.",
                        exc_info=True,
                    )
                self.parallel_config.placement_group = None
            raise
        host_order = slice_layout.host_order
        chips_per_host = slice_layout.chips_per_host
        slice_chips = sum(chips_per_host.values())
        driver_node = ray.get_runtime_context().get_node_id()

        # Step 4: Create broadcast MessageQueue.
        # Workers on the driver node use shared memory; the rest use TCP.
        max_chunk_bytes = envs.VLLM_MQ_MAX_CHUNK_BYTES_MB * 1024 * 1024
        local_reader_ranks = [
            a["rank"] for a in bundle_assignments if a["node_id"] == driver_node
        ]
        self.rpc_broadcast_mq = MessageQueue(
            self.world_size,
            len(local_reader_ranks),
            local_reader_ranks=local_reader_ranks,
            max_chunk_bytes=max_chunk_bytes,
            connect_ip=ray.util.get_node_ip_address(),
        )
        scheduler_output_handle = self.rpc_broadcast_mq.export_handle()

        # Step 5: Spawn RayWorkerProc actors into PG bundles.
        # Use the standard RayWorkerProc.
        from vllm.v1.executor.ray_executor_v2 import RayWorkerProc

        self.ray_worker_handles: list[RayWorkerHandle] = []
        instance_id = self.vllm_config.instance_id

        # Collect driver env vars
        self.driver_env_vars = get_driver_env_vars(
            worker_specific_vars=WORKER_SPECIFIC_ENV_VARS
            | _TPU_WORKER_SPECIFIC_ENV_VARS,
        )

        runtime_env = self._build_runtime_env()
        resource_kwargs = self._get_actor_resource_kwargs()

        for bundle_idx in range(self.world_size):
            bundle = bundle_assignments[bundle_idx]
            is_driver_worker = self._is_driver_worker(bundle["rank"])
            is_driver_node = bundle["node_id"] == driver_node

            scheduling_strategy = PlacementGroupSchedulingStrategy(
                placement_group=placement_group,
                placement_group_bundle_index=bundle["bundle_id_idx"],
            )

            actor_name = build_actor_name(
                instance_id, bundle["rank"], tp_size, pp_size, pcp_size
            )
            if dp_size > 1:
                # Every DP engine spawns the same per-engine ranks, so the
                # upstream name is only unique once the DP rank is in it.
                actor_name = f"{actor_name}_dp{dp_rank}"

            actor = (
                ray.remote(RayWorkerProc)
                .options(
                    name=actor_name,
                    num_cpus=0,
                    **resource_kwargs,
                    scheduling_strategy=scheduling_strategy,
                    runtime_env=runtime_env,
                )
                .remote(
                    vllm_config=self.vllm_config,
                    rank=bundle["rank"],
                    input_shm_handle=scheduler_output_handle,
                    is_driver_worker=is_driver_worker,
                    is_driver_node=is_driver_node,
                )
            )

            handle = RayWorkerHandle(
                actor=cast(ActorHandle, actor),
                rank=bundle["rank"],
                local_rank=-1,  # Set in Step 7 after TPU ID discovery
                node_id=bundle["node_id"],
                bundle_id_idx=bundle["bundle_id_idx"],
            )
            self.ray_worker_handles.append(handle)

        # Step 6: Discover physical TPU IDs assigned to each worker via Ray.
        worker_node_and_physical_tpu_ids = ray.get(
            [
                h.actor.get_node_and_physical_gpu_ids.remote()
                for h in self.ray_worker_handles
            ]
        )

        node_physical_tpu_ids: dict[str, list[int]] = defaultdict(list)
        # vLLM slots its per-engine workers by local_rank into a list sized
        # world_size, so that index must stay within this engine. It is a
        # different quantity from the slice-local rank computed below, which
        # addresses the chips of the whole slice on a host.
        engine_node_workers: dict[str, list[int]] = defaultdict(list)
        for i, (node_id, physical_tpu_ids) in enumerate(
            worker_node_and_physical_tpu_ids
        ):
            engine_node_workers[node_id].append(i)
            node_physical_tpu_ids[node_id].extend(physical_tpu_ids)
        for node_id, physical_tpu_ids in node_physical_tpu_ids.items():
            node_physical_tpu_ids[node_id] = sorted(physical_tpu_ids)

        # Step 7: Prepare the environment variables for TorchTPU/XLA.
        # This includes construction of slice builder addresses, topology
        # lookup, and assigning rank/local_rank for the unified multi-host
        # slice. All of it is derived from the slice-wide assignment so that
        # every DP engine computes an identical view and merely reads different
        # entries out of it.

        # Slice-global rank of the first chip on each host.
        host_rank_offset: dict[str, int] = {}
        offset = 0
        for ip in host_order:
            host_rank_offset[ip] = offset
            offset += chips_per_host[ip]

        base_port = tpu_envs.TORCH_TPU_BASE_PORT
        preset_sb = (os.environ.get("TORCH_TPU_SLICEBUILDER_ADDRESSES") or "").strip()
        if preset_sb:
            expected_sb_count = sum(chips_per_host.values())
            sb_entries = [entry.strip() for entry in preset_sb.split(",")]
            if len(sb_entries) != expected_sb_count or any(not e for e in sb_entries):
                raise ValueError(
                    "Pre-set TORCH_TPU_SLICEBUILDER_ADDRESSES must contain "
                    f"{expected_sb_count} non-empty comma-separated entries "
                    f"(one per TPU device across {len(host_order)} host(s)), "
                    f"got {preset_sb!r}."
                )
            slicebuilder_addresses = ",".join(sb_entries)
            logger.info(
                "RayDistributedExecutorV2 | "
                "Preserving pre-set TORCH_TPU_SLICEBUILDER_ADDRESSES: %s",
                slicebuilder_addresses,
            )
        else:
            sb_addresses = [
                f"{slice_layout.sb_host_by_ip[ip]}:{base_port + chip}"
                for ip in host_order
                for chip in range(chips_per_host[ip])
            ]
            slicebuilder_addresses = ",".join(sb_addresses)
            logger.info(
                "RayDistributedExecutorV2 | "
                "Constructed TORCH_TPU_SLICEBUILDER_ADDRESSES: %s",
                slicebuilder_addresses,
            )

        node_rank_by_ip = {ip: rank for rank, ip in enumerate(host_order)}
        num_nodes = len(host_order)
        rendezvous = ray_rendezvous.validate(
            self.vllm_config, require_ray_backend=False
        )
        if dp_size > 1:
            master_addr = host_order[0]
            # Every worker of every DP engine joins one TorchTPU world, so the
            # rendezvous port must be agreed on without a side channel. The
            # slicebuilder ports occupy [base_port, base_port + chips per host)
            # so the first port past that range is free by construction.
            max_chips_per_host = max(chips_per_host.values())
            master_port = os.environ.get("TORCH_TPU_DP_MASTER_PORT") or str(
                base_port + max_chips_per_host
            )
        else:
            if (
                rendezvous.master_addr
                and num_nodes > 1
                and is_loopback_address(rendezvous.master_addr)
            ):
                raise ValueError(
                    f"additional_config.{ray_rendezvous.SECTION}.master_addr "
                    f"must not be a loopback address on a multi-host slice "
                    f"({num_nodes} hosts), got {rendezvous.master_addr!r}."
                )
            master_addr = rendezvous.master_addr or host_order[0]
            master_port = (
                str(rendezvous.master_port)
                if rendezvous.master_port
                else str(get_open_port())
            )

        driver_info = next((n for n in ray_nodes if n.get("NodeID") == driver_node), {})
        off_slice_driver = (
            target_slice_name is not None
            and get_tpu_slice_name_from_node(driver_info) != target_slice_name
        )
        # Derive topology from slice labels only for off-slice full-slice runs;
        # on-slice drivers keep their GKE/user TORCH_TPU_TOPOLOGY, and
        # mismatched or unlabeled runs fall back to get_tpu_multihost_topology.
        if (
            off_slice_driver
            and slice_layout.topology is not None
            and slice_chips == slice_world_size
        ):
            topology = slice_layout.topology
        else:
            # The topology describes the whole DP*TP slice, not this engine's
            # window of it, so it is keyed on slice_world_size.
            topology = get_tpu_multihost_topology(
                slice_world_size, device_name=slice_layout.device_name
            )
            if off_slice_driver:
                logger.warning(
                    "RayDistributedExecutorV2 | Off-slice driver falling back to "
                    "TORCH_TPU_TOPOLOGY=%s for %s (world_size=%d).",
                    topology,
                    _slice_scope(target_slice_name),
                    slice_world_size,
                )
        xprof_session_id = os.environ.get(
            "TORCH_TPU_XPROF_SESSION_ID", str(time.time_ns())
        )
        os.environ["TORCH_TPU_XPROF_SESSION_ID"] = xprof_session_id

        # Resolve every worker's slice placement before starting any of them,
        # so the whole-engine invariant below can be checked while a failure
        # is still just an exception rather than a half-initialized slice.
        slice_placements: list[tuple[int, int, int]] = []
        for i, (node_id, physical_ids) in enumerate(worker_node_and_physical_tpu_ids):
            assignment = bundle_assignments[i]
            if node_id != assignment["node_id"]:
                raise RuntimeError(
                    f"Worker {i} started on Ray node {node_id} but its bundle "
                    f"was placed on {assignment['node_id']}; the slice rank "
                    "to chip mapping would be wrong."
                )
            node_ip = assignment["node_ip"]
            # Ray hands each worker one chip; its physical index on the host is
            # what TorchTPU binds to, and it also places the worker in the
            # slice. Every engine derives this the same way from the cluster,
            # so no two DP engines can disagree about who owns which chip.
            if len(physical_ids) != 1:
                raise RuntimeError(
                    f"Worker {i} was assigned {physical_ids} chips; the TPU "
                    "executor requires exactly one chip per worker."
                )
            slice_local_rank = int(physical_ids[0])
            local_world_size = chips_per_host[node_ip]
            if not 0 <= slice_local_rank < local_world_size:
                raise RuntimeError(
                    f"Worker {i} got chip {slice_local_rank} on {node_ip}, "
                    f"which reports only {local_world_size} chips."
                )
            slice_placements.append(
                (
                    host_rank_offset[node_ip] + slice_local_rank,
                    slice_local_rank,
                    local_world_size,
                )
            )

        if dp_size > 1:
            # vLLM lays the DP*TP world out as
            # `arange(slice_world).reshape(-1, dp_size, pp, pcp, tp)`, so it
            # reads ranks [k*W, (k+1)*W) as one engine's TP group and the
            # stride-W ranks as one member per engine. Nothing enforces that
            # this engine's chips land on such a block: Ray hands out whatever
            # was free, and the slice rank follows the physical chip. The
            # engine placed on chips {1, 2} of a host would have its two
            # workers split across the TP groups of its neighbours, and every
            # collective from there on would mix two engines' activations
            # without any of them noticing. Model parallel group membership is
            # only correct on an aligned block, so require one.
            #
            # The labels may still permute -- the engine on the first block is
            # not necessarily dp_rank 0 -- but that is harmless, because both
            # expert sharding (FusedMoEParallelConfig, via
            # get_dp_group().rank_in_group) and the DP token counts
            # (uniform under EP lockstep) are read off group position rather
            # than data_parallel_rank.
            engine_ranks = sorted(rank for rank, _, _ in slice_placements)
            block_start = engine_ranks[0]
            if block_start % self.world_size != 0 or engine_ranks != list(
                range(block_start, block_start + self.world_size)
            ):
                raise RuntimeError(
                    f"DP rank {dp_rank} was placed on slice ranks "
                    f"{engine_ranks}, which is not an aligned block of "
                    f"{self.world_size}. vLLM would pair these workers with "
                    "another engine's when it builds the tensor parallel "
                    "groups. Free the slice and retry so Ray can hand each "
                    "engine a contiguous, aligned set of chips."
                )

        # Let rank 0 reserve its TCPStore on its own host, matching vLLM's
        # two-phase RayWorkerProc startup and avoiding a free-port race.
        distributed_init_method = ray.get(
            self.ray_worker_handles[0].actor.create_dist_init_method.remote()
        )

        # Initialize workers with correct environment variables and local_rank.
        init_worker_refs = []
        for i, (node_id, physical_ids) in enumerate(worker_node_and_physical_tpu_ids):
            assignment = bundle_assignments[i]
            node_ip = assignment["node_ip"]
            # Slot inside this engine, handed to vLLM.
            engine_local_rank = engine_node_workers[node_id].index(i)
            slice_rank, slice_local_rank, local_world_size = slice_placements[i]
            node_rank = node_rank_by_ip[node_ip]
            assigned_physical_tpu_ids = sorted(node_physical_tpu_ids[node_id])

            worker_env_vars = {
                "LOCAL_WORLD_SIZE": str(local_world_size),
                "NNODES": str(num_nodes),
                "NODE_RANK": str(node_rank),
                "TPU_NUM_HOSTS": str(num_nodes),
                "MASTER_ADDR": master_addr,
                "MASTER_PORT": master_port,
                "TORCH_TPU_TOPOLOGY": topology,
                "TORCH_TPU_XPROF_SESSION_ID": xprof_session_id,
                "TORCH_TPU_SLICEBUILDER_ADDRESSES": slicebuilder_addresses,
            }
            if dp_size > 1:
                # TPUWorker rebuilds MASTER_ADDR/PORT from the DP pair, and
                # TORCH_TPU_DP_SIZE is what makes get_dp_size() in the worker
                # agree with the slice the executor actually built.
                worker_env_vars.update(
                    {
                        "TORCH_TPU_DP_SIZE": str(dp_size),
                        "TORCH_TPU_DP_MASTER_ADDR": master_addr,
                        "TORCH_TPU_DP_MASTER_PORT": master_port,
                    }
                )
                worker_env_vars.update(
                    slice_binding_env(
                        rank=slice_rank,
                        local_rank=slice_local_rank,
                        world_size=slice_world_size,
                        local_world_size=local_world_size,
                    )
                )
            else:
                # TpuPlatform.ray_noset_device_env_vars stops Ray from writing
                # TPU_HOST_BOUNDS=1,1,1, which also stops Ray from setting
                # TPU_VISIBLE_CHIPS. Propagate Ray's allocated physical chip id
                # explicitly so sub-host placements (where engine_local_rank is
                # 0..) do not collide on chip 0.. in TPUWorker.init_device().
                worker_env_vars["TPU_VISIBLE_CHIPS"] = str(slice_local_rank)
                worker_env_vars["TPU_VISIBLE_DEVICES"] = str(slice_local_rank)
            self.ray_worker_handles[i].local_rank = engine_local_rank
            logger.info(
                "RayDistributedExecutorV2 | Worker rank=%d dp_rank=%d "
                "engine_local_rank=%d -> slice_rank=%d slice_local_rank=%d "
                "node=%s (node_rank=%d)",
                i,
                dp_rank,
                engine_local_rank,
                slice_rank,
                slice_local_rank,
                node_ip,
                node_rank,
            )
            # Print all environment variables that will be set on the worker
            combined_env = {**self.driver_env_vars, **worker_env_vars}
            logger.debug(
                "RayDistributedExecutorV2 | Worker %s (slice rank %s) "
                "environment variables: %s",
                i,
                slice_rank,
                combined_env,
            )
            init_worker_refs.append(
                self.ray_worker_handles[i].actor.initialize_worker.remote(
                    engine_local_rank,
                    worker_env_vars,
                    distributed_init_method,
                    self.driver_env_vars,
                    assigned_physical_gpu_ids=assigned_physical_tpu_ids,
                )
            )
        if len(node_physical_tpu_ids) == 1:
            node_id_0 = worker_node_and_physical_tpu_ids[0][0]
            self.vllm_config.parallel_config.assigned_physical_gpu_ids = sorted(
                node_physical_tpu_ids[node_id_0]
            )
        ray.get(init_worker_refs)

        # Step 8: Collect response MQ handles
        init_results = ray.get(
            [h.actor.wait_for_init.remote() for h in self.ray_worker_handles]
        )

        self.response_mqs: list[MessageQueue] = []
        for i, result in enumerate(init_results):
            if result["status"] != RayWorkerProc.READY_STR:
                raise RuntimeError(f"Worker {i} failed to initialize: {result}")
            self.response_mqs.append(
                MessageQueue.create_from_handle(result["handle"], 0)
            )

        # Step 9: Start run() before wait_until_ready() to avoid deadlock
        for handle in self.ray_worker_handles:
            handle.run()

        # Step 10: wait_until_ready() barrier
        self.rpc_broadcast_mq.wait_until_ready()
        for response_mq in self.response_mqs:
            response_mq.wait_until_ready()

        self.futures_queue = deque[FutureWrapper]()
        self._post_init_executor()

        self.start_worker_monitor()
        self.output_rank = self._get_output_rank()

    def _initialize_ray_cluster(self) -> None:
        """Initialize Ray and select this engine's placement group."""
        # Ray DP engine-core actors (DPMoEEngineCoreActor / EngineCoreActor)
        # construct the executor without going through EngineCoreProc.run_engine_core.
        configure_num_chips(self.vllm_config)
        # Check if placement group is already provided (e.g., by ray.serve.llm)
        if self.parallel_config.placement_group is not None:
            # _init_executor builds the slice from Ray's device counts on this
            # path too.
            _validate_driver_ray_tpu_device_count(current_platform.ray_device_key)
            logger.info(
                "Using existing placement group: %s",
                self.parallel_config.placement_group,
            )
            return

        if ray.is_initialized():
            logger.info("Ray is already initialized. Skipping Ray initialization.")
        else:
            logger.info("Connecting to Ray cluster via ray.init(address='auto').")
            ray.init(address="auto", ignore_reinit_error=True)

        device_str = current_platform.ray_device_key
        if not device_str:
            raise ValueError(
                f"current platform {current_platform.device_name} does not support ray."
            )

        pp_size = self.parallel_config.pipeline_parallel_size
        placement_group_specs: list[dict[str, float]] = []

        ray_nodes = ray.nodes()
        logger.info("RayDistributedExecutorV2 | ray_nodes=%s", ray_nodes)

        # Filter nodes that have the required TPU resource
        nodes_with_device = [
            n for n in ray_nodes if device_str in n.get("Resources", {})
        ]
        logger.info(
            "RayDistributedExecutorV2 | nodes_with_device=%s "
            "(filtered from %s total nodes)",
            len(nodes_with_device),
            len(ray_nodes),
        )

        _validate_driver_ray_tpu_device_count(device_str)

        current_node_id = ray.get_runtime_context().get_node_id()
        current_node_info = next(
            (n for n in ray_nodes if n.get("NodeID") == current_node_id), {}
        )
        target_slice_name = get_tpu_slice_name_from_node(current_node_info)

        dp_size, dp_rank, _ = self._get_dp_geometry()
        # Resolve slice layout before PG creation to scope or fail early.
        dp_layout = (
            self._resolve_slice_host_layout(
                device_str, target_slice_name, nodes=ray_nodes
            )
            if dp_size > 1
            else None
        )
        if pp_size == 1 and dp_layout is not None:
            # Pin each worker to a host in this engine's aligned block while
            # preserving one bundle per worker for VLLM_RAY_BUNDLE_INDICES.
            # The aligned-block check still covers chip assignment on a host.
            host_order, chips_per_host = dp_layout.host_order, dp_layout.chips_per_host
            block_start = dp_rank * self.parallel_config.world_size
            block_end = block_start + self.parallel_config.world_size
            offset = 0
            assigned = 0
            for node_ip in host_order:
                host_end = offset + chips_per_host[node_ip]
                overlap = max(
                    0,
                    min(block_end, host_end) - max(block_start, offset),
                )
                if overlap:
                    placement_group_specs.extend(
                        {
                            device_str: 1.0,
                            f"node:{node_ip}": 0.001,
                        }
                        for _ in range(overlap)
                    )
                    assigned += overlap
                offset = host_end
            if assigned != self.parallel_config.world_size:
                slice_hint = (
                    f" within {_slice_scope(target_slice_name)}; "
                    "all DP ranks must fit within one TPU slice"
                    if target_slice_name is not None
                    else ""
                )
                raise ValueError(
                    f"DP rank {dp_rank} could reserve only {assigned} of "
                    f"{self.parallel_config.world_size} devices from the "
                    f"slice host layout {chips_per_host}{slice_hint}."
                )
        elif pp_size == 1:
            # One bundle per device of *this engine*, as upstream
            # initialize_ray_cluster() does.
            placement_group_specs = [
                {device_str: 1.0} for _ in range(self.parallel_config.world_size)
            ]
        else:
            # One bundle per pipeline stage, sized to the stage's devices.
            # PACK fills a host before moving to the next, so consecutive
            # stages share a host whenever the stage size allows it.
            num_devices_per_pp_rank = self.parallel_config.world_size // pp_size
            placement_group_specs = [
                {device_str: num_devices_per_pp_rank} for _ in range(pp_size)
            ]

        if dp_size == 1:
            # Bind the first bundle to the current node (vLLM engine node).
            # Under DP every engine runs on the head node, so pinning would
            # crowd all of them onto it and split each engine's TP group
            # across hosts; upstream RayExecutorV2 never pins it.
            current_ip = get_ip()
            current_node_resource = current_node_info.get("Resources", {})
            if current_node_resource.get(device_str, 0) < 1:
                raise ValueError(
                    f"Current node has no {device_str} available. "
                    f"{current_node_resource=}. vLLM engine cannot start "
                    f"without {device_str}. Make sure you have at least 1 "
                    f"{device_str} available in a node {current_node_id=} "
                    f"{current_ip=}."
                )
            placement_group_specs[0][f"node:{current_ip}"] = 0.001

        logger.info(
            "RayDistributedExecutorV2 | placement_group_specs=%s (slice=%s)",
            placement_group_specs,
            target_slice_name,
        )

        # By default, Ray packs resources as much as possible. Each engine
        # owns its own group; Ray's resource accounting is what keeps DP
        # engines on disjoint chips.
        # Unlabeled clusters pass no selector.
        pg_kwargs: dict[str, Any] = {"strategy": "PACK"}
        if target_slice_name is not None:
            pg_kwargs["bundle_label_selector"] = [
                {_TPU_SLICE_NAME_LABEL: target_slice_name}
            ] * len(placement_group_specs)
        current_placement_group = ray.util.placement_group(
            placement_group_specs, **pg_kwargs
        )
        _wait_until_pg_ready(current_placement_group)

        assert current_placement_group is not None
        self.parallel_config.placement_group = current_placement_group

    def get_kv_cache_layer_configs(self) -> list[dict[str, KVCacheLayerConfig]]:
        configs = super().get_kv_cache_layer_configs()
        # Tolerates per-worker HBM measurement jitter exactly like
        # TpuMultiprocExecutor: build 155 died here on a 3-block spread
        # (6456..6459 at TP=32) when this path demanded exact agreement.
        adopt_worker_num_gpu_blocks_override(self)
        return configs

    def determine_available_memory(self) -> list[int]:
        available = super().determine_available_memory()
        adopt_worker_num_gpu_blocks_override(self)
        return available

    def initialize_from_config(self, kv_cache_configs: list[KVCacheConfig]) -> None:
        super().initialize_from_config(kv_cache_configs)
        # Per-shape H2D prewarm: each shape is its own collective_rpc call with
        # its own 60-second shm_broadcast window.  Workers that have no KV
        # offload spec return [] from get_kv_prewarm_shapes() — a no-op.
        shapes = self.collective_rpc("get_kv_prewarm_shapes")
        if not shapes or not shapes[0]:
            return
        for p in shapes[0]:
            self.collective_rpc("prewarm_kv_offload_shape", args=(p,))

    def compile_or_warm_up_model(self) -> Any:
        result = super().compile_or_warm_up_model()
        cpu_pinning.pin_engine_core(self.vllm_config)
        return result

    def _get_bundle_assignments(
        self,
        placement_group,
        bundle_to_node_id: list[tuple[int, str, str]],
    ) -> list[dict[str, Any]]:
        num_bundles = len(bundle_to_node_id)
        if num_bundles == 0 or self.world_size % num_bundles != 0:
            raise ValueError(
                f"world_size ({self.world_size}) must be divisible by "
                f"the number of placement group bundles ({num_bundles})."
            )
        workers_per_bundle = self.world_size // num_bundles
        bundle_assignments: list[dict[str, Any]] = []
        for rank in range(self.world_size):
            bundle_idx = rank // workers_per_bundle
            bundle_id_idx, node_id, node_ip = bundle_to_node_id[bundle_idx]
            bundle_assignments.append(
                {
                    "rank": rank,
                    "bundle_id_idx": bundle_id_idx,
                    "node_id": node_id,
                    "node_ip": node_ip,
                }
            )
        self.bundle_assignments = bundle_assignments
        return bundle_assignments
