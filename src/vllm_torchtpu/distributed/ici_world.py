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
"""The slice-wide Raiden P2P group, independent of each vLLM model world."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import timedelta
from typing import TYPE_CHECKING, Any

from vllm import envs as vllm_envs

from vllm_torchtpu import envs
from vllm_torchtpu.distributed.kv_transfer.connector_names import (
    RAIDEN_PD_CONNECTOR_NAMES,
)
from vllm_torchtpu.env_override import experimental_libtpu_init_args
from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    import torch.distributed as dist
    from vllm.config import VllmConfig

logger = init_logger(__name__)


def ici_transport_enabled() -> bool:
    return envs.TPU_KV_RESHARD_TRANSPORT.lower() == "ici"


@dataclass(frozen=True)
class IciPlacement:
    rank: int
    role_size: int
    engine_size: int
    engine_rank: int
    local_rank: int
    local_size: int
    host_index: int
    host_count: int
    store_host: str
    store_port: int

    def worker_env(self) -> dict[str, str]:
        return {
            "RANK": str(self.rank),
            "WORLD_SIZE": str(2 * self.role_size),
            "NODE_RANK": str(self.host_index),
            "TPU_NUM_HOSTS": str(self.host_count),
            "LOCAL_RANK": str(self.local_rank),
            "LOCAL_WORLD_SIZE": str(self.local_size),
            # A pod-wide device-path list otherwise wins over chip binding.
            "TPU_VISIBLE_DEVICE_PATHS": "",
            "TPU_VISIBLE_CHIPS": str(self.local_rank),
            "TPU_VISIBLE_DEVICES": str(self.local_rank),
            "MASTER_ADDR": self.store_host,
        }


def ici_placement(config: VllmConfig, tp_rank: int = 0) -> IciPlacement:
    """Validate a role's config before any worker joins the slice."""
    pc, kv = config.parallel_config, config.kv_transfer_config
    if (
        kv is None
        or kv.kv_connector not in RAIDEN_PD_CONNECTOR_NAMES
        or kv.kv_role not in ("kv_producer", "kv_consumer")
    ):
        raise ValueError("ICI requires one TPURaidenConnector producer or consumer")
    shape = (
        pc.data_parallel_size,
        pc.tensor_parallel_size,
        pc.decode_context_parallel_size,
        pc.enable_expert_parallel,
    )
    if (
        shape not in ((1, 1, 1, False), (4, 2, 2, True))
        or pc.data_parallel_size_local != pc.data_parallel_size
        or pc.world_size != pc.tensor_parallel_size
        or pc.pipeline_parallel_size != 1
        or pc.prefill_context_parallel_size != 1
        or pc.nnodes != 1
        or pc.enable_elastic_ep
        or envs.TPU_MULTIHOST_BACKEND == "ray"
        or int(os.getenv("TORCH_TPU_DP_SIZE", "0")) not in (0, pc.data_parallel_size)
    ):
        raise ValueError(
            "ICI requires single-worker replicas or a local DP4 x TP2/DCP2 "
            "role with EP enabled, PP=PCP=nnodes=1 and the mp executor"
        )
    if vllm_envs.VLLM_DISTRIBUTED_USE_SPLIT_GROUP:
        raise ValueError("ICI requires VLLM_DISTRIBUTED_USE_SPLIT_GROUP=0")
    flags = [
        flag
        for flag in experimental_libtpu_init_args()
        if flag.split("=")[0] == "--xla_jf_emit_global_barrier_at_start"
    ]
    if flags != ["--xla_jf_emit_global_barrier_at_start=false"]:
        raise ValueError(
            "ICI requires --xla_jf_emit_global_barrier_at_start=false "
            "in LIBTPU_INIT_ARGS for independent engine steps"
        )
    if envs.MEGASCALE_NUM_SLICES != 1:
        raise ValueError("ICI requires all workers on one physical slice")
    if vllm_envs.VLLM_WORKER_MULTIPROC_METHOD != "spawn":
        raise ValueError(
            "ICI requires VLLM_WORKER_MULTIPROC_METHOD=spawn so worker "
            "rank and device binding take effect before torch_tpu import"
        )
    if envs.TORCH_TPU_DEVICES_PER_HOST > 1:
        raise ValueError(
            "Unset TORCH_TPU_DEVICES_PER_HOST for ICI. Each vLLM replica "
            "has a separate parent and cannot share a parent-PID store"
        )
    if not os.getenv("TORCH_TPU_TOPOLOGY") or not os.getenv("MASTER_PORT"):
        raise ValueError(
            "ICI requires the full TORCH_TPU_TOPOLOGY and a shared "
            "native bootstrap MASTER_PORT"
        )
    if (
        envs.VLLM_TPU_DEVICE_ORDER
        or envs.DEBUG_TPU_LOCAL_RANK_OFFSET
        or envs.TPU_LOCAL_RANK_OFFSET
    ):
        raise ValueError(
            "ICI derives device placement from the slicebuilder order; "
            "clear local rank offsets and VLLM_TPU_DEVICE_ORDER"
        )
    addresses = os.getenv("TORCH_TPU_SLICEBUILDER_ADDRESSES", "").split(",")
    if len(addresses) % 2 or len(set(addresses)) != len(addresses):
        raise ValueError(
            "ICI needs an even number of unique slicebuilder host:port "
            "addresses, producers followed by consumers"
        )
    hosts = []
    for address in addresses:
        host, sep, port = address.partition(":")
        if not (host and sep and port.isdecimal() and 0 < int(port) <= 65535):
            raise ValueError(f"Invalid ICI slicebuilder address {address!r}")
        hosts.append(host)
    role_size = len(addresses) // 2
    extra = kv.kv_connector_extra_config
    index = int(extra.get("ici_replica_index", 0))
    if not 0 <= index < role_size:
        raise ValueError(f"ici_replica_index={index} outside role size {role_size}")
    engine_size = pc.data_parallel_size * pc.tensor_parallel_size
    dp_rank = pc.data_parallel_index
    if (
        not 0 <= tp_rank < pc.tensor_parallel_size
        or not 0 <= dp_rank < pc.data_parallel_size
    ):
        raise ValueError(f"Invalid ICI model rank dp={dp_rank}, tp={tp_rank}")
    engine_rank = dp_rank * pc.tensor_parallel_size + tp_rank
    offset = 0 if kv.is_kv_producer else role_size
    if engine_size > 1:
        if role_size != engine_size or index != 0:
            raise ValueError(
                "ICI DP4 x TP2 needs eight addresses per role and "
                "ici_replica_index=0; vLLM supplies each worker's DP and TP ranks"
            )
        if len(set(hosts[offset : offset + role_size])) != 1:
            raise ValueError("All eight workers of an ICI DP4 x TP2 role must be local")
    rank = offset + index + engine_rank
    store_port = int(extra.get("ici_store_port", 29750))
    if (
        not 0 < store_port <= 65535
        or store_port == int(os.environ["MASTER_PORT"])
        or f"{hosts[0]}:{store_port}" in addresses
    ):
        raise ValueError("ici_store_port needs an independent TCP port on slice rank 0")
    host = hosts[rank]
    unique_hosts = list(dict.fromkeys(hosts))
    return IciPlacement(
        rank,
        role_size,
        engine_size,
        engine_rank,
        hosts[:rank].count(host),
        hosts.count(host),
        unique_hosts.index(host),
        len(unique_hosts),
        hosts[0],
        store_port,
    )


@dataclass(frozen=True)
class IciWorld:
    # Pinned tpu_dist pybind backend exposing experimental_send/recv.
    group: Any
    store: dist.Store
    rank: int
    role_size: int
    engine_size: int = 1
    engine_rank: int = 0

    @property
    def peer_rank(self) -> int:
        return (self.rank + self.role_size) % (2 * self.role_size)


_world: IciWorld | None = None


def _create_slice_group(
    store: dist.Store, rank: int, size: int, timeout: timedelta
) -> Any:
    from torch_tpu._internal.distributed import tpu_distributed

    return tpu_distributed.create_process_group(store, rank, size, timeout)


def init_ici_world(
    config: VllmConfig, tp_rank: int = 0, *, backend: str = "tpu_dist"
) -> IciPlacement:
    """Form the native slice group before vLLM initializes its model group."""
    import torch.distributed as dist

    global _world
    if _world is not None or dist.is_initialized():
        raise RuntimeError("ICI must bootstrap once in a fresh vLLM worker process")
    layout = ici_placement(config, tp_rank)
    expected = layout.worker_env()
    if not expected.items() <= os.environ.items():
        raise RuntimeError("ICI worker did not inherit its slice rank/device binding")
    timeout = timedelta(
        seconds=config.parallel_config.distributed_timeout_seconds or 300
    )
    size = 2 * layout.role_size
    store = dist.TCPStore(
        layout.store_host,
        layout.store_port,
        size,
        layout.rank == 0,
        timeout,
        wait_for_workers=False,
    )
    identity = json.dumps(
        (
            os.environ["TORCH_TPU_SLICEBUILDER_ADDRESSES"],
            os.environ["TORCH_TPU_TOPOLOGY"],
            os.environ["MASTER_PORT"],
            layout.engine_size,
            config.parallel_config.enable_eplb,
        )
    )
    if store.compare_set("placement", "", identity) != identity.encode():
        raise RuntimeError(
            "ICI workers disagree on slicebuilder order, topology, MASTER_PORT "
            "or model group configuration"
        )
    if store.add(f"joined/{layout.rank}", 1) != 1:
        raise RuntimeError(f"Duplicate ICI slice rank {layout.rank}")
    store.wait([f"joined/{rank}" for rank in range(size)], timeout)
    # The first native group discovers the slice-wide rank-to-device map.
    group = _create_slice_group(
        dist.PrefixStore("p2p", store), layout.rank, size, timeout
    )
    if layout.engine_size > 1:
        # Native tpu_dist subgroup construction unwraps PrefixStores to
        # rendezvous *all* slice ranks, then partitions them by full prefix.
        # Every model subgroup must therefore inherit the SAME root store,
        # with each role starting from a distinct prefix. A role's c10d world
        # now has ordinary 0..7 rank semantics, including subsequent new_group.
        base = layout.rank - layout.engine_rank
        dist.init_process_group(
            backend,
            store=dist.PrefixStore(f"model/{base}", store),
            rank=layout.engine_rank,
            world_size=layout.engine_size,
            timeout=timeout,
        )
    _world = IciWorld(
        group,
        dist.PrefixStore("raiden", store),
        layout.rank,
        layout.role_size,
        layout.engine_size,
        layout.engine_rank,
    )
    logger.info(
        "Raiden ICI ready: slice rank=%d/%d model rank=%d/%d local device=%d",
        layout.rank,
        size,
        layout.engine_rank,
        layout.engine_size,
        layout.local_rank,
    )
    return layout


def ici_model_devices() -> tuple[int, ...] | None:
    """Physical device assignment embedded in this role's compiled kernels."""
    if _world is None:
        return None  # Frontend config hashing runs before the worker exists.
    from torch_tpu._internal.distributed import tpu_distributed

    devices = tpu_distributed.rank_to_device_id(_world.group)
    base = _world.rank - _world.engine_rank
    return tuple(int(device) for device in devices[base : base + _world.engine_size])


def verify_ici_model_world() -> None:
    """Verify role-relative rank and complete mesh before loading weights."""
    import torch.distributed as dist
    from torch_tpu._internal.distributed.device_mesh import get_device_assignment

    world = get_ici_world()
    expected = ici_model_devices()
    actual = tuple(get_device_assignment())
    if (
        dist.get_rank() != world.engine_rank
        or dist.get_world_size() != world.engine_size
        or expected != actual
        or len(set(actual)) != world.engine_size
    ):
        raise RuntimeError(
            f"ICI expected model rank={world.engine_rank}/{world.engine_size} "
            f"devices={expected}, got rank={dist.get_rank()}/{dist.get_world_size()} "
            f"devices={actual}"
        )


def get_ici_world() -> IciWorld:
    if _world is None:
        raise RuntimeError("Raiden ICI slice group is not initialized in this worker")
    return _world
