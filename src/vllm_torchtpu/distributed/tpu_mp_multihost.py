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
"""TPU multi-host bootstrap for the vLLM `mp` (multiprocessing) executor.

vLLM has two independent mechanisms for spreading a deployment across
multiple hosts without Ray, and this module has a bootstrap function for
each:

  * `--nnodes N` (N>1): TP/PP/PCP sharded across hosts. Each host runs its
    own `vllm serve` process (headless on all but node 0) that spawns its
    local shard's workers via `TpuMultiprocExecutor`.
    See `prepare_mp_multihost_env`.
  * `--data-parallel-size` wider than `--data-parallel-size-local`: DP
    replicas sharded across hosts (vLLM's native hybrid-LB launch, secondary
    hosts pass `--data-parallel-start-rank`). `--nnodes` is not involved;
    each host again runs its own `vllm serve` process, but discovers its
    slice of DP ranks from data_parallel_size_local/data_parallel_start_rank.
    See `prepare_mp_multihost_dp_env`.

In both cases TorchTPU needs a handful of env vars describing the *whole*
multi-host ICI mesh before local workers are forked:

  * TORCH_TPU_SLICEBUILDER_ADDRESSES - "ip:port" for every worker on every
    host, ordered by increasing global rank, so all torch_tpu processes in
    the mesh can find each other. Mirrors the address list
    ray_distributed_executor_v2.py builds for the Ray backend.
  * TORCH_TPU_TOPOLOGY - ICI mesh shape for the full chip count, looked up
    the same way the Ray backend does (get_tpu_multihost_topology).

There is no Ray actor system here to query other hosts' IPs, so a
short-lived TCPStore rendezvous (host 0 is the store master) exchanges each
host's IP address. TORCH_TPU_XPROF_SESSION_ID must also match across hosts
for the profiler trace merge, so it rides along in the same rendezvous.

Both bootstrap functions are called from tpu_platform.py's
check_and_update_config rather than from TpuMultiprocExecutor._init_executor
(where the Ray backend does the equivalent setup) because the two backends
launch the headless node differently. Ray has no separate headless worker
process: one driver creates the placement group and actors across the whole
cluster from inside its executor, so "runs in _init_executor" and "runs
once, covering the whole cluster" are the same fact there. `mp` is not like
that: each host runs its own top-level `vllm serve` process, and the
headless node's run_headless() hardcodes vanilla
vllm.v1.executor.multiproc_executor.MultiprocExecutor rather than going
through parallel_config.distributed_executor_backend, so
TpuMultiprocExecutor._init_executor() never even runs there. Putting these
calls in check_and_update_config instead works because that hook fires
during VllmConfig construction identically on every node (leader and
headless), regardless of which executor class each one ends up
instantiating.
"""

import json
import os
import time
from collections.abc import Callable
from datetime import timedelta

import torch.distributed as dist
from vllm.utils.network_utils import get_ip

from vllm_torchtpu import envs

# For its SECTION name. tpu_multiport_dp imports dp_master_port_list from this
# module inside a function, not at its top, so the two form no import cycle.
from vllm_torchtpu.distributed import tpu_multiport_dp
from vllm_torchtpu.distributed.slicebuilder_hosts import (
    normalize_ip,
    resolve_local_slicebuilder_host,
    validate_slicebuilder_hosts,
)
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_DONE_SENTINEL = "_TORCH_TPU_MP_MULTIHOST_ENV_PREPARED"
_DP_DONE_SENTINEL = "_TORCH_TPU_MP_MULTIHOST_DP_ENV_PREPARED"
_RENDEZVOUS_TIMEOUT_S = 300

# The master's TCPStore server thread stops as soon as the TCPStore object is
# garbage-collected. Other hosts may still be reading keys from it after this
# process's rendezvous call returns (there's no signal for "everyone is
# done"), so keep the master's store alive for the process lifetime instead
# of letting it go out of scope.
_keepalive_stores: list = []


def _rendezvous_port(base_port: int) -> int:
    # A dedicated port next to the caller's own coordination port so this
    # doesn't collide with vLLM's own rendezvous on the same address.
    override = envs.TORCH_TPU_MP_RENDEZVOUS_PORT
    if override is not None:
        return override
    return int(base_port) + 1


def _validate_shared_slicebuilder_hosts(
    host_ips: list[str], raw_sb_hosts: list[str]
) -> list[str]:
    """Validate slicebuilder hosts when multiple DP peers share each host.

    All peers sharing a canonical host IP must publish the same slicebuilder
    host. Distinct hosts are then checked via ``validate_slicebuilder_hosts``
    so IPv6 hostname rules, non-duplication across hosts, and DNS resolution
    still apply identically to one-peer-per-host runs.
    """
    unique_ips: list[str] = []
    unique_raw_sb: list[str] = []
    host_slot: dict[str, int] = {}
    for rank, (ip, raw_sb) in enumerate(zip(host_ips, raw_sb_hosts)):
        canon_ip = normalize_ip(ip)
        sb = raw_sb.strip()
        slot = host_slot.get(canon_ip)
        if slot is None:
            host_slot[canon_ip] = len(unique_ips)
            unique_ips.append(ip)
            unique_raw_sb.append(sb)
        elif unique_raw_sb[slot].rstrip(".").lower() != sb.rstrip(".").lower():
            raise ValueError(
                f"Multi-port DP peers on host {ip!r} published inconsistent "
                f"slicebuilder hosts: {unique_raw_sb[slot]!r} vs {raw_sb!r} "
                f"(at dp_rank={rank})."
            )
    validated = validate_slicebuilder_hosts(unique_ips, unique_raw_sb)
    return [validated[host_slot[normalize_ip(ip)]] for ip in host_ips]


def _rendezvous_hosts(
    *,
    num_peers: int,
    peer_index: int,
    master_addr: str,
    port: int,
    key_prefix: str,
    check_host_ips: Callable[[list[str]], None] | None = None,
    allow_shared_hosts: bool = False,
) -> tuple[list[str], list[str], str]:
    """Exchange each peer's IP, slicebuilder host, and xprof session id via TCPStore.

    Returns (host_ips, sb_hosts, xprof_session_id) ordered by peer_index.
    ``check_host_ips``, when given, sees host_ips before the slicebuilder
    hosts are validated, so a caller can refuse a layout in its own terms
    before the generic duplicate-host error.
    """
    is_master = peer_index == 0
    store = dist.TCPStore(
        host_name=master_addr,
        port=port,
        world_size=num_peers,
        is_master=is_master,
        timeout=timedelta(seconds=_RENDEZVOUS_TIMEOUT_S),
    )
    if is_master:
        # Keep the server thread alive; see module-level comment.
        _keepalive_stores.append(store)

    local_ip = get_ip()
    local_sb_host = resolve_local_slicebuilder_host(local_ip)
    store.set(f"{key_prefix}_ip_{peer_index}", local_ip)
    store.set(f"{key_prefix}_sb_host_{peer_index}", local_sb_host)
    if is_master:
        store.set(f"{key_prefix}_xprof_session_id", str(time.time_ns()))

    ip_keys = [f"{key_prefix}_ip_{i}" for i in range(num_peers)]
    sb_host_keys = [f"{key_prefix}_sb_host_{i}" for i in range(num_peers)]
    wait_keys = ip_keys + sb_host_keys + [f"{key_prefix}_xprof_session_id"]
    store.wait(wait_keys, timedelta(seconds=_RENDEZVOUS_TIMEOUT_S))
    host_ips = [store.get(key).decode() for key in ip_keys]
    if check_host_ips is not None:
        check_host_ips(host_ips)
    raw_sb_hosts = [store.get(key).decode() for key in sb_host_keys]
    if allow_shared_hosts:
        sb_hosts = _validate_shared_slicebuilder_hosts(host_ips, raw_sb_hosts)
    else:
        sb_hosts = validate_slicebuilder_hosts(host_ips, raw_sb_hosts)
    xprof_session_id = store.get(f"{key_prefix}_xprof_session_id").decode()
    return host_ips, sb_hosts, xprof_session_id


def prepare_mp_multihost_env(parallel_config) -> None:
    """Set TORCH_TPU_* env vars for a genuine multi-host `mp` backend run.

    No-op unless `--nnodes` > 1. Idempotent per-process so it is safe to call
    more than once (e.g. if check_and_update_config runs again for a
    per-engine config copy). See the module docstring for why this is
    called from check_and_update_config rather than _init_executor.
    """
    nnodes = parallel_config.nnodes
    if nnodes <= 1:
        return

    if os.environ.get(_DONE_SENTINEL) == str(nnodes):
        return

    node_rank = parallel_config.node_rank
    local_world_size = parallel_config.local_world_size
    total_chips = local_world_size * nnodes
    master_addr = parallel_config.master_addr
    # Native PjRt validates this endpoint independently of vLLM's c10d
    # FileStore. Every host already agrees on the configured master pair.
    os.environ.setdefault("MASTER_ADDR", master_addr)
    os.environ.setdefault("MASTER_PORT", str(parallel_config.master_port))
    rendezvous_port = _rendezvous_port(parallel_config.master_port)

    logger.info(
        "TPU mp multihost: rendezvousing node_rank=%d/%d "
        "local_world_size=%d master_addr=%s rendezvous_port=%d",
        node_rank,
        nnodes,
        local_world_size,
        master_addr,
        rendezvous_port,
    )

    host_ips, sb_hosts, xprof_session_id = _rendezvous_hosts(
        num_peers=nnodes,
        peer_index=node_rank,
        master_addr=master_addr,
        port=rendezvous_port,
        key_prefix="tpu_mp_nnodes",
    )

    # Same construction as ray_distributed_executor_v2.py: one address per chip,
    # ordered by (host, local_rank), spanning every host in the slice.
    base_port = envs.TORCH_TPU_BASE_PORT
    sb_addresses = [
        f"{sb_host}:{base_port + local_rank}"
        for sb_host in sb_hosts
        for local_rank in range(local_world_size)
    ]
    os.environ["TORCH_TPU_SLICEBUILDER_ADDRESSES"] = ",".join(sb_addresses)

    # Lazy import: tpu_platform.py imports this module from inside
    # check_and_update_config to avoid a top-level circular import. Mirrors
    # the lookup ray_distributed_executor_v2.py uses for the Ray backend.
    from vllm_torchtpu.platforms.tpu_platform import get_tpu_multihost_topology

    topology = get_tpu_multihost_topology(total_chips)
    os.environ["TORCH_TPU_TOPOLOGY"] = topology
    os.environ["TPU_NUM_HOSTS"] = str(nnodes)
    os.environ["NODE_RANK"] = str(node_rank)
    os.environ["TORCH_TPU_XPROF_SESSION_ID"] = xprof_session_id
    os.environ[_DONE_SENTINEL] = str(nnodes)

    logger.info(
        "TPU mp multihost: node_rank=%d host_ips=%s "
        "TORCH_TPU_SLICEBUILDER_ADDRESSES=%s TORCH_TPU_TOPOLOGY=%s",
        node_rank,
        host_ips,
        os.environ["TORCH_TPU_SLICEBUILDER_ADDRESSES"],
        topology,
    )


def local_tpu_worker_count(parallel_config) -> int:
    """Number of TPU worker processes this engine owns on the local host."""
    return parallel_config.data_parallel_size_local * parallel_config.local_world_size


def dp_master_port_list(data_parallel_rpc_port: int) -> list[int]:
    """vLLM's DP group ports (``ParallelConfig._data_parallel_master_port_list``)
    computed from ``--data-parallel-rpc-port`` alone: ``rpc_port + 100`` to
    ``rpc_port + 104``. Every process that builds its own ParallelConfig from
    the same arguments gets the same five ports. A new list on every call:
    vLLM pops ports off it."""
    return [data_parallel_rpc_port + 100 + i for i in range(5)]


def prepare_mp_multihost_dp_env(parallel_config, total_chips: int) -> bool:
    """Set TORCH_TPU_* env vars for genuine multi-host DP without Ray.

    vLLM's native multi-node DP launch (`--data-parallel-size` wider than
    `--data-parallel-size-local`, secondary hosts passing
    `--data-parallel-start-rank`) is a separate multi-node mechanism from
    `--nnodes` -- see the module docstring. check_and_update_config's
    single-host DP branch otherwise sizes the TorchTPU bootstrap by the
    *global* data_parallel_size via _prepare_singlehost_tpu_env, which
    assumes every DP replica lives on this one host; that breaks the moment
    a host only owns a slice of the DP ranks.

    Returns False (no-op) unless this host only owns a subset of the DP
    replicas, so the caller can fall back to _prepare_singlehost_tpu_env for
    the genuinely-single-host case. Idempotent per-process.
    """
    dp_size = parallel_config.data_parallel_size
    dp_size_local = parallel_config.data_parallel_size_local
    if dp_size_local <= 0 or dp_size_local >= dp_size:
        return False
    if dp_size % dp_size_local != 0:
        raise ValueError(
            f"data_parallel_size ({dp_size}) must be a multiple of "
            f"data_parallel_size_local ({dp_size_local}) for multi-host DP."
        )

    # Each host's `vllm serve` process picks its own random DP-init ports via
    # ParallelConfig.__post_init__ -> get_open_ports_list():
    # https://github.com/vllm-project/vllm/blob/bb4b448f9896cf3f5607bd5ed4b35b29cd866a6b/vllm/config/parallel.py#L881
    # With no coordination between hosts, those picks can disagree and hang
    # vLLM's DP-wide collectives. This is a known upstream race, not
    # TPU-specific: https://github.com/vllm-project/vllm/issues/28498.
    # Work around it by overwriting the list with ports computed identically
    # on every host from data_parallel_rpc_port (already CLI-identical), so
    # every host agrees without needing coordination of its own.
    parallel_config._data_parallel_master_port_list = dp_master_port_list(
        parallel_config.data_parallel_rpc_port
    )

    if os.environ.get(_DP_DONE_SENTINEL) == str(dp_size):
        return True

    num_hosts = dp_size // dp_size_local
    # data_parallel_rank on this top-level config is data_parallel_start_rank
    # (0 on the head node, --data-parallel-start-rank on secondary nodes),
    # i.e. the first global DP rank this host owns.
    node_index = parallel_config.data_parallel_rank // dp_size_local
    master_addr = parallel_config.data_parallel_master_ip
    rendezvous_port = _rendezvous_port(parallel_config.data_parallel_rpc_port)

    logger.info(
        "TPU mp multihost DP: rendezvousing node_index=%d/%d "
        "data_parallel_size_local=%d master_addr=%s rendezvous_port=%d",
        node_index,
        num_hosts,
        dp_size_local,
        master_addr,
        rendezvous_port,
    )

    def refuse_repeated_hosts(host_ips: list[str]) -> None:
        # Every peer of this rendezvous must be its own host, or the address
        # list below names the same ip:port for more than one device. The ranks
        # of a --data-parallel-multi-port-external-lb server reach this function
        # as one-rank peers on one host when the multi-port option is off.
        # Checked inside the rendezvous, before its slicebuilder-host check,
        # which refuses the same layout without naming the option.
        repeated = sorted({ip for ip in host_ips if host_ips.count(ip) > 1})
        if repeated:
            option = json.dumps({tpu_multiport_dp.SECTION: {"enabled": True}})
            multihost_option = json.dumps(
                {tpu_multiport_dp.SECTION: {"enabled": True, "multihost": True}}
            )
            raise ValueError(
                f"Multi-host DP needs each of its {num_hosts} DP slices "
                f"(--data-parallel-size-local {dp_size_local}) on its own host, "
                f"but the hosts reported {host_ips}, with {repeated} more than "
                "once. For the DP ranks of a --data-parallel-multi-port-external-lb "
                f"server on one host, pass --additional-config '{option}' "
                f"(or '{multihost_option}' across multiple hosts)."
            )

    host_ips, sb_hosts, xprof_session_id = _rendezvous_hosts(
        num_peers=num_hosts,
        peer_index=node_index,
        master_addr=master_addr,
        port=rendezvous_port,
        key_prefix="tpu_mp_dp",
        check_host_ips=refuse_repeated_hosts,
    )

    # One address per local chip on each host (world_size per DP replica x
    # data_parallel_size_local replicas here), ordered by (host, local
    # slot). This matches the global-rank order tpu_rank_binding.py computes
    # for DP workers (dp_rank * world_size + rank), since data_parallel_rank
    # increases in host-major order under --data-parallel-start-rank.
    local_chip_count = local_tpu_worker_count(parallel_config)
    base_port = envs.TORCH_TPU_BASE_PORT
    sb_addresses = [
        f"{sb_host}:{base_port + local_slot}"
        for sb_host in sb_hosts
        for local_slot in range(local_chip_count)
    ]
    os.environ["TORCH_TPU_SLICEBUILDER_ADDRESSES"] = ",".join(sb_addresses)

    from vllm_torchtpu.platforms.tpu_platform import get_tpu_multihost_topology

    topology = get_tpu_multihost_topology(total_chips)
    os.environ["TORCH_TPU_TOPOLOGY"] = topology
    os.environ["TORCH_TPU_XPROF_SESSION_ID"] = xprof_session_id
    os.environ[_DP_DONE_SENTINEL] = str(dp_size)

    logger.info(
        "TPU mp multihost DP: node_index=%d host_ips=%s "
        "TORCH_TPU_SLICEBUILDER_ADDRESSES=%s TORCH_TPU_TOPOLOGY=%s",
        node_index,
        host_ips,
        os.environ["TORCH_TPU_SLICEBUILDER_ADDRESSES"],
        topology,
    )
    return True


def prepare_mp_multihost_multiport_dp_env(
    parallel_config,
    total_chips: int,
    *,
    rendezvous_port: int,
) -> bool:
    """Rendezvous all multi-port external-LB DP ranks across hosts.

    Bring-up only until validated end-to-end on multi-host TPU hardware.

    Unlike ``prepare_mp_multihost_dp_env`` (one process per host), each
    ``--data-parallel-multi-port-external-lb`` child owns a single DP rank
    (``data_parallel_size_local == 1``) and multiple children may share each
    host. All ``data_parallel_size`` children join one TCPStore rendezvous
    keyed by global ``data_parallel_rank``; grouping by canonical host IP
    verifies that every host runs the same number of DP ranks (as required by
    symmetric Cloud TPU slices and ``torch_tpu``'s ICI topology) and derives
    per-host local slots so sibling ranks get disjoint slicebuilder ports and
    chips.

    Returns True when the slice spans multiple hosts (and ``TORCH_TPU_TOPOLOGY``
    was populated here so the caller skips single-host PCI topology probing),
    or False when every rank landed on one host. Idempotent per process via
    ``_DP_DONE_SENTINEL``.
    """
    dp_size = parallel_config.data_parallel_size
    dp_rank = parallel_config.data_parallel_rank
    per_rank_world = parallel_config.world_size
    if os.environ.get(_DP_DONE_SENTINEL) == str(dp_size):
        sb_env = os.environ.get("TORCH_TPU_SLICEBUILDER_ADDRESSES", "")
        addrs = [a for a in sb_env.split(",") if a]
        unique_hosts = {addr.rsplit(":", 1)[0] for addr in addrs[::per_rank_world]}
        return len(unique_hosts) > 1

    master_addr = parallel_config.data_parallel_master_ip
    logger.info(
        "TPU mp multihost multi-port DP: rendezvousing dp_rank=%d/%d "
        "per_rank_world=%d master_addr=%s rendezvous_port=%d",
        dp_rank,
        dp_size,
        per_rank_world,
        master_addr,
        rendezvous_port,
    )

    host_ips, sb_hosts, xprof_session_id = _rendezvous_hosts(
        num_peers=dp_size,
        peer_index=dp_rank,
        master_addr=master_addr,
        port=rendezvous_port,
        key_prefix="tpu_mp_multiport_dp",
        allow_shared_hosts=True,
    )

    host_ranks: dict[str, list[int]] = {}
    for rank, ip in enumerate(host_ips):
        host_ranks.setdefault(normalize_ip(ip), []).append(rank)

    ranks_per_host = {len(ranks) for ranks in host_ranks.values()}
    if len(ranks_per_host) != 1:
        raise ValueError(
            "Multi-host multi-port DP requires the same number of DP ranks on "
            f"every host, but the rendezvous reported ranks per host: {host_ranks}."
        )

    base_port = envs.TORCH_TPU_BASE_PORT
    sb_addresses: list[str] = []
    for rank, (ip, sb_host) in enumerate(zip(host_ips, sb_hosts)):
        local_dp_rank = host_ranks[normalize_ip(ip)].index(rank)
        slot_base = local_dp_rank * per_rank_world
        sb_addresses.extend(
            f"{sb_host}:{base_port + slot_base + local_rank}"
            for local_rank in range(per_rank_world)
        )
    os.environ["TORCH_TPU_SLICEBUILDER_ADDRESSES"] = ",".join(sb_addresses)
    os.environ["TORCH_TPU_XPROF_SESSION_ID"] = xprof_session_id

    num_hosts = len(host_ranks)
    if num_hosts > 1:
        from vllm_torchtpu.platforms.tpu_platform import get_tpu_multihost_topology

        os.environ["TORCH_TPU_TOPOLOGY"] = get_tpu_multihost_topology(total_chips)
    os.environ[_DP_DONE_SENTINEL] = str(dp_size)

    my_ranks = host_ranks[normalize_ip(host_ips[dp_rank])]
    logger.info(
        "TPU mp multihost multi-port DP: dp_rank=%d local_dp_rank=%d/%d "
        "num_hosts=%d TORCH_TPU_SLICEBUILDER_ADDRESSES=%s TORCH_TPU_TOPOLOGY=%s",
        dp_rank,
        my_ranks.index(dp_rank),
        len(my_ranks),
        num_hosts,
        os.environ["TORCH_TPU_SLICEBUILDER_ADDRESSES"],
        os.environ.get("TORCH_TPU_TOPOLOGY", "<single-host>"),
    )
    return num_hosts > 1
