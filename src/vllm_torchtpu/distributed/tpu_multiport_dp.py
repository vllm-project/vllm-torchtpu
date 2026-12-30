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
"""TPU support for vLLM's single-host and multi-host multi-port DP launch.

``vllm serve --data-parallel-multi-port-external-lb`` starts a DPSupervisor
that spawns one API server per local DP rank (ports ``--port + r``). Each
child is an external-LB rank: ``data_parallel_size = N``,
``data_parallel_rank = r``, ``data_parallel_size_local = 1`` and
``--device-ids [local_r*tp*pp, (local_r+1)*tp*pp)``. Its engine core is
started with ``local_dp_rank = 0``.

On TPU that shape is ambiguous. ``dp_size_local < dp_size`` is how this
package recognises DP spread across hosts (``prepare_mp_multihost_dp_env``),
and every engine reporting local DP rank 0 pins every engine's workers to the
first chips. When multiple ranks share a host and expert parallelism couples
all ``N * TP`` workers into one ``torch_tpu`` world, they also need to agree
on the slice bootstrap: one DP master port and one slicebuilder address list.

vLLM builds no VllmConfig in the supervisor process, so no platform hook runs
there, and a child's arguments do not say which siblings share its host.
Opting in with ``--additional-config '{"tpu_multiport_dp": {"enabled": true}}'``
serves the single-host case (all ``N`` ranks on this host, zero rendezvous).
Adding ``"multihost": true`` runs one ``N``-peer TCPStore rendezvous across
all hosts, enforces that every host owns the same number of DP ranks (matching
symmetric Cloud TPU slices), and derives per-host slicebuilder ports,
``TORCH_TPU_TOPOLOGY``, and each child's ``(local_dp_rank, local_dp_size)``.
Off (the default) changes nothing.

* ``validate`` (from ``TpuPlatform.check_and_update_config``, before any
  multi-host branch): refuses the option outside an external-LB multi-port DP
  server (and rejects ``--nnodes > 1``, Ray, ``multihost`` without ``enabled``,
  ``multihost`` without ``--enable-expert-parallel``, or ``multihost`` without
  ``--data-parallel-address``).
* ``prepare_multiport_dp_env`` (from ``TpuPlatform.check_and_update_config``,
  in each child API server): sets the vLLM DP group ports, the ``torch_tpu``
  DP master port, and either the local ``N * TP`` slicebuilder list
  (single-host) or the cross-host rendezvoused slicebuilder list and slice
  topology (``multihost=True``).
* ``resolve_device_ids`` (wraps vLLM's ``EngineArgs._resolve_device_ids``,
  installed at the patch registry's ``plugin_load`` stage, which the
  package's general plugin applies; vLLM loads it in
  ``EngineArgs.__post_init__``, before ``create_engine_config``): the
  supervisor's ``--device-ids`` count TPU cores, not the chips
  ``TPU_VISIBLE_CHIPS`` lists. Chip binding on this path is owned by the TPU
  worker binding, so vLLM's device-control variable is not consulted, which
  is what expert parallelism already does in ``check_and_update_config``.
* ``engine_core_kwargs`` (from ``_run_engine_core_with_tpu_patches``, in each
  engine core): sets ``local_dp_rank`` and ``data_parallel_size_local`` (from
  ``N`` on single-host, or from ``TORCH_TPU_SLICEBUILDER_ADDRESSES`` on
  multi-host) so workers bind chips by their real slot on the host.
"""

import dataclasses
import functools
import json
import os
from collections.abc import Mapping
from typing import Any

from vllm_torchtpu import config_section, envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# The --additional-config section. Launch topology only: each engine compiles
# the same programs as under internal-LB DP, so runner/utils.py keeps it out of
# the compile-cache key.
SECTION = "tpu_multiport_dp"


@dataclasses.dataclass(frozen=True)
class MultiportDpOptions:
    """``additional_config["tpu_multiport_dp"]``."""

    # Enable TPU bootstrap for --data-parallel-multi-port-external-lb children.
    # Alone, assumes all --data-parallel-size ranks share one host.
    enabled: bool = False
    # Rendezvous all --data-parallel-size children across hosts (requiring the
    # same number of DP ranks per host) to derive per-host slicebuilder ports,
    # local_dp_rank, local_dp_size, and TORCH_TPU_TOPOLOGY.
    multihost: bool = False


def options(additional_config: Any) -> MultiportDpOptions:
    """The parsed section of ``additional_config`` (a mapping or its JSON
    text). ``config_section.parse`` refuses an unknown key or a non-bool value
    with ValueError."""
    if isinstance(additional_config, str):
        additional_config = json.loads(additional_config) if additional_config else {}
    raw = (
        additional_config.get(SECTION)
        if isinstance(additional_config, Mapping)
        else None
    )
    return config_section.parse(MultiportDpOptions, SECTION, raw)


def _host_local_placement(
    sb_addresses: str, dp_rank: int, dp_size: int, per_rank_world: int
) -> tuple[int, int, int]:
    """Derive ``(local_dp_rank, local_dp_size, num_hosts)`` from slicebuilder
    addresses."""
    addrs = [a.strip() for a in sb_addresses.split(",") if a.strip()]
    expected = dp_size * per_rank_world
    if len(addrs) != expected:
        raise RuntimeError(
            f"TORCH_TPU_SLICEBUILDER_ADDRESSES has {len(addrs)} entries, "
            f"expected {expected} (dp_size={dp_size} * world_size={per_rank_world})."
        )
    if not (0 <= dp_rank < dp_size):
        raise ValueError(f"dp_rank ({dp_rank}) out of range [0, {dp_size}).")
    rank_hosts = [addr.rsplit(":", 1)[0] for addr in addrs[::per_rank_world]]
    my_host = rank_hosts[dp_rank]
    same_host_ranks = [r for r, host in enumerate(rank_hosts) if host == my_host]
    return same_host_ranks.index(dp_rank), len(same_host_ranks), len(set(rank_hosts))


def is_multihost_slice(vllm_config) -> bool:
    """Whether prepared multi-port DP addresses span more than one host."""
    opts = options(vllm_config.additional_config)
    if not (opts.enabled and opts.multihost):
        return False
    sb_addresses = os.environ.get("TORCH_TPU_SLICEBUILDER_ADDRESSES", "")
    if not sb_addresses:
        return False
    pc = vllm_config.parallel_config
    _, _, num_hosts = _host_local_placement(
        sb_addresses,
        dp_rank=int(pc.data_parallel_rank),
        dp_size=int(pc.data_parallel_size),
        per_rank_world=int(pc.world_size),
    )
    return num_hosts > 1


def local_dp_size(vllm_config) -> int:
    """The DP ranks that share this host under the option; 0 means off."""
    opts = options(vllm_config.additional_config)
    if not opts.enabled:
        return 0
    pc = vllm_config.parallel_config
    if opts.multihost:
        sb_addresses = os.environ.get("TORCH_TPU_SLICEBUILDER_ADDRESSES", "")
        if sb_addresses:
            _, local_size, _ = _host_local_placement(
                sb_addresses,
                dp_rank=int(pc.data_parallel_rank),
                dp_size=int(pc.data_parallel_size),
                per_rank_world=int(pc.world_size),
            )
            return local_size
    return int(pc.data_parallel_size)


def validate(vllm_config) -> None:
    """Refuse the option outside a supported multi-port DP server.

    ``TpuPlatform.check_and_update_config`` calls this before it picks the
    multi-host branch, for every ``TPU_MULTIHOST_BACKEND``: the ``--nnodes``
    and Ray branches never reach ``prepare_multiport_dp_env``, while
    ``engine_core_kwargs`` and ``resolve_device_ids`` would still apply the
    option there.
    """
    opts = options(vllm_config.additional_config)
    if opts.multihost and not opts.enabled:
        raise ValueError(
            f"additional_config[{SECTION!r}].multihost requires enabled=true."
        )
    if not opts.enabled:
        return
    parallel_config = vllm_config.parallel_config
    if not parallel_config.data_parallel_external_lb:
        raise ValueError(
            f"additional_config[{SECTION!r}] is enabled, but this server is not "
            "a rank of --data-parallel-multi-port-external-lb "
            "(data_parallel_external_lb is False). Turn it off for internal or "
            "hybrid DP load balancing."
        )
    if parallel_config.nnodes > 1:
        raise NotImplementedError(
            f"additional_config[{SECTION!r}] does not support --nnodes > 1 "
            f"(got {parallel_config.nnodes}): multi-host multi-port DP uses "
            f'additional_config[{SECTION!r}] = {{"enabled": true, "multihost": true}} '
            "with --data-parallel-size-local and --data-parallel-start-rank "
            "instead of --nnodes."
        )
    if envs.TPU_MULTIHOST_BACKEND == "ray":
        raise NotImplementedError(
            f"additional_config[{SECTION!r}] does not support "
            "TPU_MULTIHOST_BACKEND=ray: multi-port DP on TPU runs each DP rank "
            "as its own multiprocess server."
        )
    if opts.multihost and not parallel_config.enable_expert_parallel:
        raise NotImplementedError(
            f"additional_config[{SECTION!r}].multihost requires "
            "--enable-expert-parallel: multi-host dense DP is not supported "
            "with multi-port external LB yet."
        )
    if opts.multihost:
        from vllm_torchtpu.distributed.slicebuilder_hosts import is_loopback_address

        master_ip = parallel_config.data_parallel_master_ip
        if not master_ip or is_loopback_address(master_ip):
            raise ValueError(
                f"additional_config[{SECTION!r}].multihost requires a non-loopback "
                f"--data-parallel-address so every host can reach rank 0's "
                f"rendezvous (got {master_ip!r})."
            )


def prepare_multiport_dp_env(vllm_config) -> bool:
    """Set the shared slice bootstrap for one multi-port DP rank.

    Returns False (and does nothing) unless the option is enabled. Must run
    after ``validate``, before ``check_and_update_config`` defaults
    TORCH_TPU_DP_MASTER_PORT, and in place of ``prepare_mp_multihost_dp_env``.
    Idempotent per process.
    """
    opts = options(vllm_config.additional_config)
    if not opts.enabled:
        return False
    parallel_config = vllm_config.parallel_config

    # Not at the top: tpu_mp_multihost imports this module at its top (for
    # SECTION), so a top-level import here would be a cycle.
    from vllm_torchtpu.distributed.tpu_mp_multihost import (
        _rendezvous_port,
        dp_master_port_list,
        prepare_mp_multihost_multiport_dp_env,
    )

    # Every child picks its own random DP-init ports in ParallelConfig; the
    # engines' DP group would never form. Same fix as
    # prepare_mp_multihost_dp_env, through the same helper.
    rpc_port = parallel_config.data_parallel_rpc_port
    parallel_config._data_parallel_master_port_list = dp_master_port_list(rpc_port)

    # torch_tpu's slice rendezvous (tpu_worker.py exports it as MASTER_PORT):
    # rpc_port + 1 in every child, unless TORCH_TPU_DP_MASTER_PORT is set.
    dp_master_port = int(
        os.environ.setdefault("TORCH_TPU_DP_MASTER_PORT", str(rpc_port + 1))
    )

    if opts.multihost:
        rendezvous_port = _rendezvous_port(rpc_port + 1)
        if rendezvous_port == dp_master_port:
            raise ValueError(
                f"TORCH_TPU_MP_RENDEZVOUS_PORT ({rendezvous_port}) must differ "
                f"from TORCH_TPU_DP_MASTER_PORT ({dp_master_port}) for "
                "multi-host multi-port DP."
            )
        prepare_mp_multihost_multiport_dp_env(
            parallel_config,
            parallel_config.world_size_across_dp,
            rendezvous_port=rendezvous_port,
        )
        return True

    local_size = int(parallel_config.data_parallel_size)
    # One address per device of the N*TP slice, the same in every child.
    # Same base-port convention as the multi-host bootstrap.
    world_size = parallel_config.world_size_across_dp
    current = os.environ.get("TORCH_TPU_SLICEBUILDER_ADDRESSES")
    if not current or len(current.split(",")) != world_size:
        base_port = envs.TORCH_TPU_BASE_PORT
        os.environ["TORCH_TPU_SLICEBUILDER_ADDRESSES"] = ",".join(
            f"localhost:{base_port + i}" for i in range(world_size)
        )

    logger.info(
        "TPU multi-port DP: rank %d of %d on this host; "
        "TORCH_TPU_DP_MASTER_PORT=%s TORCH_TPU_SLICEBUILDER_ADDRESSES=%s "
        "dp_master_ports=%s",
        parallel_config.data_parallel_rank,
        local_size,
        os.environ["TORCH_TPU_DP_MASTER_PORT"],
        os.environ["TORCH_TPU_SLICEBUILDER_ADDRESSES"],
        parallel_config._data_parallel_master_port_list,
    )
    return True


def engine_core_kwargs(kwargs: dict) -> dict:
    """Give a multi-port engine core its real local DP rank and local size.

    ``kwargs`` are EngineCoreProc.run_engine_core's keyword arguments. Returns
    them unchanged unless the option is enabled and the engine is an
    external-LB DP rank.
    """
    vllm_config = kwargs.get("vllm_config")
    if vllm_config is None:
        return kwargs
    parallel_config = vllm_config.parallel_config
    if not parallel_config.data_parallel_external_lb:
        return kwargs
    opts = options(vllm_config.additional_config)
    if not opts.enabled:
        return kwargs
    dp_rank = kwargs.get("dp_rank", 0)
    if opts.multihost:
        sb_addresses = os.environ.get("TORCH_TPU_SLICEBUILDER_ADDRESSES", "")
        local_rank, local_size, _ = _host_local_placement(
            sb_addresses,
            dp_rank=dp_rank,
            dp_size=int(parallel_config.data_parallel_size),
            per_rank_world=int(parallel_config.world_size),
        )
    else:
        local_size = int(parallel_config.data_parallel_size)
        local_rank = dp_rank % local_size
    if local_size <= 1:
        return kwargs
    kwargs = dict(kwargs)
    kwargs["local_dp_rank"] = local_rank
    parallel_config.data_parallel_size_local = local_size
    # This runs before vLLM's run_engine_core, which configures logging in the
    # engine-core process first thing; until then a spawned engine core drops
    # INFO records. Apply the engine's logging config first, as it does.
    from vllm.logger import configure_logging_if_needed

    configure_logging_if_needed(vllm_config.logging_config)
    logger.info(
        "TPU multi-port DP: engine core dp_rank=%d -> local_dp_rank=%d, "
        "data_parallel_size_local=%d",
        dp_rank,
        kwargs["local_dp_rank"],
        local_size,
    )
    return kwargs


def resolve_device_ids(original, engine_args) -> Any:
    """``EngineArgs._resolve_device_ids`` for a multi-port child: with the
    option on, the platform stops consulting TPU_VISIBLE_CHIPS (as expert
    parallelism does later in ``check_and_update_config``), so the
    supervisor's core-indexed ``--device-ids`` pass vLLM's range check."""
    if options(engine_args.additional_config).enabled:
        from vllm.platforms.interface import Platform

        from vllm_torchtpu.platforms.tpu_platform import TpuPlatform

        if TpuPlatform.device_control_env_var != Platform.device_control_env_var:
            logger.info_once(
                "TPU multi-port DP: %s is no longer consulted for --device-ids "
                "(%s), which count TPU cores; the TPU worker binds each "
                "engine's chips by its local DP rank.",
                TpuPlatform.device_control_env_var,
                # info_once keys on its arguments, which must be hashable.
                str(engine_args.device_ids),
            )
            # vLLM's base Platform value, as expert parallelism sets it.
            TpuPlatform.device_control_env_var = Platform.device_control_env_var
    return original(engine_args)


def install_device_ids_patch() -> None:
    """Wrap vLLM's EngineArgs._resolve_device_ids once per process."""
    from vllm.engine.arg_utils import EngineArgs

    if getattr(EngineArgs._resolve_device_ids, "_tpu_multiport_dp_patch", False):
        return
    original = EngineArgs._resolve_device_ids

    @functools.wraps(original)
    def _resolve_device_ids(self):
        return resolve_device_ids(original, self)

    _resolve_device_ids._tpu_multiport_dp_patch = True  # type: ignore[attr-defined]
    EngineArgs._resolve_device_ids = _resolve_device_ids
