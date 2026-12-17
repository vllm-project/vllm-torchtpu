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
"""Physical-device ordering for multi-host DCP and TP process groups.

On multi-host TPU slices where a DCP group spans multiple hosts
(``dcp_size > local_world_size``), executor host ordering (for example Ray
NodeID order or IP fallback order) can pair distant hosts into vLLM's default
contiguous-rank DCP slices ``[k * dcp .. (k + 1) * dcp)``. Every DCP
collective then crosses inter-domain links instead of staying inside a single
local interconnect domain.

Global TPU device IDs are linearized in physical mesh order, so partitioning
global ranks into ``dcp_size``-sized blocks of ascending ``global_device_id``
keeps each DCP group inside one contiguous physical block. ``tp``, ``dcp``,
and (for MoE models) ``ep``/``eplb`` are derived from the same rank
permutation: under GQA, KV heads are replicated across contiguous ``tp_rank``
blocks of width ``dcp_size``, and vLLM derives ``FusedMoEParallelConfig.ep_rank``
from ``tp_rank`` at ``dp=1, pcp=1``, so keeping all of them in the same order
preserves both KV-head alignment and MoE expert ownership.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import torch.distributed as dist
from vllm.distributed import parallel_state

from vllm_torchtpu import additional_config_flags
from vllm_torchtpu.compilation import tpu_compiler
from vllm_torchtpu.distributed import dcp as dcp_mod
from vllm_torchtpu.distributed import mesh_utils
from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import ModelConfig, ParallelConfig, VllmConfig

logger = init_logger(__name__)

_CACHE_KEY_OWNER = "dcp_rank_order"

# Maps a reordered (tp_ranks, dcp_groups) tuple to its physical device IDs in
# tp_rank order, recorded at resolve_dcp_topology_order() time so compile cache
# keys cover the physical DeviceAssignment even when EP is disabled.
_DEVICE_IDS_BY_ORDER: dict[
    tuple[tuple[int, ...], tuple[tuple[int, ...], ...]],
    tuple[int, ...],
] = {}


def build_device_ordered_dcp_groups(
    rank_to_device_id: Mapping[int, int],
    dcp_size: int,
) -> dict[str, list[list[int]]] | None:
    """Build coherent ``tp`` and ``dcp`` rank groups ordered by physical device ID.

    Args:
        rank_to_device_id: Mapping from PyTorch global rank ``0..world_size-1``
            to physical TPU global device ID.
        dcp_size: Decode context parallel group size.

    Returns:
        ``{"tp": [tp_ranks], "dcp": dcp_groups}`` when vLLM's default
        contiguous-rank DCP groups split physical device blocks, or ``None``
        when the default layout already groups the same physical blocks or the
        device IDs cannot distinguish ranks.

    Raises:
        RuntimeError: If ``rank_to_device_id`` does not cover ``0..world_size-1``,
            if ``dcp_size`` does not divide ``world_size``, or if distinct
            ranks partially collide on the same TPU device ID.
    """
    world_size = len(rank_to_device_id)
    if dcp_size <= 1 or dcp_size >= world_size:
        return None
    if world_size % dcp_size != 0:
        raise RuntimeError(
            f"dcp_size={dcp_size} must divide world_size={world_size} to "
            "build device-ordered DCP groups."
        )

    expected_ranks = set(range(world_size))
    if set(rank_to_device_id) != expected_ranks:
        raise RuntimeError(
            "rank_to_device_id must cover ranks 0..world_size-1: "
            f"expected {sorted(expected_ranks)}, got {sorted(rank_to_device_id)}."
        )

    unique_device_ids = set(rank_to_device_id.values())
    if len(unique_device_ids) == 1:
        logger.warning_once(
            "DCP topology order skipped: all %d ranks reported TPU device ID %d; "
            "keeping default vLLM rank order.",
            world_size,
            next(iter(unique_device_ids)),
        )
        return None
    if len(unique_device_ids) != world_size:
        raise RuntimeError(
            "Duplicate TPU global device IDs across ranks "
            f"({len(unique_device_ids)} distinct IDs for {world_size} ranks): "
            f"{dict(sorted(rank_to_device_id.items()))}."
        )

    ranks_by_device = [
        int(rank)
        for rank, _ in sorted(
            rank_to_device_id.items(),
            key=lambda item: item[1],
        )
    ]
    blocks = [
        ranks_by_device[start : start + dcp_size]
        for start in range(0, world_size, dcp_size)
    ]

    default_blocks = {
        frozenset(range(start, start + dcp_size))
        for start in range(0, world_size, dcp_size)
    }
    if default_blocks == {frozenset(block) for block in blocks}:
        return None

    # Keep global rank 0 at tp_rank=0 and dcp_rank=0: the driver worker
    # (global rank 0) owns TP rank-0 broadcasts and MessageQueue coordination.
    # Rotate blocks cyclically rather than pulling rank 0's block out of order
    # so adjacent physical blocks stay neighbours around the slice.
    rank0_block_idx = next(idx for idx, block in enumerate(blocks) if 0 in block)
    if rank0_block_idx != 0:
        blocks = blocks[rank0_block_idx:] + blocks[:rank0_block_idx]
    rank0_pos = blocks[0].index(0)
    if rank0_pos != 0:
        blocks[0] = blocks[0][rank0_pos:] + blocks[0][:rank0_pos]

    tp_ranks = [rank for block in blocks for rank in block]
    return {"tp": [tp_ranks], "dcp": blocks}


def resolve_dcp_topology_order(
    parallel_config: ParallelConfig,
    *,
    model_config: ModelConfig | None,
    local_world_size: int,
    dp_size: int,
) -> dict[str, list[list[int]]] | None:
    """Resolve physical-device-ordered ``tp`` and ``dcp`` groups after dist init.

    Runs after ``init_distributed_environment`` (so every worker has opened its
    TPU device and knows its physical global device ID) and before
    ``ensure_model_parallel_initialized``.

    Args:
        parallel_config: vLLM parallel configuration for this worker.
        model_config: vLLM model configuration, or ``None`` if unavailable.
        local_world_size: Number of TPU devices hosted on this worker's host.
        dp_size: Effective data parallel size of the slice.

    Returns:
        Mapping of vLLM group names (``tp``, ``dcp``, plus ``ep`` and ``eplb``
        when built for MoE) to reordered rank lists to pass to
        ``pcp_topology_order``, or ``None`` when reordering does not apply.
    """
    dcp_size = int(parallel_config.decode_context_parallel_size)
    tp_size = int(parallel_config.tensor_parallel_size)
    pp_size = int(parallel_config.pipeline_parallel_size)
    pcp_size = int(parallel_config.prefill_context_parallel_size)

    if (
        dcp_size <= 1
        or dcp_size >= tp_size
        or tp_size % dcp_size != 0
        or dp_size != 1
        or pp_size != 1
        or pcp_size != 1
        or parallel_config.enable_elastic_ep
        or local_world_size < 1
        or local_world_size >= dcp_size
    ):
        logger.warning_once(
            "DCP topology order skipped: out-of-scope parallel config "
            "(tp=%d, dcp=%d, pp=%d, pcp=%d, dp=%d, local_world_size=%d, "
            "enable_elastic_ep=%s).",
            tp_size,
            dcp_size,
            pp_size,
            pcp_size,
            dp_size,
            local_world_size,
            parallel_config.enable_elastic_ep,
        )
        return None
    if model_config is not None and model_config.use_mla:
        # MLA DCP runs Pallas kernels on get_or_create_dcp_mesh(), which
        # requires global_rank == lane * dcp_size + dcp_rank.
        logger.warning_once(
            "DCP topology order skipped for MLA model: MLA DCP uses a "
            "rank-aligned Pallas mesh."
        )
        return None

    if not (dist.is_available() and dist.is_initialized()):
        raise RuntimeError(
            "DCP topology order requires torch.distributed to be initialized."
        )

    world_group = parallel_state.get_world_group()
    if int(world_group.world_size) != tp_size:
        raise RuntimeError(
            "DCP topology order expects a single-engine TP world "
            f"(world_size={world_group.world_size}, tp_size={tp_size}, "
            f"dp_size={dp_size})."
        )

    rank_to_device_id = mesh_utils._collect_rank_to_device_id(
        world_group,
        mesh_utils._get_current_global_rank(),
        mesh_utils._get_tpu_global_device_id(),
    )
    orders = build_device_ordered_dcp_groups(rank_to_device_id, dcp_size)
    if orders is None:
        if len(set(rank_to_device_id.values())) == len(rank_to_device_id):
            default_dcp_groups = [
                list(range(start, start + dcp_size))
                for start in range(0, tp_size, dcp_size)
            ]
            logger.info(
                "DCP topology order | default rank order already matches physical "
                "blocks: dcp_size=%d local_world_size=%d device_ids_by_group=%s",
                dcp_size,
                local_world_size,
                [[rank_to_device_id[r] for r in group] for group in default_dcp_groups],
            )
        return None
    tp_ranks_tuple = tuple(orders["tp"][0])
    dcp_groups_tuple = tuple(tuple(group) for group in orders["dcp"])
    _DEVICE_IDS_BY_ORDER[(tp_ranks_tuple, dcp_groups_tuple)] = tuple(
        int(rank_to_device_id[r]) for r in tp_ranks_tuple
    )
    # vLLM creates _EP (and _EPLB when enable_eplb) whenever model_config is
    # None or is_moe, and derives FusedMoEParallelConfig.ep_rank from tp_rank
    # at dp=1, pcp=1. Ordering ep/eplb identically to tp keeps expert weight
    # ownership and Pallas EP meshes aligned.
    if model_config is None or model_config.is_moe:
        orders["ep"] = orders["tp"]
        if parallel_config.enable_eplb:
            orders["eplb"] = orders["tp"]
    logger.info(
        "DCP topology order | axes=%s dcp_size=%d local_world_size=%d "
        "dcp_groups=%s device_ids_by_group=%s",
        sorted(orders),
        dcp_size,
        local_world_size,
        orders["dcp"],
        [[rank_to_device_id[r] for r in group] for group in orders["dcp"]],
    )
    return orders


def verify_dcp_topology_order(
    group_ranks_by_name: dict[str, list[list[int]]] | None,
) -> None:
    """Assert vLLM and ``torch.distributed`` adopted the requested rank order."""
    if not group_ranks_by_name:
        return

    getters = {
        "tp": parallel_state.get_tp_group,
        "dcp": parallel_state.get_dcp_group,
        "ep": parallel_state.get_ep_group,
        "eplb": parallel_state.get_eplb_group,
    }
    my_rank = int(dist.get_rank())

    for axis, wanted in group_ranks_by_name.items():
        getter = getters.get(axis)
        if getter is None:
            raise RuntimeError(
                f"Unsupported axis {axis!r} in DCP topology order verification; "
                f"expected one of {sorted(getters)}."
            )
        expected = next((list(g) for g in wanted if my_rank in g), None)
        if expected is None:
            raise RuntimeError(
                f"Rank {my_rank} is absent from the resolved {axis} layout {wanted}."
            )
        group = getter()
        actual = [int(rank) for rank in group.ranks]
        if actual != expected:
            raise RuntimeError(
                f"The {axis} group built for rank {my_rank} is {actual}, but "
                f"resolved DCP topology order expected {expected}."
            )
        for pg_attr, pg in (
            ("device_group", group.device_group),
            ("cpu_group", group.cpu_group),
        ):
            if isinstance(pg, dist.ProcessGroup):
                pg_ranks = [int(rank) for rank in dist.get_process_group_ranks(pg)]
                if pg_ranks != expected:
                    raise RuntimeError(
                        f"The {axis} {pg_attr} ranks for rank {my_rank} are "
                        f"{pg_ranks}, disagreeing with requested order {expected}. "
                        "ProcessGroup creation sorted or rewrote the rank order."
                    )

        logger.info("DCP topology layout | %s: verified %s", axis, actual)


def dcp_topology_order_cache_key() -> (
    tuple[tuple[int, ...], tuple[tuple[int, ...], ...], tuple[int, ...] | None] | None
):
    """Return a slice-wide cache factor when TP/DCP ranks differ from default order.

    Compiled collectives bake ``tp`` and ``dcp`` replica groups and their
    physical ``DeviceAssignment`` into the executable, so runs with different
    host-to-device placements must not share a compiled cache entry even when
    expert parallelism is disabled. Returns ``None`` under default arithmetic
    rank order or multi-TP-group worlds so unaffected cache keys stay unchanged.
    """
    if not (dist.is_available() and dist.is_initialized()):
        raise RuntimeError(
            "DCP topology order requires torch.distributed to be initialized."
        )

    dcp_group = dcp_mod.get_dcp_group()
    tp_group = dcp_mod.get_tp_group_or_none()
    if dcp_group is None or tp_group is None or int(dcp_group.world_size) <= 1:
        return None

    tp_groups = tuple(tuple(int(r) for r in group) for group in tp_group.group_ranks)
    dcp_groups = tuple(tuple(int(r) for r in group) for group in dcp_group.group_ranks)
    if len(tp_groups) != 1:
        return None
    tp_ranks = tp_groups[0]
    dcp_size = int(dcp_group.world_size)
    default_tp = tuple(range(len(tp_ranks)))
    default_dcp = tuple(
        tuple(range(start, start + dcp_size))
        for start in range(0, len(tp_ranks), dcp_size)
    )
    if tp_ranks == default_tp and dcp_groups == default_dcp:
        return None
    return (tp_ranks, dcp_groups, _DEVICE_IDS_BY_ORDER.get((tp_ranks, dcp_groups)))


def dcp_compile_cache_factors(_vllm_config: VllmConfig) -> dict[str, Any]:
    """Model compile-cache env_factors callback for ``register_compile_cache_key``."""
    return {"dcp_topology_order": dcp_topology_order_cache_key()}


def dcp_topology_order_enabled(vllm_config: VllmConfig | None) -> bool:
    """Return whether ``additional_config[DCP_TOPOLOGY_ORDER_KEY]`` is enabled."""
    return additional_config_flags.additional_config_bool(
        vllm_config,
        additional_config_flags.DCP_TOPOLOGY_ORDER_KEY,
        default=False,
    )


def resolve_worker_dcp_topology_order(
    vllm_config: VllmConfig | None,
    *,
    local_world_size: int,
    dp_size: int,
) -> dict[str, list[list[int]]] | None:
    """Resolve physical-device DCP groups for workers with the opt-in enabled."""
    if not dcp_topology_order_enabled(vllm_config) or vllm_config is None:
        return None
    return resolve_dcp_topology_order(
        vllm_config.parallel_config,
        model_config=vllm_config.model_config,
        local_world_size=local_world_size,
        dp_size=dp_size,
    )


def register_dcp_compile_cache_key() -> None:
    """Register dynamic DCP rank-order factors in the compile cache key."""
    tpu_compiler.register_compile_cache_key(
        _CACHE_KEY_OWNER,
        env_factors=dcp_compile_cache_factors,
    )
