# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""Hierarchical MoE parallelism: EP between expert groups, TP within one.

A group is the cores of one chip, or ``TPU_MOE_HIERARCHICAL_EP_TP_SIZE``
consecutive TP ranks.
"""

from __future__ import annotations

import contextlib
import dataclasses

from vllm_torchtpu import envs
from vllm_torchtpu.distributed.chip_topology import hierarchical_moe_split
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


def hierarchical_split_or_none() -> tuple[int, int, int, int] | None:
    """``(ep_size, ep_rank, tp_size, tp_rank)``, or ``None`` to stay flat.

    ``None`` is the safe answer everywhere: the caller keeps vLLM's own
    parallel config and the model runs exactly as it does today. A
    ``TPU_MOE_HIERARCHICAL_EP_TP_SIZE`` that does not divide the TP world is
    refused (``ValueError``).
    """
    if not envs.TPU_MOE_HIERARCHICAL_EP:
        return None

    from vllm.distributed import (
        get_tensor_model_parallel_rank,
        get_tensor_model_parallel_world_size,
    )

    world_size = get_tensor_model_parallel_world_size()
    rank = get_tensor_model_parallel_rank()
    if world_size <= 1:
        return None

    group_tp_size = envs.TPU_MOE_HIERARCHICAL_EP_TP_SIZE
    if group_tp_size:
        if not 1 < group_tp_size < world_size or world_size % group_tp_size:
            raise ValueError(
                f"TPU_MOE_HIERARCHICAL_EP_TP_SIZE={group_tp_size} must be a "
                f"proper divisor > 1 of the TP world size {world_size}"
            )
        return (
            world_size // group_tp_size,
            rank // group_tp_size,
            group_tp_size,
            rank % group_tp_size,
        )

    split = hierarchical_moe_split(world_size, rank)
    if split is None:
        logger.warning_once(
            "TPU_MOE_HIERARCHICAL_EP is set but the chip topology could not be "
            "used; falling back to flat expert parallelism."
        )
        return None

    return split


_filter_patched = False
# The split of the hierarchical_moe_parallel_config() being entered, if any.
_active_split: tuple[int, int, int, int] | None = None


def align_ep_weight_filter() -> None:
    """Teach ``--enable-ep-weight-filter`` the expert group's block ownership."""
    global _filter_patched
    if _filter_patched:
        return

    split = hierarchical_split_or_none()
    if split is None:
        return
    chip_ep_size, chip_ep_rank, _, _ = split

    from vllm.model_executor.model_loader import default_loader

    original = default_loader.compute_local_expert_ids

    def chip_aware(
        num_experts: int, ep_size: int, ep_rank: int, placement: str = "linear"
    ) -> set[int] | None:
        # Ignore the caller's rank-derived ownership; the experts this rank
        # needs are its group's block, shared with the group's other ranks.
        return original(num_experts, chip_ep_size, chip_ep_rank, placement=placement)

    default_loader.compute_local_expert_ids = chip_aware
    _filter_patched = True
    logger.info(
        "EP weight filter realigned to expert-group ownership: ep_size=%d, "
        "ep_rank=%d (was rank-derived).",
        chip_ep_size,
        chip_ep_rank,
    )


@contextlib.contextmanager
def hierarchical_moe_parallel_config():
    """Make ``FusedMoE`` built inside this context manager use the hierarchical split.

    The runner enters it around the target model's construction only; a draft
    model built later keeps flat EP. Reentrant: a nested entry (LatentMoE's,
    inside the runner's) yields the active split without patching again.
    """
    global _active_split
    if _active_split is not None:
        yield _active_split
        return
    split = hierarchical_split_or_none()
    if split is None:
        yield None
        return

    ep_size, ep_rank, tp_size, tp_rank = split

    from vllm.model_executor.layers.fused_moe.config import FusedMoEParallelConfig

    original_make = FusedMoEParallelConfig.make

    def patched_make(*args, **kwargs):
        config = original_make(*args, **kwargs)
        if not config.use_ep:
            # Expert parallelism is off entirely (no --enable-expert-parallel);
            # there is no expert split to make hierarchical, and forcing one
            # would silently change what the flat TP config means.
            logger.warning_once(
                "TPU_MOE_HIERARCHICAL_EP is set but expert parallelism "
                "is off; leaving the MoE parallel config alone."
            )
            return config
        if config.ep_size != ep_size * tp_size:
            # The flat EP group spans DP / PCP replicas too; the split covers
            # one TP group, so every replica would hold every expert while
            # dispatch and combine still sum over the replicas.
            raise ValueError(
                f"TPU_MOE_HIERARCHICAL_EP splits the {ep_size * tp_size}-rank TP "
                f"group, but the flat EP group has {config.ep_size} ranks "
                f"(dp_size={config.dp_size}, pcp_size={config.pcp_size})"
            )
        return dataclasses.replace(
            config, ep_size=ep_size, ep_rank=ep_rank, tp_size=tp_size, tp_rank=tp_rank
        )

    # Safe here: the loader calls _init_ep_weight_filter from load_weights,
    # which runs after the model is constructed, so this lands in time.
    align_ep_weight_filter()

    logger.info_once(
        "Hierarchical MoE parallelism: EP between expert groups (ep_size=%d, "
        "ep_rank=%d), TP within a group (tp_size=%d, tp_rank=%d)",
        ep_size,
        ep_rank,
        tp_size,
        tp_rank,
    )
    FusedMoEParallelConfig.make = staticmethod(patched_make)
    _active_split = split
    try:
        yield split
    finally:
        _active_split = None
        FusedMoEParallelConfig.make = original_make
