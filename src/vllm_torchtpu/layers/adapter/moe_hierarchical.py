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
"""Hierarchical MoE parallelism: EP between chips, TP within a chip."""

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
    parallel config and the model runs exactly as it does today.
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

    split = hierarchical_moe_split(world_size, rank)
    if split is None:
        logger.warning_once(
            "TPU_MOE_HIERARCHICAL_EP is set but the chip topology could not be "
            "used; falling back to flat expert parallelism."
        )
        return None

    return split


_filter_patched = False


def align_ep_weight_filter() -> None:
    """Teach ``--enable-ep-weight-filter`` the chip-block expert ownership."""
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
        # needs are its chip's block, shared with the other chiplet.
        return original(num_experts, chip_ep_size, chip_ep_rank, placement=placement)

    default_loader.compute_local_expert_ids = chip_aware
    _filter_patched = True
    logger.info(
        "EP weight filter realigned to chip-block ownership: ep_size=%d, "
        "ep_rank=%d (was rank-derived).",
        chip_ep_size,
        chip_ep_rank,
    )


@contextlib.contextmanager
def hierarchical_moe_parallel_config():
    """Make ``FusedMoE`` built inside this context manager use the chip-aware split."""
    split = hierarchical_split_or_none()
    if split is None:
        yield None
        return

    # Safe here: the loader calls _init_ep_weight_filter from load_weights,
    # which runs after the model is constructed, so this lands in time.
    align_ep_weight_filter()

    logger.info_once(
        "Hierarchical MoE parallelism: EP between chips (ep_size=%d, "
        "ep_rank=%d), TP within a chip (tp_size=%d, tp_rank=%d)",
        *split,
    )
    with moe_parallel_split(split):
        yield split


@contextlib.contextmanager
def expert_tp_parallel_config(expert_tp_size: int):
    """Make ``FusedMoE`` built inside this context manager split each expert's
    intermediate dimension over ``expert_tp_size`` consecutive expert-parallel
    ranks, placing the experts over the groups of them.

    The ranks are vLLM's flattened EP ranks (``FusedMoEParallelConfig.make``),
    so DP and PCP are covered. The routed output stays a partial sum over every
    rank, so the runner's all-reduce still combines it. The EP weight filter is
    not realigned (``align_ep_weight_filter``): this suits checkpoints whose
    experts are stacked in one tensor, which the filter never skips.
    """

    def split_of(config) -> tuple[int, int, int, int]:
        if expert_tp_size < 1 or config.ep_size % expert_tp_size:
            raise ValueError(
                f"Cannot split each expert over {expert_tp_size} of "
                f"{config.ep_size} expert-parallel ranks."
            )
        ep_rank, tp_rank = divmod(config.ep_rank, expert_tp_size)
        return config.ep_size // expert_tp_size, ep_rank, expert_tp_size, tp_rank

    with _moe_parallel_config(split_of):
        yield


@contextlib.contextmanager
def moe_parallel_split(split: tuple[int, int, int, int]):
    """Make ``FusedMoE`` built inside this context manager take ``split``,
    ``(ep_size, ep_rank, tp_size, tp_rank)``, instead of vLLM's flat
    all-experts-per-device EP."""

    def split_of(config) -> tuple[int, int, int, int]:
        if config.ep_size != split[0] * split[2]:
            raise ValueError(
                f"MoE split {split} does not cover the {config.ep_size} "
                "expert-parallel ranks."
            )
        return split

    with _moe_parallel_config(split_of):
        yield split


@contextlib.contextmanager
def _moe_parallel_config(split_of):
    """Replace the EP layout of every MoE parallel config built inside with
    ``split_of(flat_config)`` = ``(ep_size, ep_rank, tp_size, tp_rank)``."""
    from vllm.model_executor.layers.fused_moe.config import FusedMoEParallelConfig

    original_make = FusedMoEParallelConfig.make

    def patched_make(*args, **kwargs):
        config = original_make(*args, **kwargs)
        if not config.use_ep:
            # Expert parallelism is off entirely (no --enable-expert-parallel);
            # there is no expert split to change, and forcing one would
            # silently change what the flat TP config means.
            logger.warning_once(
                "An EP x TP MoE split was requested but expert parallelism "
                "is off; leaving the MoE parallel config alone."
            )
            return config
        ep_size, ep_rank, tp_size, tp_rank = split_of(config)
        return dataclasses.replace(
            config, ep_size=ep_size, ep_rank=ep_rank, tp_size=tp_size, tp_rank=tp_rank
        )

    FusedMoEParallelConfig.make = staticmethod(patched_make)
    try:
        yield
    finally:
        FusedMoEParallelConfig.make = original_make
