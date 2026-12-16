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
"""Group-order context manager for PCP/DCP model-parallel initialization."""

import contextlib
import inspect
from collections.abc import Iterator

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


@contextlib.contextmanager
def pcp_topology_order(
    group_ranks_by_name: dict[str, list[list[int]]] | None,
    preserve_dcp_order: bool = False,
) -> Iterator[None]:
    """Install the mesh's groups while model-parallel groups are built.

    Patches ``init_model_parallel_group`` for the duration rather than
    permanently, so nothing is left installed for later callers to trip over.
    Only the axes present in ``group_ranks_by_name`` are replaced -- today
    ``pcp`` and ``tp``. Every other group, including ``dp``, ``pp`` and
    ``ep``, goes through the original function untouched; at the supported
    scope those are singletons or the whole world, so they cannot conflict
    with this layout.

    ``group_ranks_by_name`` is ``None`` only when topology aware mesh does
    not apply to this configuration. The patch is still installed in that
    case, because it also records what vLLM builds on its own: without it a
    baseline run logs no groups at all and there is nothing to diff a
    topology run against.
    """
    import torch
    from vllm.distributed import parallel_state

    original = parallel_state.init_model_parallel_group
    replacements = group_ranks_by_name or {}

    # torch.distributed.new_group sorts its rank list unless sort_ranks=False
    # ("if sort_ranks: ranks = sorted(ranks)"), so without the wrapper below
    # the order resolved above is discarded before any collective sees it --
    # while vLLM still derives rank_in_group from the unsorted list it was
    # handed ("ranks.index(self.rank)"). The two then disagree and every shard
    # an all_gather assembles lands in the wrong slot.
    # Disable new_group's default sort_ranks=True only for axes whose rank order
    # was explicitly replaced or sorted here.
    preserving = False

    def patched(group_ranks, local_rank, backend, *args, **kwargs):
        nonlocal preserving
        axis = kwargs.get("group_name")
        # Logged for every axis, whether or not it is being replaced, so the
        # log shows vLLM's own layout even when the mesh does not apply.
        logger.info(
            "vLLM layout | %s: vLLM built %s", axis, [list(g) for g in group_ranks]
        )
        replacement = replacements.get(axis) if axis else None
        reordered = False
        if replacement is not None:
            logger.info("Topology layout | %s: replaced with %s", axis, replacement)
            group_ranks = replacement
            reordered = True
        elif axis == "dcp" and preserve_dcp_order:
            # DCP rank transposition across PCP slices produces unsorted ranks;
            # sort so GroupCoordinator.ranks matches device_group order.
            sorted_group_ranks = [sorted(int(r) for r in g) for g in group_ranks]
            if sorted_group_ranks != [list(g) for g in group_ranks]:
                logger.info(
                    "DCP layout | %s: sorted %s -> %s",
                    axis,
                    [list(g) for g in group_ranks],
                    sorted_group_ranks,
                )
                group_ranks = sorted_group_ranks
                reordered = True

        preserving = reordered
        try:
            return original(group_ranks, local_rank, backend, *args, **kwargs)
        finally:
            # Cleared even if the delegation raises, so no later call can see
            # a stale True.
            preserving = False

    def new_group_preserving_order(*args, **kwargs):
        if preserving:
            kwargs.setdefault("sort_ranks", False)
        return original_new_group(*args, **kwargs)

    # Only wrap new_group when an axis may need its order preserved.
    patch_new_group = bool(replacements) or preserve_dcp_order
    original_new_group = torch.distributed.new_group
    if patch_new_group:
        if "sort_ranks" not in inspect.signature(original_new_group).parameters:
            raise RuntimeError(
                "torch.distributed.new_group has no sort_ranks parameter on "
                "this build, so the resolved rank order cannot survive group "
                "construction. Ordering would be silently discarded."
            )
        torch.distributed.new_group = new_group_preserving_order

    parallel_state.init_model_parallel_group = patched
    try:
        yield
    finally:
        parallel_state.init_model_parallel_group = original
        if patch_new_group:
            torch.distributed.new_group = original_new_group
