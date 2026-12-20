# SPDX-License-Identifier: Apache-2.0
"""Set vLLM's DP state sync interval (``--dp-sync-interval``) from
VLLM_TPU_DP_SYNC_INTERVAL.

Every N engine steps each data-parallel engine core runs vLLM's DP
state all-reduce (``DPEngineCoreProc._has_global_unfinished_reqs``) between
taking one step's output and scheduling the next one. It waits for the
slowest engine core, and the next step is sent to the workers late on every
rank at once. A longer interval runs it less often. The cost: the end of a
wave and a pause request are seen only at sync steps, so engines that all
went idle keep running dummy steps for up to that many steps before they
pause. A deployment that sets serving options only through the environment
can choose it per server role; every DP rank must see the same value.
"""

from typing import TYPE_CHECKING

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)

# vLLM's ParallelConfig.dp_sync_interval default.
_VLLM_DEFAULT_INTERVAL = 16


def apply_dp_sync_interval(vllm_config: "VllmConfig") -> None:
    """Write VLLM_TPU_DP_SYNC_INTERVAL into ``parallel_config.dp_sync_interval``.

    Unset leaves the config alone. A ``--dp-sync-interval`` other than vLLM's
    default that disagrees with the variable is an error, not overridden.
    """
    interval = envs.VLLM_TPU_DP_SYNC_INTERVAL
    if interval is None:
        return
    parallel_config = vllm_config.parallel_config
    if not hasattr(parallel_config, "dp_sync_interval"):
        raise ValueError(
            "VLLM_TPU_DP_SYNC_INTERVAL is set but this vLLM's ParallelConfig has "
            "no dp_sync_interval"
        )
    if parallel_config.dp_sync_interval not in (_VLLM_DEFAULT_INTERVAL, interval):
        raise ValueError(
            f"VLLM_TPU_DP_SYNC_INTERVAL={interval} conflicts with "
            f"--dp-sync-interval {parallel_config.dp_sync_interval}; set one."
        )
    parallel_config.dp_sync_interval = interval
    logger.info_once(
        "VLLM_TPU_DP_SYNC_INTERVAL: DP state sync every %d engine steps", interval
    )
