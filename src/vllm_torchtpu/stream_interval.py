# SPDX-License-Identifier: Apache-2.0
"""Set vLLM's stream interval (``--stream-interval``) from VLLM_TPU_STREAM_INTERVAL.

The API server then sends a streamed request's first token at once and
later tokens every N tokens instead of every engine step: the same tokens
in fewer, larger SSE chunks, so whatever relays the stream (a P/D proxy,
the client) handles fewer events. A deployment that sets serving options
only through the environment can choose it per server role.

InferenceX AgentX submissions require an effective stream interval of at
most 60 tokens.
"""

from typing import TYPE_CHECKING

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)


def apply_stream_interval(vllm_config: "VllmConfig") -> None:
    """Write VLLM_TPU_STREAM_INTERVAL into ``scheduler_config.stream_interval``.

    Unset leaves the config alone. A ``--stream-interval`` other than the
    default 1 that disagrees with the variable is an error, not overridden;
    an explicit ``--stream-interval 1`` reads as the default and is replaced.
    """
    interval = envs.VLLM_TPU_STREAM_INTERVAL
    if interval is None:
        return
    scheduler_config = vllm_config.scheduler_config
    if scheduler_config.stream_interval not in (1, interval):
        raise ValueError(
            f"VLLM_TPU_STREAM_INTERVAL={interval} conflicts with "
            f"--stream-interval {scheduler_config.stream_interval}; set one."
        )
    scheduler_config.stream_interval = interval
    logger.info_once("VLLM_TPU_STREAM_INTERVAL: streaming every %d tokens", interval)
