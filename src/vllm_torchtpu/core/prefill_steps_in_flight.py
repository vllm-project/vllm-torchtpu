# SPDX-License-Identifier: Apache-2.0
"""More than two steps in flight on a prefill server
(VLLM_TPU_PREFILL_STEPS_IN_FLIGHT).

vLLM's async scheduling launches step n + 1 once step n - 1 has returned, as a
decode step needs the tokens before it. The host then has one step of device
time to process that output, schedule and launch. DeepSeek-V4.1 prefill takes
about 65 ms of host time for it, and a step without decoder layers runs only 45
to 64 ms, so the device waits: one late rank stalls all lockstep ranks (12 to 36
ms bubbles in 4 of 20 traced steps). A prefill step computes prompt tokens only,
so nothing it reads waits for an earlier step's output.

``VllmConfig.max_concurrent_batches`` sizes both the engine core's batch queue
and the KV pages reserved for steps in flight, so raising it keeps them in line.
"""

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


def install_if_enabled() -> None:
    from vllm_torchtpu import envs

    steps = envs.VLLM_TPU_PREFILL_STEPS_IN_FLIGHT
    if steps <= 2:
        return
    from vllm.config import VllmConfig

    stock = VllmConfig.max_concurrent_batches
    if getattr(stock.fget, "prefill_steps_in_flight", False):
        return

    def max_concurrent_batches(self) -> int:
        kv = self.kv_transfer_config
        prefill_only = kv is not None and kv.is_kv_producer and not kv.is_kv_consumer
        batches = stock.fget(self)
        return max(batches, steps) if prefill_only and batches > 1 else batches

    max_concurrent_batches.prefill_steps_in_flight = True
    VllmConfig.max_concurrent_batches = property(max_concurrent_batches)
    logger.info("Prefill servers keep up to %d steps in flight", steps)
