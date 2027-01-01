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
"""The last pipeline stage returns each step before its sampled tokens reach
the host.

Without async scheduling, which a pipeline runs without, the last stage's
``sample_tokens`` waits for the copy of the step's sampled tokens, and vLLM's
worker sends the output before it reads the engine's next call, so the stage
queues its next step only after the current one has left the device. With
``TPU_PP_LAST_STAGE_ASYNC_OUTPUT`` the last stage's runner returns the step's
``AsyncTPUModelRunnerOutput`` at once and takes its requests' sampled tokens
from the scheduler output that schedules them next, as the other stages do;
its workers send every reply from vLLM's output thread, which waits for the
copy and keeps the replies in call order, as under async scheduling.
"""

import os
import queue
import threading
from collections.abc import Callable
from functools import partial, wraps
from typing import Any

from vllm_torchtpu import envs
from vllm_torchtpu.core.spin_wait import source_sha256
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_PATCH_FLAG = "_tpu_pp_last_stage_output_patch"

# sha256 of vLLM v0.34.0's normalized WorkerProc sources that carry a worker's
# replies through its output thread.
_WORKER_PROC_SOURCE_SHA256 = {
    "_execute_worker_rpc": (
        "31c6a272d98c3b109fb645669de87c5404cd1c41f2476b6ab75cb8c73cdb50e7"
    ),
    "handle_output": "2d7025254aaec0da7f79ead572825adb2344bbc26545d100cb2856993bbaa52c",
    "enqueue_output": (
        "315a63feeb411294b922a51877d237182197a39f82047d6a8e4efd6eb88575c4"
    ),
    "async_output_busy_loop": (
        "bff64a0220ee1e120c5be9b45a80787422804a3b2e91935ccdc62eaa4e4ce8c7"
    ),
}

# Whether this process's WorkerProc starts the output thread for such a runner.
_installed = False


def _send_reply(send: Callable[[Any], None], rank: int, output: Any) -> None:
    """Sends one reply from the output thread with ``send``, the worker's
    enqueue_output. A reply that fails to send is answered with a failure in
    its place, as a worker without the thread answers it; a worker that cannot
    send that either exits, so that the executor fails the engine at once."""
    try:
        send(output)
    except Exception as e:
        logger.exception("Pipeline last stage: worker %d failed to send a reply.", rank)
        try:
            send(e)
        except Exception:
            logger.exception(
                "Pipeline last stage: worker %d cannot send replies; exiting.", rank
            )
            os._exit(1)


def patch_worker_output_thread() -> None:
    """Start vLLM's output thread in a worker whose runner returns steps before
    their sampled tokens reach the host; nothing with the variable unset."""
    global _installed
    if not envs.TPU_PP_LAST_STAGE_ASYNC_OUTPUT:
        return
    from vllm.v1.executor.multiproc_executor import WorkerProc

    if not getattr(WorkerProc, _PATCH_FLAG, False):
        changed = [
            name
            for name, digest in _WORKER_PROC_SOURCE_SHA256.items()
            if source_sha256(getattr(WorkerProc, name)) != digest
        ]
        if changed:
            logger.warning(
                "Pipeline last stage output thread not installed: vLLM's "
                "WorkerProc.%s differs from v0.34.0's.",
                ", WorkerProc.".join(changed),
            )
            return
        original = WorkerProc.worker_busy_loop

        @wraps(original)
        def worker_busy_loop(self: Any) -> None:
            if (
                not self.use_async_scheduling
                and self.worker.model_runner._pp_last_async_output
            ):
                # handle_output then queues every reply for this thread, which
                # sends them in call order with _send_reply.
                self.enqueue_output = partial(
                    _send_reply, self.enqueue_output, self.rank
                )
                self.async_output_queue = queue.Queue()
                self.async_output_copy_thread = threading.Thread(
                    target=self.async_output_busy_loop,
                    daemon=True,
                    name="WorkerAsyncOutputCopy",
                )
                self.async_output_copy_thread.start()
                self.use_async_scheduling = True
                logger.info(
                    "Pipeline last stage: worker %d sends its replies from an "
                    "output thread.",
                    self.rank,
                )
            original(self)

        WorkerProc.worker_busy_loop = worker_busy_loop
        setattr(WorkerProc, _PATCH_FLAG, True)
    _installed = True


def _reason_to_wait(vllm_config: Any) -> str | None:
    """What keeps this pipeline's last stage waiting for each step's sampled
    tokens; None if nothing does."""
    from vllm_torchtpu import utils
    from vllm_torchtpu.distributed.pp_slices import slices_requested

    parallel_config = vllm_config.parallel_config
    if vllm_config.scheduler_config.async_scheduling:
        return "async scheduling"
    if vllm_config.speculative_config is not None:
        return "speculative decoding"
    if vllm_config.model_config.runner_type == "pooling":
        return "a pooling model"
    if utils.get_dp_size(parallel_config) > 1:
        return "data parallelism"
    if (
        vllm_config.kv_transfer_config is not None
        or vllm_config.ec_transfer_config is not None
    ):
        return "a KV or EC transfer connector"
    if vllm_config.aux_output_config.enabled:
        return "routed-experts output"
    if slices_requested(vllm_config):
        return "a pipeline over several slices"
    if not _installed:
        return "vLLM's WorkerProc differs from v0.34.0's"
    return None


def returns_before_sampled_tokens(vllm_config: Any, is_last_stage: bool) -> bool:
    """Whether this worker's runner returns each step before its sampled tokens
    reach the host; the last stage of a pipeline logs which it does."""
    if (
        not envs.TPU_PP_LAST_STAGE_ASYNC_OUTPUT
        or not is_last_stage
        or vllm_config.parallel_config.pipeline_parallel_size <= 1
    ):
        return False
    reason = _reason_to_wait(vllm_config)
    if reason is not None:
        logger.warning(
            "Pipeline last stage waits for each step's sampled tokens although "
            "TPU_PP_LAST_STAGE_ASYNC_OUTPUT is set: %s.",
            reason,
        )
        return False
    logger.info(
        "Pipeline last stage returns each step before its sampled tokens reach "
        "the host (TPU_PP_LAST_STAGE_ASYNC_OUTPUT)."
    )
    return True
