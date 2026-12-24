# SPDX-License-Identifier: Apache-2.0
"""The last pipeline stage sends each step's result from an output thread
(TPU_PP_LAST_STAGE_ASYNC_OUTPUT).

Without async scheduling, vLLM's worker process sends a step's result from
its main thread, and the result of ``sample_tokens`` waits for the step's
sampled tokens to reach the host. On the last stage of a pipeline that wait
holds the next step: the stage reads the next ``execute_model`` only after it
has sent this result, so its device idles from the end of one forward until
the host has received the tokens, sent them, read the next step, prepared
its inputs and launched it (about 10 ms a step on a GLM-5.2 PP4 prefill).

With the flag set, every worker process (every stage and rank, and a
synchronous server without a pipeline too, where nothing is deferred) routes
every result through vLLM's own async-scheduling output thread
(``WorkerProc.async_output_busy_loop``): one queue, so results go out in the
order of the calls, and the thread waits for
a result's tokens (``AsyncModelRunnerOutput.get_output``) while the main
thread prepares and launches the next step. The last stage's runner returns
its ``AsyncTPUModelRunnerOutput`` unresolved and records the step's sampled
tokens in its persistent batch later (``TPUModelRunner._commit_sampled``).
"""

import queue
import threading

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


def enabled(parallel_config, scheduler_config) -> bool:
    """Whether a pipeline's last stage sends its results from the output
    thread: the flag is set, there is a pipeline, and the engine does not
    schedule asynchronously (vLLM's own output thread runs then)."""
    return (
        envs.TPU_PP_LAST_STAGE_ASYNC_OUTPUT
        and parallel_config.pipeline_parallel_size > 1
        and not scheduler_config.async_scheduling
    )


def patch_worker_output_thread() -> None:
    """Send every result of this worker process from vLLM's output thread
    when TPU_PP_LAST_STAGE_ASYNC_OUTPUT is set. Installed in the worker
    process; idempotent."""
    if not envs.TPU_PP_LAST_STAGE_ASYNC_OUTPUT:
        return
    from vllm.v1.executor.multiproc_executor import WorkerProc

    if getattr(WorkerProc, "_tpu_output_thread_patch", False):
        return
    handle_output = WorkerProc.handle_output

    def handle_output_from_thread(self, output) -> None:
        if self.use_async_scheduling:
            return handle_output(self, output)
        if getattr(self, "_tpu_output_thread", None) is None:
            self.async_output_queue = queue.Queue()
            self._tpu_output_thread = threading.Thread(
                target=self.async_output_busy_loop,
                daemon=True,
                name="WorkerAsyncOutputCopy",
            )
            self._tpu_output_thread.start()
            logger.info(
                "TPU_PP_LAST_STAGE_ASYNC_OUTPUT: this worker sends its results "
                "from an output thread."
            )
        self.async_output_queue.put(output)

    WorkerProc.handle_output = handle_output_from_thread
    WorkerProc._tpu_output_thread_patch = True
