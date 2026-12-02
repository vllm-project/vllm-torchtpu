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
"""End a waiting request's chunk at its prompt on prefill-only MTP engines.

An engine with prefill context parallelism or more than one pipeline stage
runs MTP over prompt chunks only and never verifies a draft
(``TPUModelRunner._prefill_only_mtp``). Its runner refuses any step that
schedules a request past its prompt.

vLLM's waiting loop pads a request that has one prompt token left after a
prefix hit to ``1 + num_spec_tokens`` rows of a verify step, with
placeholder drafts (``Scheduler.schedule``, vllm v0.34.0
``vllm/v1/core/sched/scheduler.py:1358-1380``). On a prefill-only MTP
engine that padded row reaches the runner's refusal. vLLM drops the padding
itself when ``_mamba_block_aligned_split`` returns any other chunk size
(``:1400-1420``), and that split is the only point between the padding and
the slot allocation that a scheduler can override. So on these engines
every scheduler gets a split that first ends a prefill chunk at the prompt
end, then runs the scheduler's own split if vLLM would have called it. The
request is scheduled as its one prompt token with no draft rows. Nothing
else changes: a prefill chunk never has more new tokens than prompt left,
and a request past its prompt is passed through untouched.

``TpuPipelineChunkScheduler`` is left alone. It routes every request through
the split itself and records the Mamba flag after ``Scheduler.__init__``
returns, so it carries the same cut inside its own split.
"""

from collections.abc import Callable
from functools import wraps
from typing import TYPE_CHECKING, Any

from vllm.v1.core.sched.scheduler import Scheduler

from vllm_torchtpu.core.pp_chunk_scheduler import TpuPipelineChunkScheduler
from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)


def prefill_only_mtp(vllm_config: "VllmConfig") -> bool:
    """Whether the engine runs MTP over prompts only and never verifies.

    The rule of ``TPUModelRunner._prefill_only_mtp``, read from the config
    the scheduler is built with: an MTP draft with prefill context
    parallelism or more than one pipeline stage.
    """
    spec = vllm_config.speculative_config
    parallel = vllm_config.parallel_config
    return (
        spec is not None
        and spec.method == "mtp"
        and (
            parallel.prefill_context_parallel_size > 1
            or parallel.pipeline_parallel_size > 1
        )
    )


def install_prompt_end_cut(scheduler: Scheduler) -> None:
    """Give ``scheduler`` a split that ends a prefill chunk at the prompt."""
    split: Callable[..., int] = scheduler._mamba_block_aligned_split
    needs_split = scheduler.need_mamba_block_aligned_split

    def cut_at_prompt_end(
        request: Any,
        num_new_tokens: int,
        num_new_local_computed_tokens: int = 0,
        num_external_computed_tokens: int = 0,
    ) -> int:
        start = (
            request.num_computed_tokens
            + num_new_local_computed_tokens
            + num_external_computed_tokens
        )
        # Same prefill end as vLLM's split: resumed requests replay their
        # output tokens as prompt.
        if start < max(request.num_prompt_tokens, request.num_tokens - 1):
            num_new_tokens = min(num_new_tokens, request.num_tokens - start)
        if needs_split:
            return split(
                request,
                num_new_tokens,
                num_new_local_computed_tokens,
                num_external_computed_tokens,
            )
        return num_new_tokens

    scheduler._mamba_block_aligned_split = cut_at_prompt_end
    scheduler.need_mamba_block_aligned_split = True


def patch_prompt_end_cut() -> None:
    """Install the cut on every scheduler a prefill-only MTP engine builds."""
    if Scheduler.__dict__.get("_tpu_prompt_end_cut_patch", False):
        return
    original_init = Scheduler.__init__

    @wraps(original_init)
    def init(self: Scheduler, vllm_config: "VllmConfig", *args, **kwargs) -> None:
        original_init(self, vllm_config, *args, **kwargs)
        if prefill_only_mtp(vllm_config) and not isinstance(
            self, TpuPipelineChunkScheduler
        ):
            install_prompt_end_cut(self)
            logger.info(
                "Prefill-only MTP: %s ends a waiting request's chunk at its "
                "prompt, so a last prompt token is not padded into a verify row",
                type(self).__name__,
            )

    Scheduler.__init__ = init
    Scheduler._tpu_prompt_end_cut_patch = True
