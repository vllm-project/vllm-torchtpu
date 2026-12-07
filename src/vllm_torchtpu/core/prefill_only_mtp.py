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
(``prefill_only_mtp``, the rule the runner reads too). Its runner refuses
any step that schedules a request past its prompt.

vLLM's waiting loop in ``Scheduler.schedule()`` (vLLM 0.34) pads a request
that has one prompt token left after a prefix hit to
``1 + num_spec_tokens`` rows of a verify step, with placeholder drafts. On
a prefill-only MTP engine that padded row reaches the runner's refusal.
The same loop drops the padding itself when ``_mamba_block_aligned_split``
returns any other chunk size, and that split is the only point between the
padding and the slot allocation that a scheduler can override. So on these
engines every scheduler gets a split that first ends a prefill chunk at the
prompt end, then runs the scheduler's own split if vLLM would have called
it. The request is scheduled as its one prompt token with no draft rows.
Nothing else changes: a prefill chunk never has more new tokens than prompt
left, and a request past its prompt is passed through untouched.

A scheduler class that overrides ``_mamba_block_aligned_split`` is left
alone. Installing the cut from inside ``Scheduler.__init__`` would shadow
that override on the instance, and a subclass that turns the split on after
``Scheduler.__init__`` returns would then never reach it.
``TpuPipelineChunkScheduler`` is such a class; it gets the same cut inside
its own split from #3974.
"""

from collections.abc import Callable
from functools import wraps
from typing import TYPE_CHECKING, Any

from vllm.v1.core.sched.scheduler import Scheduler

from vllm_torchtpu.core.pp_chunk_scheduler import _prefill_end
from vllm_torchtpu.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)


def prefill_only_mtp(vllm_config: "VllmConfig") -> bool:
    """Whether MTP runs over prefill chunks only, never verifying.

    A context-parallel or pipeline-parallel producer drafts to fill the
    draft layer's KV for a decode peer, so the decode/verify programs are
    never compiled or warmed (``TPUModelRunner._warmup_mtp_prefill``). The
    runner refuses any step past a request's prompt on such an engine, and
    ``patch_prompt_end_cut`` installs the cut on its scheduler; both read
    this rule.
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
        # Same prefill end as vLLM's split and the chunk scheduler: resumed
        # requests replay their output tokens as prompt.
        if start < _prefill_end(request):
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
    """Install the cut on every scheduler a prefill-only MTP engine builds,
    unless its class has its own ``_mamba_block_aligned_split``."""
    if Scheduler.__dict__.get("_tpu_prompt_end_cut_patch", False):
        return
    original_init = Scheduler.__init__

    @wraps(original_init)
    def init(self: Scheduler, vllm_config: "VllmConfig", *args, **kwargs) -> None:
        original_init(self, vllm_config, *args, **kwargs)
        if (
            prefill_only_mtp(vllm_config)
            and type(self)._mamba_block_aligned_split
            is Scheduler._mamba_block_aligned_split
        ):
            install_prompt_end_cut(self)
            logger.info(
                "Prefill-only MTP: %s ends a waiting request's chunk at its "
                "prompt, so a last prompt token is not padded into a verify row",
                type(self).__name__,
            )

    # TODO(https://github.com/vllm-project/vllm/pull/72572):
    # remove this wrapper, install_prompt_end_cut and the registry entry once
    # the vLLM pin exposes SchedulerConfig.spec_decode_padding: the platform's
    # config check then turns it off for prefill_only_mtp engines, whatever the
    # scheduler class. Remove them as well once #3583 is in main, whose runner
    # strip drops these padded rows whichever scheduler built the step.
    Scheduler.__init__ = init
    Scheduler._tpu_prompt_end_cut_patch = True
