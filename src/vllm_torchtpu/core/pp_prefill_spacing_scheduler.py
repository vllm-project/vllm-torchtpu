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
"""SRPT / sibling-hold prefill scheduling on a pipeline-parallel engine.

`SyncPrefillSpacingScheduler` (SRPT order, prefix sibling hold, spacing
policies) and `TpuPipelineChunkScheduler` (prefill chunks cut to a per-step
time budget, small steps spread over the stages when work is short) are
both cooperative subclasses of vLLM's synchronous ``Scheduler``: the first
reorders and holds requests around ``schedule``, the second seeds a step
budget before it and clips each prefill chunk at
``_mamba_block_aligned_split``. This class stacks them, policy first:

    SyncPrefillSpacingPipelineChunkScheduler -> SyncPrefillSpacingScheduler
    -> ... -> SyncPrefixAwareScheduler -> TpuPipelineChunkScheduler
    -> Scheduler

Select it with ``--scheduler-cls vllm_torchtpu.core.pp_prefill_spacing_
scheduler.SyncPrefillSpacingPipelineChunkScheduler``; the platform then
installs the stage cost model as for the plain pipeline chunk scheduler
(`pp_chunk_scheduler.uses_dynamic_chunks`).

On a pipeline several steps are in flight, so the spacing mixin's
schedule-to-update step timing spans the pipeline's depth, not one step:
its decode-side policies (TPOT target, priced holds, cadence) would read
inflated step times. A prefill-only KV producer runs no decode steps and
keeps those policies off; SRPT and sibling hold only order and admit
requests and do not read step times.
"""

from vllm_torchtpu.core.pp_chunk_scheduler import TpuPipelineChunkScheduler
from vllm_torchtpu.core.prefill_spacing_scheduler import SyncPrefillSpacingScheduler

SCHEDULER_CLS = (
    "vllm_torchtpu.core.pp_prefill_spacing_scheduler."
    "SyncPrefillSpacingPipelineChunkScheduler"
)


class SyncPrefillSpacingPipelineChunkScheduler(
    SyncPrefillSpacingScheduler, TpuPipelineChunkScheduler
):
    """SRPT / sibling hold over pipeline chunk sizing (module docstring)."""
