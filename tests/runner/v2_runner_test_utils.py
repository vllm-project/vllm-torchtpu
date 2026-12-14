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
"""Builders for tests of the Model Runner V2 TPU runner: a runner with V2
request state but no model or TPU, and scheduler outputs to step it with."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from vllm import SamplingParams
from vllm.v1.core.sched.output import (
    CachedRequestData,
    NewRequestData,
    SchedulerOutput,
)

from vllm_torchtpu.runner.v2.block_tables import TPUBlockTables
from vllm_torchtpu.runner.v2.runner_base import TPUV2RunnerBase

VOCAB_SIZE = 100
MAX_NUM_REQS = 4
MAX_MODEL_LEN = 32


def make_runner(runner_cls: type[TPUV2RunnerBase]) -> TPUV2RunnerBase:
    """A ``runner_cls`` with V2 request state and one KV cache group, built
    without the constructor, which needs a TPU and a model."""
    runner = object.__new__(runner_cls)
    runner.max_num_reqs = MAX_NUM_REQS
    runner.max_model_len = MAX_MODEL_LEN
    runner.max_num_tokens = 64
    runner.model_config = SimpleNamespace(get_vocab_size=lambda: VOCAB_SIZE)
    runner.pcp_manager = None
    # Set by TPUModelRunner.__init__: one-token queries count as decodes.
    runner.reorder_batch_threshold = 1
    runner._init_request_state()
    runner.model_state = MagicMock()
    runner._set_block_tables(
        TPUBlockTables([16], [16], MAX_NUM_REQS, [4], runner._batch_rows)
    )
    return runner


def new_request(req_id, prompt, *, prefill=None, block_ids=(1,), params=None):
    return NewRequestData(
        req_id=req_id,
        prompt_token_ids=list(prompt),
        mm_features=[],
        sampling_params=params or SamplingParams(temperature=0.0, max_tokens=8),
        pooling_params=None,
        block_ids=(list(block_ids),),
        num_computed_tokens=0,
        lora_request=None,
        prefill_token_ids=list(prompt if prefill is None else prefill),
    )


def scheduler_output(
    *, new=(), cached=(), finished=(), preempted=None, num_scheduled=None
) -> SchedulerOutput:
    """A scheduler output for one step.

    ``cached`` entries are ``(req_id, num_computed_tokens, num_output_tokens)``
    or the same with a fourth item, the request's new block ids. Every cached
    request is scheduled one token and a new request its whole prefill, unless
    ``num_scheduled`` gives another count for the request.
    """
    output = SchedulerOutput.make_empty()
    output.scheduled_new_reqs = list(new)
    output.scheduled_cached_reqs = CachedRequestData(
        req_ids=[c[0] for c in cached],
        new_token_ids=[[] for _ in cached],
        new_block_ids=[(list(c[3]),) if len(c) > 3 else None for c in cached],
        num_computed_tokens=[c[1] for c in cached],
        num_output_tokens=[c[2] for c in cached],
    )
    # Scheduler order: running requests first, then new ones.
    output.num_scheduled_tokens = {c[0]: 1 for c in cached}
    output.num_scheduled_tokens.update(
        {r.req_id: len(r.prefill_token_ids) for r in new}
    )
    output.num_scheduled_tokens.update(num_scheduled or {})
    output.total_num_scheduled_tokens = sum(output.num_scheduled_tokens.values())
    output.finished_req_ids = set(finished)
    output.preempted_req_ids = preempted
    return output


def run_step(runner, **kwargs) -> SchedulerOutput:
    """Run one scheduler output through the V2 request bookkeeping."""
    output = scheduler_output(**kwargs)
    TPUV2RunnerBase._update_states(runner, output)
    return output
