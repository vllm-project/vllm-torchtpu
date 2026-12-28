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
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.request_queue import FCFSRequestQueue

from vllm_torchtpu.core.async_steps_scheduler import AsyncExtraStepsScheduler
from vllm_torchtpu.core.bucket_fit import prefill_buckets, rows_past_bucket

BUCKETS = [256, 512, 1024, 2048, 3072, 4096, 8192]


def _config(compile_sizes, dp=1, max_num_seqs=128):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            data_parallel_size=dp,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            pipeline_parallel_size=1,
        ),
        compilation_config=SimpleNamespace(compile_sizes=compile_sizes),
        scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs),
    )


def _decode(req_id, outputs=10, prompt=1024, eligible=0, placeholders=1):
    # Past its prompt with one step in flight: its next token is computed
    # (num_computed_tokens counts the placeholder) but not yet known.
    return SimpleNamespace(
        request_id=req_id,
        num_prompt_tokens=prompt,
        num_tokens=prompt + outputs,
        num_tokens_with_spec=prompt + outputs,
        num_computed_tokens=prompt + outputs + placeholders - 1,
        num_output_placeholders=placeholders,
        num_output_tokens=outputs,
        next_decode_eligible_step=eligible,
        max_tokens=1024,
    )


def _prompt(req_id, tokens=1024, computed=0):
    return SimpleNamespace(
        request_id=req_id,
        num_prompt_tokens=tokens,
        num_tokens=tokens,
        num_computed_tokens=computed,
    )


def _scheduler(running=(), waiting=(), buckets=BUCKETS, budget=8192):
    scheduler = AsyncExtraStepsScheduler.__new__(AsyncExtraStepsScheduler)
    scheduler._fit_buckets = buckets
    scheduler._mamba_split = False
    scheduler._trimmed = set()
    scheduler._missed_head = None
    scheduler._num_trimmed = 0
    scheduler._pause_state = PauseState.UNPAUSED
    scheduler.current_step = 41
    scheduler.running = list(running)
    scheduler.waiting = FCFSRequestQueue(waiting)
    scheduler.kv_holding_waiting = FCFSRequestQueue()
    scheduler.async_kv_waiting = FCFSRequestQueue()
    scheduler.max_num_active_reqs = 128
    scheduler.num_waiting_for_streaming_input = 0
    scheduler.max_num_scheduled_tokens = budget
    return scheduler


def _schedule(scheduler, num_tokens=None):
    """One step in which the base scheduler gives every request what it
    asks for, through the split hook; returns {request id: tokens}. The
    output holds ``num_tokens`` tokens if given, else what was scheduled."""
    scheduled = {}

    def base_schedule(self, throttle_prefills=False):
        for request in [*self.running, *self.waiting]:
            if request.num_computed_tokens < request.num_prompt_tokens:
                want = request.num_tokens - request.num_computed_tokens
            else:
                want = 1
            scheduled[request.request_id] = self._mamba_block_aligned_split(
                request, want
            )
        total = sum(scheduled.values()) if num_tokens is None else num_tokens
        return SimpleNamespace(total_num_scheduled_tokens=total)

    with patch.object(AsyncScheduler, "schedule", base_schedule):
        scheduler.schedule()
    scheduler.current_step += 1
    return scheduled


@pytest.mark.parametrize(
    "num_tokens,rows",
    [(3073, 1), (3072, 0), (2050, 2), (200, 0), (4097, 1), (9000, 808)],
)
def test_rows_past_bucket(num_tokens, rows):
    assert rows_past_bucket(num_tokens, BUCKETS) == rows


def test_prefill_buckets_skip_the_decode_only_ones(monkeypatch):
    monkeypatch.setenv("TPU_DECODE_ONLY_BUCKETS", "1")
    sizes = [8, 16, 32, 64, 128, 256, 1024, 3072]
    assert prefill_buckets(_config(sizes)) == [256, 1024, 3072]
    assert prefill_buckets(_config(sizes, max_num_seqs=4)) == sizes[1:]
    monkeypatch.setenv("TPU_DECODE_ONLY_BUCKETS", "0")
    assert prefill_buckets(_config(sizes)) == sizes


def test_prefill_buckets_off_under_data_parallel_lockstep():
    assert prefill_buckets(_config([256, 1024], dp=2)) is None


def test_a_full_prompt_step_spilled_by_a_decode_trims_the_last_prompt():
    # A request decoding while three 1024-token prompts arrive: 3073 tokens
    # would pad to 4096. The last prompt leaves its last token to the next
    # step, and this one fills 3072.
    lead = _decode("lead")
    scheduler = _scheduler(running=[lead], waiting=[_prompt(f"p{i}") for i in range(3)])
    scheduled = _schedule(scheduler)
    assert scheduled == {"lead": 1, "p0": 1024, "p1": 1024, "p2": 1023}
    assert scheduler._num_trimmed == 1
    assert scheduler._trimmed == set()


def test_each_trimmed_prompt_gives_up_one_token():
    decodes = [_decode(f"d{i}") for i in range(2)]
    prompts = [_prompt(f"p{i}") for i in range(2)]
    scheduled = _schedule(_scheduler(running=decodes, waiting=prompts))
    assert scheduled == {"d0": 1, "d1": 1, "p0": 1023, "p1": 1023}


def test_a_running_prompt_chunk_can_be_trimmed():
    lead = _decode("lead")
    chunk = _prompt("chunk", tokens=3072, computed=1024)
    scheduled = _schedule(_scheduler(running=[lead, chunk]))
    assert scheduled == {"lead": 1, "chunk": 2047}


def test_no_bucket_to_fit_leaves_the_step_alone():
    lead = _decode("lead")
    scheduler = _scheduler(
        running=[lead],
        waiting=[_prompt(f"p{i}") for i in range(3)],
        buckets=[256, 512, 1024, 2048, 4096, 8192],
    )
    assert _schedule(scheduler)["p2"] == 1024


def test_a_step_that_fills_the_budget_is_left_alone():
    decodes = [_decode(f"d{i}") for i in range(4)]
    scheduler = _scheduler(running=decodes, waiting=[_prompt("p", tokens=8192)])
    assert _schedule(scheduler)["p"] == 8192


def test_more_spill_than_prompts_is_left_alone():
    decodes = [_decode(f"d{i}") for i in range(3)]
    scheduler = _scheduler(running=decodes, waiting=[_prompt("p", tokens=3071)])
    assert _schedule(scheduler)["p"] == 3071
    assert scheduler._num_trimmed == 0


def test_a_one_token_prompt_is_not_trimmed():
    lead = _decode("lead")
    scheduler = _scheduler(
        running=[lead], waiting=[_prompt("p", tokens=3071), _prompt("q", tokens=1)]
    )
    assert _schedule(scheduler) == {"lead": 1, "p": 3070, "q": 1}


def test_ineligible_and_finishing_decodes_are_not_counted():
    # One request already waits for a later step, one has its last token in
    # flight; only the third decodes, so the step holds 2049 tokens.
    waiting_one = _decode("later", eligible=50)
    finishing = _decode("last", outputs=1023, placeholders=1)
    finishing.num_computed_tokens += 1
    lead = _decode("lead")
    scheduler = _scheduler(
        running=[waiting_one, finishing, lead], waiting=[_prompt("p", tokens=2048)]
    )
    assert _schedule(scheduler)["p"] == 2047


def test_a_step_that_misses_its_bucket_rests_the_rule_for_that_queue_head():
    # The prompts did not fit in the KV cache: the step ran the decode only.
    # Until another request heads the queue, nothing is trimmed.
    lead = _decode("lead")
    prompts = [_prompt(f"p{i}") for i in range(3)]
    scheduler = _scheduler(running=[lead], waiting=prompts)
    _schedule(scheduler, num_tokens=1)
    assert scheduler._missed_head == "p0"
    assert _schedule(scheduler, num_tokens=1)["p2"] == 1024
    assert scheduler._num_trimmed == 1
    scheduler.waiting.popleft()
    assert _schedule(scheduler)["p2"] == 1023
    assert scheduler._missed_head is None


def test_a_paused_scheduler_trims_nothing():
    lead = _decode("lead")
    scheduler = _scheduler(running=[lead], waiting=[_prompt(f"p{i}") for i in range(3)])
    scheduler._pause_state = PauseState.PAUSED_NEW
    assert _schedule(scheduler)["p2"] == 1024


def test_a_resumed_request_leaves_exactly_one_token():
    # Preempted after 5 output tokens: it replays prompt and outputs.
    lead = _decode("lead")
    resumed = _prompt("r", tokens=1024)
    resumed.num_tokens = 1029
    scheduler = _scheduler(running=[lead], waiting=[resumed, _prompt("p", 2043)])
    assert _schedule(scheduler) == {"lead": 1, "r": 1029, "p": 2042}
    scheduler = _scheduler(running=[lead], waiting=[_prompt("p", 2043), resumed])
    assert _schedule(scheduler) == {"lead": 1, "p": 2043, "r": 1028}


def test_a_running_resumed_request_counts_every_token_it_replays():
    resumed = _prompt("r", tokens=1024, computed=512)
    resumed.num_tokens = 1029
    lead = _decode("lead")
    scheduler = _scheduler(running=[lead, resumed], waiting=[_prompt("p", 2555)])
    assert _schedule(scheduler) == {"lead": 1, "r": 517, "p": 2554}
