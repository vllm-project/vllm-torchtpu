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
"""``TPUV2RunnerBase`` request bookkeeping: what the step code sees in
``input_batch`` and ``requests`` after each scheduler output, with requests
added, updated and removed by Model Runner V2's own methods."""

from types import SimpleNamespace

import pytest
import torch
from v2_runner_test_utils import (
    VOCAB_SIZE,
    make_runner,
    new_request,
    run_step,
    scheduler_output,
)
from vllm import SamplingParams

from vllm_torchtpu.runner.v2.runner_base import (
    TPUV2RunnerBase,
    _unsupported_features,
)


@pytest.fixture
def runner() -> TPUV2RunnerBase:
    return make_runner(TPUV2RunnerBase)


def _row(runner, req_id):
    return runner.req_states.req_id_to_index[req_id]


def test_new_requests_are_visible_to_the_step_code(runner):
    params = SamplingParams(temperature=0.7, top_k=5, max_tokens=8)
    run_step(
        runner,
        new=[
            new_request("a", [1, 2, 3], block_ids=(4, 5)),
            new_request("b", [6, 7], params=params),
        ],
    )

    batch = runner.input_batch
    # Shortest prefill first: V2's batch order.
    assert batch.req_ids == ["b", "a"]
    assert batch.num_prompt_tokens[0:2].tolist() == [2, 3]
    assert batch.num_tokens_no_spec[0:2].tolist() == [2, 3]
    assert batch.token_ids_cpu[1, :3].tolist() == [1, 2, 3]
    assert batch.block_table[0].get_cpu_tensor()[1:2, :3].tolist() == [[4, 5, 0]]
    assert not batch.all_greedy
    assert batch.top_k_cpu_tensor.tolist() == [5, VOCAB_SIZE]

    record = runner.requests["a"]
    assert record.prompt_token_ids == [1, 2, 3]
    assert record.num_prompt_tokens == 3
    assert record.output_token_ids == []
    assert runner.requests["b"].sampling_params is params


def test_running_requests_keep_their_rows_when_one_finishes(runner):
    run_step(runner, new=[new_request(r, [i + 1]) for i, r in enumerate("abcd")])
    rows = {r: _row(runner, r) for r in "abcd"}

    # "b" finishes and "e" arrives with a five-token prompt in the same step.
    run_step(
        runner,
        new=[new_request("e", [9, 9, 9, 9, 9])],
        cached=[("a", 1, 1), ("c", 1, 1), ("d", 1, 1)],
        finished=["b"],
    )

    assert {r: _row(runner, r) for r in "acd"} == {r: rows[r] for r in "acd"}
    assert _row(runner, "e") == rows["b"]
    assert "b" not in runner.requests
    # Decode requests lead, in scheduler order; the prefill comes last.
    assert runner.input_batch.req_ids == ["a", "c", "d", "e"]
    assert runner.input_batch.rows.tolist() == [
        rows["a"],
        rows["c"],
        rows["d"],
        rows["b"],
    ]


def test_batch_keeps_the_region_order_of_the_default_runner(runner):
    # Three requests start; the scheduler splits two long prompts into chunks.
    run_step(
        runner,
        new=[
            new_request("decode", [1, 2]),
            new_request("short", [1, 2, 3, 4, 5, 6]),
            new_request("long", list(range(10))),
        ],
        num_scheduled={"short": 5, "long": 2},
    )

    # Next step: "short" has one prompt token left, "long" gets four more,
    # "decode" samples its next token and "first" arrives.
    run_step(
        runner,
        new=[new_request("first", [7, 8, 9])],
        cached=[("long", 2, 0), ("short", 5, 0), ("decode", 2, 0)],
        num_scheduled={"long": 4},
    )

    # Decode, one-token prefill continuation, longer continuation, first chunk.
    assert runner.input_batch.req_ids == ["decode", "short", "long", "first"]
    assert runner.input_batch.rows.tolist() == [
        _row(runner, r) for r in ("decode", "short", "long", "first")
    ]


def test_running_request_takes_scheduler_progress_and_new_blocks(runner):
    run_step(runner, new=[new_request("a", [1, 2, 3], block_ids=(4,))])

    run_step(runner, cached=[("a", 3, 0, (7,))])

    assert runner.input_batch.num_computed_tokens_cpu[0] == 3
    assert runner.requests["a"].num_computed_tokens == 3
    assert runner.input_batch.block_table[0].get_cpu_tensor()[0:1, :3].tolist() == [
        [4, 7, 0]
    ]


def test_request_that_sat_out_a_step_takes_its_tokens_from_its_record(runner):
    run_step(runner, new=[new_request("a", [1, 2]), new_request("b", [3, 4])])
    # "a" is not scheduled. The step code settles its sampled token in the
    # record only, because "a" is not in the batch.
    run_step(runner, cached=[("b", 2, 0)])
    assert runner.input_batch.req_ids == ["b"]
    runner.requests["a"].output_token_ids.append(77)

    run_step(runner, cached=[("a", 2, 1), ("b", 3, 1)])

    row = _row(runner, "a")
    assert runner.req_states.all_token_ids_np[row, :3].tolist() == [1, 2, 77]
    assert runner.req_states.total_len_np[row] == 3


def test_request_in_consecutive_batches_keeps_the_tokens_in_its_row(runner):
    run_step(runner, new=[new_request("a", [1, 2])])
    # Async scheduling: the row holds the sampled token, the record still a
    # placeholder for it.
    runner.input_batch.token_ids_cpu[0, 2:3] = [55]
    runner.input_batch.num_tokens_no_spec[0] = 3
    runner.requests["a"].output_token_ids.append(0)

    run_step(runner, cached=[("a", 2, 1)])

    row = _row(runner, "a")
    assert runner.req_states.all_token_ids_np[row, :3].tolist() == [1, 2, 55]
    assert runner.req_states.total_len_np[row] == 3


def test_output_tokens_the_scheduler_discarded_are_dropped(runner):
    run_step(runner, new=[new_request("a", [1, 2])])
    runner.requests["a"].output_token_ids.extend([5, 6, 7])
    runner.input_batch.num_tokens_no_spec[0] = 5

    # The scheduler kept one output token (for example after a failed KV load).
    run_step(runner, cached=[("a", 2, 1)])

    assert runner.requests["a"].output_token_ids == [5]
    assert runner.input_batch.num_tokens_no_spec[0] == 3


def test_preempted_request_is_removed_and_resumes_as_a_new_request(runner):
    run_step(runner, new=[new_request("a", [1, 2]), new_request("b", [3])])

    run_step(runner, cached=[("b", 1, 1)], preempted={"a"})
    assert "a" not in runner.requests
    assert "a" not in runner.req_states.req_id_to_index

    # Resumed with the two tokens it generated before preemption.
    run_step(
        runner,
        new=[new_request("a", [1, 2], prefill=[1, 2, 8, 9])],
        cached=[("b", 2, 2)],
    )

    assert runner.requests["a"].output_token_ids == [8, 9]
    assert runner.requests["a"].num_tokens == 4
    index = runner.input_batch.req_id_to_index["a"]
    assert runner.input_batch.token_ids_cpu[index, :4].tolist() == [1, 2, 8, 9]
    assert runner.input_batch.num_prompt_tokens[index] == 2
    assert runner.input_batch.num_tokens_no_spec[index] == 4


def test_step_without_scheduled_tokens_has_an_empty_batch(runner):
    run_step(runner, new=[new_request("a", [1, 2])])

    run_step(runner, finished=["a"])

    assert runner.input_batch.num_reqs == 0
    assert runner.input_batch.req_id_to_index == {}
    assert runner.req_states.num_reqs == 0


def test_prompt_logprobs_are_tracked_for_requests_in_prefill(runner):
    params = SamplingParams(temperature=0.0, max_tokens=8, prompt_logprobs=3)
    run_step(
        runner,
        new=[
            new_request("fresh", [1, 2], params=params),
            # Resumed after preemption: its prompt logprobs are already out.
            new_request("resumed", [1, 2], prefill=[1, 2, 5], params=params),
            new_request("plain", [1, 2]),
        ],
    )
    assert runner.num_prompt_logprobs == {"fresh": 3}

    run_step(runner, cached=[("resumed", 3, 1), ("plain", 2, 0)], finished=["fresh"])
    assert runner.num_prompt_logprobs == {}


def test_blocks_to_zero_are_ignored(runner):
    output = scheduler_output(new=[new_request("a", [1, 2])])
    output.new_block_ids_to_zero = [1]

    # V2's `update_requests` would need a KV block zeroer; TPU needs none.
    TPUV2RunnerBase._update_states(runner, output)

    assert runner.input_batch.req_ids == ["a"]


def test_running_request_survives_a_step_that_schedules_nothing(runner):
    run_step(runner, new=[new_request("a", [1, 2])])
    row = _row(runner, "a")

    run_step(runner)
    assert runner.input_batch.num_reqs == 0
    assert _row(runner, "a") == row
    assert "a" in runner.requests

    run_step(runner, cached=[("a", 2, 0)])
    assert runner.input_batch.req_ids == ["a"]
    assert runner.input_batch.token_ids_cpu[0, :2].tolist() == [1, 2]


def test_finished_id_resubmitted_in_the_same_step_is_a_new_request(runner):
    run_step(runner, new=[new_request("a", [1, 2])])
    runner.requests["a"].output_token_ids.append(5)

    run_step(runner, new=[new_request("a", [7, 8, 9])], finished=["a"])

    assert runner.req_states.num_reqs == 1
    assert runner.requests["a"].prompt_token_ids == [7, 8, 9]
    assert runner.requests["a"].output_token_ids == []
    assert runner.input_batch.token_ids_cpu[0, :3].tolist() == [7, 8, 9]
    assert runner.input_batch.num_tokens_no_spec[0] == 3


def test_new_data_for_a_running_id_replaces_the_request(runner):
    """A streaming-input update re-sends a running request as a new one."""
    run_step(runner, new=[new_request("a", [1, 2])])

    run_step(runner, new=[new_request("a", [1, 2, 3, 4])])

    assert runner.req_states.num_reqs == 1
    assert runner.requests["a"].num_prompt_tokens == 4
    assert runner.input_batch.token_ids_cpu[0, :4].tolist() == [1, 2, 3, 4]


def test_swapped_batch_positions_do_not_leak_into_the_next_step(runner):
    run_step(runner, new=[new_request("a", [1]), new_request("b", [2])])
    assert runner.input_batch.req_ids == ["a", "b"]
    runner.input_batch.swap_states(0, 1)
    assert runner.input_batch.token_ids_cpu[0, 0] == 2

    run_step(runner, cached=[("a", 1, 0), ("b", 1, 0)])

    assert runner.input_batch.req_ids == ["a", "b"]
    assert runner.input_batch.token_ids_cpu[0, 0] == 1
    assert runner.input_batch.token_ids_cpu[1, 0] == 2


def test_discarded_output_tokens_are_dropped_for_a_request_that_sat_out(runner):
    run_step(runner, new=[new_request("a", [1, 2]), new_request("b", [3])])
    run_step(runner, cached=[("b", 1, 0)])
    runner.requests["a"].output_token_ids.extend([5, 6])

    # "a" returns; the scheduler kept one of its two output tokens.
    run_step(runner, cached=[("a", 2, 1), ("b", 2, 1)])

    row = _row(runner, "a")
    assert runner.requests["a"].output_token_ids == [5]
    assert runner.req_states.all_token_ids_np[row, :3].tolist() == [1, 2, 5]
    assert runner.req_states.total_len_np[row] == 3


def test_finished_request_leaves_no_logprob_token_ids_behind(runner):
    params = SamplingParams(temperature=0.0, max_tokens=8, logprob_token_ids=[4, 5])
    run_step(runner, new=[new_request("a", [1, 2], params=params)])
    assert runner.input_batch.logprob_token_ids == {"a": [4, 5]}

    run_step(runner, new=[new_request("b", [3])], finished=["a"])

    assert runner.sampler.logprob_token_ids == {}
    assert runner.input_batch.logprob_token_ids == {}


def _config(**overrides):
    values = {
        "speculative_config": None,
        "lora_config": None,
        "runner_type": "generate",
        "supports_multimodal_inputs": False,
        "enable_prompt_embeds": False,
        "pipeline_parallel_size": 1,
        "data_parallel_size": 1,
        "prefill_context_parallel_size": 1,
        "decode_context_parallel_size": 1,
        "kv_transfer_config": None,
    }
    values.update(overrides)
    return SimpleNamespace(
        speculative_config=values["speculative_config"],
        lora_config=values["lora_config"],
        kv_transfer_config=values["kv_transfer_config"],
        model_config=SimpleNamespace(
            runner_type=values["runner_type"],
            supports_multimodal_inputs=values["supports_multimodal_inputs"],
            enable_prompt_embeds=values["enable_prompt_embeds"],
        ),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=values["pipeline_parallel_size"],
            data_parallel_size=values["data_parallel_size"],
            prefill_context_parallel_size=values["prefill_context_parallel_size"],
            decode_context_parallel_size=values["decode_context_parallel_size"],
        ),
    )


def test_text_generation_config_is_supported():
    assert _unsupported_features(_config()) == []


@pytest.mark.parametrize(
    ("override", "feature"),
    [
        ({"speculative_config": object()}, "speculative decoding"),
        ({"runner_type": "pooling"}, "pooling models"),
        ({"supports_multimodal_inputs": True}, "multimodal inputs"),
        ({"enable_prompt_embeds": True}, "prompt embeddings"),
        ({"lora_config": object()}, "LoRA"),
        ({"pipeline_parallel_size": 2}, "pipeline parallelism"),
        ({"data_parallel_size": 2}, "data parallelism"),
        ({"prefill_context_parallel_size": 2}, "prefill context parallelism"),
        ({"decode_context_parallel_size": 2}, "decode context parallelism"),
        ({"kv_transfer_config": object()}, "KV transfer connectors"),
    ],
)
def test_unsupported_feature_is_reported(override, feature):
    assert _unsupported_features(_config(**override)) == [feature]


def test_constructor_rejects_unsupported_features():
    with pytest.raises(NotImplementedError, match="speculative decoding, LoRA"):
        TPUV2RunnerBase.__init__(
            object.__new__(TPUV2RunnerBase),
            _config(speculative_config=object(), lora_config=object()),
            torch.device("cpu"),
        )
