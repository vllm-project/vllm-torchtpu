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
"""``BatchView``: the V1 ``InputBatch`` fields the TPU step code reads, served
from Model Runner V2 fixed-row state in the batch order of the step."""

import numpy as np
import pytest
import torch
from vllm import SamplingParams

from vllm_torchtpu.runner.v2.batch_view import BatchView, RequestRecord
from vllm_torchtpu.runner.v2.block_tables import TPUBlockTables
from vllm_torchtpu.runner.v2.request_state import TPURequestState
from vllm_torchtpu.runner.v2.row_view import BatchRows
from vllm_torchtpu.runner.v2.sampling_state import TPUSamplingState

MAX_NUM_REQS = 4
VOCAB_SIZE = 100


@pytest.fixture
def state():
    """Three requests in rows 3, 2, 1; a fourth that finished left row 0."""
    req_states = TPURequestState(
        max_num_reqs=MAX_NUM_REQS,
        max_model_len=8,
        max_num_batched_tokens=16,
        vocab_size=VOCAB_SIZE,
    )
    sampling = TPUSamplingState(MAX_NUM_REQS, VOCAB_SIZE)
    batch_rows = BatchRows()
    block_tables = TPUBlockTables([16], [16], MAX_NUM_REQS, [2], batch_rows)
    requests: dict[str, RequestRecord] = {}

    params = {
        "a": SamplingParams(temperature=0.0),
        "b": SamplingParams(temperature=0.8, top_p=0.9, top_k=10, logprobs=2),
        "c": SamplingParams(
            temperature=0.0, repetition_penalty=1.3, logprob_token_ids=[7, 8]
        ),
    }
    for i, (req_id, sampling_params) in enumerate(params.items()):
        tokens = [10 * (i + 1) + j for j in range(i + 1)]
        req_states.add_request(req_id, len(tokens), tokens, i, 4)
        row = req_states.req_id_to_index[req_id]
        sampling.add_request(row, sampling_params)
        block_tables.append_block_ids(row, ([i + 1],), overwrite=True)
        requests[req_id] = RequestRecord(
            req_id=req_id,
            prompt_token_ids=tokens,
            sampling_params=sampling_params,
            num_prompt_tokens=len(tokens),
            num_computed_tokens=i,
            output_token_ids=[100 + i],
        )
    view = BatchView(req_states, sampling, block_tables, batch_rows, requests)
    return req_states, view


def _bind(req_states, view, req_ids):
    rows = np.array([req_states.req_id_to_index[r] for r in req_ids], dtype=np.intp)
    view.bind(list(req_ids), rows)


class TestBatchView:
    def test_empty_until_bound(self, state):
        _, view = state
        assert view.num_reqs == 0
        assert view.req_ids == []
        assert view.all_greedy
        assert view.max_num_logprobs is None
        assert view.num_logprobs == {}

    def test_fields_follow_the_batch_order(self, state):
        req_states, view = state
        _bind(req_states, view, ["c", "a"])

        assert view.num_reqs == 2
        assert view.req_id_to_index == {"c": 0, "a": 1}
        assert view.num_computed_tokens_cpu[0:2].tolist() == [2, 0]
        assert view.num_prompt_tokens[0:2].tolist() == [3, 1]
        assert view.num_tokens_no_spec[0:2].tolist() == [3, 1]
        assert view.token_ids_cpu[0, :3].tolist() == [30, 31, 32]
        assert view.token_ids_cpu[1, :1].tolist() == [10]
        assert view.token_ids_cpu.shape[1] == 8
        assert view.block_table[0].get_cpu_tensor()[0:2, :1].tolist() == [[3], [1]]
        assert view.req_output_token_ids == [[102], [100]]

    def test_gather_token_ids_reads_each_request_row(self, state):
        req_states, view = state
        _bind(req_states, view, ["c", "a"])
        out = torch.zeros(4, dtype=torch.int32)

        # Three tokens of batch position 0 ("c"), one of position 1 ("a").
        view.gather_token_ids(np.array([0, 0, 0, 1]), np.array([0, 1, 2, 0]), out)

        assert out.tolist() == [30, 31, 32, 10]

    def test_writes_reach_the_request_state(self, state):
        req_states, view = state
        _bind(req_states, view, ["c", "a"])

        view.token_ids_cpu[1, 1:2] = [55]
        view.num_tokens_no_spec[1] = 2

        row = req_states.req_id_to_index["a"]
        assert req_states.all_token_ids_np[row, :2].tolist() == [10, 55]
        assert req_states.total_len_np[row] == 2

    def test_requests_outside_the_batch_do_not_count(self, state):
        req_states, view = state
        # Only the greedy request without logprobs is scheduled.
        _bind(req_states, view, ["a"])

        assert view.all_greedy
        assert view.no_top_p
        assert view.no_top_k
        assert view.max_num_logprobs is None
        assert view.num_logprobs == {}
        assert view.logprob_token_ids == {}
        assert view.repetition_penalties_reqs == set()

    def test_sampling_fields(self, state):
        req_states, view = state
        _bind(req_states, view, ["a", "b", "c"])

        assert not view.all_greedy
        assert not view.no_top_p
        assert not view.no_top_k
        assert view.temperature_cpu_tensor.tolist() == pytest.approx([0.0, 0.8, 0.0])
        assert view.top_p_cpu_tensor.tolist() == pytest.approx([1.0, 0.9, 1.0])
        assert view.top_k_cpu_tensor.tolist() == [VOCAB_SIZE, 10, VOCAB_SIZE]
        assert view.num_logprobs == {"b": 2}
        assert view.max_num_logprobs == 2
        assert view.logprob_token_ids == {"c": [7, 8]}
        assert view.repetition_penalties_reqs == {"c"}
        assert view.repetition_penalties_cpu[2] == pytest.approx(1.3)
        assert view.generators == {}

    def test_swap_states_swaps_two_batch_positions(self, state):
        req_states, view = state
        _bind(req_states, view, ["a", "b", "c"])
        before = req_states.all_token_ids_np.copy()

        view.swap_states(0, 2)

        assert view.req_ids == ["c", "b", "a"]
        assert view.req_id_to_index == {"c": 0, "b": 1, "a": 2}
        assert view.num_computed_tokens_cpu[0:3].tolist() == [2, 1, 0]
        assert view.temperature_cpu_tensor.tolist() == pytest.approx([0.0, 0.8, 0.0])
        assert view.block_table[0].get_cpu_tensor()[0:3, :1].tolist() == [[3], [2], [1]]
        # No per-request data moved.
        np.testing.assert_array_equal(req_states.all_token_ids_np, before)

    def test_rebinding_replaces_the_batch(self, state):
        req_states, view = state
        _bind(req_states, view, ["a", "b", "c"])
        _bind(req_states, view, ["b"])

        assert view.req_ids == ["b"]
        assert view.req_id_to_index == {"b": 0}
        assert view.num_computed_tokens_cpu[0:1].tolist() == [1]
        assert view.rows.tolist() == [req_states.req_id_to_index["b"]]

    def test_values_read_before_a_rebind_or_swap_are_recomputed(self, state):
        req_states, view = state
        _bind(req_states, view, ["a"])
        assert view.all_greedy
        assert view.max_num_logprobs is None
        assert view.temperature_cpu_tensor.tolist() == [0.0]

        _bind(req_states, view, ["a", "b"])
        assert not view.all_greedy
        assert view.max_num_logprobs == 2
        assert view.temperature_cpu_tensor.tolist() == pytest.approx([0.0, 0.8])

        view.swap_states(0, 1)
        assert view.temperature_cpu_tensor.tolist() == pytest.approx([0.8, 0.0])
        assert view.num_logprobs == {"b": 2}


class TestRequestRecord:
    def test_num_tokens_counts_prompt_and_output(self):
        record = RequestRecord(
            req_id="a",
            prompt_token_ids=[1, 2, 3],
            sampling_params=None,
            num_prompt_tokens=3,
            num_computed_tokens=0,
            output_token_ids=[4, 5],
        )
        assert record.num_tokens == 5
        assert record.prev_num_draft_len == 0
        assert record.in_progress_prompt_logprobs_cpu is None
