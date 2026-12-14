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
"""Host-side Model Runner V2 request state: rows, token history and counters
after requests are added and removed with upstream's ``RequestState`` methods."""

import numpy as np
import pytest
import torch
from vllm.v1.worker.cpu.states import CPURequestState
from vllm.v1.worker.gpu.states import RequestState

from vllm_torchtpu.runner.v2.host_buffers import (
    HostBackedTensor,
    HostStagedWriteTensor,
)
from vllm_torchtpu.runner.v2.request_state import TPURequestState

MAX_NUM_REQS = 4
MAX_MODEL_LEN = 16


@pytest.fixture
def req_states() -> TPURequestState:
    return TPURequestState(
        max_num_reqs=MAX_NUM_REQS,
        max_model_len=MAX_MODEL_LEN,
        max_num_batched_tokens=32,
        vocab_size=100,
    )


def _add(req_states, req_id, tokens, prompt_len=None, num_computed=0, max_tokens=5):
    req_states.add_request(
        req_id=req_id,
        prompt_len=len(tokens) if prompt_len is None else prompt_len,
        all_token_ids=tokens,
        num_computed_tokens=num_computed,
        max_tokens=max_tokens,
    )
    req_states.apply_staged_writes()
    return req_states.req_id_to_index[req_id]


class TestHostBuffers:
    def test_staged_write_lands_at_once(self):
        tensor = HostStagedWriteTensor((2, 4), dtype=torch.int32)
        tensor.stage_write(1, 2, [7, 8])
        assert tensor.np.tolist() == [[0, 0, 0, 0], [0, 0, 7, 8]]
        # `gpu` is the name V2 code reads; it is the same memory.
        assert tensor.gpu.tolist() == tensor.np.tolist()
        tensor.apply_write()
        assert tensor.np.tolist() == [[0, 0, 0, 0], [0, 0, 7, 8]]

    def test_staged_write_of_nothing_is_a_no_op(self):
        tensor = HostStagedWriteTensor((2, 4), dtype=torch.int32)
        tensor.stage_write(0, 3, [])
        assert not tensor.np.any()

    def test_staged_write_elem(self):
        tensor = HostStagedWriteTensor(3, dtype=torch.int32)
        tensor.stage_write_elem(2, 9)
        assert tensor.np.tolist() == [0, 0, 9]

    def test_backed_tensor_shares_memory_across_views(self):
        tensor = HostBackedTensor(3, dtype=torch.int32)
        tensor.np[1] = 5
        assert tensor.gpu.tolist() == [0, 5, 0]
        assert tensor.copy_to_uva(2).tolist() == [0, 5]


class TestTPURequestState:
    def test_add_request_fills_one_row(self, req_states):
        row = _add(req_states, "a", [11, 12, 13], num_computed=1, max_tokens=5)

        assert req_states.num_reqs == 1
        assert req_states.index_to_req_id[row] == "a"
        assert req_states.all_token_ids_np[row, :4].tolist() == [11, 12, 13, 0]
        assert req_states.prompt_len.np[row] == 3
        assert req_states.prefill_len.np[row] == 3
        assert req_states.total_len_np[row] == 3
        assert req_states.num_computed_tokens_np[row] == 1
        assert req_states.num_computed_prefill_tokens[row] == 1
        assert req_states.max_seq_len[row] == 3 + 5

    def test_resumed_request_keeps_prompt_and_prefill_lengths_apart(self, req_states):
        # Two prompt tokens and two output tokens generated before preemption.
        row = _add(req_states, "a", [1, 2, 3, 4], prompt_len=2)

        assert req_states.prompt_len.np[row] == 2
        assert req_states.prefill_len.np[row] == 4
        assert req_states.total_len_np[row] == 4

    def test_running_requests_keep_their_rows_when_another_finishes(self, req_states):
        rows = {name: _add(req_states, name, [i + 1]) for i, name in enumerate("abc")}
        assert len(set(rows.values())) == 3

        assert req_states.remove_request("b") == rows["b"]

        assert req_states.req_id_to_index == {"a": rows["a"], "c": rows["c"]}
        assert req_states.all_token_ids_np[rows["a"], 0] == 1
        assert req_states.all_token_ids_np[rows["c"], 0] == 3

    def test_new_request_takes_the_freed_row(self, req_states):
        rows = {name: _add(req_states, name, [i + 1]) for i, name in enumerate("abc")}
        req_states.remove_request("b")

        row = _add(req_states, "d", [40, 41])

        assert row == rows["b"]
        assert req_states.all_token_ids_np[row, :2].tolist() == [40, 41]
        assert req_states.total_len_np[row] == 2

    def test_remove_unknown_request_returns_none(self, req_states):
        assert req_states.remove_request("missing") is None

    def test_add_beyond_capacity_asserts(self, req_states):
        for i in range(MAX_NUM_REQS):
            _add(req_states, f"r{i}", [1])
        with pytest.raises(AssertionError, match="No free indices"):
            _add(req_states, "overflow", [1])

    def test_matches_upstream_host_request_state(self, req_states):
        """Same calls, same rows and values as vLLM's own host-side state."""
        upstream = CPURequestState(
            max_num_reqs=MAX_NUM_REQS,
            max_model_len=MAX_MODEL_LEN,
            max_num_batched_tokens=32,
            vocab_size=100,
            device=torch.device("cpu"),
        )
        for states in (req_states, upstream):
            states.add_request("a", 2, [1, 2], 0, 4)
            states.add_request("b", 3, [3, 4, 5], 1, 4)
            states.remove_request("a")
            states.add_request("c", 1, [6, 7], 0, 2)

        assert req_states.req_id_to_index == upstream.req_id_to_index
        assert req_states.free_indices == upstream.free_indices
        np.testing.assert_array_equal(
            req_states.all_token_ids_np, upstream.all_token_ids.numpy()
        )
        np.testing.assert_array_equal(req_states.prompt_len.np, upstream.prompt_len_np)
        np.testing.assert_array_equal(
            req_states.prefill_len.np, upstream.prefill_len_np
        )
        np.testing.assert_array_equal(
            req_states.total_len_np, upstream.total_len.numpy()
        )
        np.testing.assert_array_equal(
            req_states.num_computed_tokens_np, upstream.num_computed_tokens_np
        )
        np.testing.assert_array_equal(req_states.max_seq_len, upstream.max_seq_len)

    def test_keeps_the_attributes_of_upstream_request_state(self, req_states):
        """``TPURequestState`` skips upstream's constructor, so it must set
        each attribute upstream's sets, except the device-side state of
        speculative decoding and prefill lookahead that the TPU runner does
        not use."""
        upstream = RequestState(
            max_num_reqs=MAX_NUM_REQS,
            max_model_len=MAX_MODEL_LEN,
            max_num_batched_tokens=32,
            num_speculative_steps=0,
            vocab_size=100,
            device=torch.device("cpu"),
        )
        unused = {"last_sampled_tokens", "draft_tokens", "next_prefill_tokens"}
        host_only = {"all_token_ids_np", "total_len_np"}
        assert set(vars(req_states)) - host_only == set(vars(upstream)) - unused
