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
"""The TPU objects that Model Runner V2's request bookkeeping calls beside the
request state: the model state and the prompt-logprobs request tracker."""

from types import SimpleNamespace

import pytest
import torch
from vllm import SamplingParams
from vllm.v1.worker.gpu.model_states.interface import ModelState

from vllm_torchtpu.runner.v2.model_state import (
    NoDraftTokens,
    PromptLogprobRequests,
    TPUModelState,
)
from vllm_torchtpu.runner.v2.request_state import TPURequestState

VOCAB_SIZE = 100


@pytest.fixture
def req_states() -> TPURequestState:
    return TPURequestState(
        max_num_reqs=4, max_model_len=16, max_num_batched_tokens=32, vocab_size=100
    )


def _add(req_states, req_id, prompt_len, prefill_len):
    req_states.add_request(req_id, prompt_len, list(range(prefill_len)), 0, 4)
    return req_states.req_id_to_index[req_id]


class TestPromptLogprobRequests:
    def test_tracks_a_request_that_asks_for_prompt_logprobs(self, req_states):
        num_prompt_logprobs: dict[str, int] = {}
        tracker = PromptLogprobRequests(num_prompt_logprobs, req_states)
        row = _add(req_states, "a", prompt_len=3, prefill_len=3)

        tracker.add_request("a", row, SamplingParams(prompt_logprobs=2))

        assert num_prompt_logprobs == {"a": 2}

    def test_all_prompt_logprobs_means_the_whole_vocab(self, req_states):
        num_prompt_logprobs: dict[str, int] = {}
        tracker = PromptLogprobRequests(num_prompt_logprobs, req_states)
        row = _add(req_states, "a", prompt_len=3, prefill_len=3)

        tracker.add_request("a", row, SamplingParams(prompt_logprobs=-1))

        assert num_prompt_logprobs == {"a": VOCAB_SIZE}

    def test_skips_a_request_without_prompt_logprobs(self, req_states):
        num_prompt_logprobs: dict[str, int] = {}
        tracker = PromptLogprobRequests(num_prompt_logprobs, req_states)
        row = _add(req_states, "a", prompt_len=3, prefill_len=3)

        tracker.add_request("a", row, SamplingParams())

        assert num_prompt_logprobs == {}

    def test_skips_a_request_that_resumes_with_output_tokens(self, req_states):
        num_prompt_logprobs: dict[str, int] = {}
        tracker = PromptLogprobRequests(num_prompt_logprobs, req_states)
        # Three prompt tokens and two tokens generated before preemption.
        row = _add(req_states, "a", prompt_len=3, prefill_len=5)

        tracker.add_request("a", row, SamplingParams(prompt_logprobs=2))

        assert num_prompt_logprobs == {}

    def test_remove_request_stops_tracking(self, req_states):
        num_prompt_logprobs = {"a": 2, "b": 1}
        tracker = PromptLogprobRequests(num_prompt_logprobs, req_states)

        tracker.remove_request("a")
        tracker.remove_request("missing")

        assert num_prompt_logprobs == {"b": 1}


class TestTPUModelState:
    @pytest.fixture
    def model_state(self) -> TPUModelState:
        vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(
                get_inputs_embeds_size=lambda: 8,
                dtype=torch.bfloat16,
                max_model_len=16,
            ),
            scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=32),
        )
        return TPUModelState(vllm_config, torch.nn.Linear(1, 1), torch.device("cpu"))

    def test_is_a_v2_model_state_without_multimodal_inputs(self, model_state):
        assert isinstance(model_state, ModelState)
        assert not model_state.supports_mm_inputs
        assert model_state.max_num_reqs == 4

    def test_request_hooks_keep_no_state(self, model_state):
        assert model_state.add_request(0, SimpleNamespace()) is None
        assert model_state.remove_request("a") is None
        assert model_state.apply_staged_writes() is None

    @pytest.mark.parametrize(
        ("method", "args"),
        [
            ("prepare_inputs_embeds", ()),
            ("prepare_inputs", ()),
            ("prepare_dummy_inputs", (1, 1)),
            ("prepare_attn", ()),
        ],
    )
    def test_input_preparation_is_left_to_the_step_code(
        self, model_state, method, args
    ):
        with pytest.raises(NotImplementedError, match="step code"):
            getattr(model_state, method)(*args)


def test_no_draft_tokens_discard_is_a_no_op():
    assert NoDraftTokens().discard("a") is None
