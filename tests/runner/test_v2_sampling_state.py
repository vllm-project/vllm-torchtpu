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
"""Per-request sampling parameters of the Model Runner V2 TPU runner: what
``add_request`` stores in a request row."""

import pytest
from vllm import SamplingParams
from vllm.v1.worker.gpu.sample.states import NO_LOGPROBS, SamplingStates

from vllm_torchtpu.runner.v2.sampling_state import (
    HostSamplingStates,
    TPUSamplingState,
)

MAX_NUM_REQS = 4
VOCAB_SIZE = 100


class TestTPUSamplingState:
    def test_greedy_request_is_marked_with_zero_temperature(self):
        sampling = TPUSamplingState(MAX_NUM_REQS, VOCAB_SIZE)
        sampling.sampling_states.temperature.np[1] = (
            0.7  # left by the row's previous request
        )
        sampling.add_request(1, SamplingParams(temperature=0.0))

        assert sampling.sampling_states.temperature.np[1] == 0.0

    def test_sampling_request_stores_its_parameters(self):
        sampling = TPUSamplingState(MAX_NUM_REQS, VOCAB_SIZE)
        sampling.add_request(
            2,
            SamplingParams(
                temperature=0.5, top_p=0.9, top_k=7, repetition_penalty=1.2, logprobs=3
            ),
        )

        assert sampling.sampling_states.temperature.np[2] == pytest.approx(0.5)
        assert sampling.sampling_states.top_p.np[2] == pytest.approx(0.9)
        assert sampling.sampling_states.top_k.np[2] == 7
        assert sampling.repetition_penalty[2] == pytest.approx(1.2)
        assert sampling.sampling_states.num_logprobs[2] == 3

    @pytest.mark.parametrize("top_k", [0, -1, VOCAB_SIZE, VOCAB_SIZE + 1])
    def test_top_k_outside_the_vocab_means_no_top_k(self, top_k):
        sampling = TPUSamplingState(MAX_NUM_REQS, VOCAB_SIZE)
        sampling.add_request(0, SamplingParams(temperature=1.0, top_k=top_k))
        assert sampling.sampling_states.top_k.np[0] == VOCAB_SIZE

    def test_all_logprobs_means_the_whole_vocab(self):
        sampling = TPUSamplingState(MAX_NUM_REQS, VOCAB_SIZE)
        sampling.add_request(0, SamplingParams(logprobs=-1))
        assert sampling.sampling_states.num_logprobs[0] == VOCAB_SIZE

    def test_new_request_replaces_the_previous_owner_of_the_row(self):
        sampling = TPUSamplingState(MAX_NUM_REQS, VOCAB_SIZE)
        sampling.add_request(
            0,
            SamplingParams(
                temperature=0.7, top_p=0.5, logprobs=2, logprob_token_ids=[4, 5]
            ),
        )
        assert sampling.logprob_token_ids == {0: [4, 5]}

        sampling.remove_request(0)
        sampling.add_request(0, SamplingParams(temperature=0.0))

        assert sampling.sampling_states.temperature.np[0] == 0.0
        assert sampling.sampling_states.top_p.np[0] == 1.0
        assert sampling.sampling_states.num_logprobs[0] == NO_LOGPROBS
        assert sampling.logprob_token_ids == {}

    def test_host_states_keep_every_attribute_of_upstream_sampling_states(self):
        """``HostSamplingStates`` skips upstream's constructor, so it must set
        each attribute upstream's sets."""
        upstream = SamplingStates(MAX_NUM_REQS, VOCAB_SIZE)
        host = HostSamplingStates(MAX_NUM_REQS, VOCAB_SIZE)
        assert set(vars(host)) == set(vars(upstream))
