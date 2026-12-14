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
"""Per-request sampling parameters for the Model Runner V2 TPU runner.

V2's request bookkeeping calls ``sampler.add_request(req_index,
sampling_params)`` for every new request. On GPU the sampler is a set of
Triton kernels. The TPU runner samples with its own compiled programs and only
needs the parameters, one fixed row per request:

- ``HostSamplingStates`` is V2's ``SamplingStates`` with its tensors in host
  memory. ``add_request`` is upstream's.
- ``TPUSamplingState`` adds the parameters the TPU step code reads that V2
  keeps in other sampler states.
"""

import numpy as np
import torch
from vllm import SamplingParams
from vllm.v1.worker.gpu.sample.states import NO_LOGPROBS, SamplingStates

from vllm_torchtpu.runner.v2.host_buffers import HostBackedTensor


class HostSamplingStates(SamplingStates):
    """V2 ``SamplingStates`` with every tensor in host memory.

    A row holds the values of the request that last took it. Temperature 0.0
    marks a greedy request, ``top_k == vocab_size`` no top-k, and
    ``num_logprobs == NO_LOGPROBS`` no logprobs.
    """

    def __init__(self, max_num_reqs: int, vocab_size: int) -> None:
        # No super().__init__(): it builds the UVA-backed tensors.
        self.max_num_reqs = max_num_reqs
        self.vocab_size = vocab_size

        self.temperature = HostBackedTensor(max_num_reqs, dtype=torch.float32)
        self.top_k = HostBackedTensor(max_num_reqs, dtype=torch.int32)
        self.top_k.np.fill(vocab_size)
        self.top_p = HostBackedTensor(max_num_reqs, dtype=torch.float32)
        self.top_p.np.fill(1.0)
        self.min_p = HostBackedTensor(max_num_reqs, dtype=torch.float32)
        self.seeds = HostBackedTensor(max_num_reqs, dtype=torch.int64)
        self.seeds_set = np.zeros(max_num_reqs, dtype=bool)
        self.num_logprobs = np.full(max_num_reqs, NO_LOGPROBS, dtype=np.int32)


class TPUSamplingState:
    """What the TPU step code needs to sample for each request row.

    Stands where V2 keeps its ``Sampler``. The array rows of finished requests
    are stale until reused; readers index with the rows of the current batch.
    """

    def __init__(self, max_num_reqs: int, vocab_size: int) -> None:
        self.sampling_states = HostSamplingStates(max_num_reqs, vocab_size)
        self.repetition_penalty = np.ones(max_num_reqs, dtype=np.float32)
        # Request row -> token ids to return logprobs for.
        self.logprob_token_ids: dict[int, list[int]] = {}

    def add_request(self, req_index: int, sampling_params: SamplingParams) -> None:
        self.sampling_states.add_request(req_index, sampling_params)
        self.repetition_penalty[req_index] = sampling_params.repetition_penalty
        if sampling_params.logprob_token_ids is not None:
            self.logprob_token_ids[req_index] = sampling_params.logprob_token_ids

    def remove_request(self, req_index: int) -> None:
        self.logprob_token_ids.pop(req_index, None)

    def apply_staged_writes(self) -> None:
        self.sampling_states.apply_staged_writes()
