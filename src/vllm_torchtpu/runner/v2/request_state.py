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
"""Host-side request state for the Model Runner V2 TPU runner.

vLLM's V2 ``RequestState`` gives each request one fixed row for its whole
lifetime. Its tensors live on the device. The TPU runner builds its model
inputs on the host, so ``TPURequestState`` keeps the same state in host memory
(see ``host_buffers``) and inherits upstream's ``add_request``,
``remove_request`` and ``apply_staged_writes`` unchanged.
"""

import numpy as np
import torch
from vllm.v1.worker.gpu.states import RequestState

from vllm_torchtpu.runner.v2.host_buffers import (
    HostBackedTensor,
    HostStagedWriteTensor,
)


class TPURequestState(RequestState):
    """V2 ``RequestState`` with every tensor in host memory.

    Row ``i`` of each tensor belongs to the request with
    ``req_id_to_index[req_id] == i`` until that request finishes or is
    preempted. Speculative decoding state (``draft_tokens``,
    ``last_sampled_tokens``) is not kept: the V2 TPU runner does not support
    speculative decoding yet, and the TPU step code tracks sampled tokens
    itself.
    """

    def __init__(
        self,
        max_num_reqs: int,
        max_model_len: int,
        max_num_batched_tokens: int,
        vocab_size: int,
    ) -> None:
        # No super().__init__(): it builds the Triton/UVA-backed tensors.
        self.max_num_reqs = max_num_reqs
        self.max_model_len = max_model_len
        self.max_num_batched_tokens = max_num_batched_tokens
        self.num_speculative_steps = 0
        self.vocab_size = vocab_size
        self.device = torch.device("cpu")

        self.req_id_to_index: dict[str, int] = {}
        self.index_to_req_id: dict[int, str] = {}
        self.free_indices = list(range(max_num_reqs))

        # Prompt and output token ids, [max_num_reqs, max_model_len].
        all_token_ids = HostStagedWriteTensor(
            (max_num_reqs, max_model_len), dtype=torch.int32
        )
        self.all_token_ids = all_token_ids
        self.all_token_ids_np = all_token_ids.np
        # prompt_len: tokens in the user's prompt. prefill_len: tokens the
        # runner received for the request, which also counts output tokens of
        # a request that resumes after preemption.
        self.prompt_len = HostBackedTensor(max_num_reqs, dtype=torch.int32)
        self.prefill_len = HostBackedTensor(max_num_reqs, dtype=torch.int32)
        # prompt_len + number of output tokens so far.
        total_len = HostStagedWriteTensor(max_num_reqs, dtype=torch.int32)
        self.total_len = total_len
        self.total_len_np = total_len.np

        self.num_computed_prefill_tokens = np.zeros(max_num_reqs, dtype=np.int32)
        self.num_computed_tokens = HostStagedWriteTensor(
            max_num_reqs, dtype=torch.int32
        )
        self.num_computed_tokens_np = np.zeros(max_num_reqs, dtype=np.int32)

        # prompt_len + max_tokens.
        self.max_seq_len = np.zeros(max_num_reqs, dtype=np.int32)
