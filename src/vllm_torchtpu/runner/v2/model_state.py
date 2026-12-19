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
"""The objects V2's request bookkeeping calls beside the request state.

V2's ``add_requests`` and ``_remove_request`` tell several collaborators about
each request. On GPU they hold device state. The classes here are the TPU
counterparts for the features ``TPUModelRunnerV2`` supports.
"""

from typing import Any

import torch
from torch import nn
from vllm import SamplingParams
from vllm.config import VllmConfig
from vllm.v1.worker.gpu.model_states.interface import ModelState

from vllm_torchtpu.runner.v2.request_state import TPURequestState

_STEP_CODE_OWNS_INPUTS = (
    "TPUModelRunner's step code prepares the model inputs; ModelState does not yet."
)


class TPUModelState(ModelState):
    """V2 ``ModelState`` for a text model on TPU.

    It keeps no per-request state. The input-preparation methods are not
    implemented: the TPU step code builds the model inputs itself.
    """

    def __init__(
        self, vllm_config: VllmConfig, model: nn.Module, device: torch.device
    ) -> None:
        super().__init__(vllm_config, model, encoder_cache=None, device=device)

    def prepare_inputs_embeds(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError(_STEP_CODE_OWNS_INPUTS)

    def prepare_inputs(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        raise NotImplementedError(_STEP_CODE_OWNS_INPUTS)

    def prepare_dummy_inputs(self, num_reqs: int, num_tokens: int) -> dict[str, Any]:
        raise NotImplementedError(_STEP_CODE_OWNS_INPUTS)

    def prepare_attn(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError(_STEP_CODE_OWNS_INPUTS)


class PromptLogprobRequests:
    """Which requests still owe prompt logprobs, and how many per position.

    Stands where V2 keeps its ``PromptLogprobsWorker``. The TPU step code
    scores prompt logprobs itself and only needs ``num_prompt_logprobs``: the
    request ids in their prefill phase that asked for prompt logprobs.
    """

    def __init__(
        self, num_prompt_logprobs: dict[str, int], req_states: TPURequestState
    ) -> None:
        self._num_prompt_logprobs = num_prompt_logprobs
        self._req_states = req_states

    def add_request(
        self, req_id: str, req_idx: int, sampling_params: SamplingParams
    ) -> None:
        prompt_logprobs = sampling_params.prompt_logprobs
        if prompt_logprobs is None:
            return
        req_states = self._req_states
        # A request that resumes after preemption has output tokens after its
        # prompt and already returned its prompt logprobs.
        if req_states.prefill_len.np[req_idx] > req_states.prompt_len.np[req_idx]:
            return
        self._num_prompt_logprobs[req_id] = (
            req_states.vocab_size if prompt_logprobs == -1 else prompt_logprobs
        )

    def remove_request(self, req_id: str) -> None:
        self._num_prompt_logprobs.pop(req_id, None)


class NoDraftTokens:
    """Stands where V2 keeps its ``DraftTokensHandler``.

    ``TPUModelRunnerV2`` rejects speculative decoding, so no request has draft
    tokens to discard.
    """

    def discard(self, req_id: str) -> None:
        return None
