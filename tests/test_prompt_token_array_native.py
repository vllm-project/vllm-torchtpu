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
"""VLLM_TPU_PROMPT_TOKEN_ARRAY on a vLLM that ships prompts as int32 arrays."""

import importlib.util

import pytest
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.engine.core import EngineCore

from vllm_torchtpu import envs
from vllm_torchtpu.core import prompt_token_array


@pytest.mark.skipif(
    importlib.util.find_spec("vllm.v1.token_buffer") is None,
    reason="vLLM without TokenBuffer prompts",
)
def test_the_patch_leaves_vllms_own_prompt_arrays_alone(monkeypatch):
    monkeypatch.setattr(envs, "VLLM_TPU_PROMPT_TOKEN_ARRAY", True)
    from_request = NewRequestData.__dict__["from_request"]
    preprocess = EngineCore.preprocess_add_request
    prompt_token_array.patch_prompt_token_array()
    assert NewRequestData.__dict__["from_request"] is from_request
    assert EngineCore.preprocess_add_request is preprocess
