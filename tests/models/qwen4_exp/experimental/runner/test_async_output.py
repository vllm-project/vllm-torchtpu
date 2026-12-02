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
"""The served reference's async-output host switches (runner/async_output.py)."""

from types import SimpleNamespace

import pytest
import torch
from vllm.v1.outputs import ModelRunnerOutput

from tests.models.qwen4_exp.experimental.qwen38_test_utils import set_features
from vllm_torchtpu.models.qwen4_exp.experimental.runner import async_output as ao
from vllm_torchtpu.runner.tpu_runner_async_output import (
    INVALID_TOKEN_ID,
    AsyncTPUModelRunnerOutput,
)


def _tokens():
    g = torch.Generator().manual_seed(0)
    t = torch.randint(0, 1000, (6, 4), generator=g, dtype=torch.int32)
    t[1, 2:] = INVALID_TOKEN_ID
    t[3, 1:] = INVALID_TOKEN_ID
    t[5, :] = INVALID_TOKEN_ID
    return t


def test_valid_token_lists_matches_torch_split():
    t = _tokens()
    mask = t != INVALID_TOKEN_ID
    want = [seq.tolist() for seq in t[mask].split(mask.sum(dim=1).tolist())]
    assert ao.valid_token_lists(t) == want


@pytest.mark.parametrize("host_lists", ["0", "1"])
def test_host_token_lists_output_matches_shared(monkeypatch, host_lists):
    """VLLM_TPU_HOST_TOKEN_LISTS: same sampled token lists as the shared
    output (discarded rows cleared)."""
    set_features(monkeypatch, VLLM_TPU_HOST_TOKEN_LISTS=host_lists == "1")
    t = _tokens()

    def output(cls):
        state = SimpleNamespace(
            wait=lambda: None, sampled_token_ids_cpu=t.clone(), logprobs=None
        )
        out = cls(
            model_runner_output=ModelRunnerOutput(req_ids=[], sampled_token_ids=[]),
            copy_state=state,
            discard_sampled_tokens_req_indices=[2],
        )
        return out.get_output().sampled_token_ids

    assert output(ao.QwenAsyncTPUModelRunnerOutput) == output(AsyncTPUModelRunnerOutput)
