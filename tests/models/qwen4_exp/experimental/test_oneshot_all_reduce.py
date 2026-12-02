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
"""The one-shot TP all-reduce (VLLM_TPU_TP_ONESHOT_AR_MAX_ROWS)."""

import torch

from tests.models.qwen4_exp.experimental.qwen38_test_utils import set_features
from vllm_torchtpu.models.qwen4_exp.experimental import oneshot_all_reduce


class _FakeCommunicator:
    def __init__(self, world):
        self.world = world

    def all_gather(self, x, dim):
        assert dim == 0
        return torch.cat([x * (r + 1) for r in range(self.world)], dim=0)


def test_off_without_the_env(monkeypatch):
    set_features(monkeypatch, VLLM_TPU_TP_ONESHOT_AR_MAX_ROWS=0)
    assert oneshot_all_reduce.model_all_reduce() is None


def test_small_bf16_rows_sum_in_f32(monkeypatch):
    set_features(monkeypatch, VLLM_TPU_TP_ONESHOT_AR_MAX_ROWS=4)
    impl = oneshot_all_reduce.model_all_reduce()
    assert impl is not None and impl.max_rows == 4
    impl._communicator = _FakeCommunicator(3)
    x = torch.ones((4, 8), dtype=torch.bfloat16)
    out = impl.all_reduce((0, 1, 2), x)
    assert out is not None and out.dtype == torch.bfloat16
    assert torch.equal(out, torch.full((4, 8), 6.0, dtype=torch.bfloat16))
    # Above the row cap, other dtypes and 1-D tensors keep vLLM's all-reduce.
    assert impl.all_reduce((0, 1, 2), torch.ones((5, 8), dtype=torch.bfloat16)) is None
    assert impl.all_reduce((0, 1, 2), torch.ones((4, 8))) is None
    assert impl.all_reduce((0, 1, 2), torch.ones(4, dtype=torch.bfloat16)) is None
