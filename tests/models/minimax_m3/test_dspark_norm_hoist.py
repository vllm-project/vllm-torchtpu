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
"""The DSpark draft's post-load hook (`MiniMaxM3DSparkForCausalLM.
process_weights_after_loading`): with TPU_MINIMAX_M3_NORM_WEIGHT_HOIST the
draft's Gemma RMSNorms read hoisted ``1 + w`` buffers and give the same bits
as the per-call form; with it off nothing is hoisted. vLLM's loader calls the
hook (`model_loader.utils.process_weights_after_loading`)."""

import pytest
import torch
from torch import nn

from tests.models.minimax_m3.test_norm_hoist import _norm, cpu_config  # noqa: F401


def _draft(hidden):
    from vllm_torchtpu.models.minimax_m3.dspark import MiniMaxM3DSparkForCausalLM

    draft = MiniMaxM3DSparkForCausalLM.__new__(MiniMaxM3DSparkForCausalLM)
    nn.Module.__init__(draft)
    draft.model = nn.Module()
    draft.model.input_layernorm = _norm(hidden, 7)
    draft.model.final = nn.Module()
    draft.model.final.norm = _norm(hidden, 8)
    return draft


def _norms(draft):
    return (draft.model.input_layernorm, draft.model.final.norm)


def test_loader_calls_model_hook():
    """The loader's post-load step calls a model-level hook when present."""
    import inspect

    from vllm.model_executor.model_loader import utils

    src = inspect.getsource(utils.process_weights_after_loading)
    assert "model.process_weights_after_loading()" in src


@pytest.mark.parametrize("rows", [8, 96])
def test_draft_hook_hoists_bitwise(cpu_config, monkeypatch, rows):  # noqa: F811
    import vllm_torchtpu.envs as envs
    import vllm_torchtpu.layers.adapter.ir_ops  # noqa: F401  (TPU provider)
    from vllm_torchtpu.models.minimax_m3 import norm_hoist

    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_NORM_WEIGHT_HOIST", True, raising=False)
    hidden = 256
    hot, ref = _draft(hidden), _draft(hidden)
    hot.process_weights_after_loading()
    g = torch.Generator().manual_seed(rows)
    x = torch.randn(rows, hidden, generator=g).to(torch.bfloat16) * 3
    r = torch.randn(rows, hidden, generator=g).to(torch.bfloat16)
    for h, f in zip(_norms(hot), _norms(ref)):
        assert getattr(h, norm_hoist._WEIGHT, None) is not None
        assert torch.equal(h(x).view(torch.int16), f(x).view(torch.int16))
        (o1, s1), (o2, s2) = h(x, r), f(x, r)
        assert torch.equal(o1.view(torch.int16), o2.view(torch.int16))
        assert torch.equal(s1.view(torch.int16), s2.view(torch.int16))
        # Positive control: the draft's forward now reads the buffer.
        h.weight.data.zero_()
        assert torch.equal(h(x).view(torch.int16), f(x).view(torch.int16))


def test_draft_hook_off_hoists_nothing(cpu_config, monkeypatch):  # noqa: F811
    import vllm_torchtpu.envs as envs
    from vllm_torchtpu.models.minimax_m3 import norm_hoist

    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_NORM_WEIGHT_HOIST", False, raising=False)
    draft = _draft(256)
    draft.process_weights_after_loading()
    for n in _norms(draft):
        assert getattr(n, norm_hoist._WEIGHT, None) is None
