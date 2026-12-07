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
"""TPU_MINIMAX_M3_NORM_WEIGHT_HOIST (`minimax_m3.norm_hoist`): the hoisted
Gemma RMSNorm forward and q/k norm table give the same bits as the per-call
``weight.float() + 1.0`` forms, and a weight change after hoisting is not
seen (positive control: the buffer is really what the forward reads)."""

import types

import pytest
import torch
from torch import nn


@pytest.fixture
def cpu_config():
    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config

    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        yield


def _norm(hidden, seed):
    from vllm.model_executor.layers.layernorm import GemmaRMSNorm

    norm = GemmaRMSNorm(hidden, eps=1e-6)
    g = torch.Generator().manual_seed(seed)
    norm.weight.data = (torch.randn(hidden, generator=g) * 0.3).to(torch.bfloat16)
    return norm


@pytest.mark.parametrize("rows", [8, 96])
def test_gemma_norm_hoist_bitwise(cpu_config, rows):
    import vllm_torchtpu.layers.adapter.ir_ops  # noqa: F401  (TPU provider)
    from vllm_torchtpu.models.minimax_m3 import norm_hoist

    hidden = 256
    ref = _norm(hidden, 1)
    hot = _norm(hidden, 1)
    root = nn.Module()
    root.a = hot
    assert norm_hoist.hoist(root) == 1
    g = torch.Generator().manual_seed(rows)
    x = torch.randn(rows, hidden, generator=g).to(torch.bfloat16) * 3
    r = torch.randn(rows, hidden, generator=g).to(torch.bfloat16)
    assert torch.equal(ref(x).view(torch.int16), hot(x).view(torch.int16))
    (o1, s1), (o2, s2) = ref(x, r), hot(x, r)
    assert torch.equal(o1.view(torch.int16), o2.view(torch.int16))
    assert torch.equal(s1.view(torch.int16), s2.view(torch.int16))
    assert torch.equal(norm_hoist.gemma_weight(hot), ref.weight.float() + 1.0)
    # Positive control: the hoisted forward reads the buffer, not the weight.
    hot.weight.data.zero_()
    assert torch.equal(hot(x).view(torch.int16), ref(x).view(torch.int16))
    assert not torch.equal(norm_hoist.gemma_weight(ref), torch.ones(hidden))


def test_qk_norm_table_matches_inline(cpu_config):
    from vllm_torchtpu.models.minimax_m3 import norm_hoist
    from vllm_torchtpu.models.minimax_m3.attention import norm_rope_heads

    heads, kv_heads, dim = 8, 1, 128
    norms = tuple(_norm(dim, s) for s in (2, 3, 4, 5))
    rope = types.SimpleNamespace(
        is_neox_style=True,
        head_size=dim,
        _match_cos_sin_cache_dtype=lambda qkv: torch.zeros(64, dim),
    )
    pos = torch.zeros(4, dtype=torch.long)
    op = lambda qkv, cos_sin, weight: weight  # noqa: E731
    inline = norm_rope_heads(None, pos, heads, kv_heads, dim, norms, rope, op)
    table = norm_hoist.qk_norm_table(norms, heads, kv_heads, dim)
    given = norm_rope_heads(None, pos, heads, kv_heads, dim, norms, rope, op, table)
    assert inline.dtype == torch.float32 and inline.shape == (heads + 2 * kv_heads + 1, dim)
    assert torch.equal(inline, table) and given is table


def _draft_like(hidden, seed):
    """Stand-in for MiniMaxM3DSparkForCausalLM: the hook only reads `.model`."""
    root = nn.Module()
    root.norm = _norm(hidden, seed)
    return types.SimpleNamespace(model=root)


@pytest.mark.parametrize("enabled", [True, False])
def test_dspark_draft_post_load_hook_hoists_norms(cpu_config, monkeypatch, enabled):
    """The DSpark draft's process_weights_after_loading hoists its Gemma
    RMSNorms with TPU_MINIMAX_M3_NORM_WEIGHT_HOIST (same bits as the per-call
    form) and leaves them alone without it."""
    import vllm_torchtpu.envs as envs
    import vllm_torchtpu.layers.adapter.ir_ops  # noqa: F401  (TPU provider)
    from vllm_torchtpu.models.minimax_m3 import norm_hoist
    from vllm_torchtpu.models.minimax_m3.dspark import MiniMaxM3DSparkForCausalLM

    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_NORM_WEIGHT_HOIST", enabled)
    hidden = 256
    ref = _norm(hidden, 7)
    draft = _draft_like(hidden, 7)
    MiniMaxM3DSparkForCausalLM.process_weights_after_loading(draft)

    hoisted = getattr(draft.model.norm, norm_hoist._WEIGHT, None)
    assert (hoisted is not None) is enabled
    g = torch.Generator().manual_seed(3)
    x = torch.randn(96, hidden, generator=g).to(torch.bfloat16) * 3
    assert torch.equal(ref(x).view(torch.int16), draft.model.norm(x).view(torch.int16))


@pytest.mark.parametrize("enabled", [True, False])
def test_dspark_draft_hoists_after_loading(cpu_config, monkeypatch, enabled):
    """The DSpark draft's post-load hook hoists its Gemma norms when
    TPU_MINIMAX_M3_NORM_WEIGHT_HOIST is on (the draft had none, so only the
    target hoisted), and leaves them alone when it is off; the hoisted draft
    norm keeps the per-call bits."""
    import vllm_torchtpu.layers.adapter.ir_ops  # noqa: F401  (TPU provider)
    from vllm_torchtpu import envs
    from vllm_torchtpu.models.minimax_m3 import norm_hoist
    from vllm_torchtpu.models.minimax_m3.dspark import MiniMaxM3DSparkForCausalLM

    monkeypatch.setattr(envs, "TPU_MINIMAX_M3_NORM_WEIGHT_HOIST", enabled, raising=False)
    calls = []
    real = norm_hoist.hoist
    monkeypatch.setattr(norm_hoist, "hoist", lambda m: calls.append(m) or real(m))
    draft = types.SimpleNamespace(model=nn.Module())
    draft.model.norm = _norm(256, 7)
    ref = _norm(256, 7)
    MiniMaxM3DSparkForCausalLM.process_weights_after_loading(draft)
    assert calls == ([draft.model] if enabled else [])
    x = torch.randn(16, 256, generator=torch.Generator().manual_seed(9)).to(torch.bfloat16)
    assert torch.equal(draft.model.norm(x).view(torch.int16), ref(x).view(torch.int16))
