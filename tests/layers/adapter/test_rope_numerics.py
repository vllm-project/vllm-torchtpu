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
"""rope_numerics: an engine's MLA and indexer rope sites read at bind.

A permuted site runs the half-split helpers (bf16 `forward_static`); an
unpermuted one runs its module, which with the plugin loaded is the FP32
`TpuRotaryEmbedding`. A GLM-5.2 engine whose read is not bf16 raises.
"""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import vllm.model_executor.custom_op as custom_op_mod
from vllm.config.compilation import CompilationConfig, CompilationMode
from vllm.model_executor.layers.rotary_embedding import RotaryEmbedding

from vllm_torchtpu import envs
from vllm_torchtpu.layers.adapter import rope_numerics
from vllm_torchtpu.layers.adapter.custom_ops.mla_attention_op import (
    VllmTPUMultiHeadLatentAttentionWrapper,
)

ROPE = 64


def _rope():
    cfg = CompilationConfig(mode=CompilationMode.NONE, custom_ops=["none"])
    with patch.object(custom_op_mod, "get_cached_compilation_config", lambda: cfg):
        return RotaryEmbedding(
            head_size=ROPE,
            rotary_dim=ROPE,
            max_position_embeddings=256,
            base=10000.0,
            is_neox_style=False,
            dtype=torch.bfloat16,
        )


@pytest.fixture
def engine_rope(monkeypatch):
    """The rope class the engine builds with the plugin loaded."""
    from vllm_torchtpu.layers.adapter import rotary_embedding as tpu_rope

    monkeypatch.setitem(
        custom_op_mod.op_registry_oot, "RotaryEmbedding", tpu_rope.TpuRotaryEmbedding
    )
    rope = _rope()
    assert type(rope) is tpu_rope.TpuRotaryEmbedding
    return rope


@pytest.fixture
def upstream_rope(monkeypatch):
    monkeypatch.delitem(custom_op_mod.op_registry_oot, "RotaryEmbedding", raising=False)
    rope = _rope()
    assert type(rope) is RotaryEmbedding
    return rope


class _Indexer(torch.nn.Module):
    def __init__(self, permuted):
        super().__init__()
        self._rope_neox_permuted = permuted


def _wrapper(rope, permuted, indexer=None):
    w = VllmTPUMultiHeadLatentAttentionWrapper.__new__(
        VllmTPUMultiHeadLatentAttentionWrapper
    )
    torch.nn.Module.__init__(w)
    w.rotary_emb = rope
    w._rope_neox_permuted = permuted
    w.indexer = None if indexer is None else _Indexer(indexer)
    w.indexer_rope_emb = rope
    return w


def _model(*wrappers):
    return torch.nn.ModuleList(wrappers)


def _config(model_type="glm_moe_dsa"):
    return SimpleNamespace(
        dtype=torch.bfloat16, hf_config=SimpleNamespace(model_type=model_type)
    )


@pytest.fixture(autouse=True)
def _flags(monkeypatch):
    monkeypatch.setattr(envs, "TPU_MLA_ROPE_NEOX_PERMUTE", True)
    monkeypatch.setattr(envs, "TPU_INDEXER_ROPE_NEOX_PERMUTE", True)


def test_permuted_sites_read_bf16(engine_rope):
    model = _model(*(_wrapper(engine_rope, True, indexer=True) for _ in range(3)))
    line = rope_numerics.check(model, None, _config())
    assert line is not None
    assert "read bf16 / expected bf16" in line
    assert "TPU_MLA_ROPE_NEOX_PERMUTE=1" in line
    assert "TPU_INDEXER_ROPE_NEOX_PERMUTE=1" in line
    assert "mla bf16 x3" in line and "indexer bf16 x3" in line


def test_the_plugin_rope_unpermuted_reads_fp32_and_glm_does_not_start(
    engine_rope, monkeypatch
):
    monkeypatch.setattr(envs, "TPU_MLA_ROPE_NEOX_PERMUTE", False)
    model = _model(_wrapper(engine_rope, False), _wrapper(engine_rope, False))
    assert rope_numerics.read((model,), torch.bfloat16)[0] == "fp32"
    with pytest.raises(RuntimeError, match="read fp32 / expected bf16"):
        rope_numerics.check(model, None, _config())


def test_one_unpermuted_indexer_makes_a_mixed_read(engine_rope):
    model = _model(
        _wrapper(engine_rope, True, indexer=True),
        _wrapper(engine_rope, True, indexer=False),
    )
    numerics, counts = rope_numerics.read((model,), torch.bfloat16)
    assert numerics == "mixed"
    assert counts == {
        ("mla", "bf16"): 2,
        ("indexer", "bf16"): 1,
        ("indexer", "fp32"): 1,
    }
    with pytest.raises(RuntimeError, match="does not start"):
        rope_numerics.check(model, None, _config())


def test_the_drafter_is_read_with_the_target(engine_rope):
    target = _model(_wrapper(engine_rope, True))
    draft = _model(_wrapper(engine_rope, False))
    with pytest.raises(RuntimeError, match="mla bf16 x1, mla fp32 x1"):
        rope_numerics.check(target, draft, _config())


def test_a_shared_wrapper_is_read_once(engine_rope):
    w = _wrapper(engine_rope, True)
    line = rope_numerics.check(_model(w), _model(w), _config())
    assert line is not None and "mla bf16 x1)" in line


def test_the_upstream_rope_unpermuted_reads_its_activation_dtype(upstream_rope):
    model = _model(_wrapper(upstream_rope, False))
    assert rope_numerics.read((model,), torch.bfloat16)[0] == "bf16"
    assert rope_numerics.read((model,), torch.float32)[0] == "fp32"


def test_another_model_is_logged_without_an_expected_form(engine_rope):
    model = _model(_wrapper(engine_rope, False))
    line = rope_numerics.check(model, None, _config("deepseek_v32"))
    assert line is not None and "read fp32 / expected -" in line


def test_an_engine_without_mla_rope_reads_nothing(engine_rope):
    assert rope_numerics.check(_model(torch.nn.Linear(2, 2)), None, _config()) is None
    assert rope_numerics.check(_model(_wrapper(None, False)), None, _config()) is None
