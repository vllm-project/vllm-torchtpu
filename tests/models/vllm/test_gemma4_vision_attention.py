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
"""Installation and fallback of the Gemma-4 vision Q/K norm + RoPE patch."""

from types import SimpleNamespace

import pytest
import torch

modeling_gemma4 = pytest.importorskip("transformers.models.gemma4.modeling_gemma4")

from vllm_torchtpu.models.vllm import gemma4_vision_attention as patch  # noqa: E402


def _model_config(architecture: str):
    return SimpleNamespace(hf_config=SimpleNamespace(architectures=[architecture]))


@pytest.fixture
def restore_attention_class(monkeypatch):
    cls = modeling_gemma4.Gemma4VisionAttention
    monkeypatch.setattr(cls, "__init__", cls.__init__)
    monkeypatch.setattr(cls, "forward", cls.forward)
    monkeypatch.setattr(patch, "_orig_init", None)
    monkeypatch.setattr(patch, "_orig_forward", None)
    return cls


def _tiny_attention(cls):
    config = modeling_gemma4.Gemma4VisionConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
    )
    config._attn_implementation = "eager"
    torch.manual_seed(0)
    return cls(config, layer_idx=0).eval()


def _forward_inputs(head_dim: int, hidden_size: int):
    torch.manual_seed(1)
    batch, seq = 2, 6
    hidden_states = torch.randn(batch, seq, hidden_size)
    cos = torch.randn(batch, seq, head_dim)
    sin = torch.randn(batch, seq, head_dim)
    position_ids = torch.zeros(batch, seq, 2, dtype=torch.long)
    return hidden_states, (cos, sin), position_ids


def test_skips_other_models(restore_attention_class):
    cls = restore_attention_class
    original = cls.forward
    assert patch.maybe_patch_gemma4_vision_attention(None) is False
    assert (
        patch.maybe_patch_gemma4_vision_attention(
            _model_config("Qwen3VLForConditionalGeneration")
        )
        is False
    )
    assert cls.forward is original


def test_env_flag_disables_patch(restore_attention_class, monkeypatch):
    cls = restore_attention_class
    original = cls.forward
    monkeypatch.setenv("TPU_GEMMA4_VISION_FUSED_QK_NORM_ROPE", "0")
    config = _model_config(patch._ARCHITECTURE)
    assert patch.maybe_patch_gemma4_vision_attention(config) is None
    assert cls.forward is original


def test_installs_once(restore_attention_class, monkeypatch):
    cls = restore_attention_class
    monkeypatch.setenv("TPU_GEMMA4_VISION_FUSED_QK_NORM_ROPE", "1")
    config = _model_config(patch._ARCHITECTURE)
    assert patch.maybe_patch_gemma4_vision_attention(config) is None
    assert getattr(cls.forward, patch._PATCHED_MARKER, False)
    patched_forward, original_forward = cls.forward, patch._orig_forward
    assert patch.maybe_patch_gemma4_vision_attention(config) is None
    assert cls.forward is patched_forward
    assert patch._orig_forward is original_forward


def test_layer_without_ops_matches_hf(restore_attention_class, monkeypatch):
    """Without kernel ops (e.g. no TPU), the patched layer runs HF's forward."""
    cls = restore_attention_class
    reference_layer = _tiny_attention(cls)

    monkeypatch.setenv("TPU_GEMMA4_VISION_FUSED_QK_NORM_ROPE", "1")
    monkeypatch.setattr(patch, "_attach_ops", lambda attn: None)
    patch.maybe_patch_gemma4_vision_attention(_model_config(patch._ARCHITECTURE))
    patched_layer = _tiny_attention(cls)
    assert getattr(patched_layer, patch._OPS_ATTR, None) is None

    hidden_states, position_embeddings, position_ids = _forward_inputs(
        reference_layer.head_dim, reference_layer.config.hidden_size
    )
    with torch.no_grad():
        want, _ = patch._orig_forward(
            reference_layer,
            hidden_states,
            position_embeddings=position_embeddings,
            position_ids=position_ids,
        )
        got, _ = patched_layer(
            hidden_states,
            position_embeddings=position_embeddings,
            position_ids=position_ids,
        )
    torch.testing.assert_close(got, want, rtol=0, atol=0)


def test_op_build_failure_keeps_hf_path(restore_attention_class, monkeypatch):
    cls = restore_attention_class
    monkeypatch.setenv("TPU_GEMMA4_VISION_FUSED_QK_NORM_ROPE", "1")

    def _fail(*args, **kwargs):
        raise RuntimeError("no TPU")

    monkeypatch.setattr(patch, "_get_op", _fail)
    patch.maybe_patch_gemma4_vision_attention(_model_config(patch._ARCHITECTURE))
    config = modeling_gemma4.Gemma4VisionConfig(
        hidden_size=1152,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=16,
        num_key_value_heads=16,
        head_dim=72,
    )
    config._attn_implementation = "eager"
    layer = cls(config, layer_idx=0)
    assert getattr(layer, patch._OPS_ATTR, None) is None
