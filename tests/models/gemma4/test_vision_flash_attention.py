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
"""Gemma 4 vision attention on the shared vision flash attention op."""

from types import SimpleNamespace

import pytest
import torch
from transformers.models.gemma4 import modeling_gemma4

from tests.layers.adapter.vision_attention_test_utils import segment_attention
from vllm_torchtpu.models.gemma4 import vision_attention as patch

_GEMMA4 = SimpleNamespace(architecture=patch._ARCHITECTURE)


@pytest.fixture
def attention_class(monkeypatch):
    """Gemma4VisionAttention with HF's methods, restored after the test.

    Starts from HF's methods even if the patch was applied earlier in the
    session.
    """
    cls = modeling_gemma4.Gemma4VisionAttention
    monkeypatch.setattr(cls, "__init__", patch._orig_init or cls.__init__)
    monkeypatch.setattr(cls, "forward", patch._orig_forward or cls.forward)
    monkeypatch.setattr(patch, "_orig_init", None)
    monkeypatch.setattr(patch, "_orig_forward", None)
    monkeypatch.setattr(patch, "_apply_rope", None)
    return cls


def _config(**overrides):
    values = dict(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
    )
    values.update(overrides)
    config = modeling_gemma4.Gemma4VisionConfig(**values)
    config._attn_implementation = "eager"
    return config


def _layer(cls, **overrides):
    torch.manual_seed(0)
    return cls(_config(**overrides), layer_idx=0).eval()


def _inputs(hidden_size, head_dim, batch=2, seq=6, real=None, width=3):
    """Hidden states, cos/sin and (x, y) patch positions; padding is (-1, -1)."""
    torch.manual_seed(1)
    hidden_states = torch.randn(batch, seq, hidden_size)
    angles = torch.rand(batch, seq, head_dim) * 6.28
    grid = torch.arange(seq)
    position_ids = torch.stack((grid % width, grid // width), dim=-1)
    position_ids = position_ids.repeat(batch, 1, 1)
    for row, length in enumerate(real or ()):
        position_ids[row, length:] = -1
    return hidden_states, (angles.cos(), angles.sin()), position_ids


def _install(monkeypatch, op):
    monkeypatch.setattr(patch, "get_vision_flash_op", lambda: op)
    assert patch.maybe_patch_gemma4_vision_flash_attention(_GEMMA4) is None


def _hf_forward(layer, hidden_states, position_embeddings, position_ids):
    """HF's own Gemma4VisionAttention.forward, without a mask."""
    assert patch._orig_forward is not None
    out, _ = patch._orig_forward(
        layer,
        hidden_states,
        position_embeddings=position_embeddings,
        position_ids=position_ids,
    )
    return out


def test_skips_other_models(attention_class):
    original = attention_class.forward
    assert patch.maybe_patch_gemma4_vision_flash_attention(None) is False
    other = SimpleNamespace(architecture="Qwen3VLForConditionalGeneration")
    assert patch.maybe_patch_gemma4_vision_flash_attention(other) is False
    assert attention_class.forward is original


def test_installs_once(attention_class, monkeypatch):
    _install(monkeypatch, segment_attention)
    assert getattr(attention_class.forward, patch._PATCHED_MARKER, False)
    installed, original = attention_class.forward, patch._orig_forward
    assert patch.maybe_patch_gemma4_vision_flash_attention(_GEMMA4) is None
    assert attention_class.forward is installed
    assert patch._orig_forward is original
    assert patch._apply_rope is modeling_gemma4.apply_multidimensional_rope


def test_flash_path_matches_hf(attention_class, monkeypatch):
    calls = []

    def op(*args):
        calls.append(args)
        return segment_attention(*args)

    reference = _layer(attention_class)
    _install(monkeypatch, op)
    layer = _layer(attention_class)
    assert getattr(layer, patch._OP_ATTR) is op
    hidden_states, position_embeddings, position_ids = _inputs(32, 8)
    with torch.no_grad():
        want = _hf_forward(reference, hidden_states, position_embeddings, position_ids)
        got, weights = layer(
            hidden_states,
            position_embeddings=position_embeddings,
            position_ids=position_ids,
        )

    assert len(calls) == 1
    assert weights is None
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


def test_real_patches_ignore_padding_patches(attention_class, monkeypatch):
    real = (6, 4)
    reference = _layer(attention_class)
    _install(monkeypatch, segment_attention)
    layer = _layer(attention_class)
    hidden_states, (cos, sin), position_ids = _inputs(32, 8, real=real)
    with torch.no_grad():
        got, _ = layer(
            hidden_states, position_embeddings=(cos, sin), position_ids=position_ids
        )
        for row, length in enumerate(real):
            rows, tokens = slice(row, row + 1), slice(0, length)
            want = _hf_forward(
                reference,
                hidden_states[rows, tokens],
                (cos[rows, tokens], sin[rows, tokens]),
                position_ids[rows, tokens],
            )
            torch.testing.assert_close(got[rows, tokens], want, rtol=1e-5, atol=1e-5)


def test_flash_path_compiles_as_one_graph(attention_class, monkeypatch):
    """The patched forward traces with fullgraph=True, padding patches included."""
    _install(monkeypatch, segment_attention)
    layer = _layer(attention_class)
    hidden_states, position_embeddings, position_ids = _inputs(32, 8, real=(6, 4))
    torch._dynamo.reset()
    compiled = torch.compile(layer, backend="eager", fullgraph=True)
    with torch.no_grad():
        want, _ = layer(
            hidden_states,
            position_embeddings=position_embeddings,
            position_ids=position_ids,
        )
        got, weights = compiled(
            hidden_states,
            position_embeddings=position_embeddings,
            position_ids=position_ids,
        )
    torch._dynamo.reset()

    assert weights is None
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


def test_layer_without_op_runs_hf(attention_class, monkeypatch):
    reference = _layer(attention_class)
    monkeypatch.setattr(patch, "_attach_op", lambda attn: None)
    assert patch.maybe_patch_gemma4_vision_flash_attention(_GEMMA4) is None
    layer = _layer(attention_class)
    assert getattr(layer, patch._OP_ATTR, None) is None
    hidden_states, position_embeddings, position_ids = _inputs(32, 8)
    with torch.no_grad():
        want = _hf_forward(reference, hidden_states, position_embeddings, position_ids)
        got, _ = layer(
            hidden_states,
            position_embeddings=position_embeddings,
            position_ids=position_ids,
        )
    torch.testing.assert_close(got, want, rtol=0, atol=0)


def test_op_build_failure_raises(attention_class, monkeypatch):
    def fail():
        raise RuntimeError("no TPU")

    monkeypatch.setattr(patch, "get_vision_flash_op", fail)
    assert patch.maybe_patch_gemma4_vision_flash_attention(_GEMMA4) is None
    with pytest.raises(RuntimeError, match="no TPU"):
        _layer(attention_class)


def test_fewer_kv_heads_keep_hf_path(attention_class, monkeypatch):
    _install(monkeypatch, segment_attention)
    layer = _layer(attention_class, num_key_value_heads=1)
    assert getattr(layer, patch._OP_ATTR, None) is None


def test_patch_positions_broadcast_over_images_run_hf(attention_class, monkeypatch):
    """HF broadcasts batch-1 patch positions; the flash path needs one row each."""

    def op(*args):
        raise AssertionError("segment IDs need one row of patch positions per image")

    reference = _layer(attention_class)
    _install(monkeypatch, op)
    layer = _layer(attention_class)
    hidden_states, position_embeddings, position_ids = _inputs(32, 8)
    with torch.no_grad():
        want = _hf_forward(
            reference, hidden_states, position_embeddings, position_ids[:1]
        )
        got, _ = layer(
            hidden_states,
            position_embeddings=position_embeddings,
            position_ids=position_ids[:1],
        )
    torch.testing.assert_close(got, want, rtol=0, atol=0)


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    ("hidden_size", "num_heads", "head_dim"),
    [
        (1152, 16, 72),  # Gemma 4 26B-A4B and 31B vision tower
        (768, 12, 64),  # transformers' Gemma4VisionConfig default
    ],
)
@torch.inference_mode()
def test_tpu_flash_path_matches_hf_on_real_patches(
    attention_class, hidden_size, num_heads, head_dim
):
    """The real kernel at the serving shape, against HF's forward.

    The reference is HF's float32 forward on CPU over each image's real
    patches. The layer runs in bf16 on TPU, where rounding moves a few
    outputs further, so HF's own attention also runs in bf16 on TPU (with the
    padding mask its encoder builds) and the flash path must be as close to
    the reference as that.
    """
    assert patch.maybe_patch_gemma4_vision_flash_attention(_GEMMA4) is None
    real = (2520, 2000)
    layer = _layer(
        attention_class,
        hidden_size=hidden_size,
        num_attention_heads=num_heads,
        num_key_value_heads=num_heads,
        head_dim=head_dim,
    )
    assert getattr(layer, patch._OP_ATTR, None) is not None
    hidden_states, (cos, sin), position_ids = _inputs(
        hidden_size, head_dim, seq=2520, real=real, width=60
    )
    want = [
        _hf_forward(
            layer,
            hidden_states[row : row + 1, :length],
            (cos[row : row + 1, :length], sin[row : row + 1, :length]),
            position_ids[row : row + 1, :length],
        )[0]
        for row, length in enumerate(real)
    ]
    valid = (position_ids != -1).any(dim=-1)
    mask = torch.zeros(len(real), 1, 1, valid.shape[1]).masked_fill(
        ~valid[:, None, None, :], torch.finfo(torch.bfloat16).min
    )

    def to_tpu(x):
        return x.to(device="tpu", dtype=torch.bfloat16)

    layer.to(device="tpu", dtype=torch.bfloat16)
    inputs = dict(
        position_embeddings=(to_tpu(cos), to_tpu(sin)),
        position_ids=position_ids.to("tpu"),
    )
    got, _ = layer(to_tpu(hidden_states), **inputs)
    hf_bf16, _ = patch._orig_forward(
        layer, to_tpu(hidden_states), attention_mask=to_tpu(mask), **inputs
    )
    got, hf_bf16 = got.cpu().float(), hf_bf16.cpu().float()

    for row, length in enumerate(real):
        flash_err = (got[row, :length] - want[row]).abs()
        hf_err = (hf_bf16[row, :length] - want[row]).abs()
        errors = (row, flash_err.mean(), flash_err.max(), hf_err.mean(), hf_err.max())
        assert flash_err.mean() <= 1.25 * hf_err.mean(), errors
        assert flash_err.mean() < 1e-2, errors
        assert flash_err.max() < 0.15, errors
