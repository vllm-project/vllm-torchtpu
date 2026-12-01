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
"""CPU unit tests for opt-in TPU_TARGET_FP8_LM_HEAD (N13b)."""

from types import SimpleNamespace

import pytest
import torch

from vllm_torchtpu.layers.adapter.linear_common import (
    KEEP_VLLM_LAYOUT_ATTR,
    WEIGHT_FLIPPED_ATTR,
)
from vllm_torchtpu.model_loader_patches import (
    TARGET_LM_HEAD_MODE_ATTR,
    patch_target_fp8_lm_head,
)
from vllm_torchtpu.spec_decode.utils import populate_draft_lm_head_from_target


class UnquantizedEmbeddingMethod:
    def apply(self, layer, x, bias=None):
        out = torch.nn.functional.linear(x, layer.weight)
        return out + bias if bias is not None else out


class _CustomQuantMethod:
    def apply(self, layer, x, bias=None):
        return x


class _FakeLMHead(torch.nn.Module):
    def __init__(self, weight: torch.Tensor, *, bias: torch.Tensor | None = None):
        super().__init__()
        self.weight = torch.nn.Parameter(weight, requires_grad=False)
        self.bias = (
            torch.nn.Parameter(bias, requires_grad=False) if bias is not None else None
        )
        self.tp_size = 2
        self.shard_indices = SimpleNamespace(num_org_vocab_padding=0)
        self.quant_method = UnquantizedEmbeddingMethod()


class _FakeModel(torch.nn.Module):
    def __init__(
        self,
        weight: torch.Tensor,
        *,
        tied: bool = False,
        bias: torch.Tensor | None = None,
        head_dtype=None,
    ):
        super().__init__()
        self.embed_tokens = torch.nn.Module()
        self.lm_head = _FakeLMHead(weight, bias=bias)
        self.embed_tokens.weight = (
            self.lm_head.weight
            if tied
            else torch.nn.Parameter(weight.clone(), requires_grad=False)
        )
        self.logits_processor = SimpleNamespace(head_dtype=head_dtype)


def _fake_quantized_matmul(x, w_q, w_s, w8a16_max_rows=0):
    if w8a16_max_rows == 0:
        am = x.float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
        sx = am / 448.0
        xq = (x.float() / sx).to(torch.float8_e4m3fn).float() * sx
    else:
        xq = x.float()
    return (xq @ (w_q.float() * w_s[None, :])).to(x.dtype)


def test_target_lm_head_off_and_invalid(monkeypatch):
    w = torch.randn(32, 16, dtype=torch.bfloat16)
    model = _FakeModel(w.clone())
    orig_param = model.lm_head.weight

    monkeypatch.setenv("TPU_TARGET_FP8_LM_HEAD", "off")
    assert patch_target_fp8_lm_head(model) == 0
    assert model.lm_head.weight is orig_param
    assert not getattr(model.lm_head, WEIGHT_FLIPPED_ATTR, False)

    monkeypatch.setenv("TPU_TARGET_FP8_LM_HEAD", "int4")
    with pytest.raises(ValueError, match="Invalid TPU_TARGET_FP8_LM_HEAD"):
        patch_target_fp8_lm_head(model)


def test_target_lm_head_guards(monkeypatch):
    from vllm.lora.layers import LogitsProcessorWithLoRA

    monkeypatch.setenv("TPU_TARGET_FP8_LM_HEAD", "w8a8")
    w = torch.randn(32, 16, dtype=torch.bfloat16)

    # Tied parameter (weight is embed_tokens.weight) -> skipped
    m_tied = _FakeModel(w.clone(), tied=True)
    assert patch_target_fp8_lm_head(m_tied) == 0
    assert m_tied.lm_head.weight is m_tied.embed_tokens.weight

    # Config tie_word_embeddings=True (top-level and nested text_config) -> skipped
    m_cfg = _FakeModel(w.clone())
    cfg_top = SimpleNamespace(hf_config=SimpleNamespace(tie_word_embeddings=True))
    assert patch_target_fp8_lm_head(m_cfg, cfg_top) == 0
    cfg_txt = SimpleNamespace(
        hf_config=SimpleNamespace(
            tie_word_embeddings=False,
            text_config=SimpleNamespace(tie_word_embeddings=True),
        )
    )
    assert patch_target_fp8_lm_head(m_cfg, cfg_txt) == 0

    # has_own_lm_head=False (draft placeholder) -> skipped
    m_draft = _FakeModel(w.clone())
    m_draft.has_own_lm_head = False
    assert patch_target_fp8_lm_head(m_draft) == 0

    # KEEP_VLLM_LAYOUT_ATTR -> skipped
    m_keep = _FakeModel(w.clone())
    setattr(m_keep.lm_head, KEEP_VLLM_LAYOUT_ATTR, True)
    assert patch_target_fp8_lm_head(m_keep) == 0

    # Non-unquantized quant_method -> skipped
    m_q = _FakeModel(w.clone())
    m_q.lm_head.quant_method = _CustomQuantMethod()
    assert patch_target_fp8_lm_head(m_q) == 0

    # head_dtype mismatch -> skipped
    m_hd = _FakeModel(w.clone(), head_dtype=torch.float32)
    assert patch_target_fp8_lm_head(m_hd) == 0

    # LoRA processor -> skipped
    m_lora = _FakeModel(w.clone())
    lora_proc = object.__new__(LogitsProcessorWithLoRA)
    torch.nn.Module.__init__(lora_proc)
    m_lora.logits_processor = lora_proc
    assert patch_target_fp8_lm_head(m_lora) == 0

    # TPU_DP_VOCAB_PARALLEL -> skipped
    monkeypatch.setenv("TPU_DP_VOCAB_PARALLEL", "1")
    m_dp = _FakeModel(w.clone())
    assert patch_target_fp8_lm_head(m_dp) == 0


def test_target_lm_head_bf16_hv_and_idempotence(monkeypatch):
    gen = torch.Generator().manual_seed(7)
    w = torch.randn(48, 24, generator=gen, dtype=torch.bfloat16)
    b = torch.randn(48, generator=gen, dtype=torch.bfloat16)
    x = torch.randn(6, 24, generator=gen, dtype=torch.bfloat16)
    expected = torch.nn.functional.linear(x, w, b)

    model = _FakeModel(w.clone(), bias=b.clone())
    monkeypatch.setenv("TPU_TARGET_FP8_LM_HEAD", "bf16_hv")
    assert patch_target_fp8_lm_head(model) == 1
    assert model.lm_head.weight.shape == (24, 48)
    assert model.lm_head.weight.dtype == torch.bfloat16
    assert getattr(model.lm_head, WEIGHT_FLIPPED_ATTR) is True
    assert getattr(model.lm_head, TARGET_LM_HEAD_MODE_ATTR) == "bf16_hv"
    # Second call (reload path) must be a no-op
    assert patch_target_fp8_lm_head(model) == 0
    got = model.lm_head.quant_method.apply(model.lm_head, x, bias=model.lm_head.bias)
    assert torch.allclose(got, expected, atol=1e-2, rtol=1e-2)

    # Replicated draft materialization must fail closed on flipped head
    with pytest.raises(NotImplementedError, match="TPU_TARGET_FP8_LM_HEAD"):
        populate_draft_lm_head_from_target(torch.nn.Module(), model.lm_head)


@pytest.mark.parametrize("mode,expect_max_rows", [("w8a8", 0), ("w8a16", 1 << 30)])
def test_target_lm_head_fp8_modes_and_draft_sharing(monkeypatch, mode, expect_max_rows):
    from tests.spec_decode.test_eagle3 import _make_proposer
    from vllm_torchtpu.layers.adapter import linear_common

    monkeypatch.setattr(linear_common, "quantized_matmul", _fake_quantized_matmul)

    gen = torch.Generator().manual_seed(19)
    w = torch.randn(64, 32, generator=gen, dtype=torch.bfloat16)
    b = torch.randn(64, generator=gen, dtype=torch.bfloat16)
    x = torch.randn(8, 32, generator=gen, dtype=torch.bfloat16)
    ref = torch.nn.functional.linear(x, w, b)

    model = _FakeModel(w.clone(), bias=b.clone())
    monkeypatch.setenv("TPU_TARGET_FP8_LM_HEAD", mode)
    assert patch_target_fp8_lm_head(model) == 1
    assert model.lm_head.weight.shape == (32, 64)
    assert model.lm_head.weight.dtype == torch.float8_e4m3fn
    assert model.lm_head.weight_scale.shape == (64,)
    assert model.lm_head.weight_scale.dtype == torch.float32
    assert model.lm_head.quant_method.w8a16_max_rows == expect_max_rows
    # Idempotence on reload
    assert patch_target_fp8_lm_head(model) == 0

    got = model.lm_head.quant_method.apply(model.lm_head, x, bias=model.lm_head.bias)
    assert torch.equal(got.argmax(dim=-1), ref.argmax(dim=-1))

    # Draft sharing with bias=None: same mode reuses owner.lm_head directly (None)
    model_nobias = _FakeModel(w.clone())
    assert patch_target_fp8_lm_head(model_nobias) == 1
    proposer = _make_proposer(draft_tp=2, target_tp=2, method="mtp")
    proposer._draft_greedy_head_owner = model_nobias
    monkeypatch.setenv("TPU_DRAFT_FP8_LM_HEAD", mode)
    proposer._maybe_build_draft_fp8_lm_head()
    assert proposer._draft_fp8_lm_head is None

    # Cross-mode (target=w8a16 + draft=w8a8 or vice versa) shares buffers zero-copy
    other = "w8a16" if mode == "w8a8" else "w8a8"
    monkeypatch.setenv("TPU_DRAFT_FP8_LM_HEAD", other)
    proposer._maybe_build_draft_fp8_lm_head()
    assert proposer._draft_fp8_lm_head is not None
    assert (
        proposer._draft_fp8_lm_head.weight.data_ptr()
        == model_nobias.lm_head.weight.data_ptr()
    )
    assert (
        proposer._draft_fp8_lm_head.weight_scale.data_ptr()
        == model_nobias.lm_head.weight_scale.data_ptr()
    )
    assert proposer._draft_fp8_lm_head.quant_method.w8a16_max_rows == (
        0 if other == "w8a8" else 1 << 30
    )


def test_target_bf16_hv_with_draft_fp8_w8a8(monkeypatch):
    from tests.spec_decode.test_eagle3 import _make_proposer
    from vllm_torchtpu.layers.adapter import linear_common

    monkeypatch.setattr(linear_common, "quantized_matmul", _fake_quantized_matmul)

    gen = torch.Generator().manual_seed(29)
    w = torch.randn(64, 32, generator=gen, dtype=torch.bfloat16)

    # Compare bit-for-bit against direct draft FP8 quantization on unflipped (V, H)
    m_direct = _FakeModel(w.clone())
    p_direct = _make_proposer(draft_tp=2, target_tp=2, method="mtp")
    p_direct._draft_greedy_head_owner = m_direct
    monkeypatch.setenv("TPU_DRAFT_FP8_LM_HEAD", "w8a8")
    p_direct._maybe_build_draft_fp8_lm_head()
    assert p_direct._draft_fp8_lm_head is not None

    model = _FakeModel(w.clone())
    monkeypatch.setenv("TPU_TARGET_FP8_LM_HEAD", "bf16_hv")
    assert patch_target_fp8_lm_head(model) == 1

    proposer = _make_proposer(draft_tp=2, target_tp=2, method="mtp")
    proposer._draft_greedy_head_owner = model
    proposer._maybe_build_draft_fp8_lm_head()
    assert proposer._draft_fp8_lm_head is not None
    assert proposer._draft_fp8_lm_head.weight.shape == (32, 64)
    assert proposer._draft_fp8_lm_head.weight.dtype == torch.float8_e4m3fn
    assert proposer._draft_fp8_lm_head.weight_scale.shape == (64,)
    assert torch.equal(
        proposer._draft_fp8_lm_head.weight.view(torch.uint8),
        p_direct._draft_fp8_lm_head.weight.view(torch.uint8),
    )
    assert torch.equal(
        proposer._draft_fp8_lm_head.weight_scale,
        p_direct._draft_fp8_lm_head.weight_scale,
    )
