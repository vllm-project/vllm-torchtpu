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
"""TPU_LM_HEAD_TARGET_FP8: the target reads an e4m3 copy of the LM head; a
draft sharing the head keeps the bf16 module and bitwise logits."""

import pytest
import torch
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
)

from vllm_torchtpu.layers.adapter import lm_head_e4m3


class _Head(torch.nn.Module):
    def __init__(self, w):
        super().__init__()
        self.weight = torch.nn.Parameter(w, requires_grad=False)
        self.quant_method = UnquantizedEmbeddingMethod()
        self.num_embeddings_per_partition = w.shape[0]


class _Model(torch.nn.Module):
    def __init__(self, head):
        super().__init__()
        self.lm_head = head
        self.logits_processor = type("P", (), {"head_dtype": None})()


class _Draft(torch.nn.Module):
    """The served DSpark draft binds the target's head as ``lm_head``."""

    def __init__(self, head):
        super().__init__()
        self.lm_head = head


class _MtpDraft(torch.nn.Module):
    """A head bound deeper in the draft (MTP ``shared_head.head``)."""

    def __init__(self, head):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.shared_head = torch.nn.Module()
        self.model.shared_head.head = head


def _w(rows=96, hidden=128, seed=0):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(rows, hidden, generator=g) * 0.02
    w[3] *= 50
    w[5] = 0
    return w.to(torch.bfloat16)


def _x(rows=8, hidden=128, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(rows, hidden, generator=g).to(torch.bfloat16)


def _logits(head, x):
    return head.quant_method.apply(head, x)


def _deq(head):
    scale = getattr(head, "weight_row_scale", None)
    if scale is None:
        scale = head.weight_scale.view(-1)
    return head.weight.float() * scale[:, None]


@pytest.mark.parametrize("mode", [1, 2])
@pytest.mark.parametrize("draft_cls", [_Draft, _MtpDraft])
def test_shared_head_draft_stays_bf16_bitwise(mode, draft_cls):
    w = _w()
    head = _Head(w.clone())
    model = _Model(head)
    draft = draft_cls(head)
    x = _x()
    ref = _logits(head, x)
    assert lm_head_e4m3.arm_target_only(model, draft, mode)
    # The target holds a new module; the draft's is the original object.
    assert model.lm_head is not head
    assert all(m is not model.lm_head for m in draft.modules())
    assert any(m is head for m in draft.modules())
    # Draft: image-default bf16 head, untouched weight, bitwise logits.
    assert head.weight.dtype == torch.bfloat16
    assert type(head.quant_method) is UnquantizedEmbeddingMethod
    assert torch.equal(head.weight.view(torch.int16), w.view(torch.int16))
    assert not hasattr(head, "weight_row_scale")
    assert not hasattr(head, "weight_scale")
    assert torch.equal(_logits(head, x).view(torch.int16), ref.view(torch.int16))
    # Target: e4m3 copy, per-row scale, same geometry.
    tgt = model.lm_head
    assert tgt.weight.dtype == torch.float8_e4m3fn
    assert tgt.weight.shape == w.shape
    assert tgt.num_embeddings_per_partition == head.num_embeddings_per_partition
    assert type(tgt.quant_method) is not UnquantizedEmbeddingMethod
    deq = _deq(tgt)
    err = (deq - w.float()).abs()
    assert torch.all(err <= w.float().abs().amax(1, keepdim=True) * 2**-4 + 1e-12)
    rel = ((x.float() @ deq.t() - ref.float()).norm() / ref.float().norm()).item()
    assert 0 < rel < 0.05


def test_mode2_target_logits_upcast_path(monkeypatch):
    monkeypatch.setenv("TPU_LM_HEAD_E4M3_SPLIT_MAX_ROWS", "0")
    w = _w()
    head = _Head(w.clone())
    model = _Model(head)
    x = _x()
    ref = _logits(head, x)
    assert lm_head_e4m3.arm_target_only(model, _Draft(head), 2)
    out = _logits(model.lm_head, x)
    assert out.dtype == ref.dtype and out.shape == ref.shape
    rel = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
    assert rel < 0.05
    # The model's compute path sees the new head; the draft's does not.
    assert model._modules["lm_head"] is model.lm_head


@pytest.mark.parametrize("mode", [1, 2])
def test_unshared_head_converted_in_place(mode):
    head = _Head(_w())
    model = _Model(head)
    own = _Head(_w(seed=2))
    own_bits = own.weight.clone()
    assert lm_head_e4m3.arm_target_only(model, _Draft(own), mode)
    assert model.lm_head is head and head.weight.dtype == torch.float8_e4m3fn
    assert own.weight.dtype == torch.bfloat16 and torch.equal(own.weight, own_bits)
    model2 = _Model(_Head(_w()))
    assert lm_head_e4m3.arm_target_only(model2, None, mode)
    assert model2.lm_head.weight.dtype == torch.float8_e4m3fn


def test_refuses_quantized_or_head_dtype():
    head = _Head(_w())
    model = _Model(head)
    model.logits_processor.head_dtype = torch.float32
    assert not lm_head_e4m3.arm_target_only(model, _Draft(head), 2)
    assert model.lm_head is head and head.weight.dtype == torch.bfloat16
    # An already-quantized (shared) head, e.g. TPU_FP8_LM_HEAD: refused.
    head = _Head(_w())
    model = _Model(head)
    assert lm_head_e4m3.arm_target_only(model, None, 1)
    assert not lm_head_e4m3.arm_target_only(model, None, 1)
    with pytest.raises(ValueError):
        lm_head_e4m3.arm_target_only(_Model(_Head(_w())), None, 3)


def test_env_default_off(monkeypatch):
    import vllm_torchtpu.envs as envs

    monkeypatch.delenv("TPU_LM_HEAD_TARGET_FP8", raising=False)
    assert envs.TPU_LM_HEAD_TARGET_FP8 == 0
    monkeypatch.setenv("TPU_LM_HEAD_TARGET_FP8", "2")
    assert envs.TPU_LM_HEAD_TARGET_FP8 == 2
