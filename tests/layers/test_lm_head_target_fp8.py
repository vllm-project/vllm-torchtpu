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


class _DraftWithEmbed(torch.nn.Module):
    """The draft also binds an input table of the head's geometry first."""

    def __init__(self, head, embed):
        super().__init__()
        self.embed_tokens = embed
        self.lm_head = head


def test_head_report_draft_distinct_bf16_tensor():
    w = _w()
    head = _Head(w.clone())
    model = _Model(head)
    draft = _DraftWithEmbed(head, _Head(_w(seed=3)))
    before = lm_head_e4m3.head_report(model, draft)
    assert before["target"]["weight_id"] == before["draft"]["weight_id"]
    assert lm_head_e4m3.arm_target_only(model, draft, 1)
    rep = lm_head_e4m3.head_report(model, draft)
    tgt, dft = rep["target"], rep["draft"]
    # Two distinct tensors and modules: the draft's is the original bf16 one.
    assert tgt["weight_id"] != dft["weight_id"]
    assert tgt["module_id"] != dft["module_id"]
    assert dft["weight_id"] == id(head.weight) == before["draft"]["weight_id"]
    assert dft["module_id"] == id(draft.lm_head) == id(head)
    assert tgt["dtype"] == "torch.float8_e4m3fn" and dft["dtype"] == "torch.bfloat16"
    assert tgt["method"] == "Fp8LMHeadMethod"
    assert dft["method"] == "UnquantizedEmbeddingMethod"
    assert model.lm_head.weight.dtype == torch.float8_e4m3fn
    assert draft.lm_head.weight.dtype == torch.bfloat16
    assert draft.lm_head.weight.data_ptr() != model.lm_head.weight.data_ptr()


def test_chunked_quantize_is_exact(monkeypatch):
    from vllm_torchtpu.layers.adapter.quantization import fp8_lm_head

    w = _w(rows=300)
    monkeypatch.setattr(lm_head_e4m3, "_QUANT_CHUNK_ROWS", 64)
    q, s = lm_head_e4m3._chunked_rows(fp8_lm_head.quantize, w, scale_dim=1)
    q0, s0 = fp8_lm_head.quantize(w)
    assert torch.equal(q.view(torch.uint8), q0.view(torch.uint8))
    assert torch.equal(s, s0) and s.shape == (1, 300)
    q, s = lm_head_e4m3._chunked_rows(lm_head_e4m3.quantize_rows, w, scale_dim=0)
    q0, s0 = lm_head_e4m3.quantize_rows(w)
    assert torch.equal(q.view(torch.uint8), q0.view(torch.uint8)) and torch.equal(s, s0)


def test_target_logits_tolerance_vs_bf16_kernel_interpret():
    """Target logits through the e4m3 head Pallas kernel (interpret mode)
    against the draft's (= the image's) bf16 logits of the same rows."""
    import jax.numpy as jnp
    import numpy as np

    from vllm_torchtpu.kernels import fp8_lm_head as kernel

    vocab, hidden = 2048, 256
    g = torch.Generator().manual_seed(7)
    w = (torch.randn(vocab, hidden, generator=g) * 0.02).to(torch.bfloat16)
    head = _Head(w.clone())
    model = _Model(head)
    draft = _Draft(head)
    assert lm_head_e4m3.arm_target_only(model, draft, 1)
    tgt = model.lm_head
    for rows in (8, 24, 40):
        x = _x(rows=rows, hidden=hidden, seed=rows)
        ref = _logits(draft.lm_head, x).float()  # bf16 x bf16, the default head
        out = kernel.fp8_lm_head(
            jnp.asarray(x.float().numpy(), jnp.bfloat16),
            jnp.asarray(tgt.weight.float().numpy()).astype(jnp.float8_e4m3fn),
            jnp.asarray(tgt.weight_scale.numpy()),
            interpret=True,
        )
        out = torch.from_numpy(np.asarray(out, np.float32))
        assert out.shape == ref.shape
        rel = ((out - ref).norm() / ref.norm()).item()
        assert rel < 0.05, rel
        # e4m3 rounding of the weight (3 mantissa bits): a per-logit bound of
        # 2^-4 of the row amax times |x|_1.
        bound = tgt.weight_scale.view(1, -1) * kernel.E4M3_MAX * 2**-4
        bound = bound * x.float().abs().sum(1, keepdim=True) + 0.05
        assert torch.all((out - ref).abs() <= bound)
        top1 = (out.argmax(1) == ref.argmax(1)).float().mean().item()
        assert top1 >= 0.85, top1


def _meta_heads(mode):
    w = torch.empty(1024, 256, dtype=torch.bfloat16, device="meta")
    head = _Head(w)
    model = _Model(head)
    draft = _Draft(head)
    if mode:
        assert lm_head_e4m3.arm_target_only(model, draft, mode)
    return model, draft


def test_dynamo_fullgraph_target_head_same_inputs_across_buckets():
    pytest.importorskip("torch_tpu")
    from tests.utils.placeholder_signature import assert_same_placeholders

    model, _ = _meta_heads(1)
    assert model.lm_head.weight.dtype == torch.float8_e4m3fn
    assert_same_placeholders(
        {"target_fp8": lambda x: _logits(model.lm_head, x)},
        lambda t: (torch.empty(t, 256, dtype=torch.bfloat16, device="meta"),),
        num_tokens=(4, 8, 16, 24, 256, 512),
    )


def test_draft_head_flag_keeps_placeholders(monkeypatch):
    """The draft's logits subgraph is the image default's, flag off or on."""
    pytest.importorskip("torch_tpu")
    import vllm_torchtpu.envs as envs
    from tests.utils.placeholder_signature import assert_flag_keeps_placeholders

    model, draft = _meta_heads(0)
    bf16_head = draft.lm_head

    def make_args(t):
        # The flag-on traces run after arming, as a served load does.
        if envs.TPU_LM_HEAD_TARGET_FP8 and model.lm_head is bf16_head:
            assert lm_head_e4m3.arm_target_only(model, draft, 1)
        return (torch.empty(t, 256, dtype=torch.bfloat16, device="meta"),)

    traces = assert_flag_keeps_placeholders(
        lambda x: _logits(draft.lm_head, x),
        make_args,
        flag="TPU_LM_HEAD_TARGET_FP8",
        monkeypatch=monkeypatch,
        num_tokens=(8, 24, 512),
        values=(0, 1),
    )
    assert model.lm_head is not bf16_head
    assert model.lm_head.weight.dtype == torch.float8_e4m3fn
    assert draft.lm_head is bf16_head and bf16_head.weight.dtype == torch.bfloat16
    assert len(traces) == 6
