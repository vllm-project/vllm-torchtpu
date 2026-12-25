# Copyright 2025 Google LLC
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

import pytest
import torch

from tests.layers.adapter.vision_attention_test_utils import segment_attention
from vllm_torchtpu.layers.adapter import vision_attention
from vllm_torchtpu.layers.adapter.vision_attention import (
    TpuMMEncoderAttention,
    flash_attention_with_padding_mask,
    get_vision_flash_op,
)


def make_attention(num_heads=2, head_size=4, scale=1.0, num_kv_heads=None):
    attn = TpuMMEncoderAttention.__new__(TpuMMEncoderAttention)
    torch.nn.Module.__init__(attn)
    attn.num_heads = num_heads
    attn.num_kv_heads = num_heads if num_kv_heads is None else num_kv_heads
    attn.head_size = head_size
    attn.scale = scale
    return attn


def test_vision_flash_attention_pads_and_builds_segments(monkeypatch):
    calls = {}

    def fake_vision_op(q, k, v, q_seg, kv_seg):
        calls["q"] = q
        calls["k"] = k
        calls["v"] = v
        calls["q_seg"] = q_seg
        calls["kv_seg"] = kv_seg
        return q

    monkeypatch.setattr(TpuMMEncoderAttention, "_vision_op", fake_vision_op)

    attn = make_attention(scale=0.5)
    q = torch.arange(1 * 5 * 2 * 4, dtype=torch.float32).reshape(1, 5, 2, 4)
    k = q + 100
    v = q + 200
    cu_seqlens = torch.tensor([0, 2, 5], dtype=torch.int32)

    out = attn._flash_attention(q, k, v, cu_seqlens)

    assert out.shape == q.shape
    assert calls["q"].shape == (1, 2, 128, 4)
    assert calls["k"].shape == (1, 2, 128, 4)
    assert calls["v"].shape == (1, 2, 128, 4)
    assert calls["q_seg"].shape == (1, 128)
    assert calls["kv_seg"].shape == (1, 128)
    expected = [1, 1, 2, 2, 2] + [3] * (128 - 5)
    assert calls["q_seg"][0].tolist() == expected
    assert calls["kv_seg"][0].tolist() == expected


def test_vision_attention_falls_back_for_cross_attention(monkeypatch):
    def fail_vision_op(*args, **kwargs):
        raise AssertionError("flash path should not handle q_len != kv_len")

    monkeypatch.setattr(TpuMMEncoderAttention, "_vision_op", fail_vision_op)

    attn = make_attention()
    query = torch.zeros(1, 1, 8)
    key = torch.zeros(1, 4, 8)
    value = torch.ones(1, 4, 8)

    called = {}

    def fake_native(query, key, value, cu_seqlens, max_seqlen, sequence_lengths):
        called["args"] = (query, key, value, cu_seqlens, max_seqlen, sequence_lengths)
        return torch.full_like(query, 7.0)

    monkeypatch.setattr(attn, "forward_native", fake_native)

    out = attn.forward_oot(query, key, value)

    assert torch.equal(out, torch.full_like(query, 7.0))
    assert called["args"][0] is query
    assert called["args"][1] is key
    assert called["args"][2] is value


def _reference_attention(q, k, v, valid, scale):
    """Float32 softmax attention in which real tokens attend only to real ones."""
    q, k, v = (x.float() for x in (q, k, v))
    scores = (q * scale) @ k.transpose(-1, -2)
    scores = scores.masked_fill(~valid[:, None, None, :], float("-inf"))
    return torch.softmax(scores, dim=-1) @ v


def test_get_vision_flash_op_builds_one_shared_op(monkeypatch):
    built = []

    class FakeOp:
        def register_fake(self, fn):
            self.fake = fn

    def fake_jax_op(name, fn):
        built.append((name, fn))
        return FakeOp()

    monkeypatch.setattr(vision_attention.pallas, "jax_op", fake_jax_op)
    monkeypatch.setattr(TpuMMEncoderAttention, "_vision_op", None)

    op = get_vision_flash_op()

    assert get_vision_flash_op() is op
    assert TpuMMEncoderAttention._vision_op is op
    assert built == [
        ("pallas::vision_flash_attention", vision_attention._vision_flash_core)
    ]


def test_padding_mask_attention_pads_rows_and_folds_scale():
    calls = {}

    def fake_op(q, k, v, q_seg, kv_seg):
        calls.update(q=q, k=k, v=v, q_seg=q_seg, kv_seg=kv_seg)
        return q

    q, k, v = (torch.randn(2, 3, 5, 4) for _ in range(3))
    valid = torch.tensor([[True] * 5, [True] * 3 + [False] * 2])

    out = flash_attention_with_padding_mask(fake_op, q, k, v, valid, scale=0.5)

    for name in ("q", "k", "v"):
        assert calls[name].shape == (2, 3, 128, 4)
        assert calls[name].is_contiguous()
        assert not calls[name][:, :, 5:].any()
    torch.testing.assert_close(calls["q"][:, :, :5], q * 0.5)
    torch.testing.assert_close(calls["k"][:, :, :5], k)
    torch.testing.assert_close(calls["v"][:, :, :5], v)
    assert calls["q_seg"].dtype == torch.int32
    assert calls["q_seg"][0].tolist() == [1] * 5 + [0] * 123
    assert calls["q_seg"][1].tolist() == [1] * 3 + [0] * 125
    assert torch.equal(calls["kv_seg"], calls["q_seg"])
    assert out.shape == q.shape


def test_padding_mask_attention_skips_pad_on_aligned_rows():
    calls = {}

    def fake_op(q, k, v, q_seg, kv_seg):
        calls.update(q=q, q_seg=q_seg)
        return q

    # A heads-first view of a [batch, seq, heads, head_dim] tensor.
    q = torch.randn(1, 128, 2, 4).transpose(1, 2)
    valid = torch.ones(1, 128, dtype=torch.bool)

    out = flash_attention_with_padding_mask(fake_op, q, q, q, valid, scale=1.0)

    assert calls["q"].shape == (1, 2, 128, 4)
    assert calls["q"].is_contiguous()
    assert calls["q_seg"].tolist() == [[1] * 128]
    torch.testing.assert_close(out, q)


def test_real_tokens_ignore_padding():
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 3, 6, 4) for _ in range(3))
    valid = torch.tensor([[True] * 6, [True] * 4 + [False] * 2])

    out = flash_attention_with_padding_mask(
        segment_attention, q, k, v, valid, scale=0.5
    )

    want = _reference_attention(q, k, v, valid, scale=0.5)
    torch.testing.assert_close(out[0], want[0])
    torch.testing.assert_close(out[1, :, :4], want[1, :, :4])


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    ("shape", "real_lengths"),
    [
        ((2, 4, 300, 72), (300, 250)),
        # 8 rows of 2,520 tokens padded to 2,560, 16 heads of 72.
        ((8, 16, 2520, 72), (2520,) * 7 + (2000,)),
        # The same rows with 12 heads of 64.
        ((8, 12, 2520, 64), (2520,) * 7 + (2000,)),
        # One long row: 10,080 tokens padded to 10,112.
        ((1, 16, 10080, 72), (9600,)),
    ],
)
@torch.inference_mode()
def test_padding_mask_attention_on_tpu_matches_reference(shape, real_lengths):
    batch, num_heads, seq_len, _ = shape
    torch.manual_seed(0)
    q, k, v = (torch.randn(shape, dtype=torch.bfloat16) for _ in range(3))
    valid = torch.arange(seq_len)[None, :] < torch.tensor(real_lengths)[:, None]
    q_tpu, k_tpu, v_tpu = (x.to("tpu") for x in (q, k, v))
    op = get_vision_flash_op()

    out = flash_attention_with_padding_mask(
        op, q_tpu, k_tpu, v_tpu, valid.to("tpu"), scale=1.0
    )
    # Must-fail control: the same op without the padding mask.
    unmasked = flash_attention_with_padding_mask(
        op, q_tpu, k_tpu, v_tpu, torch.ones_like(valid).to("tpu"), scale=1.0
    )
    out, unmasked = out.cpu().float(), unmasked.cpu().float()

    assert out.shape == shape
    for row, length in zip(range(batch), real_lengths, strict=True):
        for head in range(num_heads):
            rows, heads = slice(row, row + 1), slice(head, head + 1)
            want = _reference_attention(
                q[rows, heads], k[rows, heads], v[rows, heads], valid[rows], 1.0
            )[0, 0, :length]
            torch.testing.assert_close(
                out[row, head, :length], want, rtol=2e-2, atol=2e-2
            )
            if length < seq_len:
                # Letting real tokens attend to the padding fails this check.
                assert not torch.allclose(
                    unmasked[row, head, :length], want, rtol=2e-2, atol=2e-2
                )
