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
"""Tests for AttentionType.ENCODER_ONLY in PallasAttentionBackendImpl."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import jax.numpy as jnp
import pytest
import torch
from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
from vllm.v1.attention.backend import AttentionType

from vllm_torchtpu.kernels.flash_attention import kernel as flash_kernel
from vllm_torchtpu.kernels.flash_attention.kernel import BlockSizes, SegmentIds
from vllm_torchtpu.layers.adapter.attention import (
    PallasAttentionBackend,
    PallasAttentionBackendImpl,
)


def _make_impl(**overrides) -> PallasAttentionBackendImpl:
    kwargs = dict(
        num_heads=4,
        head_size=256,
        scale=1.0,
        num_kv_heads=2,
        alibi_slopes=None,
        sliding_window=513,
        kv_cache_dtype="bfloat16",
        attn_type=AttentionType.ENCODER_ONLY,
    )
    kwargs.update(overrides)
    vllm_config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    with set_current_vllm_config(vllm_config):
        return PallasAttentionBackendImpl(**kwargs)


def _naive_encoder_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_size: int,
    scale: float,
    query_start_loc: torch.Tensor,
    sliding_window: int | None,
) -> torch.Tensor:
    seq_len = q.shape[0]
    q3 = q.reshape(seq_len, num_heads, head_size).transpose(0, 1).float()
    k3 = k.reshape(seq_len, num_kv_heads, head_size).transpose(0, 1).float()
    v3 = v.reshape(seq_len, num_kv_heads, head_size).transpose(0, 1).float()
    rep = num_heads // num_kv_heads
    k3 = k3.repeat_interleave(rep, dim=0)
    v3 = v3.repeat_interleave(rep, dim=0)
    scores = torch.matmul(q3, k3.transpose(-2, -1)) * scale
    pos = torch.arange(seq_len, device=q.device)
    seg = (pos[None, :] >= query_start_loc[:, None]).sum(dim=0)
    mask = seg[:, None] == seg[None, :]
    if sliding_window is not None:
        mask &= (pos[:, None] - pos[None, :]).abs() < sliding_window
    scores = scores.masked_fill(~mask.unsqueeze(0), float("-inf"))
    out = torch.matmul(torch.softmax(scores, dim=-1), v3).transpose(0, 1)
    return out.reshape(seq_len, num_heads * head_size).to(q.dtype)


def test_supports_attn_type_and_init_validation():
    assert PallasAttentionBackend.supports_attn_type(AttentionType.DECODER)
    assert PallasAttentionBackend.supports_attn_type(AttentionType.ENCODER_ONLY)
    assert not PallasAttentionBackend.supports_attn_type(AttentionType.ENCODER)
    assert not PallasAttentionBackend.supports_attn_type(AttentionType.ENCODER_DECODER)

    for unsupported in (AttentionType.ENCODER, AttentionType.ENCODER_DECODER):
        with pytest.raises(NotImplementedError):
            _make_impl(attn_type=unsupported)

    with pytest.raises(NotImplementedError, match="Attention sinks"):
        _make_impl(sinks=torch.zeros(4))

    with pytest.raises(NotImplementedError, match="Logit soft cap"):
        _make_impl(logits_soft_cap=30.0)

    with pytest.raises(NotImplementedError, match="head_size=192"):
        _make_impl(head_size=192)

    # Dummy run (determine_available_memory) passes attn_metadata=None.
    impl = _make_impl()
    dummy = torch.zeros(4, 4 * 256)
    assert (
        impl.forward(MagicMock(), dummy, dummy, dummy, torch.empty(0), None).shape
        == dummy.shape
    )


@pytest.mark.parametrize(
    "seq_len,head_dim,sliding_window,vmem_mib,expected",
    [
        # 64 MiB+ VMEM: 8K stays tiled (double-buffered single-step exceeds budget).
        (8192, 256, 513, 64, BlockSizes(1024, 512, 256, 1)),
        (8192, 512, None, 64, BlockSizes(1024, 1024, 512, 1)),
        # Guarded single-step promotion when window covers full sequence and fits 2x.
        (2048, 512, None, 64, BlockSizes(1024, 2048, 2048, 1)),
        (512, 256, 513, 64, BlockSizes(512, 512, 512, 1)),
        # Smaller VMEM (<64 MiB) falls back to flash_attention defaults.
        (8192, 512, None, 32, None),
    ],
)
def test_select_encoder_block_sizes(
    monkeypatch, seq_len, head_dim, sliding_window, vmem_mib, expected
):
    vmem_cap = vmem_mib * 1024 * 1024
    monkeypatch.setattr(
        flash_kernel.pltpu,
        "get_tpu_info",
        lambda: SimpleNamespace(
            num_lanes=128, num_sublanes=8, vmem_capacity_bytes=vmem_cap
        ),
    )
    seg_ids = SegmentIds(q=None, kv=None)
    assert (
        PallasAttentionBackendImpl._select_encoder_block_sizes(
            seq_len,
            head_dim,
            jnp.bfloat16,
            jnp.bfloat16,
            sliding_window,
            vmem_cap,
            int(vmem_cap * 0.85),
            segment_ids=seg_ids,
        )
        == expected
    )


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "seq_len,num_kv_heads,head_size,sliding_window",
    [
        # Non-128-aligned packed sequence with symmetric SWA + GQA.
        (300, 2, 256, 129),
        # Non-128-aligned packed sequence with full attention + MQA.
        (300, 1, 512, None),
    ],
)
def test_encoder_only_forward_tpu(seq_len, num_kv_heads, head_size, sliding_window):
    """PallasAttentionBackendImpl.forward matches reference on TPU for ENCODER_ONLY."""
    torch.manual_seed(0)
    device = torch.device("tpu")
    impl = _make_impl(
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        sliding_window=sliding_window,
    )
    impl.initialize_kernel(MagicMock())

    q = (torch.randn(seq_len, 4 * head_size) * 0.2).to(device, dtype=torch.bfloat16)
    k = (torch.randn(seq_len, num_kv_heads * head_size) * 0.2).to(
        device, dtype=torch.bfloat16
    )
    v = (torch.randn(seq_len, num_kv_heads * head_size) * 0.2).to(
        device, dtype=torch.bfloat16
    )
    cu = torch.tensor([0, 170, seq_len], dtype=torch.int32, device=device)
    meta = SimpleNamespace(query_start_loc=cu)
    out_buf = torch.empty_like(q)

    ret = impl.forward(MagicMock(), q, k, v, torch.empty(0), meta, output=out_buf)
    assert ret is out_buf
    expected = _naive_encoder_attn(
        q.cpu(),
        k.cpu(),
        v.cpu(),
        num_heads=4,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        scale=1.0,
        query_start_loc=cu.cpu(),
        sliding_window=sliding_window,
    )
    torch.testing.assert_close(
        out_buf.cpu().float(), expected.float(), atol=2e-2, rtol=2e-2
    )
