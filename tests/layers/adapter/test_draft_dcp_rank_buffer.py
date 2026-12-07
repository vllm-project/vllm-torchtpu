# SPDX-License-Identifier: Apache-2.0
"""Sharded draft layers share one draft_dcp_rank buffer (one rank input per
compiled draft step), and a buffer holding another rank is refused."""

from types import SimpleNamespace

import pytest
import torch

from vllm_torchtpu.layers.adapter import attention as attn_mod


def _impl():
    return SimpleNamespace(
        sliding_window=128,
        kv_cache_quantized_dtype=None,
        scale=1.0,
        use_causal_mask=True,
    )


def _layer():
    layer = torch.nn.Module()
    layer._k_scale = torch.ones(())
    return layer


@pytest.fixture(autouse=True)
def _stub_ops(monkeypatch):
    monkeypatch.setattr(attn_mod, "get_dcp_kv_head_group", lambda n: ("group", n))
    monkeypatch.setattr(
        attn_mod._cp_draft_attention, "build_ops", lambda **kw: ("ops", kw["dcp"])
    )


def _enable(impl, layer, rank, rank_buffer=None):
    attn_mod.PallasAttentionBackendImpl.enable_sharded_draft_dcp(
        impl,
        layer,
        dcp=2,
        dcp_rank=rank,
        kv_head_replicas=2,
        max_query_len=8,
        uniform_blocks=True,
        rank_buffer=rank_buffer,
    )


@pytest.mark.parametrize("rank", [0, 1])
def test_layers_share_first_rank_buffer(rank):
    layers = [_layer() for _ in range(5)]
    buf = None
    for layer in layers:
        _enable(_impl(), layer, rank, buf)
        buf = layer.draft_dcp_rank
    first = layers[0].draft_dcp_rank
    assert first.dtype == torch.int32 and first.tolist() == [rank]
    assert all(layer.draft_dcp_rank is first for layer in layers)
    # Non-persistent: not in the state dict, so checkpoints are unchanged.
    assert "draft_dcp_rank" not in layers[1].state_dict()


def test_no_buffer_builds_own():
    a, b = _layer(), _layer()
    _enable(_impl(), a, 1)
    _enable(_impl(), b, 1)
    assert a.draft_dcp_rank is not b.draft_dcp_rank
    assert a.draft_dcp_rank.tolist() == b.draft_dcp_rank.tolist() == [1]


def test_mismatched_rank_buffer_raises():
    a, b = _layer(), _layer()
    _enable(_impl(), a, 0)
    with pytest.raises(ValueError, match="not 1"):
        _enable(_impl(), b, 1, a.draft_dcp_rank)
