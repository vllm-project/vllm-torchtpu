# SPDX-License-Identifier: Apache-2.0
"""TPU_MINIMAX_M3_MK_BACKBONE_MODE=attn over a model with dense decoder layers (no block_sparse_moe; MiniMax-M3's
first layers) and MoE layers: every site's operands resolve from its attention module alone (c32 arm j-5baf9606:
AttributeError 'MiniMaxM3DecoderLayer' object has no attribute 'block_sparse_moe' at the first MKB trace)."""

import types

import pytest
import torch

pytest.importorskip("jax")

from vllm_torchtpu.kernels.experimental.mkb import layer as ly  # noqa: E402
from vllm_torchtpu.models.minimax_m3 import mkb_backbone as mb  # noqa: E402
from vllm_torchtpu.models.minimax_m3 import norm_hoist  # noqa: E402


def _attn(i):
    a = torch.nn.Module()
    for nm in ("kv_cache", "index_cache", "scale_cache"):
        c = torch.nn.Module()
        c.kv_cache = torch.full((2,), float(i))
        setattr(a, nm, c)
    a.o_proj = torch.nn.Module()
    a.o_proj.weight = torch.nn.Parameter(torch.zeros(4, 4), requires_grad=False)
    a.o_proj.weight_scale = torch.nn.Parameter(torch.ones(4), requires_grad=False)
    setattr(a, norm_hoist.QK_TABLE, torch.full((3,), float(i)))
    return a


def _layer(i, dense):
    m = torch.nn.Module()
    m.self_attn = _attn(i)
    m.input_layernorm, m.post_attention_layernorm = torch.nn.Module(), torch.nn.Module()
    if dense:
        m.mlp = torch.nn.Module()  # a dense layer: no block_sparse_moe
    else:
        m.block_sparse_moe = torch.nn.Module()
    return m


@pytest.mark.parametrize("restacked", [False, True])
def test_attn_sites_over_dense_and_moe_layers(monkeypatch, restacked):
    layers = [_layer(i, dense=i < 3) for i in range(6)]
    monkeypatch.setattr(mb, "_restacked", lambda: restacked)
    plan = types.SimpleNamespace(mode="attn", norm_keys={})
    for i, layer in enumerate(layers):
        s = mb.LayerSite(i, layer, "attn", 0, i, layer, ())
        per, stk = mb._site_operands(plan, s, 0)
        assert set(per) == set(ly.ATTN_PER_LAYER) and not stk
        assert per["kv"] is layer.self_attn.kv_cache.kv_cache
        assert per["qk_tab"] is getattr(layer.self_attn, norm_hoist.QK_TABLE)
        assert per["o_w"] is layer.self_attn.o_proj.weight
