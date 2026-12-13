"""TPU_MINIMAX_M3_MK_PRECAST_SMALL: exact f32 copies of the MKB layers' small bf16 operands, registered at arm."""
import types

import pytest
import torch
from torch import nn

mb = pytest.importorskip("vllm_torchtpu.models.minimax_m3.mkb_backbone")


def _lin(n):
    m = nn.Module()
    m.weight_scale = nn.Parameter(torch.randn(n).to(torch.bfloat16), requires_grad=False)
    return m


def _layer(moe=True):
    ly = nn.Module()
    ly.self_attn = nn.Module()
    ly.self_attn.o_proj, ly.self_attn.qkv_proj = _lin(64), _lin(32)
    if moe:
        ly.block_sparse_moe = nn.Module()
        ly.block_sparse_moe.e_score_correction_bias = nn.Parameter(torch.randn(16).to(torch.bfloat16),
                                                                   requires_grad=False)
        sh = nn.Module()
        sh.gate_up_proj, sh.down_proj = _lin(48), _lin(64)
        ly.block_sparse_moe.shared_experts = sh
    return ly


def test_precast_copies_are_exact_and_read():
    layers = [_layer(False), _layer(), _layer()]
    n = mb.persist_small_f32(layers)
    assert n == 2 + 5 + 5
    assert mb.persist_small_f32(layers) == 0  # idempotent
    for ly in layers:
        for mod, nm in mb._small_f32_targets(ly):
            got = mb._f32(mod, nm)
            assert got.dtype == torch.float32
            assert torch.equal(got, getattr(mod, nm).to(torch.float32))
            assert got is mod._buffers[mb.F32_COPY + nm]  # a buffer: the anchor list (named_buffers) reads it


def test_unarmed_reads_the_original():
    ly = _layer()
    assert mb._f32(ly.self_attn.o_proj, "weight_scale") is ly.self_attn.o_proj.weight_scale
