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
"""CPU tests for MiniMax-M2's TPU QK norm and its patch."""

from types import SimpleNamespace

import pytest
import torch
from vllm.model_executor.layers.minimax_rms_norm import rms_norm_tp

from vllm_torchtpu.models.minimax_m2 import patch, qk_norm

HEAD_DIM, Q_HEADS, KV_HEADS, EPS = 8, 12, 4, 1e-6


def _norm(weight, tp_world):
    return SimpleNamespace(weight=weight, tp_world=tp_world, variance_epsilon=EPS)


def _reference(q, k, q_w, k_w):
    """The checkpoint's semantics in float64: one RMSNorm over all heads."""

    def rms(x, w):
        x = x.double()
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w.double()

    return rms(q, q_w), rms(k, k_w)


@pytest.fixture
def inputs():
    gen = torch.Generator().manual_seed(0)
    tokens = 5
    q = torch.randn(tokens, Q_HEADS * HEAD_DIM, generator=gen) * 3
    k = torch.randn(tokens, KV_HEADS * HEAD_DIM, generator=gen)
    v = torch.randn(tokens, KV_HEADS * HEAD_DIM, generator=gen)
    q_w = torch.rand(Q_HEADS * HEAD_DIM, generator=gen) + 0.5
    k_w = torch.rand(KV_HEADS * HEAD_DIM, generator=gen) + 0.5
    return q, k, v, q_w, k_w


def test_forward_qkv_single_rank_matches_reference(inputs):
    q, k, v, q_w, k_w = inputs
    qkv = torch.cat([q, k, v], dim=-1)
    out_q, out_k, out_v = qk_norm.forward_qkv(
        _norm(q_w, 1), _norm(k_w, 1), qkv, q.shape[-1], k.shape[-1]
    )
    ref_q, ref_k = _reference(q, k, q_w, k_w)
    torch.testing.assert_close(out_q.double(), ref_q, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(out_k.double(), ref_k, rtol=1e-5, atol=1e-5)
    assert torch.equal(out_v, v)


@pytest.mark.parametrize("tp_world", [2, 4])
def test_forward_qkv_tensor_parallel_matches_reference(inputs, monkeypatch, tp_world):
    """Each rank's shard, with the all-reduce summing every rank's local means."""
    q, k, v, q_w, k_w = inputs
    shards = [
        [t.chunk(tp_world, dim=-1)[rank] for t in (q, k, v, q_w, k_w)]
        for rank in range(tp_world)
    ]

    def run(rank, all_reduce):
        rq, rk, rv, rq_w, rk_w = shards[rank]
        monkeypatch.setattr(qk_norm, "tensor_model_parallel_all_reduce", all_reduce)
        return qk_norm.forward_qkv(
            _norm(rq_w, tp_world),
            _norm(rk_w, tp_world),
            torch.cat([rq, rk, rv], dim=-1),
            rq.shape[-1],
            rk.shape[-1],
        )

    local = []
    for rank in range(tp_world):
        run(rank, lambda x: local.append(x) or x)
    total = torch.stack(local).sum(0)
    outs = [run(rank, lambda x: total) for rank in range(tp_world)]

    ref_q, ref_k = _reference(q, k, q_w, k_w)
    out_q = torch.cat([o[0] for o in outs], dim=-1)
    out_k = torch.cat([o[1] for o in outs], dim=-1)
    torch.testing.assert_close(out_q.double(), ref_q, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(out_k.double(), ref_k, rtol=1e-5, atol=1e-5)


def test_forward_qkv_keeps_activation_dtype(inputs):
    q, k, v, q_w, k_w = inputs
    qkv = torch.cat([q, k, v], dim=-1).bfloat16()
    out_q, out_k, _ = qk_norm.forward_qkv(
        _norm(q_w.bfloat16(), 1),
        _norm(k_w.bfloat16(), 1),
        qkv,
        q.shape[-1],
        k.shape[-1],
    )
    assert out_q.dtype == out_k.dtype == torch.bfloat16


def test_patch_installs_only_for_minimax_m2(monkeypatch):
    upstream = rms_norm_tp.MiniMaxText01RMSNormTP.__dict__["forward_qkv"]
    monkeypatch.setattr(rms_norm_tp.MiniMaxText01RMSNormTP, "forward_qkv", upstream)

    assert patch.maybe_patch_minimax_m2(None) is False
    other = SimpleNamespace(architecture="Qwen3MoeForCausalLM")
    assert patch.maybe_patch_minimax_m2(other) is False
    assert rms_norm_tp.MiniMaxText01RMSNormTP.__dict__["forward_qkv"] is upstream

    minimax = SimpleNamespace(architecture="MiniMaxM2ForCausalLM")
    assert patch.maybe_patch_minimax_m2(minimax) is None
    assert rms_norm_tp.MiniMaxText01RMSNormTP.forward_qkv is qk_norm.forward_qkv


def test_register_adds_the_patch_once(monkeypatch):
    from vllm_torchtpu import patch_registry
    from vllm_torchtpu.models import minimax_m2

    monkeypatch.setattr(patch_registry, "PATCHES", patch_registry.PATCHES)
    minimax_m2.register()
    minimax_m2.register()

    entries = [
        p for p in patch_registry.PATCHES if p.target == minimax_m2._PATCH_TARGET
    ]
    assert len(entries) == 1
    assert entries[0].stages == ("platform_activation", "model_load")
    assert entries[0].model_config is True
