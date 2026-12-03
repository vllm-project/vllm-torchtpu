# SPDX-License-Identifier: Apache-2.0
"""The sequence-parallel MoE path must trace as one graph.

Qwen4ExpDecoderLayer._sequence_parallel_moe runs inside the compiled SP graph.
A logger call there is a Dynamo graph break, and the served aot_compile of the
SP graph then fails at startup. This test compiles the method with
fullgraph=True under MOE_ADAPTIVE_SKIP_UNROUTED + TPU_MOE_SKIP_PADDED_TOKENS
(the branch that once logged), with the MoE op and the SP collectives stubbed.
"""

import types

import pytest
import torch

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.experimental.adaptive_fused_moe import (
    vllm_adapter as adaptive_moe,
)
from vllm_torchtpu.models.vllm.qwen4_exp import model as qmodel
from vllm_torchtpu.models.vllm.qwen4_exp import sequence_parallel as sp

H, E, T = 16, 4, 8


def _fake_layer():
    routed = types.SimpleNamespace(
        quant_method=types.SimpleNamespace(_adaptive_fused_moe_op_sp=object()),
        w13_weight=torch.zeros(E, 2 * H, H),
        w2_weight=torch.zeros(E, H, H),
        w13_weight_scale_inv=torch.ones(E),
        w2_weight_scale_inv=torch.ones(E),
    )
    gate = torch.nn.Linear(H, E, bias=False)
    mlp = types.SimpleNamespace(
        experts=types.SimpleNamespace(routed_experts=routed),
        shared_expert=torch.nn.Identity(),
        replicate_shared_expert=False,
        shared_expert_local=torch.nn.Identity(),
        gate=lambda x: (gate(x), None),
    )
    return types.SimpleNamespace(mlp=mlp)


@pytest.mark.parametrize("skip_unrouted", [False, True])
def test_sp_moe_traces_fullgraph(monkeypatch, skip_unrouted):
    monkeypatch.setattr(envs, "QWEN4_EXP_PREFILL_SP_MOE", True, raising=False)
    monkeypatch.setattr(
        envs, "MOE_ADAPTIVE_SKIP_UNROUTED", skip_unrouted, raising=False
    )
    monkeypatch.setattr(envs, "TPU_MOE_SKIP_PADDED_TOKENS", True, raising=False)
    monkeypatch.setattr(
        adaptive_moe, "runtime_channel_scales", lambda routed, a, b: (a, b)
    )

    def run(method, block, w1, w2, s1, s2, logits, attr):
        # Depends on the (possibly NaN-masked) logits so the mask is traced.
        return block * torch.nan_to_num(logits).sum(-1, keepdim=True)

    monkeypatch.setattr(adaptive_moe, "run_adaptive_fused_moe", run)
    monkeypatch.setattr(sp, "gather", lambda x, n: x, raising=False)
    monkeypatch.setattr(sp, "reduce", lambda x, scatter: x, raising=False)
    monkeypatch.setattr(sp, "shard", lambda x: x, raising=False)

    layer = _fake_layer()
    fn = qmodel.Qwen4ExpDecoderLayer._sequence_parallel_moe

    def body(block, valid):
        return fn(layer, block, T, valid)

    block = torch.randn(T, H)
    valid = torch.arange(T) < T - 2
    torch._dynamo.reset()
    compiled = torch.compile(body, backend="eager", fullgraph=True)
    out = compiled(block, valid)
    torch.testing.assert_close(out, body(block, valid))
