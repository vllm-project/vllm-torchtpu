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
"""Kernel A (mega_moe) gives the decoder subgraph the served path's inputs.

shape_variants hands a compile range between the served trace and the Kernel A
trace only when the split subgraph's input lists match, and those follow first
use. j-729a23fd failed warmup on artifact_compile_range_4_4_subgraph_0: the
Kernel A trace sliced the padding mask ahead of the op, so the bool buffer's
first use moved ahead of the post-attention norm weight. This checks the
Kernel A forward against a stand-in for the served path that reads the same
operands in the served order (the mask, sliced, right after the router's
correction bias), at two decode buckets, with
tests/utils/placeholder_signature.py. It fails on the pre-fix forward
(9b1d8e71b8) and passes on the fix (6895c8c86b).
"""

import pytest
import torch

from tests.utils.placeholder_signature import assert_same_placeholders

mega_moe = pytest.importorskip("vllm_torchtpu.models.minimax_m3.mega_moe")

H, E = 16, 4

_lib = torch.library.Library("mega_moe_placeholder_test", "DEF")
_lib.define("op(Tensor x, Tensor r, Tensor[] rest) -> (Tensor, Tensor)")


@torch.library.impl(_lib, "op", "CompositeExplicitAutograd")
def _fake_mega_op(x, r, rest):
    return x.clone(), r.clone()


OP = torch.ops.mega_moe_placeholder_test.op


def _fake_layer():
    """The parts of a MiniMax-M3 decoder layer that mega_moe.forward reads."""

    class Attn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.o_proj = torch.nn.Module()
            self.o_proj.reduce_results = True
            self.w = torch.nn.Parameter(torch.ones(H, H), requires_grad=False)

        def forward(self, positions, x):
            return x @ self.w

    def p(*shape, dtype=torch.float32):
        return torch.nn.Parameter(torch.ones(*shape, dtype=dtype), requires_grad=False)

    layer = torch.nn.Module()
    layer.self_attn = Attn()
    layer.post_attention_layernorm = torch.nn.Module()
    layer.post_attention_layernorm.weight = p(H)
    moe = torch.nn.Module()
    moe.gate = torch.nn.Module()
    moe.gate.weight = p(E, H)
    moe.e_score_correction_bias = p(E)
    moe.shared_experts = torch.nn.Module()
    for name in ("gate_up_proj", "down_proj"):
        lin = torch.nn.Module()
        lin.weight, lin.weight_scale = p(H, H), p(H)
        setattr(moe.shared_experts, name, lin)
    routed = torch.nn.Module()
    for name in (
        "w13_weight",
        "w2_weight",
        "w13_weight_scale",
        "w2_weight_scale",
        "_tpd_w",
        "_tpd_s",
    ):
        setattr(routed, name, p(2, 2))
    routed._rx_copies_flat = torch.zeros(E, 2, dtype=torch.int32)
    moe.experts = torch.nn.Module()
    moe.experts.routed_experts = routed
    layer.block_sparse_moe = moe
    layer.__dict__[mega_moe.OP_ATTR] = lambda x, r, *rest: OP(x, r, list(rest))
    return layer


@pytest.fixture
def padded_step(monkeypatch):
    import vllm.distributed

    from vllm_torchtpu import envs
    from vllm_torchtpu.distributed import pallas_all_reduce
    from vllm_torchtpu.layers.adapter import token_padding

    rank = torch.zeros(1, 1, dtype=torch.int32)
    group = torch.nn.Module()
    group.ranks = [0]
    monkeypatch.setattr(vllm.distributed, "get_tp_group", lambda: group)
    monkeypatch.setattr(pallas_all_reduce, "armed_rank", lambda ranks: rank)
    monkeypatch.setattr(envs, "TPU_MOE_NVFP4_SKIP_PADDED", True, raising=False)
    monkeypatch.setattr(envs, "TPU_MOE_SKIP_PADDED_TOKENS", True, raising=False)
    state = token_padding.TokenPaddingState.create(64, "cpu")
    monkeypatch.setattr(token_padding, "_padding_state", state)
    return token_padding


def test_kernel_a_subgraph_inputs_match_the_served_path(padded_step):
    import vllm.distributed

    from vllm_torchtpu.distributed import pallas_all_reduce

    token_padding = padded_step
    layer = _fake_layer()
    moe = layer.block_sparse_moe
    shared, routed = moe.shared_experts, moe.experts.routed_experts

    def served(positions, x, residual):
        # The stock decoder: attention, then the norm, the router (gate
        # weight, correction bias), then token_padding slices the mask, then
        # the experts. Each operand's first read is a node, in that order.
        partial = layer.self_attn(positions, x)
        rank = pallas_all_reduce.armed_rank(vllm.distributed.get_tp_group().ranks)
        first_reads = [
            residual,
            rank,
            layer.post_attention_layernorm.weight,
            moe.gate.weight,
            shared.gate_up_proj.weight,
            shared.gate_up_proj.weight_scale,
            shared.down_proj.weight,
            shared.down_proj.weight_scale,
            moe.e_score_correction_bias,
        ]
        touched = [t * 1 for t in first_reads]
        mask = token_padding._padding_state.get_local_padding_mask(partial.shape[0])
        start = torch.zeros((), dtype=torch.int32, device=partial.device)
        out, res = OP(
            partial,
            touched[0],
            [
                *touched[1:],
                mask,
                routed._rx_copies_flat,
                routed.w13_weight,
                routed.w2_weight,
                routed.w13_weight_scale,
                routed.w2_weight_scale,
                start,
                routed._tpd_w,
                routed._tpd_s,
            ],
        )
        return out, res

    def kernel_a(positions, x, residual):
        return mega_moe.forward(layer, positions, x, residual, None)

    def make_args(t):
        return (torch.zeros(t, dtype=torch.int64), torch.ones(t, H), torch.ones(t, H))

    assert_same_placeholders(
        {"served": served, "kernel_a": kernel_a}, make_args, num_tokens=(4, 8)
    )
    assert layer.self_attn.o_proj.reduce_results is True
