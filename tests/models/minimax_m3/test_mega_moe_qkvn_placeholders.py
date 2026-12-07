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
"""Kernel A's qkvn epilogue (TPU_MINIMAX_M3_MEGA_MOE_OPTS qkvn) keeps the served subgraph inputs.

Two consecutive Kernel A layers: with qkvn the first layer's op also reads the next layer's input-norm weight,
qkv weight and qkv scale, and the next layer's attention starts from that qkv. shape_variants hands buckets between
this trace and the served one only if the placeholder lists match, i.e. the next layer's tensors are read in the
order the served input norm + qkv_proj first read them. Checked at decode buckets 4..48 against a stand-in for the
served two-layer chain, with a misordered-operand negative control, plus the OPTS flag on / off over a model loop
and a CPU Dynamo fullgraph trace of that loop."""

import pytest
import torch

from tests.models.minimax_m3.test_mega_moe_placeholders import H, OP, _fake_layer, _set_mode, padded_step  # noqa: F401
from tests.utils.placeholder_signature import assert_flag_keeps_placeholders, assert_same_placeholders

mega_moe = pytest.importorskip("vllm_torchtpu.models.minimax_m3.mega_moe")


class _Attn(torch.nn.Module):
    """attention.forward's qkv hook: qkv from the input when not given, then this layer's own weight."""

    def __init__(self):
        super().__init__()
        self.o_proj = torch.nn.Module()
        self.o_proj.reduce_results = True
        self.w = torch.nn.Parameter(torch.ones(H, H), requires_grad=False)
        self.qkv_proj = torch.nn.Module()
        self.qkv_proj.weight = torch.nn.Parameter(torch.ones(H, H) * 2, requires_grad=False)
        self.qkv_proj.weight_scale = torch.nn.Parameter(torch.ones(H) * 3, requires_grad=False)

    def forward(self, positions, x, index_reuse=None, project=True, qkv=None):
        if qkv is None:
            qkv = (x @ self.qkv_proj.weight) * self.qkv_proj.weight_scale
        return qkv @ self.w


def _layer():
    layer = _fake_layer()
    layer.self_attn = _Attn()
    layer.input_layernorm = torch.nn.Module()
    layer.input_layernorm.weight = torch.nn.Parameter(torch.ones(H) * 1.5, requires_grad=False)
    return layer


def _served_ka(layer, partial_of, x, residual, mode):
    """The served post-attention block of one layer, each operand's first read a node in the served order (the
    stand-in of test_mega_moe_placeholders._check)."""
    import vllm.distributed

    from vllm_torchtpu.distributed import pallas_all_reduce
    from vllm_torchtpu.layers.adapter import token_padding

    from tests.models.minimax_m3.test_mega_moe_placeholders import _SERVED_TABLE

    moe = layer.block_sparse_moe
    shared, routed = moe.shared_experts, moe.experts.routed_experts
    partial = partial_of(x)
    rank = pallas_all_reduce.armed_rank(vllm.distributed.get_tp_group().ranks)
    first = [residual, rank, layer.post_attention_layernorm.weight, moe.gate.weight, shared.gate_up_proj.weight,
             shared.gate_up_proj.weight_scale, shared.down_proj.weight, shared.down_proj.weight_scale,
             moe.e_score_correction_bias]
    touched = [t * 1 for t in first]
    mask = token_padding._padding_state.get_local_padding_mask(partial.shape[0])
    start = torch.zeros((), dtype=torch.int32, device=partial.device)
    return OP(partial, touched[0], [*touched[1:], mask, getattr(routed, _SERVED_TABLE[mode]), routed.w13_weight,
                                    routed.w2_weight, routed.w13_weight_scale, routed.w2_weight_scale, start,
                                    routed._tpd_w, routed._tpd_s])


def _pair(mode, misorder=False):
    a, b = _layer(), _layer()
    a.__dict__[mega_moe.NEXT_ATTR] = b
    if misorder:  # negative control: the next layer's scale ahead of its weight
        lin = b.self_attn.qkv_proj
        op = a.__dict__[mega_moe.OP_ATTR]
        a.__dict__[mega_moe.OP_ATTR] = lambda *xs: op(*xs[:-2], lin.weight_scale, lin.weight)

    # The residual is derived from x in the graph (one token symbol, as in the model, where both come from the
    # step's embeddings); a separate residual argument would carry its own size symbol in the folded trace.
    def served(positions, x):
        residual = x * 0.5
        out, res = _served_ka(a, lambda h: a.self_attn(positions, h), x, residual, mode)
        r2 = out + res  # the next layer's served input norm, then its qkv_proj inside attention
        normed = r2 * b.input_layernorm.weight
        return _served_ka(b, lambda h: b.self_attn(positions, h), normed, r2, mode)

    def qkvn(positions, x):
        residual = x * 0.5
        qkv, res = mega_moe.forward(a, positions, x, residual, None)
        return mega_moe.forward(b, positions, None, res, None, qkv=qkv)

    return served, qkvn


def _args(t):
    return (torch.zeros(t, dtype=torch.int64), torch.ones(t, H))


def test_qkvn_subgraph_inputs_match_the_served_chain(padded_step, monkeypatch):  # noqa: F811
    _set_mode(monkeypatch, "moves")
    served, qkvn = _pair("moves")
    assert_same_placeholders({"served": served, "qkvn": qkvn}, _args, num_tokens=(4, 8, 24, 40, 48))


def test_qkvn_misordered_next_operands_are_caught(padded_step, monkeypatch):  # noqa: F811
    _set_mode(monkeypatch, "moves")
    served, qkvn = _pair("moves", misorder=True)
    with pytest.raises(AssertionError, match="placeholder lists differ"):
        assert_same_placeholders({"served": served, "qkvn": qkvn}, _args, num_tokens=(8, 24))


def _model_loop(layers):
    """MiniMaxM3Model.forward's decoder loop (the generic branch) over fake layers that run mega_moe.forward."""

    def run(positions, x):
        residual = x * 0.5
        qkv_in = False
        aux = []
        for idx, layer in enumerate(layers):
            if qkv_in:
                x, residual = mega_moe.forward(layer, positions, None, residual, None, qkv=x)
            else:
                if idx:  # the decoder's input norm (stand-in: fused add, then the weight)
                    residual = x + residual
                    x = residual * layer.input_layernorm.weight
                x, residual = mega_moe.forward(layer, positions, x, residual, None)
            qkv_in = mega_moe.folds_next_qkv(layer, x.shape[0])
            aux.append(residual if qkv_in else x + residual)
        return x + residual, aux[-1]

    return run


def test_qkvn_opts_flag_keeps_placeholders(padded_step, monkeypatch):  # noqa: F811
    """The OPTS flag on / off over a three-layer loop (arm-time pairing emulated from the parsed options): the
    subgraph inputs are the same, since qkvn moves reads into the op without reordering them."""
    from vllm_torchtpu import envs

    _set_mode(monkeypatch, "moves")
    monkeypatch.setattr(mega_moe, "MAX_TOKENS", 32)
    layers = [_layer() for _ in range(3)]

    def run(positions, x):
        on = "qkvn" in mega_moe.options()
        for a, b in zip(layers, layers[1:]):
            if on:
                a.__dict__[mega_moe.NEXT_ATTR] = b
            else:
                a.__dict__.pop(mega_moe.NEXT_ATTR, None)
        return _model_loop(layers)(positions, x)

    assert envs.TPU_MINIMAX_M3_MEGA_MOE_OPTS is not None
    assert_flag_keeps_placeholders(run, _args, "TPU_MINIMAX_M3_MEGA_MOE_OPTS", monkeypatch, num_tokens=(4, 8, 24),
                                   values=("gate_bf16+norank+dsc+wdma", "gate_bf16+norank+dsc+wdma+qkvn"))


def test_qkvn_model_loop_dynamo_fullgraph(padded_step, monkeypatch):  # noqa: F811
    """The qkvn loop traces as one graph under Dynamo on CPU, and the folded path really runs (a dropped NEXT_ATTR
    on the middle layer changes the op count)."""
    _set_mode(monkeypatch, "moves")
    monkeypatch.setattr(mega_moe, "MAX_TOKENS", 32)
    layers = [_layer() for _ in range(3)]
    for a, b in zip(layers, layers[1:]):
        a.__dict__[mega_moe.NEXT_ATTR] = b
    run = _model_loop(layers)
    args = _args(8)
    eager = run(*args)
    compiled = torch.compile(run, fullgraph=True, backend="eager")(*args)
    for e, c in zip(eager, compiled):
        torch.testing.assert_close(e, c)
    calls = []

    def count(gm, example_inputs):
        calls.append(sum(1 for n in gm.graph.nodes if n.op == "call_function" and n.target is OP))
        return gm

    torch._dynamo.reset()
    torch.compile(run, fullgraph=True, backend=count)(*args)
    assert calls == [3]
    # The served attention's qkv_proj matmul ran only in the first layer: layers 2 and 3 took the folded qkv.
    folded = [mega_moe.folds_next_qkv(ly, 8) for ly in layers]
    assert folded == [True, True, False]


def test_qkvn_never_arms_dspark_draft_layers():
    """The DSpark draft keeps default numerics: its decoder layers are not MiniMaxM3DecoderLayer (the only class
    mega_moe.arm / _arm_qkvn arm), so neither Kernel A nor qkvn can reach them, and folds_next_qkv is False on any
    unarmed layer whatever the step size."""
    from vllm_torchtpu.models.minimax_m3.dspark import MiniMaxM3DSparkDecoderLayer
    from vllm_torchtpu.models.minimax_m3.model import MiniMaxM3DecoderLayer

    assert not issubclass(MiniMaxM3DSparkDecoderLayer, MiniMaxM3DecoderLayer)
    draft = torch.nn.Module()
    draft.layers = torch.nn.ModuleList([torch.nn.Linear(2, 2) for _ in range(3)])  # stand-ins: not target layers
    assert mega_moe._arm_qkvn(draft, mesh=None, n=8, hier=None) == 0
    for ly in draft.layers:
        assert mega_moe.NEXT_ATTR not in ly.__dict__ and mega_moe.OP_ATTR not in ly.__dict__
        assert not any(mega_moe.folds_next_qkv(ly, t) for t in (4, 8, 32))
