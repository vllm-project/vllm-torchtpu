# SPDX-License-Identifier: Apache-2.0
"""Kernel A wiring: its Python-side bookkeeping must trace under Dynamo fullgraph.

A logger call inside the traced decoder forward broke warmup on TPU (Dynamo:
"logging.Logger method not supported"); this guards that class of bug.
"""
import torch

from vllm_torchtpu.models.minimax_m3.experimental import mega_moe


def test_note_use_traces_fullgraph_with_dynamic_size():
    mega_moe._TRACED.clear()

    def f(x):
        mega_moe._note_use(x)
        return x * 2

    g = torch.compile(f, backend="eager", fullgraph=True, dynamic=True)
    for t in (4, 8, 16):
        out = g(torch.ones(t, 8))
        assert out.shape == (t, 8)
    # Nothing was recorded while compiled; an eager call records its size.
    assert not mega_moe._TRACED
    mega_moe._note_use(torch.ones(8, 8))
    assert mega_moe._TRACED == {8}


# The served path first reads the padding buffer after the router's correction
# bias (token_padding slices it in the routing). shape_variants hands a bucket
# between two traces only when their split-subgraph input lists match, and those
# lists follow first use, so the Kernel A trace must not read the buffer before
# the op either: no slice node ahead of the op, the whole buffer is an operand.
# (j-729a23fd: artifact_compile_range_4_4_subgraph_0 refused, the bool (8320,)
# input moved ahead of the norm weight.)
_mega_lib = torch.library.Library("mega_moe_trace_test", "DEF")
_mega_lib.define("op(Tensor x, Tensor r, Tensor[] rest) -> (Tensor, Tensor)")


@torch.library.impl(_mega_lib, "op", "CompositeExplicitAutograd")
def _fake_mega_op(x, r, rest):
    return x.clone(), r.clone()


def _fake_layer(h=16, e=4):
    class Attn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.o_proj = torch.nn.Module()
            self.o_proj.reduce_results = True
            self.w = torch.nn.Parameter(torch.ones(h, h), requires_grad=False)

        def forward(self, positions, x):
            return x @ self.w

    def p(*shape, dtype=torch.float32):
        return torch.nn.Parameter(torch.ones(*shape, dtype=dtype), requires_grad=False)

    layer = torch.nn.Module()
    layer.self_attn = Attn()
    layer.post_attention_layernorm = torch.nn.Module()
    layer.post_attention_layernorm.weight = p(h)
    moe = torch.nn.Module()
    moe.gate = torch.nn.Module()
    moe.gate.weight = p(e, h)
    moe.e_score_correction_bias = p(e)
    moe.shared_experts = torch.nn.Module()
    for name in ("gate_up_proj", "down_proj"):
        lin = torch.nn.Module()
        lin.weight, lin.weight_scale = p(h, h), p(h)
        setattr(moe.shared_experts, name, lin)
    routed = torch.nn.Module()
    for name in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale", "_tpd_w", "_tpd_s"):
        setattr(routed, name, p(2, 2))
    routed._rx_copies_flat = torch.zeros(e, 2, dtype=torch.int32)
    moe.experts = torch.nn.Module()
    moe.experts.routed_experts = routed
    layer.block_sparse_moe = moe
    layer.__dict__[mega_moe.OP_ATTR] = lambda x, r, *rest: torch.ops.mega_moe_trace_test.op(x, r, list(rest))
    return layer


def test_padding_buffer_first_use_is_the_op(monkeypatch):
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
    layer = _fake_layer()
    graphs = []

    def backend(gm, example_inputs):
        graphs.append(gm)
        return gm

    def f(positions, x, residual):
        return mega_moe.forward(layer, positions, x, residual, None)

    g = torch.compile(f, backend=backend, fullgraph=True, dynamic=True)
    for t in (4, 8):
        out, res = g(torch.zeros(t, dtype=torch.int64), torch.ones(t, 16), torch.ones(t, 16))
        assert out.shape == (t, 16) and res.shape == (t, 16)
    (gm,) = graphs
    masks = [n for n in gm.graph.nodes if n.op == "placeholder"
             and getattr(n.meta.get("example_value"), "dtype", None) == torch.bool]
    assert len(masks) == 1, [n.name for n in gm.graph.nodes if n.op == "placeholder"]
    users = list(masks[0].users)
    assert len(users) == 1 and users[0].target is torch.ops.mega_moe_trace_test.op, users
    # The op's operand order puts the buffer right after the correction bias.
    ops = [n for n in gm.graph.nodes if n.target is torch.ops.mega_moe_trace_test.op]
    rest = ops[0].args[2]
    assert rest[8] is masks[0]
    assert layer.self_attn.o_proj.reduce_results is True
