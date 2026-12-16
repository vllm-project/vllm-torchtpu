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
"""TPU_MINIMAX_M3_MK_BACKBONE load-time restack (layers/adapter/mkb_layout.py)
on CPU: rows equal the originals bit for bit, the originals are gone from
their modules, every layer's operand comes from one stack, and the layer
operand is a slice of one table."""

import pytest
import torch

from vllm_torchtpu.layers.adapter import mkb_layout


@pytest.fixture(autouse=True)
def _reset():
    mkb_layout.reset()
    yield
    mkb_layout.reset()


class _Routed(torch.nn.Module):
    def __init__(self, seed: int, e: int = 3, h: int = 8, n: int = 6):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.w13_weight = torch.nn.Parameter(
            torch.randint(0, 255, (e, h, 2 * n), generator=g, dtype=torch.uint8), requires_grad=False)
        self.w2_weight = torch.nn.Parameter(
            torch.randint(0, 255, (e, n, h), generator=g, dtype=torch.uint8), requires_grad=False)
        self.w13_weight_scale = torch.nn.Parameter(torch.randn(e, 2, 1, 2 * n, generator=g), requires_grad=False)
        self.w2_weight_scale = torch.nn.Parameter(torch.randn(e, 1, 1, h, generator=g), requires_grad=False)


def test_restack_rows_bitwise_and_originals_freed():
    layers = [_Routed(i) for i in range(5)]
    want = [{a: getattr(m, a).detach().clone() for a in mkb_layout.EP_ATTRS} for m in layers]
    mkb_layout.restack_ep(layers)
    for g, a in zip(mkb_layout.EP_GROUPS, mkb_layout.EP_ATTRS):
        s = mkb_layout.stack(g)
        assert s.shape == (5,) + tuple(want[0][a].shape)
        for r, m in enumerate(layers):
            assert torch.equal(s[r], want[r][a])
            assert not hasattr(m, a), f"{a} still held by layer {r}"
            assert a not in dict(m.named_parameters())
            assert mkb_layout.row(m, g) == r
    assert mkb_layout.ep_row(layers[3]) == 3
    # Every layer reads the same stack objects.
    ops = [mkb_layout.ep_operands(m) for m in layers]
    assert all(o[i] is ops[0][i] for o in ops for i in range(4))
    st = mkb_layout.stats()["groups"]
    assert set(st) == set(mkb_layout.EP_GROUPS)
    assert st["ep_w13"]["bytes"] == 5 * want[0]["w13_weight"].numel()


def test_unstacked_operands_are_the_layer_tensors():
    m = _Routed(0)
    assert mkb_layout.ep_row(m) is None
    ops = mkb_layout.ep_operands(m)
    assert all(o is getattr(m, a) for o, a in zip(ops, mkb_layout.EP_ATTRS))


def test_layer_operand_is_the_row_made_at_the_call_site():
    layers = [_Routed(i) for i in range(4)]
    mkb_layout.restack_ep(layers)
    for r, m in enumerate(layers):
        t = mkb_layout.layer_operand(m)
        assert t.shape == (1,) and t.dtype == torch.int32 and int(t.item()) == r
        assert not m._buffers, "no per-layer graph input for the row"


def test_restack_uses_put_once_per_layer_and_frees_in_order():
    layers = [_Routed(i) for i in range(3)]
    seen = []

    def put(stack, piece, r):
        # The previous layers' originals are already gone when row r is copied.
        assert all(not hasattr(m, "w13_weight") for m in layers[:r])
        assert all(hasattr(m, "w13_weight") for m in layers[r:])
        seen.append(r)
        stack[r].copy_(piece)
        return stack

    mkb_layout.restack("ep_w13", [(m, "w13_weight") for m in layers], put=put)
    assert seen == [0, 1, 2]


def test_restack_rejects_mismatch_dtype_and_twice():
    a, b = _Routed(0), _Routed(1, n=7)
    with pytest.raises(ValueError, match="first is"):
        mkb_layout.restack("ep_w13", [(a, "w13_weight"), (b, "w13_weight")])
    assert hasattr(a, "w13_weight"), "a refused restack must not free anything"
    with pytest.raises(ValueError, match="stack wants"):
        mkb_layout.restack("ep_w13s", [(a, "w13_weight_scale")], dtype=torch.bfloat16)
    mkb_layout.restack("ep_w13", [(a, "w13_weight")])
    with pytest.raises(AssertionError, match="twice"):
        mkb_layout.restack("ep_w13", [(_Routed(2), "w13_weight")])


def _with_tpd(m, seed):
    g = torch.Generator().manual_seed(100 + seed)
    m.register_buffer("_tpd_w", torch.randint(0, 255, (4, 6, 8), generator=g, dtype=torch.uint8), persistent=False)
    m.register_buffer("_tpd_s", torch.randn(4, 2, 8, generator=g), persistent=False)
    return m


def test_restack_ka_keeps_tp_dense_active_and_rows_shared():
    from vllm_torchtpu.layers.adapter import moe_tp_dense

    layers = [_Routed(i) for i in range(4)]
    for i in range(2):
        _with_tpd(layers[i], i)
    want = [(m._tpd_w.clone(), m._tpd_s.clone()) for m in layers[:2]]
    mkb_layout.restack_ep(layers)
    mkb_layout.restack_ka(layers[:2])
    for r, m in enumerate(layers[:2]):
        assert not hasattr(m, "_tpd_w") and not hasattr(m, "_tpd_s")
        assert moe_tp_dense.active(m), "a restacked Kernel A layer must stay on the TP-dense path"
        assert mkb_layout.ka_row(m) == mkb_layout.ep_row(m) == r
        w, s = moe_tp_dense.operands(m)
        assert w is mkb_layout.stack("ka_tw") and s is mkb_layout.stack("ka_ts")
        assert torch.equal(w[r], want[r][0]) and torch.equal(s[r], want[r][1])
    assert not moe_tp_dense.active(layers[2])


def test_restack_ka_rows_must_match_ep_rows():
    layers = [_Routed(i) for i in range(3)]
    _with_tpd(layers[1], 0)
    mkb_layout.restack_ep(layers)
    with pytest.raises(RuntimeError, match="row"):
        mkb_layout.restack_ka([layers[1]])


def test_copy_ep_keeps_originals_and_records_offset():
    layers = []
    for i in range(3):
        ly = torch.nn.Module()
        moe = torch.nn.Module()
        moe.gate = torch.nn.Module()
        moe.gate.weight = torch.nn.Parameter(torch.randn(4, 8), requires_grad=False)
        moe.e_score_correction_bias = torch.nn.Parameter(torch.randn(4), requires_grad=False)
        moe.experts = torch.nn.Module()
        moe.experts.routed_experts = _Routed(i)
        moe.experts.routed_experts.register_buffer("_rx_moves", torch.arange(3, dtype=torch.int32) + i,
                                                   persistent=False)
        ly.block_sparse_moe = moe
        layers.append(ly)
    mkb_layout.copy_ep(layers, moe_offset=5)
    for r, ly in enumerate(layers):
        moe = ly.block_sparse_moe
        assert torch.equal(mkb_layout.stack("ep_gate")[r], moe.gate.weight)
        assert torch.equal(mkb_layout.stack("ep_bias")[r], moe.e_score_correction_bias)
        assert torch.equal(mkb_layout.stack("ep_rx_moves")[r], moe.experts.routed_experts._rx_moves)
        assert mkb_layout.row(moe.gate, "ep_gate") is None, "a copy assigns no row (the original stays)"
    st = mkb_layout.stats()
    assert st["ep_moe_offset"] == 5 and st["ep_layers"] == 3
    assert all(st["groups"][g]["copy"] for g in mkb_layout.EP_COPY_GROUPS)


class _Lin(torch.nn.Module):
    def __init__(self, seed):
        super().__init__()
        g = torch.Generator().manual_seed(200 + seed)
        self.weight = torch.nn.Parameter(torch.randn(8, 4, generator=g), requires_grad=False)
        self.weight_scale = torch.nn.Parameter(torch.rand(4, generator=g) + 0.5, requires_grad=False)

    def forward(self, x):
        return (x @ self.weight) * self.weight_scale


def test_restack_linears_views_keep_readers_and_cut_graph_inputs():
    lins = [_Lin(i) for i in range(5)]
    x = torch.randn(3, 8)
    want = [m(x) for m in lins]
    w0 = [m.weight.clone() for m in lins]
    mkb_layout.restack_linears("oproj", lins)
    for r, m in enumerate(lins):
        assert isinstance(m, _Lin) and type(m).__name__ == "_Lin"
        assert "weight" not in m._parameters and "weight_scale" not in m._parameters
        assert torch.equal(m.weight, w0[r])
        assert m.weight.untyped_storage().data_ptr() == mkb_layout.stack("oproj_w").untyped_storage().data_ptr()
        assert torch.equal(m(x), want[r])
    nph = {}

    def backend(gm, ex):
        nph["n"] = sum(1 for n in gm.graph.nodes if n.op == "placeholder")
        return gm.forward

    def chain(x):
        for m in lins:
            x = torch.cat([m(x), x[:, 4:]], dim=1)
        return x

    torch._dynamo.reset()
    got = torch.compile(chain, backend=backend, fullgraph=True)(x)
    assert torch.equal(got, chain(x))
    assert nph["n"] == 3, f"x + two stacks expected, got {nph['n']} graph inputs"
    torch._dynamo.reset()


def test_shared_operands_are_the_whole_stacks():
    gus, dns = [_Lin(i) for i in range(3)], [_Lin(10 + i) for i in range(3)]
    assert mkb_layout.shared_operands(gus[0], dns[0])[0] is gus[0].weight
    assert not mkb_layout.shared_stacked()
    mkb_layout.restack_linears("sh_gu", gus)
    mkb_layout.restack_linears("sh_dn", dns)
    assert mkb_layout.shared_stacked()
    ops = mkb_layout.shared_operands(gus[1], dns[1])
    want = tuple(mkb_layout.stack(g) for g in ("sh_gu_w", "sh_gu_s", "sh_dn_w", "sh_dn_s"))
    assert all(a is b for a, b in zip(ops, want))
    assert torch.equal(ops[0][1], gus[1].weight) and torch.equal(ops[3][1], dns[1].weight_scale)


def _with_tpo(m, seed):
    g = torch.Generator().manual_seed(200 + seed)
    for a, shape, dt in (("_tpo_w1", (3, 4, 8), torch.uint8), ("_tpo_s1", (3, 1, 1, 8), torch.float32),
                         ("_tpo_w2", (3, 2, 8), torch.uint8), ("_tpo_s2", (3, 1, 1, 8), torch.float32)):
        t = torch.randint(0, 255, shape, generator=g, dtype=dt) if dt == torch.uint8 else torch.randn(shape, generator=g)
        m.register_buffer(a, t, persistent=False)
    return m


def test_restack_tp_dual_copy_rows_and_operands():
    """TPU_MOE_EXPERT_LAYOUT=dual: the TP copy restacks next to the EP stacks, rows = EP rows, moe_tp_only reads the
    stacks with the layer operand and the EP weights stay stacked too."""
    from vllm_torchtpu.layers.adapter import moe_tp_only

    layers = [_with_tpo(_Routed(i), i) for i in range(4)]
    want = [{a: getattr(m, a).clone() for a in mkb_layout.TP_ATTRS} for m in layers]
    mkb_layout.restack_ep(layers)
    mkb_layout.restack_tp(layers)
    for r, m in enumerate(layers):
        assert all(not hasattr(m, a) for a in mkb_layout.TP_ATTRS)
        assert mkb_layout.tp_row(m) == mkb_layout.ep_row(m) == r
        assert moe_tp_only.active(m), "a restacked TP copy must stay active"
        w1, s1, w2, s2, lyr = moe_tp_only.operands(m)
        assert (w1, s1, w2, s2) == tuple(mkb_layout.stack(g) for g in mkb_layout.TP_GROUPS)
        assert int(lyr[0]) == r
        for g, a in zip(mkb_layout.TP_GROUPS, mkb_layout.TP_ATTRS):
            assert torch.equal(mkb_layout.stack(g)[r], want[r][a])
    assert not moe_tp_only.active(_Routed(9))


def test_restack_tp_rows_must_match_ep_rows():
    layers = [_with_tpo(_Routed(i), i) for i in range(3)]
    mkb_layout.restack_ep(layers)
    with pytest.raises(RuntimeError, match="row"):
        mkb_layout.restack_tp(layers[1:])
