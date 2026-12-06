# SPDX-License-Identifier: Apache-2.0
"""q38 W0: the interface's test double and the operand binding against it
(runner/w0_interface.py, runner/w0_operands.py)."""

import jax.numpy as jnp
import numpy as np
import pytest
import torch
from torch import nn

from vllm_torchtpu.runner import w0_interface as wi
from vllm_torchtpu.runner import w0_operands as wo

TYPES = ("linear_attention",) * 3 + ("full_attention",) + ("linear_attention",) * 2


def _binding(**kw):
    args = dict(
        rows=16,
        requests=4,
        window=4,
        hidden=8,
        hc=4,
        num_layers=len(TYPES),
        layer_types=TYPES,
        ratio=4,
        token_topk=16,
        tp=8,
        sink_rows=17,
    )
    args.update(kw)
    return wi.Binding(**args)


def _double(b=None):
    return wi.TestDoubleProgram(
        b or _binding(), page_rows=512, ssm_rows=384, conv_rows=16
    )


class _Routed(nn.Module):
    def __init__(self, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        for attr, _ in wi.EXPERT_TENSORS:
            setattr(
                self,
                attr,
                nn.Parameter(torch.randn(2, 3, generator=g), requires_grad=False),
            )


def _model():
    layers = nn.ModuleList()
    for i in range(len(TYPES)):
        layer = nn.Module()
        layer.mlp = nn.Module()
        layer.mlp.experts = nn.Module()
        layer.mlp.experts.routed_experts = _Routed(i)
        layers.append(layer)
    model = nn.Module()
    model.model = nn.Module()
    model.model.layers = layers
    model.model.hyper_connection_mixer = nn.Module()
    model.model.hyper_connection_mixer.w = nn.Parameter(
        torch.arange(32.0), requires_grad=False
    )
    return model


def test_binding_layers():
    b = _binding()
    assert b.program_layers == (1, 2, 3, 4, 5)
    assert b.gdn_layers == (1, 2, 4, 5) and b.qsa_layers == (3,)
    assert b.sink_width == 19


def test_double_spec_roles_names_and_form():
    p = _double()
    s = p.spec
    names = [o.name for o in s.operands]
    assert len(names) == len(set(names))
    assert s.write_form == wi.WRITE_FORM_PLAIN_REF and s.gdn_m == 1
    assert not s.serve_ok and s.package is None
    assert all(o.role in wi.ROLES for o in s.operands)
    for role in ("streams", "out_mixed", "out_streams", "sink"):
        assert len(s.names(role)) == 1
    assert s.names("pool") == ("gdn_pool", "gdn_pool_out")
    assert set(s.names("table")) <= set(wi.FILLED_TABLES)
    assert [o.name for o in s.outputs] == ["done"]
    (gdn,) = s.span_classes
    assert gdn.name == "gdn" and gdn.span_rows == 512
    assert gdn.regions == ((0, 384), (384, 400), (400, 512))


def test_expert_names_follow_compare_kinds():
    names = wi.expert_names((1, 2, 3, 4), TYPES)
    assert [n for _, _, n in names[:4]] == [
        "w13:t0#0",
        "w2:t0#0",
        "s13:t0#0",
        "s2:t0#0",
    ]
    assert names[8] == (3, "w13_weight", "w13:t3#0")
    assert names[12][2] == "w13:t0#2"


def test_double_rows_against_the_host_reference():
    rng = np.random.default_rng(0)
    b = _binding()
    streams = rng.standard_normal((b.rows, b.hc * b.hidden)).astype(np.float32)
    norm = rng.standard_normal(b.hidden).astype(np.float32)
    rel = np.sort(rng.random((7, b.token_topk // b.ratio)).astype(np.float32), axis=1)
    pos = np.arange(b.rows, dtype=np.int32) + 40
    live = 3
    mixed, out_streams, sink = wi.double_rows(
        jnp.asarray(streams),
        jnp.asarray(norm),
        jnp.asarray(rel),
        jnp.asarray(pos),
        jnp.asarray([live], jnp.int32),
        hc=b.hc,
        window=b.window,
        ratio=b.ratio,
        token_topk=b.token_topk,
    )
    want_m, want_s = wi.np_reference_rows(streams, norm, live, hc=b.hc, window=b.window)
    np.testing.assert_allclose(np.asarray(mixed), want_m, rtol=1e-6, atol=1e-6)
    assert np.array_equal(np.asarray(out_streams), want_s)
    sink = np.asarray(sink)
    assert sink.shape == (b.rows, b.sink_width)
    assert (sink[live * b.window :] == -1).all()
    for r in range(live * b.window):
        ids = sink[r][sink[r] >= 0]
        assert len(ids) and ids.max() <= pos[r]


def test_bind_reads_experts_in_place_and_packs_the_rest():
    model = _model()
    p = _double()
    ops = wo.bind(p, model, torch.device("cpu"))
    assert len(ops.experts) == 4 * 5
    params = {id(t) for t in model.parameters()}
    assert all(id(t) in params for t in ops.experts.values())
    assert set(ops.weights) == {"norm", "rel_table"}
    assert torch.equal(ops.weights["norm"], torch.arange(8.0).to(torch.bfloat16))
    assert ops.scratch == {} and ops.static == {}
    counts = wo.check_limits(ops)
    assert counts == {
        "op_args": 1,
        "entries_plus_outputs_plus_1": len(p.spec.operands) + 2,
        "uploaded": 1,
    }


def test_bind_refuses_an_expert_copy_or_view():
    model = _model()
    p = _double()

    class Copied(wi.TestDoubleProgram):
        def expert_tensors(self, m):
            e = super().expert_tensors(m)
            first = next(iter(e))
            e[first] = e[first].clone()
            return e

    class Viewed(wi.TestDoubleProgram):
        def expert_tensors(self, m):
            e = super().expert_tensors(m)
            first = next(iter(e))
            e[first] = e[first][:1]
            return e

    for cls in (Copied, Viewed):
        q = cls(p.spec.binding, page_rows=512, ssm_rows=384, conv_rows=16)
        with pytest.raises(wo.W0BindError, match="in place"):
            wo.bind(q, model, torch.device("cpu"))


def test_bind_refuses_undeclared_or_misshapen_weights():
    model = _model()

    class Extra(wi.TestDoubleProgram):
        def pack_weights(self, m):
            w = super().pack_weights(m)
            w["stray"] = torch.zeros(3)
            return w

    class Shape(wi.TestDoubleProgram):
        def pack_weights(self, m):
            w = super().pack_weights(m)
            w["norm"] = torch.zeros(9, dtype=torch.bfloat16)
            return w

    for cls, msg in ((Extra, "not declared"), (Shape, "shape")):
        q = cls(_binding(), page_rows=512, ssm_rows=384, conv_rows=16)
        with pytest.raises(wo.W0BindError, match=msg):
            wo.bind(q, model, torch.device("cpu"))


def test_bind_allocates_scratch_and_checks_limits():
    model = _model()
    p = _double()
    s = p.spec
    extra = tuple(
        wi.OperandSlot(f"scr{i}", "scratch", (4, 8), torch.bfloat16) for i in range(2)
    )
    p.spec = type(s)(**{**s.__dict__, "operands": s.operands + extra})
    ops = wo.bind(p, model, torch.device("cpu"))
    assert set(ops.scratch) == {"scr0", "scr1"} and ops.scratch["scr0"].shape == (4, 8)
    many = tuple(
        wi.OperandSlot(f"t{i}", "scratch", (1,), torch.int32) for i in range(1100)
    )
    p.spec = type(s)(**{**s.__dict__, "operands": s.operands + many})
    with pytest.raises(wo.W0BindError, match="entries"):
        wo.bind(p, model, torch.device("cpu"))
    p.spec = s
    p.uploaded_operands = 5
    with pytest.raises(wo.W0BindError, match="uploaded"):
        wo.bind(p, model, torch.device("cpu"))


def test_bind_refuses_unknown_roles_and_missing_outputs():
    model = _model()
    p = _double()
    s = p.spec
    p.spec = type(s)(
        **{
            **s.__dict__,
            "operands": s.operands
            + (wi.OperandSlot("q", "qsa_bank", (1,), torch.int32),),
        }
    )
    with pytest.raises(wo.W0BindError, match="roles"):
        wo.bind(p, model, torch.device("cpu"))
    p.spec = type(s)(
        **{**s.__dict__, "operands": tuple(o for o in s.operands if o.role != "sink")}
    )
    with pytest.raises(wo.W0BindError, match="sink"):
        wo.bind(p, model, torch.device("cpu"))
