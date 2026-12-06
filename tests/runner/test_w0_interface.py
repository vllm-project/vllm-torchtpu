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
        pool_pages=6,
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


def _pool(b=None, pages=None, dtype=wi.POOL_DTYPE):
    b = b or _binding()
    return torch.zeros((pages or b.pool_pages, *wi.POOL_PAGE), dtype=dtype)


def _sink(b=None):
    b = b or _binding()
    return torch.full((b.sink_rows, b.sink_width), -1, dtype=torch.int32)


def _bind(p, model, **kw):
    b = p.spec.binding
    args = {"pool": _pool(b), "sink": _sink(b)}
    args.update(kw)
    return wo.bind(p, model, torch.device("cpu"), args["pool"], args["sink"])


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
    assert s.names("streams") == ("in.streams",)
    # The GDN pool read and written through one operand, the QSA paired KV
    # pool and the packed key pool, each declared as the engine's pool.
    assert s.names("pool") == ("gdn_pool", "qsa_pool", "qsai_cpool")
    b = s.binding
    for o in s.operands:
        if o.role == "pool":
            assert o.shape == (6, 512, 1, 4, 256) == b.pool_shape
            assert o.dtype == torch.float8_e4m3fn
    assert set(s.names("table")) <= set(wi.FILLED_TABLES)
    assert s.names("static") == ("statics",)
    # The rows and the sink are the call's own outputs, in rows_io.OUTPUTS
    # order, none of them an operand.
    assert [(o.name, o.role) for o in s.outputs] == [
        ("out.streams", "out_streams"),
        ("out.mixed", "out_mixed"),
        ("qsa.sink", "sink"),
    ]
    assert s.outputs[2].shape == (b.rows + 1, b.sink_width)
    assert not {o.name for o in s.operands} & {o.name for o in s.outputs}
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
    assert sink.shape == (b.rows, b.sink_width)  # the double adds the row past
    assert (sink[live * b.window :] == -1).all()
    for r in range(live * b.window):
        ids = sink[r][sink[r] >= 0]
        assert len(ids) and ids.max() <= pos[r]


def test_bind_reads_experts_in_place_and_packs_the_rest():
    model = _model()
    p = _double()
    pool = _pool()
    ops = _bind(p, model, pool=pool)
    assert len(ops.experts) == 4 * 5
    params = {id(t) for t in model.parameters()}
    assert all(id(t) in params for t in ops.experts.values())
    assert set(ops.weights) == {"norm"}
    assert torch.equal(ops.weights["norm"], torch.arange(8.0).to(torch.bfloat16))
    assert ops.scratch == {}
    # The engine's one pool tensor itself bound to all three pool operands.
    assert set(ops.pools) == {"gdn_pool", "qsa_pool", "qsai_cpool"}
    assert all(t is pool for t in ops.pools.values())
    # One packed int32 static operand: the one upload.
    (st,) = ops.static.values()
    assert st.dtype == torch.int32 and st.ndim == 1
    counts = wo.check_limits(ops)
    assert counts == {
        "op_args": 1,
        "entries_plus_outputs_plus_1": len(p.spec.operands) + 3 + 1,
        "uploaded": 1,
    }


def test_pool_bound_only_at_the_engine_pages_and_dtype():
    model = _model()
    p = _double()
    with pytest.raises(wo.W0BindError, match="pool_pages"):
        _bind(p, model, pool=_pool(pages=7))
    with pytest.raises(wo.W0BindError, match="not the engine's pool"):
        _bind(p, model, pool=_pool(dtype=torch.bfloat16))


def test_outputs_bound_by_role_against_the_tail_and_the_engine_sink():
    model = _model()
    p = _double()
    s = p.spec
    assert wo.check_outputs(s, _sink()) == {
        "out_streams": "out.streams",
        "out_mixed": "out.mixed",
        "sink": "qsa.sink",
    }
    with pytest.raises(wo.W0BindError, match="sink"):
        _bind(p, model, sink=torch.full((17, 18), -1, dtype=torch.int32))
    outs = tuple(o for o in s.outputs if o.role != "out_mixed")
    p.spec = type(s)(**{**s.__dict__, "outputs": outs})
    with pytest.raises(wo.W0BindError, match="one out_mixed output"):
        _bind(p, model)
    wrong = tuple(
        wi.OutputSlot(o.name, (o.shape[0], 7), o.dtype, o.role)
        if o.role == "out_streams"
        else o
        for o in s.outputs
    )
    p.spec = type(s)(**{**s.__dict__, "outputs": wrong})
    with pytest.raises(wo.W0BindError, match="out.streams"):
        _bind(p, model)
    extra = s.outputs + (wi.OutputSlot("done", (16,), torch.int32, "flag"),)
    p.spec = type(s)(**{**s.__dict__, "outputs": extra})
    with pytest.raises(wo.W0BindError, match="output roles"):
        _bind(p, model)
    words = s.outputs + (wi.OutputSlot("done", (16,), torch.int32),)
    p.spec = type(s)(**{**s.__dict__, "outputs": words})
    assert _bind(p, model).n_outputs == 4


def test_static_tables_pack_into_one_int32_operand_and_unpack_exactly():
    rng = np.random.default_rng(1)
    tables = {
        "a": rng.standard_normal((3, 5)).astype(np.float32),
        "b": np.arange(130, dtype=np.int32),
        "c": np.array([[-1, 7]], np.int32),
    }
    flat, layout = wi.pack_static(tables)
    assert flat.dtype == np.int32 and flat.ndim == 1
    assert [e.offset for e in layout] == [0, 128, 384]
    got = wi.unpack_static(jnp.asarray(flat), layout)
    for name, want in tables.items():
        g = np.asarray(got[name])
        assert g.dtype == want.dtype and g.shape == want.shape
        assert np.array_equal(g.view(np.int32), want.view(np.int32))
    with pytest.raises(ValueError, match="dtype"):
        wi.pack_static({"h": np.zeros(3, np.float16)})


def test_bind_refuses_unpacked_static_tables():
    model = _model()

    class Unpacked(wi.TestDoubleProgram):
        def static_tables(self, device):
            return {"statics": super().static_tables(device)["statics"].float()}

    q = Unpacked(_binding(), page_rows=512, ssm_rows=384, conv_rows=16)
    s = q.spec
    ops = tuple(
        wi.OperandSlot(o.name, o.role, o.shape, None) if o.role == "static" else o
        for o in s.operands
    )
    q.spec = type(s)(**{**s.__dict__, "operands": ops})
    with pytest.raises(wo.W0BindError, match="packed int32"):
        _bind(q, model)


def test_double_entry_returns_the_outputs_in_order():
    """The double's member body on host arrays: the statics unpacked, the
    outputs in the spec's order, the sink's row past the step's left
    unwritten (the double's marker)."""
    rng = np.random.default_rng(2)
    p = _double()
    b = p.spec.binding
    # A template at the test binding's width (the recorded one is 512 wide).
    rel = np.sort(rng.random((7, b.token_topk // b.ratio)).astype(np.float32), 1)
    p._static, p.layout = wi.pack_static(
        {"rel_table": rel, "layers": np.asarray(b.program_layers, np.int32)}
    )
    a = {}
    for o in p.spec.operands:
        if o.role == "expert":
            a[o.name] = jnp.ones((2, 3), jnp.float32)
        elif o.role == "pool":
            a[o.name] = jnp.zeros((2, 512, 1, 4, 256), jnp.float8_e4m3fn)
        elif o.role == "static":
            a[o.name] = jnp.asarray(p._static)
        elif o.name == "in.streams":
            a[o.name] = jnp.asarray(
                rng.standard_normal(o.shape).astype(np.float32)
            ).astype(jnp.bfloat16)
        elif o.name == "live":
            a[o.name] = jnp.asarray([2], jnp.int32)
        elif o.name == "positions":
            a[o.name] = jnp.arange(b.rows, dtype=jnp.int32) + 40
        elif o.name == "norm":
            a[o.name] = jnp.ones(o.shape, jnp.bfloat16)
        else:
            a[o.name] = jnp.zeros(o.shape, jnp.int32)
    names = tuple(o.name for o in p.spec.operands)
    outputs = tuple(o.name for o in p.spec.outputs)
    got = wi._double_local(
        *(a[n] for n in names),
        names=names,
        outputs=outputs,
        layout=p.layout,
        hc=b.hc,
        window=b.window,
        ratio=b.ratio,
        token_topk=b.token_topk,
    )
    assert [tuple(g.shape) for g in got] == [o.shape for o in p.spec.outputs]
    streams, mixed, sink = (np.asarray(g) for g in got)
    want_m, want_s = wi.np_reference_rows(
        np.asarray(a["in.streams"].astype(jnp.float32)),
        np.ones(b.hidden, np.float32),
        2,
        hc=b.hc,
        window=b.window,
    )
    np.testing.assert_allclose(mixed.astype(np.float32), want_m, rtol=2e-2, atol=2e-2)
    assert (sink[b.rows] == wi.SINK_UNWRITTEN).all()
    assert (sink[2 * b.window : b.rows] == -1).all()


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
            _bind(q, model)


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
            _bind(q, model)


def test_bind_allocates_scratch_and_checks_limits():
    model = _model()
    p = _double()
    s = p.spec
    extra = tuple(
        wi.OperandSlot(f"scr{i}", "scratch", (4, 8), torch.bfloat16) for i in range(2)
    )
    p.spec = type(s)(**{**s.__dict__, "operands": s.operands + extra})
    ops = _bind(p, model)
    assert set(ops.scratch) == {"scr0", "scr1"} and ops.scratch["scr0"].shape == (4, 8)
    many = tuple(
        wi.OperandSlot(f"t{i}", "scratch", (1,), torch.int32) for i in range(1100)
    )
    p.spec = type(s)(**{**s.__dict__, "operands": s.operands + many})
    with pytest.raises(wo.W0BindError, match="entries"):
        _bind(p, model)
    p.spec = s
    # One static upload plus what the packer uploads: four pass, five do not.
    p.packer_uploads = 3
    assert _bind(p, model).uploaded == 4
    p.packer_uploads = 4
    with pytest.raises(wo.W0BindError, match="uploaded"):
        _bind(p, model)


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
        _bind(p, model)
    # A rows operand written in place is not a role this build binds.
    rows_in = (wi.OperandSlot("out.mixed", "out_mixed", (16, 8), torch.bfloat16),)
    p.spec = type(s)(**{**s.__dict__, "operands": s.operands + rows_in})
    with pytest.raises(wo.W0BindError, match="roles"):
        _bind(p, model)
    p.spec = type(s)(
        **{**s.__dict__, "outputs": tuple(o for o in s.outputs if o.role != "sink")}
    )
    with pytest.raises(wo.W0BindError, match="one sink output"):
        _bind(p, model)
    p.spec = type(s)(
        **{**s.__dict__, "operands": tuple(o for o in s.operands if o.role != "pool")}
    )
    with pytest.raises(wo.W0BindError, match="no pool operand"):
        _bind(p, model)
