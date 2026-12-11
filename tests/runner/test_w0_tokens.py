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
"""q38 W0: a program from the token ids (``Binding.start_layer`` 0): the
embedding, layer 0 and layer 1's PLE inside the program. The binding of its
operands (the ids, the n-gram row ids, the engine tensors read in place, the
PLE step tables, layer 0 first in the GDN tables), the step guard's windowed
rule, the summary's entry lane, the PLE checkpoint spans, the stock forward
from the ids, and the planted controls: a wrong PLE lookup id, a missing
layer-0 page, a step that is not all windowed decodes."""

import json
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest
import torch
from torch import nn

from vllm_torchtpu.runner import w0_check, w0_step, w0_tables
from vllm_torchtpu.runner import w0_interface as wi
from vllm_torchtpu.runner import w0_operands as wo
from vllm_torchtpu.runner import w0_program as wp

TYPES = ("linear_attention",) * 3 + ("full_attention",) + ("linear_attention",) * 2
VOCAB_LOCAL, PLE_ROWS, HEADS = 16, 32, 4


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
        start_layer=0,
    )
    args.update(kw)
    return wi.Binding(**args)


def _double(b=None):
    return wi.TestDoubleProgram(
        b or _binding(),
        page_rows=512,
        ssm_rows=384,
        conv_rows=16,
        vocab_local=VOCAB_LOCAL,
        ple_rows=PLE_ROWS,
        ple_heads=HEADS,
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


def _engine():
    g = torch.Generator().manual_seed(7)
    return {
        "model.embed_tokens.weight": torch.randn(VOCAB_LOCAL, 8, generator=g).to(
            torch.bfloat16
        ),
        "model.layers.1.ple": torch.randint(
            0, 255, (PLE_ROWS, 128), generator=g, dtype=torch.uint8
        ),
        "ple_scale": torch.tensor([0.5], dtype=torch.float32),
    }


def _bind(p, model, engine):
    b = p.spec.binding
    pool = torch.zeros((b.pool_pages, *wi.POOL_PAGE), dtype=wi.POOL_DTYPE)
    sink = torch.full((b.sink_rows, b.sink_width), -1, dtype=torch.int32)
    return wo.bind(
        p,
        model,
        torch.device("cpu"),
        pool,
        sink,
        rank=0,
        engine_tensor=engine.get,
    )


def test_token_form_lays_layer_0_first():
    b = _binding()
    assert b.token_form and b.program_layers == (0, 1, 2, 3, 4, 5)
    assert b.gdn_layers == (0, 1, 2, 4, 5) and b.qsa_layers == (3,)
    assert not _binding(start_layer=1).token_form
    assert _binding(start_layer=1).gdn_layers == (1, 2, 4, 5)
    # Layer 0's experts come first in the GDN kind.
    names = wi.expert_names(b.program_layers, b.layer_types)
    assert names[0] == (0, "w13_weight", "w13:t0#0")
    assert (1, "w13_weight", "w13:t0#1") in names


def test_double_token_form_declares_ids_tables_and_in_place_operands():
    p = _double()
    roles = {o.name: o.role for o in p.spec.operands}
    assert "in.streams" not in roles
    assert roles["emb_tokens"] == "tokens" and roles["ple_ids"] == "ple_ids"
    assert roles["emb_vtab"] == "embed" and roles["ple_table"] == "ple_table"
    assert roles["ple_scale"] == "bind"
    assert roles["ple_read"] == roles["ple_ckpt"] == "table"
    page = next(o for o in p.spec.operands if o.name == "gdn_page")
    assert page.shape == (5 * 4,)
    assert p.fin_entry == wi.DOUBLE_FIN_ENTRY


def test_bind_reads_the_engine_tensors_in_place():
    p, model, engine = _double(), _model(), _engine()
    ops = _bind(p, model, engine)
    assert ops.inplace["emb_vtab"] is engine["model.embed_tokens.weight"]
    assert ops.inplace["ple_table"] is engine["model.layers.1.ple"]
    assert ops.bound["ple_scale"] is engine["ple_scale"]
    # The scale is read in place, not uploaded (the static pack and the host
    # pack are); the experts include layer 0.
    assert ops.uploaded == 2
    assert (
        ops.experts["w13:t0#0"]
        is model.model.layers[0].mlp.experts.routed_experts.w13_weight
    )


def test_bind_refuses_engine_tensors_off_shape_or_partial():
    p, model = _double(), _model()
    engine = _engine()
    engine["model.embed_tokens.weight"] = torch.zeros(VOCAB_LOCAL + 1, 8).to(
        torch.bfloat16
    )
    with pytest.raises(wo.W0BindError, match="emb_vtab .*engine"):
        _bind(p, model, engine)
    engine = _engine()
    whole = torch.zeros(2 * PLE_ROWS, 128, dtype=torch.uint8)
    engine["model.layers.1.ple"] = whole[PLE_ROWS:]
    with pytest.raises(wo.W0BindError, match="ple_table .*partial storage"):
        _bind(p, model, engine)
    engine = _engine()
    del engine["ple_scale"]
    with pytest.raises(wo.W0BindError, match="holds no 'ple_scale'"):
        _bind(p, model, engine)
    # A view over the whole storage (the resident table's form) binds.
    engine = _engine()
    flat = torch.zeros(PLE_ROWS * 128, dtype=torch.uint8)
    engine["model.layers.1.ple"] = flat.view(PLE_ROWS, 128)
    assert _bind(p, model, engine).inplace["ple_table"] is engine["model.layers.1.ple"]


def test_bind_refuses_streams_beside_token_rows():
    p = _double()
    extra = wi.OperandSlot("in.streams", "streams", (16, 32), torch.bfloat16)
    p.spec = type(p.spec)(**{**p.spec.__dict__, "operands": (extra, *p.spec.operands)})
    with pytest.raises(wo.W0BindError, match="one tokens and one ple_ids"):
        _bind(p, _model(), _engine())


def _token_args(p, *, live, rank=0):
    b = p.spec.binding
    flat, _ = wi.pack_static(p._static_tables(b, rank))
    engine = _engine()
    a = {}
    for o in p.spec.operands:
        if o.role == "expert":
            a[o.name] = jnp.ones((2, 3), jnp.float32)
        elif o.role == "pool":
            a[o.name] = jnp.zeros((2, 512, 1, 4, 256), jnp.float8_e4m3fn)
        elif o.role == "static":
            a[o.name] = jnp.asarray(flat)
        elif o.name == "emb_tokens":
            a[o.name] = jnp.arange(b.rows, dtype=jnp.int32) + 3
        elif o.name == "ple_ids":
            a[o.name] = (
                jnp.arange(b.rows * HEADS, dtype=jnp.int32).reshape(o.shape) + 11
            )
        elif o.role in ("embed", "ple_table") or o.name == "ple_scale":
            t = engine[o.what]
            a[o.name] = jnp.asarray(t.float().numpy()).astype(
                {torch.bfloat16: jnp.bfloat16, torch.uint8: jnp.uint8}.get(
                    t.dtype, jnp.float32
                )
            )
        elif o.name in ("gdn_nreq", "gdn_ntiles"):
            a[o.name] = jnp.asarray([live, 0], jnp.int32)
        elif o.name == "gdn_page":
            a[o.name] = jnp.arange(o.shape[0], dtype=jnp.int32) + 5
        elif o.name == "ple_read":
            a[o.name] = jnp.arange(o.shape[0], dtype=jnp.int32) + 21
        elif o.name == "ple_ckpt":
            a[o.name] = jnp.arange(o.shape[0], dtype=jnp.int32) + 31
        elif o.name == "positions":
            a[o.name] = jnp.arange(b.rows, dtype=jnp.int32) + 40
        elif o.name == "norm":
            a[o.name] = jnp.ones(o.shape, jnp.bfloat16)
        elif o.fill == wi.FILL_HOST:
            host = p.host_step(wi.HostStep(live, tuple(range(100, 100 + live))))
            a[o.name] = jnp.asarray(host[o.name])
        else:
            a[o.name] = jnp.zeros(o.shape, jnp.int32)
    return a, engine


def test_double_token_entry_reads_each_bound_operand():
    """The token form double's member body: its streams are the rank's
    embedding rows of the ids, and its probe echoes the first id, n-gram row
    id, PLE read and checkpoint pages, GDN page, rank, scale bits and the
    PLE table's first byte."""
    p = _double()
    b = p.spec.binding
    rel = np.sort(
        np.random.default_rng(3).random((7, b.token_topk // b.ratio)), 1
    ).astype(np.float32)
    tables = p._static_tables

    def static(b_, rank):
        out = tables(b_, rank)
        out["rel_table"] = rel
        return out

    p._static_tables = static
    p.layout = wi.pack_static(static(b, 0))[1]
    a, engine = _token_args(p, live=2)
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
    streams, _, _, probe, fin, _ = (np.asarray(g) for g in got)
    vtab = engine["model.embed_tokens.weight"].float().numpy()
    want = np.tile(vtab[[3, 4]], (1, b.hc))
    np.testing.assert_allclose(streams[:2].astype(np.float32), want)
    scale_bits = int(np.asarray([0.5], np.float32).view(np.int32)[0])
    first_byte = int(engine["model.layers.1.ple"][0, 0])
    assert probe.tolist() == [3, 11, 21, 31, 5, 0, scale_bits, first_byte]
    assert not fin[:, wi.DOUBLE_FIN_ENTRY].any()


def test_fill_lays_the_ple_tables_masked_by_the_live_count():
    R, W = 4, 4
    ctx = torch.tensor([10, 20, 30, 40], dtype=torch.int32)
    pos = torch.arange(R * W, dtype=torch.int32)
    valid = torch.zeros(R * W, dtype=torch.int32)
    valid[: 3 * W] = 1
    ckpt = torch.arange(1, 1 + (R + 2) * W, dtype=torch.int32).reshape(R + 2, W)
    read = torch.tensor([7, 8, 9, 10, 11, 12], dtype=torch.int32)
    t = w0_tables.fill_tables(
        gdn_state_indices=[torch.arange(1, 7, dtype=torch.int32)] * 2,
        read_offsets=torch.zeros(64, dtype=torch.int32),
        context_lens=ctx,
        positions=pos,
        valid_tokens=valid,
        window=W,
        requests=R,
        ple_state=(read, ckpt),
    )
    assert t["ple_read"].tolist() == [7, 8, 9, 0]
    assert t["ple_ckpt"].tolist() == [
        [1, 2, 3, 4],
        [5, 6, 7, 8],
        [9, 10, 11, 12],
        [0, 0, 0, 0],
    ]
    plain = w0_tables.fill_tables(
        gdn_state_indices=[torch.arange(1, 7, dtype=torch.int32)] * 2,
        read_offsets=torch.zeros(64, dtype=torch.int32),
        context_lens=ctx,
        positions=pos,
        valid_tokens=valid,
        window=W,
        requests=R,
    )
    assert "ple_read" not in plain and "ple_ckpt" not in plain


def _plant(kind, req=0, layer=0, other=0):
    return torch.tensor([kind, req, layer, other], dtype=torch.int32)


def test_token_rows_zero_pads_and_plant_a_wrong_ple_lookup_id():
    W = 4
    ids = torch.arange(16, dtype=torch.int32) + 100
    ple = torch.arange(16 * HEADS, dtype=torch.int32).reshape(16, HEADS)
    ple[5, 0] = -1
    live = torch.tensor([2], dtype=torch.int32)
    tokens, got = w0_tables.token_rows(ids, ple, live, W, _plant(w0_tables.PLANT_NONE))
    assert tokens[:8].tolist() == list(range(100, 108)) and not tokens[8:].any()
    assert torch.equal(got[:8], ple[:8]) and (got[8:] == -1).all()
    # The operand plant: request 1's first row's first n-gram row id one on.
    _, planted = w0_tables.token_rows(
        ids, ple, live, W, _plant(w0_tables.PLANT_OPERAND, req=1)
    )
    diff = (planted != got).nonzero().tolist()
    assert diff == [[4, 0]] and int(planted[4, 0]) == int(ple[4, 0]) + 1
    # An inactive id (-1) is never planted.
    _, kept = w0_tables.token_rows(
        ids, ple, live, W, _plant(w0_tables.PLANT_OPERAND, req=1)
    )
    assert int(kept[5, 0]) == -1


def test_plant_a_missing_layer_0_page():
    page = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.int32)
    read = torch.zeros_like(page)
    t = {"gdn_page": page, "gdn_read": read}
    got = w0_tables.plant_tables(t, _plant(w0_tables.PLANT_MISSING, req=1, layer=0), 4)
    assert got["gdn_page"].tolist() == [[1, 0, 3], [4, 5, 6]]
    same = w0_tables.plant_tables(t, _plant(w0_tables.PLANT_NONE), 4)
    assert torch.equal(same["gdn_page"], page)


def test_schedule_plants_the_token_forms_kinds():
    s = w0_check.Schedule(plant=3, kinds=w0_check.TOKEN_PLANT_KINDS)
    assert [s.planted(i) for i in range(2, 9)] == [
        None,
        "operand",
        "table",
        "address",
        "stale",
        "missing",
        None,
    ]
    assert w0_check.Schedule(plant=3).planted(7) is None


def test_guard_refuses_a_step_not_all_windowed():
    rows = [4] * 40
    spec = [3] * 40
    ctx = [100] * 40
    kw = dict(num_chunks=1, embeds=False, context_lens=ctx, hooks=[], min_live=33)
    assert w0_step.classify(rows, spec, 3, windowed=40, **kw) == ("E", None)
    assert w0_step.classify(rows, spec, 3, windowed=39, **kw) == (
        "stock",
        "not_windowed",
    )
    assert w0_step.classify(rows, spec, 3, **kw) == ("E", None)
    req = ["a", "b", "c"]
    assert w0_step.windowed_requests(req, {"a": 4, "b": 1, "c": 4}, {"a": [1]}) == 2


def _summary(fin, live_rows, *, window=4, plant=None):
    plant = torch.zeros(4, dtype=torch.int32) if plant is None else plant
    x = w0_step.entry_flags(fin, 2)
    return w0_step.serve_summary(
        None,
        fin,
        x,
        torch.tensor([live_rows], dtype=torch.int32),
        plant,
        None,
        window=window,
        fin_entry=2,
    )


def test_summary_judges_rows_by_the_programs_entry_lane():
    fin = torch.zeros(16, 128, dtype=torch.int32)
    out = _summary(fin, 12)
    assert int(out[w0_step.S_INVALID]) == 0 and int(out[w0_step.S_FIN]) == 0
    # Row 5 (request 1) flagged: request 1 is left out; lane 0 flagged on
    # every judged row reads non-finite, request 1's flag not needed.
    fin[5, 2] = 1
    fin[[0, 1, 2, 3, 8, 9, 10, 11], 0] = 1
    out = _summary(fin, 12)
    assert int(out[w0_step.S_NONFINITE]) == 1 and int(out[w0_step.S_INVALID]) == 0
    # Every request flagged: no judged row.
    fin = torch.zeros(16, 128, dtype=torch.int32)
    fin[[0, 4, 8], 2] = 1
    assert int(_summary(fin, 12)[w0_step.S_INVALID]) == 1
    # An entry word other than 0 / 1, or a flagged pad row, is ex.fin unlike
    # its prediction.
    fin = torch.zeros(16, 128, dtype=torch.int32)
    fin[1, 2] = 2
    assert int(_summary(fin, 12)[w0_step.S_FIN]) == 1
    fin = torch.zeros(16, 128, dtype=torch.int32)
    fin[13, 2] = 1
    assert int(_summary(fin, 12)[w0_step.S_FIN]) == 1


def test_summary_reads_entry_flags_returned_apart_from_ex_fin():
    fin = torch.zeros(16, 128, dtype=torch.int32)
    ent = torch.zeros(16, 128, dtype=torch.int32)
    ent[[0, 4, 8], 0] = 1
    x = w0_step.entry_flags(ent, 0)
    out = w0_step.serve_summary(
        None,
        fin,
        x,
        torch.tensor([12], dtype=torch.int32),
        torch.zeros(4, dtype=torch.int32),
        None,
        window=4,
        fin_entry=0,
        ent=ent,
    )
    assert int(out[w0_step.S_INVALID]) == 1 and int(out[w0_step.S_FIN]) == 0
    ent[13, 0] = 1
    out = w0_step.serve_summary(
        None,
        fin,
        w0_step.entry_flags(ent, 0),
        torch.tensor([12], dtype=torch.int32),
        torch.zeros(4, dtype=torch.int32),
        None,
        window=4,
        fin_entry=0,
        ent=ent,
    )
    assert int(out[w0_step.S_FIN]) == 1


def test_entry_flags_mark_flagged_rows_non_finite():
    fin = torch.zeros(4, 128, dtype=torch.int32)
    fin[2, 2] = 1
    x = w0_step.entry_flags(fin, 2)
    assert x.shape == (4, 1) and x.dtype == torch.float32
    assert torch.isfinite(x).reshape(-1).tolist() == [True, True, False, True]


def test_ple_spans_one_a_request_position_and_history_row():
    ckpt = torch.tensor([[5, 6, 7, 8], [9, 0, 11, 12], [13, 14, 15, 16]])
    first = torch.tensor([5, 25, 45], dtype=torch.int32)
    pages, rows = w0_step.ple_spans(
        ckpt, torch.tensor([2], dtype=torch.int32), first, 3, 4
    )
    assert pages.shape == (3 * 4 * 3,)
    p = pages.reshape(3, 4, 3)
    assert p[0].tolist() == [[5] * 3, [6] * 3, [7] * 3, [8] * 3]
    # A page <= 0 and a request past the live count lay no span.
    assert (p[1, 1] == -1).all() and (p[2] == -1).all()
    r = rows.reshape(3, 4, 3)
    assert r[0, 0].tolist() == [5, 25, 45] and (r[2] == 0).all()


def test_check_spec_takes_the_ple_class_at_the_engines_rows():
    b = _binding()
    p = _double(b)
    gdn = wi.gdn_span_class(512, 384, 16)
    ple = wi.SpanClass("ple", 180, (("history", 0, 180),), operand="pool")
    spec = type(p.spec)(**{**p.spec.__dict__, "span_classes": (gdn, ple)})
    assert w0_step.check_spec(spec, b, 384, 16, "shadow", ple_rows=180) is not None
    with pytest.raises(RuntimeError, match="cannot save and restore"):
        w0_step.check_spec(spec, b, 384, 16, "shadow", ple_rows=None)
    with pytest.raises(RuntimeError, match="cannot save and restore"):
        w0_step.check_spec(spec, b, 384, 16, "shadow", ple_rows=200)


def _prog(side_roles, inputs, fill_inputs=None):
    p = object.__new__(wp.StepServeProgram)
    calls = [
        {"arg": n, "shape": list(s), "dtype": d}
        for n, (s, d) in inputs.items()
        if (side_roles.get(n) or [""])[0] == "expert"
    ]
    p.side = {"roles": side_roles, "inputs": {"call_form": calls}}
    p.bitcasts, p.fill_rules, p.fill = {}, {}, {}
    p.kernel_shapes, p.expert_details = {}, {}
    p.inputs = inputs
    p.fill_inputs = fill_inputs or {}
    return p


def test_program_binds_the_token_forms_roles_by_their_detail():
    p = _prog(
        {
            "emb_tokens": ["rows", "tokens"],
            "ple_ids": ["rows", "ple_ids"],
            "emb_vtab": ["embed", "model.embed_tokens.weight"],
            "ple_table": ["ple_table", "model.layers.1.ple"],
            "ple_scale": ["bind", "ple_scale"],
            "w13:t0#0": ["expert", [0, "w13"]],
        },
        {
            "emb_tokens": ((256,), "int32"),
            "ple_ids": ((256, 16), "int32"),
            "emb_vtab": ((31040, 2560), "bfloat16"),
            "ple_table": ((50000240, 128), "uint8"),
            "ple_scale": ((1,), "float32"),
            "w13:t0#0": ((64, 2560, 1280), "float8_e4m3fn"),
        },
    )
    b = None
    o = p._slot(b, "tokens", "rows", ["emb_tokens"])
    assert (o.role, o.shape, o.dtype) == ("tokens", (256,), torch.int32)
    o = p._slot(b, "ple_ids", "rows", ["ple_ids"])
    assert (o.role, o.shape) == ("ple_ids", (256, 16))
    o = p._slot(b, "emb_vtab", "embed", ["emb_vtab"])
    assert (o.role, o.what, o.dtype) == (
        "embed",
        "model.embed_tokens.weight",
        torch.bfloat16,
    )
    o = p._slot(b, "ple_table", "ple_table", ["ple_table"])
    assert (o.role, o.what, o.shape) == (
        "ple_table",
        "model.layers.1.ple",
        (50000240, 128),
    )
    o = p._slot(b, "ple_scale", "bind", ["ple_scale"])
    assert (o.role, o.what, o.fill) == ("bind", "ple_scale", "")
    p._slot(b, "w13:t0#0", "expert", ["w13:t0#0"])
    assert p.expert_details == {"w13:t0#0": (0, "w13")}
    with pytest.raises(wp.W0ProgramError, match="detail 'other' have no engine"):
        _prog({"x": ["rows", "other"]}, {"x": ((4,), "int32")})._slot(
            b, "x", "rows", ["x"]
        )


def test_experts_bound_by_their_model_layer():
    model = _model()
    b = _binding()
    got = wi.collect_expert_tensors(
        model, b, {"w13:t0#0": (0, "w13"), "s2:t3#0": (3, "s2")}
    )
    layers = model.model.layers
    assert got["w13:t0#0"] is layers[0].mlp.experts.routed_experts.w13_weight
    assert got["s2:t3#0"] is layers[3].mlp.experts.routed_experts.w2_weight_scale_inv


def test_fin_entry_from_the_counter_caps():
    assert wp.fin_entry_of(None) == (None, "ex.fin")
    assert wp.fin_entry_of({"fin_entry": {"form": "entry_rows", "lane": 2}}) == (
        2,
        "ex.fin",
    )
    entry = {"form": "entry_rows", "output": "ex.ent", "lane": 0}
    assert wp.fin_entry_of({"fin_entry": entry}) == (0, "ex.ent")
    assert wp.fin_entry_of({"counter_caps": {"fin_entry": entry}}) == (0, "ex.ent")
    with pytest.raises(wp.W0ProgramError, match="fin_entry form"):
        wp.fin_entry_of({"fin_entry": {"form": "other", "lane": 2}})


def test_program_file_states_the_first_layer(tmp_path):
    f = tmp_path / "w0.json"
    f.write_text(
        json.dumps(
            {
                "root": "r",
                "rev": "abc",
                "plan": "p.json",
                "step": "s",
                "module": "m/k.json",
                "start_layer": 0,
            }
        )
    )
    conf = wp.ProgramFile.read(str(f), "/ws")
    assert conf.start_layer == 0 and conf.module == "/ws/m/k.json"
    assert wp.start_layer_of(str(f)) == 0
    f.write_text(json.dumps({"root": "r", "rev": "a", "plan": "p", "step": "s"}))
    conf = wp.ProgramFile.read(str(f))
    assert conf.start_layer == 1


class _Layer(nn.Module):
    """A layer adding its index to every stream, and its PLE's addend (the
    ids' sum) where it has a PLE, as the decoder layer applies it at entry."""

    def __init__(self, index, ple):
        super().__init__()
        self.index = index
        self.ple = ple
        self.mlp_hyper_connection = None
        self.calls = []

    def apply_ple(self, hidden, ids, *rest):
        if self.ple is None:
            return hidden
        return hidden + ids.sum().to(hidden.dtype)

    def forward(
        self,
        hidden,
        pos,
        ids,
        qsl,
        ngram,
        slots,
        ctx,
        valid,
        mbt,
        cbt,
        raw,
        combine_from=None,
        defer_combine=False,
    ):
        self.calls.append(raw)
        return self.apply_ple(hidden, ids) + self.index


def _backbone(n=4):
    bb = nn.Module()
    bb.layers = nn.ModuleList(
        [_Layer(i, object() if i == 1 else None) for i in range(n)]
    )
    bb.embed_tokens = lambda ids: ids.to(torch.float32)[:, None] * 10
    bb.hc_count = 2
    bb.last_stage = True
    bb.host_ple_index = None
    bb.hyper_connection_mixer = SimpleNamespace(mix=lambda h: (h * 2,))
    return bb


def test_stock_forward_from_the_ids_equals_the_front_then_the_rest():
    """The token form's shadow reference (``stock_from_ids``) is the stock
    front (embedding, layer 0, layer 1's PLE) then layers 1-47 with layer
    1's PLE held off: one forward from the ids."""
    ids = torch.tensor([1, 2, 3], dtype=torch.int32)
    pos = torch.arange(3, dtype=torch.int32)
    kw = dict(
        query_start_loc=torch.tensor([0, 3]),
        ngram_context=torch.zeros(1, 2, dtype=torch.int32),
        state_slots=None,
        context_lens=torch.tensor([5]),
        valid_tokens=torch.tensor([3]),
        main_block_table=None,
        compressed_block_table=None,
    )
    a = _backbone()
    mixed, streams = w0_step.stock_from_ids(a, ids, pos, **kw)
    b = _backbone()
    x = b.embed_tokens(ids).repeat(1, b.hc_count)
    x = b.layers[0](x, pos, ids, *[None] * 8)
    x = b.layers[1].apply_ple(x, ids)
    held = b.layers[1].ple
    b.layers[1].ple = None
    try:
        want_m, want_s = w0_step.stock_rest(b, x, ids, pos, **kw)
    finally:
        b.layers[1].ple = held
    assert torch.equal(mixed, want_m) and torch.equal(streams, want_s)
    # Every layer from 0 ran once; no looked-up rows were handed in.
    assert [len(layer.calls) for layer in a.layers] == [1, 1, 1, 1]
    assert all(c is None for layer in a.layers for c in layer.calls)


def test_a_table_under_an_engine_rule_takes_that_rules_table():
    """A token-form store's ple_live (rule live_rows) binds the engine's
    live_rows table: its slot names the source, the fill check takes it and
    the operand list reads it."""
    p = object.__new__(wp.StepServeProgram)
    p.side = {
        "roles": {},
        "inputs": {"call_form": [{"arg": "ple_live", "shape": [2], "dtype": "int32"}]},
    }
    p.bitcasts, p.fill_rules, p.static_pack = {}, {}, "serve:static"
    p.fill = {"tables": {"ple_live": {"rule": "live_rows", "words": 1}}}
    p.inputs, p.fill_inputs = {}, {}
    o = p._slot(None, "ple_live", "table", ["ple_live"])
    assert (o.fill, o.what, o.shape) == (wi.FILL_DEVICE, "live_rows", (2,))
    p.spec = SimpleNamespace(operands=(o,), filled=lambda fill: ())
    p.host_ready = True
    wo.check_fills(p)
    args = w0_step.program_args(
        p.spec,
        rows={},
        tables={"live_rows": torch.tensor([12], dtype=torch.int32)},
        host={},
        weights={},
        ops=None,
    )
    assert args[0].tolist() == [12, 0]
