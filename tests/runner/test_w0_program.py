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
"""q38 W0: Compare's serving build bound by its call form
(runner/w0_program.py), against a stand-in ``StepServe`` laid from Compare's
operand list of the serving config (cmp-w0serve data/w0-operands.json and
prog-w0s-eng2.json: 249 kernel inputs at 110,592 pool pages a rank). No
code of Compare's is imported."""

import dataclasses
import json
import os
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
import torch
from torch import nn

from vllm_torchtpu.runner import w0_check, w0_step, w0_tables
from vllm_torchtpu.runner import w0_interface as wi
from vllm_torchtpu.runner import w0_operands as wo
from vllm_torchtpu.runner import w0_program as wp

# Compare's operand list of the W0 serving config (w0-operands.json, prog-w0s-eng2.json)
# is not
# in the repo: W0_COMPARE_DATA names its directory; the tests that read it skip without
# it.
DATA = os.environ.get("W0_COMPARE_DATA", "")
OPS = os.path.join(DATA, "w0-operands.json") if DATA else ""
DUMP = os.path.join(DATA, "prog-w0s-eng2.json") if DATA else ""
LAYERS = 48
TYPES = tuple(
    "full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(LAYERS)
)
OUTPUTS = ["out.streams", "out.mixed", "qsa.sink"]


def _binding():
    return wi.Binding(
        rows=256,
        requests=64,
        window=4,
        hidden=2560,
        hc=4,
        num_layers=LAYERS,
        layer_types=TYPES,
        ratio=4,
        token_topk=2048,
        tp=8,
        sink_rows=257,
        pool_pages=110592,
    )


class FakeServe:
    """``StepServe``'s engine-facing methods over Compare's operand list."""

    def __init__(self, *, folds=False, pool_pages=110592, owned=True):
        if not (OPS and os.path.exists(OPS) and os.path.exists(DUMP)):
            pytest.skip("Compare's operand list (W0_COMPARE_DATA) is not set")
        with open(OPS) as fh:
            ops = json.load(fh)
        with open(DUMP) as fh:
            dump = json.load(fh)
        self.step_names = list(ops["tables"]["step"])
        self.table_lens = {n: dump["tables"][n]["len"] for n in self.step_names}
        self.inputs = []
        for o in ops["operands"]:
            if o["role"] == "out" and owned:
                continue
            shape = list(o["shape"])
            if o["role"] == "pool":
                shape[0] = pool_pages
            self.inputs.append((o["name"], shape, o["dtype"]))
        form = []
        for c in ops["call_form"]:
            if c["role"] == "out" and owned:
                continue
            form.append((c["arg"], c["role"], c["operands"]))
            if c["arg"] == "serve:static":
                form += [(n, "table", [n]) for n in self.step_names]
        self.form = form
        self.cfg = {"gdn": {"m": 1}}
        self.db = SimpleNamespace(
            ranks=list(range(8)),
            tables=lambda i: {
                n: np.zeros(k, np.int32) for n, k in self.table_lens.items()
            },
            mixers={"t0": "gdn", "t3": "qsa"},
            qcfgs={"t3": SimpleNamespace(world=4)},
            folds=lambda c: folds,
        )
        self.builts = [SimpleNamespace(table_caps={})]
        self.calls = []
        self.weight_names = [
            o["name"] for o in ops["operands"] if o["role"] == "weight"
        ]
        self.shapes = {n: (s, d) for n, s, d in self.inputs}
        self.member_rank = None

    def jax_fn(self, mesh, axis):
        def call(*args):
            self.calls.append([(tuple(a.shape), str(a.dtype)) for a in args])
            return (
                jnp.zeros((8 * 256, 10240), jnp.bfloat16),
                jnp.zeros((8 * 256, 2560), jnp.bfloat16),
                jnp.zeros((8 * 257, 2051), jnp.int32),
            )

        return call, self.form, list(OUTPUTS)

    def pack_static(self, rank):
        lay = {"layers": (0, 94), "rank": (128, 1)}
        pack = np.zeros(256, np.int32)
        pack[128] = rank
        return pack, lay

    def fill_spec(self, rank):
        gdn = [i for i in range(1, LAYERS) if TYPES[i] == "linear_attention"]
        return {"gdn": {"req_cap": 64, "rpt": 8, "period": 2, "layers": gdn}}

    def write_set(self):
        return [
            {
                "class": "gdn",
                "operand": "gdn_pool",
                "span_rows": 429,
                "regions": [
                    ["state", 0, 384],
                    ["conv", 384, 400],
                    ["log", 400, 414],
                    ["logc", 414, 429],
                ],
            },
            {
                "class": "qsa_kv",
                "operand": "qsa_pool",
                "span_rows": None,
                "regions": None,
            },
            {
                "class": "qsa_keys",
                "operand": "qsai_cpool",
                "span_rows": None,
                "regions": None,
            },
        ]

    def export_key_inputs(self, rev, flags=None, order=None):
        return {
            "rev": rev,
            "config": self.cfg,
            "order": list(order),
            "avals": {n: [list(s), d] for n, s, d in self.inputs},
            "tables": list(self.step_names),
            "parts": [],
            "flags": list(flags or ()),
            "jax": jax.__version__,
            "jaxlib": "x",
            "libtpu": None,
        }

    def weights(self, rank, get):
        """Each weight a small array of its dtype holding the rank (the
        real ones are 2.3 GiB a rank)."""
        out = {}
        for n in self.weight_names:
            _, dtype = self.shapes[n]
            dt = ml_dtypes.bfloat16 if dtype == "bfloat16" else np.dtype(dtype)
            out[n] = np.full((2, 3), rank, dt)
        return out


def _export_key(inputs):
    import hashlib

    blob = json.dumps(inputs, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:24]


def _program(serve=None, binding=None, module=None):
    return wp.StepServeProgram(
        serve or FakeServe(),
        binding or _binding(),
        conf=wp.ProgramFile("/snap", "630806cc1", "plan.json", "w0s-eng", None, module),
        static_pack="serve:static",
        table_len=lambda n: max(int(n), 2),
        mesh=None,
        axis="ep",
        export_key=_export_key,
    )


def test_spec_binds_compares_call_form_one_for_one():
    p = _program()
    s = p.spec
    by = {}
    for o in s.operands:
        by.setdefault(o.role, []).append(o)
    counts = {r: len(v) for r, v in by.items()}
    assert counts == {
        "streams": 1,
        "pool": 1,
        "static": 1,
        "table": 27,
        "step": 5,
        "weight": 28,
        "expert": 188,
        "scratch": 19,
        "plant": 2,
    }
    (pool,) = by["pool"]
    assert pool.shape == (110592, 512, 1, 4, 256) and pool.dtype == torch.float8_e4m3fn
    assert by["static"][0].shape == (256,) and by["static"][0].dtype == torch.int32
    # The GDN core's tables filled by the engine's device fill, the QSA kinds'
    # by the host builder; each at its operand length (table_len of its
    # entries, two at least).
    device = {o.name for o in s.filled(wi.FILL_DEVICE)}
    assert device == set(wp.GDN_STEP_TABLES)
    host = s.filled(wi.FILL_HOST)
    assert len(host) == 22 + 5 and {o.role for o in host} == {"table", "step"}
    shapes = {o.name: o.shape for o in s.operands}
    assert shapes["gdn_page"] == (35 * 64,) and shapes["gdn_ntiles"] == (2,)
    assert shapes["qsa_ptab"] == (3840,) and shapes["qsa_trq"] == (64, 4, 64)
    assert [(o.name, o.role) for o in s.outputs] == [
        ("out.streams", "out_streams"),
        ("out.mixed", "out_mixed"),
        ("qsa.sink", "sink"),
    ]
    assert s.gdn_fill == wi.GdnFill(64, 8, 2, _binding().gdn_layers)
    assert (s.rev, s.package, s.serve_ok, s.walk_snap) == (
        "630806cc1",
        "/snap",
        False,
        None,
    )
    assert not s.walked()
    # Entries + outputs + 1 under 1,024.
    assert len(s.operands) + len(s.outputs) + 1 < wo.MAX_ENTRIES


def test_write_set_gdn_class_passes_the_geometry_qsa_classes_refused():
    p = _program()
    gdn, kv, keys = p.spec.span_classes
    assert gdn == wi.SpanClass(
        "gdn",
        429,
        (("state", 0, 384), ("conv", 384, 400), ("log", 400, 414), ("logc", 414, 429)),
        operand="gdn_pool",
    )
    assert kv.span_rows is None and keys.span_rows is None
    with pytest.raises(RuntimeError, match=r"\['qsa_kv', 'qsa_keys'\].*spans"):
        w0_step.check_spec(p.spec, _binding(), 384, 16, "shadow")
    # With only its GDN class, the spec passes served's page geometry.
    q = _program()
    q.spec = type(q.spec)(
        **{
            **q.spec.__dict__,
            "span_classes": (gdn,),
            "in_place": (("gdn_pool", "pool"),),
        }
    )
    assert w0_step.check_spec(q.spec, _binding(), 384, 16, "shadow") is gdn
    with pytest.raises(RuntimeError, match="page geometry"):
        w0_step.check_spec(q.spec, _binding(), 368, 16, "shadow")
    with pytest.raises(RuntimeError, match="serve refused"):
        w0_step.check_spec(q.spec, _binding(), 384, 16, "serve")


def test_bind_refuses_the_host_filled_operands_without_a_host_builder():
    p = _program()
    assert not p.host_ready
    with pytest.raises(wo.W0BindError, match="27 host-filled operands"):
        wo.check_fills(p)
    with pytest.raises(wp.W0ProgramError, match="takes no engine step"):
        p.host_step(wi.HostStep(40, (100,) * 40))


def test_host_step_from_compares_builder_over_the_engines_arrays():
    """The host-filled operands from ``StepServe.qsa_host_step`` on the
    engine's HostStep: tables padded to their operand's length, step
    operands at their shape; the rank, tables, scales and rotary rows passed
    through; a missing or oversized operand refused."""
    serve = FakeServe()
    serve.db.qcfgs["t3"].rot = 64
    seen = {}
    p0 = _program(serve)
    host = p0.spec.filled(wi.FILL_HOST)

    def build(rank, live, ctx, tables, scales, rope=None):
        seen.update(rank=rank, live=live, ctx=list(ctx), tables=tables, scales=scales)
        seen["rope"] = None if rope is None else rope.shape
        out = {}
        for o in host:
            if o.role == "table":
                out[o.name] = np.arange(3, dtype=np.int64)
            else:
                out[o.name] = np.ones(o.shape, np.float64)
        return out

    serve.qsa_host_step = build
    p = _program(serve)
    assert p.host_ready and p.qsa_kinds == ["t3"]
    pair, key, ring = (np.zeros((k, 64, 5), np.int32) for k in (6, 2, 12))
    step = wi.HostStep(
        3,
        (10, 20, 30),
        pair,
        key,
        ring,
        rank=5,
        kv_scales=(1.0, 1.0),
        rope=np.zeros((100, 64), np.float32),
    )
    got = p.host_step(step)
    assert seen["rank"] == 5 and seen["live"] == 3 and seen["ctx"] == [10, 20, 30]
    assert seen["tables"]["t3"][0] is pair and seen["scales"] == {"t3": (1.0, 1.0)}
    assert seen["rope"] == (100, 2, 32)
    for o in host:
        a = got[o.name]
        assert a.shape == tuple(o.shape)
        assert a.dtype == (np.float32 if o.dtype == torch.float32 else np.int32)
        if o.role == "table":
            assert a.reshape(-1)[:4].tolist() == [0, 1, 2, 0]
    w0_tables.HostPack(host).pack(got)
    first = host[0].name
    serve.qsa_host_step = lambda *a, **k: {
        n: v for n, v in build(*a, **k).items() if n != first
    }
    with pytest.raises(wp.W0ProgramError, match=f"{first}: not built"):
        _program(serve).host_step(step)
    with pytest.raises(wp.W0ProgramError, match="rotary dim 48"):
        p.host_step(dataclasses.replace(step, rope=np.zeros((10, 48), np.float32)))


def test_counter_outputs_bound_by_name():
    """Compare's serving counters (c7704f247): ex.fin [256, 128] as the
    rowfinite flags and ex.meta [8, 128] as the meta words, in the call's
    output order; an output of another name is refused."""
    serve = FakeServe()
    jax_fn = serve.jax_fn

    def with_counters(mesh, axis):
        call, form, _ = jax_fn(mesh, axis)
        return call, form, [*OUTPUTS, "ex.fin", "ex.meta"]

    serve.jax_fn = with_counters
    p = _program(serve)
    assert [(o.name, o.role, o.shape) for o in p.spec.outputs[3:]] == [
        ("ex.fin", "rowfinite", (256, 128)),
        ("ex.meta", "meta", (8, 128)),
    ]
    assert wo.check_outputs(p.spec, torch.full((257, 2051), -1, dtype=torch.int32))
    serve.jax_fn = lambda mesh, axis: (*jax_fn(mesh, axis)[:2], [*OUTPUTS, "ex.other"])
    with pytest.raises(wp.W0ProgramError, match="ex.other"):
        _program(serve)


def test_a_call_without_qsa_sink_binds_beside_an_unattached_sink_only():
    """A call returning no qsa.sink builds (the step writes no selection when
    no MTP draft reads it); its bind needs an unattached sink. A call without
    out.mixed is refused."""
    serve = FakeServe()
    jax_fn = serve.jax_fn
    serve.jax_fn = lambda mesh, axis: (
        *jax_fn(mesh, axis)[:2],
        ["out.streams", "out.mixed", "ex.meta"],
    )
    p = _program(serve)
    assert [o.role for o in p.spec.outputs] == ["out_streams", "out_mixed", "meta"]
    sink = torch.full((257, 2051), -1, dtype=torch.int32)
    assert "sink" not in wo.check_outputs(p.spec, sink, unattached_sink=True)
    with pytest.raises(wo.W0BindError, match="one sink output"):
        wo.check_outputs(p.spec, sink)
    serve.jax_fn = lambda mesh, axis: (*jax_fn(mesh, axis)[:2], ["out.streams"])
    with pytest.raises(wp.W0ProgramError, match="needs"):
        _program(serve)


def test_a_build_without_owned_rows_or_at_other_pages_is_refused():
    with pytest.raises(wp.W0ProgramError, match="owned_rows"):
        _program(FakeServe(owned=False))
    with pytest.raises(wp.W0ProgramError, match="engine's pool"):
        _program(FakeServe(pool_pages=1024))


def test_static_tables_by_rank_and_their_layout():
    p = _program()
    t = p.static_tables(torch.device("cpu"), 5)
    assert t["serve:static"][128].item() == 5
    serve = FakeServe()
    base = serve.pack_static
    serve.pack_static = lambda rank: (
        base(rank)
        if rank == 0
        else (base(rank)[0], {"layers": (0, 94), "rank": (256, 1)})
    )
    q = _program(serve)
    with pytest.raises(wp.W0ProgramError, match="lay out unlike"):
        q.static_tables(torch.device("cpu"), 2)


def _expert_model(engine_shapes):
    layers = nn.ModuleList()
    for _ in range(LAYERS):
        layer = nn.Module()
        layer.mlp = nn.Module()
        layer.mlp.experts = nn.Module()
        routed = nn.Module()
        for attr, (shape, dtype) in engine_shapes.items():
            setattr(
                routed,
                attr,
                nn.Parameter(torch.empty(shape, dtype=dtype, device="meta"), False),
            )
        layer.mlp.experts.routed_experts = routed
        layers.append(layer)
    model = nn.Module()
    model.model = nn.Module()
    model.model.layers = layers
    return model


ENGINE_EXPERTS = {
    "w13_weight": ((64, 2560, 1280), torch.float8_e4m3fn),
    "w2_weight": ((64, 640, 2560), torch.float8_e4m3fn),
    "w13_weight_scale_inv": ((64, 1, 1280), torch.float32),
    "w2_weight_scale_inv": ((64, 1, 2560), torch.float32),
}


def test_experts_read_in_place_and_split_inside_the_entry():
    """The engine's w13 [64, 2560, 1280] is Compare's [64, 4, 640, 1280]: the
    entry reshapes each rank's block (the leading, sharded dimension
    unchanged); w2 is taken as it is."""
    p = _program()
    experts = p.expert_tensors(_expert_model(ENGINE_EXPERTS))
    assert len(experts) == 188
    assert p.reshapes["w13:t0#0"] == (64, 4, 640, 1280)
    assert p.reshapes["s13:t3#11"] == (64, 1, 1, 1280)
    assert "w2:t0#0" not in p.reshapes
    fn = p.jax_fn(None, "ep")
    avals = []
    for o in p.spec.operands:
        if o.role == "expert":
            shape, dtype = ENGINE_EXPERTS[
                {
                    "w13": "w13_weight",
                    "w2": "w2_weight",
                    "s13": "w13_weight_scale_inv",
                    "s2": "w2_weight_scale_inv",
                }[o.name.split(":")[0]]
            ]
            dt = jnp.float8_e4m3fn if dtype == torch.float8_e4m3fn else jnp.float32
        else:
            shape = o.shape
            dt = {
                torch.bfloat16: jnp.bfloat16,
                torch.float32: jnp.float32,
                torch.int32: jnp.int32,
                torch.float8_e4m3fn: jnp.float8_e4m3fn,
            }[o.dtype]
        avals.append(jax.ShapeDtypeStruct((8 * shape[0], *shape[1:]), dt))
    out = jax.eval_shape(fn, *avals)
    assert [tuple(o.shape) for o in out] == [(2048, 10240), (2048, 2560), (2056, 2051)]
    (seen,) = p.serve.calls
    names = [o.name for o in p.spec.operands]
    assert seen[names.index("w13:t0#0")][0] == (512, 4, 640, 1280)
    assert seen[names.index("w2:t3#0")][0] == (512, 640, 2560)
    assert seen[names.index("s2:t0#3")][0] == (512, 1, 1, 2560)


def test_experts_taken_as_the_engine_holds_them_when_the_entry_views_them():
    """Compare's StepServe.engine_shape (219804042): w13 declared as the
    engine's [64, 2560, 1280], viewed at the kernel's split inside its own
    entry, so the engine passes it as it is."""
    serve = FakeServe()

    def engine_shape(name):
        shape = tuple(serve.shapes[name][0])
        if name.startswith("w13:") and len(shape) == 4:
            return (shape[0], shape[1] * shape[2], shape[3])
        return shape

    serve.engine_shape = engine_shape
    p = _program(serve)
    p.expert_tensors(_expert_model(ENGINE_EXPERTS))
    assert "w13:t0#0" not in p.reshapes
    assert p.kernel_shape(next(o for o in p.spec.operands if o.name == "w13:t0#0"))[
        0
    ] == (
        64,
        2560,
        1280,
    )


def test_experts_not_readable_in_place_are_refused():
    p = _program()
    bad = dict(ENGINE_EXPERTS)
    bad["w13_weight"] = ((32, 5120, 1280), torch.float8_e4m3fn)
    with pytest.raises(wp.W0ProgramError, match="not readable in place"):
        p.expert_tensors(_expert_model(bad))


def _tensors(rank, members=None):
    return SimpleNamespace(
        rank=rank,
        get=lambda name, r: np.zeros(2, np.float32),
        members=members
        or (lambda dcp: (rank % dcp, [rank // dcp * dcp + s for s in range(dcp)])),
    )


def _cpu_model():
    model = nn.Module()
    model.p = nn.Parameter(torch.zeros(1), requires_grad=False)
    model.model = nn.Module()
    model.model.layers = nn.ModuleList([nn.Module() for _ in range(LAYERS)])
    for i in range(LAYERS):
        model.model.layers[i].self_attn = nn.Module()
    return model


def test_packed_weights_laid_on_the_device_and_members_checked():
    serve = FakeServe(folds=True)
    p = _program(serve)
    p.members = lambda c, rank: (rank % 4, [rank // 4 * 4 + s for s in range(4)])
    seen = []
    p.check_win = lambda got, attn, tensors, folds: seen.append(sorted(folds)) or 12
    got = p.pack_weights(_cpu_model(), _tensors(6))
    assert seen == [["t3"]] and p.win_checked == 12
    assert len(got) == 28
    w = got["win:t3"]
    assert w.dtype == torch.bfloat16 and float(w.reshape(-1)[0]) == 6.0
    assert got["gdn_par"].dtype == torch.float32
    assert all(t._base is None for t in got.values())
    # Compare's members for the rank differ from the engine's group order.
    p.members = lambda c, rank: (rank % 4, [5, 4, 6, 7])
    with pytest.raises(wp.W0ProgramError, match="DCP members"):
        p.pack_weights(_cpu_model(), _tensors(6))


def test_program_file_and_snapshot_checks(tmp_path):
    f = tmp_path / "w0.json"
    f.write_text(json.dumps({"root": "/r", "rev": "abc", "plan": "p.json"}))
    with pytest.raises(wp.W0ProgramError, match="missing"):
        wp.ProgramFile.read(str(f))
    f.write_text(
        json.dumps({"root": "/r", "rev": "abc", "plan": "p.json", "step": "s"})
    )
    assert wp.ProgramFile.read(str(f)) == wp.ProgramFile("/r", "abc", "p.json", "s")
    f.write_text(
        json.dumps(
            {
                "root": "/r",
                "rev": "abc",
                "plan": "p.json",
                "step": "s",
                "walk_snap": "abc",
                "walk_order": [0, 1, 6, 7, 2, 3, 4, 5],
            }
        )
    )
    assert wp.ProgramFile.read(str(f)).walk_order == (0, 1, 6, 7, 2, 3, 4, 5)
    with pytest.raises(wp.W0ProgramError, match="no bottomup"):
        wp.import_snapshot(str(tmp_path), "abc")
    (tmp_path / "bottomup").mkdir()
    (tmp_path / "REV").write_text("def1234\n")
    with pytest.raises(wp.W0ProgramError, match="REV"):
        wp.import_snapshot(str(tmp_path), "abc")
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"steps": [{"name": "s", "config": {"rows": 256}}]}))
    assert wp.plan_config(str(plan), "s") == {"rows": 256}
    with pytest.raises(wp.W0ProgramError, match="no step"):
        wp.plan_config(str(plan), "t")


def test_plan_naming_an_absolute_path_is_refused_by_name(tmp_path):
    """The plan's inputs are named relative to the workspace root; the load
    refuses a step config naming an absolute path, each entry by name."""
    plan = tmp_path / "plan.json"
    cfg = {
        "rows": 256,
        "l3_spec": "/home/u/workspace/tmp/v2-compare/n64th/spec.json.pack",
        "parts": [{"dir": "tmp/v2-compare/plants/p3/n64"}, {"dir": "~/w/x"}],
    }
    plan.write_text(json.dumps({"steps": [{"name": "s", "config": cfg}]}))
    with pytest.raises(wp.W0ProgramError, match=r"\['l3_spec', 'parts\[1\].dir'\]"):
        wp.plan_config(str(plan), "s")
    cfg["l3_spec"] = "tmp/v2-compare/n64th/spec.json.pack"
    cfg["parts"][1]["dir"] = "tmp/w/x"
    plan.write_text(json.dumps({"steps": [{"name": "s", "config": cfg}]}))
    assert wp.plan_config(str(plan), "s") == cfg


def test_program_root_is_required(monkeypatch, tmp_path):
    monkeypatch.delenv("TPU_MK_PROGRAM_ROOT", raising=False)
    with pytest.raises(wp.W0ProgramError, match="TPU_MK_PROGRAM_ROOT is not set"):
        wp.program_root()
    monkeypatch.setenv("TPU_MK_PROGRAM_ROOT", str(tmp_path / "none"))
    with pytest.raises(wp.W0ProgramError, match="not a directory"):
        wp.program_root()
    monkeypatch.setenv("TPU_MK_PROGRAM_ROOT", str(tmp_path))
    assert wp.program_root() == str(tmp_path)


def test_one_store_resolved_under_two_roots(tmp_path, monkeypatch):
    """One program file and one store, named relative to the workspace root,
    resolve under the VM's root and under a pod's mount of the same tree
    (another path), and bind the same module."""
    import shutil

    monkeypatch.setenv("LIBTPU_INIT_ARGS", " ".join(FLAGS))
    vm = tmp_path / "vm" / "workspace"
    store = vm / "tmp" / "v2-compare" / "cmp-w0serve" / "data" / "store"
    store.mkdir(parents=True)
    side, key = _store(store, _program(), flags=FLAGS)
    prog = vm / "tmp" / "w0.json"
    prog.write_text(
        json.dumps(
            {
                "root": "tmp/v2-compare/cmp-w0serve/snap/630806cc1",
                "rev": "630806cc1",
                "plan": "tmp/v2-compare/cmp-w0serve/plans/w0s.json",
                "step": "w0s-eng",
                "module": f"tmp/v2-compare/cmp-w0serve/data/store/{key}.json",
            }
        )
    )
    pod = tmp_path / "mnt" / "workspace"
    shutil.copytree(vm, pod)
    bound = []
    for root in (vm, pod):
        conf = wp.ProgramFile.read(str(root / "tmp" / "w0.json"), str(root))
        assert conf.module == str(
            root / "tmp/v2-compare/cmp-w0serve/data/store" / f"{key}.json"
        )
        assert conf.plan.startswith(str(root)) and conf.root.startswith(str(root))
        p = _program(module=conf.module)
        bound.append((p.module, p.side["key"], [o.name for o in p.spec.operands]))
    assert bound[0][1] == bound[1][1] == key
    assert bound[0][2] == bound[1][2]
    assert bound[0][0].startswith(str(vm)) and bound[1][0].startswith(str(pod))


def test_write_set_kv_class_as_paired_planes():
    serve = FakeServe()
    base = serve.write_set()
    base[1] = {
        "class": "qsa_kv",
        "operand": "qsa_pool",
        "span_rows": 1,
        "regions": None,
    }
    serve.write_set = lambda: base
    p = _program(serve)
    assert p.spec.span_classes[1] == dataclasses.replace(
        wi.kv_span_class(), operand="qsa_pool"
    )
    # A single qsa_kvrow table (one pair's) is no source: the arm refuses the
    # class; the keys class has no row rule at all.
    assert p.kv_source is None
    with pytest.raises(RuntimeError, match=r"\['qsa_kv', 'qsa_keys'\]"):
        w0_step.check_spec(p.spec, _binding(), 384, 16, "shadow")
    # Compare's per-owner KV tables: qsa_kvrow stacked a block a pair.
    serve.table_lens["qsa_kvrow"] = 6 * 257
    p = _program(serve)
    assert p.kv_source == w0_tables.KvSource("qsa_kvrow", "qsa_kvn", 6, 512)
    with pytest.raises(RuntimeError, match=r"\['qsa_keys'\]"):
        w0_step.check_spec(p.spec, _binding(), 384, 16, "shadow", p.kv_source)


def test_key_source_where_the_per_owner_key_and_ring_tables_are_laid():
    """qsa_keys binds a source only where both table sets carry their
    per-layer ring tables (the per-owner layout: qsai_ctab a block an owner
    group), with the DCP world of the paired KV class."""
    serve = FakeServe()
    base = serve.write_set()
    base[1] = dict(base[1], span_rows=1, dcp_world=4, page_tokens=512)
    serve.write_set = lambda: base
    p = _program(serve)
    assert p.key_source is None  # this operand list has no qsai_rtab / qsai_wrtab
    for name, words in (("qsai_rtab", 12 * 32), ("qsai_wrtab", 12 * 32)):
        serve.step_names.append(name)
        serve.table_lens[name] = words
        at = next(i for i, f in enumerate(serve.form) if f[0] == "qsai_ctab")
        serve.form.insert(at + 1, (name, "table", [name]))
    serve.table_lens["qsai_ctab"] = 2 * 1952
    serve.table_lens["qsai_wctab"] = 2 * 1936
    serve.table_lens["qsa_kvrow"] = 6 * 257
    p = _program(serve)
    src = p.key_source
    assert src.layers == 12 and src.world == 4
    assert [t.ctab for t in src.sets] == ["qsai_ctab", "qsai_wctab"]
    assert [t.rtab for t in src.sets] == ["qsai_rtab", "qsai_wrtab"]
    assert src.capacity({o.name: o.shape for o in p.spec.operands}) > 0
    spec = dataclasses.replace(p.spec, in_place=())
    w0_step.check_spec(spec, _binding(), 384, 16, "shadow", p.kv_source, src)


def test_stored_ex_fin_needs_its_liveness_form(tmp_path, monkeypatch):
    """Flash Ruling 148 L711: a stored module that returns ex.fin states the
    value its write carries for the engine to check (fin_live); without it
    the module is refused, and with it the program carries the form."""
    monkeypatch.setenv("LIBTPU_INIT_ARGS", " ".join(FLAGS))
    side, _ = _store(tmp_path, _program(), flags=FLAGS)
    assert _program(module=side).fin_live is None
    with open(side) as fh:
        d = json.load(fh)
    d["outputs"] = [*d["outputs"], "ex.fin", "ex.meta"]
    with open(side, "w") as fh:
        json.dump(d, fh)
    with pytest.raises(wp.W0ProgramError, match="states no fin_live form"):
        _program(module=side)
    d[wp.FIN_LIVE_KEY] = {"form": "live_mask", "lane": 1}
    (k,) = wp.module_kernels(_STORED)
    d[wp.LANE_WRITERS_KEY] = [
        {"output": "ex.fin", "lane": 1, "kernel": k["name"], "sha256": k["sha256"]}
    ]
    with open(side, "w") as fh:
        json.dump(d, fh)
    assert _program(module=side).fin_live == w0_check.FinLive(lane=1, form="live_mask")


def test_derived_write_set_from_the_sidecar(tmp_path, monkeypatch):
    """Ruling 141 L670: the stored module's derived write set (the sidecar's
    operands written in place, with the roles it names) is the spec's
    in_place; a pool operand no save class names (a draft pool) is left
    unsaved, and so is the set of a sidecar without one."""
    monkeypatch.setenv("LIBTPU_INIT_ARGS", " ".join(FLAGS))
    side, _ = _store(tmp_path, _program(), flags=FLAGS)
    assert _program(module=side).spec.in_place is None
    with open(side) as fh:
        d = json.load(fh)
    pools = ("gdn_pool", "qsa_pool", "qsai_cpool", "dqsa_pool")
    d["roles"] = {n: ["pool", ["t0", "gdn"]] for n in pools}
    d["roles"]["qsai_tcflag"] = ["scratch", "flag"]
    d[wp.DERIVED_WRITE_SET] = [
        ["gdn_pool", 17920],
        {"operand": "qsa_pool", "rows": 234},
    ]
    d[wp.DERIVED_WRITE_SET] += [["qsai_cpool", 6392], ["qsai_tcflag", 1]]
    with open(side, "w") as fh:
        json.dump(d, fh)
    p = _program(module=side)
    assert p.spec.in_place == (
        ("gdn_pool", "pool"),
        ("qsa_pool", "pool"),
        ("qsai_cpool", "pool"),
        ("qsai_tcflag", "scratch"),
    )
    assert w0_step.unsaved_in_place(p.spec) == []
    d[wp.DERIVED_WRITE_SET].append(["dqsa_pool", 128])
    with open(side, "w") as fh:
        json.dump(d, fh)
    assert w0_step.unsaved_in_place(_program(module=side).spec) == [
        "dqsa_pool (a pool operand of no save class)"
    ]


def _store(tmp_path, p, *, flags, change=None, key=None):
    """A sidecar as Compare's store (tools/store.py) writes it, from the
    program's own view."""
    order = [arg for arg, _, _ in p.form]
    inputs = p.serve.export_key_inputs("630806cc1", flags=flags, order=order)
    inputs["call_form"] = []
    for (arg, role, names), o in zip(p.form, p.spec.operands):
        shape, dtype = p.kernel_shape(o)
        inputs["call_form"].append(
            {
                "arg": arg,
                "role": role,
                "operands": names,
                "shape": list(shape),
                "dtype": dtype,
            }
        )
    inputs["static_layout"] = {n: list(v) for n, v in p.layout.items()}
    inputs.update(wp.process_fields())
    if change:
        change(inputs)
    key = key or _export_key(inputs)
    side = {
        "key": key,
        "inputs": inputs,
        "outputs": [o.name for o in p.spec.outputs],
        "out_avals": [
            [[8 * o.shape[0], *o.shape[1:]], wp.TORCH_NP[o.dtype]]
            for o in p.spec.outputs
        ],
        "fill_spec": p.fill,
        "write_set": p.serve.write_set(),
        "kernels": [dict(k, async_starts=0) for k in wp.module_kernels(_STORED)],
    }
    (tmp_path / f"{key}.json").write_text(json.dumps(side))
    (tmp_path / f"{key}.mlirbc").write_bytes(_STORED)
    packs = np.stack([p.serve.pack_static(r)[0] for r in p.ranks])
    np.save(tmp_path / f"{key}.static.npy", packs)
    return str(tmp_path / f"{key}.json"), key


FLAGS = ["--xla_tpu_a=1", "--xla_tpu_b=2"]


def test_stored_module_key_checked_against_the_engine(tmp_path, monkeypatch):
    monkeypatch.setenv("LIBTPU_INIT_ARGS", " ".join(reversed(FLAGS)))
    side, key = _store(tmp_path, _program(), flags=FLAGS)
    p = _program(module=side)
    assert p.spec.export_key == key and p.module == str(tmp_path / f"{key}.mlirbc")
    # (the zero word and the experts at the module's form: the call form
    # carries Compare's shapes and dtypes)
    with open(side) as fh:
        form = json.load(fh)["inputs"]["call_form"]
    assert any(c["arg"] == "w13:t0#0" for c in form)


@pytest.mark.parametrize(
    "change, field",
    [
        (lambda i: i.update(rev="25aa2657a"), "rev"),
        (lambda i: i["config"].update(pool_pages=1024), "config"),
        (lambda i: i["call_form"][1].update(shape=[1024, 512, 1, 4, 256]), "call_form"),
        (lambda i: i.update(flags=["--xla_tpu_a=1"]), "flags"),
        (lambda i: i.update(jax="0.0.1"), "jax"),
    ],
)
def test_stored_module_from_another_program_is_refused(
    tmp_path, monkeypatch, change, field
):
    monkeypatch.setenv("LIBTPU_INIT_ARGS", " ".join(FLAGS))
    side, _ = _store(tmp_path, _program(), flags=FLAGS, change=change)
    with pytest.raises(wp.W0ProgramError, match=f"'{field}'"):
        _program(module=side)


def test_flags_compared_as_libtpu_takes_them(tmp_path, monkeypatch):
    """A later value of a flag replaces an earlier one, on both sides."""
    monkeypatch.setenv("LIBTPU_INIT_ARGS", "--xla_tpu_b=1 --xla_tpu_a=1 --xla_tpu_b=2")
    side, _ = _store(tmp_path, _program(), flags=FLAGS)
    assert _program(module=side).module
    monkeypatch.setenv("LIBTPU_INIT_ARGS", "--xla_tpu_a=1 --xla_tpu_b=2 --xla_tpu_b=3")
    with pytest.raises(
        wp.W0ProgramError,
        match=r"only the engine runs: \['--xla_tpu_b=3'\], only the module's: "
        r"\['--xla_tpu_b=2'\]",
    ):
        _program(module=side)


def test_dump_flags_left_out_of_the_flags_checked(tmp_path, monkeypatch):
    """XLA's dump flags write files and change no program: a process that
    dumps still matches a module keyed without them."""
    monkeypatch.setenv(
        "LIBTPU_INIT_ARGS",
        " ".join(FLAGS) + " --xla_dump_to=/tmp/d --xla_dump_hlo_module_re=model_w0",
    )
    assert wp.libtpu_flags() == sorted(FLAGS)
    side, _ = _store(tmp_path, _program(), flags=FLAGS)
    assert _program(module=side).module


def test_process_fields_recorded_and_compared(tmp_path, monkeypatch):
    """The fori patch and CMP_TARGET_HARDWARE (Ruling 137 L648, L651): a key
    without them is refused, and each must equal the process's."""
    monkeypatch.setenv("LIBTPU_INIT_ARGS", " ".join(FLAGS))
    monkeypatch.setenv("CMP_TARGET_HARDWARE", "v7x-2x2x1")
    side, _ = _store(tmp_path, _program(), flags=FLAGS)
    assert _program(module=side).module
    fori = wp.fori_patch_applied()
    for change, match in [
        (lambda i: i.pop("fori_patch"), "fori_patch: absent"),
        (lambda i: i.pop("cmp_target_hardware"), "cmp_target_hardware: absent"),
        (lambda i: i.update(fori_patch=not fori), f"the process's {fori!r}"),
        (lambda i: i.update(cmp_target_hardware="v6e"), "the module's 'v6e'"),
    ]:
        side, _ = _store(tmp_path, _program(), flags=FLAGS, change=change)
        with pytest.raises(wp.W0ProgramError, match=match):
            _program(module=side)
    monkeypatch.setenv("CMP_TARGET_HARDWARE", "v6e")
    side, _ = _store(tmp_path, _program(), flags=FLAGS)
    monkeypatch.setenv("CMP_TARGET_HARDWARE", "v7x-2x2x1")
    with pytest.raises(wp.W0ProgramError, match="cmp_target_hardware"):
        _program(module=side)


def test_stored_module_bound_without_a_build(tmp_path, monkeypatch):
    """With a stored module the call form, outputs, fill spec, write set,
    static layout and static packs are the store's (the step declared only,
    no host tables built); the call runs the stored module."""
    monkeypatch.setenv("LIBTPU_INIT_ARGS", " ".join(FLAGS))
    side, key = _store(tmp_path, _program(), flags=FLAGS)
    serve = FakeServe()

    def built(*a):
        raise AssertionError("a stored module's step is not built")

    for name in ("jax_fn", "fill_spec", "write_set", "pack_static", "engine_shape"):
        setattr(serve, name, built)
    p = _program(serve, module=side)
    q = _program()
    assert p.form == q.form and p.spec.operands == q.spec.operands
    assert p.spec.outputs == q.spec.outputs
    assert p.spec.span_classes == q.spec.span_classes
    assert p.spec.gdn_fill == q.spec.gdn_fill
    seen = {}

    def stored(module, got, axis, ranks):
        seen.update(module=module, key=got["key"], axis=axis, ranks=ranks)
        return lambda *args: tuple(str(a.dtype) for a in args)

    monkeypatch.setattr(wp, "stored_call", stored)
    names = [arg for arg, _, _ in p.form]
    args = [jnp.zeros((8,), jnp.int32) for _ in names]
    dtypes = p.jax_fn(None, "d")(*args)
    assert seen == dict(
        module=str(tmp_path / f"{key}.mlirbc"), key=key, axis="d", ranks=8
    )
    assert len(dtypes) == len(names)
    assert p.static_tables(torch.device("cpu"), 3)["serve:static"][128].item() == 3
    # A store holding rank 0's pack alone (tools/store.py) serves rank 0 only.
    packs = tmp_path / f"{key}.static.npy"
    np.save(packs, np.load(packs)[0])
    assert p.static_tables(torch.device("cpu"), 0)["serve:static"][128].item() == 0
    with pytest.raises(wp.W0ProgramError, match="rank 0's static pack alone"):
        p.static_tables(torch.device("cpu"), 3)
    np.save(packs, np.zeros((8, 128), np.int32))
    with pytest.raises(wp.W0ProgramError, match="lay out unlike"):
        p.static_tables(torch.device("cpu"), 3)


def test_stored_call_form_gives_table_dtypes_and_lane_operands(tmp_path, monkeypatch):
    """A stored step table takes the call form's dtype (qsa_f32 float32), and
    an operand the step's inputs do not list (a SparseCore lane operand such
    as qsai_tklen) takes the call form's shape and dtype."""
    monkeypatch.setenv("LIBTPU_INIT_ARGS", " ".join(FLAGS))

    def change(i):
        for c in i["call_form"]:
            if c["arg"] == "qsa_f32":
                c["dtype"] = "float32"

    side, _ = _store(tmp_path, _program(), flags=FLAGS, change=change)
    serve = FakeServe()
    (lane,) = [x for x in serve.inputs if x[0] == "qsa_trq"]
    serve.inputs.remove(lane)
    with open(side) as fh:
        stored = json.load(fh)
    stored["inputs"]["avals"].pop("qsa_trq")
    stored["key"] = _export_key(stored["inputs"])
    side2 = tmp_path / f"{stored['key']}.json"
    side2.write_text(json.dumps(stored))
    (tmp_path / f"{stored['key']}.mlirbc").write_bytes(_STORED)
    p = _program(serve, module=str(side2))
    ops = {o.name: o for o in p.spec.operands}
    assert ops["qsa_f32"].dtype == torch.float32
    assert (tuple(ops["qsa_trq"].shape), ops["qsa_trq"].dtype) == (
        tuple(lane[1]),
        torch.float32,
    )
    with pytest.raises(wp.W0ProgramError, match="neither an input"):
        _program(serve)


def _exported(fn, avals):
    from jax import export

    return export.export(jax.jit(fn), platforms=("cpu",))(*avals)


def test_stored_call_runs_the_stored_module_at_the_call_form(tmp_path):
    """The lowered module alone (Exported.mlir_module_serialized) called in
    the call form: an argument the module dropped is passed over, and a
    module whose signature differs from the call form is refused."""
    from jax.sharding import AbstractMesh, Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    sh = NamedSharding(AbstractMesh((1,), ("d",)), P("d"))

    def step(*args):
        a, _unread, b = args
        return a * 2 + b.astype(jnp.int32), jnp.sum(a, axis=1, keepdims=True)

    form = [((4, 8), "int32"), ((2,), "uint32"), ((4, 8), "bfloat16")]
    avals = [jax.ShapeDtypeStruct(s, jnp.dtype(d), sharding=sh) for s, d in form]
    exp = _exported(step, avals)
    assert exp.module_kept_var_idx == (0, 2)
    module = tmp_path / "k.mlirbc"
    module.write_bytes(exp.mlir_module_serialized)
    side = {
        "inputs": {
            "call_form": [
                {"arg": f"a{i}", "shape": list(s), "dtype": d}
                for i, (s, d) in enumerate(form)
            ]
        },
        "out_avals": [[list(a.shape), str(a.dtype)] for a in exp.out_avals],
    }
    call = wp.stored_call(str(module), side, "d", 1, platforms=("cpu",))
    a = jnp.arange(32, dtype=jnp.int32).reshape(4, 8)
    z = jnp.zeros((2,), jnp.uint32)
    b = jnp.ones((4, 8), jnp.bfloat16)
    mesh = Mesh(np.array(jax.devices()[:1]), ("d",))
    s = NamedSharding(mesh, P("d"))
    got = jax.jit(call, in_shardings=(s,) * 3, out_shardings=(s, s))(a, z, b)
    for g, w in zip(got, step(a, z, b)):
        assert np.array_equal(np.asarray(g), np.asarray(w))
    wrong = dict(side, out_avals=[[[4, 9], "int32"], side["out_avals"][1]])
    with pytest.raises(wp.W0ProgramError, match="results"):
        wp.stored_call(str(module), wrong, "d", 1, platforms=("cpu",))
    calls = side["inputs"]["call_form"]
    wrong = dict(
        side,
        inputs={"call_form": [*calls[:2], dict(calls[2], dtype="float32")]},
    )
    with pytest.raises(wp.W0ProgramError, match="argument 2"):
        wp.stored_call(str(module), wrong, "d", 1, platforms=("cpu",))


def test_rank_order_from_the_stored_module_and_checked(tmp_path, monkeypatch):
    """The order the build laid its rank statics for (Ruling 130 L608):
    identity for a build before the rule, the config's, and the stored
    module's, which must equal what the engine's own build says."""
    monkeypatch.setenv("LIBTPU_INIT_ARGS", " ".join(FLAGS))
    assert _program().rank_order == tuple(range(8))
    tpu7x = [0, 1, 6, 7, 2, 3, 4, 5]
    serve = FakeServe()
    serve.cfg = dict(serve.cfg, mesh_order=tpu7x)
    assert _program(serve).rank_order == tuple(tpu7x)
    # StepServe.rank_order() (8b33b0570) where the build has it.
    other = FakeServe()
    other.rank_order = lambda: [1, 0, 2, 3, 4, 5, 6, 7]
    assert _program(other).rank_order == (1, 0, 2, 3, 4, 5, 6, 7)

    def order(i):
        i["rank_order"] = tpu7x

    side, _ = _store(tmp_path, _program(serve), flags=FLAGS, change=order)
    assert _program(serve, module=side).rank_order == tuple(tpu7x)
    # A module stored for identity is refused by an engine build for tpu7x.
    side, _ = _store(
        tmp_path,
        _program(serve),
        flags=FLAGS,
        change=lambda i: i.update(rank_order=list(range(8))),
    )
    with pytest.raises(wp.W0ProgramError, match="'rank_order'"):
        _program(serve, module=side)


def test_stored_module_key_and_file_checked(tmp_path, monkeypatch):
    monkeypatch.setenv("LIBTPU_INIT_ARGS", " ".join(FLAGS))
    side, _ = _store(tmp_path, _program(), flags=FLAGS, key="0" * 24)
    with pytest.raises(wp.W0ProgramError, match="not export_key of its inputs"):
        _program(module=side)
    side, key = _store(tmp_path, _program(), flags=FLAGS)
    os.rename(tmp_path / f"{key}.mlirbc", tmp_path / "moved.mlirbc")
    with pytest.raises(wp.W0ProgramError, match="missing"):
        _program(module=side)


def test_check_win_reads_each_layers_packed_columns(monkeypatch):
    """The adapter's win check walks each folding kind's layers in ordinal
    order with the rank's DCP place and group, Compare's column blocks and
    the engine's rows."""
    from vllm_torchtpu.runner import w0_weights as ww

    serve = FakeServe(folds=True)
    serve.db.qcfgs["t3"] = SimpleNamespace(world=4, heads=2, hd=4)
    serve.layers_by_kind = {"t3": [3, 7]}
    p = _program(serve)
    p.win_columns = lambda c, place: [
        ("gate", 0, 8, ("q_proj", (place + 1) % 4, "gate"))
    ]
    calls = []

    def check(raw, blocks, rows, layer):
        calls.append((raw.shape, blocks[0][3][1], layer))
        return len(blocks)

    monkeypatch.setattr(ww, "check_raw_columns", check)
    monkeypatch.setattr(ww, "win_sources", lambda *a: None)
    got = {"win:t3": np.zeros((2, 3, 2560, 16), np.float32)}
    tensors = _tensors(6)
    attn = {3: None, 7: None}
    assert p.check_win(got, attn, tensors, {"t3": 4}) == 2
    # A snapshot whose DecodeBuild has no in_defer: the N-blocks in column order.
    assert calls == [((2560, 48), 3, 3), ((2560, 48), 3, 7)]


# One QSA layer's in-projection of 100 columns at tn 16, its column blocks as
# Compare's qsa_win_columns names them, and the index's columns [48, 72).
WIN_TN, WIN_N = 16, 100
WIN_BLOCKS = [
    ("q", 0, 16, ("q_proj", "own", "query")),
    ("g", 16, 16, ("q_proj", "own", "gate")),
    ("k", 32, 8, ("k_proj", "own", "kv head")),
    ("v", 40, 8, ("v_proj", "own", "kv head")),
    ("iqk", 48, 24, ("index_qk_proj", "own", "index")),
    ("gate1", 72, 16, ("q_proj", 1, "gate")),
    ("gate2", 88, 12, ("q_proj", 2, "gate")),
]
# Compare's in_col_slabs (its rule, for the test): the N-blocks that hold a
# column the index reads first, then the others, each group in column order.
WIN_COLUMNS = tuple((c, min(WIN_TN, WIN_N - c)) for c in range(0, WIN_N, WIN_TN))
WIN_SLABS = WIN_COLUMNS[3:5] + WIN_COLUMNS[:3] + WIN_COLUMNS[5:]


def _win_raws():
    """Each layer's raw in-projection [hidden, N], bf16-exact."""
    rng = np.random.default_rng(11)
    return {
        li: rng.standard_normal((2560, WIN_N))
        .astype(ml_dtypes.bfloat16)
        .astype(np.float32)
        for li in (3, 7)
    }


def _win_operand(raws, runs):
    """``win:t3`` over layers 3 and 7: slab ``j`` holds raw columns
    ``runs[j]``, padded to tn (Compare's DenseC.operand under col_slabs, and
    its column order where ``runs`` are the blocks in column order)."""
    return np.stack(
        [
            np.stack(
                [
                    np.pad(raws[li][:, c : c + w], ((0, 0), (0, WIN_TN - w)))
                    for c, w in runs
                ]
            )
            for li in (3, 7)
        ]
    )


def _win_program(monkeypatch, raws, defer):
    """The adapter over a snapshot whose DENSE in_defer is ``defer`` (``None``:
    a DecodeBuild without in_defer), the engine's rows of each column block
    read from ``raws``."""
    from vllm_torchtpu.runner import w0_weights as ww

    serve = FakeServe(folds=True)
    serve.db.qcfgs["t3"] = SimpleNamespace(world=4, heads=2, hd=4)
    serve.layers_by_kind = {"t3": [3, 7]}
    if defer is not None:
        serve.db.dense = {"tn_in_qsa": WIN_TN}
        serve.db.in_defer = lambda c: bool(defer)

        def in_slabs(c, tn):
            assert (c, tn) == ("t3", WIN_TN)
            return WIN_SLABS, 2

        serve.db.in_slabs = in_slabs
    p = _program(serve)
    p.win_columns = lambda c, place: WIN_BLOCKS
    monkeypatch.setattr(ww, "win_sources", lambda t, a, li, *rest: _win_rows(raws[li]))
    return p


def _win_rows(raw):
    by = {source: (col, width) for _n, col, width, source in WIN_BLOCKS}

    def rows(source):
        col, width = by[source]
        return raw[:, col : col + width].T

    return rows


def test_check_win_reads_the_in_defer_operand_at_its_slabs_others_in_column_order(
    monkeypatch,
):
    """From one raw in-projection: under DENSE in_defer the operand holds its
    N-blocks in in_slabs' order (the index's blocks first) and the check
    reads each at its column run; under in_defer 0, or a snapshot without
    in_defer, the operand is in column order and is read so."""
    raws = _win_raws()
    tensors, attn = _tensors(6), {3: None, 7: None}
    defer_op = _win_operand(raws, WIN_SLABS)
    column_op = _win_operand(raws, WIN_COLUMNS)
    assert not np.array_equal(defer_op, column_op)
    p = _win_program(monkeypatch, raws, defer=1)
    assert p.check_win({"win:t3": defer_op}, attn, tensors, {"t3": 4}) == 14
    assert p.win_reader("t3", 2560)[1] == "at in_slabs' column runs from " + str(
        [48, 64, 0, 16, 32, 80, 96]
    )
    for defer in (0, None):
        p = _win_program(monkeypatch, raws, defer=defer)
        assert p.check_win({"win:t3": column_op}, attn, tensors, {"t3": 4}) == 14
        assert p.win_reader("t3", 2560)[1] == "in column order"


def test_check_win_column_order_reading_of_the_in_defer_operand_fails(monkeypatch):
    """Control: the in_defer operand read in column order (the check before
    it read in_slabs) finds the index's block where the queries are."""
    from vllm_torchtpu.runner import w0_weights as ww

    raws = _win_raws()
    tensors, attn = _tensors(6), {3: None, 7: None}
    defer_op = _win_operand(raws, WIN_SLABS)
    p = _win_program(monkeypatch, raws, defer=0)
    with pytest.raises(
        ww.W0WeightError,
        match=r"layer 3: win columns \[0, 16\) \(q, .*\(win:t3 read in column order\)",
    ):
        p.check_win({"win:t3": defer_op}, attn, tensors, {"t3": 4})
    with pytest.raises(ww.W0WeightError, match=r"win columns \[0, 16\) \(q, "):
        ww.check_win_columns(defer_op[0], WIN_BLOCKS, _win_rows(raws[3]), 2560, 3)


@pytest.mark.parametrize(
    "layer, slab, col, block",
    [
        (0, 4, 3, r"\[32, 40\) \(k"),
        (1, 6, 1, r"\[88, 100\) \(gate2"),
        (0, 0, 15, r"\[48, 72\) \(iqk"),
    ],
)
def test_check_win_catches_an_altered_slab_of_the_in_defer_operand(
    monkeypatch, layer, slab, col, block
):
    """One element of one N-block of the in_defer operand altered: the check
    names the column block that holds it at its layer."""
    from vllm_torchtpu.runner import w0_weights as ww

    raws = _win_raws()
    defer_op = _win_operand(raws, WIN_SLABS)
    defer_op[layer, slab, 5, col] += 1.0
    p = _win_program(monkeypatch, raws, defer=1)
    li = (3, 7)[layer]
    with pytest.raises(ww.W0WeightError, match=rf"layer {li}: win columns {block}"):
        p.check_win({"win:t3": defer_op}, {3: None, 7: None}, _tensors(6), {"t3": 4})


def test_check_win_reads_by_win_raw_where_the_snapshot_has_it(monkeypatch):
    """A StepServe with win_raw (Compare's reader of the operand at its
    blocks' column runs) is read by it, ahead of in_defer and in_slabs."""
    from vllm_torchtpu.runner import w0_weights as ww

    raws = _win_raws()
    defer_op = _win_operand(raws, WIN_SLABS)
    p = _win_program(monkeypatch, raws, defer=None)
    p.serve.db.in_defer = lambda c: pytest.fail("in_defer read beside win_raw")
    reads = []

    def win_raw(c, op):
        reads.append((c, op.shape))
        return ww.raw_columns(op, 2560, WIN_SLABS)

    p.serve.win_raw = win_raw
    assert (
        p.check_win({"win:t3": defer_op}, {3: None, 7: None}, _tensors(6), {"t3": 4})
        == 14
    )
    assert reads == [("t3", (7, 2560, WIN_TN))] * 2


def test_fills_follow_the_fill_spec_and_a_new_lane_operand_is_host_filled():
    """Compare's fill spec names each per-step operand's rule: gdn_fill is
    the engine's device fill; the QSA host builder's tables and a SparseCore
    lane operand with a rule of its own (qsai_tklen) are host-filled, their
    rules kept; the bind refuses them until a host builder exists."""
    serve = FakeServe()
    serve.inputs.append(("qsai_tklen", [256], "int32"))
    serve.shapes["qsai_tklen"] = ([256], "int32")
    serve.form.insert(3, ("qsai_tklen", "step", ["qsai_tklen"]))
    base = serve.fill_spec(0)
    base["tables"] = {
        "gdn_page": {"rule": "gdn_fill"},
        "qsa_req": {"rule": "qsa host builder"},
    }
    base["operands"] = {"qsai_tklen": {"rule": "index lengths from ctx"}}
    serve.fill_spec = lambda rank: base
    p = _program(serve)
    fills = {o.name: o.fill for o in p.spec.operands if o.role in ("table", "step")}
    assert fills["gdn_page"] == wi.FILL_DEVICE and fills["gdn_nreq"] == wi.FILL_DEVICE
    assert fills["qsa_req"] == wi.FILL_HOST and fills["qsai_tklen"] == wi.FILL_HOST
    assert p.fill_rules["qsai_tklen"] == "index lengths from ctx"
    assert p.fill_rules["gdn_nreq"] is None
    with pytest.raises(wo.W0BindError, match="host-filled"):
        wo.check_fills(p)


def test_load_passes_the_engines_mesh_order_into_the_build(tmp_path, monkeypatch):
    """A laid snapshot whose serve_config takes mesh_order gets the engine's
    order; one before the rank-order rule is refused for a non-identity
    engine order. The program file names its paths relative to the
    workspace root (TPU_MK_PROGRAM_ROOT), and a serve_config that takes the
    root gets it. (A stand-in bottomup package, not Compare's.)"""
    import sys

    monkeypatch.setenv("TPU_MK_PROGRAM_ROOT", str(tmp_path))

    def lay(root, takes_order):
        pkg = root / "bottomup"
        (pkg / "compose").mkdir(parents=True)
        (pkg / "core").mkdir()
        for d in (pkg, pkg / "compose", pkg / "core"):
            (d / "__init__.py").write_text("")
        (pkg / "core" / "emit.py").write_text(
            "def table_len(n):\n    return max(int(n), 2)\n"
        )
        arg = ", mesh_order=None, root=None" if takes_order else ""
        set_ = (
            "    c['mesh_order'] = mesh_order\n    SEEN['root'] = root\n"
            if takes_order
            else ""
        )
        (pkg / "compose" / "step_serve.py").write_text(
            "STATIC_PACK = 'serve:static'\n"
            "SEEN = {}\n"
            "def serve_config(base, *, requests, start_layer=1,\n"
            f"                 pool_pages=None{arg}):\n"
            "    c = dict(base)\n"
            f"{set_}"
            "    return c\n"
            "def export_key(i):\n    return 'k'\n"
            "class StepServe:\n"
            "    def __init__(self, cfg, ranks=8):\n"
            "        SEEN['cfg'] = cfg\n"
            "        raise RuntimeError('stand-in stops here')\n"
            "    @classmethod\n"
            "    def declared(cls, cfg, ranks=8):\n"
            "        SEEN['declared'] = cfg\n"
            "        raise RuntimeError('declared stand-in stops here')\n"
        )
        plan = root / "plan.json"
        plan.write_text(json.dumps({"steps": [{"name": "s", "config": {"rows": 256}}]}))
        f = root / "w0.json"
        rel = root.relative_to(tmp_path)
        f.write_text(
            json.dumps(
                {
                    "root": str(rel),
                    "rev": "x",
                    "plan": str(rel / "plan.json"),
                    "step": "s",
                }
            )
        )
        return str(f)

    order = (0, 1, 6, 7, 2, 3, 4, 5)
    for takes in (True, False):
        root = tmp_path / ("new" if takes else "old")
        f = lay(root, takes)
        monkeypatch.setattr(sys, "path", list(sys.path))
        for name in [
            m for m in sys.modules if m == "bottomup" or m.startswith("bottomup.")
        ]:
            monkeypatch.delitem(sys.modules, name)
        if takes:
            with pytest.raises(RuntimeError, match="stand-in stops here"):
                wp.StepServeProgram.load(
                    f, _binding(), mesh=None, axis="ep", mesh_order=order
                )
            ss = sys.modules["bottomup.compose.step_serve"]
            assert ss.SEEN["cfg"]["mesh_order"] == list(order)
            assert ss.SEEN["root"] == str(tmp_path)
            assert os.environ["TPU_MK_PROGRAM_ROOT"] == str(tmp_path)
            # A program file naming a stored module declares the step only.
            with open(f) as fh:
                d = json.load(fh)
            d["module"] = str(root.relative_to(tmp_path) / "k.json")
            g = root / "w0m.json"
            g.write_text(json.dumps(d))
            with pytest.raises(RuntimeError, match="declared stand-in"):
                wp.StepServeProgram.load(
                    str(g), _binding(), mesh=None, axis="ep", mesh_order=order
                )
        else:
            with pytest.raises(wp.W0ProgramError, match="no mesh_order"):
                wp.StepServeProgram.load(
                    f, _binding(), mesh=None, axis="ep", mesh_order=order
                )
        for name in [
            m for m in sys.modules if m == "bottomup" or m.startswith("bottomup.")
        ]:
            monkeypatch.delitem(sys.modules, name)


def _stored_bytes(calls) -> bytes:
    """A serialized module holding one stablehlo custom call per (target,
    kernel name, config) of ``calls``."""
    from jax._src.interpreters import mlir as jmlir
    from jax._src.lib import _jax
    from jax._src.lib.mlir import ir

    body, v = [], "%arg0"
    for i, (target, name, cfg) in enumerate(calls):
        attrs = f'backend_config = "{cfg}"' + (
            f', kernel_name = "{name}"' if name else ""
        )
        body.append(
            f"    %{i} = stablehlo.custom_call @{target}({v}) {{{attrs}}} : "
            "(tensor<8xi32>) -> tensor<8xi32>"
        )
        v = f"%{i}"
    text = (
        "module @m {\n  func.func public @main(%arg0: tensor<8xi32>)"
        " -> tensor<8xi32> {\n"
        + "\n".join(body)
        + f"\n    return {v} : tensor<8xi32>\n  }}\n}}\n"
    )
    with jmlir.make_ir_context():
        m = ir.Module.parse(text)
        return bytes(
            _jax.mlir.serialize_portable_artifact(
                m.operation.get_asm(binary=True), "1.0.0"
            )
        )


# The test stores' module: one kernel, listed in each test sidecar.
_STORED = _stored_bytes([("tpu_custom_call", "cmp_decode_step_p0", "tc")])


def test_load_check_compares_the_module_kernels_with_the_sidecar_list(tmp_path):
    """Flash Ruling 170 L813: the custom calls read from the stored bytes are
    compared, call for call by name and config hash, with the sidecar's
    kernel list; a module short of a kernel (the planted cut lane) or with
    one more is refused by name, and a sidecar without the list is refused
    on real chips only."""
    import hashlib

    blob = _stored_bytes(
        [
            ("tpu_custom_call", "part0/cmp decode", "tc"),
            ("tpu_custom_call", "sc_topk", "sc1"),
            ("Sharding", None, ""),
            ("tpu_custom_call", "sc_topk", "sc1"),
        ]
    )
    found = wp.module_kernels(blob)

    def k(name, cfg):
        return {
            "name": name,
            "sha256": hashlib.sha256(cfg.encode()).hexdigest(),
            "bytes": len(cfg),
        }

    assert found == [
        k("part0_cmp_decode", "tc"),
        k("sc_topk", "sc1"),
        k("sc_topk", "sc1"),
    ]
    listed = [dict(x, async_starts=1 if x["name"] == "sc_topk" else 0) for x in found]
    assert wp.kernels_differ(listed, found) == []
    (short,) = wp.kernels_differ(listed, found[:2])
    assert short.startswith("sc_topk ") and short.endswith("1 in the module, 2 listed")
    (extra,) = wp.kernels_differ(listed[:2], found)
    assert extra.endswith("2 in the module, 1 listed")
    (hashed,) = wp.kernels_differ([k("part0_cmp_decode", "tc2")] + listed[1:], found)[
        :1
    ]
    assert "part0_cmp_decode" in hashed

    module = tmp_path / "k.mlirbc"
    module.write_bytes(_stored_bytes([("tpu_custom_call", "part0/cmp decode", "tc")]))
    program = SimpleNamespace(side={"kernels": listed})
    with pytest.raises(
        wp.W0ProgramError, match=r"sc_topk .*: 0 in the module, 2 listed"
    ):
        wp.check_kernels(program, "k", str(module), fake=True)
    program.side["kernels"] = listed[:1]
    wp.check_kernels(program, "k", str(module), fake=False)
    bare = SimpleNamespace(side={"key": "k"})
    with pytest.raises(wp.W0ProgramError, match="names no kernels list"):
        wp.check_kernels(bare, "k", str(module), fake=False)
    wp.check_kernels(bare, "k", str(module), fake=True)


def test_declared_lanes_need_a_writer_among_the_module_kernels(tmp_path):
    """Each output lane the sidecar's forms declare (the cap form's dropped
    lane, the timeout lane, the fin_live lane) names its writer, a kernel of
    the stored bytes by name and config hash; a declared lane with no writer,
    or a writer the bytes do not hold (a sidecar from another build: the
    planted control), is refused on real chips and logged under the fake
    plugin."""
    module = tmp_path / "k.mlirbc"
    module.write_bytes(_STORED)
    (tc,) = wp.module_kernels(_STORED)
    listed = [dict(tc, async_starts=0)]
    side = {
        "kernels": listed,
        "meta_caps": [
            {"form": "dropped_lane", "lane": 3},
            {"form": "timeout_lane", "lane": 4},
        ],
        "fin_live": {"form": "live_mask", "lane": 1},
    }

    def program(writers):
        s = dict(side, lane_writers=writers)
        return SimpleNamespace(
            side=s,
            cap_refusal=wp.cap_refusal_of(s["meta_caps"]),
            timeout_lane=wp.timeout_lane_of(s["meta_caps"]),
            fin_live=wp.fin_live_of(s["fin_live"]),
        )

    def w(output, lane, sha=tc["sha256"]):
        return {"output": output, "lane": lane, "kernel": tc["name"], "sha256": sha}

    full = [w("ex.meta", 3), w("ex.meta", 4), w("ex.fin", 1)]
    assert [x[:2] for x in wp.declared_lanes(program(full))] == [
        ("ex.meta", 3),
        ("ex.meta", 4),
        ("ex.fin", 1),
    ]
    assert wp.lanes_unwritten(program(full), [tc]) == []
    wp.check_kernels(program(full), "k", str(module), fake=False)
    with pytest.raises(
        wp.W0ProgramError, match=r"dropped lane \(ex.meta lane 3\): no writer"
    ):
        wp.check_kernels(program(full[1:]), "k", str(module), fake=False)
    other = [w("ex.meta", 3, sha="0" * 64)] + full[1:]
    with pytest.raises(wp.W0ProgramError, match="not among the module's kernels"):
        wp.check_kernels(program(other), "k", str(module), fake=False)
    wp.check_kernels(program(other), "k", str(module), fake=True)


def test_export_w0_program_start_layer_and_fin_entry(tmp_path, monkeypatch):
    """export_w0_program resolves start_layer and records start_layer + fin_entry."""
    import importlib.util
    from pathlib import Path

    from vllm_torchtpu import env_override
    from vllm_torchtpu.runner import w0_program as wp

    script = Path(__file__).resolve().parents[2] / "tools/export_w0_program.py"
    spec = importlib.util.spec_from_file_location("export_w0_program", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    assert mod._resolve_start_layer({}, None) == 1
    assert mod._resolve_start_layer({"ple_served": {}}, None) == 0
    assert mod._resolve_start_layer({"start_layer": 0}, None) == 0
    assert mod._resolve_start_layer({"start_layer": 0}, 1) == 1

    snap = tmp_path / "snap"
    snap.mkdir()
    (snap / "REV").write_text("2e6116785\n")
    plan = tmp_path / "plan.json"
    plan.write_text("{}")

    seen_start = []
    fin_entry = {"form": "entry_rows", "output": "ex.ent", "lane": 0}

    class FakeServe:
        def __init__(self, cfg, ranks, root):
            self.cfg = cfg
            self.builts = []
            self.inputs = [("emb_tokens", (128,), "int32")]
            self.part_ops = {}

        def pack_static(self, rank):
            return np.zeros((4,), dtype=np.int32), {"serve:rank": (0, 4)}

        def step_fn(self, mesh, axis):
            return None, ["emb_tokens"], ["out.streams"]

        def module_order(self, order):
            return order

        def call_order(self, order):
            return [("emb_tokens", "rows", ["emb_tokens"])]

        def rank_order(self):
            return [0]

        def export_key_inputs(self, rev, flags, order):
            return {"rev": rev, "flags": flags, "order": order}

        def export(self, mesh, avals, axis):
            exp = SimpleNamespace(
                mlir_module_serialized=b"fake",
                out_avals=[SimpleNamespace(shape=(128, 16), dtype=np.float32)],
            )
            return exp, [], ["out.streams", "ex.ent"], None

        def counter_caps(self):
            return {
                "meta_caps": [],
                "fin_live": None,
                "fin_entry": fin_entry,
                "writers": {},
            }

        def items(self):
            return {}

        def fill_spec(self, rank):
            return {}

        def protocol_flags(self):
            return []

        def binding(self):
            return {"emb_tokens": ("rows", "tokens")}

        def write_set(self):
            return []

        def derived_write_set(self):
            return []

        def live_rows_rules(self):
            return {}

        def device_fill(self):
            return False

    fake_ss = SimpleNamespace(
        STATIC_PACK="serve:static",
        StepServe=FakeServe,
        serve_config=lambda base, requests, start_layer, pool_pages, mesh_order: (
            seen_start.append(start_layer) or {**base, "start_layer": start_layer}
        ),
        process_settings=lambda flags, rank_order, torch_tpu: {},
        export_key=lambda inputs: "abcdef0123456789",
        counter_rule=lambda *a: {"verdict": "PASS", "why": []},
        lane_writers=lambda *a: [],
    )
    import jax
    import jax.experimental.topologies as topologies

    monkeypatch.setattr(env_override, "_patch_jax_pallas_fori_lowering", lambda: None)
    monkeypatch.setattr(wp, "fori_patch_applied", lambda: True)
    monkeypatch.setattr(wp, "import_snapshot", lambda d, r: fake_ss)
    monkeypatch.setattr(
        wp,
        "plan_config",
        lambda p, s: {
            "live_reqs": 32,
            "ranks": 1,
            "pool_pages": 8,
            "mesh_order": [0],
            "start_layer": 0,
            "ple_served": {},
        },
    )
    monkeypatch.setattr(wp, "libtpu_flags", lambda: [])
    monkeypatch.setattr(wp, "torch_tpu_version", lambda: "0.2.0")
    monkeypatch.setattr(wp, "module_kernels", lambda blob: [])
    orig_import = mod.importlib.import_module
    monkeypatch.setattr(
        mod.importlib,
        "import_module",
        lambda name: SimpleNamespace(sanitize=lambda s: s)
        if name == "bottomup.driver.kernels"
        else orig_import(name),
    )
    monkeypatch.setattr(
        topologies,
        "get_topology_desc",
        lambda platform, topology_name: SimpleNamespace(devices=jax.devices("cpu")[:1]),
    )
    args = SimpleNamespace(
        root_dir=str(tmp_path),
        snap="snap",
        rev=None,
        plan="plan.json",
        step="tkk32ns0",
        out_dir="store",
        manifest=None,
        requests=None,
        ranks=None,
        pool_pages=None,
        mesh_order=None,
        start_layer=None,
        topology="tpu7x:2x2x1",
        no_verify=True,
    )
    manifest_path = mod._export(args)
    assert seen_start == [0]
    manifest = json.loads(manifest_path.read_text())
    assert manifest["start_layer"] == 0
    sidecar = json.loads((tmp_path / manifest["module"]).read_text())
    assert sidecar["fin_entry"] == fin_entry
