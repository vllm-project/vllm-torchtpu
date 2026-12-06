# SPDX-License-Identifier: Apache-2.0
"""q38 W0: Compare's serving build bound by its call form
(runner/w0_program.py), against a stand-in ``StepServe`` laid from Compare's
operand list of the serving config (cmp-w0serve data/w0-operands.json and
prog-w0s-eng2.json: 249 kernel inputs at 110,592 pool pages a rank). No
code of Compare's is imported."""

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

from vllm_torchtpu.runner import w0_interface as wi
from vllm_torchtpu.runner import w0_operands as wo
from vllm_torchtpu.runner import w0_program as wp
from vllm_torchtpu.runner import w0_step

DATA = "/home/benliangw_google_com/workspace/tmp/v2-compare/cmp-w0serve/data"
OPS = os.path.join(DATA, "w0-operands.json")
DUMP = os.path.join(DATA, "prog-w0s-eng2.json")
pytestmark = pytest.mark.skipif(
    not (os.path.exists(OPS) and os.path.exists(DUMP)),
    reason="Compare's operand list of the W0 serving config on the share",
)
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
    )
    assert kv.span_rows is None and keys.span_rows is None
    with pytest.raises(RuntimeError, match=r"\['qsa_kv', 'qsa_keys'\].*spans"):
        w0_step.check_spec(p.spec, _binding(), 384, 16, "shadow")
    # With only its GDN class, the spec passes served's page geometry.
    q = _program()
    q.spec = type(q.spec)(**{**q.spec.__dict__, "span_classes": (gdn,)})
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
    assert p.spec.span_classes[1] == wi.kv_span_class()
    assert p.kv_source is None
    # Without per-pair KV tables the arm refuses the class; the keys class
    # has no row rule at all.
    with pytest.raises(RuntimeError, match=r"\['qsa_kv', 'qsa_keys'\]"):
        w0_step.check_spec(p.spec, _binding(), 384, 16, "shadow")


def _store(tmp_path, p, *, flags, change=None, key=None):
    """A sidecar as Compare's store writes it, from the program's own view."""
    order = [arg for arg, _, _ in p.form]
    inputs = p.serve.export_key_inputs("630806cc1", flags=flags, order=order)
    inputs["call_form"] = []
    for o in p.spec.operands:
        shape, dtype = p.kernel_shape(o)
        inputs["call_form"].append(
            {"arg": o.name, "role": o.role, "shape": list(shape), "dtype": dtype}
        )
    inputs["static_layout"] = {n: list(v) for n, v in p.layout.items()}
    if change:
        change(inputs)
    key = key or _export_key(inputs)
    (tmp_path / f"{key}.json").write_text(json.dumps({"key": key, "inputs": inputs}))
    (tmp_path / f"{key}.mlirbc").write_bytes(b"module")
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
        (lambda i: i["static_layout"].update(rank=[0, 1]), "static_layout"),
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

    def check(win, blocks, rows, hidden, layer):
        calls.append((win.shape, blocks[0][3][1], hidden, layer))
        return len(blocks)

    monkeypatch.setattr(ww, "check_win_columns", check)
    monkeypatch.setattr(ww, "win_sources", lambda *a: None)
    got = {"win:t3": np.zeros((2, 3, 2560, 16), np.float32)}
    tensors = _tensors(6)
    attn = {3: None, 7: None}
    assert p.check_win(got, attn, tensors, {"t3": 4}) == 2
    assert calls == [((3, 2560, 16), 3, 2560, 3), ((3, 2560, 16), 3, 2560, 7)]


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
    engine order. (A stand-in bottomup package, not Compare's.)"""
    import sys

    def lay(root, takes_order):
        pkg = root / "bottomup"
        (pkg / "compose").mkdir(parents=True)
        (pkg / "core").mkdir()
        for d in (pkg, pkg / "compose", pkg / "core"):
            (d / "__init__.py").write_text("")
        (pkg / "core" / "emit.py").write_text(
            "def table_len(n):\n    return max(int(n), 2)\n"
        )
        arg = ", mesh_order=None" if takes_order else ""
        set_ = "    c['mesh_order'] = mesh_order\n" if takes_order else ""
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
        )
        plan = root / "plan.json"
        plan.write_text(json.dumps({"steps": [{"name": "s", "config": {"rows": 256}}]}))
        f = root / "w0.json"
        f.write_text(
            json.dumps({"root": str(root), "rev": "x", "plan": str(plan), "step": "s"})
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
            seen = sys.modules["bottomup.compose.step_serve"].SEEN["cfg"]
            assert seen["mesh_order"] == list(order)
        else:
            with pytest.raises(wp.W0ProgramError, match="no mesh_order"):
                wp.StepServeProgram.load(
                    f, _binding(), mesh=None, axis="ep", mesh_order=order
                )
        for name in [
            m for m in sys.modules if m == "bottomup" or m.startswith("bottomup.")
        ]:
            monkeypatch.delitem(sys.modules, name)
