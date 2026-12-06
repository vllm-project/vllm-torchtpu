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

    def weights(self, rank, get):
        """Each weight a small array of its dtype holding the rank (the
        real ones are 2.3 GiB a rank)."""
        out = {}
        for n in self.weight_names:
            _, dtype = self.shapes[n]
            dt = ml_dtypes.bfloat16 if dtype == "bfloat16" else np.dtype(dtype)
            out[n] = np.full((2, 3), rank, dt)
        return out


def _program(serve=None, binding=None):
    return wp.StepServeProgram(
        serve or FakeServe(),
        binding or _binding(),
        conf=wp.ProgramFile("/snap", "630806cc1", "plan.json", "w0s-eng"),
        static_pack="serve:static",
        table_len=lambda n: max(int(n), 2),
        mesh=None,
        axis="ep",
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
    got = p.pack_weights(_cpu_model(), _tensors(6))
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
