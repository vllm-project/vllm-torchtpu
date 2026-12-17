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
"""q38 W0: a store whose step fills its QSA tables on the device (Flash
Ruling 211 L974 (B), design stage 2; runner/w0_program.py ``FillExport``,
runner/w0_operands.py ``bind``, runner/w0_tables.py ``OwnerTables.on_device``,
runner/w0_step.py ``forward_tables`` and ``_fill_check``).

The step model lays the fill's step inputs from the forward context (the QSA
owners' block tables cut or padded to the program's widths, each slot's
context), its rotary rows and KV scales are bound once, and no operand is
host-filled. A shadow step runs the fill exported alone on the step's inputs
before entry and compares its tables with the host builder's at the true
context, bit for bit: a difference is class ``fill`` on a serving step (W0 off
for the process), logged on a warm-up step; its overflow word is class
``capacity`` (stock runs the step). A program step whose meta fill-over lane
is not 0 refuses (``fill_over``)."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tests.runner import test_w0_agree as agree
from tests.runner.test_w0_inputs import _lines
from tests.runner.test_w0_interface import _double, _model, _pool, _respec, _sink
from tests.runner.test_w0_shadow import PAGES_OK, REQS, Fixture, T, _run, _w0
from vllm_torchtpu.runner import w0_check, w0_step, w0_tables
from vllm_torchtpu.runner import w0_interface as wi
from vllm_torchtpu.runner import w0_operands as wo
from vllm_torchtpu.runner import w0_program as wp
from vllm_torchtpu.runner.w0_check import Schedule

BITS = {"requests": 1, "kv_entries": 2, "gcap": 4, "key_width": 8}


@pytest.fixture
def cpu(monkeypatch):
    """test_w0_shadow.py's ``cpu``: no device sync, tight region bounds."""
    import vllm.forward_context as fc

    import vllm_torchtpu.utils as vu

    monkeypatch.setattr(vu, "synchronize_tensors", lambda *a, **k: None)
    monkeypatch.setattr(
        w0_step.w0_check, "region_bounds", lambda regions: (1e-6,) * len(regions)
    )
    return fc


# The forward context's owner tables -------------------------------------------


def _owner_md(rows=REQS, widths=(6, 3, 9, 2, 2)):
    """Block tables laid flat a request row each, as the attention metadata
    builder lays them: pair owners p0 (width 6) and p1 (3), the compressed
    group k0 (9), raw rings r0 and r1 (2 each); entry e of row q of owner i
    is 1000 i + 10 q + e."""
    md = {}
    for i, (n, w) in enumerate(zip(("p0", "p1", "k0", "r0", "r1"), widths)):
        q, e = np.meshgrid(np.arange(rows), np.arange(w), indexing="ij")
        md[n] = SimpleNamespace(
            block_tables=torch.from_numpy((1000 * i + 10 * q + e).reshape(-1)).to(
                torch.int32
            ),
            seq_lens=torch.zeros(rows, dtype=torch.int32),
        )
    return md


OWNERS = w0_tables.OwnerTables(pairs=("p0", "p1"), groups=("k0",), rings=("r0", "r1"))


def test_on_device_cuts_and_pads_the_owner_tables_and_traces():
    """Each owner's request rows cut or padded with zeros to the program's
    rows and widths (pairs and keys at 4 entries, rings at entry 0), the same
    values the host read gives, and the function traces whole (the step model
    captures it with fullgraph)."""
    md = _owner_md()
    widths = {"pairs": 4, "keys": 4, "rings": 1}
    got = OWNERS.on_device(OWNERS.tensors(md), 8, widths)
    assert {k: tuple(v.shape) for k, v in got.items()} == {
        "pairs": (2, 8, 4),
        "keys": (1, 8, 4),
        "rings": (2, 8, 1),
    }
    host = OWNERS.read(md)
    # p0 is cut to 4 entries, p1 padded from 3, rows past the 4 requests 0.
    assert got["pairs"][0, :REQS].tolist() == host["pair_tables"][0, :, :4].tolist()
    assert got["pairs"][1, 2].tolist() == [1020, 1021, 1022, 0]
    assert not got["pairs"][:, REQS:].any()
    assert got["keys"][0, 3].tolist() == [2030, 2031, 2032, 2033]
    assert got["rings"][:, :REQS, 0].tolist() == host["ring_tables"][:, :, 0].tolist()
    names = OWNERS.names
    assert names == ("p0", "p1", "k0", "r0", "r1")

    def f(*flat):
        tabs = {n: (flat[2 * i], flat[2 * i + 1]) for i, n in enumerate(names)}
        out = OWNERS.on_device(tabs, 8, widths)
        return out["pairs"], out["keys"], out["rings"]

    flat = [x for n in names for x in (md[n].block_tables, md[n].seq_lens)]
    traced = torch.compile(f, backend="eager", fullgraph=True, dynamic=False)(*flat)
    for a, b in zip(traced, (got["pairs"], got["keys"], got["rings"])):
        assert torch.equal(a, b)


def _fill_spec_slots():
    """The fill-form operands of a small program: the four step inputs laid
    from the forward context and the two bind inputs."""
    i32, f32 = torch.int32, torch.float32
    fwd = wi.FILL_FORWARD
    return [
        wi.OperandSlot("qsa_fill_ctx", "step", (8,), i32, fwd, "ctx"),
        wi.OperandSlot("qsa_fill_pairs", "step", (2, 8, 4), i32, fwd, "pairs"),
        wi.OperandSlot("qsai_fill_keys", "step", (1, 8, 4), i32, fwd, "keys"),
        wi.OperandSlot("qsai_fill_rings", "step", (2, 8, 1), i32, fwd, "rings"),
        wi.OperandSlot("qsa_fill_rope", "bind", (16, 8), f32, "", "rope"),
        wi.OperandSlot("qsa_fill_scales", "bind", (2,), f32, "", "scales"),
    ]


def test_forward_tables_and_program_args_bind_the_fill_inputs_by_name():
    """The step model's tables carry each step input under its operand name
    (the fill's ``ctx`` and the owners' tables at the operands' widths), and
    the operand list takes them and the bind operands in call order."""
    slots = _fill_spec_slots()
    w = object.__new__(w0_step.W0)
    w.owners = OWNERS
    w.binding = SimpleNamespace(requests=8)
    w.forward_ops = tuple(
        (o.name, o.what, tuple(o.shape)) for o in slots if o.fill == wi.FILL_FORWARD
    )
    ctx = torch.arange(8, dtype=torch.int32)
    got = w.forward_tables(_owner_md(), ctx)
    assert {n: tuple(t.shape) for n, t in got.items()} == {
        o.name: tuple(o.shape) for o in slots if o.role == "step"
    }
    assert got["qsa_fill_ctx"] is ctx
    bound = {
        "qsa_fill_rope": torch.ones(16, 8),
        "qsa_fill_scales": torch.tensor([0.5, 2.0]),
    }
    spec = SimpleNamespace(operands=tuple(slots))
    ops = SimpleNamespace(bound=bound)
    args = w0_step.program_args(spec, rows={}, tables=got, host={}, weights={}, ops=ops)
    assert [a is got.get(o.name, bound.get(o.name)) for o, a in zip(slots, args)] == [
        True
    ] * 6
    # A program without step inputs from the forward context lays none.
    w.forward_ops = ()
    assert w.forward_tables(_owner_md(), ctx) == {}


# The bind operands -------------------------------------------------------------


def _double_with_bind(arrays):
    p = _double()
    i32 = torch.int32
    _respec(
        p,
        operands=p.spec.operands
        + (
            wi.OperandSlot(
                "qsa_fill_rope", "bind", (8, 128), torch.float32, "", "rope"
            ),
            wi.OperandSlot(
                "qsa_fill_scales", "bind", (2,), torch.float32, "", "scales"
            ),
            wi.OperandSlot("qsa_fill_ctx", "step", (4,), i32, wi.FILL_FORWARD, "ctx"),
        ),
    )
    seen = []
    p.bind_arrays = lambda rope, scales: seen.append((rope, scales)) or dict(arrays)
    return p, seen


def _bind(p, constants):
    b = p.spec.binding
    return wo.bind(
        p,
        _model(),
        torch.device("cpu"),
        _pool(b),
        _sink(b),
        rank=0,
        constants=constants,
    )


def test_bind_lays_the_bind_operands_once_and_refuses_a_wrong_shape():
    """The bind operands are made from the engine's QSA constants and laid at
    their declared shapes, counted as uploads; a step input laid from the
    forward context passes the filler check. Planted control: a rotary
    operand of the wrong shape refuses by name, and so does a bind without
    constants."""
    rope = np.zeros((16, 64), np.float32)
    good = {
        "qsa_fill_rope": np.ones((8, 128), np.float32),
        "qsa_fill_scales": np.array([0.5, 2.0], np.float32),
    }
    p, seen = _double_with_bind(good)
    ops = _bind(p, ((0.5, 2.0), rope))
    assert seen[0][0] is rope and seen[0][1] == (0.5, 2.0)
    assert sorted(ops.bound) == ["qsa_fill_rope", "qsa_fill_scales"]
    assert ops.bound["qsa_fill_scales"].tolist() == [0.5, 2.0]
    assert ops.uploaded == 1 + 1 + 2  # static, host pack, two bind operands
    bad, _ = _double_with_bind({**good, "qsa_fill_rope": np.ones((4, 128), np.float32)})
    with pytest.raises(wo.W0BindError, match=r"bind operands qsa_fill_rope: shape"):
        _bind(bad, ((0.5, 2.0), rope))
    with pytest.raises(wo.W0BindError, match="no QSA constants"):
        _bind(p, None)


def test_bind_arrays_packs_the_rotary_rows_and_refuses_a_short_table(monkeypatch):
    """The rotary operand is Compare's ``packed_rope`` of the engine's first
    ``positions`` rows (the fill spec's), the scales [k, v]; a table shorter
    than ``positions``, or of another rotary dim, refuses."""
    import importlib

    calls = []
    fk = SimpleNamespace(
        packed_rope=lambda r, rot: calls.append((r.shape, rot))
        or r.reshape(-1, 2 * rot)
    )
    real = importlib.import_module
    monkeypatch.setattr(
        wp.importlib,
        "import_module",
        lambda n: fk if n == "bottomup.templates.qsa_fillk" else real(n),
    )
    p = object.__new__(wp.StepServeProgram)
    p.spec = SimpleNamespace(operands=tuple(_fill_spec_slots()))
    p.device_fill = ("t3", {"positions": 32})
    rope = np.arange(40 * 4, dtype=np.float32).reshape(40, 4)
    got = p.bind_arrays(rope, (0.25, 4.0))
    assert calls == [((32, 4), 4)]
    assert got["qsa_fill_rope"].shape == (16, 8)
    assert got["qsa_fill_rope"][1].tolist() == rope[2:4].reshape(-1).tolist()
    assert got["qsa_fill_scales"].tolist() == [0.25, 4.0]
    with pytest.raises(
        wp.W0ProgramError, match="holds 20 positions, the fill reads 32"
    ):
        p.bind_arrays(rope[:20], (1.0, 1.0))
    with pytest.raises(wp.W0ProgramError, match="rotary dim 4"):
        p.bind_arrays(np.zeros((40, 6), np.float32), (1.0, 1.0))


def test_step_and_bind_roles_bind_only_the_fills_inputs():
    """A call argument of role step that the fill spec names is laid from the
    forward context, one of role bind once at bind; a bind argument the spec
    does not name, or one whose input the engine does not know, has no
    engine binding."""
    p = object.__new__(wp.StepServeProgram)
    p.side = None
    p.bitcasts, p.fill_rules, p.fill = {}, {}, {}
    p.inputs = {
        "qsa_fill_pairs": ((2, 8, 4), "int32"),
        "qsa_fill_rope": ((16, 8), "float32"),
        "other": ((2,), "float32"),
        "odd": ((2,), "int32"),
    }
    p.fill_inputs = {
        "qsa_fill_pairs": ("step", "pairs"),
        "qsa_fill_rope": ("bind", "rope"),
        "odd": ("step", "positions"),
    }
    b = None
    o = p._slot(b, "qsa_fill_pairs", "step", ["qsa_fill_pairs"])
    assert (o.role, o.fill, o.what, o.shape) == (
        "step",
        wi.FILL_FORWARD,
        "pairs",
        (2, 8, 4),
    )
    o = p._slot(b, "qsa_fill_rope", "bind", ["qsa_fill_rope"])
    assert (o.role, o.fill, o.what, o.dtype) == ("bind", "", "rope", torch.float32)
    with pytest.raises(wp.W0ProgramError, match="'other' of role 'bind' has no engine"):
        p._slot(b, "other", "bind", ["other"])
    with pytest.raises(wp.W0ProgramError, match="input 'positions'"):
        p._slot(b, "odd", "step", ["odd"])


# The export and its compare -------------------------------------------------


def _export_files(tmp_path, **change):
    """A stored module's sidecar and its fill export's, in Compare's form:
    two laid tables and the overflow word, 2 ranks."""
    record = {
        "inputs": {"qsa_fill_ctx": {"what": "ctx", "role": "step"}},
        "lays": {"qsa_kvrow": "qsa_kvrow", "qsa_trq": "qsa_trq"},
        "over": {"word": "qsa_fill_over"},
    }
    calls = [
        {"arg": "live_rows", "shape": [2], "dtype": "int32"},
        {"arg": "qsa_fill_ctx", "shape": [8], "dtype": "int32"},
    ]
    side = {
        "key": "K",
        "inputs": {"call_form": calls, "rank_order": [0, 1]},
        "fill_export": {"key": "K.fill", "kernel_verdict": "SAME"},
        "kernels": [],
    }
    fside = {
        "fill_of": "K",
        "inputs": {"call_form": calls},
        "rank_order": [0, 1],
        "outputs": ["qsa_kvrow", "qsa_trq", "qsa_fill_over"],
        "out_avals": [[[16], "int32"], [[4, 4], "float32"], [[2], "int32"]],
        "kernels": [],
    }
    for k, v in change.items():
        where, _, key = k.partition("__")
        {"side": side, "fside": fside, "record": record}[where][key] = v
    (tmp_path / "K.json").write_text(json.dumps(side))
    (tmp_path / "K.mlirbc").write_bytes(b"")
    (tmp_path / "K.fill.json").write_text(json.dumps(fside))
    (tmp_path / "K.fill.mlirbc").write_bytes(b"")
    return str(tmp_path / "K.json"), side, record


def test_fill_export_is_read_against_its_module_and_refuses_another(tmp_path):
    """The export the sidecar names: its inputs the live rows and the fill's
    at the module's shapes, its outputs the laid tables and the overflow word
    as each rank's block. Planted controls: an export of another key, outputs
    unlike the fill's, kernels not the step's, another rank order."""
    path, side, record = _export_files(tmp_path)
    fe = wp.FillExport.read(path, side, record, 2)
    assert fe.inputs == ("live_rows", "qsa_fill_ctx") and fe.over == "qsa_fill_over"
    assert [(o.name, o.shape, o.dtype) for o in fe.outputs] == [
        ("qsa_kvrow", (8,), torch.int32),
        ("qsa_trq", (2, 4), torch.float32),
        ("qsa_fill_over", (1,), torch.int32),
    ]
    assert [o.name for o in fe.laid] == ["qsa_kvrow", "qsa_trq"]
    # The fill reading its program rank from the rank's static pack takes it
    # second; any other extra input refuses.
    static = {"arg": "serve:static", "shape": [16], "dtype": "int32"}
    calls = [side["inputs"]["call_form"][0], static, side["inputs"]["call_form"][1]]
    p1 = tmp_path / "static"
    p1.mkdir()
    path, side2, record = _export_files(
        p1,
        side__inputs={"call_form": calls, "rank_order": [0, 1]},
        fside__inputs={"call_form": calls},
    )
    fe = wp.FillExport.read(path, side2, record, 2, static_pack="serve:static")
    assert fe.inputs == ("live_rows", "serve:static", "qsa_fill_ctx")
    with pytest.raises(wp.W0ProgramError, match="the static pack 'other'"):
        wp.FillExport.read(path, side2, record, 2, static_pack="other")
    for i, (change, why) in enumerate(
        (
            ({"fside__fill_of": "J"}, "made from 'J'"),
            ({"fside__outputs": ["qsa_kvrow", "qsa_fill_over"]}, "outputs"),
            (
                {"side__fill_export": {"key": "K.fill", "kernel_verdict": "D"}},
                "kernels",
            ),
            ({"fside__rank_order": [1, 0]}, "rank order"),
        )
    ):
        p2 = tmp_path / f"case{i}"
        p2.mkdir()
        path, side, record = _export_files(p2, **change)
        with pytest.raises(wp.W0ProgramError, match=why):
            wp.FillExport.read(path, side, record, 2)


def test_fill_differences_name_the_table_and_its_first_rows():
    """Bit equality, float32 words as int32; the line names each differing
    table, its count and its first differing index, each side's value; a size
    or dtype unlike the builder's is a difference."""
    want = {
        "qsa_kvrow": np.arange(8, dtype=np.int32),
        "qsa_trq": np.linspace(0, 1, 8, dtype=np.float32).reshape(2, 4),
    }
    names = list(want)
    assert wp.fill_differences(dict(want), want, names) == []
    got = {k: v.copy() for k, v in want.items()}
    got["qsa_trq"][1, 2] = np.nextafter(got["qsa_trq"][1, 2], np.float32(2))
    (line,) = wp.fill_differences(got, want, names)
    assert line.startswith("qsa_trq: 1 of 8 words differ, first [1, 2] fill ")
    got = {"qsa_kvrow": want["qsa_kvrow"][:6], "qsa_trq": want["qsa_trq"]}
    assert wp.fill_differences(got, want, names) == [
        "qsa_kvrow: the fill's (6,) int32, the builder's (8,) int32"
    ]
    got = {
        "qsa_kvrow": want["qsa_kvrow"].astype(np.float32),
        "qsa_trq": want["qsa_trq"],
    }
    assert "the builder's (8,) int32" in wp.fill_differences(got, want, names)[0]


# The fill-over lane ----------------------------------------------------------------


def test_fill_over_lane_from_the_sidecar_is_declared():
    caps = [
        {"form": "dropped_lane", "lane": 3},
        {"form": "marker_lane", "lane": 5, "value": 7},
        {"form": "fill_over_lane", "lane": 6, "bits": BITS},
    ]
    assert wp.fill_over_of(caps) == (6, BITS)
    assert wp.marker_of(caps) == (5, 7) and wp.cap_refusal_of(caps) is not None
    assert wp.fill_over_of(caps[:2]) is None
    with pytest.raises(wp.W0ProgramError, match="2 fill-over lanes"):
        wp.fill_over_of(caps + caps[2:])
    program = SimpleNamespace(fill_over=(6, BITS))
    assert ("ex.meta", 6, "the fill-over lane") in wp.declared_lanes(program)


def _drain_over(word):
    watch = w0_check.StepWatch(fill_over=(6, BITS))
    meta = np.zeros((8, 128), np.int32)
    meta[0, :3] = [100, 2000, 0]
    meta[0, 6] = word
    watch.push(7, "serving", ("a",), 4, meta, None)
    return watch, watch.drain(lambda t: t)


def test_watch_refuses_a_step_whose_fill_over_lane_is_set():
    """Lane 6 is read on every program step: 0 reads nothing; a set bit names
    its limits and refuses (``fill_over``)."""
    watch, lines = _drain_over(0)
    assert lines[0].endswith("; fill-over lane 6 = 0") and len(lines) == 1
    assert watch.seen is None
    watch, lines = _drain_over(4 | 128)
    assert watch.seen_class == w0_check.FILL_OVER and watch.fill_over_steps == 1
    assert lines[1].startswith(
        "FILL OVER serving step 7: meta[6] = 132 (gcap, unnamed bits 0x80): the "
        "step's device fill met a table limit"
    )


# Shadow steps ------------------------------------------------------------------


OVER = "qsa_fill_over"


def _oracle():
    return {
        "qsa_kvrow": np.arange(8, dtype=np.int32) + 100,
        "qsa_trq": np.linspace(0, 1, 8, dtype=np.float32).reshape(2, 4),
    }


def _devfill(f, w, plant=None, over=0):
    """``w`` a program with a device fill: its export's two tables and the
    overflow word, the export alone faked as the builder's tables (``plant``
    (table, flat index) one word off, ``over`` its overflow word), the
    builder recording the step it was given."""
    md = _owner_md()
    f.md.update(md)
    w.owners = OWNERS
    i32, f32 = torch.int32, torch.float32
    w.fill_export = SimpleNamespace(
        key="K.fill",
        outputs=(
            wi.OperandSlot("qsa_kvrow", "table", (8,), i32),
            wi.OperandSlot("qsa_trq", "table", (2, 4), f32),
            wi.OperandSlot(OVER, "table", (1,), i32),
        ),
        over=OVER,
    )
    w.fill_export.laid = w.fill_export.outputs[:2]
    w.fill_bound = [torch.ones(2)]
    w.fill_positions = 6
    w.rope_rows = np.zeros((10, 4), np.float32)
    w.kv_scales = (1.0, 1.0)
    w.watch.fill_over = (6, BITS)
    seen = {"steps": [], "calls": []}

    def oracle_step(step):
        seen["steps"].append(step)
        return _oracle()

    w.program = SimpleNamespace(oracle_step=oracle_step)

    def fill_check_program(context_lens, valid_tokens, *rest):
        seen["calls"].append(len(rest))
        out = {k: torch.from_numpy(v.copy()) for k, v in _oracle().items()}
        if plant is not None:
            name, i = plant
            out[name].view(-1)[i] += 1
        return (out["qsa_kvrow"], out["qsa_trq"], torch.tensor([over], dtype=i32))

    w.fill_check_program = fill_check_program
    return seen


def test_shadow_step_runs_the_fill_alone_and_reads_it_in_gate_3(monkeypatch, cpu):
    """The fill alone on the step's inputs equals the builder's tables at the
    true context: the step runs and is judged; every rank's FILL EQUAL line,
    the gate 3 line's fill field, the standing readout and the step's timing
    pieces carry it. The builder takes the step's contexts and the rotary
    rows the fill's bind operand holds."""
    lines = _lines(monkeypatch)
    f = Fixture(PAGES_OK)
    w = _w0(f, Schedule())
    seen = _devfill(f, w)
    times = []
    log_times = w._log_times
    w._log_times = lambda d, t: times.append(dict(t)) or log_times(d, t)
    mixed_s, _ = _run(f, w, monkeypatch, cpu)
    assert w.verdicts == [(1, True, None)]
    (step,) = seen["steps"]
    assert step.ctx == (50, 50, 50) and step.num_reqs == 3 and step.rope.shape == (6, 4)
    assert step.pair_tables.shape[:2] == (2, REQS)
    # The bind operand, then each owner's block table and seq lens.
    assert seen["calls"] == [1 + 2 * len(OWNERS.names)]
    msgs = [m for _, m in lines]
    assert (
        "q38 W0 FILL EQUAL (serving, shadow 1, rank 0, live 3, mean ctx 50): the "
        "device fill alone lays its 2 tables equal to the host builder's at the true "
        "context, bit for bit; overflow word 0"
    ) in msgs
    (shadow,) = [m for m in msgs if m.startswith("q38 W0 SHADOW PASS")]
    assert "both non-finite 0; fill equal (2 tables); all within bounds" in shadow
    assert w.watch.fill_steps == {"serving": {"equal": 1, "different": 0, "over": 0}}
    assert (
        "fill serving (the device fill alone against the host builder at the true "
        "context): equal 1, different 0, over 0"
    ) in w.watch.inputs_line()
    assert {"oracle", "fill_e", "dispatch", "dry"} <= set(times[0])


def test_serving_fill_unlike_the_builder_refuses_and_names_the_table(monkeypatch, cpu):
    """Planted control: one word of the fill's qsa_kvrow off by one on a
    serving shadow step. The rank refuses before entry (class ``fill``): no
    save, the pool as it was, W0 off for the process with the table and its
    first differing word named; the next shadow step is stock's. The
    unplanted step above passes."""
    lines = _lines(monkeypatch)
    f = Fixture(PAGES_OK)
    w = _w0(f, Schedule())
    _devfill(f, w, plant=("qsa_kvrow", 5))
    saves = []
    save = w.save_program
    w.save_program = lambda *a: saves.append(1) or save(*a)
    w.eligible = {"warmup": 0, "serving": 0}
    w.hash_state = "unchecked"
    assert _run(f, w, monkeypatch, cpu) is None
    assert not saves and torch.equal(f.pool, f.pool0)
    assert w.refusals == {"fill": 1} and w.counts["serving"] == {"stock:disarmed": 1}
    assert w.entry_off == "refused before entry: rank 0 fill"
    (line,) = [m for _, m in lines if m.startswith("q38 W0 FILL DIFFERS")]
    assert line == (
        "q38 W0 FILL DIFFERS (serving, shadow 1, rank 0, live 3, mean ctx 50): 1 of 2 "
        "tables of the device fill alone differ from the host builder's at the true "
        "context: qsa_kvrow: 1 of 8 words differ, first [5] fill 106 builder 105; this "
        "rank refuses the step before entry (class fill: W0 off for the process)"
    )
    assert w.watch.fill_steps["serving"]["different"] == 1
    w.pending = w0_step.Pending("E", None, 3, "serving", [50] * 3)
    assert w.try_forward(
        SimpleNamespace(max_num_tokens=T),
        torch.zeros(T),
        torch.arange(T),
        None,
        None,
        {},
    ) == (False, None)
    assert w.counts["serving"]["stock:disarmed"] == 2


def test_strict_serving_fill_difference_raises(monkeypatch, cpu):
    f = Fixture(PAGES_OK)
    w = _w0(f, Schedule(strict=1))
    _devfill(f, w, plant=("qsa_trq", 7))
    with pytest.raises(RuntimeError, match="strict, refusal fill"):
        _run(f, w, monkeypatch, cpu)


def test_warmup_fill_difference_is_logged_and_the_step_runs(monkeypatch, cpu):
    """On a warm-up shadow step a difference refuses nothing (warm-up verdicts
    are not taken; the fake plugin's zero outputs differ there): it is logged
    and counted, and the step runs."""
    lines = _lines(monkeypatch)
    f = Fixture(PAGES_OK)
    w = _w0(f, Schedule())
    _devfill(f, w, plant=("qsa_kvrow", 0))
    assert _run(f, w, monkeypatch, cpu, phase="warmup") is not None
    assert w.refusals == {} and w.watch.disarmed is None
    (line,) = [m for _, m in lines if m.startswith("q38 W0 FILL DIFFERS")]
    assert line.endswith(
        "warm-up: not a refusal (warm-up verdicts are not taken), the step runs"
    )
    assert w.watch.fill_steps == {"warmup": {"equal": 0, "different": 1, "over": 0}}


def test_fill_overflow_word_leaves_the_step_to_stock_and_the_next_enters(
    monkeypatch, cpu
):
    """The fill alone sets its overflow word (gcap): the rank refuses the step
    before entry as ``capacity``, stock serves it, nothing is disarmed, and
    the next shadow step without it is judged."""
    lines = _lines(monkeypatch)
    f = Fixture(PAGES_OK)
    w = _w0(f, Schedule())
    _devfill(f, w, over=4)
    assert _run(f, w, monkeypatch, cpu) is None
    assert torch.equal(f.pool, f.pool0)
    assert w.counts["serving"] == {"stock:capacity": 1}
    assert w.entry_off is None and w.watch.disarmed is None and w.refusals == {}
    (line,) = [m for _, m in lines if m.startswith("q38 W0 FILL OVER")]
    assert "overflow word 4 (gcap)" in line and line.endswith("(class capacity)")
    _devfill(f, w)
    assert _run(f, w, monkeypatch, cpu) is not None
    assert w.verdicts == [(2, True, None)]


def test_one_ranks_fill_difference_keeps_every_rank_out(agree_lines, monkeypatch):
    """Shadow mode, eight ranks, the real ``_shadow_prepare``: rank 3's fill
    alone differs from its builder on a serving shadow step. Every rank
    refuses before entry through the agreement (rank 3 ``fill``), no rank
    enters the program, and every rank turns W0 off for the process."""
    import vllm.forward_context as fc

    import vllm_torchtpu.utils as vu

    md = {
        "g": SimpleNamespace(
            mamba_state_indices=torch.zeros(64, dtype=torch.int32),
            mamba_slot_read_offsets=torch.zeros(64, dtype=torch.int32),
        ),
        **_owner_md(),
    }
    monkeypatch.setattr(
        fc, "get_forward_context", lambda: SimpleNamespace(attn_metadata=md)
    )
    monkeypatch.setattr(vu, "synchronize_tensors", lambda *a, **k: None)
    entered = set()

    def body(r, cpu, program):
        w = agree._shadow_rank(r, cpu, dup_rank=-1)
        w._step = agree._program(r, program, entered)
        f = SimpleNamespace(md={})
        _devfill(f, w, plant=("qsa_kvrow", 2) if r == 3 else None)
        return agree._route(w), w

    out = agree._ranks(body)
    assert all(kind == "ok" for kind, _ in out), out
    assert entered == set()
    for _, (got, w) in out:
        assert got == (False, None)
        assert w.entry_off == "refused before entry: rank 3 fill"
        assert w.refusals == {"fill": 1}
    refused = [m for n, m in agree_lines if m.startswith("q38 W0 ENTRY REFUSED")]
    assert refused == [
        (
            "q38 W0 ENTRY REFUSED (serving, agreement 0): rank 3 fill; no rank enters "
            "the "
            "program; stock serves every later step"
        )
    ]


@pytest.fixture
def agree_lines(monkeypatch):
    """test_w0_agree.py's ``lines``: every log line, (level, text) each."""
    got = []
    for name in ("warning", "error", "info", "exception"):
        monkeypatch.setattr(
            w0_step.logger,
            name,
            lambda fmt, *a, name=name: got.append((name, fmt % a)),
            raising=False,
        )
    return got
