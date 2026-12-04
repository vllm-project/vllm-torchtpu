# SPDX-License-Identifier: Apache-2.0
"""Decode megakernel adapter: buffers the cut step takes under more than one
operand (Ruling 292.2).

The bind and the op's first call refuse a buffer passed as several operands
when the module may write one of them (the export's sidecar records, the
written roles, and any role whose write status nothing states), and record
every buffer passed as several operands, each read-only. CPU only, with fakes
for the build.
"""

import importlib
import json
import logging
import re
import types

import numpy as np
import pytest
import torch

from tests.runner.test_mk_engine import (
    DATA,
    FRONT_NL,
    _front_lens,
    _front_spec,
    _partial,
    geometry,
)
from vllm_torchtpu.runner import mk_alias, mk_engine
from vllm_torchtpu.runner import mk_tables as MT

BF = torch.bfloat16
# A step's operands as the fake build orders them: the res rows, two weights,
# two kinds' trig rows (cos and sin), a scratch buffer and an index page
# writer's destinations.
ROLES = {
    "res_in": ("rows", "res", (8, 8), "int32"),
    "w_a": ("weight", None, (4, 128), "bfloat16"),
    "w_b": ("weight", None, (4, 128), "bfloat16"),
    "mla_t0_trc": ("trig", ("t0", "mla", "c"), (64, 128), "bfloat16"),
    "mla_t0_trs": ("trig", ("t0", "mla", "s"), (64, 128), "bfloat16"),
    "mla_t1_trc": ("trig", ("t1", "mla", "c"), (64, 128), "bfloat16"),
    "mla_t1_trs": ("trig", ("t1", "mla", "s"), (64, 128), "bfloat16"),
    "sc": ("scratch", None, (64, 128), "bfloat16"),
    "dsai_t0_idst": ("idst", "t0", (64,), "int32"),
}
ORDER = list(ROLES)


def sidecar(**kw):
    """The export's sidecar as mk_export.save writes it, the step's outputs
    the pair alone."""
    inputs = {"order": ORDER, "outs": ["res.normed", "res"], "donate": []}
    inputs.update(kw)
    return {"inputs": inputs, "side_effects": "checked", "flag_rows": None}


def bind_through(
    monkeypatch, tmp_path, weights, side, roles=None, model=None, want=None
):
    """CutOp.bind on a fake build whose step takes `roles` (default ROLES),
    its weights laid as `weights`, its export's sidecar `side`, the engine's
    model `model` and the engine tensors' wanted digests `want` (as _weights
    leaves them). Returns the op."""
    import torch_tpu._internal.pallas as tp_pallas
    import vllm.distributed as vd

    from vllm_torchtpu.runner import mk_program as MP

    pages = 3500
    cfg = tmp_path / "engine-config-r128.json"
    cfg.write_text(json.dumps({"rows": 128, "mla_pool_pages": pages, "libtpu": "x"}))
    monkeypatch.setenv("CMP_RECORD_ROOT", str(tmp_path / "records"))
    spec = {"rows": 128, "T": 4, "ctx_cap": 131072, "world": 4, "member": 1, "dsa": {}}
    roles = roles or ROLES
    sv = types.SimpleNamespace(
        db=types.SimpleNamespace(mla_pool_pages=pages),
        kinds=[],
        outs=["res.normed", "res"],
        flag_rows=[],
        runs=None,
        builts=[object()],
        order=list(roles),
        source=lambda n, tabs: roles[n],
        carried="",
        exit="normed",
        pair=[],
        fill_spec=lambda rank: dict(spec),
        static_tables=lambda rank: {},
        plan_arrays=lambda rank: {},
    )
    fakes = {
        "bottomup.compose.mk_serve": types.SimpleNamespace(
            CutServe=lambda *a, **k: sv,
            link_share=lambda p: [],
            STEP_TABLE=re.compile(r"^$"),
        ),
        "bottomup.compose.decode_mla": types.SimpleNamespace(),
        "bottomup.templates.qsa_index": types.SimpleNamespace(
            STAGE_ROWS=8, DSA_PAGE_ROWS=8
        ),
        "bottomup.core.emit": types.SimpleNamespace(PLANT_IN="plant:"),
    }
    real = importlib.import_module
    monkeypatch.setattr(
        importlib, "import_module", lambda name, *a: fakes.get(name) or real(name, *a)
    )
    monkeypatch.setattr(tp_pallas, "get_pallas_mesh", lambda **k: None)
    monkeypatch.setattr(vd, "get_tensor_model_parallel_rank", lambda: 5)
    monkeypatch.setattr(MP, "lay_float_tables", lambda tabs, dts: [])
    monkeypatch.setattr(MP, "table_host_dtypes", lambda sv, rank: {})
    monkeypatch.setattr(MP, "check_float_tables", lambda names, laid: None)
    monkeypatch.setattr(
        MP, "lay_rotary", lambda host, dev, pack, shared, bf16=False: (host, None, 0, 0)
    )
    op = MP.CutOp.__new__(MP.CutOp)
    op.root, op.config_path, op.rows, op.info = str(tmp_path), str(cfg), 128, {}
    op._oproj_begin = lambda rank: None

    def lay(sv_, rank, shared):
        op.engine_want = want
        return dict(weights)

    op._weights = lay
    op._check_trig = lambda sv: None
    op._digests = lambda host: {}

    def build(sv_):
        # (where the build leaves the sidecar: loaded, or the lowering's record)
        op.export_side = side

    op._build_cut_op = build
    layer = types.SimpleNamespace(
        self_attn=types.SimpleNamespace(
            rotary_emb=types.SimpleNamespace(cos_sin_cache=torch.zeros(4, 4))
        )
    )
    backbone = types.SimpleNamespace(
        config=types.SimpleNamespace(index_topk=2048),
        layers=[layer],
        start_layer=0,
        end_layer=0,
    )
    model = model or types.SimpleNamespace(
        named_parameters=lambda remove_duplicate=False: [],
        named_buffers=lambda remove_duplicate=False: [],
    )
    runner = types.SimpleNamespace(
        vllm_config=types.SimpleNamespace(
            model_config=types.SimpleNamespace(max_model_len=131072)
        ),
        device=torch.device("cpu"),
        model=model,
    )
    op.bind(
        backbone,
        None,
        runner=runner,
        geometry=MT.TableGeometry(pages, 256, 4, 1, 1, 128),
    )
    return op


def call_operands(op, trig=None, **swap):
    """The first call's operands as CutOp.__call__ lays them: the bound
    operands, the res rows fresh, the kinds' trig rows one C and one S for
    every kind as `fill` lays them (`trig`), the index destinations fresh;
    `swap` puts another tensor at an operand."""
    c, s = trig or (torch.ones((64, 128), dtype=BF), torch.zeros((64, 128), dtype=BF))
    step = {
        "res_in": torch.zeros((8, 8), dtype=torch.int32),
        "mla_t0_trc": c,
        "mla_t1_trc": c,
        "mla_t0_trs": s,
        "mla_t1_trs": s,
        "dsai_t0_idst": torch.zeros(64, dtype=torch.int32),
    }
    xs = [step.get(r[0], a) for r, a in zip(op.roles, op.args)]
    for n, x in swap.items():
        xs[ORDER.index(n)] = x
    return xs


def two_weights(same: bool):
    w = torch.randn((4, 128)).to(BF)
    return {"w_a": w, "w_b": w if same else w.clone()}


def test_two_read_only_operands_of_one_buffer_bind_and_are_listed(
    monkeypatch, tmp_path, caplog
):
    """(a) One weight bound as two weight operands binds; the first call,
    whose trig rows are one C and one S for both kinds, passes, and its
    MK_ALIASES line lists the three buffers with every operand read-only."""
    op = bind_through(monkeypatch, tmp_path, two_weights(True), sidecar())
    assert op.info["bind_aliases"] == 1
    with caplog.at_level(logging.INFO, logger="vllm_torchtpu.runner.mk_alias"):
        mk_alias.first_call(op, call_operands(op))
    (line,) = [r.getMessage() for r in caplog.records if "MK_ALIASES" in r.getMessage()]
    rec = json.loads(line.split("MK_ALIASES ", 1)[1])
    assert rec["rank"] == 5 and rec["rows"] == 128
    got = [
        [(o["name"], o["role"], o["write"]) for o in t["operands"]]
        for t in rec["tensors"]
    ]
    assert got == [
        [("w_a", "weight", "read-only"), ("w_b", "weight", "read-only")],
        [("mla_t0_trc", "trig", "read-only"), ("mla_t1_trc", "trig", "read-only")],
        [("mla_t0_trs", "trig", "read-only"), ("mla_t1_trs", "trig", "read-only")],
    ]
    assert [(t["shape"], t["dtype"]) for t in rec["tensors"]] == [
        ([4, 128], "bfloat16"),
        ([64, 128], "bfloat16"),
        ([64, 128], "bfloat16"),
    ]
    assert op.info["aliases"] == rec["tensors"]


def test_no_shared_buffer_binds_with_an_empty_record(monkeypatch, tmp_path):
    """Every operand its own buffer: nothing listed, nothing refused."""
    op = bind_through(monkeypatch, tmp_path, two_weights(False), sidecar())
    assert op.info["bind_aliases"] == 0
    xs = call_operands(
        op, trig=(torch.ones((64, 128), dtype=BF), torch.zeros((64, 128), dtype=BF))
    )
    xs[ORDER.index("mla_t1_trc")] = xs[ORDER.index("mla_t0_trc")].clone()
    xs[ORDER.index("mla_t1_trs")] = xs[ORDER.index("mla_t0_trs")].clone()
    mk_alias.first_call(op, xs)
    assert op.info["aliases"] == []


@pytest.mark.parametrize(
    "side, why",
    [
        (sidecar(outs=["res.normed", "res", "w_b@"]), "the sidecar's output 'w_b@'"),
        (sidecar(outs=["res.normed", "res", "w_b"]), "the sidecar's output 'w_b'"),
        (sidecar(donate=[ORDER.index("w_b")]), "the sidecar's donated position 2"),
        (
            dict(sidecar(), flag_rows={"union": 0, "own": ["w_b"], "guard": []}),
            "the sidecar's own flag row",
        ),
    ],
    ids=["output-at", "output-bare", "donated", "flag-row"],
)
def test_a_buffer_bound_as_a_written_and_another_operand_is_refused(
    monkeypatch, tmp_path, side, why
):
    """(b) One weight bound as two operands, one of which the export's sidecar
    records as written (an output named for it, a donated position, a flag
    row): the bind is refused, naming the buffer, both operands and roles and
    the record that says the module writes it."""
    with pytest.raises(ValueError) as e:
        bind_through(monkeypatch, tmp_path, two_weights(True), side)
    msg = str(e.value)
    assert msg.startswith("cut step b128 rank 5: bind: one bfloat16 [4, 128] buffer")
    assert "passed as 2 operands, w_a (weight), w_b (weight)" in msg
    assert f"the module may write w_b: {why}" in msg
    assert "Ruling 292.2" in msg


def test_a_call_passing_a_written_role_with_another_is_refused(monkeypatch, tmp_path):
    """(b) At the first call: the scratch buffer passed as both kinds' cos
    rows is refused, the scratch role named as the write."""
    op = bind_through(monkeypatch, tmp_path, two_weights(False), sidecar())
    sc = op.args[ORDER.index("sc")]
    xs = call_operands(op, trig=(sc, torch.zeros((64, 128), dtype=BF)))
    with pytest.raises(ValueError) as e:
        mk_alias.first_call(op, xs)
    msg = str(e.value)
    assert msg.startswith("cut step b128 rank 5: call: one bfloat16 [64, 128] buffer")
    assert "mla_t0_trc (trig), mla_t1_trc (trig), sc (scratch)" in msg
    assert "the module may write sc: role scratch" in msg
    assert "aliases" not in op.info


def test_an_operand_of_an_unstated_role_shared_is_refused(monkeypatch, tmp_path):
    """(c) A role whose write status nothing states counts as written: the
    index destinations passed as one buffer with a weight's are refused, and
    so is a read-only pair once the sidecar records no operand order."""
    op = bind_through(monkeypatch, tmp_path, two_weights(False), sidecar())
    w = op.args[ORDER.index("w_a")]
    with pytest.raises(ValueError) as e:
        mk_alias.first_call(op, call_operands(op, dsai_t0_idst=w))
    assert (
        "the module may write dsai_t0_idst: role idst, whose write status "
        "nothing states" in str(e.value)
    )
    with pytest.raises(ValueError) as e:
        bind_through(
            monkeypatch, tmp_path, two_weights(True), {"side_effects": "checked"}
        )
    assert "w_a: no export sidecar with the operand order" in str(e.value)
    assert "w_b: no export sidecar with the operand order" in str(e.value)


def test_operand_writes_reads_the_sidecar_and_the_roles():
    """Written: the sidecar's outputs (bare or "@"), donated positions and
    flag rows, the written roles and every role neither set names; the rest
    read-only. A sidecar whose order is not the bind's makes every operand
    written."""
    roles = [(n, *ROLES[n]) for n in ORDER] + [("plant:x", "plant", "x", None, None)]
    names = [r[0] for r in roles]
    side = {
        "inputs": {"order": names, "outs": ["mla_t0_trs@", "res"], "donate": [1]},
        "flag_rows": {"own": ["mla_t1_trc"], "guard": ["dsai_t0_idst"]},
    }
    got = mk_alias.operand_writes(roles, side)
    assert got == {
        "mla_t0_trs": "the sidecar's output 'mla_t0_trs@'",
        "res_in": "role rows",
        "w_a": "the sidecar's donated position 1",
        "mla_t1_trc": "the sidecar's own flag row",
        "dsai_t0_idst": "the sidecar's guard flag row",
        "sc": "role scratch",
        "plant:x": "role plant, whose write status nothing states",
    }
    assert set(names) - set(got) == {"w_b", "mla_t0_trc", "mla_t1_trs"}
    swapped = dict(side, inputs=dict(side["inputs"], order=names[::-1]))
    assert set(mk_alias.operand_writes(roles, swapped)) == set(names)
    past = dict(side, inputs=dict(side["inputs"], donate=[len(names)]))
    assert set(mk_alias.operand_writes(roles, past)) == set(names)


def test_operand_writes_takes_the_builds_writes_record_over_the_roles():
    """With the sidecar's operand_writes, its written map replaces the role
    rules: an operand it lists is written whatever its role, one it leaves out
    is read-only whatever its role; the sidecar's outputs and flag rows still
    count. A record without a written map makes every operand written."""
    roles = [(n, *ROLES[n]) for n in ORDER] + [("plant:x", "plant", "x", None, None)]
    names = [r[0] for r in roles]
    side = {
        "inputs": {"order": names, "outs": ["res"], "donate": []},
        "flag_rows": {"own": ["mla_t1_trc"]},
        "operand_writes": {
            "source": "build",
            "rev": "test",
            "written": {"sc": [3, 0], "mla_t0_trc": [1, 2], "not_an_operand": [1, 0]},
        },
    }
    got = mk_alias.operand_writes(roles, side)
    assert got == {
        "mla_t1_trc": "the sidecar's own flag row",
        "sc": "the build's writes record (3 TC, 0 SC writes)",
        "mla_t0_trc": "the build's writes record (1 TC, 2 SC writes)",
    }
    # res_in (role rows) and plant:x (no stated role) are read-only by the record.
    assert {"res_in", "plant:x"} <= set(names) - set(got)
    broken = dict(side, operand_writes={"source": "build"})
    assert set(mk_alias.operand_writes(roles, broken)) == set(names)


def test_operand_writes_counts_the_counters_and_digest_rows_as_written():
    """The per-lane counters rows and the selection digests' rows the sidecar
    records (flag_rows "counter", "digest" as [operand, rows]) are operands
    the module writes in place: written by the sidecar whatever the writes
    record says, as the own-token and guard rows are. Control: the same
    sidecar without those rows leaves both read-only by the record."""
    roles = [(n, *ROLES[n]) for n in ORDER] + [
        ("dsam_t0_lcnt", "scratch", None, (8, 128), "int32"),
        ("dsar_t0_sdig", "scratch", None, (8, 128), "int32"),
    ]
    names = [r[0] for r in roles]
    rows = {"union": 0, "own": [], "guard": []}
    side = {
        "inputs": {"order": names, "outs": ["res"], "donate": []},
        "flag_rows": dict(rows, counter=["dsam_t0_lcnt"], digest=[["dsar_t0_sdig", 8]]),
        "operand_writes": {"source": "build", "rev": "test", "written": {"sc": [3, 0]}},
    }
    got = mk_alias.operand_writes(roles, side)
    assert got["dsam_t0_lcnt"] == "the sidecar's counter flag row"
    assert got["dsar_t0_sdig"] == "the sidecar's digest flag rows"
    plain = mk_alias.operand_writes(roles, dict(side, flag_rows=rows))
    assert {"dsam_t0_lcnt", "dsar_t0_sdig"} <= set(names) - set(plain)


def test_a_writes_record_that_marks_no_pool_written_falls_back_to_the_roles():
    """A record that marks none of the step's KV pools written did not see the
    kernels' writes (an empty map from a walk stopped at a placement); the role
    rules judge that export, so a pool and the scratch still count as written."""
    roles = [(n, *ROLES[n]) for n in ORDER] + [("kv_t0", "pool", "t0", None, None)]
    names = [r[0] for r in roles]
    side = {
        "inputs": {"order": names, "outs": ["res"], "donate": []},
        "flag_rows": None,
        "operand_writes": {"source": "build", "rev": "test", "written": {}},
    }
    got = mk_alias.operand_writes(roles, side)
    assert got["kv_t0"] == "role pool"
    assert got["sc"] == "role scratch"
    assert "mla_t0_trc" not in got
    kept = dict(
        side, operand_writes=dict(side["operand_writes"], written={"kv_t0": [2, 0]})
    )
    got = mk_alias.operand_writes(roles, kept)
    assert got == {"kv_t0": "the build's writes record (2 TC, 0 SC writes)"}


def test_writes_source_names_what_decided():
    """writes_source names the writes record, the role-rules fallback, or the
    all-written cases, as MK_ALIASES reports it."""
    roles = [(n, *ROLES[n]) for n in ORDER] + [("kv_t0", "pool", "t0", None, None)]
    names = [r[0] for r in roles]
    base = {"inputs": {"order": names, "outs": ["res"], "donate": []}}
    rec = {"source": "build", "rev": "r1", "written": {"kv_t0": [1, 0]}}
    assert mk_alias.writes_source(roles, base).startswith("role rules: the sidecar")
    assert mk_alias.writes_source(roles, dict(base, operand_writes=rec)) == (
        "writes record (source build, rev r1)"
    )
    empty = dict(base, operand_writes=dict(rec, written={}))
    assert "marks no KV pool written" in mk_alias.writes_source(roles, empty)
    assert mk_alias.writes_source(roles, None).startswith("all written")


def test_a_writes_record_with_unrooted_writes_falls_back_to_the_roles():
    """Kernel writes the build traced to no step operand make the record
    incomplete; the role rules judge that export."""
    roles = [(n, *ROLES[n]) for n in ORDER] + [("kv_t0", "pool", "t0", None, None)]
    names = [r[0] for r in roles]
    rec = {"source": "build", "rev": "r1", "written": {"kv_t0": [1, 0]}}
    side = {
        "inputs": {"order": names, "outs": ["res"], "donate": []},
        "operand_writes": dict(rec, unrooted={"custom_call": 2}),
    }
    got = mk_alias.operand_writes(roles, side)
    assert got["sc"] == "role scratch" and got["kv_t0"] == "role pool"
    assert "unrooted" in mk_alias.writes_source(roles, side)
    clean = dict(side, operand_writes=dict(rec, unrooted={}))
    assert mk_alias.operand_writes(roles, clean) == {
        "kv_t0": "the build's writes record (1 TC, 0 SC writes)"
    }


def test_a_failing_builder_record_leaves_the_field_out(monkeypatch):
    """A builder whose record raises does not stop the bind: the hook gives
    None, so the sidecar leaves operand_writes out and the role rules judge."""
    fake = types.ModuleType(mk_alias.BUILDER_WRITES)

    def boom(*a, **k):
        raise TypeError("unhashable type: 'NDIndexer'")

    fake.record = boom
    monkeypatch.setitem(__import__("sys").modules, mk_alias.BUILDER_WRITES, fake)
    op = types.SimpleNamespace(rank=0, rows=64, info={})
    hook = mk_alias.writes_hook(op, {"order": ["a"], "rev": "r"})
    monkeypatch.setattr(mk_alias, "through_placement", lambda c: c)
    assert hook(object()) is None
    assert "failed (TypeError" in op.info["operand_writes"]


def test_read_only_roles_hold_the_digest_checks_roles():
    """The roles the read-only digest check takes as read only (Ruling
    244.4) are read-only here too, and no role is in both sets."""
    from vllm_torchtpu.runner import mk_program as MP

    assert MP.CutOp.RO_ROLES <= mk_alias.READ_ONLY_ROLES
    assert not mk_alias.READ_ONLY_ROLES & mk_alias.WRITTEN_ROLES


def test_the_fills_trig_rows_are_one_buffer_a_kind_and_read_only():
    """The wrapper's own fill lays one cos and one sin buffer, and one grid
    page table, for all five MLA kinds' operands (the served first call's
    two bf16 [64, 128] tensors in five roles each, Ruling 292.2): listed,
    each operand read-only, the DSA kinds' share rows their own buffers."""
    from vllm_torchtpu.runner import mk_program as MP

    cap = dict(np.load(DATA))
    spec, lens = _front_spec(0, "mg"), _front_lens("mg")
    seq, qsl = _partial(cap, 9)
    bt = cap["block_tables"].reshape(len(seq), -1).reshape(-1)
    args = [torch.from_numpy(a) for a in (seq, qsl, np.ascontiguousarray(bt))]
    tb = MT.fill_tables(*args, 64, geometry(cap, 0))
    cs = torch.randn((131072, 64), generator=torch.Generator().manual_seed(3))
    dyn = MP.fill(spec, tb, lens, cs)

    def role(n):
        if re.fullmatch(r"(mla|dsai)_.+_tr[cs]", n):
            return "trig"
        if n.endswith("_gptab"):
            return "gptab"
        return "idst" if n.endswith("_idst") else "table"

    names = sorted(dyn)
    roles = [(n, role(n), None, None, None) for n in names]
    side = {"inputs": {"order": names, "outs": [], "donate": []}}
    recs = mk_alias.check(
        roles, [dyn[n] for n in names], mk_alias.operand_writes(roles, side), "fill"
    )
    got = [sorted(o["name"] for o in r["operands"]) for r in recs]
    assert sorted(got) == sorted(
        [sorted(f"mla_{c}_{k}" for c in FRONT_NL) for k in ("gptab", "trc", "trs")]
    )
    trig = [r for r in recs if r["operands"][0]["role"] == "trig"]
    assert [(r["shape"], r["dtype"]) for r in trig] == [([64, 128], "bfloat16")] * 2
    assert all(o["write"] == "read-only" for r in recs for o in r["operands"])


def test_identity_carries_the_first_calls_aliases():
    """MK_IDENTITY's bucket record holds what the op's first call listed."""
    listed = [{"shape": [64, 128], "dtype": "bfloat16", "operands": []}]
    op = types.SimpleNamespace(callable=object(), info={"aliases": listed})
    rec = mk_engine.identity(0, [(64, op, "glm_mk_cut_b64")], [[0, 0, 0]], {})
    assert rec["buckets"][0]["aliases"] == listed
    assert "aliases" in rec["kinds"]


def lowering_op(monkeypatch, tmp_path, export_step):
    """A cut op at its step's lowering (CutOp._lowered_step) for ROLES, under
    builder revision "rev-b159", nothing stored, `export_step` in place of
    mk_export's. Returns the op and the (folder, name, side) mk_export.save
    got."""
    from vllm_torchtpu.runner import mk_export
    from vllm_torchtpu.runner import mk_program as MP

    (tmp_path / "REV").write_text("rev-b159\n")
    monkeypatch.setattr(MP, "builder_form", lambda rows: None)
    monkeypatch.setenv("TPU_MK_CUT_FORM_OLD", "k")
    monkeypatch.setenv("TPU_MK_CUT_EXPORT", str(tmp_path / "export"))
    monkeypatch.delenv("TPU_MK_CUT_EXPECT_KEY", raising=False)
    monkeypatch.setattr(mk_export, "key", lambda inputs: "k")
    monkeypatch.setattr(mk_export, "load", lambda folder, name: None)
    monkeypatch.setattr(mk_export, "export_step", export_step)
    saved = []
    monkeypatch.setattr(
        mk_export, "save", lambda *a: saved.append((a[0], a[1], a[3])) or True
    )
    op = MP.CutOp.__new__(MP.CutOp)
    op.root, op.cfg, op.rows, op.info, op.rank = str(tmp_path), {}, 128, {}, 0
    op.spec = None
    sv = types.SimpleNamespace(
        db=types.SimpleNamespace(program=types.SimpleNamespace(side_effects=True)),
        order=ORDER,
        outs=["res.normed", "res"],
        share_rule=lambda: None,
    )
    assert op._lowered_step(sv, None, [], []) == "the step"
    return op, saved


def opwrites_lines(caplog):
    return [
        json.loads(r.getMessage().split("MK_OPWRITES ", 1)[1])
        for r in caplog.records
        if "MK_OPWRITES" in r.getMessage()
    ]


def test_the_lowering_stores_the_builds_writes_record_in_the_sidecar(
    monkeypatch, tmp_path, caplog
):
    """With the builder's opwrites module on the path, the lowering runs its
    record on the traced step, by the export key's operand order and builder
    revision, and the sidecar it stores carries it as operand_writes; the
    alias guard then reads that record: a trig operand it marks written,
    passed as one buffer with another kind's, is refused."""
    import sys

    from vllm_torchtpu.runner import mk_alias

    calls = []
    record = {
        "source": "build",
        "rev": "rev-b159",
        "kernels": 3,
        "written": {"mla_t0_trc": [1, 0], "sc": [2, 1]},
    }

    def fake_record(closed, names, rev=None):
        calls.append((closed, list(names), rev))
        return record

    monkeypatch.setitem(
        sys.modules,
        mk_alias.BUILDER_WRITES,
        types.SimpleNamespace(record=fake_record),
    )
    traced = types.SimpleNamespace(eqns=[], invars=[], outvars=[])

    def export_step(jit_fn, avals, check, writes):
        assert check is None
        return "the step", {"trace_s": 1.0, "lower_s": 2.0}, writes(traced)

    with caplog.at_level(logging.INFO, logger="vllm_torchtpu.runner.mk_alias"):
        op, saved = lowering_op(monkeypatch, tmp_path, export_step)
    assert calls == [(traced, ORDER, "rev-b159")]
    assert op.export_side["operand_writes"] == record
    assert set(op.export_side) == {
        "trace_s",
        "lower_s",
        "inputs",
        "side_effects",
        "flag_rows",
        "operand_writes",
    }
    ((folder, name, side),) = saved
    assert name == "k" and side["operand_writes"] == record
    assert op.info["operand_writes"] == (
        "the build's record (rev rev-b159): 2 of 9 operands written"
    )
    assert opwrites_lines(caplog) == [
        {
            "rank": 0,
            "rows": 128,
            "key": "k",
            "record": "build",
            "rev": "rev-b159",
            "kernels": 3,
            "written": 2,
            "operands": 9,
        }
    ]
    roles = [(n, *ROLES[n]) for n in ORDER]
    writes = mk_alias.operand_writes(roles, op.export_side)
    assert writes == {
        "mla_t0_trc": "the build's writes record (1 TC, 0 SC writes)",
        "sc": "the build's writes record (2 TC, 1 SC writes)",
    }
    c = torch.ones((64, 128), dtype=BF)
    xs = [torch.zeros(1) for _ in ORDER]
    xs[ORDER.index("mla_t0_trc")] = xs[ORDER.index("mla_t1_trc")] = c
    with pytest.raises(ValueError, match="the module may write mla_t0_trc"):
        mk_alias.check(roles, xs, writes, "call")


def test_without_the_builders_writes_module_the_sidecar_keeps_its_fields(
    monkeypatch, tmp_path, caplog
):
    """A builder without bottomup.core.opwrites: the lowering passes no writes
    hook, the sidecar has the fields it had before (no operand_writes), the
    alias guard takes the role rules, and the log and op.info say so. A
    missing module the builder's own module imports is raised, not taken for
    an old builder."""
    import sys

    from vllm_torchtpu.runner import mk_alias

    monkeypatch.setitem(sys.modules, mk_alias.BUILDER_WRITES, None)

    def export_step(jit_fn, avals, check, writes):
        assert writes is None
        return "the step", {"trace_s": 1.0, "lower_s": 2.0}, None

    with caplog.at_level(logging.INFO, logger="vllm_torchtpu.runner.mk_alias"):
        op, saved = lowering_op(monkeypatch, tmp_path, export_step)
    assert set(op.export_side) == {
        "trace_s",
        "lower_s",
        "inputs",
        "side_effects",
        "flag_rows",
    }
    assert "operand_writes" not in saved[0][2]
    why = "the builder has no bottomup.core.opwrites: role rules"
    assert op.info["operand_writes"] == why
    assert opwrites_lines(caplog) == [
        {"rank": 0, "rows": 128, "key": "k", "record": None, "why": why}
    ]
    roles = [(n, *ROLES[n]) for n in ORDER]
    writes = mk_alias.operand_writes(roles, op.export_side)
    assert writes["sc"] == "role scratch" and writes["res_in"] == "role rows"

    real = importlib.import_module

    def broken(name, *a):
        if name == mk_alias.BUILDER_WRITES:
            raise ModuleNotFoundError("No module named 'jax.gone'", name="jax.gone")
        return real(name, *a)

    monkeypatch.setattr(mk_alias.importlib, "import_module", broken)
    with pytest.raises(ModuleNotFoundError, match="jax.gone"):
        mk_alias.writes_hook(op, {"order": ORDER, "rev": "r"})


def test_a_build_record_marking_a_trig_operand_written_refuses_its_shared_rows(
    monkeypatch, tmp_path
):
    """A bind whose sidecar's writes record marks a kind's cos rows written:
    the bind passes (the trig rows are laid each call), and its first call,
    which passes one C buffer as both kinds' cos rows, is refused, naming the
    record; with a record that leaves the trig rows out the same call passes.
    A weight the record marks written, bound as one buffer with another
    weight, is refused at the bind."""

    def with_record(written):
        return dict(
            sidecar(),
            operand_writes={"source": "build", "rev": "t", "written": written},
        )

    op = bind_through(
        monkeypatch, tmp_path, two_weights(False), with_record({"mla_t0_trc": [1, 0]})
    )
    assert op.info["bind_aliases"] == 0
    with pytest.raises(ValueError) as e:
        mk_alias.first_call(op, call_operands(op))
    msg = str(e.value)
    assert "passed as 2 operands, mla_t0_trc (trig), mla_t1_trc (trig)" in msg
    assert (
        "the module may write mla_t0_trc: the build's writes record "
        "(1 TC, 0 SC writes)" in msg
    )
    op = bind_through(
        monkeypatch, tmp_path, two_weights(False), with_record({"sc": [1, 0]})
    )
    mk_alias.first_call(op, call_operands(op))
    assert len(op.info["aliases"]) == 2
    with pytest.raises(ValueError) as e:
        bind_through(
            monkeypatch, tmp_path, two_weights(True), with_record({"w_b": [0, 1]})
        )
    assert (
        "the module may write w_b: the build's writes record (0 TC, 1 SC writes)"
        in str(e.value)
    )


def _placed_step(writes_a: bool):
    """CutOp's jit around a step (`placed` in CutOp._build_cut_op): each of
    the operands a, b, c put on its sharding, b reshaped, then one Pallas
    call over them that copies b into its output and, with `writes_a`, into
    a. Returns the traced jaxpr."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    def body(a_ref, b_ref, c_ref, o_ref):
        pltpu.sync_copy(b_ref, o_ref)
        if writes_a:
            pltpu.sync_copy(b_ref, a_ref)

    def step(a, b, c):
        return pl.pallas_call(
            body,
            out_shape=jax.ShapeDtypeStruct(a.shape, a.dtype),
            in_specs=[pl.BlockSpec(memory_space=pl.ANY)] * 3,
            out_specs=pl.BlockSpec(memory_space=pl.ANY),
        )(a, b, c)

    sh = NamedSharding(Mesh(np.array(jax.devices()[:1]), ("d",)), P("d"))

    def placed(*a):
        xs = [jax.device_put(x, sh) for x in a]
        return (step(xs[0], xs[1].reshape(8, 128), xs[2]),)

    avals = [
        jax.ShapeDtypeStruct((8, 128), jnp.uint32, sharding=sh),
        jax.ShapeDtypeStruct((16, 64), jnp.uint32, sharding=sh),
        jax.ShapeDtypeStruct((8, 128), jnp.uint32, sharding=sh),
    ]
    return jax.jit(placed, keep_unused=True).trace(*avals).jaxpr


def test_through_placement_hands_the_step_the_jits_own_operands():
    """Without the wrapper's device_put eqns, the step's eqns read the jit's
    operands themselves (the Pallas call a and c, the reshape b), and every
    variable an eqn reads is an operand or an earlier eqn's result."""
    pytest.importorskip("jax")
    traced = _placed_step(writes_a=True)
    assert "device_put" in [e.primitive.name for e in traced.jaxpr.eqns]
    got = mk_alias.through_placement(traced)
    jx = got.jaxpr
    assert [e.primitive.name for e in jx.eqns] == ["reshape", "pallas_call"]
    a, b, c = jx.invars
    reshape, call = jx.eqns
    assert reshape.invars == [b]
    assert call.invars == [a, reshape.outvars[0], c]
    seen = set(jx.invars) | set(jx.constvars)
    for e in jx.eqns:
        assert all(v in seen for v in e.invars if type(v).__name__ != "Literal")
        seen |= set(e.outvars)
    assert all(v in seen for v in jx.outvars)
    assert got.consts == traced.consts
    # A jaxpr with no device_put is handed back as it is.
    assert mk_alias.through_placement(got) is got


def test_the_writes_hook_on_the_builders_module_finds_a_write_behind_the_placement(
    monkeypatch,
):
    """With serving-roofline's opwrites on the path: the hook's record of a
    step behind CutOp's placement names the operand the Pallas call writes,
    and none where it writes nothing."""
    pytest.importorskip("jax")
    pytest.importorskip(mk_alias.BUILDER_WRITES)
    op = types.SimpleNamespace(rank=0, rows=128, info={})
    hook = mk_alias.writes_hook(op, {"order": ["a", "b", "c"], "rev": "r"})
    rec = hook(_placed_step(writes_a=True))
    assert rec["source"] == "build" and rec["rev"] == "r" and rec["kernels"] == 1
    assert rec["written"] == {"a": [1, 0]}
    assert hook(_placed_step(writes_a=False))["written"] == {}
