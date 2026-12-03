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


def bind_through(monkeypatch, tmp_path, weights, side):
    """CutOp.bind on a fake build whose step takes ROLES, its weights laid as
    `weights` and its export's sidecar `side`. Returns the op."""
    import torch_tpu._internal.pallas as tp_pallas
    import vllm.distributed as vd

    from vllm_torchtpu.runner import mk_program as MP

    pages = 3500
    cfg = tmp_path / "engine-config-r128.json"
    cfg.write_text(json.dumps({"rows": 128, "mla_pool_pages": pages, "libtpu": "x"}))
    monkeypatch.setenv("CMP_RECORD_ROOT", str(tmp_path / "records"))
    spec = {"rows": 128, "T": 4, "ctx_cap": 131072, "world": 4, "member": 1, "dsa": {}}
    sv = types.SimpleNamespace(
        db=types.SimpleNamespace(mla_pool_pages=pages),
        kinds=[],
        outs=["res.normed", "res"],
        flag_rows=[],
        runs=None,
        builts=[object()],
        order=ORDER,
        source=lambda n, tabs: ROLES[n],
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
        MP, "lay_rotary", lambda host, dev, pack, shared: (host, None, 0, 0)
    )
    op = MP.CutOp.__new__(MP.CutOp)
    op.root, op.config_path, op.rows, op.info = str(tmp_path), str(cfg), 128, {}
    op._oproj_begin = lambda rank: None
    op._weights = lambda sv, rank, shared: dict(weights)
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
    model = types.SimpleNamespace(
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
