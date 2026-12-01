# SPDX-License-Identifier: Apache-2.0
"""q38 MKGLUE-1: HXGLUE's tests_oxpd/megakernel/test_hxp1a.py (4a20b4dcc2, ox form of K3-ox.1) carried onto the
q38f form of the curve branch, plus the three composed expectations of b75f878b6b (SELLOOP x L47F, QX x L47F,
rel_fetch x L47F). Skipped on a form without P1a (no `qsa_full_l47f.HXP1A_TRACES`, e.g. _forms/oxpd), where the
shared refusal tests run instead.

q38 HXP1A (P1a): the layer-47 fold (VLLM_TPU_MK_L47_FOLD, the only gate) composed with the l01 decode form's whole-step options.

Three compositions the fold refused under l01's env are made, each bitwise by construction, and tested BITWISE here on the
CPU-interpret L 5 / first="qsa" fold runner (test_l1l47f `_fold_run`: QSA, GDN, GDN, GDN, QSA = the 3..47 kernel's partial last
cycle) by comparing the residual, the last-layer queries, ck_new, kr_new / ir_new and the layer-47 sink export:
  * GDN-REL-FETCH (`Tiles.rel_fetch`, l01's VLLM_TPU_MK_GDN_INK=2) on a partial last cycle: port of dongruizi 634f1b7e36 (MM,
    "MK stream: rel_fetch refills the partial last cycle (L=45)") -- `TwoRing.fetch_rel` guards a refill by T_TOTAL (as `fetch`)
    instead of `b < L // period`, which skipped layer 47's tiles (the L45 kernel hung on TPU, exos j-ffbb37a8 / j-a50b71fd per
    MM). MM's test_partial_last_cycle_rel_fetch_bit_identical (rel_fetch on vs off, outputs byte-identical) is ported onto the ox
    tree's L 5 runner, with and without the sink export; planner.py's L1-L47F rel_fetch assert is dropped;
  * L1-SELLOOP (VLLM_TPU_MK_SELECT_OWNED=1 / 2): `qsa_full_l47f._hxp1a_build` engages `select_owned` on the fold's class;
  * L1-QX (VLLM_TPU_MK_DCP_QX_EARLY=1): the QX subclasses of the S1 lean / L1-IDX blocks get fold classes.
Plus: the composed run (all three) equals the fold-only run bitwise and its sink is still the stock `selected` of the stock
selection (test_l1l47f's reference); env options / routing / planner at L 45 with rel_fetch; and the call's output order with
the KVW-ALL / KVAL outputs (the sink stays outs[6], `_kvw_outs` takes the last two). Engagement is asserted for every flag-on run
(fetch_rel calls / SELLOOP_TRACES / HXP1A_TRACES / class names) and its absence for the flag-off runs. Each configuration is a
fresh kernel build and trace (`_fold_run` builds the spec, packs and traces per call).
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from tests.megakernel import test_l1l47f as tf
from tests.megakernel import test_wholestep as tw
from tests.q38_l1v5 import test_v5_l47f_x_qx_refused as v5

SEL_ENV = "VLLM_TPU_MK_SELECT_OWNED"
QX_ENV = "VLLM_TPU_MK_DCP_QX_EARLY"
IDXQ = {"VLLM_TPU_MK_UNION_QSPLIT": "1", "VLLM_TPU_MK_SELECT_RADIX": "2"}  # the l01 L1-IDX keys that pick the IDX class
SCEN = {
    # DCP 4 over two groups, R 8, 8 rows, request loop (npr 1: SELLOOP straight-line), per-layer tables (lean group class)
    "hx_d4_r8_8": dict(tf.SCEN["d4_r8_8"]),
    # DCP 4, R 4, 16 rows, L1-IDX QSPLIT + radix (the l01 class family: group IDX), 512-token pool blocks, per-layer tables
    "hx_d4_r4_16q": dict(tf.SCEN["d4_r4_16q"]),
    # DCP 2, R 4, 16 rows, budget 512, ring, per-layer tables (lean class)
    "hx_d2_r4_16": dict(tf.SCEN["d2_r4_16"]),
}
_ORIG_IDX: list = []
pytestmark = pytest.mark.skipif(not v5._mkglue_p1a(), reason="q38 MKGLUE-1: this form has no P1a")


def _run(monkeypatch, scen: str, *, rel: bool = False, sel: int = 0, qx: bool = False, sink: bool = True) -> dict:
    """test_l1l47f `_fold_run` of `scen` with rel_fetch / select_owned / qx_early as asked; returns the run plus engagement."""
    from vllm_torchtpu.megakernel import stream
    from vllm_torchtpu.megakernel.wholestep import qsa_full_l47f as qf
    from vllm_torchtpu.megakernel.wholestep import qsa_full_lean as ql
    from vllm_torchtpu.megakernel_runtime import qwen38_wholestep_call as wsc

    sc = dict(SCEN[scen])
    cfg = dict(sc.get("cfg", {}))
    if qx:
        cfg[QX_ENV] = "1"
    if sel:
        cfg[SEL_ENV] = str(sel)
    sc["cfg"] = cfg
    monkeypatch.setitem(tf.SCEN, scen, sc)
    for e in (SEL_ENV, QX_ENV):
        monkeypatch.delenv(e, raising=False)
    if not _ORIG_IDX:
        _ORIG_IDX.append(wsc._idx_options)
    idx = _ORIG_IDX[0]
    monkeypatch.setattr(wsc, "_idx_options", lambda: {**idx(), **wsc._selloop_options()})  # as indexed_options() merges them
    monkeypatch.setattr(tw, "_TILES", dataclasses.replace(tw._TILES, rel_fetch=bool(rel)))
    calls = [0]
    orig_fr = stream.TwoRing.fetch_rel

    def fetch_rel(self, *a, **k):
        calls[0] += 1
        return orig_fr(self, *a, **k)

    monkeypatch.setattr(stream.TwoRing, "fetch_rel", fetch_rel)
    sel_before, hx_before = dict(ql.SELLOOP_TRACES), len(qf.HXP1A_TRACES)
    r = tf._fold_run(monkeypatch, scen, sink=sink)
    r["fetch_rel_calls"] = calls[0]
    r["sel_traced"] = {k: v - sel_before.get(k, 0) for k, v in ql.SELLOOP_TRACES.items() if v != sel_before.get(k, 0)}
    r["hx"] = list(qf.HXP1A_TRACES[hx_before:])
    return r


def _same(a: dict, b: dict, label: str) -> None:
    keys = ["res", "iq", "ck_new", "kr", "ir"] + (["export"] if "export" in a and "export" in b else [])
    for k in keys:
        np.testing.assert_array_equal(np.asarray(a[k]), np.asarray(b[k]), err_msg=f"{label}: {k}")
    print(f"HXP1A BITWISE {label}: {' / '.join(keys)} equal (blocks {a['block']} vs {b['block']})", flush=True)


@pytest.mark.parametrize("sink", [True, False], ids=["sink", "nosink"])
@pytest.mark.parametrize("scen", ["hx_d4_r8_8", "hx_d4_r4_16q"])
def test_hxp1a_rel_fetch_partial_cycle_bitwise(monkeypatch, scen, sink):
    """Port of dongruizi 634f1b7e36's test_partial_last_cycle_rel_fetch_bit_identical (MM): the L 5 / first="qsa" whole step
    with `rel_fetch` on vs off -> byte-identical outputs (scheduling only); the rel run decodes refills at trace time
    (fetch_rel called), the base run never does."""
    base = _run(monkeypatch, scen, sink=sink)
    rel = _run(monkeypatch, scen, rel=True, sink=sink)
    assert base["fetch_rel_calls"] == 0, ("base run used fetch_rel", base["fetch_rel_calls"])
    assert rel["fetch_rel_calls"] > 0, "rel_fetch run never called fetch_rel (not engaged)"
    _same(base, rel, f"REL {scen} sink={sink} (fetch_rel traced {rel['fetch_rel_calls']} times)")


SEL_CASES = [("hx_d4_r8_8", 1), ("hx_d4_r4_16q", 1), ("hx_d2_r4_16", 1), ("hx_d2_r4_16", 2)]


@pytest.mark.parametrize(("scen", "mode"), SEL_CASES, ids=[f"{s}-sel{m}" for s, m in SEL_CASES])
def test_hxp1a_selloop_x_l47f_bitwise(monkeypatch, scen, mode):
    """L1-SELLOOP on the fold's block: select_owned engaged (SELLOOP_TRACES and the HXP1A record), outputs and the sink export
    bitwise equal to the fold without it."""
    base = _run(monkeypatch, scen)
    sel = _run(monkeypatch, scen, sel=mode)
    assert base["sel_traced"] == {}, ("owned-slot loop traced with the flag off", base["sel_traced"])
    assert sel["sel_traced"], "select_owned not engaged on the fold's block (no owned-slot trace)"
    assert sel["hx"] and all(h[1] == mode and "L47F" in h[0] for h in sel["hx"]), sel["hx"]
    assert all(h[1] == 0 for h in base["hx"]), base["hx"]
    _same(base, sel, f"SEL{mode} {scen} (owned-slot traces {sel['sel_traced']})")


@pytest.mark.parametrize("scen", ["hx_d4_r8_8", "hx_d4_r4_16q", "hx_d2_r4_16"])
def test_hxp1a_qx_x_l47f_bitwise(monkeypatch, scen):
    """L1-QX on the fold: the fold's QX class is built (qx_early True) and the outputs / sink are bitwise the fold's without QX."""
    base = _run(monkeypatch, scen)
    qx = _run(monkeypatch, scen, qx=True)
    assert "Qx" not in base["block"] and base["block"].endswith(("L47FLeanBlock", "L47FIdxBlock")), base["block"]
    assert qx["block"].endswith(("L47FLeanQxBlock", "L47FIdxQxBlock")), qx["block"]
    assert qx["hx"] and all(h[2] is True for h in qx["hx"]), qx["hx"]
    _same(base, qx, f"QX {scen}")


@pytest.mark.parametrize("scen", ["hx_d4_r4_16q", "hx_d4_r8_8"])
def test_hxp1a_composed_l01_bitwise_and_sink(monkeypatch, scen):
    """All three on (rel_fetch + select_owned 1 + qx_early) vs the fold alone: bitwise; and the composed run's sink is the stock
    `selected` of the stock selection on every rank / live row / column (test_l1l47f's reference and served wrapper)."""
    base = _run(monkeypatch, scen)
    allr = _run(monkeypatch, scen, rel=True, sel=1, qx=True)
    assert allr["fetch_rel_calls"] > 0 and allr["sel_traced"] and allr["hx"], (allr["fetch_rel_calls"], allr["sel_traced"], allr["hx"])
    assert all(h[1] == 1 and h[2] is True for h in allr["hx"]), allr["hx"]
    _same(base, allr, f"ALL {scen} ({allr['block']})")
    want, _sets, _agree = tf._sink_reference(allr)
    got = tf._fold_sink(allr)
    bad = [(rk, r) for rk in range(allr["R"]) for r in range(allr["B"]) if not np.array_equal(got[rk, r], want[r])]
    assert not bad, ("composed sink differs from the stock selected", bad[:8])
    print(f"HXP1A SINK {scen}: composed fold sink == stock selected on {allr['R']} ranks x {allr['B']} rows", flush=True)


def test_hxp1a_env_options_routing_and_planner(monkeypatch):
    """No kernel. Under the l01 whole-step keys + VLLM_TPU_MK_L47_FOLD=1 at main-KV DCP 4: indexed_options() carries select_owned 1
    and qx_early (no refusal); the fold's block is QSAFullStepGroupL47FIdxQxBlock with select_owned 1; with HXP1A_SELLOOP_L47F
    False the L1-V6 refusal returns (control). The planner at L 45 with rel_fetch plans 11 cycles + the QSA layer (no assert)."""
    from vllm_torchtpu.megakernel import planner
    from vllm_torchtpu.megakernel.exec_spec import ExecSpec
    from vllm_torchtpu.megakernel.models import qwen38
    from vllm_torchtpu.megakernel.wholestep import qsa_full_l47f as qf
    from vllm_torchtpu.megakernel.wholestep.spec import wholestep_spec
    from vllm_torchtpu.megakernel_runtime import qwen38_wholestep_call as wsc

    env = dict(tf.S1, **IDXQ, **{SEL_ENV: "1", QX_ENV: "1", tf.FOLD_ENV: "1", tf.DCP_ENV: "4"})
    for e, v in env.items():
        monkeypatch.setenv(e, v)
    monkeypatch.setattr(wsc, "SHARD_INDEX", True, raising=False)
    monkeypatch.setattr(wsc, "UNION_ATTN", True, raising=False)
    monkeypatch.setattr(wsc, "LOOP_REQUESTS", True, raising=False)
    io = wsc.indexed_options()
    assert io.get("select_owned") == 1 and io.get("qx_early") is True and io.get("dcp") == 4, io
    opts = dict(max_groups=65536, pages_per_seq=2048, carrier="fp8", n_layers=12, **io, **wsc._l47f_options(45, 4))
    blk = qf.lean_step_block(dict(opts), dict(budget=512))
    assert type(blk).__name__ == "QSAFullStepGroupL47FIdxQxBlock" and blk.select_owned == 1 and blk.qx_early is True, (
        type(blk).__name__, blk.select_owned, blk.qx_early)
    monkeypatch.setattr(wsc, "HXP1A_SELLOOP_L47F", False)
    with pytest.raises(ValueError, match="refused together with VLLM_TPU_MK_L47_FOLD"):
        wsc.indexed_options()
    monkeypatch.setattr(wsc, "HXP1A_SELLOOP_L47F", True)
    for L, nq in ((44, 11), (45, 12)):
        tiles = dataclasses.replace(wsc.wholestep_tiles(16, 65536), rel_fetch=True)
        spec = wholestep_spec(qwen38.FULL, 8, L=L, first="qsa", pool_gdn=True, qsa=dict(budget=512), step=True,
                              indexed=dict(opts, n_layers=nq, **({} if L == 45 else {"l47_sink": False})))
        p = planner.plan(spec, ExecSpec(R=8, B=16, T=4, ctx=128, tiles=tiles))
        want = (L // 4) * p.t_cycle + (p.branch_tiles[0] if L % 4 == 1 else 0)
        assert p.T_TOTAL == want, (L, p.T_TOTAL, want)
        print(f"HXP1A PLAN L {L}: rel_fetch planned, T_TOTAL {p.T_TOTAL} = {L // 4} x {p.t_cycle} + {p.T_TOTAL - (L // 4) * p.t_cycle}",
              flush=True)
    print(f"HXP1A OPTIONS: select_owned {io['select_owned']} qx_early {io['qx_early']} -> {type(blk).__name__}; refusal control raised",
          flush=True)


def test_hxp1a_kvw_output_order(monkeypatch):
    """No kernel. With VLLM_TPU_MK_QSA_WRITE_ALL=1 + _KVAL=1 and the fold (L 45), the whole-step kernel's extra outputs are KV / KR /
    IR, the sink, then CK_NEW / RING_NEW: the call's outs[6] is the sink and `_kvw_outs` takes CK_NEW / RING_NEW (the last two)."""
    import jax
    from jax.sharding import Mesh

    from vllm_torchtpu.megakernel.models import qwen38
    from vllm_torchtpu.megakernel.wholestep.qsa_full_c import CK_NEW, RING_NEW
    from vllm_torchtpu.megakernel.wholestep.qsa_full_l47f import SINK_IDS
    from vllm_torchtpu.megakernel_runtime import qwen38_wholestep_call as wsc
    from vllm_torchtpu.megakernel_runtime.qwen38_gdn_state import Qwen38GdnPoolLayout
    from vllm_torchtpu.megakernel_runtime.qwen38_wholestep_cache import QSALayerCache

    env = dict(tf.S1, **IDXQ, **{SEL_ENV: "1", QX_ENV: "1", tf.FOLD_ENV: "1", tf.DCP_ENV: "4",
                                 "VLLM_TPU_MK_QSA_WRITE_ALL": "1", "VLLM_TPU_MK_QSA_WRITE_KVAL": "1"})
    for e, v in env.items():
        monkeypatch.setenv(e, v)
    monkeypatch.setattr(wsc, "SHARD_INDEX", True, raising=False)
    monkeypatch.setattr(wsc, "UNION_ATTN", True, raising=False)
    monkeypatch.setattr(wsc, "LOOP_REQUESTS", True, raising=False)
    got = {}

    class _Stop(Exception):
        pass

    def capture(mesh, spec, ex, extra_outs=()):
        got["extra"] = tuple(extra_outs)
        raise _Stop

    monkeypatch.setattr(wsc, "make_flat_segment_step", capture)
    mesh = Mesh(np.array(jax.devices()[:8]), ("tp",))
    layout = Qwen38GdnPoolLayout(pool_shape=(4096, 512, 1, 4, 256), pool_dtype="float8_e4m3fn")
    layers = [QSALayerCache(compressed_slot=o % 2, main_slot=(o + 1) % 2) for o in range(12)]
    with pytest.raises(_Stop):
        wsc.build_wholestep_call(mesh, qwen38.FULL, 16, layout, layers, L=45, budget=512, max_groups=65536, norm_eps=1e-6,
                                 rotary_dim=64)
    names = ("res", "conv_ck", "rec_ck") + got["extra"]
    assert names[6] == SINK_IDS, names
    assert wsc._kvw_outs(names) == (CK_NEW, RING_NEW), (names, wsc._kvw_outs(names))
    assert SINK_IDS not in wsc._kvw_outs(names)
    print(f"HXP1A KVW ORDER: outputs {names}; outs[6] = {names[6]}; _kvw_outs -> {wsc._kvw_outs(names)}", flush=True)


def test_mkglue_selloop_composed_with_l47_fold(monkeypatch):
    """b75f878b6b's C4 (test_l1v6_compose.py): SELECT_OWNED with L47_FOLD carries select_owned (q38 HXP1A); with
    HXP1A_SELLOOP_L47F False the L1-V6 refusal returns. Either alone builds its usual options."""
    from vllm_torchtpu.megakernel_runtime import qwen38_wholestep_call as wsc

    sel, l47 = "VLLM_TPU_MK_SELECT_OWNED", "VLLM_TPU_MK_L47_FOLD"
    monkeypatch.setenv(sel, "1")
    monkeypatch.setenv(l47, "1")
    assert wsc._selloop_options() == {"select_owned": 1}
    monkeypatch.setattr(wsc, "HXP1A_SELLOOP_L47F", False)
    with pytest.raises(ValueError, match="refused together with VLLM_TPU_MK_L47_FOLD=1"):
        wsc._selloop_options()
    monkeypatch.setattr(wsc, "HXP1A_SELLOOP_L47F", True)
    monkeypatch.delenv(l47)
    assert wsc._selloop_options() == {"select_owned": 1}
    monkeypatch.setenv(l47, "1")
    monkeypatch.delenv(sel)
    assert wsc._selloop_options() == {}
    print("MKGLUE C4 SELECT_OWNED x L47_FOLD: composed (refused with HXP1A_SELLOOP_L47F False); each alone as before",
          flush=True)


@pytest.mark.parametrize("dcp", [2, 4])
def test_l47f_and_qx_together_compose_at_build(monkeypatch, dcp):
    """q38 HXP1A: with both on, the fold's QX class is built (was: refused at build, the L1-V5 contract above)."""
    from vllm_torchtpu.megakernel.wholestep.qsa_full_l47f import lean_step_block

    indexed = v5._indexed(monkeypatch, fold=True, qx=True, dcp=dcp)
    assert indexed.get("qx_early") is True and indexed.get("l47_sink") is True, indexed
    b = lean_step_block(dict(indexed), dict(budget=v5.K))
    assert type(b).__name__.endswith("L47FLeanQxBlock") and b.l47_sink and b.qx_early is True, type(b).__name__
    print(f"V5 L47FxQX dcp={dcp}: composed at build (q38 HXP1A): {type(b).__name__}", flush=True)


def test_l47f_and_gdn_rel_fetch_together_compose_at_plan(monkeypatch):
    """STACK-D v5 (q38 L1-V5) refused L47-FOLD-S1's partial last cycle (L 45) with GDN-REL-FETCH (VLLM_TPU_MK_GDN_INK bit 2:
    the whole step's tiles with rel_fetch=True) at plan time. q38 HXP1A ports dongruizi 634f1b7e36 (MM): fetch_rel refills a
    partial last cycle by T_TOTAL, and the planner assert is dropped, so L 45 + INK=2 plans (11 cycles + the QSA layer).
    Controls: INK=2 at L 44 plans; L 45 with INK=0 plans the same T_TOTAL."""
    from vllm_torchtpu.megakernel import planner
    from vllm_torchtpu.megakernel.exec_spec import ExecSpec
    from vllm_torchtpu.megakernel.models import qwen38
    from vllm_torchtpu.megakernel.wholestep.spec import wholestep_spec
    from vllm_torchtpu.megakernel_runtime.qwen38_wholestep_call import wholestep_tiles

    g, R = qwen38.FULL, 8

    def plan(L, ink):
        monkeypatch.setenv("VLLM_TPU_MK_GDN_INK", ink)
        nq = -(-L // 4)
        spec = wholestep_spec(g, R, L=L, first="qsa", pool_gdn=True, qsa=dict(budget=512), step=True,
                              indexed=dict(max_groups=65536, pages_per_seq=2048, carrier="fp8", n_layers=nq))
        t = wholestep_tiles(16, 65536)
        assert bool(t.rel_fetch) == (ink == "2"), (ink, t.rel_fetch)
        return planner.plan(spec, ExecSpec(R=R, B=16, T=4, ctx=128, tiles=t))

    p45 = plan(45, "2")  # q38 HXP1A: composed (was: pytest.raises(AssertionError, match="rel_fetch off"))
    assert p45.T_TOTAL == 11 * p45.t_cycle + p45.branch_tiles[0], (p45.T_TOTAL, p45.t_cycle, p45.branch_tiles)
    assert plan(44, "2").T_TOTAL > 0
    assert plan(45, "0").T_TOTAL == p45.T_TOTAL
    print("V5 L47FxGDNINK: L 45 + rel_fetch plans (q38 HXP1A); L 44 + INK=2 and L 45 + INK=0 plan", flush=True)
