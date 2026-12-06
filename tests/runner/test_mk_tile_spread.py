# SPDX-License-Identifier: Apache-2.0
"""The DSA index's tile tables under the spread lay, from one capture's page
table: `mk_program.fill` (the serving wrapper's fill, which the runner's ws
arm runs through CutOp) and serving-roofline's bench build
(bottomup/templates/qsa_step.py `build_dsa`, spread) both call
bottomup/templates/qsa_tiles.py `index_tables_spread`, and give equal page and
tile tables: each tile's request and tile, its pages, the tiles padding the
count to whole trips, and every request's tiles.

The capture is data/mk_d127_128tok_c1s0.npz (DCP4, 2,904 pages, every member
reading one block table, a page the ordinal mod the pool's pages as the
wrapper's fill_tables reads it); its first four live requests, each member, the scan
of cached positions (`own_scan`) and of the whole sequence. Needs a
serving-roofline tree (TPU_MK_PROGRAM_ROOT, or the module importable). CPU
only.
"""

import importlib
import os
import sys

import numpy as np
import pytest
import torch

from vllm_torchtpu.runner import mk_program as MP
from vllm_torchtpu.runner import mk_tables as MT

CAPTURE = os.path.join(os.path.dirname(__file__), "data", "mk_d127_128tok_c1s0.npz")
WORLD, IL, KG, T, PAGE, TRIP, NREQ = 4, 4, 2048, 4, 256, 8, 4
SLOTS = {"S_RANK": 0, "S_WORLD": 1, "S_NREQ": 2, "S_NITILES": 3, "S_ROWS": 4,
         "R_ROW0": 0, "R_CTX": 1, "R_NEW": 2, "R_ITILE0": 3, "R_NITILES": 4,
         "R_CTAB": 5}  # fmt: skip
REQ_WORDS = 8


def _bottomup():
    root = os.environ.get("TPU_MK_PROGRAM_ROOT", "")
    if root and root not in sys.path:
        sys.path.insert(0, root)
    try:
        return (importlib.import_module("bottomup.templates.qsa_step"),
                importlib.import_module("bottomup.templates.qsa_cfg"))  # fmt: skip
    except ImportError:
        pytest.skip("no serving-roofline tree")


def _capture():
    if not os.path.exists(CAPTURE):
        pytest.skip("no captured step")
    cap = dict(np.load(CAPTURE))
    width = cap["block_tables"].size // cap["seq_lens"].size
    seq = cap["seq_lens"][:NREQ].astype(np.int32)
    qsl = (np.arange(NREQ + 1) * T).astype(np.int32)
    bt = cap["block_tables"].reshape(-1, width)[:NREQ].astype(np.int32)
    return seq, qsl, bt, int(cap["num_pages"]), width


def _inputs(seq, qsl, bt, member, own_scan, num_pages, width, cap_tiles, spread=True):
    g = MT.TableGeometry.for_cap(ctx_cap=131072, num_pages=num_pages, page=PAGE,
                                 dcp=WORLD, interleave=IL, member=member)  # fmt: skip
    tb = MT.fill_tables(torch.from_numpy(seq), torch.from_numpy(qsl),
                        torch.from_numpy(bt.reshape(-1)), T * NREQ, g)  # fmt: skip
    kind = {"ireq": NREQ, "ct_cap": width, "itiles_cap": cap_tiles, "kg": KG,
            "cpage": PAGE, "share_pos": 0, "irows": NREQ * T, "orows": NREQ * T,
            "a2a": False, "picks": True, "own_scan": own_scan, "itrip": TRIP,
            "spread": spread, "prefix_i": "dsai_t0", "prefix_m": "dsam_t0",
            "prefix_r": "dsar_t0"}  # fmt: skip
    spec = {"slots": SLOTS, "req_words": REQ_WORDS, "share_row0": 5, "T": T,
            "world": WORLD, "il": IL, "member": member, "ctx_cap": 131072,
            "nl": [], "gscal": [], "trig": [], "grid_pt": 128,
            "dsa": {"t0": kind}}  # fmt: skip
    lens = {"dsai_t0_scal": 8, "dsam_t0_scal": 8, "dsar_t0_scal": 8,
            "dsai_t0_req": 1, "dsai_t0_itile": 1, "dsai_t0_pgt": 1}  # fmt: skip
    return spec, tb, lens


def _wrapper(seq, qsl, bt, member, own_scan, num_pages, width, cap_tiles, spread=True):
    spec, tb, lens = _inputs(
        seq, qsl, bt, member, own_scan, num_pages, width, cap_tiles, spread
    )
    out = MP.fill(spec, tb, lens, torch.zeros((131072, 64), dtype=torch.bfloat16))
    return (out["dsai_t0_pgt"].numpy().reshape(cap_tiles, -1),
            out["dsai_t0_itile"].numpy().reshape(cap_tiles, 4),
            out["dsai_t0_req"].numpy().reshape(NREQ, REQ_WORDS),
            int(out["dsai_t0_scal"].numpy()[SLOTS["S_NITILES"]]))  # fmt: skip


def _bench(QS, QC, seq, bt, member, own_scan, cap_tiles, num_pages):
    ctx = [int(s) - T for s in seq]
    cfg = QC.QSACfg(
        ikind="dsa", world=WORLD, dcp_il=IL, idx_heads=32, idx_dim=128, rot=64,
        topk=2048, T=T, req_cap=NREQ, ireq_cap=NREQ, gcap=49152, kg=KG,
        cpage=PAGE, itiles_cap=cap_tiles, depth=4, itrip=TRIP,
    )  # fmt: skip
    pages = [list(np.remainder(r, num_pages)) for r in bt]
    st = QS.build_dsa(
        cfg, ctx, rank=member, seed=3, reference=False, cached_tiles=own_scan,
        spread=True, pages=pages,
    )  # fmt: skip
    pieces = KG // PAGE
    req = np.asarray(st.tables["qsai_req"]).reshape(NREQ, -1)
    return (np.asarray(st.tables["qsai_pgt"]).reshape(cap_tiles, pieces),
            np.asarray(st.tables["qsai_itile"]).reshape(cap_tiles, 4), req,
            int(np.asarray(st.tables["qsai_scal"])[QC.S_NITILES]), QC)  # fmt: skip


@pytest.mark.parametrize("own_scan", [True, False])
@pytest.mark.parametrize("member", [0, 1, 2, 3])
def test_wrapper_and_bench_lay_equal_spread_tables(member, own_scan):
    QS, QC = _bottomup()
    seq, qsl, bt, num_pages, width = _capture()
    cap_tiles = 64
    wpg, wit, wreq, wn = _wrapper(
        seq, qsl, bt, member, own_scan, num_pages, width, cap_tiles
    )
    bpg, bit, breq, bn, QC = _bench(
        QS, QC, seq, bt, member, own_scan, cap_tiles, num_pages
    )
    assert wn == bn, (wn, bn)
    for f in ("R_ITILE0", "R_NITILES", "R_CTX"):
        w, b = wreq[:, SLOTS[f]], breq[:, int(getattr(QC, f))]
        assert np.array_equal(w, b), (f, w, b)
    assert np.array_equal(wit[:wn, :2], bit[:wn, :2]), (wit[:wn, :2], bit[:wn, :2])
    bad = np.argwhere(wpg[:wn] != bpg[:wn])
    assert not bad.size, (
        bad[:8].tolist(),
        wpg[:wn][tuple(bad[:8].T)],
        bpg[:wn][tuple(bad[:8].T)],
    )
    # The control: the wrapper's tables without the spread differ from these in
    # the tails and padding tiles alone.
    opg, oit, _oreq, on = _wrapper(seq, qsl, bt, member, own_scan, num_pages, width,
                                   cap_tiles, spread=False)  # fmt: skip
    moved = np.argwhere(opg[:wn] != bpg[:wn])
    nraw = int(wreq[:, SLOTS["R_NITILES"]].sum())
    print(
        f"SPREAD_GATE member {member} own_scan {own_scan}: tiles {wn} (real {nraw}); "
        f"entries the spread moves {len(moved)}, in padding tiles "
        f"{int((moved[:, 0] >= nraw).sum()) if moved.size else 0}"
    )
    assert on == wn and moved.size, "the control must differ"
    assert np.array_equal(oit[:nraw], wit[:nraw])


def test_fill_traces_with_spread():
    """The fill of a spread kind traces whole under dynamo (as the step graph is
    compiled) once qsa_tiles is bound ahead (`bind_tile_spread`, the build's
    call), and gives the eager fill's tables; with nothing bound the trace stops
    at the fill's import (the control: an import inside the traced fill)."""
    _bottomup()
    seq, qsl, bt, num_pages, width = _capture()
    spec, tb, lens = _inputs(seq, qsl, bt, 1, True, num_pages, width, 64)
    cos = torch.zeros((131072, 64), dtype=torch.bfloat16)

    def step(tb_):
        return MP.fill(spec, tb_, lens, cos)

    saved = MP._QSA_TILES
    try:
        MP._QSA_TILES = None
        torch._dynamo.reset()
        with pytest.raises(Exception, match="import_module"):
            torch.compile(step, fullgraph=True, backend="eager")(tb)
    finally:
        MP._QSA_TILES = saved
    MP.bind_tile_spread(spec)
    torch._dynamo.reset()
    traced = torch.compile(step, fullgraph=True, backend="eager")(tb)
    eager = step(tb)
    for k in ("dsai_t0_pgt", "dsai_t0_itile", "dsai_t0_req", "dsai_t0_scal"):
        assert torch.equal(traced[k], eager[k]), k
