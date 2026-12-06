# SPDX-License-Identifier: Apache-2.0
"""The DSA index's tile fill at tile boundaries, DCP4: `mk_program.fill`'s
R_NITILES tiles of kg owned keys cover every live request's visible extent
on each member, and its tile table lists each of those tiles.

The extent is the one the builder's tile-bound guard checks (serving-roofline
bottomup/templates/qsa_index.py `_guard_req`): the member's owned count of the
request's cached length where the index is written at the cuts (`own_scan`,
the step's own keys from the staged records), else of its sequence with the
step's rows; every row's visible owned count (the index's rvis, row r at the
cached length + r + 1) is at most the latter. A request past its tiles is
read KEY_NONE past them, so a short R_NITILES drops keys.

Cases: cached lengths one under, at and one over k tiles of positions
(k kg x dcp), sequences whose scanned owned keys on the member are one under,
at and one over k kg, a request of no context, a request at the context cap,
and the captured d127 step (data/mk_d127_128tok_c1s0.npz, when present). CPU
only.
"""

import os

import numpy as np
import pytest
import torch

from vllm_torchtpu.runner import mk_program as MP
from vllm_torchtpu.runner import mk_tables as MT

WORLD, IL, KG, T, PAGE, CAP = 4, 4, 2048, 4, 256, 131072
SLOTS = {"S_RANK": 0, "S_WORLD": 1, "S_NREQ": 2, "S_NITILES": 3, "S_ROWS": 4,
         "R_ROW0": 0, "R_CTX": 1, "R_NEW": 2, "R_ITILE0": 3, "R_NITILES": 4,
         "R_CTAB": 5}  # fmt: skip
REQ_WORDS = 8
CAPTURE = os.path.join(os.path.dirname(__file__), "data", "mk_d127_128tok_c1s0.npz")


def owned(n: int, member: int) -> int:
    """Positions among [0, n) a DCP member owns (qsa_math.dcp_owned)."""
    cyc = WORLD * IL
    return n // cyc * IL + min(max(n % cyc - member * IL, 0), IL)


def least_seq(target: int, member: int, off: int) -> int:
    """The least sequence length (the step's rows included) whose scanned
    keys, owned(seq - off), reach `target` on the member."""
    lo, hi = off, CAP
    while lo < hi:
        mid = (lo + hi) // 2
        if owned(mid - off, member) >= target:
            hi = mid
        else:
            lo = mid + 1
    assert owned(lo - off, member) == target, (target, member, off)
    return lo


def boundary_contexts(member: int, own_scan: bool) -> list[int]:
    """Each case's cached length."""
    off = 0 if own_scan else T
    ctx = []
    for k in (1, 2, 7):
        ctx += [k * KG * WORLD + d for d in (-1, 0, 1)]
        ctx += [least_seq(k * KG + d, member, off) - T for d in (-1, 0, 1)]
    return ctx + [0, CAP - T]


def spec_for(
    member: int, ireq: int, share_pos: int, own_scan: bool, itrip: int, itiles_cap: int
) -> dict:
    kind = {"ireq": ireq, "ct_cap": 1024, "itiles_cap": itiles_cap, "kg": KG,
            "cpage": 256, "share_pos": share_pos, "irows": ireq * T,
            "orows": ireq * T, "a2a": False, "picks": True,
            "own_scan": own_scan, "itrip": itrip, "prefix_i": "dsai_t0",
            "prefix_m": "dsam_t0", "prefix_r": "dsar_t0"}  # fmt: skip
    return {"slots": SLOTS, "req_words": REQ_WORDS, "share_row0": 5, "T": T,
            "world": WORLD, "il": IL, "member": member, "ctx_cap": CAP,
            "nl": [], "gscal": [], "trig": [], "grid_pt": 128,
            "dsa": {"t0": kind}}  # fmt: skip


def run_fill(seq, qsl, bt, member, *, ireq, share_pos, own_scan, itrip, num_pages):
    rows = 4 * len(seq)
    g = MT.TableGeometry.for_cap(ctx_cap=CAP, num_pages=num_pages, page=PAGE,
                                 dcp=WORLD, interleave=IL, member=member)  # fmt: skip
    tb = MT.fill_tables(torch.from_numpy(seq), torch.from_numpy(qsl),
                        torch.from_numpy(bt), rows, g)  # fmt: skip
    most = -(-owned(CAP, 0) // KG)
    itiles_cap = -(-(ireq * most) // 8) * 8
    spec = spec_for(member, ireq, share_pos, own_scan, itrip, itiles_cap)
    lens = {"dsai_t0_scal": 8, "dsam_t0_scal": 8, "dsar_t0_scal": 8,
            "dsai_t0_req": 1, "dsai_t0_itile": 1, "dsai_t0_pgt": 1}  # fmt: skip
    cs = torch.zeros((CAP, 64), dtype=torch.bfloat16)
    out = MP.fill(spec, tb, lens, cs)
    req = out["dsai_t0_req"].numpy().reshape(ireq, REQ_WORDS)
    itile = out["dsai_t0_itile"].numpy().reshape(itiles_cap, 4)
    scal = out["dsai_t0_scal"].numpy()
    return tb, req, itile, scal, itiles_cap


def check_cover(
    ctx_all, member, *, ireq, share_pos, own_scan, req, itile, scal, itiles_cap
):
    """Every live request of the share: its tiles cover the guard's extent and
    every row's visible owned count, and the tile table lists its tiles."""
    q0 = share_pos * ireq
    live = ctx_all[q0 : q0 + ireq]
    total = 0
    bad = []
    for j, c in enumerate(live):
        c = int(c)
        nt, t0 = int(req[j, SLOTS["R_NITILES"]]), int(req[j, SLOTS["R_ITILE0"]])
        ext = owned(c if own_scan else c + T, member)
        rvis = [owned(c + r + 1, member) for r in range(T)]
        if int(req[j, SLOTS["R_CTX"]]) != c:
            bad.append(f"request {q0 + j}: R_CTX {req[j, SLOTS['R_CTX']]} != {c}")
        if nt * KG < ext:
            bad.append(f"request {q0 + j} ctx {c}: {nt} tiles x {KG} < extent {ext}")
        if not own_scan and nt * KG < max(rvis):
            bad.append(f"request {q0 + j} ctx {c}: {nt} tiles < rows' visible {rvis}")
        if t0 != total:
            bad.append(
                f"request {q0 + j}: first tile {t0}, the tiles before it {total}"
            )
        if t0 + nt > itiles_cap:
            bad.append(
                f"request {q0 + j}: tiles to {t0 + nt} past the table's {itiles_cap}"
            )
        for k in range(nt):
            if t0 + k < itiles_cap and itile[t0 + k, :2].tolist() != [j, k]:
                bad.append(f"tile {t0 + k}: {itile[t0 + k, :2].tolist()} != {[j, k]}")
        total += nt
    if int(scal[SLOTS["S_NITILES"]]) < total:
        bad.append(
            f"S_NITILES {scal[SLOTS['S_NITILES']]} < the requests' {total} tiles"
        )
    if int(scal[SLOTS["S_NREQ"]]) != len(live):
        bad.append(f"S_NREQ {scal[SLOTS['S_NREQ']]} != {len(live)}")
    return bad


@pytest.mark.parametrize("itrip", [1, 2])
@pytest.mark.parametrize("own_scan", [False, True])
@pytest.mark.parametrize("member", [0, 1, 2, 3])
def test_tiles_cover_the_extent_at_tile_boundaries(member, own_scan, itrip):
    ctx = np.asarray(boundary_contexts(member, own_scan), np.int32)
    n = len(ctx)
    seq = ctx + T
    qsl = (np.arange(n + 1) * 4).astype(np.int32)
    width = -(-CAP // (PAGE * WORLD))
    bt = (np.arange(n)[:, None] * width + np.arange(width)[None, :]).astype(np.int32)
    num_pages = n * width
    for ireq, share_pos in ((n, 0), (-(-n // 2), 0), (-(-n // 2), 1)):
        tb, req, itile, scal, cap = run_fill(
            seq, qsl, bt.reshape(-1), member, ireq=ireq, share_pos=share_pos,
            own_scan=own_scan, itrip=itrip, num_pages=num_pages)  # fmt: skip
        assert tb["ctx"].tolist() == ctx.tolist()
        bad = check_cover(ctx, member, ireq=ireq, share_pos=share_pos,
                          own_scan=own_scan, req=req, itile=itile, scal=scal,
                          itiles_cap=cap)  # fmt: skip
        assert not bad, bad


@pytest.mark.parametrize("own_scan", [False, True])
@pytest.mark.parametrize("member", [0, 1, 2, 3])
def test_tiles_cover_the_captured_step(member, own_scan):
    if not os.path.exists(CAPTURE):
        pytest.skip("no captured step")
    cap = dict(np.load(CAPTURE))
    n = int(np.count_nonzero(np.diff(cap["query_start_loc"])))
    seq, qsl = cap["seq_lens"], cap["query_start_loc"]
    ctx = (seq[:n] - np.diff(qsl)[:n]).astype(np.int32)
    tb, req, itile, scal, icap = run_fill(
        seq, qsl, cap["block_tables"], member, ireq=n, share_pos=0,
        own_scan=own_scan, itrip=1, num_pages=int(cap["num_pages"]))  # fmt: skip
    assert tb["ctx"][:n].tolist() == ctx.tolist()
    bad = check_cover(ctx, member, ireq=n, share_pos=0, own_scan=own_scan,
                      req=req, itile=itile, scal=scal, itiles_cap=icap)  # fmt: skip
    assert not bad, bad


def test_admission_keeps_sequences_within_the_fills_cap():
    """`fill` clamps cached lengths to ctx_cap - T, which would shorten a
    request's tiles; the classifier declines a step whose longest sequence
    passes ctx_cap, so an admitted step never reaches the clamp."""
    kw = dict(num_chunks=1, has_encoder=False, buckets=[128], runner_rows=4,
              ctx_cap=CAP, pads_rows=True)  # fmt: skip
    assert MT.classify_step([MT.ReqView(4, 3, False, CAP)], **kw).reason == "mk"
    assert (
        MT.classify_step([MT.ReqView(4, 3, False, CAP + 1)], **kw).reason == "ctx_cap"
    )
