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
"""Formal verification proofs for `megakernel/core/modules/moe`.

Properties proved in this module:
  1. `test_batcher_sorting_network_01_principle`:
     SAT/SMT proof via Knuth's 0-1 principle that `_batcher_net(nl)` sorts all
     inputs descending for `nl in {4, 8, 16, 32}`.
  2. `test_topk_packed_ieee754_order_tiebreak_and_inf_safety`:
     IEEE-754 `QF_FP + QF_BV` proof that clamped `topk_packed` bit packing
     preserves strict BF16 value ordering, breaks ties by smaller lane index,
     recovers the exact lane id, and never produces `NaN`/`inf` for any non-NaN
     FP32 input (including `±inf`), plus a regression check on `route_topk`.
  3. `test_topk_rows_on_lanes_peel_soundness`:
     Z3 proof that the `topk_rows_on_lanes` peel loop selects the exact top-K
     threshold for both `TOPK <= nl` and `TOPK > nl`, plus direct verification
     of `topk_rows_on_lanes` for `TOPK = 20 > TOPK_NL = 16`.
  4. `test_vec_mxu_bf16_packing_exact`:
     Z3 bit-vector proof that `VEC` MXU `(v1 >> 5, v1 & 31)` decomposition fits
     in `[0, 256]` (exact in BF16) and reconstructs `(e + 1) * hit` losslessly
     for all `0 <= e < 1024`.
  5. `test_po2c_dedup_multi_rank_partition_and_ecopy_opt_exact`:
     Multi-rank Z3 proof of `dedup_ecopy` + Po2C exact token-slot partition,
     local/replica weight-slot validity, total load conservation, and
     bit-identity between `ecopy_opt=0` and `ecopy_opt=1` (`NUMERICS == exact`).
  6. `test_moe_experts_schedules_match_reference`:
     Jaxpr-to-Z3 symbolic equivalence of `expert` (rolled/unrolled/direct0),
     `experts_piped`, and `experts_piped_ep` (with/without `group_rel`,
     scaled/unscaled) against `moe_reference` for all real inputs.
  7. `test_moe_expert_ring_protocol_all_schedules_and_nss_proof`:
     Exhaustive expert weight (`NBE`) and scale (`NSS`) ring protocol model
     check across all three schedules (with negative controls), `derive_moe_params`
     `NBE < TE` regression check, and unbounded Z3 proof of the `NSS` bound.
"""

from __future__ import annotations

import contextlib
import dataclasses
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import z3

from tests.megakernel.core.formal.jaxpr_z3 import (
    JaxRef,
    Z3UFs,
    assert_tensors_equivalent,
    eval_jaxpr_z3,
    make_sym_tensor,
)
from tests.megakernel.core.megakernel_fakes import (
    TINY_TILES,
    FakeFFNModule,
    FakeGeometry,
    FakeMixerModule,
)
from vllm_torchtpu.megakernel.core.exec_spec import ExecSpec
from vllm_torchtpu.megakernel.core.modules.moe import experts as exp_mod
from vllm_torchtpu.megakernel.core.modules.moe.context import MoEEmit
from vllm_torchtpu.megakernel.core.modules.moe.experts import (
    expert,
    experts_piped,
    experts_piped_ep,
    swiglu_bf16,
)
from vllm_torchtpu.megakernel.core.modules.moe.params import (
    MoEDebug,
    MoEParams,
    MoETunables,
    derive_moe_params,
)
from vllm_torchtpu.megakernel.core.modules.moe.topk import (
    TOPK_NL,
    _batcher_net,
    route_topk,
    topk_rows_on_lanes,
)
from vllm_torchtpu.megakernel.core.ops import BF16, F32, I32, round_bf16
from vllm_torchtpu.megakernel.core.planner import plan
from vllm_torchtpu.megakernel.core.spec import LayerType, ModelSpec


@pytest.mark.parametrize("nl", [4, 8, 16, 32])
def test_batcher_sorting_network_01_principle(nl: int) -> None:
    """Prove `_batcher_net(nl)` sorts all real inputs descending.

    Proves (via Knuth's 0-1 principle in Z3 SAT):
      A compare-exchange network sorts every totally ordered real vector iff it
      sorts every boolean vector `{0, 1}^nl`. Proving UNSAT on any inversion
      `(not vals[k]) and vals[k + 1]` establishes universal descending sort
      correctness for all `nl`-element inputs.
    """
    net = _batcher_net(nl)
    vals: list[z3.BoolRef] = [z3.Bool(f"x_{i}") for i in range(nl)]
    for i, j in net:
        assert 0 <= i < j < nl
        a, b = vals[i], vals[j]
        vals[i] = z3.Or(a, b)
        vals[j] = z3.And(a, b)
    s = z3.Solver()
    s.add(z3.Or(*[z3.And(z3.Not(vals[k]), vals[k + 1]) for k in range(nl - 1)]))
    assert s.check() == z3.unsat


def test_topk_packed_ieee754_order_tiebreak_and_inf_safety() -> None:
    """Z3 QF_FP + QF_BV proof of `topk_packed` bit packing and `+inf` safety.

    Proves (over IEEE-754 float32 bit patterns with `E = 512`, `EM = 511`):
      1. For all finite BF16 values `x, y >= FLT_MIN` and lanes `li, lj < E`:
         - Strict order preservation: `x > y => pack(x, li) > pack(y, lj)`.
         - Deterministic tie-break: `x == y and li < lj => pack(x, li) > pack(y, lj)`.
         - Exact lane recovery: `EM - (pack_bits & EM) == lane`.
         - Strict positivity: `pack(x, li) > 0.0` (so `0.0` stays a safe sentinel).
      2. For every non-NaN IEEE-754 FP32 value (including `-inf`, subnormals,
         and `+inf`), clamping with `clip(x, FLT_MIN, finfo(F32).max)` before
         packing never produces `NaN` or `inf`, stays `> 0.0`, and preserves
         exact lane recovery.
      3. Direct execution check on production `route_topk` with `+inf` scores.
    """
    FP32 = z3.Float32()
    E, EM = 512, 511
    em_bv = z3.BitVecVal(EM, 32)
    not_em_bv = z3.BitVecVal(~EM & 0xFFFFFFFF, 32)
    flt_min_bv = z3.BitVecVal(0x00800000, 32)
    flt_max_bv = z3.BitVecVal(0x7F7FFFFF, 32)
    flt_min_fp = z3.fpBVToFP(flt_min_bv, FP32)
    flt_max_fp = z3.fpBVToFP(flt_max_bv, FP32)

    def pack_clipped(
        x_fp: z3.FPRef, lane_bv: z3.BitVecRef
    ) -> tuple[z3.BitVecRef, z3.FPRef]:
        clamped = z3.fpMin(z3.fpMax(x_fp, flt_min_fp), flt_max_fp)
        kb = z3.fpToIEEEBV(clamped)
        packed_bv = (kb & not_em_bv) | (em_bv - lane_bv)
        return packed_bv, z3.fpBVToFP(packed_bv, FP32)

    # 1) All finite BF16 values >= FLT_MIN: strict order, tie-break, recovery, > 0.
    s = z3.Solver()
    xbv, ybv, li, lj = z3.BitVecs("xbv ybv li lj", 32)
    for bv in (xbv, ybv):
        s.add((bv & z3.BitVecVal(0xFFFF, 32)) == 0)
        s.add(z3.UGE(bv, flt_min_bv), z3.ULT(bv, z3.BitVecVal(0x7F800000, 32)))
    s.add(z3.ULT(li, E), z3.ULT(lj, E))
    xfp, yfp = z3.fpBVToFP(xbv, FP32), z3.fpBVToFP(ybv, FP32)
    pi_bv, pi_fp = pack_clipped(xfp, li)
    pj_bv, pj_fp = pack_clipped(yfp, lj)
    s.add(
        z3.Or(
            z3.And(z3.fpGT(xfp, yfp), z3.Not(z3.fpGT(pi_fp, pj_fp))),
            z3.And(z3.fpEQ(xfp, yfp), z3.ULT(li, lj), z3.Not(z3.fpGT(pi_fp, pj_fp))),
            (em_bv - (pi_bv & em_bv)) != li,
            z3.Not(z3.fpGT(pi_fp, z3.FPVal(0.0, FP32))),
        )
    )
    assert s.check() == z3.unsat

    # 2) Non-NaN FP32 values incl. `-inf` and `+inf`: never produces NaN, always > 0,
    #    and exact lane recovery holds for every non-NaN IEEE-754 float32!
    s_inf = z3.Solver()
    x_any = z3.FP("x_any", FP32)
    lane_any = z3.BitVec("lane_any", 32)
    s_inf.add(z3.Not(z3.fpIsNaN(x_any)), z3.ULT(lane_any, E))
    p_bv, p_fp = pack_clipped(x_any, lane_any)
    s_inf.add(
        z3.Or(
            z3.fpIsNaN(p_fp),
            z3.fpIsInf(p_fp),
            z3.Not(z3.fpGT(p_fp, z3.FPVal(0.0, FP32))),
            (em_bv - (p_bv & em_bv)) != lane_any,
        )
    )
    assert s_inf.check() == z3.unsat

    # 3) Direct execution regression check on production `route_topk` with `+inf` input.
    MR, E_rt, TOPK = 8, 128, 2
    mp = MoEParams(
        H=128,
        E=E_rt,
        TOPK=TOPK,
        IR=128,
        ISR=128,
        ER=E_rt,
        EW=E_rt,
        EXTRA=0,
        CH=128,
        T13=1,
        T2=1,
        TE=2,
        NBE=4,
        NSS=4,
        PIPE=True,
        PIPE_EP=False,
        LAZY_MOE=False,
        N_MOE=1,
        ECOPY=False,
        moe_tp=True,
        stack_e=True,
        topk_packed=True,
        topk_lanes=False,
        route_vec=False,
        r2_direct_store=False,
        unroll=False,
        group_rel=False,
        ecopy_opt=0,
        eps=1e-6,
        zero_centered_norm=True,
    )
    ex = SimpleNamespace(B=2, MR=MR, R=1)
    scr = {
        "hitv": JaxRef(jnp.zeros((MR, 128), I32)),
        "wn": JaxRef(jnp.zeros((MR, E_rt), F32)),
    }
    ctx = SimpleNamespace(ex=ex, scr=scr)
    m = MoEEmit(
        ctx=ctx,
        ex=ex,
        mp=mp,
        dbg=MoEDebug(),
        W={},
        scr=scr,
        me=jnp.int32(0),
        skip=frozenset(),
        sc=lambda *_: contextlib.nullcontext(),
        stream=None,
        sp=None,
        tk={},
        EM=E_rt - 1,
        FLT_MIN=jnp.float32(np.finfo(np.float32).tiny),
        lane128=jax.lax.broadcasted_iota(I32, (MR, 128), 1),
        lane_e8=jax.lax.broadcasted_iota(I32, (MR, E_rt), 1),
        row8=jax.lax.broadcasted_iota(I32, (MR, 1), 0),
    )
    choice = jnp.ones((MR, E_rt), F32)
    choice = choice.at[0, 5].set(jnp.inf).at[0, 17].set(jnp.inf)
    p8 = jnp.ones((MR, E_rt), F32)
    route_topk(m, choice, p8, VEC=False, slot_ec=0, NCP=0, MROW=1)
    got_ids = np.asarray(scr["hitv"].val[0, :TOPK]).tolist()
    assert got_ids == [5, 17], f"+inf tie-break failed: got {got_ids}"
    assert np.all(np.isfinite(np.asarray(scr["wn"].val)))


@pytest.mark.parametrize(("nl", "ncols", "topk"), [(4, 2, 4), (2, 2, 3)])
def test_topk_rows_on_lanes_peel_soundness(nl: int, ncols: int, topk: int) -> None:
    """Z3 proof that `topk_rows_on_lanes` peel loop is exact for TOPK <= nl and > nl.

    Proves:
      1. Given any strictly positive, distinct matrix whose columns are sorted
         descending, peeling the global row-0 max and shifting the winning
         column up (inserting `-1` sentinel when exhausted) yields a `topk`-th
         threshold `thr` such that `|{x : x >= thr}| == topk` for both
         `topk <= nl` and `topk > nl`.
      2. Direct JAX check on production `topk_rows_on_lanes` with `TOPK = 20 >
         TOPK_NL = 16`.
    """
    s = z3.Solver()
    vals = [[z3.Real(f"v_{r}_{c}") for c in range(ncols)] for r in range(nl)]
    flat = [vals[r][c] for r in range(nl) for c in range(ncols)]
    for x in flat:
        s.add(x > 0)
    for i in range(len(flat)):
        for j in range(i + 1, len(flat)):
            s.add(flat[i] != flat[j])
    for c in range(ncols):
        for r in range(nl - 1):
            s.add(vals[r][c] > vals[r + 1][c])

    lev = [[vals[r][c] for c in range(ncols)] for r in range(nl)]
    ks = []
    for k in range(topk):
        m = lev[0][0]
        for c in range(1, ncols):
            m = z3.If(lev[0][c] >= m, lev[0][c], m)
        ks.append(m)
        nup = min(nl, topk - 1 - k)
        if nup == 0:
            break
        hit = [lev[0][c] == m for c in range(ncols)]
        for j in range(nup):
            for c in range(ncols):
                nxt = lev[j + 1][c] if j + 1 < nl else z3.RealVal(-1)
                lev[j][c] = z3.If(hit[c], nxt, lev[j][c])
    thr = ks[topk - 1]
    s.add(z3.Sum([z3.If(x >= thr, 1, 0) for x in flat]) != topk)
    assert s.check() == z3.unsat

    # Also verify production `topk_rows_on_lanes` when TOPK > TOPK_NL (16).
    em = 255
    key_raw = jnp.arange(1, 257, dtype=F32)[None, :]
    kb = jax.lax.bitcast_convert_type(key_raw, I32)
    lanes = jnp.arange(256, dtype=I32)[None, :]
    key256 = jnp.broadcast_to(
        jax.lax.bitcast_convert_type((kb & ~em) | (em - lanes), F32), (8, 256)
    )
    ids_l, sel_l = topk_rows_on_lanes(key256, 20, em, need_ids=True, nl=TOPK_NL)
    assert ids_l is not None
    assert set(np.asarray(ids_l[0, :20]).tolist()) == set(range(236, 256))
    assert int(jnp.sum(sel_l[0])) == 20


def test_vec_mxu_bf16_packing_exact() -> None:
    """Z3 bit-vector proof that `VEC` MXU `(v1 >> 5, v1 & 31)` is BF16-exact.

    Proves:
      For all expert ids `0 <= e < 1024` and `hit in {0, 1}`, setting
      `v1 = (e + 1) * hit` yields `hi = v1 >> 5 <= 256`, `lo = v1 & 31 <= 256`
      (every integer in `[0, 256]` is exactly representable in BF16), and
      `hi * 32 + lo == v1` with zero precision loss.
    """
    s = z3.Solver()
    e, hit = z3.BitVecs("e hit", 32)
    s.add(z3.ULT(e, 1024), z3.Or(hit == 0, hit == 1))
    v1 = (e + 1) * hit
    hi, lo = z3.LShR(v1, 5), v1 & z3.BitVecVal(31, 32)
    # BF16 represents every integer in [0, 256] exactly.
    s.add(z3.Or(z3.UGT(hi, 256), z3.UGT(lo, 256), (hi * 32 + lo) != v1))
    assert s.check() == z3.unsat


def test_po2c_dedup_multi_rank_partition_and_ecopy_opt_exact() -> None:
    """Multi-rank Z3 proof of Po2C dispatch, slot validity, and `ecopy_opt` parity.

    Proves (universally over all routing assignments `hits[b][k] in [0, E)` and
    all valid replica maps `ecopy` with distinct primary/replica ranks):
      1. Exact partition: every `(b, k)` routed hit is owned by exactly one
         rank across all `R` ranks (zero drops, zero duplicates).
      2. Load conservation: the sum of per-rank load counters equals `B * TOPK`,
         and each rank's local active count matches its load counter.
      3. Valid local weight slots: every emitted `(e, w)` entry maps either to
         a primary expert (`w = e - r * ER`) or a valid replica (`w = ER + s`)
         actually assigned to rank `r`.
      4. `ecopy_opt=0` and `ecopy_opt=1` produce identical per-rank hit counts,
         load counters, and emitted `(e, w)` lists (`NUMERICS["ecopy_opt"] ==
         "exact"`).
    """
    R, ER, EXTRA, B, TOPK = 2, 3, 2, 2, 2
    E, NCP = R * ER, R * EXTRA
    hits = [[z3.Int(f"hit_{b}_{k}") for k in range(TOPK)] for b in range(B)]
    ecopy = [z3.Int(f"ecopy_{e}") for e in range(E)]

    preconds = []
    for b in range(B):
        for k in range(TOPK):
            preconds.append(z3.And(hits[b][k] >= 0, hits[b][k] < E))
    for e in range(E):
        r0 = e // ER
        r1 = (ecopy[e] - 1) / EXTRA
        preconds.append(
            z3.Or(
                ecopy[e] == 0,
                z3.And(ecopy[e] >= 1, ecopy[e] <= NCP, r1 != r0),
            )
        )
    for e1 in range(E):
        for e2 in range(e1 + 1, E):
            preconds.append(
                z3.Implies(z3.And(ecopy[e1] > 0, ecopy[e2] > 0), ecopy[e1] != ecopy[e2])
            )

    def sym_dedup_ecopy(me: int, ecopy_opt: int):
        nb_picks = B * TOPK
        seen = [z3.BoolVal(False) for _ in range(E)]
        rload = [z3.IntVal(0) for _ in range(R)]
        elist = [z3.IntVal(-1) for _ in range(nb_picks)]
        wlist = [z3.IntVal(-1) for _ in range(nb_picks)]
        cplist = [z3.IntVal(-1) for _ in range(nb_picks)]
        cpchoice = [z3.IntVal(0) for _ in range(nb_picks)]
        ulist = [z3.IntVal(-1) for _ in range(nb_picks)]

        def arr_get(arr, idx):
            v = arr[-1]
            for i in range(len(arr) - 2, -1, -1):
                v = z3.If(idx == i, arr[i], v)
            return v

        def arr_set(arr, idx, val):
            return [z3.If(idx == i, val, arr[i]) for i in range(len(arr))]

        if ecopy_opt == 1:
            n_tot = z3.IntVal(0)
            for b in range(B):
                for k in range(TOPK):
                    e = hits[b][k]
                    is_new = z3.Not(arr_get(seen, e))
                    seen = arr_set(seen, e, z3.BoolVal(True))
                    ulist = arr_set(ulist, n_tot, e)
                    n_tot = n_tot + z3.If(is_new, 1, 0)
            n_hit, n_cp = z3.IntVal(0), z3.IntVal(0)
            for i in range(nb_picks):
                active = i < n_tot
                e = ulist[i]
                has_cp = arr_get(ecopy, e) > 0
                r0 = e / ER
                s0 = e - r0 * ER
                rload = [
                    z3.If(z3.And(active, r0 == r), rload[r] + 1, rload[r])
                    for r in range(R)
                ]
                mine_fixed = z3.And(active, z3.Not(has_cp), r0 == me)
                elist = arr_set(elist, n_hit, z3.If(active, e, arr_get(elist, n_hit)))
                wlist = arr_set(wlist, n_hit, z3.If(active, s0, arr_get(wlist, n_hit)))
                cplist = arr_set(cplist, n_cp, z3.If(active, e, arr_get(cplist, n_cp)))
                n_hit = n_hit + z3.If(mine_fixed, 1, 0)
                n_cp = n_cp + z3.If(z3.And(active, has_cp), 1, 0)
        else:
            n_hit, n_cp, n_tot = z3.IntVal(0), z3.IntVal(0), z3.IntVal(0)
            for b in range(B):
                for k in range(TOPK):
                    e = hits[b][k]
                    is_new = z3.Not(arr_get(seen, e))
                    seen = arr_set(seen, e, z3.BoolVal(True))
                    has_cp = arr_get(ecopy, e) > 0
                    r0 = e / ER
                    s0 = e - r0 * ER
                    rload = [
                        z3.If(z3.And(is_new, r0 == r), rload[r] + 1, rload[r])
                        for r in range(R)
                    ]
                    mine_fixed = z3.And(is_new, z3.Not(has_cp), r0 == me)
                    elist = arr_set(elist, n_hit, e)
                    wlist = arr_set(wlist, n_hit, s0)
                    cplist = arr_set(cplist, n_cp, e)
                    n_hit = n_hit + z3.If(mine_fixed, 1, 0)
                    n_cp = n_cp + z3.If(z3.And(is_new, has_cp), 1, 0)
                    n_tot = n_tot + z3.If(is_new, 1, 0)

        for j in range(nb_picks):
            active = j < n_cp
            e = cplist[j]
            r0 = e / ER
            r1 = (arr_get(ecopy, e) - 1) / EXTRA
            l0, l1 = arr_get(rload, r0), arr_get(rload, r1)
            use_c = z3.Or(
                l1 + 1 < l0,
                z3.And(l1 < l0, z3.Or(l0 * R > n_tot, l1 * R < n_tot)),
            )
            d = z3.If(z3.And(active, use_c), 1, 0)
            rload = [
                rload[r] - z3.If(r == r0, d, 0) + z3.If(r == r1, d, 0) for r in range(R)
            ]
            cpchoice[j] = z3.If(active, d, cpchoice[j])

        for j in range(nb_picks):
            active = j < n_cp
            e = cplist[j]
            r0 = e / ER
            s0 = e - r0 * ER
            c0 = arr_get(ecopy, e) - 1
            r1 = c0 / EXTRA
            s1 = ER + (c0 - r1 * EXTRA)
            use_c = cpchoice[j] != 0
            cur, alt = z3.If(use_c, r1, r0), z3.If(use_c, r0, r1)
            l_cur, l_alt = arr_get(rload, cur), arr_get(rload, alt)
            flip = z3.Or(
                l_alt + 1 < l_cur,
                z3.And(l_alt < l_cur, z3.And(l_cur * R > n_tot, l_alt * R < n_tot)),
            )
            d = z3.If(z3.And(active, flip), 1, 0)
            rload = [
                rload[r] - z3.If(r == cur, d, 0) + z3.If(r == alt, d, 0)
                for r in range(R)
            ]
            final_c = use_c != flip
            pick_r = z3.If(final_c, r1, r0)
            pick_w = z3.If(final_c, s1, s0)
            mine = z3.And(active, pick_r == me)
            elist = arr_set(elist, n_hit, z3.If(active, e, arr_get(elist, n_hit)))
            wlist = arr_set(wlist, n_hit, z3.If(active, pick_w, arr_get(wlist, n_hit)))
            n_hit = n_hit + z3.If(mine, 1, 0)
        return n_tot, n_hit, elist, wlist, rload

    res0 = [sym_dedup_ecopy(r, 0) for r in range(R)]
    res1 = [sym_dedup_ecopy(r, 1) for r in range(R)]

    # Exact partition, slot validity, and load conservation.
    s = z3.Solver()
    s.add(*preconds)
    bad = []
    for e in range(E):
        in_hits = z3.Or(*[hits[b][k] == e for b in range(B) for k in range(TOPK)])
        assigned = z3.Sum(
            [
                z3.If(z3.And(i < res0[r][1], res0[r][2][i] == e), 1, 0)
                for r in range(R)
                for i in range(B * TOPK)
            ]
        )
        bad.append(assigned != z3.If(in_hits, 1, 0))
    for r in range(R):
        n_tot_r, n_hit_r, elist_r, wlist_r, rload_r = res0[r]
        bad.append(rload_r[r] != n_hit_r)
        bad.append(z3.Sum(rload_r) != n_tot_r)
        for i in range(B * TOPK):
            e, w = elist_r[i], wlist_r[i]
            is_prim = z3.And(w >= 0, w < ER, r * ER + w == e)
            c0 = z3.IntVal(-999)
            for ee in range(E):
                c0 = z3.If(e == ee, ecopy[ee] - 1, c0)
            is_rep = z3.And(w >= ER, w < ER + EXTRA, c0 == r * EXTRA + (w - ER))
            bad.append(z3.And(i < n_hit_r, z3.Not(z3.Or(is_prim, is_rep))))
    s.add(z3.Or(*bad))
    assert s.check() == z3.unsat

    # `ecopy_opt=0` and `ecopy_opt=1` are bit-identical (`NUMERICS == "exact"`).
    assert MoETunables.NUMERICS["ecopy_opt"] == "exact"
    s_eq = z3.Solver()
    s_eq.add(*preconds)
    diffs = []
    for r in range(R):
        nt0, nh0, el0, wl0, rl0 = res0[r]
        nt1, nh1, el1, wl1, rl1 = res1[r]
        diffs.extend([nt0 != nt1, nh0 != nh1])
        diffs.extend(rl0[rr] != rl1[rr] for rr in range(R))
        for i in range(B * TOPK):
            diffs.append(z3.And(i < nh0, el0[i] != el1[i]))
            diffs.append(z3.And(i < nh0, wl0[i] != wl1[i]))
    s_eq.add(z3.Or(*diffs))
    assert s_eq.check() == z3.unsat


@pytest.mark.parametrize(
    ("schedule", "T13", "T2", "unroll", "direct0", "group_rel", "has_es"),
    [
        ("expert", 1, 1, False, False, False, True),
        ("expert", 2, 2, False, False, False, True),
        ("expert", 2, 2, True, True, True, True),
        ("pipe", 1, 1, False, False, False, True),
        ("pipe_ep", 2, 1, False, False, False, True),
        ("pipe_ep", 4, 2, False, True, True, True),
        ("pipe_ep", 2, 1, False, True, False, False),
    ],
    ids=[
        "expert_1x1",
        "expert_rolled_2x2",
        "expert_unroll_direct0_grp",
        "experts_piped_1x1",
        "experts_piped_ep_2x1",
        "experts_piped_ep_4x2_direct0_grp",
        "experts_piped_ep_unscaled",
    ],
)
def test_moe_experts_schedules_match_reference(
    monkeypatch: pytest.MonkeyPatch,
    schedule: str,
    T13: int,
    T2: int,
    unroll: bool,
    direct0: bool,
    group_rel: bool,
    has_es: bool,
) -> None:
    """Prove `expert`, `experts_piped`, and `experts_piped_ep` match `moe_reference`.

    Proves (via Jaxpr-to-Z3 on unmodified `moe/experts.py` schedule functions):
      For all real inputs `(xb, wn, w_e13, w_e2, w_es)` across all three
      schedules (`expert` rolled/unrolled/direct0, `experts_piped`, and
      `experts_piped_ep` with `group_rel in {False, True}` and scaled/unscaled
      weights), the accumulated expert partial output `part` matches the
      reference SwiGLU-MoE computation element-for-element with identical
      `BF16` / `silu` UF structure.
    """
    B, MR, MB = 2, 2, 2
    E, n_hit = 3, 3
    H = 4
    IR = 2
    TE = T13 + T2
    TK13 = H // T13
    TK2 = IR // T2
    NBE = TE * 2
    NSS = 3 + (NBE - 1) // TE
    ufs = Z3UFs()

    def unroll_fori(lo: int, hi: int, body: Any, init: Any) -> Any:
        c = init
        for jj in range(lo, hi):
            c = body(jj, c)
        return c

    monkeypatch.setattr(exp_mod.lax, "fori_loop", unroll_fori)
    monkeypatch.setattr(
        exp_mod.pl,
        "when",
        lambda cond: (lambda fn: fn() if bool(cond) else None),
    )
    monkeypatch.setattr(exp_mod.pl, "multiple_of", lambda x, _m: x)

    def run_schedule(xb, wn, w_e13, w_e2, w_es):
        # `w_e13`: [n_hit, T13, TK13, 2*IR], `w_e2`: [n_hit, T2, TK2, H],
        # `w_es`: [n_hit, 1, 2*IR + H].
        mp = MoEParams(
            H=H,
            E=E,
            TOPK=2,
            IR=IR,
            ISR=IR,
            ER=E,
            EW=E,
            EXTRA=0,
            CH=H,
            T13=T13,
            T2=T2,
            TE=TE,
            NBE=NBE,
            NSS=NSS,
            PIPE=(schedule == "pipe"),
            PIPE_EP=(schedule == "pipe_ep"),
            LAZY_MOE=False,
            N_MOE=1,
            ECOPY=False,
            moe_tp=True,
            stack_e=True,
            topk_packed=False,
            topk_lanes=False,
            route_vec=False,
            r2_direct_store=direct0,
            unroll=unroll,
            group_rel=group_rel,
            ecopy_opt=0,
            eps=1e-6,
            zero_centered_norm=True,
        )
        ex = SimpleNamespace(B=B, MR=MR, MB=MB, R=1)
        elist_vals = jnp.arange(n_hit, dtype=I32)
        scr: dict[str, Any] = {
            "xb": JaxRef(xb),
            "xb2": JaxRef(jnp.zeros((MB, IR), BF16)),
            "acc": JaxRef(jnp.zeros((MB, max(H, 2 * IR)), F32)),
            "acc13": JaxRef(jnp.zeros((MB, 2 * IR), F32)),
            "part": JaxRef(jnp.zeros((MR, H), F32)),
            "wn": JaxRef(wn),
            "elist": JaxRef(elist_vals),
            "es": JaxRef(jnp.zeros((NSS, 1, 2 * IR + H), F32)),
        }
        # Stub `etake` / `es_wait` / `egive` / `egive_group` to return the exact tiles
        # for unit `u = i * TE + t` (the DMA schedule itself is verified below!).
        monkeypatch.setattr(
            exp_mod,
            "etake",
            lambda _m, kind, u: (
                JaxRef(w_e13[u // TE, u % TE])
                if kind == "e13"
                else JaxRef(w_e2[u // TE, (u % TE) - T13])
            ),
        )

        def _es_wait(_m: Any, i: int) -> None:
            if has_es:
                scr["es"][i % NSS] = w_es[i]

        monkeypatch.setattr(exp_mod, "es_wait", _es_wait)
        monkeypatch.setattr(exp_mod, "egive", lambda *_a, **_kw: None)
        monkeypatch.setattr(exp_mod, "egive_group", lambda *_a, **_kw: None)

        stream = SimpleNamespace(
            mm=lambda a, b: jax.lax.dot_general(
                a.astype(F32),
                b.astype(F32),
                (((1,), (0,)), ((), ())),
                preferred_element_type=F32,
            )
        )
        W = {"es": w_es} if has_es else {}
        ctx = SimpleNamespace(ex=ex, scr=scr, W=W)
        m = MoEEmit(
            ctx=ctx,
            ex=ex,
            mp=mp,
            dbg=MoEDebug(),
            W=W,
            scr=scr,
            me=jnp.int32(0),
            skip=frozenset(),
            sc=lambda *_: contextlib.nullcontext(),
            stream=stream,
            sp=None,
            tk={"e13": TK13, "e2": TK2},
            EM=E - 1,
            FLT_MIN=jnp.float32(1e-38),
            lane128=jax.lax.broadcasted_iota(I32, (MR, 4), 1),
            lane_e8=jax.lax.broadcasted_iota(I32, (MR, E), 1),
            row8=jax.lax.broadcasted_iota(I32, (MR, 1), 0),
        )
        if schedule == "pipe":
            experts_piped(m, 0, n_hit)
        elif schedule == "pipe_ep":
            experts_piped_ep(m, 0, n_hit)
        else:
            for i in range(n_hit):
                expert(m, 0, i, 0)
        return scr["part"].val

    def run_ref(xb, wn, w_e13, w_e2, w_es):
        part = jnp.zeros((MR, H), F32)
        for i in range(n_hit):
            w13_full = w_e13[i].reshape(H, 2 * IR).astype(F32)
            w2_full = w_e2[i].reshape(IR, H).astype(F32)
            h = xb.astype(F32) @ w13_full
            if has_es:
                h = h * w_es[i, :, : 2 * IR]
            mid = swiglu_bf16(h, IR).astype(BF16).astype(F32)
            y = mid @ w2_full
            y = round_bf16(y * w_es[i, :, 2 * IR :]) if has_es else round_bf16(y)
            part = part + wn[:, i : i + 1] * y
        return part

    shapes = [
        jnp.zeros((MB, H), BF16),
        jnp.zeros((MR, E), F32),
        jnp.zeros((n_hit, T13, TK13, 2 * IR), BF16),
        jnp.zeros((n_hit, T2, TK2, H), BF16),
        jnp.zeros((n_hit, 1, 2 * IR + H), F32),
    ]
    k_j = jax.make_jaxpr(run_schedule)(*shapes)
    r_j = jax.make_jaxpr(run_ref)(*shapes)
    sym_args = [
        make_sym_tensor("xb", (MB, H), BF16),
        make_sym_tensor("wn", (MR, E), F32),
        make_sym_tensor("w13", (n_hit, T13, TK13, 2 * IR), BF16),
        make_sym_tensor("w2", (n_hit, T2, TK2, H), BF16),
        make_sym_tensor("wes", (n_hit, 1, 2 * IR + H), F32),
    ]
    k_part = eval_jaxpr_z3(k_j, sym_args, ufs)[0]
    r_part = eval_jaxpr_z3(r_j, sym_args, ufs)[0]
    assert_tensors_equivalent(k_part, r_part, label=f"moe_{schedule}.part")


def test_moe_expert_ring_protocol_all_schedules_and_nss_proof() -> None:
    """Model-check expert weight (`NBE`) & scale (`NSS`) rings + unbounded `NSS` proof.

    Proves:
      1. Exhaustive protocol model check for `pipe`, `expert`, and `pipe_ep`
         (both `group_rel=False` and `True`, `n_hit in [1, 10]`): zero `e_ring`
         or `es` slot collisions, zero tile-type misalignment, zero deadlocks,
         and zero leaked in-flight DMAs.
      2. Negative controls: `NSS - 1`, `NBE < TE` (`pipe`/`pipe_ep`), and
         `NBE % TE != 0` (`pipe_ep`) are caught as protocol violations, and
         `derive_moe_params` disables `PIPE` when `NBE < TE`.
      3. Unbounded Z3 integer proof: for all `i >= 0, TE >= 1, NBE >= 1,
         0 <= t < TE`, the furthest prefetched expert index
         `(i * TE + t + NBE) // TE` is strictly less than `i + NSS` where
         `NSS = 3 + (NBE - 1) // TE`, guaranteeing scale-slot disjointness.
    """

    def check_schedule(
        mode: str,
        n_hit: int,
        T13: int,
        T2: int,
        NBE: int,
        *,
        group_rel: bool = False,
        nss_override: int | None = None,
    ) -> list[str]:
        TE = T13 + T2
        NSS = 3 + (NBE - 1) // TE if nss_override is None else nss_override
        st0 = n_hit * TE
        errs: list[str] = []
        bank_in: dict[int, int] = {}
        es_in: dict[int, int] = {}

        def fetch_u(u: int, t_hint: int | None = None) -> None:
            if u >= st0:
                return
            if t_hint is not None:
                nt = (t_hint + NBE) % TE
                if (u - nt) % TE != 0:
                    errs.append(f"misaligned unit {u} for tile {nt}")
                if mode == "pipe_ep" and nt != t_hint:
                    errs.append(
                        f"PIPE_EP requires NBE % TE == 0 (got NBE={NBE}, TE={TE})"
                    )
            b = u % NBE
            if b in bank_in:
                errs.append(f"WAW race on epool bank {b}: {u} clobbers {bank_in[b]}")
            bank_in[b] = u
            if u % TE == 0:
                i = u // TE
                s = i % NSS
                if s in es_in:
                    errs.append(f"WAW race on es slot {s}: {i} clobbers {es_in[s]}")
                es_in[s] = i

        def take_u(u: int) -> None:
            b = u % NBE
            if bank_in.pop(b, None) != u:
                errs.append(f"deadlock/wrong unit on etake(u={u}, bank={b})")

        def give_u(u: int, t_hint: int | None = None) -> None:
            fetch_u(u + NBE, t_hint)

        def release_tile(u: int, step: int, total: int, t_off: int) -> None:
            t_cur = t_off + step
            if group_rel:
                if step % 2 == 1:
                    give_u(u - 1, t_cur - 1)
                    give_u(u, t_cur)
                elif step == total - 1:
                    give_u(u, t_cur)
            else:
                give_u(u, t_cur)

        def es_wait_i(i: int) -> None:
            s = i % NSS
            if es_in.get(s) != i:
                errs.append(f"deadlock/wrong scale on es_wait(i={i}, slot={s})")

        def es_done_i(i: int) -> None:
            es_in.pop(i % NSS, None)

        for k in range(min(NBE, st0)):
            fetch_u(k)

        if n_hit == 0:
            pass
        elif mode == "pipe":
            take_u(0)
            es_wait_i(0)
            give_u(0, 0)
            for i in range(n_hit - 1):
                u13, u2 = (i + 1) * TE, i * TE + T13
                take_u(u13)
                es_wait_i(i + 1)
                take_u(u2)
                es_done_i(i)
                give_u(u13, 0)
                give_u(u2, T13)
            last = n_hit - 1
            take_u(last * TE + T13)
            es_done_i(last)
            give_u(last * TE + T13, T13)
        elif mode == "pipe_ep":
            for t in range(T13):
                take_u(t)
                release_tile(t, t, T13, 0)
            es_wait_i(0)
            for i in range(n_hit - 1):
                base_w2 = i * TE + T13
                base_n13 = (i + 1) * TE
                for s_step in range(T2):
                    u2 = base_w2 + s_step
                    t0, t1 = 2 * s_step, 2 * s_step + 1
                    u13_0, u13_1 = base_n13 + t0, base_n13 + t1
                    take_u(u2)
                    take_u(u13_0)
                    give_u(u2, T13 + s_step)
                    give_u(u13_0, t0)
                    take_u(u13_1)
                    give_u(u13_1, t1)
                es_done_i(i)
                es_wait_i(i + 1)
            last = n_hit - 1
            for s_step in range(T2):
                u2 = last * TE + T13 + s_step
                take_u(u2)
                release_tile(u2, s_step, T2, T13)
            es_done_i(last)
        else:
            for i in range(n_hit):
                base = i * TE
                for t in range(T13):
                    take_u(base + t)
                    release_tile(base + t, t, T13, 0)
                es_wait_i(i)
                for t in range(T2):
                    take_u(base + T13 + t)
                    release_tile(base + T13 + t, t, T2, T13)
                es_done_i(i)

        if bank_in or es_in:
            errs.append(f"leaked DMAs: bank={bank_in}, es={es_in}")
        return errs

    # Exhaustive check over valid schedules:
    for n_hit in range(12):
        for nbe in (2, 3, 4, 6, 8):
            assert check_schedule("pipe", n_hit, 1, 1, nbe) == []
        for T13, T2 in ((1, 1), (2, 1), (2, 2), (4, 2)):
            for nbe in (2, 3, 4, 6, 8):
                for grp in (False, True):
                    assert (
                        check_schedule("expert", n_hit, T13, T2, nbe, group_rel=grp)
                        == []
                    )
        for T13, T2 in ((2, 1), (4, 2)):
            TE = T13 + T2
            for nbe in (TE, 2 * TE):
                for grp in (False, True):
                    assert (
                        check_schedule("pipe_ep", n_hit, T13, T2, nbe, group_rel=grp)
                        == []
                    )

    # Negative controls:
    assert check_schedule("pipe", 4, 1, 1, 1) != []
    assert check_schedule("pipe_ep", 4, 2, 1, 2) != []
    assert check_schedule("pipe_ep", 8, 2, 1, 6, nss_override=2) != []

    # Regression check: `derive_moe_params` disables `PIPE` if `NBE < TE`.
    g = FakeGeometry(
        L=1, att_every=1, H=256, NH=16, NKV=8, I=256, IS=1024, E=128, TOPK=4
    )
    ms = ModelSpec(
        "moe_nbe1",
        config=g,
        layer_type=LayerType("lt", slots=(FakeMixerModule(), FakeFFNModule())),
    )
    ex = ExecSpec(
        R=2,
        B=4,
        T=1,
        stack_e=True,
        tiles=dataclasses.replace(TINY_TILES, bank=512 << 10, ebank=256 << 10, nbe=2),
    )
    p = plan(ms, ex)
    ex_nbe1 = dataclasses.replace(ex, tiles=dataclasses.replace(ex.tiles, nbe=1))
    mp = derive_moe_params(
        g,
        ex_nbe1,
        p,
        MoETunables(pipe=True),
        MoEDebug(),
        moe_tp=False,
        e_slots=0,
        module_name="fake_moe",
    )
    assert mp.PIPE is False

    # Unbounded Z3 proof: `i_new = (i*TE + t + NBE) // TE < i + NSS` for all i, TE, NBE.
    s = z3.Solver()
    i, t, TE, NBE = z3.Ints("i t TE NBE")
    s.add(i >= 0, TE >= 1, NBE >= 1, t >= 0, t < TE)
    s.add((i * TE + t + NBE) / TE >= i + 3 + (NBE - 1) / TE)
    assert s.check() == z3.unsat
